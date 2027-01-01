"""The trunk stops for a pressed arm (`Reach._press_stops`,
`reach.TRUNK_PRESS_N`; SimNotes, "The trunk stops for a pressed arm"):
crouched on for a look, the robot's resting arm came down on a table's edge,
carried 130-230 N, and it went over backward."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.body import StubBody, body_for
from pluggybot.evaluation.attempts import presses_stopped
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal

from test_hands import _bare, _bare_reach, _fly, _out_hand
from test_reach_swing import _floor

DT = rc.EVERY_S
#: The run a press must reach, ticks, and a press past the line, N.
RUN, HARD = round(rc.TRUNK_PRESS_S / DT), 60.0
STAND, BOW, CROUCH = (0.0, 0.0, 0.0), (-0.10, 0.60, 0.0), (-0.16, 0.0, 0.0)
#: Where the body has got to on its way, in no posture a test asks.
PARTWAY = (-0.07, 0.20, 0.0)


@pytest.fixture(scope="module")
def _world():
  return _floor()


@pytest.fixture
def body(_world, monkeypatch):
  """A robot on its way from one posture to another, its body `PARTWAY`, its
  hands read pushing `push` N by its own drivers, in the stance's frame."""
  r = rc.Reach(_world.m, _world.d, _world.stand)
  r.standing, r.told = True, []
  r.on_press_stop = r.told.append
  r.push = {s: np.zeros(3) for s in hm.SIDES}
  monkeypatch.setattr(r, "_feel", lambda: setattr(r, "force", {s: r.push[s].copy() for s in hm.SIDES}))
  monkeypatch.setattr(r, "posture_now", lambda: np.array(PARTWAY))
  monkeypatch.setattr(r, "_on_itself", lambda side: False)
  monkeypatch.setattr(r, "_trim", lambda dt: None)      # ...no stand steps its ramps here

  def going(to, start=STAND):
    r.standing = True
    r.hold_posture(*to)
    r.stand.posture = np.array(start[:2], dtype=float)
    return r
  yield going
  _world.stand.ask(0.0, 0.0)
  _world.stand.posture = np.zeros(2)


def _up(n):
  return np.array([0.0, 0.0, float(n)])


def _tick(r, n=RUN):
  for _ in range(n):
    r._update(DT)
  return tuple(float(v) for v in r.posture)


@pytest.mark.parametrize("newtons, ticks, ends", [
  (rc.TRUNK_PRESS_N, RUN, True), (rc.TRUNK_PRESS_N - 1.0, 3 * RUN, False), (HARD, RUN - 1, False)])
def test_a_crouch_ends_where_it_has_got_to_once_an_arm_has_pressed_for_a_fifth_of_a_second(
    body, newtons, ticks, ends):
  """...in the loop's own tick, and one push is one stop."""
  assert (rc.TRUNK_PRESS_N, rc.TRUNK_PRESS_S) == (20.0, 0.2)
  r = body(CROUCH)
  r.push["right"] = _up(-newtons)
  assert _tick(r, ticks) == (PARTWAY if ends else CROUCH)
  assert presses_stopped(r.told) == (
    {"pressStops": [[round(float(r.d.time), 3), "right", "down", 20.0, "rest"]]} if ends else {})
  assert r.press_ended == (CROUCH if ends else None)
  if ends:
    assert tuple(r.stand.goal) == pytest.approx(PARTWAY[:2]) and len(r.told) == 1


def test_both_arms_pressing_at_once_are_one_stop_and_both_told(body):
  r = body(CROUCH)
  r.push["left"], r.push["right"] = _up(-HARD), _up(-HARD - 10.0)
  assert _tick(r) == PARTWAY and _tick(r, 3 * RUN) == PARTWAY
  assert [(x["side"], x["n"]) for x in r.told] == [("left", HARD), ("right", HARD + 10.0)]


def test_a_push_let_go_begins_its_time_again(body):
  r = body(CROUCH)
  for n in (HARD, 0.0, HARD):
    r.push["right"] = _up(-n)
    assert _tick(r, RUN - 1) == CROUCH, n


def test_a_posture_asked_right_after_a_stop_has_a_run_of_its_own(body):
  """The push never let go between: counted on from the one that ended the
  posture before, it would never end this one."""
  r = body(STAND, BOW)
  r.push["left"] = _up(HARD)
  assert _tick(r) == PARTWAY
  r.hold_posture(*STAND)
  assert _tick(r, RUN - 1) == STAND and _tick(r, 1) == PARTWAY and len(r.told) == 2


def test_so_has_one_asked_after_a_run_that_found_the_body_in_its_posture(body, monkeypatch):
  """Its ramps still going, nothing was left to end there: kept counting, the
  push would never end the posture asked next, however long it lasts."""
  r = body(CROUCH)
  monkeypatch.setattr(r, "posture_now", lambda: np.array(CROUCH) + 0.9 * np.array(rc.POSTURE_TOL))
  r.push["right"] = _up(-HARD)
  assert _tick(r) == CROUCH and not r.told
  monkeypatch.setattr(r, "posture_now", lambda: np.array(PARTWAY))
  r.hold_posture(-0.22, 0.30, 0.0)
  assert _tick(r) == PARTWAY and len(r.told) == 1


@pytest.mark.parametrize("to, start, push, ends", [
  (CROUCH, STAND, (0, 0, -HARD), True), (CROUCH, STAND, (0, 0, HARD), False),
  (BOW, STAND, (0, 0, -HARD), True),
  (STAND, BOW, (0, 0, HARD), True), (STAND, BOW, (0, 0, -HARD), False),
  (CROUCH, STAND, (HARD, HARD, 0), False), (STAND, BOW, (HARD, HARD, 0), False)])
def test_only_a_push_the_way_the_trunk_goes_ends_it(body, to, start, push, ends):
  """By its size alone it would have ended the crouch in 6 of the 12 flights
  the hall's table left standing."""
  r = body(to, start)
  r.push["left"] = np.array(push, dtype=float)
  assert _tick(r, 3 * RUN) == (PARTWAY if ends else to)


def test_a_body_with_no_ramp_on_its_way_ends_nothing(body, monkeypatch):
  """Its ramps in; its legs the walker's; its waist turning alone; and in the
  posture asked already, where there is nothing left to end."""
  r = body(CROUCH, CROUCH)
  r.push["right"] = _up(-HARD)
  assert _tick(r, 3 * RUN) == CROUCH
  turned = (*CROUCH[:2], 0.8)
  assert _tick(body(turned, CROUCH), 3 * RUN) == turned
  r = body(CROUCH)
  r.standing = False
  assert _tick(r, 3 * RUN) == CROUCH
  r = body(CROUCH)
  monkeypatch.setattr(r, "posture_now", lambda: np.array(CROUCH) + 0.9 * np.array(rc.POSTURE_TOL))
  assert _tick(r, 3 * RUN) == CROUCH and not r.told and r.press_ended is None


def test_a_trunk_held_with_no_arm_pressing_is_not_its_to_end(body, monkeypatch):
  """A pelvis that meets a counter's edge as the body rises, or a head under
  a board, is no arm: `TRUNK_HELD_RAD` is what reads a trunk held."""
  r = body(STAND, (-0.05, 0.30))
  monkeypatch.setattr(r, "posture_now", lambda: np.array(BOW))
  assert _tick(r, 3 * RUN) == STAND and r.trunk_held and not r.told


@pytest.mark.parametrize("phase", ["rest", "home", "held", "move", "approach", "hold", "pull",
                                   "carry", "blocked", "retreat", "carried", "joints"])
def test_only_an_arm_that_keeps_no_hand_at_work_ends_it(body, phase):
  """A hand at work presses on purpose, and its own rules end it."""
  r = body(CROUCH)
  r.force["left"] = _up(-HARD)
  r.phase["left"] = phase
  r.pulls["left"] = {}
  for _ in range(3 * RUN):
    r._press_stops(DT)
  assert (tuple(r.posture) == PARTWAY) == (phase in ("rest", "home", "held")), phase


def test_an_arm_that_lies_on_the_robots_own_body_ends_nothing(body, monkeypatch):
  """Judged as the run reaches its hold, never each tick, and then judged
  afresh a whole run later: a hand off its thigh and onto a table is read."""
  r, on, asked = body(CROUCH), [True], []
  monkeypatch.setattr(r, "_on_itself", lambda side: asked.append(side) or on[0])
  r.push["left"] = _up(-HARD)
  r._pushed_at_rest = lambda side, dt: False     # ...#798's draw-in asks it too
  assert _tick(r, 3 * RUN + 1) == CROUCH and asked == ["left"] * 3
  on[0] = False
  assert _tick(r, RUN) == PARTWAY


def test_the_next_look_takes_another_posture(body, monkeypatch):
  """A hand at its pre-grasp whose look's posture a press ended looks again,
  and never at the one given up: taken again it is pressed again."""
  deeper = (-0.24, 0.0, 0.0)
  r = body(STAND)
  monkeypatch.setattr(rc, "stands", lambda sm, posture, q0: True)
  monkeypatch.setattr(rc, "out_of_reach", lambda *a, **kw: False)
  monkeypatch.setattr(rc, "in_trunk", lambda *a, **kw: None)
  q = r.q_cmd["left"].copy()
  monkeypatch.setattr(rc, "_reached", lambda sm, side, posture, *a: (
    (q, q) if tuple(posture) in (CROUCH, deeper) else None))
  r.goal["left"] = HandGoal(np.array([0.40, 0.2, 0.7]), None, 1.0)
  r.cmd["left"] = HandGoal(np.array([0.32, 0.2, 0.7]), None, 1.0)
  r.allowed["left"] = [STAND, CROUCH, deeper]
  r.phase["left"], r.looking["left"] = "approach", not r._look("left")
  assert tuple(r.posture) == CROUCH and r.looking["left"]
  r.force["right"] = _up(-HARD)
  for _ in range(RUN):
    r._press_stops(DT)
  assert tuple(r.posture) == PARTWAY and CROUCH in r.left["left"]
  assert not r._look("left") and tuple(r.posture) == deeper


@pytest.mark.parametrize("plans", ["posture_for", "path_for"])
def test_a_carry_whose_posture_was_ended_takes_no_other(body, monkeypatch, plans):
  """...nor a path's, planned again at its first light command (`recheck`):
  planned on, it would take the body straight back into the press."""
  h, rot, asked = np.array([0.30, 0.20, 0.95]), np.eye(3), []
  for pressed in (False, True):
    r = body(CROUCH)
    _out_hand(r, h, rot)
    r.pulls["left"]["fixed"] = plans == "path_for"
    if plans == "path_for":
      r.pulls["left"]["recheck"] = True
    monkeypatch.setattr(r, "_posture_held", lambda: True)
    monkeypatch.setattr(r, plans, lambda *a, **kw: asked.append(pressed) or CROUCH)
    monkeypatch.setattr(r.self_model, "solve", lambda side, pos, rot=None, iters=None: (
      r.q_cmd[side].copy(), 0.05, 0.0))
    r.force["right"] = _up(-HARD if pressed else 0.0)
    for _ in range(RUN):
      r._press_stops(DT)
    r._held("left", DT, h, rot)
  assert asked == [False] and tuple(r.posture) == PARTWAY


@pytest.mark.parametrize("lets_go", [True, False])
def test_a_way_home_asks_its_stand_once_more_and_pressed_again_stays(body, monkeypatch, lets_go):
  """The stand a press ended on an arm's way home is asked again as every arm
  is at ease -- and ended there, whether or not the push let go between, is
  not asked a third time."""
  r = body(STAND, BOW)
  monkeypatch.setattr(r, "_shoved", lambda side, dt: False)       # ...#693's hold of the arm itself
  r.phase["left"], r.push["left"] = "home", _up(HARD)
  far = r.q_cmd["left"].copy()
  far[0] -= 0.5
  r.q_to["left"], r.homes["left"] = far, []
  assert _tick(r) == PARTWAY and r.phase["left"] == "home" and r.stand_home
  assert [x["phase"] for x in r.told] == ["home"]
  if lets_go:
    r.push["left"] = _up(0.0)
  for _ in range(400):
    r._update(DT)
    if r.phase["left"] in rc.AT_EASE:             # ...home, or left held on its way
      break
  assert tuple(r.posture) == STAND and not r.stand_home and r.press_ended is None
  r.push["left"] = _up(HARD)
  assert _tick(r) == PARTWAY and not r.stand_home and len(r.told) == 2
  assert _tick(r, 3 * RUN) == PARTWAY


def test_a_stop_while_an_arm_on_its_way_home_is_raised_keeps_the_stand_it_waits_for(body):
  """Held on its way home and lifted for another try (`retreat`, `lifted`) as
  the other arm's press ends the rise, then left held where the lift fell
  short: forgotten there, nobody asked the stand again and the robot stayed
  bowed."""
  r = body(STAND, BOW)
  _tick(r, 1)
  r._held_home("left")
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1, "the premise"
  r.phase["right"], r.push["right"] = "held", _up(HARD)
  assert _tick(r) == PARTWAY and r.phase["left"] == "retreat" and r.stand_home
  r.push["right"] = _up(0.0)
  for _ in range(400):
    r._update(DT)
    if r.phase["left"] == "held":
      break
  assert tuple(r.posture) == STAND and not r.stand_home and len(r.told) == 1


def test_the_posture_asked_is_kept_through_a_second_press(body):
  """...where a look or a carry reads which one it was."""
  r = body(CROUCH)
  r.push["right"] = _up(-HARD)
  _tick(r)
  r.stand.posture = np.zeros(2)
  r.posture_now = lambda: np.array([-0.03, 0.05, 0.0])
  r.push["right"] = _up(0.0)
  _tick(r, 1)
  r.push["right"] = _up(-HARD)
  _tick(r)
  assert len(r.told) == 2 and r.press_ended == CROUCH


def test_a_restart_carries_the_press_so_far(body, _world):
  r = body(CROUCH)
  r.push["right"] = _up(-HARD)
  _tick(r, RUN - 5)
  r.posture_must, r.press_ended = True, BOW
  kept = json.loads(json.dumps(r.kept_state()))
  fresh = rc.Reach(_world.m, _world.d, _world.stand)
  fresh.restore_kept(kept)
  assert fresh._trunk_push["right"] == pytest.approx((RUN - 5) * DT)
  assert fresh.posture_must is True and tuple(fresh.press_ended) == BOW
  for name in ("_trunk_push", "posture_must", "press_ended"):
    del kept["reach"][name]                      # ...a save from before it
  fresh = rc.Reach(_world.m, _world.d, _world.stand)
  fresh.restore_kept(kept)
  assert not any(fresh._trunk_push.values()) and not fresh.posture_must and fresh.press_ended is None


def test_the_trim_stands_still_while_the_arm_presses_on_and_comes_back_by_itself(body, monkeypatch):
  """Trimming on, a posture a press ended lifted the trunk against the arm held
  under a board, 112 to 203 N in 4 s, and the arm's next move tipped the robot
  over 6 times of 10. Only there: a posture no press ended is trimmed as
  before, whatever leans on the arm, and so is one a hand at work pushes on."""
  r = body(STAND, BOW)
  monkeypatch.setattr(r, "_trim", rc.Reach._trim.__get__(r))
  r.push["left"] = _up(HARD)
  assert _tick(r) == PARTWAY and r.press_ended == STAND
  # ...stood where it was ended, held 0.05 rad further bowed than that
  monkeypatch.setattr(r, "posture_now", lambda: np.array(PARTWAY) + [0.0, 0.05, 0.0])

  def trims(push, phase="rest", ended=STAND):
    r.trim, r.press_ended = np.zeros(2), ended
    r.stand.posture = np.array(r.stand.goal, dtype=float)
    r.phase["left"], r.push["left"] = phase, push
    r._feel()
    r._trim(DT)
    return bool(r.trim.any())
  for phase in ("rest", "home", "held"):
    assert not trims(_up(HARD), phase) and not trims(_up(-HARD), phase), phase
    assert not trims(_up(rc.TRUNK_PRESS_N), phase) and trims(_up(rc.TRUNK_PRESS_N - 1.0), phase), phase
  assert trims(_up(HARD), "hold")
  assert trims(_up(HARD), ended=None)
  assert r.trim[1] == pytest.approx(-rc.TRIM_RATE * 0.05 * DT)


@pytest.mark.parametrize("room, ends", [(0.05, False), (0.04, True)], ids=["its rise stopped", "the move ended"])
def test_so_it_does_where_the_bodys_own_toes_ended_the_posture_first(body, monkeypatch, room, ends):
  """Under a hand's move they end it in 0.1 s, a press in 0.2. An arm pressed since
  half of that was read by no rule: the press found the body in its posture, and the
  trim lifted the trunk on into the arm, 31-48 N 5 s on."""
  r = body(STAND, BOW)
  monkeypatch.setattr(r, "_trim", rc.Reach._trim.__get__(r))
  monkeypatch.setattr(r, "_own_room", lambda side: room)
  at, rot = r.self_model.grip_pose("left")
  _out_hand(r, at, rot)
  r.pulls["left"].update(verb=True)
  run = round(rc.MEAN_S / DT)
  _tick(r, run // 2)
  r.push["right"] = _up(2 * rc.TRUNK_PRESS_N)
  assert _tick(r, run - run // 2) == PARTWAY
  assert (r.phase["left"] != "carry") is ends and not r.told and r.press_ended == STAND
  # ...stood where it was ended, held 0.05 rad further bowed than that
  monkeypatch.setattr(r, "posture_now", lambda: np.array(PARTWAY) + [0.0, 0.05, 0.0])
  r.stand.posture, still = np.array(r.stand.goal, dtype=float), r.trim.copy()
  assert _tick(r, 2 * RUN) == PARTWAY and (r.trim == still).all() and not r.told
  r.push["right"] = _up(0.0)
  _tick(r, 1)
  assert r.trim[1] == pytest.approx(still[1] - rc.TRIM_RATE * 0.05 * DT)


def test_the_posture_held_asked_again_is_still_one_a_press_ended(body):
  """...as another hand's next move asks it first (`posture_for`): read as
  another posture, it set the trim going against the arm still pressing, and
  the push under a board rose from 42-51 N to 56-58."""
  r = body(STAND, BOW)
  r.phase["left"], r.push["left"] = "held", _up(HARD)
  assert _tick(r) == PARTWAY and r._pressed_on()
  r.hold_posture(*r.posture)
  assert r.press_ended == STAND and r._pressed_on()
  r.hold_posture(PARTWAY[0], PARTWAY[1], 0.1)
  assert r.press_ended is None and not r._pressed_on()


def test_a_robot_that_stands_with_a_stop_held_reads_as_standing(monkeypatch):
  """Bowed where a press ended its posture, its trim still: its fall watch
  reads no tip, its get-up is not begun and its posture is "standing" -- and
  once the arm lets go the trim brings the trunk to the posture held."""
  from pluggybot.humanoid.getup import FALL_TILT_RAD, tipped_past
  from test_humanoid_body import _floor as bare
  b = body_for(*bare())
  m, push = b.mission, [0.0]
  r, feel = m.reach, m.reach._feel
  try:
    def felt():
      feel()
      r.force["left"] = _up(push[0])
    monkeypatch.setattr(r, "_feel", felt)
    monkeypatch.setattr(r, "_pushed_at_rest", lambda side, dt: False)
    r.hold_posture(0.0, 0.60)
    b.run(b.hold_routine(0.4))
    push[0] = -HARD
    b.run(b.hold_routine(1.0))
    assert [(x["side"], x["way"]) for x in b.press_stops] == [("left", "down")]
    assert r.press_ended == (0.0, 0.60, 0.0) and 0.1 < r.posture[1] < 0.55
    still, most = r.trim.copy(), [0.0]
    b.step_hooks.append(lambda: most.append(tipped_past(m.stand.trunk.gravity(), b.held_pitch)))
    b.run(b.hold_routine(1.5))
    assert (r.trim == still).all() and b.held_pitch == pytest.approx(r.posture[1])
    assert b.falls == 0 and m.legs == "stand" and b.posture == "standing"
    assert max(most) < FALL_TILT_RAD / 3
    push[0] = 0.0
    b.run(b.hold_routine(1.5))
    assert (r.trim != still).any() and r.press_ended is not None
    assert (np.abs(r.posture_now() - r.posture)[:2] < [0.01, 0.02]).all()
  finally:
    b.close()


# ---- a walk's hand-over -------------------------------------------------------------------------


def test_no_press_ends_the_stand_a_walk_asks_and_one_ended_before_is_asked_again(monkeypatch):
  """A posture ended reads as settled, and the walker would take a bowed body:
  the stand a hand-over asks is ended by none, and one ended on an arm's way
  home, before the hand-over's own ask, is asked again. The left hand reads a
  push up from the moment its command is home."""
  from test_humanoid_body import _floor as bare
  b = body_for(*bare())
  m = b.mission
  try:
    r, feel = m.reach, m.reach._feel

    def felt():
      feel()
      if r.phase["left"] == "rest":
        r.force["left"] = _up(HARD)
    monkeypatch.setattr(r, "_feel", felt)
    monkeypatch.setattr(r, "_pushed_at_rest", lambda side, dt: False)
    monkeypatch.setattr(r, "_shoved", lambda side, dt: False)
    # ...its waist read home to the last bit, or its noise alone would ask again
    now = r.posture_now
    monkeypatch.setattr(r, "posture_now", lambda: now() * [1.0, 1.0, 0.0])
    r.hold_posture(0.0, 0.35)
    b.run(b.hold_routine(1.5))
    assert r.posture_now()[1] > 0.25 and not b.press_stops
    r.set_joints("left", r.rest["left"] + 0.05)
    # ...its way home not over by its drivers until a press has ended the stand
    # and the body stands still where it had got to
    monkeypatch.setattr(r, "home_over", lambda side: bool(b.press_stops) and r.stand.settled)
    late = m.data.time + 20.0

    def bound():
      assert m.data.time < late, "the walk was never handed over"      # ...else it runs for good
    b.step_hooks.append(bound)
    b.run(m.to_walk_routine())
    b.step_hooks.remove(bound)
    assert m.legs == "walk" and [(x["side"], x["way"]) for x in b.press_stops] == [("left", "up")]
    assert not r.posture.any() and abs(r.posture_now()[1]) < rc.POSTURE_TOL[1]
    # ...its arms at rest as it begins, and a step aside's: the walk's from the first
    b.press_stops.clear()
    for legs in ("hand-over", "aside"):
      m.legs = "stand"
      r.hold_posture(0.0, 0.35)
      r.stand.posture = np.array([0.0, 0.35])
      assert not r.posture_must
      if legs == "hand-over":
        walk = m.to_walk_routine()
        next(walk)
        walk.close()
      else:
        m._aside, m._aside_command = object(), lambda command, t: (0.1, 0.0, 0.0)
        m._before_step((0.0, 0.0, 0.0))
      assert r.posture_must and not r.posture.any() and m.legs == "stand", legs
  finally:
    m._aside = None
    b.close()


# ---- what is said and written of it -------------------------------------------------------------


@pytest.mark.parametrize("room, says", [
  (None, {"bow": 0.1}), (0.2, {"bow": 0.2, "m": 0.3}), (0.0, {"bow": 0.0, "m": 0.3})])
def test_a_look_whose_bow_a_press_ended_says_the_bow_it_took(room, says):
  """...not None, "as asked": the look after it was taken from less of one. ⚠
  But one its head's room held already says the room's: with the arm's put in
  its place the robot read that its LIDAR had held it to 6 degrees, not 20."""
  from pluggybot.humanoid import body as hb
  from test_trunk_waits import yield_all
  b, r = object.__new__(hb.HumanoidBody), _bare_reach()
  b._d = NS(time=1.0)
  b.mission = NS(to_stand_routine=lambda: iter(()), reach=r, last_motion_t=0.0,
                 over_returns=(1.0, [], [], (0.0, 0.0)), peer_returns=None, look_peers=None,
                 sensors="lidar", net=False, head_kind="lidar", look_scan=lambda: None,
                 look_picture=None)
  r._posture_held = lambda: r.press_ended is not None

  def hold(seconds):
    r.posture, r.press_ended = np.array([0.0, 0.1, 0.0]), (0.0, 0.25, 0.0)
    return iter(())
  b.hold_routine = hold
  if room is not None:
    b.bow_room = lambda down: (room, 0.3 + hb.head_front(0.0, 0.0, "lidar"))
  assert yield_all(b.gaze_routine(0.25)) == {"asked": 0.25, **says, "pressed": True}


def test_what_the_robot_reads_of_such_a_look_is_todays():
  """Which arm stopped it is a sentence for Ben to write (#808's rule): one
  its press alone ended reads as one taken as asked, and one its head's room
  held as the room held it."""
  class Held(StubBody):
    held = None

    def gaze_routine(self, down):
      return self.held if down else None
      yield

    def spot(self, tag, at_height=None):
      return None

  def said(held):
    b = Held(*_bare())
    b.held = held
    return _fly("def a():\n    spot(55)\n", b)["steps"][-1]["reason"]
  pressed = {"asked": 0.45, "bow": 0.1, "pressed": True}
  assert said(pressed) == said(None)
  for bow in (0.35, 0.0):
    room = {"asked": 0.45, "bow": bow, "m": 0.3}
    assert said({**room, "pressed": True}) == said(room) != said(None), bow


def test_a_stop_reaches_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=NS(), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, rise_stops=[], drawn_stops=[], solves_again=[],
         press_stops=[], eased_arrivals=[])
  HumanoidMission._wire_draw(m)
  assert presses_stopped(m.press_stops) == {}
  m.reach.on_press_stop({"t": 284.612, "side": "left", "way": "down", "n": 61.3, "phase": "rest"})
  want = [[284.612, "left", "down", 61.3, "rest"]]

  def attempt(task, flown, *_, **__):
    for _ in flown(b):
      pass
    return {}
  run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}

  def ran(routine):
    routine.close()
    return run
  b = NS(falls=0, head_kept=[], searches_opened=[], lean_walks=[], hung_s=0.0, middle_m=0.0, walls_paid=[], step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
         true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=[],
         toe_stops=[], places_carried={}, moves_carried={}, face_held={}, sway_m=0.0, hand_eased={}, rise_stops=[], drawn_stops=[],
         solves_again=[], press_stops=m.press_stops,
         eased_arrivals=[], face_turns=[], half_turns={}, full_outs={}, homes_turned={},
         second_ways={}, lifts_kept=[], lifts_near=[], floor_share=None, low_kept=[])
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter(()))
  monkeypatch.setattr(hc.at, "attempt", attempt)
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  life = NS(data=NS(time=5.0), body=b, tasks=NS(seq=0))
  monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
  monkeypatch.setattr(solve, "_Record", lambda life: NS(error=lambda: (0.0, 0.0), verbs=[],
                                                        touches=[], more=0))
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  assert hc.fly("drawer", 0)["pressStops"] == want
  assert solve.hand_job("drawer", "station", None, noise="t")["pressStops"] == want
  b.press_stops = []
  assert "pressStops" not in hc.fly("drawer", 0)
  assert "pressStops" not in solve.hand_job("drawer", "station", None, noise="t")
