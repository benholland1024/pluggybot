"""A way home judged with the waist turning home (docs/SimNotes.md, "A way home
judged with the waist turning home"; `humanoid.reach.Reach._turning_home`), on
joints a flight recorded: the judge called, nothing flown.

  1. the waist turned and going home beside the arm: each way is read as the
     body will be, and the side way is taken where held still the two tied, by
     either arm;
  2. with the waist home, another hand still out, or an arm going to its carry
     pose, the way is the one judged on the waist as it stands;
  3. the waist is read where its own command will be, tick for tick;
  4. with another robot by, the turning waist's pick is taken only where it
     keeps off that robot all along the turn, else the way the waist held still
     gave, and its words: never a refusal or a wait that was not there before;
  5. what it changed is marked for a flight's row as the arm goes, and decides
     nothing.

Not pinned: `not out` in `_judged`. A way out never ends at the rest, so
`_waist_goes_too` says no to it with or without."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.challenge import solutions
from pluggybot.evaluation import hands_check as hc
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_hands_check import _stub_set_out
from test_humanoid_body import _floor

#: Clearing the table, the second plate just let go in the tray (kitchen 6 at
#: 482.1 s, `model.JOINT_NAMES`' order): the waist 60 deg to the right, the left
#: hand out over the tray. Straight home from here the jaw dragged the plate.
JOINTS = (-0.2654, -0.0153, -0.0291, 0.4911, -0.2306, 0.0066,
          -0.2369, -0.0041, -0.0258, 0.4899, -0.2585, 0.0015, -1.0472,
          -0.2819, 0.4230, 1.0440, 1.8143, -1.5471, -1.6567,
          0.0, -0.1, 0.0, 0.3, 0.0, 0.0)
GRAVITY = np.array([0.00509, 0.00109, -0.99999])


def _mirrored(q):
  """The body's joints seen in a mirror: each side's are the other's, and those
  that turn it out or round (`hm.MIRRORED`) and the waist go the other way."""
  at, other = dict(zip(hm.JOINT_NAMES, q)), {1: "right", -1: "left"}
  return [-at[n] if n in hm.WAIST else
          at[f"{other[hm.side(n)]}_{hm.kind(n)}"] * (-1 if hm.kind(n) in hm.MIRRORED else 1)
          for n in hm.JOINT_NAMES]


def _over_the_tray(r, side):
  """The body as recorded, its left hand out -- or, `side` the right, mirrored."""
  q, down = (JOINTS, GRAVITY) if side == "left" else (_mirrored(JOINTS), GRAVITY * (1, -1, 1))
  r.self_model.pose(np.array(q), down)
  r.waist_cmd = np.array([q[12]])
  for s in hm.SIDES:
    r.q_cmd[s] = r.self_model.q[r.self_model.arm[s]].copy()
    r.phase[s] = "retreat" if s == side else "rest"


@pytest.fixture
def body():
  b = body_for(*_floor())
  _over_the_tray(b.mission.reach, "left")
  yield b
  b.close()


def _held_still(r, q1, side="left"):
  """`_picked`'s way: judged on the waist as it stands."""
  sm = r._planner_model()
  r._pose_planner(sm, None)
  return r._picked(sm, side, r.q_cmd[side].copy(), q1, False)


def _same(a, b):
  return [w.tolist() for w in a] == [w.tolist() for w in b]


@pytest.mark.parametrize("side", hm.SIDES)
def test_an_arm_goes_home_by_its_side_where_the_turning_waist_makes_room(body, side):
  r = body.mission.reach
  _over_the_tray(r, side)
  q0, rest = r.q_cmd[side].copy(), r.rest[side]
  aside = rc._aside(side, q0, rest, False)
  way, dips = _held_still(r, rest, side)
  assert _same(way, [rest]) and abs(dips([rest]) - dips(aside)) < 0.005, "held still, the two ways tie"
  assert _same(r.way_home(side), aside)
  said = r.turned[side]
  assert said["turning"][1] < rc.HOME_DIP_M < 0.3 < said["turning"][0]
  # ...the right arm reads what the left does: with its front taken at the left's
  # rest it went the same way, and read straight 7 mm deeper
  assert said["turning"] == pytest.approx([0.389, 0.0], abs=0.003)
  # ...and the planner's model is left as the robot stands
  assert said["still"] == [round(dips([rest]), 3), round(dips(aside), 3)]


@pytest.mark.parametrize("why", ["waist home", "other hand out", "to its carry pose"])
def test_else_the_way_is_judged_on_the_waist_as_it_stands(body, why):
  r = body.mission.reach
  q1 = r.rest["left"]
  if why == "waist home":
    q = np.array(JOINTS)
    q[12] = 0.0
    r.self_model.pose(q, GRAVITY)
    r.waist_cmd[:] = 0.0
  elif why == "other hand out":
    r.phase["right"] = "move"       # ...the stand, its waist too, waits for it
  else:
    r.carry_q["left"] = q1 = r.carry_pose("left")
  way = _held_still(r, q1)[0]
  assert _same(r.way_home("left"), way)
  assert r.turned["left"] is None
  r._go_home("left")
  assert body.homes_turned == {}


@pytest.mark.parametrize("phase", ["rest", "held", "home"])
def test_another_hand_at_ease_or_going_home_holds_no_waist(body, phase):
  r = body.mission.reach
  r.phase["right"] = phase
  assert len(r.way_home("left")) > 1


def test_the_waist_is_read_where_its_own_command_will_be(body, monkeypatch):
  r = body.mission.reach
  r.waist_speed = np.array([0.1])          # ...caught still turning
  joint = r.self_model.qadr[r.self_model.waist][0]
  read, real = [], rc.front

  def front(sm, side, rest):
    read.append(float(sm.d.qpos[joint]))
    return real(sm, side, rest)
  sm = r._planner_model()
  r._pose_planner(sm, None)
  monkeypatch.setattr(rc, "front", front)
  dips = r._dips_turning(sm, "left", r.q_cmd["left"].copy())
  assert read == [float(r.waist_cmd[0])], "the arm's lowest now, on the waist as it is now"
  read.clear()
  dips([r.rest["left"]])
  tick = r.every * r.m.opt.timestep
  r.posture = np.zeros(3)
  ramp = [float(r.waist_cmd[0])]
  while r.waist_cmd.any():
    r._turn_waist(tick, np.zeros(1))
    ramp.append(float(r.waist_cmd[0]))
  per = round(rc.SWING_DT / tick)
  n = (len(ramp) - 1) // per
  assert n > 10 and read[:n + 1] == pytest.approx(ramp[::per][:n + 1], abs=1e-9)
  assert read[-1] == 0.0


@pytest.mark.parametrize("straight, side, taken", [
  (0.005, 0.0, 1), (0.3, 0.4, 1), (0.3, 0.3, 1), (0.3, 0.2, 4)])
def test_straight_unless_it_dips_and_the_side_way_dips_less(body, monkeypatch, straight, side, taken):
  r = body.mission.reach
  monkeypatch.setattr(r, "_dips_turning", lambda *a: lambda way: straight if len(way) == 1 else side)
  assert len(r.way_home("left")) == taken


#: Another robot, stance frame: far off; in the side way alone, straight clear;
#: in the arc the side way sweeps as the waist turns, clear of it at both ends;
#: in every way; in every way held still, clear of the turning waist's; in
#: the side way at an end of the turn, clear of it all along the turn.
FAR, IN_SIDE, IN_ARC, IN_ALL, IN_HELD, AT_END = (
  (3.0, 3.0), (-0.2, 0.7), (0.5, 0.9), (0.3, 0.5), (0.5, -0.2), (0.5, 0.1))


def _without(r, refuse):
  """The way the tree under the rule gives, and what it leaves said."""
  r.kept["left"] = r.own["left"] = "before"
  way = r._judged("left", r.q_cmd["left"].copy(), r.rest["left"].copy(), out=False,
                  poses=(None, (0.0, 0.0, 0.0)), refuse=refuse, beside=False)
  return way, r.kept["left"], r.own["left"]


@pytest.mark.parametrize("at", [FAR, IN_HELD])
def test_the_turning_waists_way_is_taken_where_it_keeps_off_another_robot(body, at):
  r = body.mission.reach
  r.keep_out = [at]
  way, kept, _ = _without(r, True)
  assert (way is None) == (at == IN_HELD) == (kept is not None), "the premise"
  got = r.way_home("left", refuse=True)
  assert _same(got, rc._aside("left", r.q_cmd["left"], r.rest["left"], False))
  assert r.kept["left"] is None, "a refusal left standing beside a way taken"
  assert r.turned["left"]["by"] == "turning"


@pytest.mark.parametrize("refuse", [True, False])
@pytest.mark.parametrize("at", [IN_SIDE, IN_ARC, IN_ALL, AT_END])
def test_else_the_way_and_the_words_are_those_of_the_waist_held_still(body, at, refuse):
  r = body.mission.reach
  r.keep_out = [at]
  way, kept, own = _without(r, refuse)
  assert (kept is not None) == (at in (IN_ALL, AT_END)), "the premise"
  r.kept["left"] = r.own["left"] = "before"
  got = r.way_home("left", refuse=refuse)
  assert got is None if way is None else _same(got, way)
  assert (r.kept["left"], r.own["left"]) == (kept, own)
  assert r.turned["left"]["by"] == "held"


def test_a_robot_only_the_turn_sweeps_through_is_seen_there_alone(body):
  r = body.mission.reach
  r.keep_out = [IN_ARC]
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  aside, sm = rc._aside("left", q0, rest, False), r._planner_model()
  assert r._kept_off(sm, "left", q0, rest, False, aside, lambda w: 0.0, (None, (0.0, 0.0, 0.0)),
                     True, lambda w: False) is not None, "clear as it stands and stood up"
  assert not r._swept_clear(sm, "left", q0, aside)
  r.keep_out = [FAR]
  assert r._swept_clear(sm, "left", q0, aside)


def test_an_arm_begun_near_another_robot_has_only_to_go_no_nearer(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [FAR]
  for rooms, clear in (([0.02, 0.02, 0.4], True), ([0.02, 0.01, 0.4], False),
                       ([0.4, 0.05, 0.4], True), ([0.4, 0.04, 0.4], False)):
    left = iter(rooms)
    monkeypatch.setattr(r, "_beside", lambda q0, ways: [(0.0, q0)] * 3)
    monkeypatch.setattr(rc, "room", lambda *a: next(left))
    assert r._swept_clear(r._planner_model(), "left", r.q_cmd["left"], []) == clear


def test_the_second_ask_is_of_the_pick_alone(body, monkeypatch):
  """IN_SIDE, straight is clear: no answer to whether the side way is."""
  r = body.mission.reach
  r.keep_out = [IN_SIDE]
  got, real = [], r._kept_off
  monkeypatch.setattr(r, "_kept_off", lambda *a: (got.append(real(*a)), got[-1])[1])
  r.way_home("left")
  assert _same(got[0], [r.rest["left"]]) and got[1:] == [None]


def test_the_turning_waist_is_read_on_the_robot_as_it_stands(body, monkeypatch):
  """...whatever posture the ask before it left the planner's model in."""
  r = body.mission.reach
  r.keep_out = [FAR]
  read, real = [], r._dips_turning
  monkeypatch.setattr(r, "_dips_turning", lambda sm, *a: (read.append(sm.d.qpos.copy()), real(sm, *a))[1])
  r.way_home("left")
  assert np.array_equal(read[0], r.self_model.d.qpos)
  rooms, room, sm = [], rc.room, r._planner_model()
  monkeypatch.setattr(rc, "room", lambda *a: (rooms.append(room(*a)), rooms[-1])[1])
  for posture in (None, (0.0, 0.0, 0.0)):
    r._pose_planner(sm, posture)
    r._swept_clear(sm, "left", r.q_cmd["left"], [r.rest["left"]])
  assert rooms[:len(rooms) // 2] == rooms[len(rooms) // 2:]


def _nearly_home(r):
  """The waist a hair off home: both judges read alike."""
  r.waist_cmd = np.array([-0.001])
  q = np.array(JOINTS)
  q[12] = -0.001
  r.self_model.pose(q, GRAVITY)


def test_where_both_judges_pick_one_way_the_other_robot_is_asked_of_once(body, monkeypatch):
  """...and the way is the one the tree under the rule takes."""
  r = body.mission.reach
  _nearly_home(r)
  r.keep_out = [FAR]
  want = _without(r, True)
  asked, real = [], r._kept_off
  monkeypatch.setattr(r, "_kept_off", lambda *a: (asked.append(a), real(*a))[1])
  assert _same(r.way_home("left", refuse=True), want[0]) and len(asked) == 1
  assert (r.kept["left"], r.own["left"]) == want[1:]
  assert r.turned["left"] is not None and "by" not in r.turned["left"]


def test_a_pick_of_both_judges_another_robot_closed_is_not_asked_of_again(body, monkeypatch):
  """Both pick the side way, the robot stands in it, and the way drawn in is left."""
  r = body.mission.reach
  q = np.array(JOINTS)
  q[12] = np.deg2rad(-59.0)
  q[13:19] += (0.0, 0.3, -0.2, 0.1, 0.2, 0.0)
  r.self_model.pose(q, GRAVITY)
  r.waist_cmd, r.q_cmd["left"] = np.array([q[12]]), q[13:19].copy()
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  assert _same(_held_still(r, rest)[0], rc._aside("left", q0, rest, False)), "the premise"
  r.keep_out = [(0.2, 0.7)]
  asked, real = [], r._kept_off
  monkeypatch.setattr(r, "_kept_off", lambda *a: (asked.append(a), real(*a))[1])
  assert _same(r.way_home("left", refuse=True), rc._tucked_way("left", q0, rest)) and len(asked) == 1
  assert (r.turned["left"]["took"], "by" in r.turned["left"]) == ("tucked", False)


def test_a_way_another_robot_left_that_the_turning_waist_picks_too_is_not_asked_of_again(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [FAR]
  aside = rc._aside("left", r.q_cmd["left"], r.rest["left"], False)
  asked = []
  monkeypatch.setattr(r, "_kept_off", lambda *a: (asked.append(a), aside)[1])
  assert _same(r.way_home("left", refuse=True), aside) and len(asked) == 1
  assert (r.turned["left"]["was"], "by" in r.turned["left"]) == ("side", False)


def test_a_plans_question_is_never_read_on_the_turning_waist(body):
  """`_returns`: IN_HELD, the way home is clear on the turning waist alone."""
  r = body.mission.reach
  r.keep_out = [IN_HELD]
  posture = (0.0, 0.0, JOINTS[12])
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  ask = dict(out=False, poses=(posture, (0.0, 0.0, 0.0)), refuse=True)
  assert r._judged("left", q0, rest, **ask) is not None, "the premise"
  assert r._returns("left", q0, posture) is False and r.kept["left"] is not None
  assert r.turned["left"] is None


def _gone(r):
  """The way an arm sent home walks."""
  r._go_home("left")
  return [r.q_to["left"]] + r.homes["left"]


def test_the_second_of_two_hands_home_is_judged_again_with_the_waist_it_takes(body):
  r = body.mission.reach
  r.keep_out = [FAR]
  aside = rc._aside("left", r.q_cmd["left"], r.rest["left"], False)
  r.phase["right"] = "move"
  assert r.home_clear("left") and _same(r.judged_home["left"][1], [r.rest["left"]]), "the premise"
  assert _same(_gone(r), [r.rest["left"]]), "the first home: the waist waits"
  assert body.homes_turned == {}
  r.phase["left"] = "retreat"
  assert r.home_clear("left")
  r.phase["right"] = "home"
  assert _same(_gone(r), aside)
  assert body.homes_turned["changed"] == 1


def test_judged_again_and_none_clear_the_way_found_clear_is_gone(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [FAR]
  r.phase["right"] = "move"
  assert r.home_clear("left")
  r.phase["right"] = "home"

  def none(side, refuse=False):
    assert refuse
    r.kept[side], r.turned[side] = {"m": 0.3}, {"by": "held"}
  monkeypatch.setattr(r, "way_home", none)
  assert _same(_gone(r), [r.rest["left"]])
  assert r.kept["left"] is None and body.homes_turned == {}


def test_judged_again_the_turning_waists_pick_alone_takes_the_place_of_the_way_found_clear(body):
  """The other robot read a centimetre nearer as the arm goes: held still, the
  judge would draw the arm in now, and the tree under the rule goes straight."""
  r = body.mission.reach
  r.keep_out = [(0.175, 0.7)]
  r.phase["right"] = "move"
  assert r.home_clear("left") and _same(r.judged_home["left"][1], [r.rest["left"]]), "the premise"
  r.keep_out, r.phase["right"] = [(0.1875, 0.7)], "home"
  tucked = rc._tucked_way("left", r.q_cmd["left"], r.rest["left"])
  assert _same(r.way_home("left", refuse=True), tucked), "the premise"
  assert _same(_gone(r), [r.rest["left"]])
  assert r.kept["left"] is None and body.homes_turned == {}


def test_a_carried_arm_goes_by_the_way_it_was_judged_by(body, monkeypatch):
  """Judged to its carry pose, which no waist goes home beside, and gone to it."""
  r = body.mission.reach
  r.keep_out = [FAR]
  carry = r.rest["left"] + 0.1
  assert r.home_clear("left", carry)
  want = r.judged_home["left"][1]
  r.carry_q["left"] = carry
  monkeypatch.setattr(r, "way_home", lambda *a, **kw: pytest.fail("judged again"))
  assert _same(_gone(r), want) and np.array_equal(want[-1], carry)


def test_what_it_changed_is_marked_and_outlives_a_get_up_and_a_stand_up(body):
  r = body.mission.reach
  _gone(r)
  want = {"read": 1, "changed": 1, "ways": [
    {"t": 0.0, "side": "left", "was": "straight", "still": pytest.approx([0.387, 0.388], abs=0.003),
     "turning": pytest.approx([0.39, 0.0], abs=0.02), "took": "side", "by": "turning"}]}
  assert body.homes_turned == want
  # ...a row's list, and each way on it, is not the robot's own
  body.homes_turned["ways"].pop().clear()
  assert body.homes_turned == want
  # ...read alike on a waist nearly home: counted, not told
  _nearly_home(r)
  _gone(r)
  want["read"] = 2
  assert body.homes_turned == want
  for afresh in (body.mission._stood_up, lambda: body.start_at(0.0, 0.0, 0.0)):
    afresh()
    assert body.homes_turned == want


def test_only_a_way_gone_is_marked_and_a_pick_another_robot_closed_is_told(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [IN_SIDE]
  for _ in range(3):
    assert r.home_clear("left") and r.way_home("left")
  assert body.homes_turned == {}, "a question counted"
  _gone(r)
  said = body.homes_turned
  assert (said["read"], said["changed"]) == (1, 0)
  assert [(w["was"], w["took"], w["by"]) for w in said["ways"]] == [("straight", "straight", "held")]
  # ...the newest kept
  monkeypatch.setattr(rc, "TURNED_KEPT", 1)
  r.keep_out, r.phase["left"] = [FAR], "retreat"
  assert r.home_clear("left")
  # ...by the way judged, and what was said of it, whatever was asked since
  r.turned["left"] = None
  monkeypatch.setattr(r, "way_home", lambda *a, **kw: pytest.fail("judged again"))
  _gone(r)
  assert [w["by"] for w in body.homes_turned["ways"]] == ["turning"]
  assert (body.homes_turned["read"], body.homes_turned["changed"]) == (2, 1)


def test_a_row_of_either_flyer_carries_the_mark_and_only_where_there_is_one(monkeypatch):
  """A row with no way home read so is the row it was, key for key: a check's
  (`hands_check.fly`) and a graded job's (`scripts/solve.py`)."""
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "facts", dict)
  monkeypatch.setattr(hc, "compiled", lambda job, k: None)
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))

  def ran(routine):
    routine.close()
    return {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}
  for kept in ({"read": 1, "changed": 0, "ways": []}, {}):
    def skill(*_):
      def routine(body):
        monkeypatch.setattr(type(body), "homes_turned", kept)
        yield body.STILL
      return routine
    monkeypatch.setattr(hc.ep, "procedure_skill", skill)
    body = NS(falls=0, step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
              true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=[],
              toe_stops=[], rise_stops=[], solves_again=[], face_turns=[], homes_turned=kept)
    life = NS(data=NS(time=5.0), body=body, tasks=NS(seq=0))
    monkeypatch.setattr(solve, "hand_life", lambda *a, life=life, **k: (life, None))
    for row in (hc.fly("place", 0), solve.hand_job("drawer", "station", None, noise="t")):
      assert row.get("homesTurned") == (kept or None) and ("homesTurned" in row) == bool(kept)
