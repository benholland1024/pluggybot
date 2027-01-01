"""A body coming up waits for a trunk something holds down
(`reach.TRUNK_HELD_RAD`; SimNotes, "A stand asked with the head under a shelf
board"): its head under a board, the posture its legs are held at rose on past
the trunk, and it fell."""

import json

import numpy as np
import pytest

from pluggybot.evaluation.attempts import trunk_waited
from pluggybot.humanoid import arms
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.mission import FloorShare
from pluggybot.humanoid.policy import SETTLED

from test_reach_swing import _floor

BOW = (-0.10, 0.60)


@pytest.fixture(scope="module")
def _reach():
  return _floor()


@pytest.fixture
def body(_reach, monkeypatch):
  """The robot bowed and asked to stand, its trunk's pitch as a test puts it:
  `body(deeper)` rad deeper than the pitch it is held at."""
  r = _reach
  # ...a trim on, as a stand carries: the pitch SHOWN is not the pitch held
  r.standing, r.trim = True, np.array([0.0, 0.1])
  r.hold_posture(0.0, 0.0)
  r.stand.ask(0.0, 0.0)
  r.stand.posture = np.array(BOW)
  told: list[dict] = []
  monkeypatch.setattr(r, "on_trunk_held", told.append)

  def put(deeper: float):
    monkeypatch.setattr(r, "posture_now", lambda: np.array([0.0, r.held_pitch() + deeper, 0.0]))
    return r
  put.told = told
  yield put
  r.trunk_held, r._held_down, r._held_told, r.pace = False, 0.0, None, 1.0
  r.trim = np.zeros(2)
  r.stand.ask(0.0, 0.0)
  r.stand.posture = np.zeros(2)


def _tick(r, n: int = 1) -> float:
  for _ in range(n):
    r._take_pace(rc.EVERY_S)
  return r.pace


def test_the_ramps_stand_still_past_the_line_and_go_on_under_it(body):
  assert _tick(body(0.14)) == 1.0 and not body.told
  assert _tick(body(0.16)) == 0.0
  assert _tick(body(0.14)) == 1.0
  assert _tick(body(-0.40)) == 1.0          # ...a trunk behind on its way down


def test_only_a_body_coming_up_waits(body):
  """Down, a trunk deeper than asked is not held; in, there is no ramp to hold."""
  r = body(0.40)
  for goal, waits in (((0.0, 0.0), True), ((BOW[0], 0.3), True), ((0.0, BOW[1]), True),
                      ((-0.15, BOW[1]), False), ((BOW[0], 0.8), False), ((0.0, 0.8), False), (BOW, False)):
    r.stand.ask(*goal)
    assert (_tick(r) == 0.0) == waits, goal
  r.stand.ask(0.0, 0.0)
  r.standing = False                        # ...nor where the walker has the legs
  assert _tick(r) == 1.0


def test_one_rise_waits_ten_seconds_at_most_however_often_it_let_go(body):
  """The time adds up over a rise and begins again once the posture is in:
  begun again at every dip under the line, it would never run out."""
  n = round(rc.TRUNK_HELD_S / rc.EVERY_S)
  assert _tick(body(0.40), n // 2) == 0.0
  assert _tick(body(0.0), 5) == 1.0
  assert _tick(body(0.40), n - n // 2) == 0.0
  assert _tick(body(0.40)) == 1.0           # ...run on as they did before the rule
  assert _tick(body(0.0), 5) == 1.0 and _tick(body(0.40), 5) == 1.0
  r = body(0.40)
  r.stand.posture = np.zeros(2)
  _tick(r)
  r.stand.posture = np.array(BOW)
  assert _tick(r) == 0.0
  row = trunk_waited(body.told)
  assert (row["times"], row["rise"]) == (3, pytest.approx(rc.TRUNK_HELD_S))
  assert row["s"] == pytest.approx(rc.TRUNK_HELD_S + rc.EVERY_S)
  assert [s for _, s in row["at"]] == pytest.approx([5.0, 5.0, rc.EVERY_S])


def test_a_restart_carries_the_time_already_waited(body):
  r = body(0.40)
  _tick(r, 300)
  kept = json.loads(json.dumps(r.kept_state()))
  r._held_down, r.pace = 0.0, 1.0
  r.restore_kept(kept)
  assert r._held_down == pytest.approx(3.0) and r.pace == 0.0
  assert _tick(r, 700) == 0.0 and _tick(r) == 1.0
  del kept["reach"]["_held_down"]           # ...a save from before it
  fresh = rc.Reach(r.m, r.d, r.stand)
  fresh.restore_kept(kept)
  assert fresh._held_down == 0.0


def test_a_hand_at_its_pre_grasp_waits_while_the_trunk_is_held(body):
  """`_ramps_done` reads a pace under 1 as the OTHER hand's pull holding the
  body back, which a hand does not wait out: this wait it does."""
  r = body(0.40)
  _tick(r)
  assert not r._ramps_done()
  r = body(0.0)
  _tick(r)
  r.pace = 0.5                              # ...its balance's (#763)
  assert r._ramps_done()


def test_a_pull_is_marked_slowed_by_its_balance_alone(body, monkeypatch):
  """#763's mark leaves the body held where it has got to as the pull ends."""
  r = body(0.40)
  room = {"m": 0.12}
  monkeypatch.setattr(r, "_room", lambda held, dt: (0.10, room["m"]))
  monkeypatch.setattr(r.grippers["left"], "held", lambda: True)
  r.phase["left"], r.pulls["left"] = "carry", {"verb": True, "pull": {"gripped": True}}
  try:
    assert _tick(r) == 0.0 and r.tied["left"] and not r.pulls["left"].get("slowed")
    room["m"] = 0.05
    assert _tick(r) == 0.0 and r.pulls["left"]["slowed"]
  finally:
    r.phase["left"], r.pulls["left"], r._com_was = "rest", None, []
    r.tied = {s: False for s in hm.SIDES}


def test_a_flown_bodys_waits_reach_its_rows(monkeypatch):
  """Wired at boot and again after a stand-up, which builds its reach afresh."""
  from types import SimpleNamespace as NS
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=NS(), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, press_stops=[],
         eased_arrivals=[],
         rise_stops=[], drawn_stops=[], solves_again=[])
  HumanoidMission._wire_draw(m)
  m.reach.on_trunk_held({"t": 1.0, "s": 0.02, "rise": 0.02})
  assert trunk_waited(m.trunk_waits) == {"times": 1, "s": 0.02, "rise": 0.02, "at": [[1.0, 0.02]]}


def test_a_wait_the_balance_makes_spends_none_of_the_rules(body, monkeypatch):
  """A hand closed on a lid with no room left has the ramps at 0 already: the
  rule says nothing there and keeps its whole time for when the hand lets go
  (review 1: it was spent before the rule had held anything)."""
  r = body(0.40)
  shut = [True]
  monkeypatch.setattr(r, "_room", lambda held, dt: (0.10, 0.0))
  monkeypatch.setattr(r.grippers["left"], "held", lambda: shut[0])
  r.phase["left"], r.pulls["left"] = "carry", {"verb": True, "pull": {"gripped": True}}
  n = round(rc.TRUNK_HELD_S / rc.EVERY_S)
  try:
    assert _tick(r, n) == 0.0
    assert not r.trunk_held and r._held_down == 0.0 and not body.told
    shut[0] = False
    assert _tick(r, n) == 0.0 and r.trunk_held
    assert _tick(r) == 1.0
  finally:
    r.phase["left"], r.pulls["left"], r._com_was = "rest", None, []
    r.tied = {s: False for s in hm.SIDES}


def test_the_time_waited_is_forgotten_once_the_walker_has_the_legs(body):
  r = body(0.40)
  n = round(rc.TRUNK_HELD_S / rc.EVERY_S)
  _tick(r, n // 2)
  r.standing = False
  _tick(r)
  r.standing = True
  assert _tick(r, n) == 0.0 and _tick(r) == 1.0


def test_a_ramp_within_its_settle_is_not_coming_up(body):
  r = body(0.40)
  dh, dp = 0.5 * SETTLED
  for goal, up in (((BOW[0], BOW[1] - dp), False), ((BOW[0] + dh, BOW[1]), False),
                   ((0.0, BOW[1] + dp), True)):
    r.stand.ask(*goal)
    assert r._coming_up() == up, goal


HELD_S, BUDGET_S = 0.3, 0.2


def _held_midway(m):
  """`m`'s reach says its ramps stand still for a held trunk for `HELD_S`,
  from half of `BUDGET_S` on: now. Midway, so that a clock begun again at a
  hold is not one that stood still."""
  t0 = float(m.data.time)

  def on_step(_):
    m.reach.trunk_held = 0.0 <= float(m.data.time) - t0 - BUDGET_S / 2 < HELD_S - 1e-9
  m.reach.on_step = on_step
  return t0


@pytest.fixture
def standing(monkeypatch):
  """A body on a bare floor, its waits for a posture `BUDGET_S` long."""
  import test_humanoid_body as th
  from pluggybot.body import body_for
  from pluggybot.humanoid import body as hb
  from pluggybot.humanoid import mission as hmi
  monkeypatch.setattr(hb, "STAND_BACK_S", BUDGET_S)
  monkeypatch.setattr(hmi, "STAND_BACK_S", BUDGET_S)
  body = body_for(*th._floor())
  yield body
  body.close()


def test_a_withdraws_wait_stands_still_while_the_trunk_is_held(standing):
  """Its 4 s ended inside the rule's 10: the next verb began with the head
  still under the board (review 1, by a flight)."""
  import test_humanoid_body as th
  m = standing.mission
  m.reach = th._Homing(0, th._opened(m.reach.grippers))
  m.reach._posture_held = lambda: False
  t0 = _held_midway(m)
  assert standing.run(standing.release_routine("left")) == "home"
  assert float(m.data.time) - t0 == pytest.approx(HELD_S + BUDGET_S, abs=0.02)


@pytest.mark.parametrize("wait", ["settle", "posture"])
def test_a_walks_hand_over_stands_still_while_the_trunk_is_held(standing, monkeypatch, wait):
  """Both its waits: the walker given the legs on a trunk held at 54 deg is
  past the fall watch's line at once."""
  import test_humanoid_body as th
  m = standing.mission
  m.reach = th._Out(th._opened(m.reach.grippers), (), [], lambda: float(m.data.time))
  if wait == "settle":
    monkeypatch.setattr(type(m.stand), "settled", property(lambda self: False))
  else:
    m.reach._posture_held = lambda: False
  t0 = _held_midway(m)
  standing.run(m.to_walk_routine())
  assert m.legs == "walk" and m.held_s == pytest.approx(HELD_S, abs=0.02)
  assert float(m.data.time) - t0 == pytest.approx(HELD_S + BUDGET_S, abs=0.02)


def test_a_get_up_leaves_no_held_time_behind():
  """Its reach is not stepped, so its word of a held trunk is an old one."""
  from types import SimpleNamespace as NS
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(legs="stand", held_s=0.0, reach=NS(trunk_held=True), model=NS(opt=NS(timestep=0.005)))
  assert HumanoidMission._trunk_held_step(m) and m.held_s == 0.005
  m.legs = "getup"
  assert not HumanoidMission._trunk_held_step(m) and m.held_s == 0.005


def yield_all(routine):
  try:
    while True:
      next(routine)
  except StopIteration as end:
    return end.value


@pytest.mark.parametrize("sensors", ["lidar", "cameras"])
def test_a_looks_wait_stands_still_while_the_trunk_is_held(sensors):
  """...with no LIDAR too, where a bow into a room its D435 did not see is held
  first (#837): the wait is the same one."""
  from types import SimpleNamespace as NS
  from pluggybot.humanoid import body as hb
  from test_hands import _bare_reach
  body, r = object.__new__(hb.HumanoidBody), _bare_reach()
  body._d = NS(time=1.0)
  body.mission = NS(to_stand_routine=lambda: iter(()), reach=r, last_motion_t=0.0,
                    over_returns=(1.0, [], [], (0.0, 0.0)), peer_returns=None, look_peers=None,
                    sensors=sensors, net=False, head_kind="lidar", look_scan=lambda: None,
                    look_picture=None)
  r._posture_held, r._held_down = lambda: False, 0.0
  held, waited = [6.05], []

  def hold(seconds):
    waited.append(seconds)
    still = min(seconds, held[0])
    held[0] -= still
    r._held_down += still
    return iter(())
  body.hold_routine = hold
  said = yield_all(body.gaze_routine(0.25))
  assert said == (None if sensors == "lidar" else {"asked": 0.25, "bow": 0.0, "unseen": True})
  assert r.postures == [(0.0, 0.25 if sensors == "lidar" else 0.0, 0.0)]
  assert sum(waited) == pytest.approx(6.05 + hb.GAZE_WAIT_S, abs=1.5 * hb.GRIP_READ_S)


@pytest.mark.parametrize("move", ["carry", "pull"])
@pytest.mark.parametrize("miss", [0.0, 0.05], ids=["reached", "missed"])
def test_a_moved_hands_wait_for_its_posture_stands_still_with_it(monkeypatch, move, miss):
  """The hand waits on (`settling`), and one its arm cannot put there is not
  yet out of reach (`coming`): given up at 4 s, it went on with the body
  held part-way, which rose under it later."""
  from test_hands import _bare_reach, _out_hand
  monkeypatch.setattr(rc, "POSTURE_WAIT_S", 0.5)
  dt, h, rot, up = 0.01, np.array([0.30, 0.20, 0.95]), np.eye(3), np.array([0.0, 0.0, 1.0])
  r = _bare_reach()
  _out_hand(r, h, rot)
  r.force = {s: np.zeros(3) for s in hm.SIDES}
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), miss, 0.0)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(): None
  r.posture_now = lambda: np.array([-0.05, 0.1, 0.2])
  r.grip_now = lambda side: (h.copy(), rot)
  if move == "pull":
    r.phase["left"] = "hold"
    r.path_for = lambda side, poses, rot=None: (0.0, 0.0, 0.0)
    r._posture_held = lambda: True
    assert r.pull("left", up, 10.0, 0.2)
  r.pulls["left"]["postured"] = 0.0
  r._posture_held = lambda: False
  tick = {"carry": r._held, "pull": r._pulled}[move]

  def run(seconds):
    for _ in range(round(seconds / dt)):
      if r.phase["left"] == "carry":
        tick("left", dt, h, rot)
    return r.phase["left"] == "carry" and np.allclose(r.cmd["left"].pos, h) and not r._off["left"]
  assert run(rc.POSTURE_WAIT_S / 2)
  r.trunk_held = True                       # ...half its time gone: begun again, it reads longer
  assert run(rc.SETTLE_S + 2 * rc.POSTURE_WAIT_S + rc.BLOCKED_S)
  r.trunk_held = False
  assert run(rc.POSTURE_WAIT_S / 2 - 2 * dt)
  assert not run(rc.BLOCKED_S + 5 * dt)
  assert (r.phase["left"] != "carry") == bool(miss)


@pytest.mark.parametrize("hold", [None, 0.0, 1.0])
def test_a_press_that_tips_the_body_ends_its_carry_when_it_did(hold):
  """#782's guard counts from `POSTURE_WAIT_S` after the ask, held trunk or
  not: standing still with the hand's clock, it let the press go on for the
  whole hold; counting in the hold, it ended the carry before its time
  (review 2)."""
  import test_force_move as tf
  dt = 0.01
  r, _ = tf._pressed_down(1.5 * rc.HOME_TIP_NM / tf.PRESS_AT_M)
  r.pulls["left"].update(postured=0.0, began=(0.0, 0.0, 0.0), held_here=True)
  r._posture_held = lambda: False
  t = 0.0
  while r.phase["left"] == "carry" and t < 20.0:
    r.trunk_held = hold is not None and hold <= t < hold + rc.TRUNK_HELD_S
    r._held("left", dt, tf.H, np.eye(3))
    r.pulls = arms.value_back(json.loads(json.dumps(arms.kept_value(r.pulls))))  # ...a restart's
    t += dt
  assert r.phase["left"] == "blocked"
  assert t == pytest.approx(rc.POSTURE_WAIT_S + rc.HOME_TIP_S, abs=0.03)


def test_a_new_posture_asked_after_a_hold_has_its_own_time():
  from test_hands import _bare_reach
  r, st = _bare_reach(), {"t": 1.0, "postured": 0.0}
  r.trunk_held = True
  r._posture_clock(st, 3.0)
  st["t"] = rc.POSTURE_WAIT_S + 2.0
  st = arms.value_back(json.loads(json.dumps(arms.kept_value(st))))   # ...a restart's
  assert r._posture_due(st)
  st["postured"] = 1.0
  assert not r._posture_due(st)


def test_the_waits_are_in_the_rows_both_flyers_write(monkeypatch, tmp_path):
  """Lost there, a flight that waited would read as one that did not."""
  from pathlib import Path
  from types import SimpleNamespace as NS
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc
  waits, want = [{"t": 1.0, "s": 0.5, "rise": 0.5}], {"times": 1, "s": 0.5, "rise": 0.5,
                                                     "at": [[1.0, 0.5]]}

  def attempt(task, flown, *_, **__):
    for _ in flown(NS(trunk_waits=waits, toe_stops=[], hand_eased={}, press_stops=[],
                      eased_arrivals=[],
                      rise_stops=[], drawn_stops=[], solves_again=[], face_turns=[],
                      half_turns={"kept": 1}, full_outs={"ways": 2},
                      places_carried={}, moves_carried={}, face_held={}, sway_m=0.0)):
      pass
    return {}
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter(()))
  monkeypatch.setattr(hc.at, "attempt", attempt)
  row = hc.fly("drawer", 0)
  assert row["trunkWaited"] == want and row["halfTurns"] == {"kept": 1}
  assert row["fullOuts"] == {"ways": 2}

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}
  share = FloorShare()
  share.restore_kept({"share": 0.02, "n": 90, "used": 12, "taken": 340})
  mark = share.mark()

  def ran(routine):
    routine.close()
    return run
  body = NS(falls=0, head_kept=[{"t": 4.0}], lean_walks=[{"t": 5.0}], searches_opened=[{"t": 6.0}], step_hooks=[],
            run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
            true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=waits,
            toe_stops=[], hand_eased={}, press_stops=[], eased_arrivals=[], rise_stops=[], drawn_stops=[],
            solves_again=[], face_turns=[],
            half_turns={"kept": 1},
            full_outs={"ways": 2}, homes_turned={}, second_ways={"secondWays": [[1.0, "asked"]]},
            lifts_kept=[{"t": 1.0}], lifts_near=[{"t": 2.0}], floor_share=mark, low_kept=[{"t": 3.0}],
            places_carried={}, moves_carried={}, face_held={}, sway_m=0.0, hung_s=7.25, middle_m=0.0, walls_paid=[])
  life = NS(data=NS(time=5.0), body=body, tasks=NS(seq=0))
  body.hand_eased = {}
  monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
  monkeypatch.setattr(solve, "_Record", lambda life: NS(error=lambda: (0.0, 0.0), verbs=[],
                                                        touches=[], more=0))
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  row = solve.hand_job("drawer", "station", None, noise="t")
  assert row["trunkWaited"] == want
  assert row["halfTurns"] == {"kept": 1} and row["liftsKept"] == [{"t": 1.0}]
  assert row["liftsNear"] == [{"t": 2.0}]
  assert row["fullOuts"] == {"ways": 2} and row["secondWays"] == [[1.0, "asked"]]
  assert row["floorShare"] == mark == {"share": 0.02, "frames": 90, "used": 12, "points": 340}
  assert row["lowKept"] == [{"t": 3.0}] and row["headKept"] == [{"t": 4.0}]
  assert row["leanWalks"] == [{"t": 5.0}] and row["searchesOpened"] == [{"t": 6.0}]
  body.low_kept = body.head_kept = body.lean_walks = body.searches_opened = []
  # ...but how long it hung by an arm in every row, 0.0 where it never did
  assert row["hungS"] == 7.25
  # ...and how far its count by the middle of its soles parted, where it did
  assert "middleCm" not in row
  body.middle_m = 0.0417
  assert solve.hand_job("drawer", "station", None, noise="t")["middleCm"] == 4.2
  # ...and what its walls paid back, where they did
  assert "wallsPaid" not in row
  body.walls_paid = [{"t": 7.0, "by": [{"wall": "+x", "at": [27.38, 1.2], "cm": 6.1}]}]
  assert solve.hand_job("drawer", "station", None, noise="t")["wallsPaid"] == body.walls_paid
  body.hung_s = body.middle_m = 0.0
  plain = solve.hand_job("drawer", "station", None, noise="t")
  assert not {"lowKept", "headKept", "leanWalks", "searchesOpened"} & set(plain) and plain["hungS"] == 0.0


@pytest.mark.parametrize("move", ["drive", "step"])
def test_a_walk_leaves_a_held_trunks_wait_out_of_its_clocks(monkeypatch, move):
  """Its legs' hand-over stood 10 s for the trunk, and the drive read
  "stalled, no progress" at 12 s with 2 cm gone, the step "out of time"
  before its walk (review 2)."""
  import test_humanoid_body as th
  from pluggybot import navigator as nav
  from pluggybot.body import body_for
  from pluggybot.humanoid.policy import StandDriver
  hold, patience = 4.0, 3.0
  body = body_for(*th._floor())
  m = body.mission
  try:
    body.run(body.hold_routine(0.3))
    t0 = float(m.data.time)
    held = lambda: float(m.data.time) - t0 < hold  # noqa: E731
    take, settled = rc.Reach._take_pace, StandDriver.settled.fget

    def paced(self, dt):
      take(self, dt)
      self.trunk_held = held() and self.standing
    monkeypatch.setattr(rc.Reach, "_take_pace", paced)
    monkeypatch.setattr(StandDriver, "settled", property(lambda self: not held() and settled(self)))
    monkeypatch.setattr(type(m), "PROGRESS_MAP_GROWTH", False)
    monkeypatch.setattr(nav, "STAGNATION_S", patience)
    x, y, yaw = body.pose
    if move == "drive":
      assert body.run(m.drive_to_routine(x + 0.6 * np.cos(yaw), y + 0.6 * np.sin(yaw))), m.last_drive
    else:
      assert body.run(body.step_routine(0.15, patience=patience))["why"] == "stepped"
    assert float(m.data.time) - t0 > hold and m.held_s == pytest.approx(hold, abs=0.05)
  finally:
    body.close()
