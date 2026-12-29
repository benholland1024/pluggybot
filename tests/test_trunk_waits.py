"""A body coming up waits for a trunk something holds down
(`reach.TRUNK_HELD_RAD`; SimNotes, "A stand asked with the head under a shelf
board"): its head under a board, the posture its legs are held at rose on past
the trunk, and it fell."""

import json

import numpy as np
import pytest

from pluggybot.evaluation.attempts import trunk_waited
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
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
  m = NS(reach=NS(), draw_ins=[], trunk_waits=[])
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


HELD_S, BUDGET_S = 0.3, 0.1


def _held_for(m, seconds):
  """`m`'s reach says its ramps stand still for a held trunk for `seconds`
  from now: the time that began."""
  t0 = float(m.data.time)

  def on_step(_):
    m.reach.trunk_held = float(m.data.time) - t0 < seconds - 1e-9
  m.reach.trunk_held, m.reach.on_step = True, on_step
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
  t0 = _held_for(m, HELD_S)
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
  t0 = _held_for(m, HELD_S)
  standing.run(m.to_walk_routine())
  assert m.legs == "walk"
  assert float(m.data.time) - t0 == pytest.approx(HELD_S + BUDGET_S, abs=0.02)


def test_a_looks_wait_stands_still_while_the_trunk_is_held():
  from types import SimpleNamespace as NS
  from pluggybot.humanoid import body as hb
  from test_hands import _bare_reach
  body, r = object.__new__(hb.HumanoidBody), _bare_reach()
  body._d = NS(time=1.0)
  body.mission = NS(to_stand_routine=lambda: iter(()), reach=r, last_motion_t=0.0,
                    over_returns=(1.0, [], [], (0.0, 0.0)), peer_returns=None, look_peers=None)
  r._posture_held, r._held_down = lambda: False, 0.0
  held, waited = [6.05], []

  def hold(seconds):
    waited.append(seconds)
    still = min(seconds, held[0])
    held[0] -= still
    r._held_down += still
    return iter(())
  body.hold_routine = hold
  for _ in body.gaze_routine(0.25):
    pass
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
  r.trunk_held = True
  assert run(rc.SETTLE_S + 2 * rc.POSTURE_WAIT_S + rc.BLOCKED_S)
  r.trunk_held = False
  assert run(rc.POSTURE_WAIT_S - 2 * dt)
  assert not run(rc.BLOCKED_S + 5 * dt)
  assert (r.phase["left"] != "carry") == bool(miss)


def test_the_waits_are_in_the_rows_both_flyers_write(monkeypatch, tmp_path):
  """Lost there, a flight that waited would read as one that did not."""
  from pathlib import Path
  from types import SimpleNamespace as NS
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc
  waits, want = [{"t": 1.0, "s": 0.5, "rise": 0.5}], {"times": 1, "s": 0.5, "rise": 0.5,
                                                     "at": [[1.0, 0.5]]}

  def attempt(task, flown, *_, **__):
    for _ in flown(NS(trunk_waits=waits)):
      pass
    return {}
  monkeypatch.setattr(hc, "facts", dict)
  monkeypatch.setattr(hc, "compiled", lambda job, k: None)
  monkeypatch.setattr(hc.ep, "procedure_skill", lambda *a: lambda body: iter(()))
  monkeypatch.setattr(hc.at, "attempt", attempt)
  assert hc.fly("drawer", 0)["trunkWaited"] == want

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}

  def ran(routine):
    routine.close()
    return run
  body = NS(falls=0, step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
            true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=waits)
  life = NS(data=NS(time=5.0), body=body, tasks=NS(seq=0))
  monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  assert solve.hand_job("drawer", "station", None, noise="t")["trunkWaited"] == want
