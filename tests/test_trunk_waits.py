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
  r.standing, r.trim = True, np.zeros(2)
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
