"""#837: a look at the pre-grasp (#627) takes no posture on whose way the arm
could not keep a loaded hand where it waits (`Reach._strays`): sent there, the
arm on its stops as the trunk went, the hand turned over with what it held. A
procedure's look alone, its hand holding something; with no posture left the
hand goes in from the one held; each such look is a record (`look_holds`), and
one that leaves nothing out is the look it was, bit for bit. SimNotes, "A loaded
hand its arm could not keep waiting"."""

import copy
import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import StubBody
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal

from test_reach_swing import OWN_SIDE, _floor
from test_reach_trunk import SQUARE

#: A level set-down at a shelf's upper board, and the arm waiting short of it,
#: its elbow all but on its stop (2.05 rad).
GOAL = HandGoal(np.array([0.42, 0.20, 1.05]), SQUARE, 1.0)
WAITS = np.array([-0.15, 0.24, -0.02, 1.99, -0.57, 1.81])
#: The posture held; a bow this arm cannot keep its hand out of (10.8 cm, 28 deg
#: at the first point past); and a turn of the waist it can.
HERE, BOW, TURN = (0.0, 0.0, 0.0), (-0.16, 0.3, math.radians(15)), (0.0, 0.0, math.radians(15))


def _at_its_look(reach, postures, goal=GOAL, held=True, verb=True):
  """`reach`'s left hand waiting at its pre-grasp for `goal`, which may take
  `postures`: what the arms' loop leaves as it looks."""
  reach.hold_posture(*HERE)
  g = reach.grippers["left"]
  g.shut_asked, g.gap, g.gap_mean, g.squeeze = held, 0.03, 0.03, 100.0
  assert g.held() is held
  reach.q_cmd["left"] = WAITS.copy()
  reach.self_model.pose(np.where(np.isnan(reach.sensed), 0.0, reach.sensed), np.array([0.0, 0.0, -1.0]))
  reach.self_model._set_arm("left", WAITS)
  reach.goal["left"], reach.cmd["left"] = goal, HandGoal(*reach.self_model.grip_pose("left"), 1.0)
  reach.allowed["left"], reach.left["left"], reach.looks["left"] = list(postures), [], 0
  reach.far_for["left"], reach.seen_at["left"] = 0.0 if verb else None, None
  reach.look_holds.clear()
  return reach


@pytest.fixture(scope="module")
def floor():
  return _floor()


@pytest.fixture
def asked(floor, monkeypatch):
  """The postures `_strays` is asked of, in turn."""
  out, real = [], floor._strays
  monkeypatch.setattr(floor, "_strays", lambda side, p_, *a: out.append(tuple(p_)) or real(side, p_, *a))
  return out


def _misses(monkeypatch, miss):
  """The waiting arm's solves answer `miss(k)`, (m, rad) off at the k-th point
  of the body's way; the model's `qpos` at each, listed."""
  sm, at = rc.swing_model(), []

  def solve(side, pos, rot):
    at.append(sm.d.qpos.copy())
    return (sm.q[sm.arm[side]].copy(), *miss(len(at) - 1))
  monkeypatch.setattr(sm, "solve", solve)
  return at


def test_a_loaded_look_takes_no_posture_on_whose_way_its_arm_loses_the_hands_place(floor):
  """The arm on its elbow's stop cannot follow the bow: that posture is left
  out, for the next that keeps the hand or, with none, the one held -- and
  the record says which, how far off and when. An empty hand takes it."""
  assert not _at_its_look(floor, [BOW], held=False)._look("left")
  assert tuple(floor.posture) == BOW and floor.look_holds == []
  assert _at_its_look(floor, [BOW])._look("left") and tuple(floor.posture) == HERE
  (said,) = floor.look_holds
  (out,) = said["out"]
  assert (said["side"], said["took"]) == ("left", None) and said["t"] == round(float(floor.d.time), 3)
  assert out["posture"] == [round(v, 3) for v in BOW] and 0.0 < out["s"] < 1.0
  assert out["cm"] > 100 * rc.STRAY_M or out["deg"] > math.degrees(rc.STRAY_ROT)
  assert not _at_its_look(floor, [BOW, TURN])._look("left") and tuple(floor.posture) == TURN
  assert [(len(h["out"]), h["took"]) for h in floor.look_holds] == [(1, [round(v, 3) for v in TURN])]
  # ...what keeps the hand is taken as ever, and says nothing
  assert not _at_its_look(floor, [TURN])._look("left") and tuple(floor.posture) == TURN
  assert floor.look_holds == []


def test_the_bounds_lie_between_what_turned_the_thing_over_and_what_did_not():
  """As foretold: 16-42 cm and 36-107 deg, and 5.1 cm and 8 deg at most."""
  assert 0.051 < rc.STRAY_M < 0.16
  assert math.radians(8) < rc.STRAY_ROT < math.radians(36)


@pytest.mark.parametrize("m, rad, out", [
  (rc.STRAY_M - 1e-6, rc.STRAY_ROT - 1e-6, False), (rc.STRAY_M + 1e-6, 0.0, True),
  (0.0, rc.STRAY_ROT + 1e-6, True)])
def test_a_posture_is_left_out_just_past_either_bound_and_not_just_under(floor, monkeypatch, m, rad, out):
  _misses(monkeypatch, lambda k: (m, rad))
  assert _at_its_look(floor, [BOW])._look("left") is out
  assert len(floor.look_holds) == out


def test_the_first_point_past_a_bound_ends_the_check(floor, monkeypatch):
  at = _misses(monkeypatch, lambda k: (0.2 if k == 3 else 0.0, 0.0))
  assert _at_its_look(floor, [BOW])._look("left")
  assert len(at) == 4
  assert floor.look_holds[0]["out"][0] == {"posture": [round(v, 3) for v in BOW], "cm": 20.0,
                                           "deg": 0.0, "s": round(3 * rc.SWING_DT, 2)}


def test_the_arm_is_solved_on_from_its_command_for_where_the_hand_waits(floor, monkeypatch):
  """...each point from where the last left it, as the arms' loop solves it;
  never from the posture's own arm, which may be another pose of it."""
  _at_its_look(floor, [BOW])
  sm, starts, waits = rc.swing_model(), [], floor.cmd["left"]

  def solve(side, pos, rot):
    assert pos is waits.pos and rot is waits.rot
    starts.append(sm.q[sm.arm[side]].copy())
    sm._set_arm(side, starts[-1] + 0.001)
    return sm.q[sm.arm[side]].copy(), 0.0, 0.0
  monkeypatch.setattr(sm, "solve", solve)
  assert floor._strays("left", BOW, WAITS + 0.1, floor._lean()) is None
  assert len(starts) > 3
  np.testing.assert_allclose(starts, [WAITS + 0.001 * k for k in range(len(starts))], atol=1e-12)


def test_a_posture_is_asked_once_a_look(floor, asked):
  """...though the pass without slack comes to it again; the next asks afresh."""
  for n in (1, 2):
    assert (_at_its_look(floor, [BOW]) if n == 1 else floor)._look("left")
    assert asked == [BOW] * n and len(floor.look_holds) == n


@pytest.mark.parametrize("who", [dict(held=False), dict(verb=False)])
def test_an_empty_hand_and_the_loops_own_reach_never_ask(floor, asked, who):
  assert not _at_its_look(floor, [BOW], **who)._look("left")
  assert tuple(floor.posture) == BOW and asked == [] and floor.look_holds == []


def test_the_posture_held_is_never_left_out(floor, monkeypatch):
  monkeypatch.setattr(floor, "_strays", lambda *a: pytest.fail("the posture held was asked"))
  assert _at_its_look(floor, [HERE], goal=OWN_SIDE)._look("left")
  assert floor.look_holds == [] and floor.left["left"] == []


@pytest.mark.parametrize("posture, by", [(BOW, 1), ((-0.16, 0.0, math.radians(15)), 0), (TURN, 2)])
def test_the_body_goes_by_what_changes_never_by_a_pitch_that_hardly_does(floor, monkeypatch, posture, by):
  """Its place and its lean follow the pitch, the height where the pitch hardly
  changes, the waist where neither does -- by a hundredth of a radian of pitch
  the body was at its end at the first point, a miss foretold that no flight
  had."""
  _at_its_look(floor, [posture])
  monkeypatch.setattr(floor.stand, "posture", np.array([0.002, 0.01]) + floor.trim)
  start = (0.002, 0.01, 0.0)
  at = _misses(monkeypatch, lambda k: (0.0, 0.0))
  assert floor._strays("left", posture, WAITS, floor._lean()) is None
  clock = rc.swing_clock(start[:2], posture, 0.0, 0.0, WAITS, [], floor.every * floor.m.opt.timestep)
  assert len(at) == len(clock)
  a, b, waist = floor.self_model.d.qpos, at[-1], rc.swing_model().qadr[rc.swing_model().waist]
  for q, (_, *cmd, _) in zip(at, clock):
    f, fh = (rc._progress(cmd[k], start[k], posture[k]) for k in (by, 0))
    np.testing.assert_allclose(q[:2], a[:2] + (b[:2] - a[:2]) * f, atol=1e-12)
    np.testing.assert_allclose(q[2], a[2] + (b[2] - a[2]) * fh, atol=1e-12)
    np.testing.assert_allclose(q[3:7], rc._slerp(a[3:7], b[3:7], f), atol=1e-12)
    assert q[waist] == cmd[2]


def test_a_look_that_leaves_nothing_out_is_the_look_it_was_bit_for_bit(monkeypatch):
  """Asked, the check leaves everything the flight goes on from as it was: the
  arms' model of itself, the planner's and its kept statues, the commands, the
  record, and every draw after it."""
  def look(ask):
    reach = _at_its_look(_floor(), [TURN])
    if not ask:
      monkeypatch.setattr(reach.grippers["left"], "held", lambda: False)
    n = []
    real = reach._strays
    monkeypatch.setattr(reach, "_strays", lambda *a: n.append(1) or real(*a))
    said = reach._look("left")
    sm, pm = reach.self_model, reach._planner_model()
    seen = [said, reach.look_holds, reach.kept_state(), sm.q.tolist(), sm.d.qpos.tolist(), sm.d.xpos.tolist(),
            pm.q.tolist(), pm.d.qpos.tolist(), pm.d.xpos.tolist(), reach.d.ctrl.tolist(),
            {k: repr(v) for k, v in pm.statues.items()}]
    for _ in range(30):
      reach.stand.step()
      reach.step()
      mujoco.mj_step(reach.m, reach.d)
    return len(n), copy.deepcopy(seen), [reach.kept_state(), reach.d.qpos.tolist(), reach.d.ctrl.tolist()]
  (n0, was, went), (n1, is_, goes) = look(False), look(True)
  assert (n0, n1) == (0, 1), "the premise: the second was asked"
  assert is_ == was and goes == went


def test_the_check_reads_the_robots_model_of_itself_never_the_simulators_truth(floor):
  """Its answer is the same with the simulated body thrown elsewhere."""
  _at_its_look(floor, [BOW])
  lean = floor._lean()
  was = floor._strays("left", BOW, WAITS, lean)
  kept = floor.d.qpos.copy()
  floor.d.qpos[:3] += (1.0, 2.0, 0.5)
  floor.d.qpos[7:] = 0.0
  mujoco.mj_forward(floor.m, floor.d)
  try:
    assert was is not None and floor._strays("left", BOW, WAITS, lean) == was
  finally:
    floor.d.qpos[:] = kept
    mujoco.mj_forward(floor.m, floor.d)


def test_a_body_with_no_arm_keeps_no_such_record():
  assert not StubBody.look_holds and hm.SIDES
