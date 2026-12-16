"""The arm's solve where a joint stands on its stop (#820): `SelfModel.solve`
asks such a joint nothing past it and works the step out for the others.
Cut off only after the step was worked out, its turn was one the others had
already counted on: with the elbow folded to its stop the answers walked away
from a place the arm stood near, and one 10 ms tick then sent the shoulder
some 80 degrees (SimNotes, "A joint on its stop, left out of the step").
Each rule on the robot's model of itself, no physics.
"""

import numpy as np
import pytest

from pluggybot.humanoid import arms
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach
from test_reach_swing import _floor

#: A withdraw's first tick as it was recorded (49bb3fd6, `stock_shelf`, the
#: base's `start_4`): the body, the waist, the left arm (`hm.ARM`'s order),
#: its hand drawn 8 cm straight back at 2 mm a tick, level, its turn held.
BODY = np.array([-0.0863, 0.0029, 0.7238, 0.9884, -0.0063, 0.1519, -0.0061])
WAIST = 0.0004
ARM = np.array([-0.4685, 0.2232, -0.0275, 2.0531, -0.6712, 1.7813])
FROM, BACK_M, TICK_M = np.array([0.3938, 0.2045, 1.0384]), 0.078, 0.002
TURN = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
#: ...and an arm inside its ranges that nearly holds the place of its 37th
#: tick: 6.5 cm and 4.4 deg off.
NEAR = np.array([-0.2124, 0.2131, 0.0292, 2.0531, -0.3174, 1.7715])
#: An arm as it carries a can, and places `stock_shelf` asked for it before
#: the shop shelf's upper board (A46's draws), the jaws closing to the left:
#: two that only an arm turned over goes in at, its shoulder rolled past its
#: side -- at the first an arm at the side ends too, but waits 8 cm before it
#: turned over -- and one that an arm of either fold reaches from one crouch.
CARRYING = np.radians([9.0, 14.0, 0.0, 115.0, -16.0, 104.0])
SQUARE = arms.frame((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
CROSSED = arms.HandGoal(np.array([0.32797, 0.20553, 1.12362]), SQUARE, 1.0)
OVER = arms.HandGoal(np.array([0.35, 0.23856, 1.09221]), SQUARE, 1.0)
EITHER = arms.HandGoal(np.array([0.39, 0.185, 1.05]), SQUARE, 1.0)
#: `set_table`'s fork on its counter, the hand 30 deg below level, the arm
#: that asks for it and how the robot read itself standing (loop-1215's
#: table_3).
FORK = arms.HandGoal(np.array([0.4296, 0.195, 0.7684]),
                     np.array([[0.0, 0.866, -0.5], [-1.0, 0.0, 0.0], [0.0, 0.5, 0.866]]), 1.0)
FORK_FROM = np.array([0.0, 0.9, 0.0, 1.4, 0.0, 0.0])
FORK_LEAN = reach.Lean(com=-0.0131, dy=-0.006, turn=-0.0123, roll=0.0034)
#: ...and the least bent posture that reaches it.
FORK_BOW = (-0.16, 0.3, 0.0)
#: The shop shelf's can pushed on from its set-down (loop-1215's
#: garden_148713647, which fell): the body in its bow as the robot read it,
#: the left arm out over the top, and the place 15 cm back it is drawn to.
BOW = (-0.2, 0.55, 0.0)
BOWED = reach.Lean(com=0.0245, dx=0.0004, dy=-0.0062, turn=-0.0366, roll=0.0227, at=BOW,
                   held=(-0.1998, 0.5542, -0.0012))
SET_DOWN = np.array([-0.05, 2.5574, 0.262, 1.4759, -0.3415, 0.9572])
BACK = arms.HandGoal(np.array([0.3983, 0.2265, 1.0091]),
                     np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 1.0)


@pytest.fixture(scope="module")
def sm():
  return arms.SelfModel()


def _posed(sm, q_arm):
  sm.q[:], sm.d.qpos[:] = 0.0, 0.0
  sm.d.qpos[:7] = BODY
  sm.q[sm.waist] = sm.d.qpos[sm.qadr[sm.waist]] = WAIST
  sm._set_arm("left", q_arm)


def _off(sm, q_arm, pos):
  """How far `q_arm` leaves the grip from `pos` and `TURN`, m and rad."""
  sm._set_arm("left", q_arm)
  have_p, have_r = sm.grip_pose("left")
  return float(np.linalg.norm(pos - have_p)), float(np.linalg.norm(arms._rot_error(TURN, have_r)))


def test_a_hand_drawn_in_past_its_elbows_stop_goes_where_its_arm_comes_nearest(sm):
  """#820's withdraw, solved tick by tick as the arm's loop solves it: the
  place goes out of reach as the elbow stands on its stop. Before, the miss
  grew to 22 cm, and at the 37th tick the shoulder's pitch was sent 77
  degrees, 41 cm off. Now no tick sends a joint 5 degrees, and the hand stays
  as near as an arm can hold it."""
  _posed(sm, ARM)
  q, sent, missed = ARM, [], []
  for k in range(1, round(BACK_M / TICK_M) + 1):
    got, ep, _ = sm.solve("left", FROM - [TICK_M * k, 0.0, 0.0], TURN)
    sent.append(float(np.degrees(np.abs(got - q).max())))
    missed.append(ep)
    q = got
    if k == 37:
      near, _ = _off(sm, NEAR, FROM - [TICK_M * k, 0.0, 0.0])
      sm._set_arm("left", q)
  lo, hi = sm.ranges[sm.arm["left"]].T
  assert q[3] == hi[3] - arms.RANGE_MARGIN, "the elbow is not on its stop: the line tests nothing"
  assert max(sent) < 5.0, f"tick {int(np.argmax(sent)) + 1} sends a joint {max(sent):.0f} deg"
  assert missed[36] < near + 0.002, f"{100 * missed[36]:.1f} cm off where an arm is {100 * near:.1f}"
  assert max(missed) < 0.07


def _as_it_was(sm, side, pos, rot, iters):
  """The solve before #820 and #769, line for line; and how many of its
  steps would have turned a joint past the stop it stood on."""
  idx = sm.arm[side]
  lo, hi = sm.ranges[idx, 0] + arms.RANGE_MARGIN, sm.ranges[idx, 1] - arms.RANGE_MARGIN
  q = np.clip(sm.q[idx], lo, hi)
  sm._set_arm(side, q)
  past = 0
  for _ in range(iters):
    have_p, have_r = sm.grip_pose(side)
    e_p, e_r = pos - have_p, arms._rot_error(rot, have_r)
    if np.linalg.norm(e_p) < arms.IK_POS_TOL and np.linalg.norm(e_r) < arms.IK_ROT_TOL:
      break
    e, j = np.concatenate([e_p, arms.IK_ROT_WEIGHT * e_r]), sm.jacobian(side)
    j[3:] *= arms.IK_ROT_WEIGHT
    dq = j.T @ np.linalg.solve(j @ j.T + arms.IK_DAMPING ** 2 * np.eye(6), e)
    past += bool((((q >= hi) & (dq > 0.0)) | ((q <= lo) & (dq < 0.0))).any())
    q = np.clip(q + np.clip(dq, -arms.IK_STEP, arms.IK_STEP), lo, hi)
    sm._set_arm(side, q)
  return q, past


def test_a_solve_that_turns_no_joint_past_its_stop_is_the_one_it_was_to_the_bit(sm):
  """Only a step that a stop cuts off is worked out again: a solve with none
  ends on the joints it ended on before, bit for bit -- or every flight would
  part from its path for nothing (#769's bar). Asked as a tick asks: a hand
  held somewhere, told a place 2 cm off."""
  kept = 0
  for place in ((0.3, 0.25, 0.8), (0.35, 0.25, 0.9), (0.45, 0.25, 0.8)):
    _posed(sm, reach.seed("left", reach.SEEDS[2]))
    held, _ = _as_it_was(sm, "left", np.array(place), TURN, 80)
    for way in np.vstack([np.eye(3), -np.eye(3)]):
      pos = np.array(place) + 0.02 * way
      _posed(sm, held)
      was, past = _as_it_was(sm, "left", pos, TURN, 40)
      _posed(sm, held)
      now, *_ = sm.solve("left", pos, TURN)
      if not past:
        kept += 1
        assert now.tobytes() == was.tobytes(), f"{pos}: parted with no joint cut off"
  assert kept >= 12, f"only {kept} of 18 solves met no stop: pick the places again"


@pytest.fixture(scope="module")
def carrying():
  """A robot standing on a bare floor, its left arm as it carries a can."""
  fl = _floor()
  fl.q_cmd["left"] = CARRYING
  return fl


@pytest.mark.parametrize("place", (CROSSED, OVER), ids=("crossed", "turned over"))
def test_a_loaded_set_down_is_planned_in_the_grip_it_was_asked(carrying, place):
  """Held at their stops, the solves from an arm at the robot's side stay in
  its fold. The clip used to throw one across to an arm turned over, and that
  was how a plan found the one these places need: with none, it took the
  grip half a turn round, and a can in the hand was set down on its head.
  A plan has a start turned over (`PLAN_SEEDS`)."""
  found, goal, *_ = carrying._planned("left", place, reach.APPROACH_M, reach.REACH_POSTURES, True)
  assert found is not None
  assert np.array_equal(goal.rot, SQUARE), "the grip half a turn round: what it holds goes upside down"


def test_a_natural_arm_wins_over_one_turned_over_in_the_same_posture(carrying, monkeypatch):
  """The start turned over finds an arm where the others find none. Where one
  at the side reaches too, from the same posture, that one is the plan's: the
  nearest the arm as it is."""
  def rolled(start) -> float:
    monkeypatch.setitem(carrying.q_cmd, "left", start)
    found, *_ = carrying._planned("left", EITHER, reach.APPROACH_M, ((-0.16, 0.0, 0.0),), False)
    return float(np.degrees(found[2][1]))
  assert rolled(reach.seed("left", reach.PLAN_SEEDS[-1])) > 100.0, "only one fold reaches: the place tests nothing"
  assert abs(rolled(CARRYING)) < 45.0


def _apart(a, b) -> float:
  return float(np.degrees(np.abs(np.asarray(a) - np.asarray(b)).max()))


def test_a_planned_hand_waits_before_its_goal_in_the_arm_it_goes_in_with(carrying, monkeypatch):
  """A plan's two arms, 8 cm before its goal and at it, are one arm moved.
  Planned apart, the fork's was at the robot's side on the fork and over the
  top before it, 176 degrees off: the hand went in over the top, and the pull
  home stood the body up by an arm it did not have (the fork dropped 9 times
  in the table's 32, and 2 falls)."""
  monkeypatch.setitem(carrying.q_cmd, "left", FORK_FROM)
  monkeypatch.setattr(carrying, "_lean", lambda: FORK_LEAN)
  found, *_ = carrying._planned("left", FORK, reach.APPROACH_M, (FORK_BOW,), False)
  assert found is not None and _apart(found[1], found[2]) < 45.0


def test_a_posture_is_left_only_once_none_of_its_arms_is_one_arm(carrying):
  """At the first solve's two folds the posture's other arms come before
  another posture: the crouch reaches this set-down by an arm over the top at
  both ends. Left at the first, the plan took a bow of 32 degrees; 24 of 120
  set-downs did so."""
  crouch, bow = (-0.16, 0.0, 0.0), (-0.2, 0.55, 0.0)
  found, *_ = carrying._planned("left", CROSSED, reach.APPROACH_M, (crouch, bow), True)
  assert tuple(found[0]) == crouch, "the body bows for an arm the crouch has"
  assert min(found[1][1], found[2][1]) > reach.FOLD_RAD and _apart(found[1], found[2]) < 45.0


def test_an_arm_turned_over_as_far_as_it_goes_is_the_last_choice(carrying, monkeypatch):
  """The fork's bow has one arm for both ends, its shoulder's roll on its
  stop over the top, from which the hand cannot be drawn home. Beside a
  turned waist it is not the plan's; with nothing else, it is."""
  monkeypatch.setitem(carrying.q_cmd, "left", FORK_FROM)
  monkeypatch.setattr(carrying, "_lean", lambda: FORK_LEAN)
  turned = (0.0, 0.0, -float(np.radians(30)))

  def planned(*postures):
    return carrying._planned("left", FORK, reach.APPROACH_M, postures, False)[0]
  alone, beside = planned(FORK_BOW), planned(FORK_BOW, turned)
  assert np.degrees(alone[2][1]) > 170.0, "the bow has no such arm: the line tests nothing"
  assert tuple(beside[0]) == turned and np.degrees(beside[2][1]) < 45.0


STAND_Q = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])


def _bowed(carrying, monkeypatch):
  """The set-down's hand out, its body in the bow; where its hand is."""
  monkeypatch.setitem(carrying.q_cmd, "left", SET_DOWN)
  monkeypatch.setattr(carrying, "posture", np.array(BOW))
  monkeypatch.setattr(carrying.stand, "posture", np.array(BOW[:2]) + carrying.trim)
  monkeypatch.setattr(carrying, "_lean", lambda: BOWED)
  reach.statue(carrying.self_model, BOW, STAND_Q, carrying._arms(), BOWED, fast=True)
  pos, rot = carrying.self_model.grip_pose("left")
  assert pos == pytest.approx([0.547, 0.226, 0.998], abs=0.005), "the bow is not the one flown"
  return pos, rot


def test_a_hand_that_is_out_takes_its_body_only_where_its_own_arm_follows(carrying, monkeypatch):
  """The hand holds still while its body takes a posture, so the arm that
  holds it there is the one that is out. Searched from every start, this
  carry was given the stand, by an arm whose shoulder's roll was 120 degrees
  off: the body rose out of its bow with the hand still inside the shelf, and
  fell forward 1.2 s later (19 of the shop shelf's 1,200)."""
  at = _bowed(carrying, monkeypatch)
  got = carrying.posture_for("left", BACK.pos, rot=BACK.rot)
  assert got is not None and got not in (BOW, (0.0, 0.0, 0.0)), got
  # ...followed there in steps ten times as fine as the rule's: never lost
  monkeypatch.setattr(reach, "KEPT_DT", reach.KEPT_DT / 10.0)
  sm = carrying._planner_model()
  reach.statue(sm, got, STAND_Q, carrying._arms(), BOWED, fast=True)
  assert carrying._kept(sm, "left", got, *at) is not None


def test_an_arm_is_followed_into_a_posture_never_judged_by_its_end_alone(carrying, monkeypatch):
  """In the stand this arm, solved there once, holds its hand's place to a
  millimetre; on the body's way up it loses it. (Judged at its end and by how
  far its joints turn, one posture in five it was given lost the hand.)"""
  at = _bowed(carrying, monkeypatch)
  sm, stand = carrying._planner_model(), (0.0, 0.0, 0.0)
  reach.statue(sm, stand, STAND_Q, carrying._arms(), BOWED, fast=True)
  sm._set_arm("left", SET_DOWN)
  _, ep, er = sm.solve("left", *at, iters=80)
  assert ep < reach.PATH_POS_TOL and er < reach.HOLD_ROT_TOL, "the premise: its end alone says yes"
  reach.statue(sm, stand, STAND_Q, carrying._arms(), BOWED, fast=True)
  assert carrying._kept(sm, "left", stand, *at) is None


def test_where_no_posture_keeps_its_arm_the_move_is_refused_and_the_body_stays(carrying, monkeypatch):
  """No posture the hand's own arm follows into: the carry is refused as one
  out of reach is, in those words, and neither the hand nor the body moves."""
  at = arms.HandGoal(*_bowed(carrying, monkeypatch), 1.0)
  for d, v in ((carrying.phase, "hold"), (carrying.goal, at), (carrying.cmd, at), (carrying.report, None)):
    monkeypatch.setitem(d, "left", v)
  # ...the simulated robot under this drawing stands: its joints are not read
  # -- its hand a load's sag under its command, and held there from now on
  read, held, kept = at.pos - [0.0, 0.0, 0.015], [], carrying._kept
  monkeypatch.setattr(carrying, "grip_now", lambda side: (read.copy(), at.rot.copy()))
  monkeypatch.setattr(carrying, "_kept", lambda sm, side, posture, pos, rot:
                      held.append(pos) or kept(sm, side, posture, pos, rot))
  asked = []
  monkeypatch.setattr(carrying, "hold_posture", lambda *a, **kw: asked.append(a))
  monkeypatch.setattr(reach, "CARRY_POSTURES", ((0.0, 0.0, 0.0),))
  assert carrying.out("left") and not carrying.carry("left", BACK.pos, verb=True)
  assert carrying.report["left"]["why"] == "out of reach" and carrying.report["left"]["moved"] == 0.0
  assert not asked and tuple(carrying.posture) == BOW
  assert held and np.allclose(held, read), "followed from where it was told to be, not from where it is"
  assert carrying.phase["left"] == "hold" and carrying.cmd["left"] is at
