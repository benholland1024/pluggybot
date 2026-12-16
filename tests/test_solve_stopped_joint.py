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
#: An arm as it carries a can, and two places `stock_shelf` asked for it
#: before the shop shelf's upper board (A46's draws), the jaws closing to the
#: left: one an arm of either fold reaches from the same crouch, one only an
#: arm turned over, its shoulder rolled past its side.
CARRYING = np.radians([9.0, 14.0, 0.0, 115.0, -16.0, 104.0])
SQUARE = arms.frame((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
EITHER = arms.HandGoal(np.array([0.32797, 0.20553, 1.12362]), SQUARE, 1.0)
OVER = arms.HandGoal(np.array([0.35, 0.23856, 1.09221]), SQUARE, 1.0)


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


@pytest.mark.parametrize("place", (EITHER, OVER), ids=("either fold", "turned over"))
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


def test_a_hand_that_is_out_is_given_no_posture_only_an_arm_turned_over_reaches(carrying, monkeypatch):
  """The start turned over is a plan's, never a hand's that is out: that one
  goes on from the arm it has. With it among `posture_for`'s starts this
  carry was given a bow of 32 degrees that only an arm turned over reaches,
  the hand 6.7 cm short of its place there: of 150 random carries the start
  moved 14, and the arm as it was could follow none of them."""
  sm = carrying._planner_model()
  reach.statue(sm, (0.0, 0.0, 0.0), np.zeros(len(hm.JOINT_NAMES)), carrying._arms(), carrying._lean(), fast=True)
  held, *_ = reach.solve_seeded(sm, "left", np.array([0.28, 0.252, 0.968]), SQUARE, CARRYING)
  monkeypatch.setitem(carrying.q_cmd, "left", held)
  to = np.array([0.332, 0.262, 1.091])
  assert carrying.posture_for("left", to, SQUARE) is not None
  # ...the planner's model stands as it left it, in that posture
  sm._set_arm("left", held)
  assert sm.solve("left", to, SQUARE, iters=80)[1] < reach.REACH_POS_TOL
