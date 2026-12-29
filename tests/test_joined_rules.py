"""Rules of the camera build (#837) and of the deployed robot that sit in one
routine of the reach, each called with both: dropped, either is silent."""

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal
from test_carry import _floor


@pytest.fixture
def reach():
  body = body_for(*_floor())
  yield body.mission.reach
  body.close()


def test_a_save_carries_what_both_keep(reach):
  """The half turn, the grip and its rise beside the trunk's wait, the far
  hand's time and a press's hold (#837): one left out of `KEPT`, a restart parts from the day it saved."""
  was = {"half": {"left": True, "right": False}, "shut_at": {"left": 0.91, "right": None},
         "raised": {"left": True, "right": False}, "_held_down": 3.5,
         "far_for": {"left": 0.1, "right": None},
         "_far_run": {"left": (3, 2, 5, 27.0), "right": (0, 0, 0, 0.0)},
         "by_verb": {"left": True, "right": False}, "pressing": True, "stayed": True,
         "_press_over": {"left": 0.4, "right": 0.0}, "_press_under": 0.02,
         "_press_own": {"left": 0.01, "right": None},
         "press_held": {"left": {**rc.PRESS_HELD, "own": 1.5}, "right": dict(rc.PRESS_HELD)},
         "waited_out": {"left": False, "right": True}}
  for name, value in was.items():
    setattr(reach, name, value)
  state = reach.kept_state()
  other = body_for(*_floor())
  try:
    other.mission.reach.restore_kept(state)
    for name, value in was.items():
      got = getattr(other.mission.reach, name)
      assert (got if name != "_far_run" else {s: tuple(v) for s, v in got.items()}) == value, name
  finally:
    other.close()


@pytest.mark.parametrize("phase", ["approach", "move"])
def test_a_reach_stopped_holds_the_body_and_keeps_only_a_half_turn_its_hand_took(
    reach, monkeypatch, phase):
  """`halt`: the body held where it has got to, whether its arm is on its way
  out or its hand waits at its pre-grasp; and a half turn (`half`) forgotten
  on the way out alone, where the hand had not come round."""
  posed = []
  monkeypatch.setattr(reach, "hold_posture", lambda *p: posed.append(p))
  monkeypatch.setattr(reach, "_came_round", lambda side, sm: False)
  at, rot = reach.self_model.grip_pose("left")
  reach.goal["left"] = HandGoal(at.copy(), rot @ rc.HALF_TURN, 1.0)
  reach.cmd["left"] = HandGoal(at.copy(), rot.copy(), 1.0)
  reach.phase["left"], reach.looking["left"] = phase, phase == "approach"
  reach.half["left"] = True
  assert reach.halt("left", "until")
  assert reach.phase["left"] == "blocked" and not reach.looking["left"]
  assert len(posed) == 1 and posed[0] == pytest.approx(tuple(reach.posture_now()))
  assert reach.half["left"] == (phase == "approach")


def test_a_hand_held_after_a_pull_that_ended_out_of_reach_counts_its_stops_afresh(reach):
  """A pull's pushes (`_pull_sizes`) and a stop's run (`_pushes`) are two
  records: under one name, a pull ended out of reach left the hold ten sizes
  where it unpacks three counts, and the next tick its arm missed raised."""
  dt = reach.every * reach.m.opt.timestep
  reach.step()
  far = HandGoal(np.array([1.5, 0.2, 0.9]), None, 1.0)
  reach.goal["left"], reach.cmd["left"], reach.phase["left"] = far, far, "hold"
  reach._off["left"] = rc.BLOCKED_S
  reach._pull_sizes["left"] = [2.5] * reach._mean_ticks()
  reach._update(dt)
  assert reach.phase["left"] == "blocked" and reach.stopped["left"] == {"by": "reach"}
  assert reach._pull_sizes["left"] == [2.5] * reach._mean_ticks()
