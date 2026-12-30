"""A reach's place carried through the turn its robot counts, and a hand its
body left behind its waiting point (#837; `HumanoidBody.reach_routine`): the
rules alone, the routine stepped by hand over a made-up reach, no physics.
SimNotes, "A reach's place carried through the turn", has what they gain."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from pluggybot.body import StubBody, body_for
from pluggybot.humanoid import body as hb
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.arms import DOWN, HandGoal

AT, SIDE = (0.4, 0.2, 0.9), "left"
#: Where the made-up arm is, as its model of itself has it.
ARM = (np.array([0.31, 0.19, 0.95]), hb._rz(0.3) @ DOWN)


class _Goes:
  """A reach that plans every goal and goes where the test puts it."""

  def __init__(self):
    self.phase = {s: "rest" for s in hm.SIDES}
    self.goal, self.cmd = ({s: None for s in hm.SIDES} for _ in range(2))
    self.looking = {s: False for s in hm.SIDES}
    self.miss = {s: 0.0 for s in hm.SIDES}
    self.grippers, self.pace = {}, 1.0
    self.kept_by = {s: None for s in hm.SIDES}
    self.self_model = NS(grip_pose=lambda side: (ARM[0].copy(), ARM[1].copy()))

  def reach(self, side, goal, **_) -> bool:
    self.goal[side], self.phase[side] = goal, "move"
    self.cmd[side] = HandGoal(np.array([0.3, 0.2, 1.0]), DOWN.copy(), 0.7)
    return True

  def path_for(self, *a, **kw):
    return (0.0, 0.0, 0.0)

  def keep(self, side, verb=False):
    return None

  def done(self, side) -> bool:
    return self.phase[side] in ("hold", "rest", "blocked")


@pytest.fixture(scope="module")
def world():
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return model, data


@pytest.fixture
def body(world):
  body = body_for(*world)
  body.mission.reach = _Goes()
  return body


@pytest.fixture
def heading(monkeypatch):
  """Its stance's heading as its legs reckon it, rad: the test's to turn."""
  at = [0.4]
  monkeypatch.setattr(hb.HumanoidBody, "reckoned", property(lambda self: (0.0, 0.0, at[0])))
  return at


def _sent(body, rot=DOWN, **kw):
  """A reach under way, and its goal as planned."""
  gen = body.reach_routine(SIDE, AT, rot, **kw)
  next(gen)
  g = body.reach.goal[SIDE]
  return gen, g, np.array(g.pos), None if g.rot is None else np.array(g.rot)


def _go_in(body, gen, miss=0.0) -> None:
  body.reach.phase[SIDE], body.reach.miss[SIDE] = "approach", miss
  next(gen)


def test_a_reachs_place_is_carried_through_the_turn_its_robot_counted(body, heading):
  """The body turned 5 deg left on its way: the place lies 5 deg further
  right of it, as the hand waits and its body takes a posture (`looking`)
  too -- and goes no further once the hand goes in."""
  gen, g, pos, rot = _sent(body)
  heading[0] += math.radians(5.0)
  next(gen)
  back = hb._rz(math.radians(-5.0))
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  assert np.linalg.norm(g.pos - pos) > 0.03
  body.reach.phase[SIDE], body.reach.looking[SIDE] = "approach", True
  heading[0] += math.radians(2.0)
  next(gen)
  back = hb._rz(math.radians(-7.0))
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  assert body.places_carried == {"reaches": 0, "mostDeg": 0.0}      # ...not yet in
  body.reach.looking[SIDE] = False
  for _ in range(3):
    heading[0] += math.radians(4.0)
    _go_in(body, gen)
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  assert body.places_carried == {"reaches": 1, "mostDeg": 7.0}


def test_a_body_that_never_turned_reaches_the_place_as_planned_to_the_bit(body, heading):
  gen, g, pos, rot = _sent(body)
  for _ in range(3):
    next(gen)
  _go_in(body, gen)
  assert np.array_equal(g.pos, pos) and np.array_equal(g.rot, rot)
  assert body.places_carried == {"reaches": 0, "mostDeg": 0.0} and body.hands_behind == []


def test_the_turn_is_its_legs_count_never_a_correction_nor_the_truth(body, monkeypatch):
  """Off the real `reckoned`: a scan match or a station's look that moved the
  belief turned no foot, and the truth is nothing it may read."""
  gen, g, pos, _ = _sent(body)
  body._d.qpos[3:7] = [math.cos(0.1), 0.0, 0.0, math.sin(0.1)]
  mujoco.mj_forward(body._m, body._d)
  x, y, yaw = body.stance
  c = np.array(body.mission.odo.corrected, dtype=float)
  monkeypatch.setattr(body.mission.odo, "corrected", c + [0.0, 0.0, 0.1])
  monkeypatch.setattr(hb.HumanoidBody, "stance", property(lambda self: (x, y, yaw + 0.1)))
  next(gen)
  assert np.allclose(g.pos, pos, atol=1e-9)
  monkeypatch.setattr(hb.HumanoidBody, "stance", property(lambda self: (x, y, yaw + 0.15)))
  next(gen)
  assert np.allclose(g.pos, hb._rz(-0.05) @ pos, atol=1e-9)


def test_a_turn_across_the_half_circle_is_the_small_one(body, heading):
  heading[0] = math.pi - 0.01
  gen, g, pos, _ = _sent(body)
  heading[0] = -math.pi + 0.01
  next(gen)
  _go_in(body, gen)
  assert np.allclose(g.pos, hb._rz(-0.02) @ pos, atol=1e-12)
  assert body.places_carried == {"reaches": 1, "mostDeg": round(math.degrees(0.02), 2)}


@pytest.mark.parametrize("rot, kw", [(None, {}), (DOWN, {"path": [(0.4, 0.2, 1.0)]})],
                         ids=["no turn asked", "a path"])
def test_a_reach_with_no_turn_asked_or_along_a_path_is_as_it_was(body, heading, rot, kw):
  gen, g, pos, _ = _sent(body, rot, **kw)
  heading[0] += 0.1
  next(gen)
  cmd = body.reach.cmd[SIDE]
  _go_in(body, gen, miss=0.05)
  assert np.array_equal(g.pos, pos) and body.reach.cmd[SIDE] is cmd
  assert body.places_carried["reaches"] == 0 and body.hands_behind == []


def test_a_hand_left_behind_its_waiting_point_goes_in_from_where_its_arm_is(body, heading):
  """Over `BEHIND_M`, and as its approach ends alone: a hand still waiting
  for its body, or one gone in, is told nothing."""
  gen, g, pos, _ = _sent(body)
  r, was = body.reach, body.reach.cmd[SIDE]
  r.phase[SIDE], r.looking[SIDE], r.miss[SIDE] = "approach", True, 0.05
  next(gen)
  assert r.cmd[SIDE] is was and body.hands_behind == []
  r.looking[SIDE] = False
  _go_in(body, gen, miss=0.0184)
  c = r.cmd[SIDE]
  assert np.array_equal(c.pos, ARM[0]) and np.array_equal(c.rot, ARM[1]) and c.stiffness == 0.7
  assert np.array_equal(g.pos, pos)                       # ...its place where it was
  t = round(float(body._d.time), 2)
  assert body.hands_behind == [{"t": t, "side": SIDE, "mm": 18.4}]
  _go_in(body, gen, miss=0.05)                            # ...once a reach
  assert r.cmd[SIDE] is c and len(body.hands_behind) == 1


def test_a_hand_at_the_limit_or_under_goes_in_from_its_waiting_point(body, heading):
  assert hb.BEHIND_M == 0.015
  gen, *_ = _sent(body)
  was = body.reach.cmd[SIDE]
  _go_in(body, gen, miss=hb.BEHIND_M)
  _go_in(body, gen, miss=0.05)                            # ...judged as it goes in, no later
  assert body.reach.cmd[SIDE] is was and body.hands_behind == []


def test_both_records_are_in_the_rows_both_flyers_write(monkeypatch):
  """Lost there, a reading counts none of the rules' acts."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc
  carried, acts = {"reaches": 2, "mostDeg": 3.1}, [{"t": 9.5, "side": "right", "mm": 18.4}]
  run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}

  def attempt(task, flown, *_, **__):
    for _ in flown(body):
      pass
    return {}

  def ran(routine):
    routine.close()
    return run
  body = NS(falls=0, step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
            true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=[],
            toe_stops=[], half_turns={}, full_outs={}, lifts_kept=[], floor_share=None,
            places_carried=carried, hands_behind=acts)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter(()))
  monkeypatch.setattr(hc.at, "attempt", attempt)
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  life = NS(data=NS(time=5.0), body=body, tasks=NS(seq=0))
  monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
  monkeypatch.setattr(solve, "_Record", lambda life: NS(error=lambda: (0.0, 0.0), verbs=[],
                                                        touches=[], more=0))
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  for row in (hc.fly("drawer", 0), solve.hand_job("drawer", "station", None, noise="t")):
    assert row["placesCarried"] == carried and row["handsBehind"] == [[9.5, "right", 18.4]]


def test_a_stub_has_no_reach_to_count():
  assert StubBody.places_carried.fget(None) == {"reaches": 0, "mostDeg": 0.0}
  assert not StubBody.hands_behind
