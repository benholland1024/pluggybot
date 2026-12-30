"""A place a hand is told stays where it is in the room while its robot turns
(#837; `HumanoidBody.reach_routine`): the rule alone, the routine stepped by
hand over a made-up reach, no physics. SimNotes, "A reach's place carried through
the turn", has what it gains."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from pluggybot.body import RackPose, StubBody, body_for
from pluggybot.humanoid import body as hb
from pluggybot.humanoid import charge
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.arms import DOWN, HandGoal

AT, SIDE = (0.4, 0.2, 0.9), "left"
#: Where the made-up hand is as it is sent on, stance frame.
HAND = np.array([0.3, 0.2, 1.0])


class _Goes:
  """A reach that plans every goal and goes where the test puts it."""

  def __init__(self):
    self.phase = {s: "rest" for s in hm.SIDES}
    self.goal, self.cmd = ({s: None for s in hm.SIDES} for _ in range(2))
    self.looking = {s: False for s in hm.SIDES}
    self.pulls, self.report, self.speed = ({s: None for s in hm.SIDES} for _ in range(3))
    self.grippers, self.pace = {}, 1.0
    #: Whether it takes the grip half a turn round (`Reach.reach`'s `flip`).
    self.half = False
    self.kept_by = {s: None for s in hm.SIDES}

  def reach(self, side, goal, **_) -> bool:
    if self.half:
      goal.rot = goal.rot @ np.diag([-1.0, -1.0, 1.0])
    self.goal[side], self.phase[side] = goal, "move"
    self.cmd[side] = HandGoal(HAND.copy(), DOWN.copy(), 0.7)
    return True

  def carry(self, side, pos, stiffness=1.0, speed=0.06, path=None, turns=None, verb=False) -> bool:
    """`Reach.carry`'s bookkeeping, every place reached, the hand's own turn kept."""
    ends = [np.array(p, dtype=float) for p in [*(path or ()), pos]]
    rots = [DOWN if r is None else r for r in turns or [None] * len(ends)]
    self.goal[side] = HandGoal(ends[0], rots[0].copy(), stiffness)
    self.cmd[side] = HandGoal(HAND.copy(), DOWN.copy(), stiffness)
    self.pulls[side] = {"start": HAND.copy(), "ways": list(zip(ends[1:], rots[1:]))}
    self.phase[side], self.speed[side] = "carry", speed
    return True

  def pull(self, side, way, force, distance_m, *_, **__) -> bool:
    return self.carry(side, HAND + distance_m * np.asarray(way))

  def out(self, side) -> bool:
    return True

  def grip_now(self, side):
    return self.cmd[side].pos.copy(), self.cmd[side].rot.copy()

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


def _sent(body, rot=DOWN, side=SIDE, **kw):
  """A reach under way, and its goal as planned."""
  gen = body.reach_routine(side, AT, rot, **kw)
  next(gen)
  g = body.reach.goal[side]
  return gen, g, np.array(g.pos), None if g.rot is None else np.array(g.rot)


def _go_in(body, gen, side=SIDE) -> None:
  body.reach.phase[side] = "approach"
  next(gen)


@pytest.mark.parametrize("refuse", [False, True], ids=["the loop's", "a verb's"])
@pytest.mark.parametrize("side", hm.SIDES)
def test_a_reachs_place_is_carried_through_the_turn_its_robot_counted(body, heading, side, refuse):
  """The body turned 5 deg left on its way: the place lies 5 deg further
  right of it, as the hand waits and its body takes a posture (`looking`)
  too -- and goes no further once the hand goes in. Either hand's, a verb's
  reach (`refuse`) and the loop's own."""
  gen, g, pos, rot = _sent(body, side=side, refuse=refuse)
  heading[0] += math.radians(5.0)
  next(gen)
  back = hb._rz(math.radians(-5.0))
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  assert np.linalg.norm(g.pos - pos) > 0.03
  body.reach.phase[side], body.reach.looking[side] = "approach", True
  heading[0] += math.radians(2.0)
  next(gen)
  back = hb._rz(math.radians(-7.0))
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  assert body.places_carried == {"reaches": 0, "mostDeg": 0.0}      # ...not yet in
  body.reach.looking[side] = False
  for _ in range(3):
    heading[0] += math.radians(4.0)
    _go_in(body, gen, side=side)
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  assert body.places_carried == {"reaches": 1, "mostDeg": 7.0}



def test_a_grip_taken_half_a_turn_round_is_carried_as_taken(body, heading):
  """Never as asked: its wrist would go half a turn back on its way."""
  body.reach.half = True
  gen, g, pos, rot = _sent(body)
  assert np.allclose(rot[:, 0], -(hb._rz(body.stance[2]).T @ DOWN)[:, 0], atol=1e-12)
  heading[0] += math.radians(5.0)
  next(gen)
  back = hb._rz(math.radians(-5.0))
  assert np.allclose(g.rot, back @ rot, atol=1e-12) and np.allclose(g.pos, back @ pos, atol=1e-12)


def test_a_turn_while_its_arm_waits_for_its_way_is_counted_once(body, heading, monkeypatch):
  """The place is planned from the stance it stands in once its way is clear:
  the turn before that is in the plan, and is not carried again."""
  def waits(clear, sides, move):
    yield hb.STILL
    assert clear()
    return "clear"
  monkeypatch.setattr(body.mission, "arm_wait_routine", waits)
  gen = body.reach_routine(SIDE, AT, DOWN)
  next(gen)
  assert body.reach.phase[SIDE] == "rest"                 # ...still waiting
  heading[0] += math.radians(5.0)
  next(gen)
  g = body.reach.goal[SIDE]
  pos = body.to_stance(AT)
  assert np.array_equal(g.pos, pos) and np.array_equal(g.rot, hb._rz(body.stance[2]).T @ DOWN)
  heading[0] += math.radians(2.0)
  next(gen)
  assert np.allclose(g.pos, hb._rz(math.radians(-2.0)) @ pos, atol=1e-12)


def test_a_fall_ends_the_reach_at_once_and_carries_its_place_no_further(body, heading):
  """A fall leaves the reach in its phase until the get-up has stood
  (`HumanoidMission._stood_up` builds it afresh), so `Reach.done` ends no
  loop meanwhile."""
  gen, g, pos, _ = _sent(body)
  body.mission._fell()
  assert not body.reach.done(SIDE)
  heading[0] += 0.5
  with pytest.raises(StopIteration) as end:
    next(gen)
  assert end.value.value is False and body.hand_why(SIDE) == "fell"
  assert np.array_equal(g.pos, pos)


@pytest.mark.parametrize("unplug", [True, False], ids=["the unplug's", "the plug-in's"])
def test_the_unplugs_reach_goes_to_its_own_port_and_is_not_carried(body, heading, monkeypatch, unplug):
  """Its port turns with the body: carried, the hand was turned away from the
  plug seated in it. The parked plug the plug-in reaches for stands still."""
  def done(*_, **__):
    return True
    yield
  monkeypatch.setattr(body, "grip_routine", done)
  station = RackPose(0.6, 0.0, 0.0)
  gen = (charge._unplug_try_routine(body, station, []) if unplug
         else charge._fetch_routine(body, lambda: station, *charge.GRIPS[0]))
  side = charge.SIDE
  # ...the port off its model of itself, which the made-up reach has none of
  monkeypatch.setattr(charge, "port", lambda body: (np.array([0.1, -0.1, 0.9]), np.array([1.0, 0.0, 0.0])))
  next(gen)
  g = body.reach.goal[side]
  pos, rot = np.array(g.pos), np.array(g.rot)
  heading[0] += math.radians(5.0)
  next(gen)
  back = np.eye(3) if unplug else hb._rz(math.radians(-5.0))
  assert np.allclose(g.pos, back @ pos, atol=1e-12) and np.allclose(g.rot, back @ rot, atol=1e-12)
  _go_in(body, gen, side=side)
  assert body.places_carried["reaches"] == (0 if unplug else 1)


def test_a_body_that_never_turned_reaches_the_place_as_planned_to_the_bit(body, heading):
  gen, g, pos, rot = _sent(body)
  for _ in range(3):
    next(gen)
  _go_in(body, gen)
  assert np.array_equal(g.pos, pos) and np.array_equal(g.rot, rot)
  assert body.places_carried == {"reaches": 0, "mostDeg": 0.0}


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
  _go_in(body, gen)
  assert np.array_equal(g.pos, pos) and body.reach.cmd[SIDE] is cmd
  assert body.places_carried["reaches"] == 0


# ---- a move and a pull, as they were --------------------------------------

#: A move's end, stance frame, and the points it goes through on its way.
END = np.array([0.4, -0.1, 0.8])
VIA = [np.array([0.35, 0.1, 1.1]), np.array([0.4, 0.0, 1.0])]


@pytest.mark.parametrize("what", ["a procedure's move", "the loop's own move", "a procedure's pull"])
def test_a_move_and_a_pull_are_as_they_were_however_far_the_body_turned(body, heading, what):
  """The reach's alone: a move goes to its numbers in front of the body as it
  stands, turned or not (a charge's takes the station afresh; a pull goes
  along a way). Nothing of it is written."""
  if what == "a procedure's pull":
    body.reach.cmd[SIDE], body.reach.goal[SIDE] = (HandGoal(HAND.copy(), DOWN.copy(), 1.0) for _ in range(2))
    body.gripped = lambda side: False
    gen = body.pull_routine(SIDE, (1.0, 0.0, 0.0), 10.0, 0.1, verb=True)
  else:
    gen = body.move_hand_routine(SIDE, body.to_world(END), path=[body.to_world(p) for p in VIA],
                                 verb=what == "a procedure's move")
  next(gen)
  r = body.reach

  def held():
    goal, cmd, st = r.goal[SIDE], r.cmd[SIDE], r.pulls[SIDE]
    return [goal.pos, goal.rot, cmd.pos, cmd.rot, st["start"], *(v for leg in st["ways"] for v in leg)]
  was = held()
  bits = [np.array(v) for v in was]
  for _ in range(3):
    heading[0] += 0.05
    next(gen)
  assert all(a is b for a, b in zip(held(), was, strict=True))
  assert all(np.array_equal(a, b) for a, b in zip(was, bits, strict=True))
  assert body.places_carried == {"reaches": 0, "mostDeg": 0.0}


def test_a_record_keeps_the_largest_turn_either_way_not_the_last():
  """...and counts none that never turned."""
  record = {"reaches": 0, "mostDeg": 0.0}
  for deg in (2.0, -3.0, 1.0, 0.0):
    hb._count_carried(record, "reaches", math.radians(deg))
  assert record == {"reaches": 3, "mostDeg": pytest.approx(3.0)}


def test_the_record_is_in_the_rows_both_flyers_write(monkeypatch):
  """Lost there, a reading counts none of the rule's acts."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc
  carried = {"reaches": 2, "mostDeg": 3.1}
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
            toe_stops=[], half_turns={}, full_outs={}, homes_turned={}, second_ways={}, lifts_kept=[],
            lifts_near=[], floor_share=None, low_kept=[], places_carried=carried)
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
    assert row["placesCarried"] == carried


def test_a_stub_has_no_reach_to_count():
  assert StubBody.places_carried.fget(None) == {"reaches": 0, "mostDeg": 0.0}
