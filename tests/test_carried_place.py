"""A place a hand is told stays where it is in the room while its robot turns
(#837; `HumanoidBody.reach_routine`, `move_hand_routine`): the rules alone, the
routines stepped by hand over a made-up reach, no physics. SimNotes, "A hand's
place carried through the turn", has what they gain."""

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
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import DOWN, HandGoal
from pluggybot.humanoid.mission import HumanoidMission

from test_hands import _bare_reach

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

  def walk(self, side, dt=0.01) -> None:
    """The command one step on (`Reach._line`), the hand where it is told."""
    if rc.Reach._line(self, side, dt):
      st = self.pulls[side]
      if st["ways"]:
        self.goal[side].pos, self.goal[side].rot = st["ways"].pop(0)
      else:
        went = self.cmd[side].pos - st["start"]
        self.report[side] = {"why": "arrived", "moved": float(np.linalg.norm(went)),
                             **dict(zip(("dx", "dy", "dz"), went))}
        self.phase[side] = "hold"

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
  monkeypatch.setattr(HumanoidMission, "stance", property(lambda self: (x, y, yaw + 0.1)))
  next(gen)
  assert np.allclose(g.pos, pos, atol=1e-9)
  monkeypatch.setattr(HumanoidMission, "stance", property(lambda self: (x, y, yaw + 0.15)))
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


# ---- a procedure's move of a hand -----------------------------------------

#: A move's end, stance frame, and points it goes through on its way.
END = np.array([0.4, -0.1, 0.8])
VIA = [np.array([0.35, 0.1, 1.1]), np.array([0.4, 0.0, 1.0])]


def _world(body, p) -> np.ndarray:
  return body.to_world(p)


def _moves(body, end=END, side=SIDE, verb=True, **kw):
  """A move under way, its first step taken."""
  gen = body.move_hand_routine(side, _world(body, end), verb=verb, **kw)
  next(gen)
  return gen


def _in_room(turned: float, p) -> np.ndarray:
  """Where a place of the room lies from a stance that has turned `turned`, rad."""
  return hb._rz(turned).T @ p


def _over(body, gen, side=SIDE) -> dict:
  """The move's report, the hand walked to its end."""
  with pytest.raises(StopIteration) as end:
    for _ in range(5000):
      if body.reach.phase[side] == "carry":
        body.reach.walk(side)
      next(gen)
  return end.value.value


@pytest.mark.parametrize("side", hm.SIDES)
def test_a_moves_place_and_the_line_to_it_stay_where_they_are_in_the_room(body, heading, side):
  """The body turns 0.05 deg at every step of the way: the command walks one
  straight line of the ROOM, and ends at the place it was told, its turn the
  room's too, as far as it was asked to go."""
  gen, yaw0 = _moves(body, side=side), heading[0]
  r, seen, steps = body.reach, [], 0
  while r.phase[side] == "carry":
    r.walk(side)
    seen.append(hb._rz(heading[0] - yaw0) @ r.cmd[side].pos)
    steps += 1
    heading[0] += math.radians(0.05)
    if r.phase[side] == "carry":
      next(gen)
  rep = _over(body, gen, side)
  turned = math.radians(0.05) * (steps - 1)               # ...as it was last sent on
  assert turned > math.radians(20.0)
  way = (END - HAND) / np.linalg.norm(END - HAND)
  off = [np.linalg.norm(np.cross(p - HAND, way)) for p in seen]
  assert max(off) < 1e-9 and np.allclose(seen[-1], END, atol=1e-9)
  assert np.allclose(r.goal[side].pos, _in_room(turned, END), atol=1e-12)
  assert np.allclose(r.goal[side].rot, hb._rz(turned).T @ DOWN, atol=1e-12)
  assert np.allclose(r.cmd[side].rot, r.goal[side].rot, atol=1e-12)
  assert rep["why"] == "arrived" and rep["moved"] == pytest.approx(np.linalg.norm(END - HAND))
  assert body.moves_carried == {"moves": 1, "mostDeg": round(math.degrees(turned), 2)}


def test_a_move_through_points_carries_each_of_them(body, heading):
  """The one it is on its way to, those after it and its end, each with the
  turn asked there; its command between them, place and turn, by the tick's."""
  turns = [hb._rz(0.2) @ DOWN, hb._rz(0.3) @ DOWN, hb._rz(0.4) @ DOWN]
  gen = _moves(body, path=[_world(body, p) for p in VIA],
               turns=[hb._rz(body.stance[2]) @ t for t in turns])
  r, yaw0, asked = body.reach, heading[0], list(zip([*VIA, END], turns))
  for left in (3, 2, 1):
    for _ in range(3):
      at, held = np.array(r.cmd[SIDE].pos), np.array(r.cmd[SIDE].rot)
      heading[0] += math.radians(1.5)
      next(gen)
      turned, tick = heading[0] - yaw0, hb._rz(math.radians(1.5)).T
      assert np.allclose(r.cmd[SIDE].pos, tick @ at, atol=1e-12)
      assert np.allclose(r.cmd[SIDE].rot, tick @ held, atol=1e-12)
      now = [(r.goal[SIDE].pos, r.goal[SIDE].rot), *r.pulls[SIDE]["ways"]]
      assert len(now) == left
      for (p, rot), (p0, rot0) in zip(now, asked[-left:]):
        assert np.allclose(p, _in_room(turned, p0), atol=1e-12)
        assert np.allclose(rot, hb._rz(turned).T @ rot0, atol=1e-12)
    while len(r.pulls[SIDE]["ways"]) == left - 1 and r.phase[SIDE] == "carry":
      r.walk(SIDE)
  assert _over(body, gen)["why"] == "arrived"


def test_a_real_reachs_own_record_of_a_move_is_what_is_carried():
  """`Reach.carry`'s own record, ticked by its own loop (`_held`) with no
  physics, the hand where its command is, its body turning at every tick: the
  point it is on, those left and where it began are where `_Move` looks for
  them. It meets each point of the ROOM, turned as asked there, and reports
  the way it went in the room."""
  r, turns = _bare_reach(), [hb._rz(a) @ DOWN for a in (0.2, 0.3, 0.4)]
  r.cmd[SIDE], r.goal[SIDE] = (HandGoal(HAND.copy(), DOWN.copy(), 1.0) for _ in range(2))
  r.phase[SIDE] = "hold"
  r.grip_now = lambda side: (r.cmd[side].pos.copy(), r.cmd[side].rot.copy())
  r.path_for = lambda side, poses, rot=None, **kw: (0.0, 0.0, 0.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=40: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  assert r.carry(SIDE, END, path=VIA, turns=turns, verb=True)
  move, yaw, met = hb._Move(r, SIDE, 0.0), 0.0, []
  while r.phase[SIDE] == "carry" and yaw < 1.0:
    left = len(r.pulls[SIDE]["ways"])
    r._held(SIDE, rc.EVERY_S, *r.grip_now(SIDE))
    if r.phase[SIDE] != "carry" or len(r.pulls[SIDE]["ways"]) < left:
      met.append((hb._rz(yaw) @ r.cmd[SIDE].pos, hb._rz(yaw) @ r.cmd[SIDE].rot))
    if r.phase[SIDE] == "carry":
      yaw += math.radians(0.02)
      move.carry(r, yaw)
  assert yaw > math.radians(10.0) and len(met) == 3
  for (at, rot), want, asked in zip(met, [*VIA, END], turns):
    assert np.allclose(at, want, atol=1e-9) and np.allclose(rot, asked, atol=1e-9)
  # (its hand is read a step of its command before the last)
  rep, way = r.report[SIDE], _in_room(yaw, END - HAND)
  step = rc.HOLD_SPEED * rc.EVERY_S + 1e-4
  assert rep["why"] == "arrived" and rep["moved"] == pytest.approx(np.linalg.norm(way), abs=step)
  assert np.linalg.norm([rep["dx"], rep["dy"], rep["dz"]] - way) <= step


def test_a_move_of_a_body_that_never_turned_is_todays_to_the_bit(body, heading):
  """Nothing is written: the reach's own goal, points and command, untouched."""
  gen = _moves(body, path=[_world(body, p) for p in VIA])
  r = body.reach


  def held():
    goal, cmd, st = r.goal[SIDE], r.cmd[SIDE], r.pulls[SIDE]
    return [goal.pos, goal.rot, cmd.pos, cmd.rot, st["start"], *(v for leg in st["ways"] for v in leg)]
  was = held()
  bits = [np.array(v) for v in was]
  for _ in range(3):
    next(gen)
  assert len(was) == 9 and all(a is b for a, b in zip(held(), was))
  assert all(np.array_equal(a, b) for a, b in zip(was, bits))
  assert _over(body, gen)["why"] == "arrived" and body.moves_carried == {}


def test_a_correction_of_the_belief_moves_no_hand_on_its_way(body, monkeypatch):
  """Off the real `reckoned`: a scan match or a station's look that moved the
  belief turned no foot; the legs' count did."""
  gen = _moves(body)
  goal, cmd = body.reach.goal[SIDE], body.reach.cmd[SIDE]
  x, y, yaw = body.stance
  c = np.array(body.mission.odo.corrected, dtype=float)
  monkeypatch.setattr(body.mission.odo, "corrected", c + [0.0, 0.0, 0.1])
  monkeypatch.setattr(HumanoidMission, "stance", property(lambda self: (x, y, yaw + 0.1)))
  next(gen)
  assert np.allclose(goal.pos, END, atol=1e-9) and np.allclose(cmd.pos, HAND, atol=1e-9)
  monkeypatch.setattr(HumanoidMission, "stance", property(lambda self: (x, y, yaw + 0.15)))
  next(gen)
  assert np.allclose(goal.pos, _in_room(0.05, END), atol=1e-9)
  assert np.allclose(cmd.pos, _in_room(0.05, HAND), atol=1e-9)


@pytest.mark.parametrize("what", ["the loop's own move", "a procedure's pull"])
def test_the_loops_own_move_and_a_pull_are_as_they_were(body, heading, what):
  """A charge's moves take the station afresh; a pull goes along a way from
  where its hand is."""
  if what == "a procedure's pull":
    body.reach.cmd[SIDE], body.reach.goal[SIDE] = (HandGoal(HAND.copy(), DOWN.copy(), 1.0) for _ in range(2))
    body.gripped = lambda side: False
    gen = body.pull_routine(SIDE, (1.0, 0.0, 0.0), 10.0, 0.1, verb=True)
    next(gen)
  else:
    gen = _moves(body, verb=False)
  goal, cmd = body.reach.goal[SIDE], body.reach.cmd[SIDE]
  was = np.array(goal.pos), np.array(cmd.pos)
  for _ in range(3):
    heading[0] += 0.05
    next(gen)
  assert np.array_equal(goal.pos, was[0]) and np.array_equal(cmd.pos, was[1])
  assert body.moves_carried == {}


def test_a_fall_ends_the_move_and_carries_its_place_no_further(body, heading):
  gen = _moves(body)
  goal = body.reach.goal[SIDE]
  was = np.array(goal.pos)
  body.mission._fell()
  heading[0] += 0.5
  with pytest.raises(StopIteration) as end:
    next(gen)
  assert end.value.value["why"] == "fell" and np.array_equal(goal.pos, was)


def test_a_record_keeps_the_largest_turn_either_way_not_the_last():
  """...and counts none that never turned."""
  record = {"moves": 0, "mostDeg": 0.0}
  for deg in (2.0, -3.0, 1.0, 0.0):
    hb._count_carried(record, "moves", math.radians(deg))
  assert record == {"moves": 3, "mostDeg": pytest.approx(3.0)}


@pytest.mark.parametrize("moved", [{"moves": 3, "mostDeg": 1.2}, {}], ids=["moved", "no move"])
def test_both_records_are_in_the_rows_both_flyers_write(monkeypatch, moved):
  """Lost there, a reading counts none of the rules' acts. The moves' is
  absent where nothing acted."""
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
  body = NS(falls=0, head_kept=[], searches_opened=[], lean_walks=[], hung_s=0.0, middle_m=0.0, walls_paid=[], step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
            true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=[],
            toe_stops=[], rise_stops=[], drawn_stops=[], solves_again=[], press_stops=[], eased_arrivals=[],
            hand_eased={}, face_turns=[], half_turns={}, full_outs={}, homes_turned={}, second_ways={},
            lifts_kept=[],
            lifts_near=[], floor_share=None, low_kept=[], places_carried=carried, moves_carried=moved,
            face_held={}, sway_m=0.0)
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
    assert row["placesCarried"] == carried and row.get("movesCarried", {}) == moved
    assert ("movesCarried" in row) == bool(moved)


def test_a_stub_has_no_reach_to_count():
  assert StubBody.places_carried.fget(None) == {"reaches": 0, "mostDeg": 0.0}
  assert StubBody.moves_carried.fget(None) == {}
