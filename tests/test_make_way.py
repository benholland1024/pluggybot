"""A robot resting across the other's way makes way (issue #415; Ben's
decision, 2026-09-30: the resting robot moves).

Resting by reflex is not a fall (#365), so another robot's drive waited on
a resting body or gave up at its disc -- in a doorway, in 0 s -- and the
resting robot never moved: nothing told it it was in the way. Now the drive
asks (`Navigator._ask_way`, the pair's `Body.ask_way`) and waits, and the
resting body steps aside beneath whatever it holds (`humanoid/way.py`: a
humanoid rests standing). Each rule is pinned here as cheaply as it fails:
the drive on a stub that walks, the spot and the step on a humanoid's
mission with nothing stepped, the lifecycle's half on the pair as built.
The flown scenes are `scripts/make_way_spike.py` (SimNotes, "A robot
resting across the other's way").
"""

import math
from types import SimpleNamespace

import mujoco
import pytest

from pluggybot import navigator as nav
from pluggybot import tick
from pluggybot.body import KeepClear
from pluggybot.humanoid import mission as hmi
from pluggybot.humanoid import world as hw
from pluggybot.humanoid.body import HumanoidBody
from pluggybot.humanoid.mission import HumanoidMission
from pluggybot.humanoid.way import REST_S
from pluggybot.lifecycle import HUMANOID_HOME, world_config
from pluggybot.navigator import MAKE_WAY_WAIT_S, OTHER_WAIT_S, STAGNATION_S, gave_up

STEPPER = SimpleNamespace(step=lambda *a: None)
BOUNDS = world_config(HUMANOID_HOME)["grid_bounds"]
GOAL = (5.0, 0.0)


# ---- 1. the drive asks, and waits while the robot makes way -------------------------


class _Drive:
  """`drive_to_routine`'s own `self` with the planner and the legs stubbed:
  every command is 0.1 s; the way to `GOAL` is cut until `opens_at` (sim s,
  None never), and then the robot walks straight there."""
  drive_to_routine = nav.Navigator.drive_to_routine
  held_s = nav.Navigator.held_s
  _drove = nav.Navigator._drove
  _at_stand_in = nav.Navigator._at_stand_in
  _other_in_the_way = nav.Navigator._other_in_the_way
  _ask_way = nav.Navigator._ask_way
  _bodies = nav.Navigator._bodies
  peer_on_the_goal = nav.Navigator.peer_on_the_goal
  robot_at = nav.Navigator.robot_at
  _cells = nav.Navigator._cells
  _left = nav.Navigator._left
  ask_off = nav.Navigator.ask_off
  _round_unseen = nav.Navigator._round_unseen
  sensors, making_way, placing = "lidar", None, None
  PROGRESS_ALONG_ROUTE = PROGRESS_MAP_GROWTH = False
  NEW_ROUTE_M = nav.Navigator.NEW_ROUTE_M
  BACKOFF_V, PEER_CLEARANCE_M = HumanoidMission.BACKOFF_V, HumanoidMission.PEER_CLEARANCE_M
  OTHER_ROBOT_CELLS = HumanoidMission.OTHER_ROBOT_CELLS
  DOWN_ROBOT_CELLS = HumanoidMission.DOWN_ROBOT_CELLS
  WAYPOINT_PASSED_M = HumanoidMission.WAYPOINT_PASSED_M

  def __init__(self, others, says=True, opens_at=None, plans=None):
    self.data = SimpleNamespace(time=0.0)
    self.grid = SimpleNamespace(resolution=0.05)
    self.pose = (0.0, 0.0, 0.0)
    self.others = list(others)
    self.backoff_until, self.peer_holds = 0.0, 0
    self.last_drive, self._stand_in = None, None
    self.opens_at, self.plans = opens_at, plans
    self.asked: list = []
    self.ask_way = (lambda root, route: self.asked.append((root, list(route))) or says)

  def _open(self):
    return self.opens_at is not None and self.data.time >= self.opens_at

  def _plan_to(self, wx, wy):
    if self.plans is not None:
      return list(self.plans)
    return [(wx, wy)] if self._open() else None

  def _route_cut_by_others(self, wx, wy):
    return not self._open()

  def _route_past(self, root, wx, wy):
    return [(wx, wy)]

  def peer_sighting(self):
    return None

  def _known_cells(self):
    return 0

  def _nav_routine(self, v, w):
    self.data.time += 0.1
    if self.plans is None:
      self.pose = (GOAL[0], GOAL[1], 0.0)
    yield v, w

  def _drive_routine(self, seconds, v, w):
    self.data.time += seconds
    yield v, w


def _resting(x=2.0, y=0.0, **kw):
  return lambda: KeepClear(x, y, root="r2_pluggybot", **({"resting": True} | kw))


def test_a_drive_whose_way_a_resting_robot_cuts_asks_it_aside_and_waits():
  """The issue's failure: the way cut by a robot lying down to rest, and
  the drive gave up at once ("peer", 0 s). It asks the robot off its way --
  from where it stands, along the plan it would walk without it -- waits
  while the robot moves, and walks on once the way is open."""
  drive = _Drive([_resting()], opens_at=7.0)
  arrived = tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
  assert arrived and drive.data.time >= 7.0, drive.last_drive
  root, route = drive.asked[0]
  assert root == "r2_pluggybot" and route == [(0.0, 0.0), GOAL]
  assert drive.last_drive["askedWay"] == ["r2_pluggybot"]


def test_the_wait_for_a_robot_making_way_is_bounded():
  """A robot that says yes and never clears the way is waited for
  `MAKE_WAY_WAIT_S` from its first yes, and then given up on as before --
  never for the whole of the walk's patience."""
  drive = _Drive([_resting()])
  arrived = tick.run(STEPPER, drive.drive_to_routine(*GOAL, 300.0))
  rec = drive.last_drive
  assert not arrived and rec["why"] == "peer"
  assert MAKE_WAY_WAIT_S <= rec["seconds"] <= MAKE_WAY_WAIT_S + 2 * OTHER_WAIT_S, rec


@pytest.mark.parametrize("who", ["fallen", "standing", "nameless", "refuses"])
def test_a_robot_that_is_not_resting_or_will_not_move_is_given_up_on_at_once(who):
  """Asked only: a robot lying down TO REST, which the pair names. Fallen,
  it gets up by itself or not at all (#365); standing, it moves on its own;
  a robot that says no is a way still cut. Each ends as before, at once."""
  others = {"fallen": [_resting(down=True)],
            "standing": [_resting(resting=False)],
            "nameless": [lambda: KeepClear(2.0, 0.0, resting=True)],
            "refuses": [_resting()]}[who]
  drive = _Drive(others, says=False)
  arrived = tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
  assert not arrived and drive.last_drive["why"] == "peer"
  assert drive.last_drive["seconds"] == 0.0
  assert bool(drive.asked) is (who == "refuses")


def test_a_stagnated_drive_asks_a_resting_robot_near_it_and_none_far_off():
  """The drive's other wait: no progress for `STAGNATION_S` with a robot
  near it or its goal, which it waited on and which, resting, would never
  move. It asks that one first; one across the room is none of its
  business."""
  near = _Drive([_resting(0.8, 0.0)], plans=[GOAL])
  tick.run(STEPPER, near.drive_to_routine(*GOAL, STAGNATION_S + 5.0))
  assert [root for root, _ in near.asked] == ["r2_pluggybot"]
  # ...waiting on a robot standing beside it, with one resting far off
  standing = lambda: KeepClear(0.8, 0.0, root="pluggybot_3")  # noqa: E731
  far = _Drive([standing, _resting(2.5, 3.0)], plans=[GOAL])
  tick.run(STEPPER, far.drive_to_routine(*GOAL, STAGNATION_S + 5.0))
  assert far.data.time >= STAGNATION_S + 5.0, "the premise: it waited on the near one"
  assert far.asked == []


def test_a_resting_robot_is_said_to_rest_where_it_is_in_the_way():
  """The words of the issue's failure: a robot resting in the doorway
  3.8 m off read "standing 3.5 m from where it was going" -- nearer the goal
  than the robot, and nowhere on it. On the goal is inside its disc."""
  drive = _Drive([_resting(2.0, 0.0)], says=False)
  drive.pose = (-1.6, 0.0, 0.0)
  tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
  rec = drive.last_drive
  assert (rec["peerAt"], rec["peerM"], rec.get("peerRests")) == ("here", 3.6, True)
  assert gave_up(rec, "Rowan").endswith("(Rowan standing at rest in the way, 3.6 m off)")
  on = _Drive([_resting(GOAL[0] + 0.3, 0.0)], says=False)
  tick.run(STEPPER, on.drive_to_routine(*GOAL, 60.0))
  assert (on.last_drive["peerAt"], on.last_drive["peerM"]) == ("goal", 0.3)


# ---- 1b. with no LIDAR, a way round through floor not yet seen is asked first --------


class _Round(_Drive):
  """`_Drive` whose plan goes round the resting robot, `h` m off the straight
  line both ways (6 m longer than the way past it), until `opens_at`, and
  straight after; the way round crosses floor not yet seen unless `seen`.
  Each step walks 0.08 m straight at the goal, and `steps` keeps when each
  was taken."""

  def __init__(self, others, sensors="cameras", seen=False, h=3.0, **kw):
    super().__init__(others, **kw)
    self.sensors, self.seen, self.h, self.steps = sensors, seen, h, []

  def _plan_to(self, wx, wy):
    x, y, _ = self.pose
    return [(wx, wy)] if self._open() else [(x, y + self.h), (wx, y + self.h), (wx, wy)]

  def _unseen_on(self, way):
    return not self.seen

  def _nav_routine(self, v, w):
    self.steps.append(self.data.time)
    self.data.time += 0.1
    x, y, th = self.pose
    self.pose = (min(GOAL[0], x + 0.08), y, th)
    yield v, w


def test_with_no_lidar_a_way_round_a_resting_robot_through_unseen_floor_is_asked_first():
  """#837's rest_door scene: with the D435's 3 m map the way round a robot
  resting in the door runs through floor not yet seen, so a plan is found,
  nobody is asked, and the walk went round the house for good -- the LIDAR's
  8 m map saw the way round shut, and asked. Now it asks before a step, waits
  while the robot makes way, and walks the way past."""
  drive = _Round([_resting()], opens_at=7.0)
  arrived = tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
  assert arrived, drive.last_drive
  assert [root for root, _ in drive.asked][:1] == ["r2_pluggybot"]
  assert drive.asked[0][1] == [(0.0, 0.0), GOAL], "asked off the way past it"
  assert drive.steps[0] >= 7.0, "no step before the way was open"


def test_with_the_lidar_the_way_round_is_walked_as_it_was():
  """The rule is the cameras' alone: the LIDAR's map says whether the way
  round is shut, and a plan it finds is walked at once, nobody asked."""
  drive = _Round([_resting()], sensors="lidar", opens_at=7.0)
  tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
  assert drive.asked == [] and drive.steps[0] == 0.0


def test_a_no_to_the_way_round_is_heard_once_and_the_way_round_walked():
  """A robot that will not move is asked once in a drive: the way round is
  then walked at once, never stood asking every replan."""
  drive = _Round([_resting()], says=False)
  tick.run(STEPPER, drive.drive_to_routine(*GOAL, 30.0))
  assert len(drive.asked) == 1 and drive.steps[0] == 0.0
  assert drive.pose[0] == GOAL[0], "it walked on"


@pytest.mark.parametrize("why", ["seen", "short", "far", "plugged", "fallen", "standing"])
def test_no_ask_where_the_way_round_is_seen_short_or_the_robot_not_resting_near(why):
  """Asked only where all of it holds: floor not yet seen on the way round,
  the way round `ROUND_M` longer than the way past, and a robot resting
  within `PAST_M`, not plugged in, not down."""
  kw = {"seen": dict(seen=True), "short": dict(h=0.7)}.get(why, {})
  who = {"far": _resting(0.0, -3.1), "plugged": _resting(plugged=(2.0, 0.0, 0.0)),
         "fallen": _resting(down=True), "standing": _resting(resting=False)}.get(why, _resting())
  drive = _Round([who], **kw)
  tick.run(STEPPER, drive.drive_to_routine(*GOAL, 30.0))
  assert drive.asked == [] and drive.steps[0] == 0.0


class _Cut(_Round):
  """`_Round` whose robot cuts the only way today's plan has, from `cut_at` (sim
  s): no plan while the drive would ask first (`_ask_first`, kept in `firsts`,
  `plans_at` when), and from then the way round it while there is one, until
  `shut_at`. `asks` keeps when each ask was made."""

  def __init__(self, others, cut_at=0.0, shut_at=math.inf, **kw):
    super().__init__(others, **kw)
    self.cut_at, self.shut_at = cut_at, shut_at
    self.firsts, self.plans_at, self.asks = [], [], []
    ask, self.ask_way = self.ask_way, lambda *way: self.asks.append(self.data.time) or ask(*way)

  def _plan_to(self, wx, wy):
    self.firsts.append(self._ask_first)
    self.plans_at.append(self.data.time)
    if self.data.time < self.cut_at:
      return [(wx, wy)]
    return None if self._ask_first or self.data.time >= self.shut_at else super()._plan_to(wx, wy)


@pytest.mark.parametrize("says", [False, True])
def test_with_no_lidar_a_robot_that_will_not_clear_the_way_is_gone_round(says):
  """Asked first (#837), and then the way round: at once where it says no,
  after `MAKE_WAY_WAIT_S` where it says yes and stays. From there every plan
  of the drive goes round, and one ask is made in an instant: `_round_unseen`,
  whose way round this is, asks once more, `OTHER_WAIT_S` later."""
  drive = _Cut([_resting()], says=says)
  assert tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0)), drive.last_drive
  waited = drive.steps[0]
  assert MAKE_WAY_WAIT_S <= waited <= MAKE_WAY_WAIT_S + 2 * OTHER_WAIT_S if says else waited == 0.0
  gone = drive.firsts.index(False)
  assert gone and not any(drive.firsts[gone:]) and not drive._ask_first
  assert all(b - a >= OTHER_WAIT_S - 1e-9 for a, b in zip(drive.asks, drive.asks[1:])), drive.asks


def test_a_drive_with_no_way_round_either_ends_there_the_robot_asked_once():
  """No way round it: the drive ends in the instant of the no, `peer`, as with
  the LIDAR, whose one plan never waits for an ask. A later plan that finds
  none asks it again: one no is not its last word."""
  for sensors, firsts in (("cameras", [True, False]), ("lidar", [False])):
    drive = _Cut([_resting()], shut_at=0.0, sensors=sensors, says=False)
    assert not tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
    assert (drive.last_drive["why"], drive.asks, drive.firsts) == ("peer", [0.0], firsts), sensors
  drive = _Cut([_resting()], shut_at=1.0, seen=True, says=False)
  assert not tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
  assert drive.last_drive["why"] == "peer" and len(drive.asks) == 2 and drive.asks[1] >= 1.0


def test_a_no_heard_in_mid_walk_turns_the_walk_round_in_that_instant():
  """The way is cut while it walks (#837): the replan that finds it so asks, is
  told no, and plans the way round there and then. Left to the replan after it,
  the walk went on along its old way, towards that robot, for 2 s more."""
  drive = _Cut([_resting()], cut_at=1.0, says=False)
  assert tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0)), drive.last_drive
  assert drive.firsts[:3] == [True, True, False] and drive.plans_at[1] > 1.0, "the premise: mid-walk"
  assert drive.asks[0] == drive.plans_at[1] == drive.plans_at[2], drive.plans_at


def test_with_no_lidar_a_robot_making_way_finishes_that_before_its_own_walk():
  """Its own walk begins while it steps aside, its way cut by the robot it
  makes way for, which walks and cannot be asked (#837): it stands until the
  step is over, past its stagnation clock too, and only then is a plan made
  round that robot; its patience out first, it ends `peer`. With the LIDAR the
  walk ends there at once, as it did."""
  over = STAGNATION_S + 5.0

  class Aside(_Cut):
    making_way = property(lambda self: "r2_pluggybot" if self.data.time < over else None)

  def walked(patience, **kw):
    drive = Aside([_resting(resting=False)], **kw)
    tick.run(STEPPER, drive.drive_to_routine(*GOAL, patience))
    return drive, drive.last_drive["why"], drive.last_drive["seconds"]
  drive, why, _ = walked(60.0)
  gone = drive.firsts.index(False)
  assert why == "" and over <= drive.plans_at[gone] == drive.steps[0] <= over + OTHER_WAIT_S, drive.plans_at
  assert all(drive.firsts[:gone]) and drive.asks == []
  assert walked(4.0)[1:] == ("peer", 4.0)
  assert walked(60.0, shut_at=0.0, sensors="lidar")[1:] == ("peer", 0.0)


def test_a_front_stop_armed_as_the_wait_wakes_is_the_step_asides_own_to_back_off_from():
  """The same wait, the front stop armed when the walk wakes from it (#837's
  review): the step aside backs off by itself, and a command of the walk's own
  ended it there (13 of 415 on painted doors), so the walk stands until it is
  over. With no step aside under way the walk backs off, as it did."""
  over = 5.0

  class Aside(_Cut):
    steps_aside, moved = True, ()

    @property
    def making_way(self):
      return "r2_pluggybot" if self.steps_aside and self.data.time < over and not self.moved else None
    _backoff_routine = nav.Navigator._backoff_routine

    def _nav_routine(self, v, w):
      if v or w:
        self.moved += (round(self.data.time, 2),)
      yield from super()._nav_routine(v, w)
  for steps_aside in (True, False):
    drive = Aside([_resting(resting=False)])
    drive.steps_aside, drive.backoff_until = steps_aside, OTHER_WAIT_S + 0.5
    tick.run(STEPPER, drive.drive_to_routine(*GOAL, 60.0))
    assert (drive.moved[0] >= over) is steps_aside, (steps_aside, drive.moved[:3])


class _Stood(_Round):
  """`_Round` spent at its stand-in: its plan ends where it stands, so its
  waypoints are spent at every step and it replans every step (#439's case);
  the way past is no shorter, so nobody is asked. `pasts` keeps when each way
  past was planned, `plans` how many plans were made."""

  def __init__(self, others, **kw):
    super().__init__(others, **kw)
    self.pasts, self.plans_made = [], 0

  def _plan_to(self, wx, wy):
    self.plans_made += 1
    x, y, _ = self.pose
    return [(x, y)]

  def _route_past(self, root, wx, wy):
    self.pasts.append(self.data.time)
    return [(wx, wy)]

  def _nav_routine(self, v, w):
    self.data.time += 0.1
    yield v, w


def test_a_way_round_nobody_is_asked_for_is_looked_for_once_in_other_wait_s():
  """#837's review: the look for one to ask plans the way past every robot
  resting near, and only an ask held it off for `OTHER_WAIT_S` -- a walk
  spent at its stand-in with nobody to ask planned the way past at every
  step (101 times in 10 s), #439's 139 s of planning again. Looked for once
  in `OTHER_WAIT_S` at most, asked or not."""
  drive = _Stood([_resting()], says=False)
  tick.run(STEPPER, drive.drive_to_routine(*GOAL, 10.0))
  assert drive.plans_made >= 50, "the premise: it replanned at every step"
  assert drive.asked == [] and drive.pasts, drive.pasts
  gaps = [b - a for a, b in zip(drive.pasts, drive.pasts[1:])]
  assert min(gaps) >= OTHER_WAIT_S - 1e-9, (len(drive.pasts), gaps)


def test_a_robot_come_to_rest_is_looked_for_at_the_replan_that_drops_the_plan():
  """...but a robot that comes to rest (or into sight) drops the plan, and
  the replan that change makes looks for it at once, as before the bound:
  held to the last look's `OTHER_WAIT_S`, the walk went on round to its next
  replan (2.1 s here) before it asked."""
  drive = _Round([], opens_at=None)
  drive.others = [lambda: KeepClear(2.0, 0.0, root="r2_pluggybot",
                                    resting=drive.data.time >= 1.0)]
  asked_at = []
  drive.ask_way = lambda root, route: asked_at.append(drive.data.time) or False
  tick.run(STEPPER, drive.drive_to_routine(*GOAL, 6.0))
  assert asked_at, "the premise: the way round is asked for"
  assert 1.0 <= asked_at[0] <= 1.0 + 2 * nav.DOWN_CHECK_S + 1e-9, asked_at


def test_unseen_on_reads_the_planner_grid_along_the_way():
  """`_unseen_on`: a cell neither free nor solid by the planner's thresholds
  anywhere along the way from the robot, its segments sampled a cell apart --
  never only at the waypoints."""
  from pluggybot.mapping.frontier import FREE_THRESH
  from pluggybot.mapping.occupancy_grid import OccupancyGrid
  g = OccupancyGrid(-1.0, -1.0, 6.0, 4.0)
  g.grid[:] = FREE_THRESH - 1.0
  m = SimpleNamespace(grid=g, pose=(0.0, 0.0, 0.0), _planning_grid=lambda: g.grid)
  way = [(0.0, 3.0), (5.0, 3.0)]
  assert not nav.Navigator._unseen_on(m, way)
  g.grid[g.world_to_cell(2.5, 3.0)[1], g.world_to_cell(2.5, 3.0)[0]] = 0.0
  assert nav.Navigator._unseen_on(m, way)
  assert not nav.Navigator._unseen_on(m, [(5.0, 0.0)])


# ---- 2. the resting body: who makes way, where to, and the step ------------------


@pytest.fixture(scope="module")
def house():
  return hw.home_spec().compile()


#: A wall at x 2 with a 1 m door (y 0.25..1.25) in the open floor of a map
#: laid free everywhere else; the resting robot lies in the door, the asker
#: walks from the west of it to the east.
DOOR = (2.0, 0.75)
ASKER = (0.5, 0.75)
EAST = (4.0, 0.75)


def _door_map(m):
  g = m.grid
  g.grid[:] = -5.0
  wall = g.world_to_cell(DOOR[0], 0.0)[0]
  lo, hi = g.world_to_cell(0.0, 0.25)[1], g.world_to_cell(0.0, 1.25)[1]
  g.grid[:, wall:wall + 2] = 5.0
  g.grid[lo:hi, wall:wall + 2] = -5.0


def _mission(house, at=DOOR, resting=True):
  """A humanoid at `at` in the house, the door's map laid and the asker
  west of it, resting (no motion command for `REST_S`) unless told not:
  its body, to close, and its mission."""
  body = HumanoidBody(house, mujoco.MjData(house), realtime=False, grid_bounds=BOUNDS)
  body.start_at(*at, 0.0)
  m = body.mission
  _door_map(m)
  m.others = [lambda: KeepClear(*ASKER, root="pluggybot")]
  m.last_motion_t = -REST_S if resting else float(m.data.time)
  m._plan_memo = None
  return body, m


def _route():
  return [ASKER, DOOR, EAST]


def test_the_way_past_a_robot_is_planned_afresh_never_the_held_plan(house):
  """The way a robot is asked off is the plan WITHOUT it (`_route_past`),
  made afresh -- never `_plan_to`'s memo (#559): moved into the Navigator,
  the memo answered the plan just made with that robot in the door, None,
  and nobody was ever asked to make way."""
  body, m = _mission(house, at=ASKER, resting=False)
  try:
    m.others = [lambda: KeepClear(*DOOR, root="r2_pluggybot", resting=True)]
    assert m._plan_to(*EAST) is None, "the premise: its disc shuts the door"
    assert m._route_past("r2_pluggybot", *EAST) is not None
  finally:
    body.close()


def _off(route, x, y) -> float:
  """How far (x, y) is from a polyline."""
  best = math.inf
  for (ax, ay), (bx, by) in zip(route[:-1], route[1:]):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
    best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
  return best


def test_the_spot_is_off_the_way_on_floor_it_has_seen_and_near(house):
  """Out of the disc the asker keeps round it, by `aside_clear_m` of every
  point of the way, so the way it sent is open whatever it plans next; on
  floor it has seen; the nearest by its own walk -- here, a step through
  the door and to one side. Measured on the planner's 10 cm lattice, cell
  to cell: a cell's middle may lie half a cell nearer the way."""
  body, m = _mission(house)
  try:
    x, y = m.aside_spot(_route())
    clear = (m.OTHER_ROBOT_CELLS + 3) * m.grid.resolution
    assert m.aside_clear_m == pytest.approx(clear)
    assert _off(_route(), x, y) >= clear - 0.05
    assert math.dist((x, y), DOOR) < 1.5, "the nearest, not anywhere off the way"
    gx, gy = m.grid.world_to_cell(x, y)
    assert m.grid.grid[gy, gx] < 0
  finally:
    body.close()


def _corridor(m, rooms=()):
  """A corridor 1.2 m wide, x -1..6, and rooms off it to the north, each
  `(x0, x1, logodds)`: seen (-5) or not (0); walls everywhere else."""
  g = m.grid
  g.grid[:] = 5.0
  row = lambda y: g.world_to_cell(0.0, y)[1]   # noqa: E731
  col = lambda x: g.world_to_cell(x, 0.0)[0]   # noqa: E731
  g.grid[row(0.0):row(1.2), col(-1.0):col(6.0)] = -5.0
  for x0, x1, seen in rooms:
    g.grid[row(1.2):row(3.2), col(x0):col(x1)] = seen


@pytest.mark.parametrize("room", ["unseen", "past the asker"])
def test_the_spot_is_never_on_floor_it_has_not_seen_nor_past_the_asker(house, room):
  """The robot lies in a corridor the way runs along; the only floor off
  the way is a room it has not SEEN beside it -- an aside into the unknown
  is a walk into a wall -- or one it has, behind the asker, whose disc it
  may not walk through. Neither is an aside: there is none."""
  body, m = _mission(house, at=(3.0, 0.6))
  try:
    _corridor(m, [(3.5, 4.5, 0.0)] if room == "unseen" else [(0.0, 1.0, -5.0)])
    m.others = [lambda: KeepClear(1.5, 0.6, root="pluggybot")]
    assert m.aside_spot([(1.5, 0.6), (5.5, 0.6)]) is None
  finally:
    body.close()


def test_there_is_no_spot_in_a_corridor_the_way_runs_the_length_of(house):
  """A corridor 1.2 m wide that the way runs along: nowhere in it is far
  enough off the way, so there is no aside, the robot says no, and the
  asker gives up as it did."""
  body, m = _mission(house, at=(2.0, 0.6))
  try:
    m.grid.grid[:] = 5.0
    lo, hi = m.grid.world_to_cell(0.0, 0.0)[1], m.grid.world_to_cell(0.0, 1.2)[1]
    x0, x1 = m.grid.world_to_cell(-1.0, 0.0)[0], m.grid.world_to_cell(9.0, 0.0)[0]
    m.grid.grid[lo:hi, x0:x1] = -5.0
    m.others = [lambda: KeepClear(0.5, 0.6, root="pluggybot")]
    way = [(0.5, 0.6), (8.0, 0.6)]
    assert m.aside_spot(way) is None
    assert m.make_way(way, "pluggybot") is False and m.making_way is None
    assert m.way_refused == "no spot"
  finally:
    body.close()


@pytest.mark.parametrize("busy", ["standing", "charging", "working", "walking",
                                  "getting up"])
def test_only_a_resting_body_free_to_makes_way(house, busy):
  """Resting and nothing else: not standing yet (it moves on its own), not
  plugged in at its station, not with a hand out, not waiting inside a
  walk of its own (#395's head-on hold is that walk's to settle), not
  getting up -- and it says which (`way_refused`)."""
  body, m = _mission(house, resting=busy != "standing")
  try:
    if busy == "charging":
      port = m.port_eqs[0]                       # the house's station's, of three (#560)
      m.data.eq_active[port] = 1
    elif busy == "working":
      m.reach.phase["right"] = "hold"
    elif busy == "walking":
      m.driving = 1
    elif busy == "getting up":
      m.legs = "getup"
    assert m.make_way(_route(), "pluggybot") is False and m._aside is None
    assert m.way_refused == busy
  finally:
    body.close()


def test_a_resting_body_asked_steps_aside_beneath_a_still_command(house):
  """The rule beneath whatever the body holds: asked, it says yes once (an
  ask while it moves is the same yes); under a STILL command it walks the
  drive's law along a plan to the spot; there, STILL, and the record says
  so."""
  body, m = _mission(house)
  try:
    assert m.make_way(_route(), "pluggybot") and m.making_way == "pluggybot"
    aside = m._aside
    assert m.make_way(_route(), "pluggybot") and m._aside is aside
    cmd = m._aside_command(hmi.STILL, float(m.data.time))
    assert any(cmd) and aside["waypoints"], cmd
    tx, ty = aside["to"]
    m._set_pose(tx, ty, 0.0)
    aside["waypoints"] = []
    assert m._aside_command(hmi.STILL, float(m.data.time)) == hmi.STILL
    assert m.making_way is None and m.asides == 1
    assert m.last_aside["why"] == "aside" and m.last_aside["by"] == "pluggybot"
    assert m.last_aside["from"] == DOOR and m.last_aside["at"] == (tx, ty)
  finally:
    body.close()


def test_its_own_walk_a_fall_and_a_hand_out_end_the_step_aside(house):
  """A command that moves is the body's own business, and takes over at
  once, unchanged; a fall ends it too -- the get-up has the legs -- and so
  does a hand out."""
  body, m = _mission(house)
  try:
    walk = (0.4, 0.0, 0.0)
    m.make_way(_route(), "pluggybot")
    assert m._aside_command(walk, float(m.data.time)) == walk
    assert m.last_aside["why"] == "its own walk" and m._aside is None
    m.make_way(_route(), "pluggybot")
    m.legs = "getup"
    assert m._aside_command(hmi.STILL, float(m.data.time)) == hmi.STILL
    assert m.last_aside["why"] == "fell" and m.asides == 2
    m.legs = "stand"
    m.make_way(_route(), "pluggybot")
    m.reach.phase["right"] = "hold"
    assert m._aside_command(hmi.STILL, float(m.data.time)) == hmi.STILL
    assert m.last_aside["why"] == "arm out" and m.asides == 3
  finally:
    body.close()


@pytest.mark.parametrize("how", ["stood up", "forgot its world"])
def test_a_stand_up_or_a_forgotten_world_drops_the_step_aside(house, how):
  """#580: stood up somewhere else (`start_at`), or a robot after a true
  death (`forget_world`), it makes way for nobody. Left under way, a robot
  stood up walked on to the spot it had been stepping to, until it got
  there or `ASIDE_BUDGET_S` ran out. Dropped unsaid: a stand-up says in
  its own line what happened, and a new robot hears nothing of the old."""
  body, m = _mission(house)
  try:
    assert m.make_way(_route(), "pluggybot") and m._aside is not None
    if how == "stood up":
      body.start_at(*EAST, 0.0)
    else:
      body.forget_world()
    assert m._aside is None and body.making_way is None
    assert m.asides == 0 and m.last_aside is None
  finally:
    body.close()


# ---- 3. the pair's channel, a death, and what is said ---------------------------


def test_the_pair_asks_through_the_other_lifecycle_and_says_what_it_did(tmp_path):
  """Wired by the pair (one line): the others say who they are and whether
  they rest, a drive's ask reaches the other robot's lifecycle, which
  refuses when it is dead and otherwise hands it to its body, says so as
  it stands, remembers the step once it is over -- the body moved and the
  mind did not decide it -- and holds a restart's save off meanwhile."""
  from pluggybot.continuation import Keeper
  from pluggybot.pair import build_pair
  me, peer = build_pair(HUMANOID_HOME, errands=("none", "none"),
                        thoughts_root=str(tmp_path / "thoughts"))
  try:
    peer.body.start_at(*DOOR, 0.0)
    _door_map(peer.body.mission)
    me.body.start_at(*ASKER, 0.0)
    keep = me.body.others[0]()
    assert (keep.root, keep.resting) == (peer.root, False)
    peer.body.mission.last_motion_t = -REST_S       # stood still: at rest
    assert me.body.others[0]().resting
    peer.dead = {"cause": "flat"}
    assert me.body.ask_way(peer.root, _route()) is False
    peer.dead = None
    assert me.body.ask_way(peer.root, _route()) is True
    assert peer.body.making_way == me.root
    assert peer.status.startswith(f"MAKE WAY: resting across {me.robot_name}'s way")
    assert Keeper([me, peer], path=str(tmp_path / "w.npz")).busy()
    peer.body.mission._end_aside("aside", hmi.STILL)
    peer._aside_step()
    peer._aside_step()
    lines = [ln for ln in peer.thoughts.read("History.md").splitlines()
             if "aside" in ln]
    assert len(lines) == 1 and f"aside for {me.robot_name}, whose way I was standing in" in lines[0]
  finally:
    for life in (me, peer):
      life.body.close()


def test_a_seat_wait_asks_only_a_robot_resting_on_the_seat():
  """A wait for the charging seat walks nowhere, so it asks through
  `ask_off` (#455): the robot resting ON the seat it waits for, off the way
  there from where it stands -- never one only near it, which may be
  plugged in a metre past it and would say no for as long as it charged."""
  on = _Drive([_resting(GOAL[0] + 0.2, 0.0)])
  assert on.ask_off(*GOAL, {}, beyond=((6.0, 0.0),)) is True
  assert on.asked == [("r2_pluggybot", [(0.0, 0.0), GOAL, (6.0, 0.0)])]
  near = _Drive([_resting(GOAL[0] + 1.0, 0.0)])
  assert near.ask_off(*GOAL, {}) is False and near.asked == []


# ---- 4. two bodies on one spot (#455's closing reading) -----------------------------

#: How far apart the pair's bodies lay at afb473a's jams, true: 0.05-0.2 m,
#: on the dock's standoff, before the pair collided (#455).
ON_TOP_M = 0.1
HERE = (0.5, 0.75)


def test_a_robot_lying_on_another_plans_out_of_its_disc(house):
  """Inside another robot's disc deeper than the halo escape reaches (0.70
  m round one resting, against 0.50), a plan found no first cell, and every
  walk of the pair gave up in 0 s at the dock for up to 25 minutes. It
  plans out of the disc by the nearest way, and round the rest of it; and
  a place to clear the rack to is one it can reach."""
  body, m = _mission(house, at=HERE)
  try:
    m.grid.grid[:] = -5.0
    other = (HERE[0] + ON_TOP_M, HERE[1])
    m.others = [lambda: KeepClear(*other, root="r2_pluggybot", resting=True)]
    plan = m._plan_to(*EAST)
    assert plan is not None, "no first cell inside the other's disc"
    reach = m.OTHER_ROBOT_CELLS * m.grid.resolution
    assert min(math.dist(p, other) for p in plan) > reach, plan
    assert m.reachable([(-2.0, 0.75)]) == [True]
  finally:
    body.close()


def test_a_robot_walks_out_of_a_disc_on_its_own_side_of_a_wall(house):
  """...but never through a wall (#455's review): picked by distance alone,
  the first cell out of a fallen robot's disc (0.90 m) was across the
  house's 4 cm wall from a robot 0.2 m off it, so a plan began in the
  garden and walked into the wall. Walked out over the floor, it keeps to
  its own side, and the far side is no place it can reach."""
  body, m = _mission(house, at=(1.8, 0.75))
  try:
    g = m.grid
    g.grid[:] = -5.0
    wall = g.world_to_cell(2.0, 0.0)[0]
    g.grid[:, wall] = 5.0                      # one cell, the length of the map
    m.others = [lambda: KeepClear(1.5, 0.75, root="r2_pluggybot", down=True)]
    plan = m._plan_to(1.0, 3.0)
    assert plan is not None and max(x for x, _ in plan) < 2.0, plan
    m._plan_memo = None
    assert m._plan_to(3.0, 0.75) is None, "planned across a wall with no door"
    assert m.reachable([(3.0, 0.75), (1.0, 3.0)]) == [False, True]
  finally:
    body.close()


def test_a_robot_lying_on_the_asker_steps_out_of_its_disc(house):
  """...and asked, the robot lying under the asker found no floor to walk
  to from inside the asker's disc, and said no ("no spot"), both ways
  round, on the pair's own live maps. It walks out of the disc to a spot
  off the way, and its step starts there too."""
  body, m = _mission(house, at=HERE)
  try:
    m.grid.grid[:] = -5.0
    asker = (HERE[0] + ON_TOP_M, HERE[1])
    m.others = [lambda: KeepClear(*asker, root="pluggybot", resting=True)]
    way = [asker, (-3.0, 0.75)]
    spot = m.aside_spot(way)
    assert spot is not None, "no spot from inside the asker's disc"
    assert _off(way, *spot) >= m.aside_clear_m - 0.05
    assert m.make_way(way, "pluggybot") and m.making_way == "pluggybot"
    cmd = m._aside_command(hmi.STILL, float(m.data.time))
    assert any(cmd) and m._aside["waypoints"], m.last_aside
  finally:
    body.close()


# ---- 5. whose body a walk met -----------------------------------------------------


def test_a_stall_or_a_press_is_another_robots_where_its_report_puts_its_body():
  """`Navigator.robot_at`, in this body's own frame: a point of it within the
  disc `peer_on_the_goal` reads round another robot's reported pose."""
  d = _Drive([lambda: KeepClear(0.8, 0.6, root="pluggybot", resting=True)])
  d.pose = (0.5, 0.0, math.pi / 2)           # facing +y
  assert d.robot_at(0.35, 0.0)               # its front, (0.5, 0.35): 0.39 m off
  assert not d.robot_at(-0.35, 0.0)          # its back, (0.5, -0.35): 1.0 m off
  assert d.robot_at(0.3, -0.3)               # front right, (0.8, 0.3): 0.3 m off
  assert not d.robot_at(0.3, 0.3)            # front left, (0.2, 0.3): 0.67 m off
  assert not _Drive([]).robot_at(0.35, 0.0)
