"""A failed job says what failed (issue #350).

Most of the deployed robots' open tickets, and the belief that kept both
from the lab, came from words that named the wrong failure: "no ink reached
whiteboard_b" fourteen times in a day for a pen that never got there, "the
feed plate was never pressed" for a route that gave up in the living room,
"stopped 9.1 m short" read as the pack. The jobs those words were about
went with the quadruped (#559); the drive's words, a charge's, a find's
and an explore's stand. One fast test per rule, each stubbing what is not
under test; nothing flies.
"""

import math
import re
from types import SimpleNamespace

import pytest

from pluggybot import tick
from pluggybot.activity import cage
from pluggybot.body import NOT_SEEN, KeepClear, StubBody
from pluggybot.economy import scoring
from pluggybot.humanoid.mission import HumanoidMission
from pluggybot.lifecycle import (NEAR_STANDOFF_M, HUMANOID_HOME, HubLifecycle, board_book,
                                 world_config)
from pluggybot.navigator import DRIVE_GAVE_UP, gave_up
from pluggybot.procedure import steps as st
from pluggybot.robot import SECOND

from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path

STEPPER = SimpleNamespace(step=lambda *a: None)


def _history(life) -> list[str]:
  return [ln for ln in life.thoughts.read("History.md").splitlines() if ln.strip()]


def _life(**kw):
  """The loop on a stub body that says why a drive gave up in the served
  body's own words (`navigator.gave_up`), with the house's boards."""
  cfg = world_config(HUMANOID_HOME)
  body = StubBody(grid_bounds=cfg["grid_bounds"])
  body.gave_up = gave_up
  return stub_life(body=body, boards=board_book(HUMANOID_HOME), **kw)


def _stalled_at(life, seconds=60.0, short=3.0):
  """A drive stub that gives up the way the real one records it."""
  def drive(x, y, timeout=90.0, stop=None):
    life.body.last_drive = {"why": "stalled", "goal": (x, y),
                            "seconds": seconds, "shortM": short}
    return tick.result(False)
  return drive


# ---- 2. a drive that gives up says why ----------------------------------------


class _Drive:
  """`drive_to_routine`'s own `self` -- the served body's (`HumanoidMission`,
  whose drive is the `Navigator`'s) -- with the planner and the legs
  stubbed: every command is 0.1 s, and the robot moves `step` m along x."""
  drive_to_routine = HumanoidMission.drive_to_routine
  sensors = "lidar"
  held_s = HumanoidMission.held_s
  _drove = HumanoidMission._drove
  _at_stand_in = HumanoidMission._at_stand_in
  _other_in_the_way = HumanoidMission._other_in_the_way
  _ask_way = HumanoidMission._ask_way
  _bodies = HumanoidMission._bodies
  peer_on_the_goal = HumanoidMission.peer_on_the_goal
  _cells = HumanoidMission._cells
  _left = HumanoidMission._left
  _known_cells = HumanoidMission._known_cells
  PROGRESS_ALONG_ROUTE = HumanoidMission.PROGRESS_ALONG_ROUTE
  PROGRESS_MAP_GROWTH = HumanoidMission.PROGRESS_MAP_GROWTH
  NEW_ROUTE_M = HumanoidMission.NEW_ROUTE_M
  # ...its measured sizes, which the drive reads off its body
  BACKOFF_V, PEER_CLEARANCE_M = HumanoidMission.BACKOFF_V, HumanoidMission.PEER_CLEARANCE_M
  OTHER_ROBOT_CELLS = HumanoidMission.OTHER_ROBOT_CELLS
  DOWN_ROBOT_CELLS = HumanoidMission.DOWN_ROBOT_CELLS
  WAYPOINT_PASSED_M = HumanoidMission.WAYPOINT_PASSED_M
  ask_way, driving = None, 0

  def __init__(self, plan, step=0.0, others=(), sighting=None, cut=False):
    import numpy as np
    self.data = SimpleNamespace(time=0.0)
    self.grid = SimpleNamespace(resolution=0.05, grid=np.zeros((4, 4)))
    self._cut = cut
    self.pose = (0.0, 0.0, 0.0)
    self.others = list(others)
    self.backoff_until, self.peer_holds = 0.0, 0
    self.last_drive, self._stand_in = None, None
    self._plan, self._step, self._sighting = plan, step, sighting

  def _plan_to(self, wx, wy):
    return self._plan(self)

  def _route_cut_by_others(self, wx, wy):
    return self._cut

  def peer_sighting(self):
    return self._sighting

  def _nav_routine(self, v, w):
    self.data.time += 0.1
    self.pose = (self.pose[0] + self._step, self.pose[1], 0.0)
    yield v, w

  def _drive_routine(self, seconds, v, w):
    self.data.time += seconds
    yield v, w


def _drive(fake, goal=(5.0, 0.0), timeout=60.0):
  arrived = tick.run(STEPPER, fake.drive_to_routine(*goal, timeout))
  return arrived, fake.last_drive


def _stand_in(fake):
  fake._stand_in = (0.2, 0.0)
  return [(0.2, 0.0)]


def test_the_lead_moves_no_point_and_leaves_a_pass_alone():
  """A failed verdict leads with the errand's own failure (#350), and that is
  all the lead does: the points and the metrics are the bare verdict's, and
  a pass is never told it failed."""
  failed = "out of time"
  short = {"asked": 25, "taken": 0, "to": "r2_pluggybot", "why": "held less"}
  v = scoring.evaluate("take", short, failed=failed)
  bare = scoring.evaluate("take", short)
  assert v.reason == f"{failed} -- {bare.reason}"
  assert (v.ok, v.points, v.metrics) == (bare.ok, bare.points, bare.metrics)
  won = scoring.evaluate("take", {**short, "taken": 25, "why": ""}, failed=failed)
  assert won.ok and won.points > 0 and not won.reason.startswith(failed)


CAUSES = {
  # the planner found nothing at all
  "no plan": (_Drive(lambda f: None), "no_route"),
  # ...or only a stand-in, and the robot stood at it
  "stand-in": (_Drive(_stand_in), "no_route"),
  # a plan it could not make progress along
  "stalled": (_Drive(lambda f: [(5.0, 0.0)]), "stalled"),
  # the other robot's disc is what cut the route
  "disc": (_Drive(lambda f: None, others=[lambda: (5.0, 0.3)], cut=True), "peer"),
  # waited for the other robot beside it until the time ran out
  "waited": (_Drive(lambda f: [(5.0, 0.0)], others=[lambda: (0.5, 0.0)]), "peer"),
  # held for a body the depth camera saw in the corridor
  "held": (_Drive(lambda f: [(5.0, 0.0)], sighting=0.3), "peer"),
  # a robot LYING on the goal: never waited for (#365), and its disc made
  # the goal a stand-in -- "no route" until the review
  "lying": (_Drive(_stand_in, others=[lambda: KeepClear(5.0, 0.1, True)]), "peer"),
  # still making progress when the budget ran out
  "clock": (_Drive(lambda f: [(100.0, 0.0)], step=0.02), "timeout"),
}


@pytest.mark.parametrize("case", list(CAUSES))
def test_each_way_a_drive_gives_up_is_recorded_as_itself(case):
  fake, cause = CAUSES[case]
  arrived, rec = _drive(fake, goal=(100.0, 0.0) if case == "clock" else (5.0, 0.0),
                        timeout=5.0 if case == "clock" else 60.0)
  assert arrived is False and rec["why"] == cause, rec
  assert rec["why"] in DRIVE_GAVE_UP


def test_the_four_causes_read_differently_and_an_arrival_reads_none():
  said = {cause: gave_up(_drive(CAUSES[case][0], goal=(100.0, 0.0) if case == "clock"
                                else (5.0, 0.0), timeout=5.0 if case == "clock" else 60.0)[1])
          for case, (_, cause) in CAUSES.items() if case in ("no plan", "stalled",
                                                              "disc", "clock")}
  assert "no route over the floor mapped so far" in said["no_route"]
  assert "stalled, no progress for 10 s" in said["stalled"]
  assert "the other robot standing 0.3 m from where it was going" in said["peer"]
  assert "out of time" in said["timeout"]
  assert len({s[s.index("("):] for s in said.values()}) == 4
  near = _Drive(lambda f: [])
  near.pose = (4.95, 0.0, 0.0)
  arrived, rec = _drive(near)
  assert arrived is True and rec["why"] == ""


def test_a_robot_lying_on_the_goal_is_said_to_lie_there():
  _, rec = _drive(CAUSES["lying"][0])
  assert (rec["peerAt"], rec["peerM"], rec["peerDown"]) == ("goal", 0.1, True)
  assert gave_up(rec, "Rowan").endswith("(Rowan lying 0.1 m from where it was going)")
  beside = {**rec, "peerAt": "here", "peerM": 0.4}
  assert gave_up(beside, "Rowan").endswith("(Rowan lying in the way, 0.4 m off)")


def test_a_stand_in_from_an_earlier_drive_is_not_this_drives():
  """`_stand_in` is the last PLAN's, and a drive starts without one."""
  fake = _Drive(lambda f: [(5.0, 0.0)])           # plans, and no stand-in
  fake._stand_in = (0.1, 0.0)                     # ...one left by a drive before
  assert _drive(fake)[1]["why"] == "stalled"


def _counter(cols=80, edge=60):
  """4 m x 3 m of floor the map holds free, a counter from x = 3 m (column
  `edge`) to the east wall, on the planner's own `self` (`test_unknown`'s:
  no world, no body, a plan each call)."""
  import numpy as np

  from test_unknown import FREE, WALL
  g = np.full((60, cols), FREE)
  g[:, edge:] = WALL
  return g


class _Stood:
  """`_Nav` driven: the Navigator's own `drive_to_routine` over its own
  planner on a synthetic map, the legs stubbed -- every command 0.1 s, and
  the robot never moves from where it was put."""

  @staticmethod
  def at(logodds, at):
    from test_unknown import _Nav

    class Stood(_Nav):
      def _nav_routine(self, v, w):
        self.data.time += 0.1
        yield v, w

      def _drive_routine(self, seconds, v, w):
        self.data.time += seconds
        yield v, w

      def peer_sighting(self):
        return None
    walk = Stood(logodds, at)
    walk.backoff_until, walk.peer_holds, walk.last_drive = 0.0, 0, None
    return walk


def test_a_walk_that_stood_at_its_stand_in_by_something_its_map_holds_says_so():
  """#700 (11-12, Luca's `door_run21`/`22`): a goal 1 cm in front of the
  counter's edge is inside the keep-off a walk keeps from what its map
  holds solid, so the plan ends at a stand-in, the nearest place to stand
  -- and the walk that stood there said "no route over the floor mapped so
  far", three times, which the robot read as floor not yet mapped and gave
  its walks up for. Flown through the Navigator's own drive and planner, the
  record says what kept it off -- a field, never a fifth cause -- and its
  words say it: how far the goal is from that, and how far the robot stood;
  so does a walk its patience ended there."""
  goal = (2.99, 1.52)
  first = _Stood.at(_counter(), (1.0, 1.5))
  first._plan_to(*goal)
  assert first._stand_in is not None, "the premise: the plan ends short of the counter"
  walk = _Stood.at(_counter(), first._stand_in)       # ...where the walk stands
  assert tick.run(STEPPER, walk.drive_to_routine(*goal, 60.0)) is False
  rec = walk.last_drive
  assert rec["why"] == "no_route", rec
  assert rec["standIn"] == {"solidM": 0.01, "standM": 0.45, "keepM": 0.35}
  assert gave_up(rec) == (
    "the drive gave up 0.4 m short after 10 s (the goal is 0.01 m from something the map "
    "holds solid, nearer than a walk keeps, and the robot stood 0.45 m from it)")
  # ...and one its patience ended there before it stagnated, out of time
  short = _Stood.at(_counter(), first._stand_in)
  assert tick.run(STEPPER, short.drive_to_routine(*goal, 5.0)) is False
  assert short.last_drive["why"] == "timeout" and "standIn" in short.last_drive
  assert gave_up(short.last_drive).endswith(
    "(out of time: the goal is 0.01 m from something the map holds solid, nearer than a "
    "walk keeps, and the robot stood 0.45 m from it)")
  # ...as is a find's walk in its trace, the log's
  assert st._walk_trace({**rec, "seconds": 12.0}) == (
    "no_route 0.44 m short after 12 s solidM=0.01 standM=0.45 keepM=0.35")
  # ...and a stand-in nothing the map holds made is said as it was
  _, bare = _drive(CAUSES["stand-in"][0])
  assert bare["why"] == "no_route" and "standIn" not in bare
  assert gave_up(bare).endswith("(no route over the floor mapped so far)")


def test_the_map_keeps_a_walk_off_a_goal_exactly_where_its_plan_does():
  """`_solid_by` reads the map as the planner does (`map_costs`' taxicab
  keep-off, on the lattice's cell, `optimistic.BLOCK`): every goal from
  0.7 m before a counter's edge onto it, a centimetre apart, is kept off by
  the map exactly where the planner's lattice cell for it is no floor -- so
  the words never say a walk keeps off a goal it can stand on, nor miss one
  it cannot -- and round a post one cell wide, every goal 2 cm apart within
  0.6 m of it: diagonally the keep-off is a taxicab's. "Nearer than a walk
  keeps" is said only inside the keep-off `drive_to`'s text states; past
  it, where the lattice keeps a goal off a cell more, "about as near"."""
  import numpy as np

  from pluggybot.mapping import optimistic as op
  from test_unknown import FREE, WALL, _Nav
  said = set()

  def agrees(walk, lattice, x, y):
    cx, cy = walk.grid.world_to_cell(x, y)
    at = (cx // op.BLOCK, cy // op.BLOCK)
    kept = walk._solid_by(walk.grid.grid, x, y, op.BLOCK)
    assert (kept is not None) == bool(np.isinf(lattice[at[1], at[0]])), (x, y, kept)
    if kept is not None:
      walk._kept_by = kept
      rec = walk._stood_off(x, y)
      words = gave_up({"why": "no_route", "shortM": 0.5, "seconds": 10.0, "standIn": rec})
      near = ("nearer than" if round(rec["solidM"], 2) < round(rec["keepM"], 2)
              else "about as near as")
      assert f", {near} a walk keeps," in words, (rec, words)
      said.add(near)
    return kept
  def lattice_of(walk):
    return op.coarsen(op.map_costs(walk.grid.grid, walk.INFLATION_CELLS))
  counter = _Nav(_counter(cols=140, edge=100), (1.0, 1.5))   # its edge at x = 5 m
  lattice = lattice_of(counter)
  for i in range(80):
    x = 4.3 + 0.01 * i + 0.003
    kept = agrees(counter, lattice, x, 1.513)
    if kept is not None:
      assert counter._stood_off(x, 1.513)["solidM"] == round(max(0.0, 5.0 - x), 3), (x, kept)
  assert said == {"nearer than", "about as near as"}
  # ...decided on the number as said: 0.348 reads "0.35", never nearer than 0.35
  edge = gave_up({"why": "no_route", "shortM": 0.5, "seconds": 10.0,
                  "standIn": {"solidM": 0.348, "standM": 0.45, "keepM": 0.35}})
  assert "is 0.35 m from something the map holds solid, about as near as a walk keeps" in edge
  post = np.full((60, 140), FREE)
  post[30, 100] = WALL                            # (5.0, 1.5) to (5.05, 1.55)
  walk = _Nav(post, (1.0, 1.5))
  lattice = lattice_of(walk)
  kept = [agrees(walk, lattice, 5.025 + 0.02 * i, 1.525 + 0.02 * j)
          for i in range(-30, 31) for j in range(-30, 31)]
  assert 0 < sum(k is not None for k in kept) < len(kept)


def test_a_goal_by_a_counter_on_the_planners_own_map_is_kept_off_and_one_shut_off_has_no_route():
  """#700 on the planner itself (`_plan_to`, as a body calls it): the map's
  cell is found as the stand-in is chosen, on the grid that plan was made
  on, and kept with it -- a plan held (`_plan_to`'s memo) and one made for
  another robot's sake (`_route_past`) put it back -- and a goal past the
  grid's edge is judged where it is: within a fence's keep-off, kept off by
  it, and further, past anything on the map (#700's second review: judged
  at the edge cell the planner clamps it to, 16 m past read "0.00 m ...
  about as near"). A goal the walls it has seen shut it off from says "no
  route", as it did; so does one by the counter's edge, for a robot its map
  has walled in (laid inside the counter, past where a walk may step out of
  a keep-off)."""
  import numpy as np

  from test_unknown import FREE, WALL, _Nav, _room_with_a_door
  g = _counter()
  n = _Nav(g, (1.0, 1.5))
  goal = (2.99, 1.52)
  n._plan_to(*goal)
  kept = n._kept_by
  assert n._stand_in is not None and kept == pytest.approx((3.0, 1.5)), kept
  n.REPLAN_HOLD_S = 10.0                          # ...held: the same plan, its cause with it
  n._plan_to(*goal)
  n._kept_by = None
  n._plan_to(*goal)
  assert n._kept_by == kept
  n._route_past("r2_pluggybot", 1.0, 1.0)         # ...a plan to open floor, for a robot's sake
  assert n._kept_by == kept
  old = _Nav(g, (1.0, 1.5), optimistic=False)     # A*'s stand-in, over floor it has seen
  old._plan_to(*goal)                             # ...stands in for floor unseen too:
  assert old._stand_in is not None and old._kept_by is None, "it claims nothing"
  past = _Nav(_counter(cols=80, edge=78), (1.0, 1.5))   # a fence at the grid's east edge
  past._plan_to(4.2, 1.5)                         # ...a goal 0.2 m past it
  assert past._stand_in is not None and past._kept_by[0] == pytest.approx(3.95)
  past._at = past._stand_in
  assert past._drove(4.2, 1.5, 0.0, "no_route") is False
  assert past.last_drive["standIn"]["solidM"] == 0.2
  for far in (4.6, 20.0):                         # ...and goals past its keep-off
    past._plan_to(far, 1.5)
    assert past._stand_in is not None and past._kept_by is None, far
  west = np.full((60, 80), FREE)
  west[:, 8] = WALL                               # a thin wall 0.4 m in from the west edge,
  w = _Nav(west, (2.0, 1.5))                      # ...and a goal just past that edge,
  w._plan_to(-0.02, 1.5)                          # read in the cell the plan reads it in
  assert w._stand_in is not None and w._kept_by is not None
  w._plan_to(-1.0, 1.5)                           # ...and one far past it, nothing near
  assert w._stand_in is not None and w._kept_by is None
  # ...and where another robot's disc stood the walk in further off -- the
  # counter's room behind a door that robot stands in -- the words are as
  # true: the goal by the counter, and the robot a room away from it
  rooms = _room_with_a_door()
  rooms[:, 42:60] = FREE
  rooms[:, 60:] = WALL                            # a counter from x = 3 m in the far room
  doors = _Nav(rooms, (1.0, 0.75))
  doors.others = [lambda: (2.05, 0.75)]           # ...the other robot in the door
  doors._plan_to(2.99, 0.75)
  assert doors._stand_in is not None and doors._stand_in[0] < 2.0, "stood in a room away"
  doors._at = doors._stand_in
  doors._drove(2.99, 0.75, 0.0, "no_route")
  assert doors.last_drive["standIn"]["standM"] > 1.0
  shut = _room_with_a_door()
  shut[5:25, 40:42] = WALL                        # its door is a wall now
  s = _Nav(shut, (1.0, 1.5))
  assert s._plan_to(5.5, 2.5) is None and s._stand_in is None
  assert s._drove(5.5, 2.5, 0.0, "no_route") is False
  assert "standIn" not in s.last_drive
  assert gave_up(s.last_drive).endswith("(no route over the floor mapped so far)")
  inside = _Nav(g, (3.5, 1.5))                    # 0.5 m into the counter
  assert inside._plan_to(*goal) is None and inside._stand_in is None
  assert inside._drove(*goal, 0.0, "no_route") is False
  assert "standIn" not in inside.last_drive


def test_drive_tos_text_says_the_walks_keep_off_off_the_planners_own_constant():
  """#700's other half (Ben: yes): nothing the robots read said how near a
  wall or a counter a walk brings them. `drive_to`'s text says the keep-off
  off the constant the planner keeps it by -- the humanoid's
  `INFLATION_CELLS` times the map's cell, which `_stood_off`'s `keepM` is --
  and where a walk sent to an edge ended, flown: a range that must still
  hold the keep-off and a lattice cell past it, or the flight is stale. Every
  number is read back off the text, never formatted as the text formats it
  (#672's review), and the text is what the served pair reads."""
  from pluggybot.humanoid import body as hb
  from pluggybot.mapping import optimistic as op
  from pluggybot.mind import overseer as ov
  from pluggybot.navigator import GRID_M
  doc = st.VERBS["drive_to"].doc

  def said(text):
    m = re.search(r"Its way keeps your middle about ([0-9.]+) m from what your map holds "
                  r"solid, less round a corner: a walk sent to a wall or a counter's edge "
                  r"ends short, where you can stand nearest it, ([0-9.]+)-([0-9.]+) m from "
                  r"the wall or the edge$", text)
    assert m, text
    return tuple(float(v) for v in m.groups())
  keep, lo, hi = said(doc)
  assert keep == pytest.approx(HumanoidMission.INFLATION_CELLS * GRID_M, abs=1e-9)
  assert hb.WALK_KEEP_M == HumanoidMission.INFLATION_CELLS * GRID_M
  # ...moved, the text moves with it
  assert said(st.drive_to_doc(0.45, (0.4, 0.6))) == (0.45, 0.4, 0.6)
  assert (lo, hi) == st.WALK_ENDS_M and lo <= keep <= hi - op.BLOCK * GRID_M
  # ...flown at this keep-off: one moved, the range is flown again first
  assert hb.WALK_KEEP_M == pytest.approx(st.WALK_ENDS_KEEP_M), (
    "WALK_ENDS_M was flown at another keep-off: fly it again (SimNotes, \"Where a walk "
    "ends by a wall\")")
  assert f"drive_to(x, y, patience=60)  -- {doc}\n" in ov.hands_procedure_rule()


def test_the_cut_route_check_answers_as_a_plan_would_without_the_other_robot():
  """`_route_cut_by_others` labels the floor `_plan_to` last used instead of
  planning again (a plan across the home loop is ~1.3 s on the physics
  thread): held here to a REAL plan with the other robot left out, on a
  wall with a door the other robot stands in, and one with no door."""
  import mujoco

  from pluggybot.body import body_for
  from pluggybot.robot import world_spec
  cfg = world_config(HUMANOID_HOME)
  model = world_spec(cfg["model"]).compile()
  body = body_for(model, mujoco.MjData(model), realtime=False,
                  grid_bounds=cfg["grid_bounds"])
  m = body.mission
  body.start_at(0.5, 3.0, 0.0)
  door = KeepClear(2.0, 3.0)
  for gap in (True, False):
    m.grid.grid[:] = -5.0                                   # mapped and free...
    wall = m.grid.world_to_cell(2.0, 0.0)[0]
    lo, hi = m.grid.world_to_cell(0, 2.5)[1], m.grid.world_to_cell(0, 3.5)[1]
    m.grid.grid[:, wall] = 5.0                              # ...but a wall at x = 2
    if gap:
      m.grid.grid[lo:hi, wall] = -5.0                       # with a 1 m door in it
    for goal in [(4.0, 3.0), (2.0, 5.0), (1.0, 1.0)]:     # beyond, in the wall, this side
      m.others, m._plan_memo = [lambda: door], None
      masked = m._plan_to(*goal)
      cut = m._route_cut_by_others(*goal)
      m.others, m._plan_memo = [], None
      alone = m._plan_to(*goal)
      assert cut == (alone is not None), (gap, goal)
      if goal == (4.0, 3.0):
        assert masked is None and cut is gap, "the door is the other robot's"
  body.close()


def test_the_lifecycle_names_the_other_robot_and_reads_no_stale_record():
  rec = {"why": "peer", "goal": (5.0, 0.0), "seconds": 60.0, "shortM": 4.2,
         "peerAt": "goal", "peerM": 0.3, "peerXY": (5.0, 0.3), "peerDown": False}
  rowan = SimpleNamespace(robot_name="Rowan", root=SECOND.root,
                          body=SimpleNamespace(pose_xy=lambda: (5.0, 0.3)))
  me = SimpleNamespace(peers=[rowan], body=SimpleNamespace(last_drive=rec, gave_up=gave_up))
  me._nearest_peer = lambda *a: HubLifecycle._nearest_peer(me, *a)
  assert HubLifecycle.drive_why(me, 5.0, 0.0) == (
    "the drive gave up 4.2 m short after 60 s (Rowan standing 0.3 m from where it "
    "was going)")
  # a record of a drive somewhere else is not this drive's reason
  assert HubLifecycle.drive_why(me, 9.0, 9.0) == "the drive gave up"


def test_a_charge_trip_that_never_arrived_says_why_and_so_does_the_death():
  """ "GO_CHARGE: no route to the charge bay" was said for every failed
  drive, and the `stuck` death that followed carried nothing."""
  life = _life()
  life.body.go_to_routine = _stalled_at(life, seconds=90.0, short=2.0)
  assert life.body.run(life.go_charge_routine()) is False
  why = "the drive gave up 2.0 m short after 90 s (stalled, no progress for 10 s)"
  assert any(f"GO_CHARGE: never reached the charging station: {why}" in ln
             for ln in life.log), life.log[-3:]
  life._strand()
  assert life.dead["why"].endswith(f": never reached the charging station: {why}")


def test_a_walk_home_that_gives_up_near_the_standoff_goes_on_to_the_board():
  """Home from a long explore, three robots of eight gave up 0.1-0.3 m short
  of the standoff, pressing the couch, and the charge ended there: the
  board, 2.5 m off, was never looked for (issue #422). Near enough, the
  approach goes on and the board decides. With no board in sight from
  there, the walk's retries go on as before; farther, or the other robot
  the cause, the retries and the failure stand as they were."""
  def trip(short, why="stalled", board=True):
    life = _life()
    sx, sy, _ = life.body.charge_standoff()
    life.body.x, life.body.y = sx + short, sy

    def drive(x, y, timeout=90.0, stop=None):
      life.body.last_drive = {"why": why, "goal": (x, y), "seconds": 12.0, "shortM": short}
      return tick.result(False)

    looks, approaches = [], []

    def dock():
      approaches.append(1)
      life.body.on_charger = board
      return tick.result("docked" if board else NOT_SEEN)

    life.body.go_to_routine = drive
    life.body.dock_routine = dock
    life.body.look_around_routine = lambda: (looks.append(1), tick.result(None))[1]
    went = life.body.run(life.go_charge_routine())
    # ...and the attempt is narrated with ONE outcome, the one the site
    # counts a row by (rooftop's `chargeOutcome`): the near-enough line is
    # not a `GO_CHARGE: ` failure before the docking
    outcomes = [ln for ln in life.log if "GO_CHARGE: " in ln or "GO_CHARGE -> CHARGE" in ln]
    assert len(outcomes) == 1, outcomes
    return went, len(approaches), len(looks), life.charge_failure

  assert trip(0.2) == (True, 1, 0, "")
  went, approaches, looks, failure = trip(0.2, board=False)
  assert (went, approaches, looks) == (False, 2, 2)
  assert failure.startswith("never reached the charging station: the drive gave up 0.2 m short")
  assert failure.endswith("; the station was not in sight from there"), failure
  assert trip(NEAR_STANDOFF_M + 0.5)[:3] == (False, 0, 2)
  assert trip(0.2, why="peer")[:3] == (False, 0, 2)


def _peer(x: float, y: float, state: str = "IDLE"):
  """The other robot's PUBLIC surface and no more: a name, a state, a
  reported pose -- mutable, so a test can walk it away -- standing, and a
  fork with nothing on it."""
  pos = [x, y]
  return SimpleNamespace(robot_name="Rowan", root=SECOND.root, state=state,
                         pos=pos, down=lambda: False, body=SimpleNamespace(
                           pose_xy=lambda: (pos[0], pos[1]),
                           module_state=lambda t: {"on_fork": False, "hung": True}))


def _taken_by(life, peer, within: float = 0.45):
  """The other robot on the goal is the body's to say (`peer_on_the_goal`):
  here, within `within` of it; and standing still advances the clock and
  does nothing else."""
  def on_goal(x, y):
    d = math.hypot(peer.pos[0] - x, peer.pos[1] - y)
    return d if d < within else None

  def still(seconds):
    life.data.time += seconds
    return tick.result(None)
  life.peers = [peer]
  life.body.peer_on_the_goal = on_goal
  life.body.hold_routine = still


def test_a_charge_bay_waited_for_and_given_up_reads_no_older_drive():
  """A wait that gave up drove nowhere: the record of an earlier drive to
  the same standoff is not this trip's reason."""
  life = _life()
  sx, sy, _ = life.body.charge_standoff()
  life.body.last_drive = {"why": "stalled", "goal": (sx, sy), "seconds": 90.0,
                          "shortM": 2.0}                           # a drive long ago
  _taken_by(life, _peer(sx + 0.2, sy, "CHARGE"))

  def drive(x, y, timeout=90.0, stop=None):
    if math.hypot(x - sx, y - sy) < 1e-6:
      pytest.fail("the wait drove to the bay")
    return tick.result(True)                     # ...to where it waits, at most
  life.body.go_to_routine = drive
  assert life.body.run(life.go_charge_routine()) is False
  _held_by_rowan(life)
  # ...and who held it reaches a stranded robot's death, not only the log
  # (issue #424: the narration was the one place it was kept)
  life._strand()
  assert life.dead["why"].endswith(f": {life.charge_failure}")


def _held_by_rowan(life):
  """The reason is the wait's, whole -- who held the bay -- and names no
  drive; the narration says that same sentence (issue #424)."""
  assert life.charge_failure.startswith("never reached the charging station -- Rowan was "
                                        "standing"), life.charge_failure
  assert "the drive gave up" not in life.charge_failure
  assert any(ln.endswith(f"GO_CHARGE: {life.charge_failure}") for ln in life.log), \
    life.log[-2:]


def test_a_charge_trip_that_ends_in_a_wait_is_the_waits_not_an_earlier_drives():
  """Drive, fail, find the bay taken, wait, give up: the trip ended in the
  wait, and the drive before it is not what the death should name."""
  life = _life()
  sx, sy, _ = life.body.charge_standoff()
  peer = _peer(sx + 3.0, sy, "CHARGE")
  _taken_by(life, peer)
  stalled = _stalled_at(life, seconds=90.0, short=2.0)

  def drive(x, y, timeout=90.0, stop=None):
    if math.hypot(x - sx, y - sy) < 1e-6:
      peer.pos[:] = [x + 0.2, y]               # ...and it takes the bay meanwhile
      return stalled(x, y, timeout)
    return tick.result(True)
  life.body.go_to_routine = drive
  assert life.body.run(life.go_charge_routine()) is False
  _held_by_rowan(life)


# ---- 3. narration names only what happened -------------------------------------


def _find_gave_up(life):
  """A find whose walks took it nowhere to look from, as `find_routine`
  records it -- and a later walk elsewhere, so only the find's own record
  names the walk (#439: two feeds on afb473a)."""
  def find(tag, near, patience, stop=None):
    def walk(to, goal, short):
      return {"to": to, "why": "peer", "goal": goal, "seconds": 0.0, "shortM": short,
              "peerAt": "here", "peerM": 0.1, "peerXY": (3.5, -0.4), "peerDown": False,
              "peerRests": True}
    life.body.last_drive = {"why": "stalled", "goal": (0.0, 0.0), "seconds": 9.0,
                            "shortM": 1.0}
    last = walk("viewpoint", (27.7, -2.4), 24.1)
    return tick.result({
      "tag": tag, "found": False, "why": "gave up", "seconds": 22.9, "remembered": False,
      "arounds": 1, "walk": last, "err": [6.0, -2.0, 0.1],
      "trail": [walk("address", near, 21.9), {"lookedAt": [3.41, -0.38]},
                walk("viewpoint", (25.2, -2.4), 21.9), walk("viewpoint", (22.7, -2.4), 19.4),
                last]})
  return find


def test_a_find_whose_walks_took_it_nowhere_says_the_last_walk(monkeypatch):
  """#439, the find's turn (afb473a): two feeds failed at the find in 23 s,
  "having looked from every place near there (1 looks round)", when every
  walk had given up where it stood, the other robot resting in front of the
  dock; and Rowan, told so of a board, took its tags for moved. The find
  says its last walk in #350's words, off its OWN record, never the bare
  "not found" it said, and its walks are the step's trace."""
  life = _life()
  feed = cage.PLATE_TAGS["feed"]
  monkeypatch.setattr(life.body, "find_tag_routine", _find_gave_up(life))
  out = life.body.run(st.run_verb(life, st.VERBS["find"], {"tag": feed, "x": 25.2, "y": -2.4}))
  said = ("did not find tag 36 round (25.2, -2.4) in 23 s, and no walk took it anywhere else "
          "to look from (1 looks round): the drive gave up 24.1 m short after 0 s (the other "
          "robot standing at rest in the way, 0.1 m off)")
  assert out["reason"] == said
  peer = "peerAt=here peerM=0.1 peerDown=False peerRests=True"
  assert out["trace"] == (
    f"find tag 36: to the address (25.20, -2.40) peer 21.90 m short after 0 s {peer}, "
    "looked round at (3.41, -0.38), 3 viewpoints, each peer after 0 s at most, "
    "-> gave up after 23 s, belief off +6,-2 mm +0.1 deg")


@pytest.mark.parametrize("passed, been", (
  ({}, "looked from"),                  # every stop looked round from: with a LIDAR, always
  ({"passed": True}, "been to")))
def test_a_find_that_passed_a_way_on_does_not_say_it_looked_from_every_place(monkeypatch, passed,
                                                                             been):
  """#837's review: a search with no LIDAR walks past an open edge with no look round there, and
  in 17 empty searches of 40 on paper it was then told it had looked from every place. It says
  where it has been; one that looked round at every stop says what it always did. Its trace says
  where each walk that ARRIVED went, the passed edges among them, however many in a row: only
  walks that fell short alike are told as one."""
  life = _life()

  def find(tag, near, patience, stop=None):
    walks = [{"to": "viewpoint", "why": "", "goal": (x, -5.0), "seconds": 9.0, "shortM": 0.1}
             for x in (20.0, 16.0, 12.0)]
    return tick.result({"tag": tag, "found": False, "why": "not found", "seconds": 95.0,
                        "remembered": False, "arounds": 2, "trail": walks, **passed})
  monkeypatch.setattr(life.body, "find_tag_routine", find)
  out = life.body.run(st.run_verb(life, st.VERBS["find"], {"tag": 36, "x": 25.2, "y": -2.4}))
  assert out["reason"] == (f"did not find tag 36 round (25.2, -2.4) in 95 s, having {been} every "
                           "place near there (2 looks round)")
  assert out["trace"].startswith("find tag 36: " + ", ".join(
    f"to viewpoint ({x}.00, -5.00) arrived after 9 s" for x in (20, 16, 12))), out["trace"]


# ---- 4. `mapDone` is what it means ----------------------------------------------


def test_the_context_says_the_floor_is_explored_not_that_a_map_is_done():
  """Luca read `mapDone: false` as its event map not landing and filed
  tk_0001. It meant: exploring the floor has finished."""
  from pluggybot.mind import overseer as ov
  life = _life()
  life.floor_explored = True
  state = ov.context_for(life)
  assert state["floorExplored"] is True and "mapDone" not in state


def test_a_continuation_saved_before_the_rename_still_says_the_floor_is_explored(tmp_path):
  from pluggybot import continuation
  life = stub_life()
  life.floor_explored = True
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture([life], life.world_fingerprint), path)
  snap = continuation.read(path)
  state = snap.meta["robots"][life.root]
  state["mapDone"] = state.pop("floorExplored")          # what 42f4a11 wrote
  back = stub_life()
  # ...into a body whose map came back with it: the floor is only said to
  # be explored alongside the map it was explored in
  back.body.restore_kept = lambda state, arrays: True
  back.begin(world_config(HUMANOID_HOME)["start"], max_sim_time=600.0)
  continuation.restore([back], snap)
  assert back.floor_explored


# ---- 5. a decided charge or explore says how it ended (#424) --------------------
# On the live pair in 50 h, 31 decided charges failed and 122 decided explores
# to a zone ended, and History heard of none: the robot read `chose charge`
# and then nothing, and filed tickets saying its actions vanished. Each is a
# day on the stub: what is pinned is where the outcome is WRITTEN.


def _gives_up(body, why="no_route"):
  """A stub drive that gives up the way the real one records it."""
  def drive(x, y, timeout=90.0, stop=None):
    body.last_drive = {"why": why, "goal": (float(x), float(y)),
                       "seconds": 0.0, "shortM": 2.5}
    return tick.result(False)
  return drive


@pytest.mark.parametrize("fails", ["dock", "drive"])
def test_a_decided_charge_that_failed_says_why_in_history(fails):
  from test_body import StubBody, stub_life
  from pluggybot.mind import overseer as ov
  body = StubBody()
  life = stub_life(body=body)
  if fails == "dock":
    body.dock_routine = lambda: tick.result(NOT_SEEN)    # the station never in view
    why = "no charge contact (station not seen)"
  else:
    body.go_to_routine = _gives_up(body)
    why = "never reached the charging station: the drive gave up (no_route)"
  life._after_decision(ov.Decision(action="charge", reason="topping up"))
  assert _history(life)[-1].endswith(f"charge: did not charge -- {why}"), _history(life)[-2:]
  assert life.charge_cycles == 0 and not life.verdicts, "no charge, and no verdict for one"


def test_a_decided_explore_whose_zone_walk_gave_up_says_why_and_how_it_ended():
  """26 of the 122 ended at once, `no-reachable`, and a walk to the zone that
  gave up was not even narrated: the robot decided its explores were being
  "dropped pre-run"."""
  from test_body import StubBody, stub_life
  from pluggybot.mind import overseer as ov
  body = StubBody()
  life = stub_life(body=body)
  life.begin((0.0, 0.0, 0.0))                    # the day's setup, and no day
  body.go_to_routine = _gives_up(body)
  body.plan_frontier = lambda blacklist: (None, "no-reachable")
  life._after_decision(ov.Decision(action="explore", zone="lab", reason="the lab"))
  assert _history(life)[-1].endswith(
    "explore (lab): never got there -- the drive gave up (no_route) -- and explored "
    "where it stopped for 0 s, until none of the floor I have not seen could be "
    "reached"), _history(life)[-2:]
  assert any("EXPLORE: never reached lab -- the drive gave up (no_route)" in ln
             for ln in life.log)


BESIDE_THE_TABLE, AT_THE_DOOR = (-8.5, -1.3), (-4.7, 1.0)   # the workshop's; in the hall


@pytest.mark.parametrize("believed, truly", [(BESIDE_THE_TABLE, AT_THE_DOOR),
                                             (AT_THE_DOOR, BESIDE_THE_TABLE)])
def test_a_zone_walk_that_ends_in_its_zone_got_there(believed, truly):
  """The walk aims at the zone's middle, and the workshop's table stands on
  it (#454): 8 of 13 live walks there stopped beside it, in the room, and
  said "never got there" -- Luca took the workshop for a room the planner
  could not reach, and filed a ticket. One that stopped in the hall at the
  room's door did not get there. Which one it was is what the robot
  BELIEVES: the truth stands on the other side of the wall, and it is never
  what the robot is told (#386)."""
  from test_body import StubBody, stub_life
  from pluggybot.lifecycle import in_zone
  from pluggybot.mind import overseer as ov
  inside = in_zone(HUMANOID_HOME, "workshop", *believed)
  assert inside is not in_zone(HUMANOID_HOME, "workshop", *truly)
  body = StubBody()
  life = stub_life(body=body)
  life.begin((0.0, 0.0, 0.0))                    # the day's setup, and no day
  gives_up = _gives_up(body)

  def walk(x, y, timeout=90.0, stop=None):
    body.x, body.y = believed                    # where it believes the walk ended
    return gives_up(x, y, timeout, stop)
  body.go_to_routine = walk
  body.true_pose = lambda: (*truly, 0.0)
  body.plan_frontier = lambda blacklist: (None, "no-reachable")
  life._after_decision(ov.Decision(action="explore", zone="workshop", reason="the workshop"))
  went, said = (("got there and explored", "in workshop, short of its middle") if inside
                else ("never got there -- the drive gave up (no_route) -- and explored "
                      "where it stopped", "never reached workshop"))
  assert _history(life)[-1].endswith(
    f"explore (workshop): {went} for 0 s, until none of the floor I have not seen "
    "could be reached"), _history(life)[-2:]
  assert any(f"EXPLORE: {said} -- the drive gave up (no_route)" in ln for ln in life.log)


def test_every_way_an_explore_ends_is_said_and_the_runs_own_end_is_not():
  """The words are `explore_outcome`'s, a pure function: every ending
  `explore_routine` answers reads as itself, and the run's end writes
  nothing -- the next run carries on (#345)."""
  from pluggybot.lifecycle import EXPLORE_ENDS, explore_outcome
  assert set(EXPLORE_ENDS) == {"budget", "no-frontiers", "no-reachable", "only-near",
                               "blocked", "battery"}
  said = {ended: explore_outcome("", ended, 45.0) for ended in EXPLORE_ENDS}
  assert len(set(said.values())) == len(said)
  assert explore_outcome("lab", "time", 12.0) == ""
  assert explore_outcome("lab", "budget", 45.0) == (
    "explore (lab): got there and explored for 45 s, all the time one explore is given")


def test_a_decided_explore_that_ran_its_time_says_so():
  """83 of the 122 ended `budget spent`, which is the explore working -- and
  said nowhere the robot reads."""
  from test_body import StubBody, stub_life
  from pluggybot.lifecycle import DECIDED_EXPLORE_S
  from pluggybot.mind import overseer as ov
  body = StubBody()
  life = stub_life(body=body)
  life.begin((0.0, 0.0, 0.0))                    # the day's setup, and no day
  body.plan_frontier = lambda blacklist: ([(80, 80)], "ok")    # always somewhere new
  body.go_to_routine = lambda *a, **kw: body.hold_routine(5.0)  # ...5 s away
  life._after_decision(ov.Decision(action="explore", reason="mapping"))
  line = _history(life)[-1]
  assert re.search(r"\] explore: explored for (\d+) s, all the time one explore is "
                   r"given$", line), _history(life)[-2:]
  assert int(re.search(r"for (\d+) s", line).group(1)) >= DECIDED_EXPLORE_S
