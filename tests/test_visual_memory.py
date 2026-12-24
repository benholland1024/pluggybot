"""#817 stage 1 (`scripts/visual_memory.py`): what makes a query fair, how a
model's answer is scored, how today's planner is read, and how the two
smaller sets are set out. No flight; the house is compiled twice."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import visual_memory as vm  # noqa: E402


def _picture(top, group):
  return {"top": top, "mesh": "picture-frame", "chain": f"{top}/pictures/{group}/picture-frame",
          "hint": "wall", "picture": True, "robot": None}


def test_a_framed_picture_is_its_walls_picture_and_furniture_is_its_body():
  # every picture's meshes have the same names: keyed by them, every picture
  # in the house was one thing, and every view of a wall "shared" it
  a, b = vm.thing_of(_picture("wall_east_0", "power_lines")), vm.thing_of(_picture("wall_north", "power_lines"))
  assert a == "wall_east_0/power_lines" and b == "wall_north/power_lines"
  assert vm.thing_of(_picture("wall_east_0", "flowers")) != a
  couch = {"top": "furniture_couch", "mesh": "couch-arm", "chain": "furniture_couch/couch-arm", "hint": "couch"}
  assert vm.thing_of(couch) == "furniture_couch"
  wall = {"top": "wall_east_0", "mesh": "wall_east_0_geom", "chain": "wall_east_0/x", "hint": "wall"}
  assert vm.thing_of(wall) is None


def test_a_thing_counts_on_one_percent_of_the_picture_its_parts_together():
  label = np.zeros((100, 100), dtype=np.uint16)
  label.flat[:150] = 1          # the couch, 1.5 %
  label.flat[150:200] = 2       # a plant, 0.5 %
  label.flat[200:260] = 3       # the bed's frame, 0.6 % ...
  label.flat[260:320] = 4       # ... and its mattress, 0.6 %
  things = vm.things_in(label, [None, "couch", "plant", "bed", "bed"])
  assert things == pytest.approx({"couch": 0.015, "bed": 0.012})


def _target(n=2, goals=(2, 3, 4, 5, 6, 7), goal_m=(0.1, 0.6, 1.1, 1.6, 2.1, 2.6), bearing=10.0):
  return {"n": n, "right": [n], "window": [0, 8], "goals": list(goals), "goalM": list(goal_m),
          "target": n + vm.TARGET_AHEAD, "targetBearingDeg": bearing}


def test_a_query_is_fair_for_each_score_only_where_the_view_it_is_scored_against_shares_a_thing():
  views = [{"couch": 0.1}] * 10
  assert vm.fair_of({"bed": 0.2}, None, views)["why"] == "no right view"
  f = vm.fair_of({"couch": 0.05}, _target(), views)
  assert f["recognition"] and f["direction"] and f["distance"] and f["goals"] == [2, 3, 4, 5, 6, 7]
  f = vm.fair_of({"bed": 0.05}, _target(), views)
  assert not (f["recognition"] or f["direction"] or f["distance"]) and f["why"] == "no thing shared"
  # distance: MIN_GOALS goals that share a thing AND have a way to them; the
  # first draft's rule asked only for goals showing a thing of their own
  views = [{"couch": 0.1}] * 4 + [{"bed": 0.1}] * 6
  f = vm.fair_of({"couch": 0.05}, _target(), views)
  assert f["recognition"] and not f["distance"] and f["distanceFirstDraft"] and f["goals"] == [2, 3]
  views = [{"couch": 0.1}] * 10
  f = vm.fair_of({"couch": 0.05}, _target(goal_m=(0.1, None, None, 1.6, 2.1, 2.6)), views)
  assert not f["distance"] and f["goals"] == [2, 5, 6, 7]
  # direction: the target shares a thing and has a way to it
  f = vm.fair_of({"couch": 0.05}, _target(bearing=None), views)
  assert f["recognition"] and not f["direction"]


def test_recognition_near_looks_in_the_window_and_anywhere_in_every_view():
  d = np.full(20, 5.0)
  d[8], d[18] = 1.0, 0.5            # the best inside the window, and a better one far off
  tg = {"right": [8, 9], "window": [4, 12]}
  assert vm.pick_right(d, tg, near=True)
  assert not vm.pick_right(d, tg, near=False)


def test_a_rank_correlation_of_a_constant_says_nothing():
  assert vm.rank_correlation([1, 1, 1], [1, 2, 3]) == 0.0
  assert vm.rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
  assert vm.rank_correlation([4, 3, 2, 1], [10, 20, 30, 40]) == pytest.approx(-1.0)


def test_a_step_is_right_within_thirty_degrees_of_the_way_and_a_way_over_thirty_turns():
  ways = np.zeros((1, 8, 2))
  ways[0, 2] = (1.0, math.tan(math.radians(15.0)))      # 15 deg left, as the models' frames are
  tg, f = _target(bearing=40.0), {"distance": False}
  s = vm.score_one(None, ways, tg, f, 2)
  assert s["step"] and s["turning"] and s["stepErrDeg"] == pytest.approx(25.0)
  s = vm.score_one(None, ways, _target(bearing=-20.0), f, 2)
  assert not s["step"] and not s["turning"]
  # the step is the waypoint the model's own code steers by, never another
  ways[0, 4] = (1.0, -1.0)
  assert vm.score_one(None, ways, tg, f, 4)["stepErrDeg"] == pytest.approx(85.0)
  # beside: where the path ends, its last waypoint, against the straight line to the target
  ways[0, 7] = (1.0, math.tan(math.radians(5.0)))
  s = vm.score_one(None, ways, tg, f, 2, line_deg=-20.0)
  assert s["endErrDeg"] == pytest.approx(25.0) and s["end"]
  assert "end" not in vm.score_one(None, ways, tg, f, 2)


def test_the_line_to_a_target_is_measured_off_the_querys_heading():
  index = {"memories": {"A": [{"pose": [0.0, 0.0, 0.0]}, {"pose": [1.0, 1.0, 0.0]}]},
           "queries": [{"name": "q", "memory": "A", "pose": [0.0, 1.0, math.pi / 2]},
                       {"name": "far", "memory": "A", "pose": [0.0, 0.0, 0.0]}]}
  rows = {"q": {"target": 1}, "far": None}
  assert vm.target_lines(index, rows) == {"q": pytest.approx(-90.0)}   # east of a robot facing north: its right


def test_a_change_is_counted_on_the_queries_both_sides_scored_and_each_flip_counted():
  base = [{"name": "a", "near": True}, {"name": "b", "near": False}, {"name": "c", "near": True},
          {"name": "e"}]
  changed = [{"name": "a", "near": False}, {"name": "b", "near": True}, {"name": "d", "near": False},
             {"name": "e", "near": False}]
  assert vm.paired(base, changed, "near") == {"n": 2, "before": 0.5, "after": 0.5, "lost": 1, "gained": 1}
  assert vm.paired(base, changed, "step") == {"n": 0}


def _floor(nx=100, ny=60):
  return np.zeros((ny, nx)), np.zeros((ny, nx), dtype=bool), (0.0, 0.0)


def test_the_other_robot_stands_two_metres_ahead_or_as_near_as_the_floor_allows_and_in_sight():
  top, blocked, origin = _floor()
  pose = (1.0, 1.5, 0.0)                        # facing +x
  assert vm.ahead_spot(top, blocked, origin, pose) == pytest.approx(2.0)
  blocked[30, 60] = True                        # no room at 2.0 m: 1.95, the nearer of the two nearest
  assert vm.ahead_spot(top, blocked, origin, pose) == pytest.approx(1.95)
  blocked[30, 59] = blocked[30, 61] = True
  assert vm.ahead_spot(top, blocked, origin, pose) == pytest.approx(1.9)
  top[:, 40] = 1.0                              # a wall 1 m ahead: nowhere in sight
  assert vm.ahead_spot(top, blocked, origin, pose) is None
  top[:, 40] = vm.BLOCK_Z_M                     # a curb is seen over
  assert vm.ahead_spot(top, blocked, origin, pose) == pytest.approx(1.9)


def test_evenly_takes_both_ends_and_all_of_a_short_list():
  assert vm.evenly(10, 4) == [0, 3, 6, 9]
  assert vm.evenly(3, 5) == [0, 1, 2]


def test_footprints_meet_only_where_they_overlap_and_a_point_is_measured_to_the_nearest_edge():
  sq = vm.hull(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]))
  assert len(sq) == 4
  assert vm.polygons_meet(sq, sq + [0.5, 0.5])
  assert not vm.polygons_meet(sq, sq + [1.0, 0.0])        # touching is not meeting
  diamond = vm.hull(np.array([[1.6, 0.5], [2.1, 0.0], [2.6, 0.5], [2.1, 1.0]]))
  assert not vm.polygons_meet(sq, diamond)
  assert vm.distance_to(sq, (0.5, 0.5)) == 0.0
  assert vm.distance_to(sq, (2.0, 0.5)) == pytest.approx(1.0)
  assert vm.distance_to(sq, (2.0, 2.0)) == pytest.approx(math.sqrt(2.0))


def test_the_planner_prices_the_walk_around_a_wall_and_steps_toward_the_way_round():
  from pluggybot.mapping.occupancy_grid import OccupancyGrid
  grid = OccupancyGrid(x_min=0.0, y_min=0.0, x_max=6.0, y_max=6.0, resolution=0.05)
  grid.grid[:] = -5.0                                       # all seen free
  planner = vm.Planner(grid)
  walks = planner.walks((1.0, 3.0), [(2.0, 3.0), (3.0, 3.0), (4.0, 3.0)])
  assert walks == sorted(walks) and walks[2] == pytest.approx(3.0, abs=0.25)
  assert abs(planner.step_world_deg((1.0, 3.0), (4.0, 3.0))) < 10.0
  cx, _ = grid.world_to_cell(2.5, 0.0)
  _, cy = grid.world_to_cell(0.0, 4.5)
  grid.grid[:cy, cx - 1:cx + 2] = 5.0                     # a wall at x = 2.5 from y = 0 to 4.5
  planner = vm.Planner(grid)
  around = planner.walks((1.0, 3.0), [(4.0, 3.0)])[0]
  assert around > 4.0
  assert planner.step_world_deg((1.0, 3.0), (4.0, 3.0)) > 30.0  # toward the gap, north


def test_the_ways_heading_is_read_only_from_a_pose_on_the_free_floor():
  blocked = np.zeros((40, 40), bool)
  blocked[:, :10] = True                                    # a wall's widening west of x = 0.5
  ways = vm.Ways(blocked, 0.0, 0.0)
  lengths, heading = vm.way_truth(ways, (1.0, 1.0, 0.0), [(1.5, 1.0)], (1.5, 1.0))
  assert lengths == [pytest.approx(0.5)] and heading == pytest.approx(0.0)
  # 0.3 m into the widening: the way is measured from the free cell it snaps
  # to, but its heading there (north) is not what the robot saw (59 deg)
  lengths, heading = vm.way_truth(ways, (0.2, 1.0, 0.0), [(1.5, 1.0)], (0.5, 1.5))
  assert lengths == [pytest.approx(1.0)] and heading is None


def test_the_way_to_a_target_in_plain_view_is_the_straight_line_to_it():
  # read off the grid's staircase, a target 24 deg off read 0 or 45, 6.6 % far
  ways = vm.Ways(np.zeros((60, 60), bool), 0.0, 0.0)
  bearing = math.radians(24.0)
  target = (1.0 + math.cos(bearing), 1.0 + math.sin(bearing))
  lengths, heading = vm.way_truth(ways, (1.0, 1.0, 0.0), [target], target)
  assert math.degrees(heading) == pytest.approx(24.0, abs=3.0)
  assert lengths == [pytest.approx(1.0, abs=0.03)]


def test_a_target_nearer_than_the_look_has_no_way():
  # a walk that turned on the spot: 1 m along it ended 0.14 m from the robot
  ways = vm.Ways(np.zeros((60, 60), bool), 0.0, 0.0)
  lengths, heading = vm.way_truth(ways, (1.0, 1.0, 0.0), [(1.1, 1.1)], (1.1, 1.1))
  assert heading is None and lengths == [pytest.approx(math.hypot(0.1, 0.1), abs=0.01)]


def test_the_taut_way_rounds_a_wall_and_never_crosses_it():
  blocked = np.zeros((60, 60), bool)
  blocked[:33, 28:33] = True                                # a wall at x = 1.4-1.6 from y = 0 to 1.6
  ways = vm.Ways(blocked, 0.0, 0.0)
  src, dist, pred = ways.from_(1.0, 1.0)
  pts = ways.taut(ways.way(src, pred, ways.cell(2.0, 1.0)))
  assert all(ways.clear(a, b) for a, b in zip(pts[:-1], pts[1:]))
  assert len(pts) >= 3                                      # a corner at the wall's end
  _, heading = vm.way_truth(ways, (1.0, 1.0, 0.0), [], (2.0, 1.0))
  assert math.degrees(heading) > 45.0                       # toward the wall's end, not through it


@pytest.fixture(scope="module")
def pair():
  return vm.pair_world()


def test_the_floor_under_the_other_robots_spot_is_read_with_it_away(pair):
  from depth_spike import _floor_under
  m, d = pair
  x, y = 1.5, 0.5                       # the first robot's commissioned start: floor
  vm.stand_as(m, d, vm.OTHER, x, y, 0.0)
  assert _floor_under(m, d, x, y)[0] > 1.0   # the premise: the ray reads the robot standing there
  assert vm.floor_for_other(m, d, x, y) == pytest.approx(0.0, abs=0.02)


def _room(walls=(), extra=""):
  """A couch on a rug, walls (x, y, half-length along x, along y), a
  cupboard's door on its hinge, and the bodies `extra` (MJCF)."""
  import mujoco
  from pluggybot import sleeping
  slabs = "".join(f'<body name="wall_{i}" pos="{x} {y} 1.2"><geom type="box" size="{hx} {hy} 1.2"/></body>'
                  for i, (x, y, hx, hy) in enumerate(walls))
  xml = f"""<mujoco><worldbody>
    <body name="furniture_couch" pos="0 0 0.25"><geom type="box" size="0.5 0.35 0.25"/></body>
    <body name="rug" pos="0 0 0.005"><geom type="box" size="3 3 0.005"/></body>
    {slabs}{extra}
    <body name="cupboard" pos="3 3 0.5"><geom type="box" size="0.1 0.1 0.1"/>
      <body name="door_door" pos="0.1 0 0"><joint name="door_hinge" type="hinge" axis="0 0 -1" range="0 1.75"/>
        <geom type="box" size="0.01 0.1 0.1" pos="0 0.1 0"/></body></body>
  </worldbody></mujoco>"""
  spec = mujoco.MjSpec.from_string(xml)
  sleeping.enable(spec, ())   # as the house sleeps: a static body's pose is then read only at a reset
  m = spec.compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  return m, d


def _couch_where(m, mv):
  c, h = m.geom_aabb[0][:3], m.geom_aabb[0][3:]
  corners = c + np.array([[i, j, 0] for i in (-1, 1) for j in (-1, 1)]) * h
  return vm.hull((np.array(mv["pos"]) + corners @ vm.quat_mat(mv["quat"]).T)[:, :2])


#: east, west and north of the couch, 0.23 m off its sides: only a move
#: southward is clear
BOXED = ((0.75, 0.0, 0.02, 2.0), (-0.75, 0.0, 0.02, 2.0), (0.0, 0.6, 2.0, 0.02))


def test_furniture_moved_is_drawn_again_until_clear_of_what_stands_in_its_way():
  m, d = _room(BOXED)
  nobody = np.zeros((0, 2))
  (mv,) = vm.move_furniture(m, d, nobody, names=("furniture_couch",))
  assert vm.MOVE_M[0] <= mv["moveM"] <= vm.MOVE_M[1] and abs(mv["turnDeg"]) <= vm.TURN_DEG
  assert mv["tries"] > 1 and set(mv["metBefore"]) <= {"wall_0", "wall_1", "wall_2"}
  couch = _couch_where(m, mv)
  for x, y, hx, hy in BOXED:
    slab = np.array([[x - hx, y - hy], [x + hx, y - hy], [x + hx, y + hy], [x - hx, y + hy]])
    assert not vm.polygons_meet(couch, slab)
  m2, d2 = _room(BOXED)
  assert vm.move_furniture(m2, d2, nobody, names=("furniture_couch",)) == [mv]   # the seed's


def test_furniture_moved_is_drawn_again_until_clear_of_every_pose_the_set_draws_a_robot_at():
  m, d = _room()
  avoid = np.array([[0.9, 0.0], [-0.9, 0.0], [0.0, 0.75]])
  (mv,) = vm.move_furniture(m, d, avoid, names=("furniture_couch",))
  assert mv["tries"] > 1 and set(mv["metBefore"]) == {"a robot's pose"}
  assert min(vm.distance_to(_couch_where(m, mv), p) for p in avoid) > vm.HALF_WIDTH_M


#: 0.1 m off the couch's east, west and north sides, the side walls stopping
#: 0.05 m short of its south, and a wall 0.42 m south of it: the table's
#: second geom fills the gap between, its first far off, and can slide only
#: east or west under the side walls' ends, closing the couch's south
#: wherever it goes
SHORT = ((0.62, 0.8, 0.02, 1.2), (-0.62, 0.8, 0.02, 1.2), (0.0, 0.47, 2.0, 0.02), (0.0, -0.79, 3.0, 0.02))
TABLE_UNDER = ('<body name="furniture_table" pos="3 -3 0.25"><geom type="box" size="0.05 0.05 0.25"/>'
               '<geom type="box" size="0.58 0.15 0.25" pos="-3 2.4 0"/></body>')


def test_furniture_moved_is_kept_clear_of_every_geom_of_another_moved_body_before_and_after_its_move(monkeypatch):
  monkeypatch.setattr(vm, "MOVE_M", (0.3, 0.3))   # every draw 0.3 m, unturned
  monkeypatch.setattr(vm, "TURN_DEG", 0.0)
  for names in (("furniture_couch", "furniture_table"), ("furniture_table", "furniture_couch")):
    m, d = _room(SHORT, TABLE_UNDER)
    with pytest.raises(RuntimeError, match="furniture_couch: no move clear"):
      vm.move_furniture(m, d, np.zeros((0, 2)), names=names)


def test_a_body_with_a_child_body_is_not_moved():
  m, d = _room()   # the cupboard's door is a body of its own, the check would leave it out
  with pytest.raises(ValueError, match="cupboard"):
    vm.move_furniture(m, d, np.zeros((0, 2)), names=("cupboard",))


def test_the_changed_world_puts_the_furniture_where_it_went_and_opens_the_door_and_puts_both_back():
  m, d = _room()
  b = m.body("furniture_couch").id
  mv = {"body": "furniture_couch", "pos": [-0.4, -0.2, 0.25], "quat": list(vm.yaw_quat(0.3)),
        "was": {"pos": [0.0, 0.0, 0.25], "quat": [1.0, 0.0, 0.0, 0.0]}}
  vm.changed_world(m, d, [mv])
  # in a world that sleeps, a static body's pose written alone moves nothing
  assert d.xpos[b] == pytest.approx([-0.4, -0.2, 0.25])
  assert d.qpos[m.jnt_qposadr[m.joint(vm.DOOR_JOINT).id]] == pytest.approx(vm.OPEN_RAD)
  vm.unchanged_world(m, d, [mv])
  assert d.xpos[b] == pytest.approx([0.0, 0.0, 0.25])
  assert d.qpos[m.jnt_qposadr[m.joint(vm.DOOR_JOINT).id]] == 0.0
