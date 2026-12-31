"""With no LIDAR the D435 maps (#837, lane B): each level frame is a scan
from its eye into the grid's own update (`HumanoidMission._fold_map`,
`MAP_BIN_RAD`'s rule). Each rule pinned as cheaply as it fails for the right
reason: made-up frames folded by a direct call, one body on a bare floor
holding still where the claim is about what a real frame reaches.
docs/SimNotes.md, "The switch", has the table."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import KeepClear, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import (FAR_FLOOR_M2, FRESH_M, LOW_CLAMP, LOW_HIT, LOW_MAX_Z,
                                         LOW_MIN_Z, LOW_OCC, STILL, TURN_M, WALK_GRAIN_M,
                                         command_for, wall_floor)
from pluggybot.mapping import optimistic
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH
from pluggybot.mapping.occupancy_grid import L_OCC
from pluggybot.perception.depth import NOISE_K, PRESETS, SHEET_K, DepthFrame
from test_toes import both_flyers


def _body(scenery: str = "", **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="switch", sensors="cameras", **kw)


@pytest.fixture(scope="module")
def cams():
  return _body()


@pytest.fixture
def mi(cams):
  """Its mission on a blank map and layer, every wall's walk unknown and
  none gone, put back after."""
  m = cams.mission
  saved = (m.grid.grid.copy(), m.low.copy(), m.wall_walk.copy(),
           m.walked_m, m._walk_pose, m._walk_from, m.sway_m)
  m.grid.grid[...] = 0.0
  m.low[...] = 0.0
  m.wall_walk[...] = -np.inf
  m.walked_m, m._walk_pose, m._walk_from, m.sway_m = 0.0, None, None, 0.0
  yield m
  (m.grid.grid[...], m.low[...], m.wall_walk[...],
   m.walked_m, m._walk_pose, m._walk_from, m.sway_m) = saved


def _fan(lo: float, hi: float, z: float = 0.0, deg: float = 10.0, step: float = 0.02,
         eye=(0.082, 0.0)) -> np.ndarray:
  """Points in its level frame on rays from its eye, `deg` either side of
  ahead, from `lo` to `hi` m out, at height `z`."""
  a = np.radians(np.arange(-deg, deg + 1e-9, 0.25))
  r = np.arange(lo, hi + 1e-9, step)
  A, R = np.meshgrid(a, r)
  return np.stack([eye[0] + R.ravel() * np.cos(A.ravel()), eye[1] + R.ravel() * np.sin(A.ravel()),
                   np.full(A.size, z)], axis=1)


def _cell(m, ahead: float, left: float = 0.0) -> tuple[int, int]:
  x, y, th = m.pose
  cx, cy = m.grid.world_to_cell(x + ahead * math.cos(th) - left * math.sin(th),
                                y + ahead * math.sin(th) + left * math.cos(th))
  return cy, cx


def _wall(lo: float, deg: float = 10.0) -> np.ndarray:
  return np.concatenate([_fan(lo, lo, z) for z in np.arange(0.1, 1.0, 0.1)] +
                        [_fan(lo, lo + 0.1, z, deg) for z in (0.2,)])


def test_a_wall_seen_stays_until_a_ray_passes_through_it(mi):
  """A wall the D435 saw is the map's, and stays: a frame that reads nothing
  there says nothing; one that sees floor past where it stood clears it, a
  pass at a time, as the LIDAR's grid would."""
  m = mi
  seen = np.concatenate([_fan(0.6, 1.4), _wall(1.5)])
  for _ in range(3):
    m._fold_map(seen)
  wall, floor = _cell(m, 0.082 + 1.505), _cell(m, 1.0)
  assert m.grid.grid[wall] > OCC_THRESH and m.grid.grid[floor] < FREE_THRESH
  held = float(m.grid.grid[wall])
  for _ in range(5):
    m._fold_map(np.zeros((0, 3)))
    m._fold_map(_fan(0.6, 1.0))
  assert m.grid.grid[wall] == held
  for k in range(20):
    m._fold_map(_fan(0.6, 2.2))
    if m.grid.grid[wall] < 0.0:
      break
  assert m.grid.grid[wall] < 0.0 and k >= 1


def test_nearer_than_a_bearings_first_return_rays_free_only_what_holds_no_wall(mi):
  """THE BLIND STRIP: nearer than where its lowest ray meets the floor, the
  rays pass over what is lower -- a cell there is freed by them, never
  measured, and a wall the map holds there is never cleared by them."""
  m = mi
  wall, empty = _cell(m, 0.30), _cell(m, 0.40)
  m.grid.grid[wall] = 4.0
  m._fold_map(_fan(0.6, 1.4))
  assert m.grid.grid[wall] == 4.0
  assert m.grid.grid[empty] < 0.0


def test_another_robot_is_no_wall_and_clears_none_behind_it(cams, mi, monkeypatch):
  """Another robot's points come on their own channel and never into the
  map (the sim's word until a camera can tell a robot): a frame with one
  1.2 m ahead lays no wall where it stands and clears none behind it."""
  m = mi
  behind = _cell(m, 0.082 + 1.6)
  m.grid.grid[behind] = 4.0
  robot = np.concatenate([_fan(1.2, 1.3, z, 4.0) for z in np.arange(0.1, 1.45, 0.1)])
  frame = DepthFrame(z=np.zeros((1, 1)), points=_fan(0.6, 1.15), self_fraction=0.0,
                     peers=robot, peer_geoms=np.zeros(len(robot), dtype=np.int32))
  monkeypatch.setattr(m, "latest_depth", lambda: frame)
  monkeypatch.setattr(m, "_place_step", lambda: None)
  m._frame_t, m._frame_used_t, m._frame_level = 1.0, 0.0, True
  m._layer_step()
  assert m._frame_used_t == 1.0
  stood = [_cell(m, 0.082 + r) for r in (1.2, 1.25, 1.3)]
  assert all(m.grid.grid[c] <= 0.0 for c in stood)
  assert m.grid.grid[behind] == 4.0


def test_a_level_frame_maps_the_floor_out_to_the_parts_range_and_the_explore_starts():
  """One body on a bare floor holding still: its frames free the floor out
  to the part's range ahead (`MAX_Z` along its axis: about 2.9 m ahead of
  the pelvis), none of it a wall, the cells round its feet freed by the rays
  passing over them -- so the explore finds where it stands on its own map
  and plans out (`no-reachable` with the floor freed only where a point
  landed: its nearest free cell 0.52 m off, past the halo escape's 0.50)."""
  b = _body()
  m = b.mission
  b.run(b.hold_routine(0.6))
  g = m.grid.grid
  assert not (g > OCC_THRESH).any()
  assert g[_cell(m, 2.7)] < FREE_THRESH and g[_cell(m, 0.3)] < FREE_THRESH
  assert g[_cell(m, 3.2)] == 0.0
  path, status = b.plan_frontier(set())
  assert status == "ok" and path


# ---- a wall is law while the belief that laid it is good (`FRESH_M`) -------

DOOR = (1.0, 2.0)                       # a 1.0 m door in a wall along x = 2.0


def _paint(m, y0: float, y1: float, walk: float, x: float = 2.0) -> None:
  """A wall along `x` from `y0` to `y1`, as if a frame last hit it at `walk`."""
  for y in np.arange(y0, y1, 0.02):
    cx, cy = m.grid.world_to_cell(x, y)
    m.grid.grid[cy, cx] = 4.0
    m.wall_walk[cy, cx] = walk


def _pinched(m) -> None:
  """The wall across the whole map: an OLD copy of it laid 0.35 m off along
  itself, which pinches the door shut to a second plan too (`_second_way`),
  and a FRESH one where it stands beside the door -- the far wall seen only
  long ago."""
  m.walked_m = 10.0
  _paint(m, -3.0, DOOR[0] + 0.35, 0.0)
  _paint(m, DOOR[1] + 0.35, 7.0, 0.0)
  _paint(m, 0.0, DOOR[0], 10.0)
  _paint(m, DOOR[1], 3.0, 10.0)


def _law(m, gx: float, gy: float):
  """Today's plan to (gx, gy), every wall law: (the lattice, its cells, what
  it costs), the last two None where there is none."""
  cost = optimistic.map_costs(m._planning_grid(), m.INFLATION_CELLS, m.UNKNOWN_COST)
  return _priced(m, cost, gx, gy)


def _priced(m, cost, gx: float, gy: float):
  tolls = m._end_tolls(m._planning_grid())               # as each of its plans pays them
  lattice, cells, _ = m._lattice_route(cost, np.isfinite(cost), gx, gy, None, tolls)
  side = optimistic.BLOCK * m.grid.resolution
  return lattice, cells, None if cells is None else optimistic.way_cost(lattice, cells, side)


def _crossing(way) -> float:
  """Where a way of waypoints crosses x = 2.0, its y."""
  for (x0, y0), (x1, y1) in zip([(0.0, 0.0)] + way, way):
    if x0 < 2.0 <= x1:
      return y0 + (y1 - y0) * (2.0 - x0) / (x1 - x0)
  raise AssertionError(f"never crosses: {way}")


def test_a_door_an_old_copy_of_its_jamb_shuts_is_opened_by_a_doubting_plan_and_no_wall_beside_it(mi):
  """THE RULE (#837): the walls as law find no way -- the old copy narrows
  the door to 0.65 m, under the inflation's 0.70, and under a second plan's
  0.60 and the lattice's three cells -- and the doubting plan takes the way
  that crosses the least old wall: through the door, never through the old
  wall on the straight line, which costs its whole thickness. The walk's
  record says it leaned."""
  m = mi
  _pinched(m)
  planning = m._planning_grid()
  law, cells, _ = _law(m, 4.0, -1.0)
  assert cells is None and m._second_way(planning, law, cells, 4.0, -1.0, None) is None
  m._old_way = None
  way = m._plan_optimistic(4.0, -1.0)
  assert way is not None
  assert DOOR[0] < _crossing(way) < DOOR[1]
  assert m._old_way and m._old_way > 0
  m._drove(4.0, -1.0, float(m.data.time), "")
  assert m.last_drive["oldWall"] == m._old_way


def test_a_goal_behind_a_fresh_wall_with_no_way_round_has_no_route(mi):
  """Fresh walls stay law in the doubting plan: a goal boxed in by walls
  seen within `FRESH_M` has no route, old walls elsewhere or not."""
  m = mi
  m.walked_m = 10.0
  for x in (3.0, 5.0):
    _paint(m, -1.0, 1.0, 9.5, x=x)
  for y in (-1.0, 1.0):
    for x in np.arange(3.0, 5.0, 0.02):
      cx, cy = m.grid.world_to_cell(x, y)
      m.grid.grid[cy, cx], m.wall_walk[cy, cx] = 4.0, 9.5
  _paint(m, -3.0, -2.0, 0.0, x=0.5)                     # an old wall elsewhere
  assert m._old_walls().any()
  m._old_way = None
  assert m._plan_optimistic(4.0, 0.0) is None
  assert m._old_way is None


def test_a_wall_seen_again_is_fresh_and_a_turn_counts_as_walk(mi):
  """A frame that hits a wall stamps it with the walk gone: past `FRESH_M`
  more it is old, and a frame hitting it again makes it fresh. A turn on
  the spot counts `TURN_M` a radian: the belief's error grows at the turns."""
  m = mi
  seen = np.concatenate([_fan(0.6, 1.4), _wall(1.5)])
  m._fold_map(seen)
  wall = _cell(m, 0.082 + 1.505)
  assert not m._old_walls()[wall]
  m.walked_m += FRESH_M + 0.1
  assert m._old_walls()[wall]
  m._fold_map(seen)
  assert not m._old_walls()[wall] and m.wall_walk[wall] == np.float32(m.walked_m)
  x, y, th = m.pose
  m._walk_from, walked = (x, y, th - 1.0), m.walked_m
  m._fold_map(np.zeros((0, 3)))
  assert m.walked_m == pytest.approx(walked + TURN_M)


def _folded_at(m, monkeypatch, places) -> None:
  """A frame that sees nothing folded with the belief at each of `places`."""
  for x, y in places:
    monkeypatch.setattr(m.odo, "x", float(x))
    monkeypatch.setattr(m.odo, "y", float(y))
    m._fold_map(np.zeros((0, 3)))


def test_ten_minutes_of_standing_leave_a_wall_fresh_and_two_metres_of_walk_do_not(mi, monkeypatch):
  """A stand's belief trembles round its place, 1 mm a side at every frame
  (D50's three charges, 1.75 mm a frame): added up frame by frame that was
  0.5 m of walk a minute, and four minutes on a charger made every wall out
  of the picture old. It counts as none; a walk counts as it always did."""
  m, (x, y, _) = mi, mi.pose
  m._fold_map(np.concatenate([_fan(0.6, 1.4), _wall(1.5)]))
  wall = _cell(m, 0.082 + 1.505)
  _folded_at(m, monkeypatch, (x, y) + np.random.default_rng(0).normal(0.0, 0.001, (3000, 2)))
  assert m.sway_m > 2 * FRESH_M, "the tremble alone would have aged it twice over"
  assert m.walked_m == 0.0 and not m._old_walls()[wall]
  _folded_at(m, monkeypatch, [(x - 0.07 * k, y) for k in range(1, 28)])
  assert not m._old_walls()[wall], "1.9 m on"
  _folded_at(m, monkeypatch, [(x - 0.07 * k, y) for k in range(28, 31)])
  assert m.walked_m == pytest.approx(2.1, abs=0.01) and m._old_walls()[wall]


def test_a_creep_too_slow_for_any_one_frame_is_still_walk(mi, monkeypatch):
  """1 cm a minute, a thirtieth of a millimetre a frame: counted from where
  it was last counted, never from the last frame, or it is none."""
  x, y, _ = mi.pose
  _folded_at(mi, monkeypatch, [(x + 0.01 * k / 300, y) for k in range(3001)])
  assert 0.1 - WALK_GRAIN_M <= mi.walked_m <= 0.1 + 1e-9
  assert mi.walked_m + mi.sway_m == pytest.approx(0.1), "what waits to be counted, and no more"


def test_the_layer_asks_how_far_the_last_frame_was_never_the_last_count(mi, monkeypatch):
  """9 mm crept and not yet counted, then 15 mm in one frame: 24 mm from
  where the walk was last counted, and under the 2 cm the lift of a refused
  point's cell asks of the last frame folded."""
  _told(mi, monkeypatch, SHEET_K)
  x, y, _ = mi.pose
  _folded_at(mi, monkeypatch, [(x, y), (x + 0.009, y)])
  assert (mi._walk_from[0], mi._walk_pose[0]) == (x, x + 0.009)
  mi.low[...] = -LOW_CLAMP
  monkeypatch.setattr(mi.odo, "x", x + 0.024)
  mi._fold_low(_fan(1.5, 1.5, 0.09, 2.0))
  assert (mi.low == -LOW_CLAMP).all()
  monkeypatch.setattr(mi.odo, "x", x + 0.030)
  mi._fold_low(_fan(1.5, 1.5, 0.09, 2.0))
  assert mi.low.max() == 0.0


def test_a_row_says_how_far_its_belief_trembled_and_only_where_it_did(monkeypatch):
  body, fly = both_flyers(monkeypatch, sway_m=13.0512)
  assert [row["swayM"] for row in fly()] == [13.05, 13.05]
  body.sway_m = 0.0
  assert not any("swayM" in row for row in fly())


def test_with_the_lidar_no_plan_doubts_a_wall(mi, monkeypatch):
  """The LIDAR's map is matched scan by scan: under `lidar` the rule is
  never reached, and the pinched door is no route."""
  m = mi
  _pinched(m)
  monkeypatch.setattr(m, "sensors", "lidar")
  m._old_way = None
  assert m._plan_optimistic(4.0, -1.0) is None
  assert m._old_way is None


def _doubts(m, n) -> list:
  """`n` plans to the pinched door's far side, each made afresh."""
  return [m._plan_optimistic(4.0, -1.0) for _ in range(n)]


def test_five_doubting_plans_in_a_row_end_the_walk_and_four_do_not(mi):
  """A doubting plan is bounded (`DOUBT_RUN_MAX`): four in a row each give
  a way, the fifth gives none, and the walk's record says the bound ended it
  and how long the run was (`doubtRun`), its `oldWall` kept."""
  m = mi
  _pinched(m)
  m._doubt_run, m._doubt_bound, m._old_way = 0, None, None
  assert m.DOUBT_RUN_MAX == 5
  assert all(w is not None for w in _doubts(m, 4))
  assert m._plan_optimistic(4.0, -1.0) is None
  m._drove(4.0, -1.0, float(m.data.time), "no_route")
  assert m.last_drive["doubtRun"] == 5 and m.last_drive["oldWall"] > 0
  m._drove(4.0, -1.0, float(m.data.time), "timeout")
  assert "doubtRun" not in m.last_drive, "the bound ended no walk that timed out"


def test_a_plan_with_every_wall_as_law_resets_the_doubting_run(mi):
  """Four doubting plans, then one the door open as law finds a way with no
  doubt: four more doubting plans each give a way again."""
  m = mi
  _pinched(m)
  m._doubt_run, m._doubt_bound = 0, None
  assert all(w is not None for w in _doubts(m, 4))
  kept = m.grid.grid.copy()
  m.grid.grid[m.wall_walk == 0.0] = 0.0                 # the old copies gone: the door open
  assert m._plan_optimistic(4.0, -1.0) is not None and m._doubt_run == 0
  m.grid.grid[...] = kept
  assert all(w is not None for w in _doubts(m, 4))
  assert m._plan_optimistic(4.0, -1.0) is None


def test_a_doubting_run_coming_half_a_metre_nearer_counts_afresh(mi, monkeypatch):
  """Five doubting plans RUNNING WITHOUT COMING NEARER end the walk: where
  the belief stands `DOUBT_NEARER_M` nearer the goal than where the count
  began, the count begins again there, so a walk coming nearer through ground
  it doubts walks on."""
  m = mi
  _pinched(m)
  m._doubt_run, m._doubt_bound, m._doubt_from = 0, None, None
  x, y, th = m.pose
  ux, uy = 4.0 - x, -1.0 - y
  n = math.hypot(ux, uy)

  def nearer(k):  # the belief `k` m nearer the goal, straight line
    monkeypatch.setattr(type(m), "pose", property(lambda self: (x + k * ux / n, y + k * uy / n, th)))
  assert all(w is not None for w in _doubts(m, 4))
  nearer(0.4)
  assert m._plan_optimistic(4.0, -1.0) is None and m._doubt_bound == 5, "0.4 m is not 0.5"
  m._doubt_run, m._doubt_bound, m._doubt_from = 0, None, None
  nearer(0.0)
  assert all(w is not None for w in _doubts(m, 4))
  nearer(0.6)
  assert all(w is not None for w in _doubts(m, 4)) and m._doubt_run == 4
  assert m._plan_optimistic(4.0, -1.0) is None and m._doubt_bound == 5


def test_with_the_lidar_no_doubting_run_is_counted(mi, monkeypatch):
  """Under `lidar` a plan the walls shut off is no route at once, and no
  run is counted: the bound is never reached."""
  m = mi
  _pinched(m)
  monkeypatch.setattr(m, "sensors", "lidar")
  m._doubt_run, m._doubt_bound = 0, None
  assert _doubts(m, 6) == [None] * 6
  assert m._doubt_run == 0 and m._doubt_bound is None


# ---- a door its own map shuts is walked by a SECOND plan (`_second_way`) ----

def _door_in_a_wall(m, y0: float, y1: float, end: float = 7.0) -> None:
  """A wall along x = 2.0 from the map's edge up to `end` but for a door from
  `y0` to `y1`, all of it hit often and lately: no plan doubts a cell of it."""
  m.walked_m = 10.0
  _paint(m, -3.0, y0, 10.0)
  _paint(m, y1, end, 10.0)


def _stray(m, x: float, y: float) -> tuple[int, int]:
  """One stray hit just laid at (x, y): the cell, as the grid is indexed."""
  cx, cy = m.grid.world_to_cell(x, y)
  m.grid.grid[cy, cx], m.wall_walk[cy, cx] = L_OCC, m.walked_m
  return cy, cx


def _second(m, gx: float, gy: float):
  """The second plan's (lattice, cells, cost), whatever today's costs."""
  return _priced(m, m._second_costs(m._planning_grid()), gx, gy)


def _waypoints(m, cells) -> list[tuple[float, float]]:
  """The way a plan answers for its lattice cells: every other one, and the last."""
  side = optimistic.BLOCK * m.grid.resolution
  pts = [(m.grid.x_min + (cx + 0.5) * side, m.grid.y_min + (cy + 0.5) * side) for cx, cy in cells]
  return pts[2::2] + ([] if pts[2::2][-1:] == pts[-1:] else [pts[-1]])


def test_a_door_one_stray_hit_shut_is_walked_through_and_anything_more_is_a_wall(mi):
  """THE RULE (#837): one hit in the middle of a 1.0 m door shuts it to
  today's plan, with no old wall to doubt; the second plan takes that lone
  cell as evidence and goes through the door, never through the wall. Hit
  twice, with a wall in any of the eight cells round it, or in the depth
  camera's layer, it is a wall and there is no way."""
  m = mi
  _door_in_a_wall(m, *DOOR)
  iy, ix = _stray(m, 2.0, 1.5)
  assert _law(m, 4.0, 1.5)[1] is None and not m._old_walls().any()
  assert DOOR[0] < _crossing(m._plan_optimistic(4.0, 1.5)) < DOOR[1]
  m.grid.grid[iy, ix] = 2 * L_OCC
  assert m._plan_optimistic(4.0, 1.5) is None, "hit twice"
  m.grid.grid[iy, ix] = L_OCC
  for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
    m.grid.grid[iy + dy, ix + dx] = L_OCC
    assert m._plan_optimistic(4.0, 1.5) is None, f"a wall beside it at {dx, dy}"
    m.grid.grid[iy + dy, ix + dx] = 0.0
  assert m._plan_optimistic(4.0, 1.5) is not None
  m.low[iy, ix] = LOW_OCC + 0.1
  assert m._plan_optimistic(4.0, 1.5) is None, "the layer's"


def test_a_lone_cell_is_no_way_to_save_the_toll_and_no_lone_cell_changes_no_price(mi):
  """A lone cell may be a wall after all, so a way over one is dear: the door
  saves over 15 against the way round, and with a stray hit in the middle of
  it, too narrow to pass beside, it does not. With no lone cell and no wall
  the floor costs what it costs today."""
  m = mi
  _door_in_a_wall(m, 0.0, 0.75, end=5.5)
  assert 0.0 < _crossing(m._plan_optimistic(4.0, -1.0)) < 0.75
  _stray(m, 2.0, 0.37)
  assert m._lone_walls().sum() == 1
  assert m._plan_optimistic(4.0, -1.0) == _waypoints(m, _law(m, 4.0, -1.0)[1])
  none = np.zeros_like(m.grid.grid)
  assert (optimistic.second_costs(none, none > 0, 7, 2.0) == optimistic.map_costs(none, 7, 2.0)).all()


def test_a_way_costs_what_its_search_read(mi):
  """`way_cost`, which the two plans are weighed by, is the search's own
  distance to the way's end, corners and all."""
  m = mi
  _door_in_a_wall(m, 0.0, 1.0, end=5.5)
  _stray(m, 2.0, 0.5)
  for lattice, cells, cost in (_law(m, 4.0, 0.0), _second(m, 4.0, 0.0)):
    graph = optimistic.lattice_for(lattice.shape, optimistic.BLOCK * m.grid.resolution)
    graph.weigh(lattice)
    (sx, sy), (ex, ey) = cells[0], cells[-1]
    dist, _ = graph.search(sy * lattice.shape[1] + sx)
    assert cost == pytest.approx(dist[ey * lattice.shape[1] + ex], abs=1e-9)


def test_a_door_a_cell_too_narrow_is_walked_through_and_with_room_a_way_keeps_its_distance(mi):
  """The other half: jambs hit often that leave 0.75 m, shut to today's plan
  by its keep-off's last cell, let the second plan through the middle; at
  0.65 m they do not. Everywhere else, round the end of a wall and past a lone
  cell with all the room there is, its way keeps today's distance."""
  m = mi
  _door_in_a_wall(m, 1.0, 1.75)
  assert _law(m, 4.0, 1.4)[1] is None and not m._lone_walls().any()
  assert 1.0 < _crossing(m._plan_optimistic(4.0, 1.4)) < 1.75
  _paint(m, -3.0, 0.6, 10.0, x=1.0)                    # both on the straight way
  _stray(m, 3.0, 1.4)
  law, cells = _law(m, 4.0, 1.4)[0], _second(m, 4.0, 1.4)[1]
  shut = [m.grid.x_min + 0.1 * (cx + 0.5) for cx, cy in cells if np.isinf(law[cy, cx])]
  assert shut and all(abs(x - 2.0) < 0.4 for x in shut), "nearer than today's away from the door"
  _paint(m, 1.65, 1.8, 10.0)
  assert m._plan_optimistic(4.0, 1.4) is None


def test_the_way_through_a_shut_door_is_taken_over_one_round_it_where_it_saves_the_toll(mi, monkeypatch):
  """A wall open at its far end and a door one stray hit shut: today's plan
  goes round. The second is taken where it saves `SECOND_SAVES` (15) or more
  of the planner's cost, here for the goals far from that end, and where it
  saves less the plan is today's to the cell."""
  m = mi
  _door_in_a_wall(m, 0.0, 1.0, end=5.5)
  _stray(m, 2.0, 0.5)
  saves = {}
  for gy in np.arange(-2.0, 3.0, 0.2):
    _, cells, cost = _law(m, 4.0, gy)
    _, door, less = _second(m, 4.0, gy)
    way, saves[gy] = m._plan_optimistic(4.0, gy), cost - less
    assert way == _waypoints(m, door if saves[gy] >= 15.0 else cells), (gy, saves[gy])
  assert min(abs(s - 15.0) for s in saves.values() if s >= 15.0) < 1.0
  assert min(abs(s - 15.0) for s in saves.values() if s < 15.0) < 1.0
  gy, saved = next(iter(saves.items()))
  for toll, through in ((saved - 1e-6, True), (saved + 1e-6, False)):
    monkeypatch.setattr(m, "SECOND_SAVES", toll)
    assert (0.0 < _crossing(m._plan_optimistic(4.0, gy)) < 1.0) == through


def test_no_second_plan_is_made_where_today_s_costs_little_over_the_straight_line(mi, monkeypatch):
  """No way is shorter than the straight line, so where today's plan costs
  under 15 more than it none could save 15, and none is made: over open floor,
  or where a stray hit bends the way a little. Round a wall it is."""
  m = mi
  made, real = [], optimistic.second_costs
  monkeypatch.setattr(optimistic, "second_costs", lambda *a: made.append(a) or real(*a))
  _stray(m, 2.0, 0.0)
  assert m._plan_optimistic(4.0, 0.0) is not None and not made
  _door_in_a_wall(m, 0.0, 1.0, end=5.5)
  _stray(m, 2.0, 0.5)
  assert _law(m, 4.0, 0.0)[2] - 4.0 > 15.0
  assert m._plan_optimistic(4.0, 0.0) is not None and len(made) == 1


def test_with_the_lidar_no_second_plan_is_made(mi, monkeypatch):
  """Under `lidar` the plan is today's to the cell, round the wall or none,
  and no second one is priced: its map is matched scan by scan."""
  m = mi
  monkeypatch.setattr(m, "sensors", "lidar")
  monkeypatch.setattr(optimistic, "second_costs", None)
  _door_in_a_wall(m, 0.0, 1.0, end=5.5)
  _stray(m, 2.0, 0.5)
  assert m._plan_optimistic(4.0, 0.0) == _waypoints(m, _law(m, 4.0, 0.0)[1])
  _paint(m, 5.5, 7.0, 10.0)
  assert m._plan_optimistic(4.0, 0.0) is None


def test_a_second_plan_is_no_doubting_plan_and_ends_where_it_says(mi):
  """What else a plan leaves behind it: the doubting run (`_doubt_run`) goes
  on as it stood, for only a way with every wall law ends one, and the walk's
  `oldWall` counts nothing; a goal a cell too near a wall for today's plan,
  which ends at a stand-in for it, is reached itself by the second."""
  m = mi
  _door_in_a_wall(m, *DOOR)
  _stray(m, 2.0, 1.5)
  m._doubt_run, m._doubt_from, m._old_way = 3, 9.0, None
  assert m._plan_optimistic(4.0, 1.5) is not None
  assert (m._doubt_run, m._doubt_from, m._old_way) == (3, 9.0, None)
  m.grid.grid[...] = 0.0
  _door_in_a_wall(m, 0.0, 1.0, end=5.5)
  _stray(m, 2.0, 0.5)
  cx, cy = m.grid.world_to_cell(4.0, -1.0)
  goal = m.grid.cell_to_world(cx // 2 * 2, cy // 2 * 2)
  m.grid.grid[cy // 2 * 2 - m.INFLATION_CELLS, cx // 2 * 2] = 4.0
  assert m._lattice_route(optimistic.map_costs(m._planning_grid(), 7, 2.0),
                          np.ones_like(m.low, dtype=bool), *goal, None)[2], "today's stands in"
  way = m._plan_optimistic(*goal)
  assert 0.0 < _crossing(way) < 1.0 and m._doubt_run == 0
  assert m._stand_in is None and math.dist(way[-1], goal) < 0.05


def test_no_second_plan_is_made_while_a_placing_window_is_open(mi, monkeypatch):
  """After a fall no picture lays or clears a cell while the belief is placed
  (`placing.Window`), so a lone cell that is a real wall is not hit again on
  the way to it: every wall is law until the window ends."""
  m = mi
  _door_in_a_wall(m, *DOOR)
  _stray(m, 2.0, 1.5)
  with monkeypatch.context() as placing:
    placing.setattr(m, "placing", object())
    assert m._plan_optimistic(4.0, 1.5) is None
  assert DOOR[0] < _crossing(m._plan_optimistic(4.0, 1.5)) < DOOR[1]


def test_what_only_the_depth_cameras_layer_holds_is_law_to_the_second_plan(mi):
  """A box across the door, which the map does not have and the layer does,
  shuts the second plan's way too, no lone cell about."""
  m = mi
  _door_in_a_wall(m, 1.0, 1.75)
  assert 1.0 < _crossing(m._plan_optimistic(4.0, 1.4)) < 1.75
  cx, cy = m.grid.world_to_cell(2.0, 1.0)
  m.low[cy:cy + 15, cx] = LOW_OCC + 0.1
  assert not m._lone_walls().any() and m._plan_optimistic(4.0, 1.4) is None


def test_a_second_plan_that_ends_at_a_stand_in_says_so_and_what_kept_it_off(mi):
  """A goal in the keep-off of a wall beyond the shut door, the way round it
  long: the walk's words read the second plan's own stand-in and that wall."""
  m = mi
  _door_in_a_wall(m, 0.0, 1.0, end=5.5)
  _stray(m, 2.0, 0.5)
  cx, cy = m.grid.world_to_cell(4.0, -1.0)
  m.grid.grid[cy - 3, cx - 20:cx + 20] = 4.0
  way = m._plan_optimistic(4.0, -1.0)
  assert 0.0 < _crossing(way) < 1.0
  assert m._stand_in == way[-1] and 0.1 < math.dist(way[-1], (4.0, -1.0)) < 0.5
  assert m._kept_by is not None


def test_the_straight_line_a_second_plan_is_weighed_by_begins_at_the_robot(mi, monkeypatch):
  """2 m from its goal, both far from the map's origin: the way through the
  door saves the toll, and the goal's own distance from the origin is no
  reason to make no second plan."""
  m = mi
  m.walked_m = 10.0
  _paint(m, 1.6, 5.5, 10.0)
  _paint(m, 6.5, 7.0, 10.0)
  _stray(m, 2.0, 6.0)
  monkeypatch.setattr(type(m), "pose", property(lambda s: (1.2, 6.0, 0.0)))
  monkeypatch.setattr(m, "_end_tolls", lambda planning: None)   # its price is this wall's length alone
  today, door = _law(m, 3.2, 6.0), _second(m, 3.2, 6.0)
  assert today[2] - door[2] >= m.SECOND_SAVES and today[2] - m.SECOND_SAVES < math.hypot(3.2, 6.0)
  assert m._plan_optimistic(3.2, 6.0) == _waypoints(m, door[1])


def test_another_robot_in_the_doorway_shuts_it_to_the_second_plan_too(mi, monkeypatch):
  """The other robot's disc is law to both: standing in the door it leaves no
  way, and a plan told to go round nobody (`_plan_near`, one further off than
  `PAST_M`) goes through."""
  m = mi
  _door_in_a_wall(m, *DOOR)
  _stray(m, 2.0, 1.5)
  monkeypatch.setattr(m, "others", [lambda: (2.0, 1.5)])
  assert m._plan_optimistic(4.0, 1.5) is None
  assert DOOR[0] < _crossing(m._plan_optimistic(4.0, 1.5, [])) < DOOR[1]


def _drive_by(m, monkeypatch, says: bool, resting: bool = True, there: bool = True, y: float = 1.5):
  """A drive to (4.0, `y`) up to its first command, the legs stubbed, with the
  other robot in the door at `y` (`there`) and `says` its answer to an ask: (the
  drive, that command or None where it ended, the ways it was asked off)."""
  asked = []
  other = [lambda: KeepClear(2.0, y, root="r2_", resting=resting)]
  monkeypatch.setattr(m, "others", other if there else [])
  monkeypatch.setattr(m, "ask_way", lambda root, way: asked.append(way) or says)
  monkeypatch.setattr(m, "_plan_memo", None)
  monkeypatch.setattr(m, "_nav_routine", lambda v, w: iter([(v, w)]))
  monkeypatch.setattr(m, "_drive_routine", lambda s, v, w: iter([(v, w)]))
  drive = m.drive_to_routine(4.0, y, 60.0)
  return drive, next(drive, None), asked


@pytest.mark.parametrize("round_by", ["a second door", "an old wall"])
def test_a_robot_at_rest_in_the_door_is_asked_before_another_plan_goes_round_it(mi, monkeypatch, round_by):
  """THE ORDER (#837): the other robot rests in the only door today's plan
  has, and there is a way round it only a second plan finds, by a door a cell
  too narrow, or only a doubting one, through a wall hit long ago. The drive
  asks it off the way through the door first, and stands; told no, it goes
  round at once."""
  m = mi
  m.grid.grid[...] = -3.0                                # floor all seen: `_round_unseen` asks nobody
  _door_in_a_wall(m, *DOOR, end=5.0)
  _paint(m, 5.75 if round_by == "a second door" else 5.0, 7.0, 10.0)
  if round_by == "an old wall":
    m.wall_walk[:] = -np.inf
  drive, command, (way,) = _drive_by(m, monkeypatch, says=True)
  assert command == (0.0, 0.0) and DOOR[0] < _crossing(way) < DOOR[1]
  drive.close()
  drive, command, asked = _drive_by(m, monkeypatch, says=False)
  assert len(asked) == 1 and command != (0.0, 0.0)
  crossing = _crossing(m._plan_memo[3])
  assert 5.0 < crossing < 5.75 if round_by == "a second door" else not DOOR[0] < crossing < DOOR[1]
  drive.close()


def test_a_robot_in_the_door_only_the_second_plan_opens_is_what_cuts_the_way(mi, monkeypatch):
  """One stray hit shuts the only door to today's plan, and the other robot is
  in it. At rest it is asked aside, before a doubting plan through an old wall
  too; where it says no or is on its feet the drive ends `peer`, never
  `no_route`."""
  m = mi
  _door_in_a_wall(m, *DOOR)
  _stray(m, 2.0, 1.5)
  for resting, asks in ((True, 1), (False, 0)):
    _, command, asked = _drive_by(m, monkeypatch, says=False, resting=resting)
    assert command is None and len(asked) == asks and m.last_drive["why"] == "peer"
  monkeypatch.setattr(m, "second_ways", ())
  for walls in (10.0, -np.inf):
    m.wall_walk[(m.grid.grid > OCC_THRESH) & ~m._lone_walls()] = walls
    drive, command, (way,) = _drive_by(m, monkeypatch, says=True)
    assert command == (0.0, 0.0) and DOOR[0] < _crossing(way) < DOOR[1]
    drive.close()
  assert [by for _, by in m.second_ways] == ["asked", "asked"]


def test_a_plan_no_drive_makes_goes_round_the_robot_whatever_the_last_drive_heard(mi, monkeypatch):
  """Nobody is asked for a plan made outside a drive (a step aside's, a find's
  first), so it goes round the robot at once: before any drive, while one
  waits for the robot it asked, and after one was cut off, told no or ended by
  an error in its plan, which a procedure's runner catches."""
  m = mi
  _door_in_a_wall(m, *DOOR, end=5.0)
  _paint(m, 5.75, 7.0, 10.0)
  monkeypatch.setattr(m, "others", [lambda: (2.0, 1.5)])
  way = m._plan_near(4.0, 1.5)
  assert 5.0 < _crossing(way) < 5.75
  for says in (True, False):
    drive, _, asked = _drive_by(m, monkeypatch, says=says)
    assert asked and m._plan_near(4.0, 1.5) == way, "while it waits or walks"
    drive.close()
    assert m._plan_near(4.0, 1.5) == way, "after it"
  with monkeypatch.context() as broken:
    broken.setattr(m, "_planning_grid", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
      _drive_by(m, monkeypatch, says=True)
  assert m._plan_near(4.0, 1.5) == way, "after one whose plan raised"


def test_two_robots_face_to_face_at_a_door_both_get_through_where_one_makes_way():
  """At rest either side of a door, each sets out through it at once, a second
  door a cell too narrow further on (#837's review). The first asks the second
  aside, which says yes; its own walk, planned round by the second door in that
  instant, ended the step it had agreed to and turned it to face the first, and
  each held for the other until both walks ran out. It finishes making way
  first. No physics: each body goes where its own commands take it, `dt` a
  step, and sees the other's in its corridor."""
  dt, ring = 0.1, 0.22 * np.exp(1j * np.linspace(0.0, math.tau, 24, endpoint=False))
  a, b = _body().mission, _body().mission
  for m, o, at in ((a, b, (1.52, 1.55, 0.0)), (b, a, (2.48, 1.55, math.pi))):
    m.grid.grid[...] = -3.0
    _door_in_a_wall(m, *DOOR, end=5.0)
    _paint(m, 5.75, 7.0, 10.0)
    m._set_pose(*at)
    m.last_motion_t = -math.inf                          # at rest
    m.others = [lambda o=o: KeepClear(*o.pose_xy(), root="other", resting=o.resting)]
    m.ask_way = lambda root, way, o=o: o.make_way(way, "other")
    m._nav_routine = lambda v, w: iter([command_for(v, 0.0, w)])
    m._drive_routine = lambda s, v, w: iter([command_for(v, 0.0, w)] * round(s / dt))
  walks = [a.drive_to_routine(4.5, 1.5, 40.0), b.drive_to_routine(-0.5, 1.5, 40.0)]
  commands = [STILL, STILL]
  while any(commands):                                   # None: that walk is over
    commands = [next(walk, None) for walk in walks]
    for m, command in zip((a, b), commands):
      command = command or STILL
      if m._aside is not None:                           # beneath it, as `_before_step` has it
        command = m._aside_command(command, m.data.time)
      if any(command):
        m.last_motion_t = m.data.time
      (x, y, th), (v, _, w) = m.pose, command
      m._set_pose(x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)
      m.data.time += dt
    for m, o in ((a, b), (b, a)):
      if not o.resting:
        (x, y, th), (ox, oy) = m.pose, o.pose_xy()
        seen = (complex(ox - x, oy - y) + ring) * np.exp(-1j * th)
        m.watch_for_peers(np.stack([seen.real, seen.imag], axis=1))
  assert b.last_aside["why"] == "aside" and b.asides == 1, b.last_aside
  assert [m.last_drive["why"] for m in (a, b)] == ["", ""], (a.last_drive, b.last_drive)


def _no_marks(m, monkeypatch, tolls: bool = False) -> None:
  """None so far; and none of a wall's end unless `tolls`: the second plans' alone."""
  for mark, none in (("second_ways", ()), ("second_ways_more", 0), ("second_plans", 0), ("toll_plans", (0, 0))):
    monkeypatch.setattr(m, mark, none)
  if not tolls:
    monkeypatch.setattr(m, "_end_tolls", lambda planning: None)


def test_a_row_says_asked_where_the_robot_in_the_way_is_still_too_far_off_to_ask(cams, mi, monkeypatch):
  """The other robot, 4 m off, shuts the only door: the plan round it ends
  "asked", no doubting plan made, and the plan without it (`PAST_M`) goes by
  today's, up to it. The drive read that last word alone, and the row of a walk
  the rule had changed said nothing of it (#837's review)."""
  m = mi
  _no_marks(m, monkeypatch)
  _door_in_a_wall(m, 3.0, 4.0)
  drive, command, asked = _drive_by(m, monkeypatch, says=False, y=3.5)
  assert command != (0.0, 0.0) and asked == [] and 3.0 < _crossing(m._plan_memo[3]) < 4.0
  assert cams.second_ways == {"secondWays": [[round(m.data.time, 3), "asked"]], "secondPlans": 1}
  drive.close()


def test_a_row_counts_the_second_plan_no_drive_made(cams, mi, monkeypatch):
  """A step aside's plan and a find's first are no drive's, so `secondWays` has
  none of them: `secondPlans` counts them, and never a plan that is today's."""
  m = mi
  _no_marks(m, monkeypatch)
  _door_in_a_wall(m, *DOOR, end=5.0)
  _paint(m, 5.75, 7.0, 10.0)
  assert DOOR[0] < _crossing(m._plan_near(4.0, 1.5)) < DOOR[1] and cams.second_ways == {}
  monkeypatch.setattr(m, "others", [lambda: (2.0, 1.5)])
  assert 5.0 < _crossing(m._plan_near(4.0, 1.5)) < 5.75
  assert cams.second_ways == {"secondPlans": 1}


def test_a_row_says_when_the_second_plan_was_taken_and_when_another_robot_was_to_be_asked(
    cams, mi, monkeypatch):
  """`Body.second_ways` (#837), for a flight's row alone: [sim s, act] where
  what a drive's plans go by turns to that act, once and never at every plan,
  the first `SECOND_WAYS_KEPT` and then a count; and `secondPlans`, every plan
  that was one, the held one never again. A walk by today's plans says
  nothing."""
  m = mi
  monkeypatch.setattr("pluggybot.navigator.STAGNATION_S", math.inf)
  monkeypatch.setattr(m, "REPLAN_HOLD_S", 3.0)
  monkeypatch.setattr(m.data, "time", 5.0)               # these three put back after
  _no_marks(m, monkeypatch)
  _door_in_a_wall(m, *DOOR, end=5.0)
  _paint(m, 5.75, 7.0, 10.0)

  def plan_again(held=False):
    m.data.time, m._plan_memo = m.data.time + 2.0, m._plan_memo if held else None
    next(drive)
  drive, _, _ = _drive_by(m, monkeypatch, says=False, there=False)
  plan_again()
  assert cams.second_ways == {}
  drive.close()
  drive, _, _ = _drive_by(m, monkeypatch, says=False)
  for held in (False, True, False):                      # ...the way past it planned before the held one
    plan_again(held)
  want = [[7.0, "asked"], [7.0, "second"]]
  assert cams.second_ways == {"secondWays": want, "secondPlans": 4}
  monkeypatch.setattr(m, "SECOND_WAYS_KEPT", 3)
  others = m.others
  for _ in range(3):                                     # the robot goes, and is back
    m.others = []
    plan_again()
    m.others = others
    plan_again()
  assert cams.second_ways == {"secondWays": [*want, [17.0, "second"]], "secondWaysMore": 2,
                              "secondPlans": 7}


# ---- a wall goes on past its seen end (`_end_tolls`) ----

GATE = (1.2, 2.2)                       # ...in a fence along x = 2.0, seen from y = -0.7 on


def _fence(m) -> None:
  """The fence before the research building as its first plan had it: seen for
  2 m beside the gate and not to its end, everything else unseen."""
  m.walked_m = 10.0
  _paint(m, -0.7, GATE[0], 10.0)
  _paint(m, GATE[1], 5.0, 10.0)


def test_a_fence_is_passed_by_the_gate_it_has_seen_and_not_past_the_end_it_has_not(cams, mi, monkeypatch):
  """THE FAILURE (#837): 484 of the camera robot's 599 first walks to the
  storeroom went round the research building, two minutes each. The way past the
  fence's seen end, floor nobody has seen, was a metre cheaper than the gate
  beside it; the robot followed the fence and its end moved ahead of it. The
  plan pays for a wall that may go on, and takes the gate. Once floor is seen
  past each end nothing is paid. It is a price and never a wall: a gap priced
  right across is walked through. A flight's row counts those plans and ways."""
  m, past = mi, -0.7 - 0.35
  _no_marks(m, monkeypatch, tolls=True)
  _fence(m)
  with monkeypatch.context() as today:
    today.setattr(m, "_end_tolls", lambda planning: None)
    assert _crossing(m._plan_optimistic(4.0, 0.0)) < past, "the premise"
  assert cams.second_ways == {}
  assert GATE[0] < _crossing(m._plan_optimistic(4.0, 0.0)) < GATE[1]
  assert cams.second_ways == {"tollPlans": [1, 0]}
  for y in (*np.arange(-1.2, -0.7, 0.02), *np.arange(5.0, 5.5, 0.02)):
    cx, cy = m.grid.world_to_cell(2.0, y)
    if m.grid.grid[cy, cx] == 0.0:
      m.grid.grid[cy, cx] = -5.0
  assert m._end_tolls(m._planning_grid()) is None
  assert _crossing(m._plan_optimistic(4.0, 0.0)) < past and m.toll_plans == (1, 0)
  m.grid.grid[...] = 0.0
  _paint(m, -3.0, -1.4, 10.0)
  _paint(m, 0.5, 7.0, 10.0)                             # 1.9 m apart: wider than a doorway
  assert -1.4 < _crossing(m._plan_optimistic(4.0, 0.0)) < 0.5
  assert cams.second_ways == {"tollPlans": [2, 1]}


def test_each_of_a_plans_three_searches_pays_the_same_at_a_walls_end(mi, monkeypatch):
  """Today's, the second and the doubting one (`_plan_optimistic`): a way one
  of them took past the end because it alone was not told would be the walk
  round the building again."""
  m, paid = mi, []
  _fence(m)
  tolls = m._end_tolls(m._planning_grid())
  monkeypatch.setattr(m, "_lattice_route", lambda cost, floor, x, y, bodies, tolls=None: paid.append(tolls)
                      or (np.ones(1), None, False))
  monkeypatch.setattr(m, "_doubted_costs", lambda planning: np.ones(planning.shape))
  assert m._plan_optimistic(4.0, 0.0) is None and len(paid) == 3
  assert tolls is not None and all((t == tolls).all() for t in paid)


def test_with_the_lidar_no_wall_goes_on_and_its_search_reads_todays_numbers_to_the_bit(mi, monkeypatch):
  """Its map holds a wall's whole length at once. Nothing is laid on its
  lattice, its search is bounded as it was, and the toll is never computed."""
  m, read = mi, []
  _no_marks(m, monkeypatch, tolls=True)
  _fence(m)
  monkeypatch.setattr(m, "sensors", "lidar")
  monkeypatch.setattr(optimistic, "end_tolls", None)
  route = optimistic.route
  monkeypatch.setattr(optimistic, "route", lambda graph, lattice, *a, **kw: read.append((lattice.tobytes(), kw))
                      or route(graph, lattice, *a, **kw))
  way = m._plan_optimistic(4.0, 0.0)
  costs = optimistic.map_costs(m._planning_grid(), m.INFLATION_CELLS, m.UNKNOWN_COST)
  assert read == [(optimistic.coarsen(costs).tobytes(), {"dearest": None})]
  assert _crossing(way) < -0.7 - 0.35 and m.toll_plans == (0, 0)


def test_the_walls_walks_ride_a_save(monkeypatch):
  """What decides a doubting plan comes back with the map (`kept_state`), and
  a stand it was saved in goes on to the bit: what had crept and was not yet
  counted counts after it. A save from before the grain goes on from its
  last frame."""
  a, b = _body(), _body()
  a.mission.walked_m, a.mission._walk_pose = 7.5, (0.1, 0.2, 0.3)
  a.mission.wall_walk[10, 12] = 3.25
  state, arrays = a.mission.kept_state()
  assert b.mission.restore_kept(state, arrays)
  assert b.mission.walked_m == 7.5 and b.mission._walk_pose == (0.1, 0.2, 0.3)
  assert b.mission.wall_walk[10, 12] == 3.25 and np.isneginf(b.mission.wall_walk[0, 0])
  a, b = a.mission, b.mission
  x, y, _ = a.pose
  stand = (x, y) + np.random.default_rng(1).normal(0.0, 0.001, (20, 2))
  _folded_at(a, monkeypatch, [*stand, (x + 0.008, y)])
  state, arrays = a.kept_state()
  assert b.restore_kept(state, arrays)
  for m in (a, b):
    _folded_at(m, monkeypatch, [(x + 0.012, y)])
  assert a.walked_m > 7.51 and a._walk_from[0] == x + 0.012, "counted from before the save"
  assert (b.walked_m, b.sway_m, b._walk_from) == (a.walked_m, a.sway_m, a._walk_from)
  del state["walkFrom"]
  assert b.restore_kept(state, arrays)
  assert b._walk_from == b._walk_pose == (x + 0.008, y, a.pose[2]) and b.sway_m == 0.0


def _stamp(m, ahead: float, left: float, walk: float) -> None:
  cy, cx = _cell(m, ahead, left)
  m.grid.grid[cy, cx], m.wall_walk[cy, cx] = 4.0, walk


def test_with_no_lidar_the_front_stop_reads_the_maps_fresh_walls_in_its_box(mi):
  """The layer is kept off the map's walls (`_walls`), so the camera's front
  stop reads the map's FRESH walls in its box too: read alone, the layer let
  the left hand into a door's jamb and a table's edge. An old wall stops
  nothing (a doubting plan may cross it); nor does a fresh one past the box."""
  m = mi
  m.walked_m = 10.0
  frame = DepthFrame(z=np.zeros((1, 1)), points=np.zeros((0, 3)), self_fraction=0.0,
                     peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
  _stamp(m, 0.2, 0.15, 10.0 - FRESH_M - 0.5)
  assert not m._camera_blocked(frame)
  _stamp(m, 0.6, 0.0, 10.0)
  _stamp(m, 0.2, 0.45, 10.0)
  assert not m._camera_blocked(frame)
  _stamp(m, 0.2, 0.15, 10.0 - FRESH_M + 0.5)
  assert m._camera_blocked(frame)


def test_with_the_lidar_the_cameras_front_stop_never_runs(mi, monkeypatch):
  """Under `lidar` the front stop is the LIDAR's scan alone: a fresh map wall
  in the box sets no back-off through the camera."""
  m = mi
  m.walked_m = 10.0
  _stamp(m, 0.2, 0.0, 10.0)
  frame = DepthFrame(z=np.zeros((1, 1)), points=np.zeros((0, 3)), self_fraction=0.0,
                     peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
  monkeypatch.setattr(m, "latest_depth", lambda: frame)
  monkeypatch.setattr(m, "_place_step", lambda: None)
  t = float(m.data.time)
  for sensors, stops in (("lidar", False), ("cameras", True)):
    monkeypatch.setattr(m, "sensors", sensors)
    monkeypatch.setattr(m, "backoff_until", -1.0)
    m._frame_t, m._frame_used_t, m._camera_used_t, m._frame_level = t, t - 1.0, t - 1.0, True
    m._look_step()
    assert (m.backoff_until > t) is stops, sensors


def test_the_low_layer_clips_the_cells_it_moved_as_a_whole_clip_would(mi):
  """#755: `_fold_low` clips only the cells a frame moved, bit for bit the
  whole layer's clip: a layer already at its bounds and just inside them, hit
  and passed over by frames of floor, a low box and a wall within its reach."""
  m = mi
  rng = np.random.default_rng(755)
  m.low[...] = rng.uniform(-LOW_CLAMP, LOW_CLAMP, m.low.shape).astype(np.float32)
  m.low[rng.random(m.low.shape) < 0.3] = rng.choice(np.float32([-LOW_CLAMP, LOW_CLAMP, 3.8, -3.8]))
  start = m.low.copy()
  frames = [np.concatenate([_fan(0.6, 1.7), _fan(1.0, 1.1, 0.3, 4.0), _wall(1.6, 30.0)]) for _ in range(4)]

  def fold(whole):
    m.low[...] = start
    for f in frames:
      m._fold_low(f)
      if whole:
        np.clip(m.low, -LOW_CLAMP, LOW_CLAMP, out=m.low)
    return m.low.copy()

  moved, clipped = fold(False), fold(True)
  assert np.array_equal(moved.view(np.uint32), clipped.view(np.uint32))
  assert not np.array_equal(moved, start)


def test_the_low_layer_refuses_a_layer_it_cannot_write_its_floor_through(mi):
  """#755: `_fold_low` lowers the floor's cells through a flat view of the
  layer; of one that is not C-contiguous `reshape` makes a copy, and the
  floor's evidence was lost without a word."""
  m = mi
  kept = m.low
  m.low = np.asfortranarray(np.zeros_like(kept))
  try:
    with pytest.raises(ValueError, match="C-contiguous"):
      m._fold_low(_fan(0.6, 1.7))
  finally:
    m.low = kept


# ---- the map's wall floor in the camera's own figures (#837's B54; `mission.wall_floor`)

_PITCH = math.radians(40.0)
_AXIS = np.array([math.cos(_PITCH), 0.0, -math.sin(_PITCH)])


def _at(z_ax: float, height: float, eye=(0.082, 0.0, 1.26), left: float = 0.0) -> np.ndarray:
  """A point in the level frame `z_ax` m of axial depth along `_AXIS` from
  `eye`, read `height` m over the floor, `left` m to the side."""
  drop = height - eye[2]
  ahead = (z_ax - drop * _AXIS[2]) / _AXIS[0]
  return np.array([[eye[0] + ahead, eye[1] + left, height]])


def test_at_the_parts_told_noise_the_wall_floor_is_low_min_z_for_every_point_that_can_be_a_wall():
  """At the part's figure the floor is `LOW_MIN_Z` for EVERY point a wall
  can be -- read past `MAX_Z` (a long bias, the noise) or below an eye
  bobbed up too, where the height error outgrows the part's farthest
  floor: the cap holds it, or the part's rows would move."""
  reached = False
  for ez in (1.15, 1.26, 1.32, 1.40):
    eye = np.array([0.082, 0.0, ez])
    pts = np.vstack([_at(z, h, eye=eye, left=s) for z in np.linspace(0.28, 3.4, 40)
                     for h in np.linspace(LOW_MIN_Z, LOW_MAX_Z, 30) for s in (-1.5, 0.0, 1.5)])
    rel = pts - eye
    reached |= bool((np.abs(rel @ _AXIS) * np.abs(rel[:, 2]) > FAR_FLOOR_M2).any())
    assert (wall_floor(pts, eye, _AXIS, NOISE_K) == LOW_MIN_Z).all()
  assert reached                                         # the cap is met


def test_at_the_sheets_told_noise_a_floor_point_read_10_cm_high_3_m_out_is_no_wall_and_30_cm_is():
  """At the sheet's 0.01 a floor point read 0.10 m high 3 m out is within
  5.9 sigma of the floor (its floor 0.205 m): no wall; one read 0.30 m
  high is. At the part's figure both are walls, as before."""
  eye = np.array([0.082, 0.0, 1.26])
  low, high = _at(3.0, 0.10), _at(3.0, 0.30)
  assert float(((low - eye) @ _AXIS)[0]) == pytest.approx(3.0)
  assert wall_floor(low, eye, _AXIS, SHEET_K)[0] == pytest.approx(0.205, abs=0.001)
  assert wall_floor(high, eye, _AXIS, SHEET_K)[0] <= 0.30
  assert wall_floor(np.vstack([low, high]), eye, _AXIS, NOISE_K).tolist() == [LOW_MIN_Z] * 2


def test_near_the_robot_the_wall_floor_is_low_min_z_at_the_sheets_told_noise():
  """Near the robot the height error is small whatever the figure: within
  1.1 m of axial depth the sheet's 0.01 asks `LOW_MIN_Z`, as the part does
  (a floor raised for the figure alone, never the range, failed this)."""
  eye = np.array([0.082, 0.0, 1.26])
  near = np.vstack([_at(z, h, left=s) for z in (0.3, 0.6, 0.9, 1.1)
                    for h in (LOW_MIN_Z, 0.2, 0.6, 1.0, LOW_MAX_Z) for s in (-0.5, 0.0, 0.5)])
  assert (wall_floor(near, eye, _AXIS, SHEET_K) == LOW_MIN_Z).all()


def test_a_points_axial_depth_off_the_eye_and_axis_is_the_frames_own_reading(mi, monkeypatch):
  """`_eye_axis` lays the eye and the look's axis as `_levelled` lays the
  points: a real frame's axial depth off them is its own reading, noise and
  all -- the error `wall_floor` sizes is along it."""
  m = mi
  monkeypatch.setattr(m, "_frame", None)
  monkeypatch.setattr(m, "_frame_t", -1e9)
  frame = m.latest_depth()
  eye, axis = m._eye_axis()
  read = frame.z[~np.isnan(frame.z)]
  assert len(read) == len(frame.points) > 1000 and read.max() > 2.5
  assert np.allclose((frame.points - eye) @ axis, read, atol=1e-9)
  assert 1.15 < eye[2] < 1.35


def test_the_cameras_map_lays_a_wall_only_from_its_wall_floor(mi, monkeypatch):
  """`_fold_map` reads `wall_floor` at its camera's told figure: a frame of
  floor with a point read 0.10 m high 3 m out lays a wall at the part's
  figure and none at the sheet's; one read 0.30 m high lays it at both."""
  m = mi
  eye, axis = m._eye_axis()
  floor = _fan(0.6, 2.4, eye=tuple(eye[:2]), deg=2.0)

  def lay(h: float, told: float):
    monkeypatch.setattr(m.depth, "noise_k", told)
    m.grid.grid[...] = 0.0
    zax = 3.0
    drop = h - eye[2]
    flat = math.hypot(axis[0], axis[1])
    ahead = (zax - drop * axis[2]) / flat
    p = np.array([[eye[0] + ahead * axis[0] / flat, eye[1] + ahead * axis[1] / flat, h]])
    assert float(((p - eye) @ axis)[0]) == pytest.approx(zax, abs=1e-6)
    m._fold_map(np.vstack([floor, p]))
    return m.grid.grid[_cell(m, float(p[0, 0]), float(p[0, 1]))] > OCC_THRESH

  assert lay(0.10, NOISE_K) and not lay(0.10, SHEET_K)
  assert lay(0.30, NOISE_K) and lay(0.30, SHEET_K)


def _told(m, monkeypatch, noise_k):
  """Its camera told `noise_k`, looking along `_AXIS` from its usual eye."""
  monkeypatch.setattr(m.depth, "noise_k", noise_k)
  monkeypatch.setattr(m, "_eye_axis", lambda: (np.array([0.082, 0.0, 1.26]), _AXIS))


def _low_cells(m, frame, frames: int = 5) -> int:
  m.low[...] = 0.0
  for _ in range(frames):
    m._fold_low(frame)
  return int((m.low > LOW_OCC).sum())


def test_the_low_layer_takes_a_point_from_low_min_z_at_the_parts_told_noise(mi, monkeypatch):
  """At the part's figure the layer's height is `LOW_MIN_Z`, near and far: a
  point just over it is laid, one just under it is not (a height raised
  whatever the figure lays nothing at 1.6 m)."""
  _told(mi, monkeypatch, NOISE_K)
  for out in (0.8, 1.6):
    assert _low_cells(mi, _fan(out, out, LOW_MIN_Z + 0.001)) > 0
    assert _low_cells(mi, _fan(out, out, LOW_MIN_Z - 0.001)) == 0


def test_a_flat_floor_read_with_the_sheets_noise_lays_no_low_cell(mi, monkeypatch):
  """Bare floor 1.4-1.6 m out read by the sheet's error (4 sigma: a short
  unit's bias and its noise) stands over `LOW_MIN_Z`: from there up it is a
  thing on the floor, and such cells shut a door. At its told figure the
  layer lays none of it."""
  eye = np.array([0.082, 0.0, 1.26])
  floor = _fan(1.4, 1.6)
  z_ax = (floor - eye) @ _AXIS
  read = floor + (4 * SHEET_K * z_ax)[:, None] * (eye - floor)      # its error along the axial depth
  assert LOW_MIN_Z < read[:, 2].min() and read[:, 2].max() < 0.13
  _told(mi, monkeypatch, NOISE_K)
  assert _low_cells(mi, read) > 0                                   # what it laid without the rule
  _told(mi, monkeypatch, SHEET_K)
  assert _low_cells(mi, read) == 0


def test_a_9_cm_box_near_the_robot_is_laid_at_the_sheets_noise_and_stays_laid_from_farther(mi, monkeypatch):
  """A box 0.09 m high is laid from 0.6 m out at the sheet's figure (a height
  raised without regard to range lays nothing), and seen again from farther,
  its top refused, the floor's points in its cells take none of it back."""
  _told(mi, monkeypatch, SHEET_K)
  assert _low_cells(mi, _fan(0.55, 0.6, 0.09, 4.0)) > 0
  far = np.concatenate([_fan(1.5, 1.5, 0.09, 2.0), _fan(1.5, 1.5, 0.0, 2.0)])
  mi.low[...] = 0.0
  j, i = _cell(mi, 1.582)
  mi.low[j, i] = LOW_CLAMP
  for _ in range(10):
    mi._fold_low(far)
  assert mi.low[j, i] == LOW_CLAMP


def _walk_low(body, draw: int, start: float, end: float, step: float = 0.08) -> int:
  """Its camera's own frames folded into both maps as it is moved from
  `start` to `end` m along x, noise drawn afresh for `draw`: the most cells
  the low layer held at once (a flight is not needed: the claim is what the
  frames lay)."""
  m, d = body.mission, body.mission.data
  m.depth.rng = np.random.default_rng(draw)
  most = 0
  for x in np.arange(start, end + 1e-9, step):
    d.qpos[0] = x
    mujoco.mj_forward(m.model, d)
    m._set_pose(*m.true_pose())
    points = m._levelled(m.depth.frame(d, m.waist_read())).points
    m._fold_low(points)
    m._fold_map(points)
    most = max(most, int((m.low > LOW_OCC).sum()))
  return most


def test_a_9_cm_box_come_onto_seen_floor_is_laid_before_the_front_stop_at_the_sheets_noise():
  """A box 0.09 m high on floor both maps hold as sure floor, the camera
  reading long: laid by 0.45 m off (the front stop is 0.40). From -4 its
  cells need 8 hits and get 5 to 8, so without the lift to 0 of a cell
  holding a refused point it is laid in none of these three draws."""
  body = _body('<geom type="box" size="0.15 0.15 0.045" pos="3.15 0 0.045"/>',
               d435=PRESETS["datasheet"].first)
  m = body.mission
  for draw in range(3):
    m.low[...], m.grid.grid[...] = -LOW_CLAMP, -5.0
    assert _walk_low(body, draw, 1.6 + 0.01 * draw, 2.55) > 0, draw


def test_a_refused_points_cell_is_lifted_only_while_the_robot_moves(mi, monkeypatch):
  """Stood still, a short-reading camera's far pixels err the same way every
  frame, and a lifted cell of bare floor was laid in 3 hits: the cell stays
  sure floor until the body has moved since the last frame folded."""
  _told(mi, monkeypatch, SHEET_K)
  refused, cell = _fan(1.5, 1.5, 0.09, 2.0), _cell(mi, 1.582)
  mi._fold_map(_fan(0.6, 1.4))
  mi.low[...] = -LOW_CLAMP
  for _ in range(3):
    mi._fold_low(refused)
    mi._fold_map(refused)
  assert mi.low[cell] == -LOW_CLAMP
  x, y, th = mi.pose
  mi._walk_pose = (x - 0.08, y, th)
  mi._fold_low(refused)
  assert mi.low[cell] == 0.0


def test_a_refused_point_lifts_its_own_cell_and_not_the_floor_beside_it(mi, monkeypatch):
  _told(mi, monkeypatch, SHEET_K)
  mi.low[...] = -LOW_CLAMP
  mi._fold_low(np.concatenate([_fan(1.5, 1.5, 0.09, 0.0), _fan(1.2, 1.7)]))
  assert mi.low[_cell(mi, 1.582)] == 0.0
  assert mi.low[_cell(mi, 1.482)] == -LOW_CLAMP


def test_a_refused_points_cell_is_lifted_to_zero_before_the_frames_hits(mi, monkeypatch):
  """Lifted after them, the frame's hit is lost; lifted to less, a thing on
  seen floor needs a hit more."""
  _told(mi, monkeypatch, SHEET_K)
  mi.low[...] = -LOW_CLAMP
  mi._fold_low(np.concatenate([_fan(1.5, 1.5, 0.09, 0.0), _fan(1.5, 1.5, 0.3, 0.0)]))
  assert mi.low[_cell(mi, 1.582)] == pytest.approx(LOW_HIT)


@pytest.mark.parametrize("preset", ["datasheet-", "flat-"])
def test_bare_floor_walked_over_lays_no_low_cell_at_the_sheets_noise(preset):
  """The camera reading short, bare floor stands over `LOW_MIN_Z`: neither
  the points the layer takes nor the lift of a refused point's cell adds up
  to a thing (from `LOW_MIN_Z` alone, or a refused point counted as a hit,
  cells are laid)."""
  body = _body(d435=PRESETS[preset].first)
  m = body.mission
  for draw in range(3):
    m.low[...], m.grid.grid[...] = 0.0, 0.0
    assert _walk_low(body, draw, 0.0, 3.0) == 0, draw


def test_a_point_under_its_wall_floor_ends_its_ray_short_of_it_and_frees_no_box_behind(mi, monkeypatch):
  """A point from `LOW_MIN_Z` up that the sheet's wall floor refuses lays
  nothing AND ends its bearing's ray a cell short of it: a box laid from
  nearer, read 0.12 m high from 2.5 m with floor seen behind it, keeps its
  wall (run on to that floor, the ray cleared it); the floor before it is
  freed as a hit's ray frees it."""
  m = mi
  eye, axis = m._eye_axis()
  flat = math.hypot(axis[0], axis[1])
  ahead = (2.5 - (0.12 - eye[2]) * axis[2]) / flat
  box = np.array([[eye[0] + ahead * axis[0] / flat + dy * -axis[1] / flat,
                   eye[1] + ahead * axis[1] / flat + dy * axis[0] / flat, 0.12] for dy in (-0.01, 0.0, 0.01)])
  floor = _fan(0.6, ahead + 0.4, eye=tuple(eye[:2]), deg=0.4, step=0.01)
  cell, before = _cell(m, float(box[1, 0]), float(box[1, 1])), _cell(m, float(box[1, 0]) - 0.5, float(box[1, 1]))
  monkeypatch.setattr(m.depth, "noise_k", SHEET_K)
  assert (wall_floor(box, eye, axis, SHEET_K) > 0.12).all()
  m.grid.grid[cell] = 4.0
  for _ in range(5):
    m._fold_map(np.vstack([floor, box]))
  assert m.grid.grid[cell] == 4.0 and m.grid.grid[before] < FREE_THRESH


def test_on_a_diagonal_the_short_ray_frees_no_corner_of_the_unsure_points_cell(mi, monkeypatch):
  """The short ray ends a cell's DIAGONAL short of its point: a point in
  its cell's far corner, met on a bearing 45 deg off the grid, is still in
  that cell one side back, and its box was cleared every frame."""
  m = mi
  x, y, th = m.pose
  ex, ey = m.eye_xy()
  g = m.grid
  E = np.array([x + ex * math.cos(th) - ey * math.sin(th), y + ex * math.sin(th) + ey * math.cos(th)])
  W = E + 2.5 * np.array([math.cos(math.pi / 4), math.sin(math.pi / 4)])
  cx, cy = g.world_to_cell(*W)
  W = np.array([g.x_min + (cx + 0.9) * g.resolution, g.y_min + (cy + 0.9) * g.resolution])
  bearing = math.atan2(*(W - E)[::-1])

  def robot(pts):
    d = pts - (x, y)
    return np.column_stack([d @ (math.cos(th), math.sin(th)), d @ (-math.sin(th), math.cos(th))])

  far = float(np.hypot(*(W - E)))
  runs = [E + s * np.array([math.cos(bearing + da), math.sin(bearing + da)])
          for s in np.arange(0.6, far + 0.4, 0.01) for da in (0.0,)]
  floor = np.column_stack([robot(np.array(runs)), np.zeros(len(runs))])
  box = np.column_stack([robot(W[None, :]), [0.12]])
  monkeypatch.setattr(m.depth, "noise_k", SHEET_K)
  assert (wall_floor(box, *m._eye_axis(), SHEET_K) > 0.12).all()
  g.grid[cy, cx] = 4.0
  for _ in range(5):
    m._fold_map(np.vstack([floor, box]))
  assert g.grid[cy, cx] == 4.0
