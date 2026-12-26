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

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import FRESH_M, TURN_M
from pluggybot.mapping import optimistic
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH
from pluggybot.perception.depth import DepthFrame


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
  saved = m.grid.grid.copy(), m.low.copy(), m.wall_walk.copy(), m.walked_m, m._walk_pose
  m.grid.grid[...] = 0.0
  m.low[...] = 0.0
  m.wall_walk[...] = -np.inf
  m.walked_m, m._walk_pose = 0.0, None
  yield m
  m.grid.grid[...], m.low[...], m.wall_walk[...], m.walked_m, m._walk_pose = saved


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
  """The wall across the whole map: an OLD copy of it laid 0.25 m off along
  itself, which pinches the door shut, and a FRESH one where it stands
  beside the door -- the far wall seen only long ago."""
  m.walked_m = 10.0
  _paint(m, -3.0, DOOR[0] + 0.25, 0.0)
  _paint(m, DOOR[1] + 0.25, 7.0, 0.0)
  _paint(m, 0.0, DOOR[0], 10.0)
  _paint(m, DOOR[1], 3.0, 10.0)


def _crossing(way) -> float:
  """Where a way of waypoints crosses x = 2.0, its y."""
  for (x0, y0), (x1, y1) in zip([(0.0, 0.0)] + way, way):
    if x0 < 2.0 <= x1:
      return y0 + (y1 - y0) * (2.0 - x0) / (x1 - x0)
  raise AssertionError(f"never crosses: {way}")


def test_a_door_an_old_copy_of_its_jamb_shuts_is_opened_by_a_doubting_plan_and_no_wall_beside_it(mi):
  """THE RULE (#837): the walls as law find no way -- the old copy narrows
  the door to 0.75 m, under the inflation's 0.70 and the lattice's three
  cells -- and the doubting plan takes the way that crosses the least old
  wall: through the door, never through the old wall on the straight line,
  which costs its whole thickness. The walk's record says it leaned."""
  m = mi
  _pinched(m)
  law = optimistic.map_costs(m._planning_grid(), m.INFLATION_CELLS, m.UNKNOWN_COST)
  assert m._lattice_route(law, np.isfinite(law), 4.0, -1.0, None)[1] is None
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
  m._walk_pose, walked = (x, y, th - 1.0), m.walked_m
  m._fold_map(np.zeros((0, 3)))
  assert m.walked_m == pytest.approx(walked + TURN_M)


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


def test_the_walls_walks_ride_a_save():
  """What decides a doubting plan comes back with the map (`kept_state`)."""
  a, b = _body(), _body()
  a.mission.walked_m, a.mission._walk_pose = 7.5, (0.1, 0.2, 0.3)
  a.mission.wall_walk[10, 12] = 3.25
  state, arrays = a.mission.kept_state()
  assert b.mission.restore_kept(state, arrays)
  assert b.mission.walked_m == 7.5 and b.mission._walk_pose == (0.1, 0.2, 0.3)
  assert b.mission.wall_walk[10, 12] == 3.25 and np.isneginf(b.mission.wall_walk[0, 0])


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
  from pluggybot.humanoid.mission import LOW_CLAMP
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
