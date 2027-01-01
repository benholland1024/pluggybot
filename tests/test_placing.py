"""Placed again after a fall with no LIDAR (#837 lane C; `mapping/placing.py`,
`HumanoidMission._open_placing`): the fit on made-up walls, the gate on the
ways the walls fix, the get-up's measured move and its gate."""
import json
import math

import numpy as np

from pluggybot.mapping import placing
from pluggybot.mapping.frontier import OCC_THRESH
from pluggybot.mapping.occupancy_grid import OccupancyGrid


def _grid(walls, size=10.0):
  """A `size` m square map, the cells under each segment ((x0, y0), (x1, y1)) walls."""
  g = OccupancyGrid(0.0, 0.0, size, size, 0.05)
  for (x0, y0), (x1, y1) in walls:
    for u in np.linspace(0.0, 1.0, 400):
      ix, iy = g.world_to_cell(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
      g.grid[iy, ix] = 3.0
  return g


def _seen(walls, off, step=0.02):
  """The walls' points as a belief `off` (dx, dy) from the truth places them:
  each wall moved by `off` (the fit's answer is -off)."""
  pts = []
  for (x0, y0), (x1, y1) in walls:
    n = int(math.hypot(x1 - x0, y1 - y0) / step)
    u = np.linspace(0.0, 1.0, n)[:, None]
    pts.append(np.array([x0, y0]) + u * np.array([x1 - x0, y1 - y0]))
  return np.concatenate(pts) + np.asarray(off)


CORNER = [((3.0, 7.0), (7.0, 7.0)), ((7.0, 3.0), (7.0, 7.0))]
CORRIDOR = [((2.0, 4.0), (8.0, 4.0)), ((2.0, 6.0), (8.0, 6.0))]


def test_a_corner_fixes_both_ways_and_the_fit_finds_the_truths_offset():
  """The belief 0.30 m west and 0.20 m north of the truth: the corner's
  points, placed by it, fit the map at (+0.30, -0.20) to a cell; both ways
  fixed, and the correction is the offset."""
  w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  w.add(_seen(CORNER, (-0.30, 0.20)))
  fit = w.fit(1.0)
  assert fit is not None
  assert np.allclose(fit.offset, (0.30, -0.20), atol=0.051), fit.offset
  assert len(fit.ways) == 2 and all(f for *_, f in fit.ways), [(sd, r) for _, sd, r, _ in fit.ways]
  assert np.allclose(fit.correction(), (0.30, -0.20), atol=0.051)


def test_a_corridor_fixes_its_width_and_never_its_length():
  """The belief 0.25 m off along the corridor and 0.15 m across it: only
  the way across is fixed, and the correction moves the belief across alone."""
  w = placing.Window(_grid(CORRIDOR), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  w.add(_seen(CORRIDOR, (0.25, 0.15)))
  fit = w.fit(1.0)
  assert fit is not None
  fixed = [e for e, _, _, f in fit.ways if f]
  assert len(fixed) == 1 and abs(fixed[0][1]) > 0.99, fit.ways
  d = fit.correction()
  assert abs(d[0]) < 0.01 and abs(d[1] + 0.15) <= 0.051, d


def test_a_way_fixed_once_is_judged_again_only_across_it():
  """Once the corridor's width is fixed, the next fit judges its length
  alone: still unfixed."""
  w = placing.Window(_grid(CORRIDOR), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0,
                     fixed=[(0.0, 1.0)])
  w.add(_seen(CORRIDOR, (0.25, 0.0)))
  fit = w.fit(1.0)
  assert len(fit.ways) == 1 and abs(fit.ways[0][0][0]) > 0.99 and not fit.ways[0][3]


def test_too_few_points_or_no_walls_fit_nothing():
  w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  w.add(_seen(CORNER, (0.0, 0.0))[:placing.MIN_POINTS // 4])
  assert w.fit(1.0) is None
  empty = placing.Window(_grid([]), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  empty.add(_seen(CORNER, (0.0, 0.0)))
  assert empty.fit(1.0) is None


def test_a_rival_as_good_along_a_way_keeps_it_unfixed():
  """The corner's east wall laid again 0.40 m east, 3.5 m of its 4 (a wall
  laid twice), inside the window: a second peak under the best's own spread
  but over `RIVAL_SHARE` of it, 0.40 m along x -- the way along x is not
  fixed, the way along y is."""
  copy = [((7.4, 3.5), (7.4, 7.0))]
  w = placing.Window(_grid(CORNER + copy), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  w.add(_seen(CORNER, (0.15, 0.0)))
  fit = w.fit(1.0)
  along_x = [f for e, _, _, f in fit.ways if abs(e[0]) > 0.9]
  along_y = [f for e, _, _, f in fit.ways if abs(e[1]) > 0.9]
  assert along_x == [False] and along_y == [True], fit.ways


def test_the_bound_is_metres_and_a_fit_comes_once_a_second():
  w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.TYPICAL_HALF_M, 3.0)
  assert not w.ends(3.0 + placing.BOUND_M - 0.1) and w.ends(3.0 + placing.BOUND_M)
  assert not w.again(3.0 + placing.AGAIN_M - 0.1) and w.again(3.0 + placing.AGAIN_M)
  assert w.due(10.0)
  w.add(_seen(CORNER, (0.0, 0.0)))
  w.fit(10.0)
  assert not w.due(10.0 + placing.FIT_EVERY_S - 0.01) and w.due(10.0 + placing.FIT_EVERY_S)


def test_the_wide_window_finds_a_get_up_its_whole_move_off_either_way():
  """After an untypical get-up the belief is where the fall began and the
  body up to 1.23 m off it, any way (C71's falls): the wide window round
  the belief finds 1.2 m ahead as it finds 1.2 m behind."""
  for off in ((-1.2, 0.3), (1.2, -0.3)):
    w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.WIDE_HALF_M, 0.0)
    w.add(_seen(CORNER, off))
    fit = w.fit(1.0)
    assert fit is not None and all(f for *_, f in fit.ways), (off, fit.ways)
    assert np.allclose(fit.correction(), (-off[0], -off[1]), atol=0.051), (off, fit.correction())


def test_a_way_placed_moves_the_points_and_the_centre_and_stays_fixed():
  w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.WIDE_HALF_M, 0.0)
  w.add(_seen(CORNER, (0.0, 0.0))[:10])
  pts = w.points.copy()
  w.placed(np.array([1.6, 0.0]), [np.array([1.0, 0.0])])
  assert np.allclose(w.centre, (6.6, 5.0)) and np.allclose(w.points, pts + (1.6, 0.0))
  assert len(w.fixed) == 1 and np.allclose(w.fixed[0], (1.0, 0.0))


def test_a_best_on_the_squares_edge_fixes_no_way():
  """A peak tight across a ridge running diagonally, its top past the
  search's x edge: the best on the edge is 0.20 m south of the top, and the
  spread there is one cell. Judged along the edge's own way (y), its
  projection is inside the window, but it is cut short: no way is fixed."""
  w = placing.Window(_grid([]), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  res = w.grid.resolution
  k = int(round(w.half_m / res))
  offs = (np.arange(2 * k + 1) - k) * res
  gy, gx = np.meshgrid(offs, offs, indexing="ij")
  top = np.array([0.60, -0.05])
  along, across = np.array([1.0, 1.0]) / math.sqrt(2.0), np.array([1.0, -1.0]) / math.sqrt(2.0)
  d = np.stack([gx - top[0], gy - top[1]], axis=-1)
  per = np.exp(-0.5 * ((d @ along) / 0.30) ** 2 - 0.5 * ((d @ across) / 0.03) ** 2)
  best = float(per.max())
  fit = w._judge(per, best, 0.0, 200, k, res, [])
  assert math.isclose(fit.offset[0], w.half_m) and abs(fit.offset[1] - top[1]) > 0.15, fit.offset
  assert best * 200 >= placing.MIN_ON_WALLS and all(sd < placing.TIGHT_SD_M for _, sd, _, _ in fit.ways)
  assert not any(f for *_, f in fit.ways), fit.ways


def test_a_narrow_window_past_its_reach_finds_its_best_on_the_edge_and_widened_fixes_it():
  """The body 0.6 m off the moved belief, past the typical window's 0.40 m
  (C71's back push of 70 N s stood 0.51 m off): the best on the edge, no
  way fixed; widened, both ways and the whole offset."""
  w = placing.Window(_grid(CORNER, 30.0), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  w.add(_seen(CORNER, (0.6, -0.2)))
  fit = w.fit(1.0)
  assert fit.edge and not any(f for *_, f in fit.ways)
  w.widen()
  wide = placing.Window(w.grid, (5.0, 5.0), placing.WIDE_HALF_M, 0.0)
  assert w.half_m == placing.WIDE_HALF_M and np.array_equal(w.field, wide.field)
  fit = w.fit(2.0)
  assert not fit.edge and all(f for *_, f in fit.ways)
  assert np.allclose(fit.correction(), (-0.6, 0.2), atol=0.051), fit.correction()


def test_a_turned_window_turns_its_points_about_where_the_belief_stands():
  """About the belief as it stands now (6, 5), never the window's centre
  where it opened (5, 5): the robot has walked on."""
  w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  w.points = np.array([[8.0, 5.0], [6.0, 3.0]])
  w.turned(math.pi / 2, (6.0, 5.0))
  assert np.allclose(w.points, [[6.0, 7.0], [8.0, 5.0]])


def test_the_window_comes_back_from_its_kept_state_and_fits_the_same():
  w = placing.Window(_grid(CORNER), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0, t0=1.5)
  w.add(_seen(CORNER, (-0.30, 0.20)))
  w.placed(np.array([0.1, -0.05]), [])
  state, arrays = w.kept_state()
  back = placing.Window.from_kept(w.grid, state, arrays)
  a, b = w.fit(2.0), back.fit(2.0)
  assert np.array_equal(a.offset, b.offset) and a.score == b.score
  assert back.kept_state()[0] == w.kept_state()[0] and back.t0 == 1.5


def test_the_get_up_is_typical_only_as_it_was_measured():
  assert placing.typical(2.2, -100.0, -150.0)
  assert not placing.typical(placing.TYPICAL_S + 0.1, -100.0, -150.0)   # a struggle
  assert not placing.typical(2.2, -150.0, -150.0)                       # turned further
  assert not placing.typical(2.2, -100.0, -90.0)                        # fell to its right
  assert placing.typical(2.2, -100.0, -178.0)                           # straight back...
  assert placing.typical(2.2, -100.0, 170.0)                            # ...read across the wrap
  assert not placing.typical(2.2, -100.0, 160.0)                        # back and to its left
  assert not placing.typical(2.2, -100.0, None)                         # no lean read
  # ...the move: behind and to the left of the heading it fell at
  dx, dy = placing.getup_move(math.pi / 2)
  assert math.isclose(dx, -placing.GETUP_M[1]) and math.isclose(dy, placing.GETUP_M[0])


def test_a_tight_peak_on_too_little_wall_fixes_nothing():
  """Two metres of wall seen and the rest of the points on open ground: the
  peak is tight across the wall, and more than `MIN_SHARE` of its points lie on
  it, but under `MIN_ON_WALLS` of them."""
  wall = [((4.0, 7.0), (6.2, 7.0))]
  w = placing.Window(_grid(wall), (5.0, 5.0), placing.TYPICAL_HALF_M, 0.0)
  ground = np.stack(np.meshgrid(np.arange(2.0, 8.0, 0.05), np.arange(2.0, 4.0, 0.05)), axis=-1).reshape(-1, 2)
  w.add(np.concatenate([_seen(wall, (0.0, 0.1)), ground[:115]]))
  fit = w.fit(1.0)
  assert fit.score * fit.n < placing.MIN_ON_WALLS and fit.score > placing.MIN_SHARE, (fit.n, fit.score)
  assert not any(f for *_, f in fit.ways), fit.ways


# ---- the mission's window (`HumanoidMission._open_placing`, `_placing_step`,
# `_fold_map`), one camera body on a bare floor, its map made up

import mujoco  # noqa: E402
import pytest  # noqa: E402

from pluggybot.body import KeepClear, body_for  # noqa: E402
from pluggybot.humanoid import model as hm  # noqa: E402
from pluggybot.navigator import STAGNATION_S, Navigator  # noqa: E402

from test_failure_words import _Drive, _drive  # noqa: E402 -- tests/ is on sys.path


@pytest.fixture(scope="module")
def cams():
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="placing", sensors="cameras")


@pytest.fixture
def mi(cams):
  """Its mission on a blank map, no window, put back after."""
  m = cams.mission
  saved = (m.grid.grid.copy(), m.pose, m.placing, m._fallen_at, list(m.placing_log), m.low.copy(),
           m._placing_low)
  m.grid.grid[...] = 0.0
  m.placing, m._fallen_at, m._placing_low = None, None, None
  yield m
  m.grid.grid[...] = saved[0]
  m._set_pose(*saved[1])
  m.placing, m._fallen_at, m.placing_log[:] = saved[2], saved[3], saved[4]
  m.low[...], m._placing_low = saved[5], saved[6]


def _corner_round(m, d=2.0):
  """A corner `d` m ahead and left of the belief, in its map: its walls."""
  x, y, _ = m.pose
  walls = [((x + d - 4.5, y + d), (x + d, y + d)), ((x + d, y + d - 4.5), (x + d, y + d))]
  for (x0, y0), (x1, y1) in walls:
    for u in np.linspace(0.0, 1.0, 300):
      ix, iy = m.grid.world_to_cell(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
      m.grid.grid[iy, ix] = 3.0
  return walls


def _cell_middle(m, cell):
  """The world (x, y) of a grid cell's middle, `cell` as (iy, ix)."""
  g = m.grid
  return g.x_min + (cell[1] + 0.5) * g.resolution, g.y_min + (cell[0] + 0.5) * g.resolution


def _frame_of(walls, truth, z=0.4, floor=True, pitch_deg=0.0):
  """The walls as a frame from `truth` (x, y, heading): points in its level
  frame at height `z`, with the floor ahead of it (0.6-4 m, its own z 0) or
  not, the whole levelled `pitch_deg` off (its far floor raised)."""
  tx, ty, th = truth
  pts = _seen(walls, (0.0, 0.0)) - (tx, ty)
  c, s = math.cos(-th), math.sin(-th)
  out = np.stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1],
                  np.full(len(pts), z)], axis=1)
  if floor:
    fx, fy = np.meshgrid(np.arange(0.6, 4.0, 0.1), np.arange(-1.5, 1.51, 0.1))
    out = np.concatenate([out, np.stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)], axis=1)])
  a = math.radians(pitch_deg)
  return np.stack([out[:, 0] * math.cos(a) - out[:, 2] * math.sin(a), out[:, 1],
                   out[:, 0] * math.sin(a) + out[:, 2] * math.cos(a)], axis=1)


def _off_walls(points, walls):
  """Each point's distance to the nearest of the walls' segments, m."""
  d = np.full(len(points), np.inf)
  for (x0, y0), (x1, y1) in walls:
    a, b = np.array([x0, y0]), np.array([x1, y1])
    u = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0.0, 1.0)
    d = np.minimum(d, np.linalg.norm(points - (a + u[:, None] * (b - a)), axis=1))
  return d


def test_a_wall_point_stands_above_the_frames_own_floor():
  """`placing.above_floor`: levelled 2.5 deg off, the floor 4 m out reads
  0.17 m high -- in the wall band -- and still none of it is a wall; the
  walls' heights are measured from the floor the frame holds; and a frame
  holding too little floor gives none."""
  walls = [((2.0, -1.0), (2.0, 1.0))]
  frame = _frame_of(walls, (0.0, 0.0, 0.0), pitch_deg=2.5)
  level_band = (frame[:, 2] >= 0.08) & (frame[:, 2] <= 1.35)
  assert level_band.sum() > len(_seen(walls, (0.0, 0.0))) + 100    # the premise: floor in the band
  got = placing.above_floor(frame, 0.08, 1.35)
  assert len(got) == len(_seen(walls, (0.0, 0.0)))
  assert np.allclose(got[:, 0], 2.0 * math.cos(math.radians(2.5)) - 0.4 * math.sin(math.radians(2.5)))
  assert np.allclose(got[:, 2], 0.4, atol=0.01)
  assert not len(placing.above_floor(_frame_of(walls, (0.0, 0.0, 0.0), floor=False), 0.08, 1.35))
  assert not len(placing.above_floor(np.zeros((0, 3)), 0.08, 1.35))
  # ...a low box (1 m square, 0.12 m high, 3-4 m out) tilts a plane fitted
  # once 1.4 deg and reads as floor; fitted again near the first, all of it
  # stands in the band
  bx, by = np.meshgrid(np.arange(3.0, 4.0, 0.05), np.arange(0.5, 1.5, 0.05))
  box = np.stack([bx.ravel(), by.ravel(), np.full(bx.size, 0.12)], axis=1)
  got = placing.above_floor(np.concatenate([_frame_of(walls, (0.0, 0.0, 0.0)), box]), 0.08, 1.35)
  assert (got[:, 0] >= 3.0).sum() == len(box)


def test_nothing_is_laid_while_a_window_is_open(mi):
  walls = _corner_round(mi)
  frame = _frame_of(walls, mi.pose)
  mi.grid.grid[...] = 0.0
  mi.placing = placing.Window(mi.grid, mi.pose[:2], placing.TYPICAL_HALF_M, 0.0)
  mi._fold_map(frame)
  assert not mi.grid.grid.any()
  mi.placing = None
  mi._fold_map(frame)
  assert (mi.grid.grid > 0).any()


def test_the_layer_laid_in_a_window_is_put_back_as_the_fall_left_it(mi, monkeypatch):
  """The planner's layer, which the front stop reads, is laid while a window
  is open, and put back as the fall left it as the window closes (C73,
  c73-headfall head draw 0 lane: laid at the belief the get-up moved, a
  line 0.30 m off the study's wall and the wall laid again after the fit
  walled the robot in, its nearest start past the halo escape, and the
  charge and the search gave up); the next frame lays it again."""
  from pluggybot.perception.depth import DepthFrame
  walls = _corner_round(mi, d=1.2)
  monkeypatch.setattr(mi, "low", np.zeros_like(mi.low))
  monkeypatch.setattr(mi, "wall_walk", mi.wall_walk.copy())
  frame = DepthFrame(z=np.zeros((1, 1)), points=_frame_of(walls, mi.pose), self_fraction=0.0,
                     peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  for name in ("_place_step", "_camera_over"):
    monkeypatch.setattr(mi, name, lambda *a: None)
  monkeypatch.setattr(mi, "_walls_turn", lambda pts: None)
  monkeypatch.setattr(mi, "_placing_step", lambda pts: None)   # ...the window stays open
  for memory in (mi.knee, mi.swing):
    monkeypatch.setattr(memory, "fold", lambda *a, **kw: None)
  left = (slice(0, 3), slice(0, 3))
  mi.low[left] = 3.0                                           # ...what the fall left
  th = mi.pose[2]
  mi._fallen_at = (float(mi.data.time) - 2.2, th + math.radians(100.0), -150.0)
  mi._open_placing()
  assert mi.placing is not None
  mi.grid.grid[...] = 0.0                                      # ...the walls the window fitted to
  plan = mi._planning_grid().copy()
  mi._frame_t, mi._frame_used_t, mi._frame_level = float(mi.data.time), -1.0, True
  for _ in range(3):                                           # ...past LOW_OCC: an obstacle
    mi._layer_step()
    mi._frame_t += 0.1
  laid = mi.low.copy()
  new = laid > 2.5
  new[left] = False
  assert new.sum() > 9 and (laid < 0).any(), "the front stop's layer is laid in the window"
  assert not mi.grid.grid.any(), "the map is not"
  # ...and the planner plans over the layer as the fall left it
  hit = np.argwhere(new)[0]
  assert np.array_equal(mi._planning_grid(), plan) and plan[tuple(hit)] < 2.5
  assert mi._planning_at(*_cell_middle(mi, hit)) == plan[tuple(hit)]
  # ...and so does a doubting plan (C73's review): an old wall under what
  # the window laid is still evidence, one under the fall's layer never
  old_at = (tuple(hit), (1, 1))
  for c in old_at:
    mi.grid.grid[c], mi.wall_walk[c] = 3.0, mi.walked_m - 10.0
  old = mi._old_walls()
  assert old[tuple(hit)] and not old[1, 1]
  for c in old_at:
    mi.grid.grid[c] = 0.0
  mi._close_placing("placed")
  want = np.zeros_like(mi.low)
  want[left] = 3.0
  assert np.array_equal(mi.low, want)
  for _ in range(3):
    mi._layer_step()
    mi._frame_t += 0.1
  again = mi.low != 0
  again[left] = False
  assert again.any() and (mi.grid.grid > 0).any(), "laid again from the next frames, the map too"


@pytest.mark.parametrize("window", [True, False])
def test_a_wall_in_view_stops_the_walk_however_far_it_went_in_a_window(mi, monkeypatch, window):
  """In a window a robot walked into a wall its map held at 0.4 m/s and
  pressed on it, no front stop: no frame stamps a wall as hit there
  (`_fold_map`), so past `FRESH_M` of walk the one in full view is old,
  which the stop leaves out, and the layer was kept off it too. With none
  open the map's own wall stops it and the layer stays off it. No plan reads
  what the window lays, and it goes at the close."""
  from pluggybot.humanoid.mission import FRESH_M, LOW_OCC
  from pluggybot.perception.depth import DepthFrame
  x, y, th = mi.pose
  c, s = math.cos(th), math.sin(th)
  at = lambda ahead, left: (x + ahead * c - left * s, y + ahead * s + left * c)  # noqa: E731
  walls = [(at(0.35, -2.0), at(0.35, 2.0))]                    # ...inside the stop's 0.40 m
  monkeypatch.setattr(mi, "low", np.zeros_like(mi.low))
  monkeypatch.setattr(mi, "wall_walk", np.full_like(mi.wall_walk, -np.inf))
  monkeypatch.setattr(mi, "walked_m", 10.0)
  monkeypatch.setattr(mi, "_walk_pose", None)
  monkeypatch.setattr(mi, "_walk_from", None)
  for u in np.linspace(0.0, 1.0, 400):                         # ...the wall, hit just before the fall
    ix, iy = mi.grid.world_to_cell(*(np.array(walls[0][0]) + u * np.subtract(walls[0][1], walls[0][0])))
    mi.grid.grid[iy, ix], mi.wall_walk[iy, ix] = 3.0, 10.0
  wall = mi.grid.grid > 2.5
  monkeypatch.setattr(mi, "maps", lambda: True)
  if window:
    mi.placing = placing.Window(mi.grid, (x, y), placing.WIDE_HALF_M, mi.walked_m)
    mi._placing_low = mi.low.copy()
  seen = _frame_of(walls, mi.pose, floor=False)
  frame = DepthFrame(z=np.zeros((1, 1)), points=seen, self_fraction=0.0,
                     peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
  plan = mi._planning_grid() > 2.5
  assert mi._camera_blocked(frame)
  for k in range(4):                                           # ...the wall in every frame of the walk
    mi._frame_used_t = 100.0 + k
    mi._fold_low(seen)
    mi._fold_map(seen)
    mi.walked_m += FRESH_M / 3
  aged = mi.walked_m - mi.wall_walk[wall].max() > FRESH_M
  assert aged == window, "the premise: only in a window does a wall in full view grow old"
  assert mi._camera_blocked(frame)
  assert (mi.low[wall] > LOW_OCC).any() == window, "with none open the layer is kept off the map's walls"
  if window:
    assert np.array_equal(mi._planning_grid() > 2.5, plan)
    mi._close_placing("bound")
    assert not mi.low.any()


def test_a_fit_that_leaves_the_window_open_leaves_no_wall_where_the_belief_was(mi, monkeypatch):
  """One long wall fixes the distance to it alone. Left where the belief was,
  the wall the window had laid stood a second time inside itself, beside the
  way, where no floor point clears it: 27 stops, and the robot leaning on the
  real one."""
  from pluggybot.humanoid.mission import LOW_OCC
  x, y, th = mi.pose
  c, s = math.cos(th), math.sin(th)
  at = lambda ahead, left: (x + ahead * c - left * s, y + ahead * s + left * c)  # noqa: E731
  for name in ("low", "wall_walk"):
    monkeypatch.setattr(mi, name, np.zeros_like(getattr(mi, name)))
  monkeypatch.setattr(mi, "_walk_pose", None)
  has, sees = (at(0.82, -4.5), at(0.82, 4.5)), (at(0.67, -4.5), at(0.67, 4.5))
  for u in np.linspace(0.0, 1.0, 900):
    ix, iy = mi.grid.world_to_cell(*(np.array(has[0]) + u * np.subtract(has[1], has[0])))
    mi.grid.grid[iy, ix] = 3.0
  mi.placing = placing.Window(mi.grid, (x, y), placing.WIDE_HALF_M, mi.walked_m)
  mi._placing_low = mi.low.copy()
  mi._placing_low[2, 2] = -1.0                                 # ...as the fall left it: floor
  frame = _frame_of([sees], mi.pose)
  for _ in range(4):
    mi._fold_low(frame)
  assert (mi.low > LOW_OCC).sum() > 20                         # ...laid where the belief had it
  mi._frame_t = float(mi.data.time)
  mi._placing_step(frame)
  assert mi.placing is not None and len(mi.placing.fixed) == 1  # ...one way fixed, the window open
  g = mi.grid
  iy, ix = np.nonzero(mi.low > LOW_OCC)
  ahead = c * (g.x_min + (ix + 0.5) * g.resolution - x) + s * (g.y_min + (iy + 0.5) * g.resolution - y)
  assert not len(ahead) or np.abs(ahead - 0.82).max() < 0.10
  assert mi.low[2, 2] == -1.0


def test_a_typical_get_up_moves_the_belief_by_its_move_and_opens_the_narrow_window(mi):
  _corner_round(mi)
  x, y, th = mi.pose
  t = float(mi.data.time)
  fell_heading = th + math.radians(100.0)
  mi._fallen_at = (t - 2.2, fell_heading, -150.0)
  mi._open_placing()
  dx, dy = placing.getup_move(fell_heading)
  assert np.allclose(mi.pose[:2], (x + dx, y + dy)) and mi.pose[2] == th
  assert mi.placing.half_m == placing.TYPICAL_HALF_M
  assert np.allclose(mi.placing.centre, (x + dx, y + dy))
  assert mi.placing_log[-1]["kind"] == "open" and mi.placing_log[-1]["typical"]


def test_any_other_get_up_leaves_the_belief_and_opens_the_wide_window_round_it(mi, monkeypatch):
  """Never round the back fall's move: a front fall's body lay 1.2 m from it
  (C71's door:front90, a wall aliased 1.8 m behind fixed)."""
  _corner_round(mi)
  monkeypatch.setattr(mi.data, "time", 90.0)
  x, y, th = mi.pose
  t = float(mi.data.time)
  fell_heading = th + math.radians(100.0)
  mi._fallen_at = (t - 6.0, fell_heading, -150.0)      # a struggle: 6 s
  mi._open_placing()
  assert mi.pose == (x, y, th)
  assert mi.placing.half_m == placing.WIDE_HALF_M
  assert np.allclose(mi.placing.centre, (x, y)) and np.allclose(mi.placing.field_at, (x, y))
  assert mi.placing.t0 == t, "young from here (`Window.young`)"


def test_a_get_up_over_a_map_with_too_little_wall_opens_no_window(mi):
  """The map blank round it (a station's fix dropped it, say): the get-up's
  move still, but no window, and its frames laid in as before."""
  x, y, th = mi.pose
  t = float(mi.data.time)
  fell_heading = th + math.radians(100.0)
  mi._fallen_at = (t - 2.2, fell_heading, -150.0)
  mi._open_placing()
  dx, dy = placing.getup_move(fell_heading)
  assert np.allclose(mi.pose[:2], (x + dx, y + dy))
  assert mi.placing is None and mi.placing_log[-1]["kind"] == "open" and mi.placing_log[-1]["walls"] == 0


def test_a_second_fall_closes_the_window_open_and_opens_another(mi):
  _corner_round(mi)
  t = float(mi.data.time)
  mi.placing = placing.Window(mi.grid, mi.pose[:2], placing.TYPICAL_HALF_M, mi.walked_m)
  first = mi.placing
  mi._placing_low = mi.low.copy()
  mi.low[2, 2] = 3.0                                           # ...laid in the first window
  mi._fallen_at = (t - 6.0, mi.pose[2], -150.0)
  mi._open_placing()
  assert [e["kind"] for e in mi.placing_log[-2:]] == ["close", "open"]
  assert mi.placing_log[-2]["why"] == "fell" and mi.placing is not first
  # ...the first closed before the layer is copied for the second: copied
  # first, what it laid was the layer as the fall left it, for good
  assert not mi.low[2, 2] and not mi._placing_low[2, 2]


def test_a_walls_turn_while_the_window_is_open_turns_its_points(mi, monkeypatch):
  """`_walls_turn`: the heading turned by the walls, and the points the old
  heading placed turned with it, about the belief."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import mission as hmission
  x, y, th = mi.pose
  mi.placing = placing.Window(mi.grid, (x - 1.0, y), placing.TYPICAL_HALF_M, 0.0)   # opened 1 m back
  mi.placing.points = np.array([[x + 2.0, y]])
  monkeypatch.setattr(mi, "walls", NS(held=lambda bias: None, unit_bias=None,
                                      see=lambda *a, **kw: NS(turn=0.02, gate=0.0, length=1.0)))
  monkeypatch.setattr(hmission.walls, "faces", lambda *a, **kw: None)
  mi._walls_turn(np.zeros((0, 3)))
  assert math.isclose(mi.pose[2], th + 0.02, abs_tol=1e-9)
  assert np.allclose(mi.placing.points, [[x + 2.0 * math.cos(0.02), y + 2.0 * math.sin(0.02)]])


def test_a_frame_of_a_corner_places_the_belief_and_its_second_look_closes_the_window(mi, monkeypatch):
  """The belief 0.20 m west and 0.15 m north of where the frame was taken:
  the level frame the layer takes (`_layer_step`) is fitted -- one fit
  fixes both ways, a `relocated` event, the belief within a cell of the
  truth. ⚠ And the window stays open: `AGAIN_M` of walk on, the same corner
  read again closes it as placed."""
  from pluggybot.perception.depth import DepthFrame
  walls = _corner_round(mi)
  x, y, th = mi.pose
  truth = (x + 0.20, y - 0.15, th)
  mi.placing = placing.Window(mi.grid, (x, y), placing.TYPICAL_HALF_M, mi.walked_m)
  n0 = len(mi.belief_events)
  frame = DepthFrame(z=np.zeros((1, 1)), points=_frame_of(walls, truth), self_fraction=0.0,
                     peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  monkeypatch.setattr(mi, "_place_step", lambda: None)
  monkeypatch.setattr(mi, "_walls_turn", lambda pts: None)
  mi._frame_t, mi._frame_used_t, mi._frame_level = float(mi.data.time), -1.0, True
  mapped = mi.grid.grid.copy()
  mi._layer_step()
  assert [e["why"] for e in list(mi.belief_events)[n0:]] == ["relocated"]
  assert math.hypot(mi.pose[0] - truth[0], mi.pose[1] - truth[1]) <= 0.051
  assert mi.placing is not None and len(mi.placing.fixed) == 2
  mi._frame_t += placing.FIT_EVERY_S
  mi._layer_step()
  assert np.array_equal(mi.grid.grid, mapped), "both ways fixed, and nothing laid till the second look"
  monkeypatch.setattr(mi, "walked_m", mi.placing.walked0 + placing.AGAIN_M + 0.01)
  mi._frame_t += placing.FIT_EVERY_S
  mi._layer_step()
  assert mi.placing is None and mi.placing_log[-1] == {**mi.placing_log[-1], "kind": "close",
                                                        "why": "placed"}
  assert math.hypot(mi.pose[0] - truth[0], mi.pose[1] - truth[1]) <= 0.051


@pytest.mark.parametrize("again", [False, True], ids=["a first fit", "the second look"])
def test_a_wall_under_a_tenth_of_its_points_moves_no_belief(mi, again):
  """A window that stood and walked, over a map that holds one short wall, an
  end of it turned (100 cells, twice `MIN_ON_WALLS`): 800 points, and 100 of
  them a thing of that shape 1.4 m off that wall. ⚠ By the count alone, a tight
  peak on a hundred points, a belief that was right went the 1.4 m; a hundred
  of 370 still move it."""
  x, y, th = mi.pose
  cx, cy = mi.grid.world_to_cell(x, y)
  short = [(i, j) for i in range(25) for j in (0, 1)] + [(i, -j) for i in (0, 1) for j in range(1, 26)]
  for i, j in short:
    mi.grid.grid[cy + 60 + j, cx + i] = 3.0
  thing = np.array([_cell_middle(mi, (cy + 60 + j, cx + i - 28)) for i, j in short])
  ground = np.array([_cell_middle(mi, (cy - 40 - j, cx + i)) for i in range(35) for j in range(20)])
  for others, goes in ((700, 0.0), (320, 0.0), (270, 1.4)):
    mi._set_pose(x, y, th)
    mi.placing = placing.Window(mi.grid, (x, y), placing.WIDE_HALF_M, mi.walked_m)
    mi.placing.add(np.concatenate([thing, ground[:others]]))
    assert mi._placing_look(1.0, again=again) == bool(goes)
    fit = mi.placing_log[-1]
    assert fit["n"] == 100 + others and fit["n"] * fit["score"] > 1.9 * placing.MIN_ON_WALLS
    assert fit["offset"] == pytest.approx([1.4, 0.0], abs=0.051), "found, to a cell"
    assert (mi.pose[0] - x, mi.pose[1] - y) == pytest.approx((goes, 0.0), abs=0.051 if goes else 1e-9)


def test_a_narrow_windows_fit_on_its_edge_widens_it_and_the_next_places(mi):
  """`_placing_step`: the belief 0.6 m off the frame's truth in a typical
  window: the first fit widens it, fixing nothing; a second later the wide
  fit places the belief."""
  walls = _corner_round(mi)
  x, y, th = mi.pose
  truth = (x + 0.6, y - 0.1, th)
  mi.placing = placing.Window(mi.grid, (x, y), placing.TYPICAL_HALF_M, mi.walked_m)
  frame = _frame_of(walls, truth)
  mi._frame_t = float(mi.data.time)
  mi._placing_step(frame)
  assert mi.placing.half_m == placing.WIDE_HALF_M and mi.pose[:2] == (x, y)
  assert mi.placing_log[-1]["widened"] and mi.placing_log[-1]["edge"]
  mi._frame_t += placing.FIT_EVERY_S
  mi._placing_step(frame)
  assert len(mi.placing.fixed) == 2 and math.hypot(mi.pose[0] - truth[0], mi.pose[1] - truth[1]) <= 0.051


def test_a_frame_levelled_off_gives_the_window_its_walls_and_none_of_its_floor(mi):
  """`_placing_step` as a get-up's attitude is 2.5 deg off, its far floor in
  the wall band (C71, lane, draw 2: a typical get-up's first frames were
  wall points every one, and the fit on them moved the belief 0.25 m the
  wrong way): the window gathers the walls alone; from a frame holding no
  floor, nothing."""
  walls = _corner_round(mi)
  win = placing.Window(mi.grid, mi.pose[:2], placing.TYPICAL_HALF_M, mi.walked_m)
  mi.placing, mi._frame_t = win, float(mi.data.time)
  mi._placing_step(_frame_of(walls, mi.pose, pitch_deg=2.5))
  assert len(win.points) >= 150 and _off_walls(win.points, walls).max() <= 0.05
  win = placing.Window(mi.grid, mi.pose[:2], placing.TYPICAL_HALF_M, mi.walked_m)
  mi.placing = win
  mi._placing_step(_frame_of(walls, mi.pose, floor=False))
  assert not len(win.points)


def test_a_fit_far_from_where_the_window_opened_moves_the_belief_to_the_truth(mi):
  """`_placing_step` 5 m from where the window opened, the heading gone 1.5
  deg off about that place since (a turn on the fit's 0.5 deg lattice) and
  the belief a lattice offset off besides: the fit's turns are tried about
  the belief as it stands, so its offset alone puts the belief within 1 cm
  of the truth -- tried about the centre, it swung 13 cm."""
  g = mi.grid
  x, y, _ = mi.pose
  belief = np.array([x, y])
  truth = belief + (-0.10, 0.20)
  centre = belief - (5.0, 0.0)
  # ...the corner's walls on cell middles, 1 m east and 2.5 m north of the truth
  wx, wy = (g.x_min + (math.floor((v - lo) / g.resolution) + 0.5) * g.resolution
            for v, lo in ((truth[0] + 1.0, g.x_min), (truth[1] + 2.5, g.y_min)))
  walls = [((wx - 4.0, wy), (wx, wy)), ((wx, wy - 4.0), (wx, wy))]
  for (x0, y0), (x1, y1) in walls:
    for u in np.linspace(0.0, 1.0, 400):
      ix, iy = g.world_to_cell(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
      g.grid[iy, ix] = 3.0
  a = math.radians(-1.5)
  rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
  off = belief - centre - rot @ (truth - centre)
  seen = (_seen(walls, (0.0, 0.0)) - centre) @ rot.T + centre + off
  mi.placing = placing.Window(g, centre, placing.WIDE_HALF_M, mi.walked_m)
  mi.placing.add(seen)
  mi._frame_t = float(mi.data.time)
  mi._placing_step(np.zeros((0, 3)))
  assert len(mi.placing.fixed) == 2, mi.placing_log[-1]
  assert math.hypot(mi.pose[0] - truth[0], mi.pose[1] - truth[1]) <= 0.01, (mi.pose, truth)
  # ...and so are the second look's, which moves it no further
  mi.placing.walked0 = mi.walked_m - placing.AGAIN_M - 0.01
  mi._frame_t += placing.FIT_EVERY_S
  mi._placing_step(np.zeros((0, 3)))
  assert mi.placing_log[-1]["why"] == "placed", mi.placing_log[-2:]
  assert math.hypot(mi.pose[0] - truth[0], mi.pose[1] - truth[1]) <= 0.01, (mi.pose, truth)


def test_the_window_ends_at_its_bound_and_a_lost_map_ends_it(mi):
  mi.placing = placing.Window(mi.grid, mi.pose[:2], placing.TYPICAL_HALF_M, mi.walked_m - placing.BOUND_M)
  mi._frame_t = float(mi.data.time)
  mi._placing_step(np.zeros((0, 3)))
  assert mi.placing is None and mi.placing_log[-1]["why"] == "bound"
  mi.placing = placing.Window(mi.grid, mi.pose[:2], placing.TYPICAL_HALF_M, mi.walked_m)
  mi.forget_map()
  assert mi.placing is None and mi.placing_log[-1]["why"] == "forgotten"


@pytest.fixture
def searched(mi, monkeypatch):
  """A room's three walls in its map (`room`), the belief where the body
  stands; `moved`, a long thing that stands 0.5 m before the east one and is
  in no map, with a little clutter: fitted, that wall. And `begin(east,
  half_m)`, the belief put `east` m off and a window opened round it, as it is
  at first; `look(walls, walked, after)`, `after` s and `walked` m later a frame
  of those, taken from where the body stands; `off()`, how far the belief is
  off it."""
  from types import SimpleNamespace as NS
  x, y, th = at = mi.pose
  east, north, west = (((x + 2.0, y - 3.0), (x + 2.0, y + 3.0)), ((x - 3.0, y + 3.0), (x + 2.0, y + 3.0)),
                       ((x - 3.0, y - 3.0), (x - 3.0, y + 3.0)))
  room = [east, north, west]
  for (x0, y0), (x1, y1) in room:
    for u in np.linspace(0.0, 1.0, 600):
      ix, iy = mi.grid.world_to_cell(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
      mi.grid.grid[iy, ix] = 3.0
  clutter = [((x - 1.2, y + v), (x - 0.2, y + v)) for v in (-0.5, 0.5)]
  me = NS(mi=mi, room=room, east=[east], clutter=clutter, moved=[((x + 1.5, y - 3.0), (x + 1.5, y + 3.0)), *clutter],
          off=lambda: (mi.pose[0] - x, mi.pose[1] - y))

  def begin(east=0.0, half_m=placing.WIDE_HALF_M):
    mi._set_pose(x + east, y, th)
    mi.placing_log.clear()
    for name, value in (("walked_m", 20.0), ("_walk_from", mi.pose), ("_walk_pose", mi.pose)):
      monkeypatch.setattr(mi, name, value)
    mi.placing = placing.Window(mi.grid, mi.pose[:2], half_m, mi.walked_m)
    mi._placing_low, me.t = mi.low.copy(), float(mi.data.time)

  def look(walls, walked=0.0, after=1.0):
    me.t += after
    mi.walked_m += walked
    mi._frame_t = me.t
    mi._placing_step(_frame_of(walls, at) if walls else np.zeros((0, 3)))
    mi._count_walk()                           # ...as the frame's fold after it does
  me.begin, me.look = begin, look
  begin()
  return me


def test_no_time_ends_a_window_and_ten_metres_of_walk_do(searched, monkeypatch):
  """⚠ A served robot up from a fall stands till its mind has answered, 307 to
  672 s for the 8 that lived on, one wall before it and one way fixed: at 60 s
  the clock closed each window there, for good."""
  from pluggybot.humanoid import mission as hmission
  mi = searched.mi
  monkeypatch.setattr(hmission, "PLACING_LOG_MOST", 5)
  for _ in range(7):
    searched.look([*searched.east, *searched.clutter], after=100.0)
  assert mi.placing is not None and len(mi.placing.fixed) == 1
  assert [e["t"] for e in mi.placing_log] == pytest.approx([searched.t - 100.0 * k for k in range(4, -1, -1)], abs=0.01), \
      "an instrument's list keeps the last"
  searched.look([*searched.east, *searched.clutter], walked=placing.BOUND_M - 0.1)
  assert mi.placing is not None
  searched.look([*searched.east, *searched.clutter], walked=0.11)
  assert mi.placing is None and mi.placing_log[-1]["why"] == "bound"


@pytest.mark.parametrize("east, half_m", [(0.0, placing.WIDE_HALF_M), (0.3, placing.TYPICAL_HALF_M)], ids=["wide", "narrow"])
def test_a_way_fixed_on_the_wrong_wall_is_put_right_by_the_second_look(searched, east, half_m):
  """The first thing it sees fixes one way half a metre off, and a way fixed is
  not judged again: the room itself, seen 2 m on, settles the other way alone.
  ⚠ Both fixed so end nothing; 4 m on, all it saw is fitted from where the
  window opened, and the belief comes back. ⚠ From there, never from where the
  wrong wall has the belief: in the narrow one the truth lies past its reach."""
  mi = searched.mi
  searched.begin(east, half_m)
  searched.look(searched.moved)
  assert searched.off() == pytest.approx((0.5, 0.0), abs=0.051) and len(mi.placing.fixed) == 1
  searched.look(searched.room, walked=2.0)
  assert searched.off() == pytest.approx((0.5, 0.0), abs=0.051)
  assert mi.placing is not None and len(mi.placing.fixed) == 2
  fits = len(mi.placing_log)
  searched.look(searched.room, walked=placing.AGAIN_M - 2.1)
  assert mi.placing is not None and len(mi.placing_log) == fits, "nothing is left to fit till then"
  searched.look(searched.room, walked=0.11)
  assert searched.off() == pytest.approx((0.0, 0.0), abs=0.051)
  assert mi.placing is None and [mi.placing_log[-1][k] for k in ("why", "fixed")] == ["placed", 2]


@pytest.mark.parametrize("folded", [True, False], ids=["a frame folded before it", "its first frame"])
def test_neither_the_fall_nor_a_fix_is_a_metre_of_the_windows_walk(mi, monkeypatch, folded):
  """A typical fall turns the body 100 deg and its get-up moves it 0.7 m, 2 m as
  a frame's fold counts a walk, and a fix moves the belief 0.3 m, here back the
  way the get-up had moved it: so counted, the second look came 2 m early, at
  half of what it is to have seen."""
  walls = _corner_round(mi)
  x, y, th = mi.pose
  fell = (x, y, th + math.radians(100.0))
  for name, value in (("walked_m", 5.0), ("_walk_from", fell), ("_walk_pose", fell)):
    monkeypatch.setattr(mi, name, value)
  mi._fallen_at = (float(mi.data.time) - 2.2, fell[2], -150.0)
  mi._open_placing()
  win, at = mi.placing, np.array(mi.pose[:2])
  moved = at - (x, y)
  truth = at - 0.3 * moved / np.hypot(*moved)
  frame = _frame_of(walls, (*truth, th))
  if folded:
    mi._fold_map(frame)
    assert mi.walked_m > 6.5 and abs(mi.walked_m - win.walked0) < 0.02
  mi._frame_t = float(mi.data.time)
  mi._placing_step(frame)
  mi._fold_map(frame)
  assert len(win.fixed) == 2 and math.dist(mi.pose[:2], truth) <= 0.051, "the premise: the fix"
  assert mi.walked_m > 6.5 and abs(mi.walked_m - win.walked0) < 0.02
  mi.odo.x += 1.0                                              # ...and one its legs walk is
  mi._fold_map(frame)
  assert mi.walked_m - win.walked0 == pytest.approx(1.0, abs=0.02)


def test_the_second_look_settles_both_ways_at_once_or_moves_nothing(searched):
  """One wall in view fixes the way to it, and would move the belief alone:
  not taken, for a wrong wall fixes one way as well as the right one does. The
  window goes on to its bound, and ends as it stands."""
  mi = searched.mi
  mi._set_pose(mi.pose[0] + 0.5, *mi.pose[1:])
  mi._walk_from = mi._walk_pose = mi.pose
  mi.placing.placed(np.array([0.5, 0.0]), [np.array([1.0, 0.0])])
  for walked in (5.0, 1.0, 3.9):
    searched.look([*searched.east, *searched.clutter], walked=walked)
    assert searched.off() == pytest.approx((0.5, 0.0), abs=1e-9)
    looks = [e for e in mi.placing_log if e["kind"] == "fit" and e["again"]]
    assert [f for *_, f in looks[-1]["ways"]].count(True) == 1, "the premise: one way alone"
    assert mi.placing is not None and len(mi.placing.fixed) == 1
  searched.look([], walked=0.11)
  assert mi.placing_log[-1]["why"] == "bound" and searched.off() == pytest.approx((0.5, 0.0), abs=1e-9)


@pytest.mark.parametrize("saved_after", [2, 5], ids=["in the stand", "between 4 and 10 m"])
def test_a_search_goes_on_through_a_restart_as_without_one(searched, saved_after):
  """A restart falls into minutes of standing, or past the second look's first
  metres: what it saw, where the window opened, the walk it opened at and what
  its fixes moved ride the save, and every look after it is the same."""
  mi, s = searched.mi, searched
  one = [*s.east, *s.clutter]

  def flown(saved=None):
    s.begin(0.3, placing.TYPICAL_HALF_M)
    out = []
    for k, (walls, walked, after) in enumerate([
        (s.moved, 0.0, 1.0), (s.moved, 0.0, 200.0), (s.moved, 0.0, 200.0), (one, 2.5, 5.0), (one, 3.0, 5.0),
        (one, 0.5, 1.0), (s.room, 2.5, 5.0)], start=1):
      s.look(walls, walked, after)
      out.append((mi.pose, mi.placing is not None, {**mi.placing_log[-1], "t": 0.0}))
      if k == saved:
        assert mi.placing is not None, "the premise: open as it is saved"
        state, arrays = mi.kept_state()
        state, arrays = json.loads(json.dumps(state)), {k: np.array(v) for k, v in arrays.items()}
        mi.placing, mi._placing_low, mi.walked_m = None, None, 0.0
        mi._set_pose(0.0, 0.0, 0.0)
        mi.restore_kept(state, arrays)
    return out
  want = flown()
  assert s.off() == pytest.approx((0.0, 0.0), abs=0.051) and [o for _, o, _ in want] == [True] * 6 + [False]
  assert want[0][0][0] - want[-1][0][0] == pytest.approx(0.5, abs=0.051), "the premise: put right at the last look"
  assert flown(saved_after) == want


def test_a_warp_ends_the_window_and_the_fall_it_read(mi, cams):
  """`HumanoidBody.start_at` (`unclip`'s warp keeps the map): the window's
  points were placed at the belief it was warped from."""
  mi.placing = placing.Window(mi.grid, mi.pose[:2], placing.WIDE_HALF_M, mi.walked_m)
  mi._fallen_at = (1.5, 0.25, -147.5)
  mi._placing_low = mi.low.copy()
  mi.low[2, 2] = 3.0                                           # ...laid in the window
  cams.start_at(*mi.true_pose())
  assert mi.placing is None and mi.placing_log[-1]["why"] == "warped"
  assert mi._fallen_at is None and not mi.low[2, 2]


def test_an_open_window_and_the_fall_it_read_ride_a_restart(mi):
  walls = _corner_round(mi)
  x, y, th = mi.pose
  mi._fallen_at = (1.5, 0.25, -147.5)
  mi.placing = placing.Window(mi.grid, (x + 0.1, y), placing.WIDE_HALF_M, 1.25,
                              fixed=[(1.0, 0.0)], last_fit_t=4.0)
  mi.placing.add(_seen(walls, (0.1, 0.0))[:400])
  mi.placing.placed(np.array([0.30, -0.20]), [])
  was = mi.placing
  fall_left = np.zeros_like(mi.low)
  fall_left[0, 0] = 3.0
  mi._placing_low = fall_left.copy()
  mi.low[...] = fall_left
  mi.low[5, 5] = 4.0                                           # ...a wall in view, laid in the window
  state, arrays = mi.kept_state()
  arrays = {k: np.array(v) for k, v in arrays.items()}         # ...as a file holds them
  mi.low[...] = 0.0
  want = mi.placing.kept_state()
  mi.placing, mi._fallen_at, mi._placing_low = None, None, None
  mi.restore_kept(state, arrays)
  assert mi._fallen_at == (1.5, 0.25, -147.5)
  assert np.array_equal(mi._placing_low, fall_left), "the layer as its fall left it rides too"
  got = mi.placing.kept_state()
  assert got[0] == want[0] and np.array_equal(got[1]["placingPoints"], want[1]["placingPoints"])
  # ...its field laid out where it was, round where it opened, never round
  # where the belief has since moved it
  assert (mi.placing.ix0, mi.placing.iy0) == (was.ix0, was.iy0)
  assert np.array_equal(mi.placing.field, was.field)
  # ...and at its close, the walls it laid for the front stop go as they do
  # without a restart
  assert mi.low[5, 5] == 4.0
  mi._close_placing("placed")
  assert np.array_equal(mi.low, fall_left)


def test_a_station_look_that_agrees_with_the_belief_closes_the_window():
  """`HumanoidBody._fix_at` with the station seen where the belief puts it:
  no fix, and the window has its answer."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid.body import HumanoidBody
  closed = []
  me = NS(_station=NS(yaw=0.0, to_world=lambda lx, ly: (lx, ly)), pose=(1.0, 0.5, 0.0),
          mission=NS(_close_placing=closed.append))
  assert HumanoidBody._fix_at(me, NS(x=0.0, y=0.0, yaw=0.0)) is None
  assert closed == ["station"]


def test_a_fall_with_no_lidar_keeps_what_its_imu_read_as_it_was_counted():
  """`HumanoidMission._fell` under "cameras": when, its heading and its
  lean, for the get-up's move; under the LIDAR, nothing."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid.mission import FloorMemory, HumanoidMission, KneeMemory
  for sensors, want in (("cameras", (12.5, 0.75, -150.0)), ("lidar", None)):
    m = NS(falls=0, legs="stand", knee=KneeMemory(), swing=KneeMemory(), seen_floor=FloorMemory(),
           getup=NS(begin=lambda: None),
           sensors=sensors, data=NS(time=12.5), pose=(1.0, 2.0, 0.75), _lean_toward=lambda: -150.0,
           _fallen_at=None, known_walls=NS(fell=False) if sensors == "cameras" else None)
    HumanoidMission._fell(m)
    assert m._fallen_at == want and m.legs == "getup"


def test_the_lean_is_read_in_the_robots_own_frame_off_its_imu():
  """Back is +-180, its right -90, forward 0; upright, none."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid.mission import HumanoidMission

  def lean(q, tilt=0.5):
    att = NS(q=q, tilt=lambda: tilt)
    return HumanoidMission._lean_toward(NS(stand=NS(trunk=NS(attitude=att)), LEVEL_TILT=0.1))
  h = math.radians(15.0)
  assert abs(abs(lean((math.cos(h), 0.0, -math.sin(h), 0.0))) - 180.0) < 1e-9     # back
  assert math.isclose(lean((math.cos(h), 0.0, math.sin(h), 0.0)), 0.0, abs_tol=1e-9)  # forward
  assert math.isclose(lean((math.cos(h), math.sin(h), 0.0, 0.0)), -90.0)            # its right
  assert lean((1.0, 0.0, 0.0, 0.0), tilt=0.0) is None


# ---- a walk that gets nowhere ends the search --------------------------------------
# A wall the map has not is on no plan while the window is open, so a walk the front stop halted at one
# was led into it again: 7 halts in 10 s and the walk given up, and 25 in 36 s where the way to its goal bent.


class _Halted(_Drive):
  """The drive's own loop under "cameras", its search open, on a stand-in whose legs do what they are
  asked along x: its `route`, and a wall `wall` m on, which its front stop halts it at (or, not `stops`,
  it stands against) and only a plan made once the search is over leads round, if any does (`round_it`)."""
  making_way, _plan_memo = None, "held"
  _backoff_routine = Navigator._backoff_routine
  _round_unseen = lambda self, *_: None  # noqa: E731

  def __init__(self, route, wall=1.0, stops=True, round_it=True, sensors="cameras", **kw):
    super().__init__(self._planned, **kw)
    self.sensors = sensors
    self.route, self.wall, self.stops, self.round_it = route, wall, stops, round_it
    self.placing, self.ended, self.plans = object(), [], []

  def _planned(self, _):
    self.plans.append((self.data.time, self._plan_memo))
    self._plan_memo = "held"
    return list(self.route)

  def _nav_routine(self, v, w):
    self.data.time += 0.1
    self.pose = (min(self.pose[0] + 0.1 * v, self.wall), 0.0, 0.0)
    if self.stops and self.pose[0] == self.wall and self.data.time >= self.backoff_until:
      self.backoff_until = self.data.time + 0.8
    yield v, w

  def _end_search(self):
    self.placing = None
    self.ended.append(self.data.time)
    self.wall = math.inf if self.round_it else self.wall
    return True


STRAIGHT, BENT = [(6.0, 0.0)], [(6.0, 0.0), (6.0, 3.0), (0.0, 3.0)]


@pytest.mark.parametrize("route", [STRAIGHT, BENT], ids=["straight on", "round a bend"])
def test_a_walk_halted_at_a_wall_its_map_has_not_ends_the_search_and_goes_on(route):
  """`STAGNATION_S` after the last half metre gained, and planned again. ⚠ Round a bend too: a halt drops the
  plan, and the straight line read for it was metres gained at every halt."""
  walk = _Halted(route)
  _drive(walk, route[-1], timeout=20.0)
  assert len(walk.ended) == 1 and 2.5 - 1.3 < walk.ended[0] - STAGNATION_S < 2.5 + 0.2, "it met the wall at 2.5 s"
  t, held = next(p for p in walk.plans if p[0] >= walk.ended[0])
  assert t - walk.ended[0] < 1.0 and held is None, "not the plan it held"
  assert walk.pose[0] > 3.0 and walk.last_drive["why"] == "timeout"


@pytest.mark.parametrize("searching", [True, False], ids=["its search open", "none open"])
def test_a_creep_along_the_wall_is_no_metre_gained(searching):
  """Each halt 4 cm further on: a clock every centimetre restarts ran out 20 s late, or never. With no search
  open it is read as it always was."""
  walk = _Halted(STRAIGHT)
  walk.placing, on = walk.placing if searching else None, walk._nav_routine

  def creeps(v, w):
    halted = walk.backoff_until
    yield from on(v, w)
    walk.wall += 0.04 if walk.backoff_until > halted else 0.0
  walk._nav_routine = creeps
  _drive(walk, STRAIGHT[-1], timeout=20.0)
  assert walk.last_drive["why"] == "timeout" and bool(walk.ended) == searching
  assert not searching or walk.ended[0] < 2.5 + STAGNATION_S + 2.0, "12 cm of creep, and never half a metre"


def test_the_clock_runs_afresh_once_the_search_is_over_and_the_next_stall_ends_the_walk():
  """Its last gain made at the wall itself: backed off as the clock runs out, it is no nearer than it was."""
  walk = _Halted(STRAIGHT, wall=1.05, round_it=False)
  _drive(walk, STRAIGHT[-1])
  assert len(walk.ended) == 1 and walk.last_drive["why"] == "stalled"
  assert walk.data.time - walk.ended[0] == pytest.approx(STAGNATION_S, abs=1.0)


@pytest.mark.parametrize("goal, at, kw, why", [
  ((6.0, 0.0), None, {"others": [lambda: KeepClear(1.8, 0.0)]}, "peer"),
  ((6.0, 0.0), None, {"others": [lambda: KeepClear(6.0, 0.0, down=True)]}, "peer"),
  ((6.0, 0.0), (1.2, 0.0), {}, "no_route"),
  ((1.1, 0.0), None, {"stops": False}, ""),
  ((6.0, 0.0), None, {"sensors": "lidar"}, "stalled")],
  ids=["another robot by it", "one lying on its goal", "at its stand-in", "close enough", "a LIDAR's robot"])
def test_a_walk_that_ends_for_another_reason_leaves_its_search_open(goal, at, kw, why):
  """A wait for another robot, whose clock stands, every end but "stalled", and a robot that has no search."""
  walk = _Halted([goal], **kw)
  if at:
    walk._plan = lambda me: setattr(me, "_stand_in", at) or [at]
  _drive(walk, goal, timeout=30.0)
  assert walk.last_drive["why"] == why and not walk.ended and walk.placing is not None


def test_a_hold_for_another_robot_is_no_halt_at_a_wall():
  """Halted for 7 s and then held for a robot that walks by: a walk's clock begins afresh at a hold, as ever."""
  walk = _Halted(BENT)
  walk.peer_sighting = lambda: 0.8 if 9.5 < walk.data.time < 14.0 else None
  _drive(walk, BENT[-1], timeout=30.0)
  assert walk.last_drive["why"] == "timeout" and walk.ended[0] > 14.0 + STAGNATION_S - 1.0


def _falls(walk, up, at=3.0, back=0.0, closes=math.inf):
  """The walk falls `at` s on: the get-up and the hand-over, `up` seconds, are one step of it, `back` m thrown
  back; as it stands its search opens (given back: when), which closes by itself `closes` s later."""
  walk.placing, on, opened = None, walk._nav_routine, []

  def falls(v, w):
    if not opened and walk.data.time >= at:
      walk.data.time += up
      walk.pose, walk.placing = (walk.pose[0] - back, 0.0, 0.0), object()
      opened.append(walk.data.time)
    if opened and walk.data.time >= opened[0] + closes:
      walk.placing = None
    yield from on(v, w)
  walk._nav_routine = falls
  return opened


@pytest.mark.parametrize("up", [8.0, 10.5, 15.0])
def test_a_search_opened_on_the_way_has_the_walks_whole_clock(up):
  """The get-up's seconds had run on it: a search was ended 0.1 s after it had opened, with no look taken. Where
  it gets on, never, fallen twice too; at a wall its map has not, `STAGNATION_S` after it opened."""
  on, at = (_Halted([(18.0, 0.0)], wall=wall) for wall in (math.inf, 1.2))
  _falls(on, up)
  _falls(on, up, at=up + 6.0)
  opened = _falls(at, up)
  for walk in (on, at):
    _drive(walk, (18.0, 0.0), timeout=50.0)
  assert not on.ended and on.last_drive["why"] == "timeout"
  assert at.ended[0] - opened[0] == pytest.approx(STAGNATION_S, abs=0.3)


def test_its_half_metre_is_gained_from_where_it_stood_up():
  """Thrown back by the fall, a slow walk had what it had walked before to gain again besides."""
  walk = _Halted([(12.0, 0.0)], wall=math.inf)
  _falls(walk, 8.0, back=0.45)
  falls = walk._nav_routine
  walk._nav_routine = lambda v, w: falls(v * (0.175 if walk.placing else 1.0), w)
  _drive(walk, (12.0, 0.0), timeout=30.0)
  assert not walk.ended


def test_a_search_that_closes_by_itself_leaves_the_walks_clock_as_it_ran():
  """It stands against the wall, no centimetre gained: its stall comes as if the search had gone on."""
  walk = _Halted([(12.0, 0.0)], wall=1.2, stops=False, round_it=False)
  opened = _falls(walk, 8.0, closes=5.0)
  _drive(walk, (12.0, 0.0), timeout=40.0)
  assert not walk.ended and walk.last_drive["why"] == "stalled"
  assert walk.data.time - opened[0] == pytest.approx(STAGNATION_S, abs=0.3)


@pytest.mark.parametrize("name, value, ends", [
  ("making_way", None, True), ("making_way", "r2_", False), ("_hangs", lambda: True, False), ("placing", None, False)],
  ids=["a walk", "steps aside", "hangs by an arm", "none open"])
def test_a_walks_stall_ends_the_search_and_leaves_what_it_saw_to_the_plan(mi, monkeypatch, name, value, ends):
  """⚠ Not put back as the fall left it, as every other close is: over floor seen often the fence 0.5 m ahead
  takes 8 frames to be a thing again, and flown the robot walked on against it, no plan and no stop holding it."""
  from pluggybot.humanoid.mission import LOW_OCC
  x, y, th = mi.pose
  c, s = math.cos(th), math.sin(th)
  fence = [((x + 0.6 * c + s, y + 0.6 * s - c), (x + 0.6 * c - s, y + 0.6 * s + c))]
  monkeypatch.setattr(mi, "low", np.full_like(mi.low, -4.0))
  mi.placing = placing.Window(mi.grid, (x, y), placing.WIDE_HALF_M, mi.walked_m)
  mi._placing_low = mi.low.copy()
  monkeypatch.setattr(mi, "hung_by", np.array([0.1, 0.0]))
  for _ in range(8):
    mi._fold_low(_frame_of(fence, mi.pose, floor=False))
  held = mi.low > LOW_OCC
  assert held.sum() > 20 and not (mi._planning_grid() > OCC_THRESH).any(), "the premise: seen, and on no plan"
  monkeypatch.setattr(mi, name, value)
  was = mi.placing
  assert mi._end_search() == ends
  assert mi.placing is (None if ends else was)
  if ends:
    assert mi.placing_log[-1]["why"] == "stalled" and mi.hung_by[0] == 0.1, "its place is not put right"
    assert np.array_equal(mi._planning_grid() > OCC_THRESH, held) and mi._placing_low is None
    assert not mi._end_search(), "once a search"


def test_halted_at_a_fence_its_map_has_not_a_robot_up_from_a_fall_goes_round_it(mi, monkeypatch):
  """Its own loop, planner, layer and front stop, with no physics: its legs do what they are asked, and its
  camera sees the fence 0.35 to 3 m ahead (nearer, it looks over it) and the floor beyond."""
  from pluggybot.perception.depth import DepthFrame
  x, y, th = mi.pose
  c, s = math.cos(th), math.sin(th)
  at = lambda ahead, left: (x + ahead * c - left * s, y + ahead * s + left * c)  # noqa: E731
  fence = (at(1.3, -1.0), at(1.3, 0.7))
  for name, value in (("low", np.full_like(mi.low, -4.0)), ("wall_walk", np.full_like(mi.wall_walk, -np.inf)),
                      ("legs", "walk"), ("maps", lambda: True), ("_walls_turn", lambda pts: None),
                      ("_placing_look", lambda *a, **kw: False), ("_place_step", lambda: None),
                      ("_camera_over", lambda t: None), ("backoff_until", 0.0), ("_walk_from", None),
                      ("_walk_pose", None), ("_frame_level", True), ("_plan_memo", None)):
    monkeypatch.setattr(mi, name, value)
  for memory in (mi.knee, mi.swing, mi.seen_floor):
    monkeypatch.setattr(memory, "fold", lambda *a, **kw: None)
  mi.grid.grid[...] = -5.0                                     # ...all of it floor, as far as its map knows
  mi.placing = placing.Window(mi.grid, (x, y), placing.WIDE_HALF_M, mi.walked_m)
  mi._placing_low = mi.low.copy()
  near = []

  def sees():
    pts = _frame_of([fence], mi.pose)
    r = np.hypot(pts[:, 0], pts[:, 1])
    pts = pts[(pts[:, 0] > 0.35) & (r < 3.0) & (np.abs(np.arctan2(pts[:, 1], pts[:, 0])) < 0.75)]
    return DepthFrame(z=np.zeros((1, 1)), points=pts, self_fraction=0.0, peers=np.zeros((0, 3)),
                      peer_geoms=np.zeros(0, dtype=np.int32))

  def booked(command):
    v, _, w = command
    px, py, h = mi.pose
    mi.odo.x, mi.odo.y = px + 0.1 * v * math.cos(h), py + 0.1 * v * math.sin(h)
    mi.odo.offset += 0.1 * w
    mi.data.time += 0.1
    near.append(float(_off_walls(np.array([mi.pose[:2]]), [fence])[0]))
    if len(near) % 2 == 0:                                     # ...its camera's 5 a second
      frame = sees()
      monkeypatch.setattr(mi, "latest_depth", lambda: frame)
      monkeypatch.setattr(mi, "_frame_t", float(mi.data.time))
      mi._look_step()
    return
    yield
  monkeypatch.setattr(mi, "_booked_routine", booked)
  t0 = float(mi.data.time)
  try:
    drive = mi.drive_to_routine(*at(3.0, 0.0), timeout=40.0)
    for _ in drive:
      pass
  finally:
    took, mi.data.time = float(mi.data.time) - t0, t0
  assert mi.last_drive["why"] == "" and [e["why"] for e in mi.placing_log if e["kind"] == "close"] == ["stalled"], took
  assert min(near) > 0.25, "never up against it"
