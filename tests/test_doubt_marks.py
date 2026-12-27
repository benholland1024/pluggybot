"""With no LIDAR, a wall a `doubt` fix forgets stays costly ground (#837
lane B; `HumanoidMission.fix_keeps` `doubt`, `keep_map`, `forgotten`,
`_marked`): the plain plan and the doubting plan price it as an old wall
(`optimistic.doubted_costs`) until the D435 hits it again (law) or sees
floor through it. Each rule pinned by a direct call on one body on a bare
floor, its map made up. docs/SimNotes.md, "A station's fix keeps the
camera robot's map", has the story."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import FIX_KEEPS, KEPT_FLOOR, LOW_OCC
from pluggybot.humanoid.places import GUESS_WALK_S_M, VIEWPOINT_PATIENCE_S
from pluggybot.mapping import optimistic, placing
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH


def _body():
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="doubt", sensors="cameras")


@pytest.fixture(scope="module")
def cams():
  return _body()


@pytest.fixture
def mi(cams, monkeypatch):
  """Its mission at the origin facing +x on a blank map, layer and marks,
  every wall's walk unknown and none gone, `fix_keeps` `doubt`, put back
  after."""
  m = cams.mission
  saved = (m.grid.grid.copy(), m.low.copy(), m.wall_walk.copy(), m.walked_m, m._walk_pose,
           m.forgotten.copy(), m.pose)
  monkeypatch.setattr(m, "fix_keeps", "doubt")
  m._set_pose(0.0, 0.0, 0.0)
  m.grid.grid[...] = 0.0
  m.low[...] = 0.0
  m.wall_walk[...] = -np.inf
  m.forgotten[...] = False
  m.walked_m, m._walk_pose = 0.0, None
  yield m
  (m.grid.grid[...], m.low[...], m.wall_walk[...], m.walked_m, m._walk_pose, m.forgotten[...],
   pose) = saved
  m._set_pose(*pose)
  m.placing, m._placing_low = None, None


def _fan(lo: float, hi: float, z: float = 0.0, deg: float = 10.0, step: float = 0.02,
         eye=(0.082, 0.0)) -> np.ndarray:
  """Points in its level frame on rays from its eye, `deg` either side of
  ahead, from `lo` to `hi` m out, at height `z` (`test_camera_map`'s)."""
  a = np.radians(np.arange(-deg, deg + 1e-9, 0.25))
  r = np.arange(lo, hi + 1e-9, step)
  A, R = np.meshgrid(a, r)
  return np.stack([eye[0] + R.ravel() * np.cos(A.ravel()), eye[1] + R.ravel() * np.sin(A.ravel()),
                   np.full(A.size, z)], axis=1)


def _wall(lo: float) -> np.ndarray:
  return np.concatenate([_fan(lo, lo, z) for z in np.arange(0.1, 1.0, 0.1)])


def _cell(m, x: float, y: float) -> tuple[int, int]:
  cx, cy = m.grid.world_to_cell(x, y)
  return cy, cx


def _seen_wall(m) -> tuple[int, int]:
  """A wall 1.5 m ahead of its eye, folded in as the D435 lays one, floor
  before it; the cell of its middle."""
  for _ in range(3):
    m._fold_map(np.concatenate([_fan(0.6, 1.4), _wall(1.5)]))
  cell = _cell(m, 0.082 + 1.505, 0.0)
  assert m.grid.grid[cell] > OCC_THRESH
  return cell


def test_doubt_is_the_switchs_fourth_value_and_floor_stays_the_default(cams):
  assert FIX_KEEPS == ("drop", "lies", "floor", "doubt")
  assert type(cams.mission).fix_keeps == "floor"


@pytest.mark.parametrize("how", ["doubt", "floor"])
def test_a_doubt_fix_marks_what_its_plan_held_solid_and_a_floor_fix_marks_nothing(mi, monkeypatch, how):
  # ...the map's walls and the layer's obstacles, each where the map still
  # holds it unseen once the floor is kept: the layer's on the map's floor
  # is floor seen; a cell no plan held solid is no mark
  monkeypatch.setattr(mi, "fix_keeps", how)
  g = mi.grid.grid
  g[_cell(mi, 2.0, -1.0)[0]:_cell(mi, 2.0, 1.0)[0], _cell(mi, 2.0, 0.0)[1]] = 3.0
  walls = g > OCC_THRESH
  layer_unseen, layer_floor, weak = _cell(mi, 4.0, 2.0), _cell(mi, 4.0, -2.0), _cell(mi, 5.0, 0.0)
  mi.low[layer_unseen] = mi.low[layer_floor] = LOW_OCC + 0.5
  g[layer_floor], g[weak] = -5.0, OCC_THRESH - 0.1
  kept = mi.keep_map()
  assert g.max() <= 0.0 and mi.low.max() <= 0.0, "the floor fix's own clip"
  assert g[layer_floor] == KEPT_FLOOR
  if how == "floor":
    assert not mi.forgotten.any() and mi._marked() is None
    assert kept == {"how": "floor", "cells": 0}
    return
  want = walls.copy()
  want[layer_unseen] = True
  assert np.array_equal(mi.forgotten, want)
  assert kept == {"how": "doubt", "cells": 0, "marks": int(want.sum())}
  assert np.array_equal(mi._marked(), want)


def _doorway(m):
  """Kept floor round a wall across x = 2.0 m, its one door 3 m off the
  straight way, y 3.0 to 4.0."""
  g = m.grid.grid
  g[...] = -5.0
  col = slice(*(_cell(m, x, 0.0)[1] for x in (2.0, 2.1)))
  g[:, col] = 3.0
  g[slice(*(_cell(m, 2.0, y)[0] for y in (3.0, 4.0))), col] = -5.0


@pytest.mark.parametrize("how", ["floor", "doubt"])
def test_a_wall_forgotten_between_kept_floors_is_crossed_under_floor_and_passed_by_its_door_under_doubt(
    mi, monkeypatch, how):
  # ...B73's facility walks: forgotten, the wall reads as a gap between kept
  # floors, unseen ground at twice the floor's price
  monkeypatch.setattr(mi, "fix_keeps", how)
  _doorway(mi)
  mi._set_pose(0.5, 0.0, 0.0)
  mi.keep_map()
  way = mi._plan_optimistic(3.5, 0.0)
  assert way is not None and way[-1][0] > 3.0
  ys = [y for _, y in way]
  if how == "floor":
    assert max(abs(y) for y in ys) < 1.0, "straight through the forgotten wall"
  else:
    assert max(ys) > 2.5, "round by the door"
    at = [y for (x0, y0), (x1, y) in zip(way, way[1:]) if x0 < 2.05 <= x1]
    assert at and 3.0 <= at[0] <= 4.0


def test_a_mark_is_never_impassable_and_the_doubting_plan_prices_it_as_an_old_wall(mi):
  # ...a wall all the way across: forgotten, the only way is through it, and
  # a doubting plan (an old wall elsewhere) prices the mark as that wall
  g = mi.grid.grid
  g[...] = -5.0
  col = slice(*(_cell(mi, x, 0.0)[1] for x in (2.0, 2.1)))
  g[:, col] = 3.0
  mi._set_pose(0.5, 0.0, 0.0)
  mi.keep_map()
  way = mi._plan_optimistic(3.5, 0.0)
  assert way is not None and way[-1][0] > 3.0
  old = _cell(mi, 0.5, 2.5)
  g[old] = 3.0                                 # ...a wall laid long ago: old
  mi.walked_m = 50.0
  cost = mi._doubted_costs(mi._planning_grid())
  assert cost is not None and cost[old] >= optimistic.OLD_WALL_COST
  mark = _cell(mi, 2.0, 0.0)
  assert cost[mark] >= optimistic.OLD_WALL_COST and np.isfinite(cost[mark])


def test_a_fresh_hit_makes_a_marked_cell_law_and_its_mark_ends_for_good(mi):
  cell = _seen_wall(mi)
  mi.keep_map()
  assert mi.forgotten[cell] and mi.grid.grid[cell] == 0.0
  mi._fold_map(_wall(1.5))
  assert mi.grid.grid[cell] > OCC_THRESH, "hit again: a wall, law"
  # ...cleared back into unseen by rays through it, it is no mark again
  for _ in range(20):
    if mi.grid.grid[cell] <= OCC_THRESH:
      break
    mi._fold_map(_fan(0.6, 2.2))
  assert FREE_THRESH <= mi.grid.grid[cell] <= OCC_THRESH
  marked = mi._marked()
  assert marked is None or not marked[cell]


def test_floor_seen_through_a_marked_cell_ends_its_mark(mi):
  cell = _seen_wall(mi)
  mi.keep_map()
  assert mi._marked()[cell]
  for _ in range(20):
    if mi.grid.grid[cell] < FREE_THRESH:
      break
    mi._fold_map(_fan(0.6, 2.2))
  assert mi.grid.grid[cell] < FREE_THRESH
  marked = mi._marked()
  assert (marked is None or not marked[cell]) and not mi.forgotten[cell]


def test_the_layer_laying_an_obstacle_on_a_mark_makes_it_law_and_ends_it(mi):
  cell = _seen_wall(mi)
  mi.keep_map()
  mi.low[cell] = LOW_OCC + 0.5
  marked = mi._marked()
  assert marked is None or not marked[cell]
  mi.low[cell] = -1.0                          # ...gone again: no mark comes back
  marked = mi._marked()
  assert marked is None or not marked[cell]


@pytest.mark.parametrize("forget", ["forget_map", "a stand-up", "a true death"])
def test_every_forgetting_of_the_map_clears_every_mark(cams, mi, forget):
  _seen_wall(mi)
  mi.keep_map()
  assert mi.forgotten.any()
  if forget == "forget_map":
    mi.forget_map()
  else:
    cams.forget_world(new_robot=forget == "a true death")
  assert not mi.forgotten.any() and mi._marked() is None


def test_a_restart_keeps_the_marks_with_the_map(mi):
  cell = _seen_wall(mi)
  mi.keep_map()
  state, arrays = mi.kept_state()
  other = _body().mission
  assert other.restore_kept(state, arrays)
  assert np.array_equal(other.forgotten, mi.forgotten) and other.forgotten[cell]
  # ...and a save with none (none kept: a save's arrays as before) clears them
  mi.forget_map()
  state, arrays = mi.kept_state()
  assert "forgotten" not in arrays
  assert other.restore_kept(state, arrays)
  assert not other.forgotten.any()


def test_a_placing_window_holds_the_marks_as_the_fall_left_them(mi):
  # ...the window's frames lay the layer at a belief the get-up moved and
  # nothing in the map: the plan reads the layer as the fall left it, so a
  # mark neither ends by what the window's layer lays nor by its frames
  cell = _seen_wall(mi)
  mi.keep_map()
  x, y, _ = mi.pose
  mi.placing = placing.Window(mi.grid, (x, y), placing.WIDE_HALF_M, float(mi.data.time), mi.walked_m)
  mi._placing_low = mi.low.copy()
  mi.low[cell] = LOW_OCC + 0.5                 # ...laid in the window
  assert mi._marked()[cell]
  mi._fold_map(_wall(1.5))
  assert mi.grid.grid[cell] == 0.0 and mi._marked()[cell]
  mi._close_placing("bound")
  assert mi._marked()[cell], "the layer back as the fall left it"


def test_under_the_lidar_nothing_of_it_is_reached(mi, monkeypatch):
  _seen_wall(mi)
  mi.keep_map()
  assert mi.forgotten.any()
  monkeypatch.setattr(mi, "sensors", "lidar")
  assert mi._marked() is None and mi._doubted_costs(mi._planning_grid()) is None


def _far_door(m, unknown_x: float | None = None) -> None:
  """Kept floor round a wall across x = 2.0 m whose one door is 8 m up the
  wall, y 5.5 to 6.5, the robot at (1.0, -2.0); with `unknown_x`, nothing
  seen from x = `unknown_x` on. Kept by a `doubt` fix: the wall marked."""
  g = m.grid.grid
  g[...] = -5.0
  col = slice(*(_cell(m, x, 0.0)[1] for x in (2.0, 2.1)))
  g[:, col] = 3.0
  g[slice(*(_cell(m, 2.0, y)[0] for y in (5.5, 6.5))), col] = -5.0
  if unknown_x is not None:
    g[:, _cell(m, unknown_x, 0.0)[1]:] = 0.0
  m._set_pose(1.0, -2.0, 0.0)
  m.keep_map()


def _length(m, way) -> float:
  pts = [tuple(m.pose[:2])] + list(way)
  return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


BEHIND, BESIDE = (3.0, -2.0), (1.0, 2.5)


@pytest.mark.parametrize("how", ["floor", "doubt"])
def test_the_nearest_station_by_walk_is_the_one_the_plan_reaches_shorter(mi, monkeypatch, how):
  # ...BR2 (entry 328): a station behind a marked wall is as far as the
  # plan's way round it, never the straight line through it
  monkeypatch.setattr(mi, "fix_keeps", how)
  _far_door(mi)
  length = {n: _length(mi, mi._plan_optimistic(*xy)) for n, xy in (("behind", BEHIND),
                                                                    ("beside", BESIDE))}
  shorter = min(length, key=length.get)
  assert shorter == ("behind" if how == "floor" else "beside")
  assert mi.nearest_by_walk({"behind": BEHIND, "beside": BESIDE}) == shorter


def test_a_finds_patience_grows_with_the_way_round_a_marked_wall(mi):
  _far_door(mi)
  way = _length(mi, mi._plan_optimistic(*BEHIND))
  assert way > 12.0, "round by the door"
  assert mi.walk_m(*BEHIND) >= 0.9 * way
  assert mi.guess_patience(*BEHIND) >= GUESS_WALK_S_M * 0.9 * way > VIEWPOINT_PATIENCE_S
  mi.forgotten[...] = False                    # ...unmarked, the straight line through
  assert mi.guess_patience(*BEHIND) == VIEWPOINT_PATIENCE_S


class _Priced(Exception):
  pass


@pytest.mark.parametrize("estimate", ["walks_m", "address_floor", "_search_map"])
def test_every_walk_estimate_prices_through_the_plans_own_costs(mi, monkeypatch, estimate):
  # ...one shared function (`_plan_costs`), under every value of the switch
  _far_door(mi)

  def priced(planning):
    raise _Priced
  monkeypatch.setattr(mi, "_plan_costs", priced, raising=False)
  call = {"walks_m": lambda: mi.walks_m({"behind": BEHIND}),
          "address_floor": lambda: mi.address_floor((1.5, 0.0), (1.4, 0.0)),
          "_search_map": lambda: mi._search_map([], (1.0, -2.0))}[estimate]
  with pytest.raises(_Priced):
    call()


def test_the_bounded_search_under_doubt_is_bounded_as_under_floor_and_finds_the_same_way(
    mi, monkeypatch):
  # ...BR1 (entry 328): one mark (about 200 a metre) made the search's limit
  # bound nothing; the limit leaves out the marks and their keep-off, and a
  # way the limit cuts off is searched for again with none
  _far_door(mi, unknown_x=5.0)
  marks = mi.forgotten.copy()
  search, limits = optimistic.Lattice.search, []

  def spy(self, source, limit=np.inf):
    limits.append(limit)
    return search(self, source, limit)
  monkeypatch.setattr(optimistic.Lattice, "search", spy)

  def plan(goal):
    limits.clear()
    return mi._plan_optimistic(*goal), list(limits)
  doubt_way, doubt_limits = plan(BESIDE)
  mi.forgotten[...] = False
  floor_way, floor_limits = plan(BESIDE)
  assert len(doubt_limits) == len(floor_limits) == 1
  assert doubt_limits[0] == pytest.approx(floor_limits[0]) and doubt_way == floor_way
  mi.forgotten[...] = marks
  for goal, searches in ((BESIDE, 1), (BEHIND, 2)):
    bounded, limits_ = plan(goal)
    assert len(limits_) == searches and math.isinf(limits_[-1]) == (searches == 2)
    monkeypatch.setattr(optimistic.Lattice, "search", lambda self, source, limit=np.inf: search(self, source))
    assert mi._plan_optimistic(*goal) == bounded, "the same way with the bound as without"
    monkeypatch.setattr(optimistic.Lattice, "search", spy)


def test_the_marks_layer_is_worked_out_again_only_when_the_marks_change(mi, monkeypatch):
  monkeypatch.setattr(mi, "_marks_layer", None, raising=False)
  _far_door(mi)
  assert not (mi._planning_grid() > OCC_THRESH).any(), "no wall but the marks: each transform theirs"
  calls, cdt = [], optimistic.distance_transform_cdt
  monkeypatch.setattr(optimistic, "distance_transform_cdt", lambda *a, **kw: calls.append(1) or cdt(*a, **kw))
  for _ in range(3):
    mi._plan_optimistic(*BESIDE)
  mi.walks_m({"behind": BEHIND})
  assert len(calls) == 1
  mi.forgotten[_cell(mi, 2.0, 0.0)] = False    # ...a mark ended (a hit, floor seen)
  way = mi._plan_optimistic(*BESIDE)
  assert len(calls) == 2
  _, add, dear, _ = mi._marks_layer
  fresh = optimistic.doubt_layer(mi._marked(), mi.INFLATION_CELLS)
  assert np.array_equal(add, fresh) and np.array_equal(dear, optimistic.coarsen(fresh, optimistic.BLOCK) > 0)
  mi._marks_layer = None
  assert mi._plan_optimistic(*BESIDE) == way, "the layer as worked out afresh"
  planning = mi._planning_grid()
  assert np.array_equal(mi._plan_costs(planning)[0], optimistic.doubted_costs(
    planning, mi._marked(), mi.INFLATION_CELLS, mi.UNKNOWN_COST)), "as a doubting plan prices them"


def test_a_layer_worked_out_again_round_its_ended_marks_is_the_layer_worked_out_afresh(mi):
  # ...the marks a frame ends lie together; a fix adds new ones (afresh);
  # the grid's edges and corners included
  rng = np.random.default_rng(837)
  shape, n, b = mi.grid.grid.shape, mi.INFLATION_CELLS, optimistic.BLOCK
  for trial in range(40):
    marked = np.zeros(shape, dtype=bool)
    for _ in range(rng.integers(1, 6)):
      y, x = rng.integers(0, shape[0]), rng.integers(0, shape[1])
      marked[max(y - 20, 0):y + 20, x:x + 2] = True
    if trial % 4 == 0:
      marked[:3, -3:] = marked[-3:, :3] = True
    layer = mi._layer_of(marked.copy(), None)
    while True:
      y, x = np.argwhere(marked)[rng.integers(0, marked.sum())]
      h, w = rng.integers(1, 30, size=2)
      marked[max(y - h, 0):y + h, max(x - w, 0):x + w] = False
      if not marked.any():
        break
      layer = mi._layer_of(marked.copy(), layer)
      fresh = optimistic.doubt_layer(marked, n)
      assert np.array_equal(layer[0], marked) and np.array_equal(layer[1], fresh)
      assert np.array_equal(layer[3], np.flatnonzero(marked))
      assert np.array_equal(layer[2], optimistic.coarsen(fresh, b) > 0)
  marked[5, 5] = True
  layer = mi._layer_of(marked.copy(), (marked & False, np.zeros(shape), np.zeros_like(layer[2]),
                                       np.zeros(0, dtype=np.int64)))
  assert np.array_equal(layer[1], optimistic.doubt_layer(marked, n)), "a new mark: afresh"
