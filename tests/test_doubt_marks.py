"""With no LIDAR, a wall a `doubt` fix forgets stays costly ground (#837
lane B; `HumanoidMission.fix_keeps` `doubt`, `keep_map`, `forgotten`,
`_marked`): the plain plan and the doubting plan price it as an old wall
(`optimistic.doubted_costs`) until the D435 hits it again (law) or sees
floor through it, and while one stands floor never seen is dearer to the
plain plan (`optimistic.UNKNOWN_MARKED_COST`). Each rule pinned by a direct
call on one body on a bare floor, its map made up. docs/SimNotes.md, "A
station's fix keeps the camera robot's map" and "A price on floor never
seen while a mark stands", has the story."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import KeepClear, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import FIX_KEEPS, KEPT_FLOOR, LOW_OCC
from pluggybot.humanoid.places import ADDRESS_DETOUR_M, GUESS_WALK_S_M, VIEWPOINT_PATIENCE_S
from pluggybot.mapping import optimistic, placing
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH
from pluggybot.mapping.occupancy_grid import L_OCC, OccupancyGrid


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
  # ...and with them the price: a blank map's every cell at `UNKNOWN_COST`
  assert (mi._plan_costs(mi._planning_grid())[0] == optimistic.UNKNOWN_COST).all()


def test_a_restart_keeps_the_marks_with_the_map(mi, monkeypatch):
  cell = _seen_wall(mi)
  mi.keep_map()
  state, arrays = mi.kept_state()
  other = _body().mission
  # ...by a robot the switch was turned off on: none, and no price; its next save holds none
  assert other.fix_keeps == "floor" and other.restore_kept(state, arrays)
  assert not other.forgotten.any() and other._marked() is None and other.grid.grid[cell] == 0.0
  assert other._plan_costs(other._planning_grid())[0][_cell(mi, -2.0, 5.0)] == optimistic.UNKNOWN_COST
  assert "forgotten" not in other.kept_state()[1]
  monkeypatch.setattr(other, "fix_keeps", "doubt")
  assert other.restore_kept(state, arrays)
  assert np.array_equal(other.forgotten, mi.forgotten) and other.forgotten[cell]
  # ...and prices, so plans, as the robot saved did, floor never seen dearer
  cost, dear = other._plan_costs(other._planning_grid())
  assert cost[_cell(mi, -2.0, 5.0)] == optimistic.UNKNOWN_MARKED_COST
  assert all(map(np.array_equal, (cost, dear), mi._plan_costs(mi._planning_grid())))
  assert other._plan_optimistic(5.0, 3.0) == mi._plan_optimistic(5.0, 3.0)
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


def _far_door(m, unknown_x: float | None = None, door: tuple[float, float] = (5.5, 6.5)) -> None:
  """Kept floor round a wall across x = 2.0 m whose one door is 8 m up the
  wall, y 5.5 to 6.5 (`door`), the robot at (1.0, -2.0); with `unknown_x`,
  nothing seen from x = `unknown_x` on. Kept by a `doubt` fix: the wall
  marked."""
  g = m.grid.grid
  g[...] = -5.0
  col = slice(*(_cell(m, x, 0.0)[1] for x in (2.0, 2.1)))
  g[:, col] = 3.0
  g[slice(*(_cell(m, 2.0, y)[0] for y in door)), col] = -5.0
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


def test_the_bounded_search_under_doubt_leaves_the_marks_out_of_its_bound_and_finds_the_same_way(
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
  assert len(doubt_limits) == len(floor_limits) == 1 and doubt_way == floor_way
  # ...each its straight line at the dearest cell no mark prices: floor never seen
  for limit, unseen in ((doubt_limits[0], optimistic.UNKNOWN_MARKED_COST), (floor_limits[0], mi.UNKNOWN_COST)):
    assert limit == pytest.approx(unseen * 4.5 + optimistic.LIMIT_SLACK_M)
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
    planning, mi._marked(), mi.INFLATION_CELLS, optimistic.UNKNOWN_MARKED_COST)), "as a doubting plan prices them"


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


# ...BR3 (entry 330): the marks decide the way, never its length. A number
# that ranks (`walks_m`, the nearest station, the search's viewpoints, the
# address's stretch) is the plan's price, marks in it; a number read as
# metres (`walk_m`, so `guess_patience`, and `address_floor`'s detour) is
# that way's length, each step priced by `map_costs` alone (`ways_m`).

def _gap(m) -> None:
  """Kept floor, a wall across x = 1.5 m whose one gap passes ONE lattice
  cell past the jambs' keep-off, that cell marked; the robot at the origin."""
  g = m.grid.grid
  g[...] = -5.0
  (r0, c0), (r1, _) = _cell(m, 1.525, -0.325), _cell(m, 1.525, 0.475)
  assert r1 - r0 == 16 and (r0 + 7) % 2 == 0 and c0 % 2 == 0, "one lattice cell clears the jambs"
  g[:, c0:c0 + 2] = 3.0
  g[r0:r1, c0:c0 + 2] = -5.0
  g[r0 + 7:r0 + 9, c0:c0 + 2] = 0.0             # ...the map holds it unseen: kept by a `doubt` fix
  m.forgotten[r0 + 7:r0 + 9, c0:c0 + 2] = True
  m._set_pose(0.0, 0.0, 0.0)


def _plain_m(m, cells) -> float:
  """A lattice way's length, m: each step the mean of its two cells'
  `map_costs` over its length."""
  plain = optimistic.coarsen(optimistic.map_costs(m._planning_grid(), m.INFLATION_CELLS,
                                                  m.UNKNOWN_COST))
  return sum(math.hypot(b[0] - a[0], b[1] - a[1]) * 0.05 * (plain[a[1], a[0]] + plain[b[1], b[0]])
             for a, b in zip(cells, cells[1:]))


def test_a_marked_cell_across_the_only_way_prices_the_walk_but_never_lengthens_it(mi):
  _gap(mi)
  guess = (3.0, 0.0)
  marked = (mi.walk_m(*guess), mi.guess_patience(*guess), mi.walks_m({0: guess})[0])
  mi.forgotten[...] = False
  assert mi._marked() is None
  # ...the keep-off bends the way the marks choose by three diagonal steps
  assert marked[0] == pytest.approx(mi.walk_m(*guess), abs=0.15) == pytest.approx(3.0, abs=0.15)
  assert marked[1] == mi.guess_patience(*guess) == VIEWPOINT_PATIENCE_S
  assert marked[2] > marked[0] + 20.0, "the price ranks with the mark in it"


def test_a_mark_across_the_near_way_is_walked_round_and_the_walk_reads_the_way_round(mi):
  # ...the first review's case stays closed: never the straight line through
  # the mark (b059109f's estimate)
  _far_door(mi, door=(3.525, 4.525))
  planning = mi._planning_grid()
  cost, dear = mi._plan_costs(planning)
  _, cells, stand_in = mi._lattice_route(cost, np.isfinite(cost), *BEHIND, None, dear=dear)
  marks = optimistic.coarsen(np.where(mi._marked(), 1.0, 0.0)) > 0
  assert not stand_in and not any(marks[cy, cx] for cx, cy in cells), "round, by the door"
  way = _plain_m(mi, cells)
  assert 11.0 < way < 14.0
  assert mi.walk_m(*BEHIND) == pytest.approx(way, abs=0.2)


def _pocket(m, north: float) -> tuple[float, float]:
  """Kept floor; the address in a wall across x = 4.0 m (from the grid's
  foot to y = `north`), the floor beside it in a pocket 1.5 m either side
  of y = 0 whose one way in is `_gap`'s marked cell, nothing seen east of
  that wall; the robot at the origin. The address."""
  _gap(m)
  g = m.grid.grid
  (rs, c0), (rn, c1) = _cell(m, 1.525, -1.575), _cell(m, 4.025, 1.525)
  g[rs:rs + 2, c0:c1] = g[rn:rn + 2, c0:c1] = 3.0
  g[:rs, c0:c0 + 2] = g[rn + 2:, c0:c0 + 2] = -5.0   # ...the gap's wall the pocket's alone
  g[:_cell(m, 4.025, north + 0.025)[0], c1:c1 + 2] = 3.0
  g[:, c1 + 2:] = 0.0
  return 4.05, 0.0


@pytest.mark.parametrize("north", [6.0, 2.5])
def test_the_address_detour_is_measured_in_metres_with_a_mark_on_the_way_to_its_floor(mi, north):
  near, stand = _pocket(mi, north), (4.425, 0.0)  # ...its own lattice cell in the wall's keep-off
  floor = mi.address_floor(near, stand)
  walks = mi.walks_m({"floor": (3.6, 0.0), "stand": stand})
  if north == 6.0:
    assert walks["stand"] - walks["floor"] < ADDRESS_DETOUR_M, "the premise: priced, the mark hides the detour"
    assert floor is not None and abs(floor[0] - 3.6) < 0.1 and abs(floor[1]) < 0.1, floor
  else:
    assert floor is None, "a short way round"
  mi.forgotten[...] = False
  assert mi.address_floor(near, stand) == floor, "metres, as with no mark"


def test_the_summed_way_is_the_searchs_own_cost_wherever_no_mark_is_on_it(mi, monkeypatch):
  # ...the helper's steps weighed as `Lattice.weigh` weighs them: floor,
  # unseen floor (at one price, a mark on the map or none), a wall's end
  # walked round, diagonals
  monkeypatch.setattr(mi, "UNKNOWN_COST", optimistic.UNKNOWN_MARKED_COST)
  g = mi.grid.grid
  g[...] = -5.0
  g[:, _cell(mi, 3.0, 0.0)[1]:] = 0.0
  r, c = _cell(mi, 1.0, 3.0)
  g[:r, c:c + 2] = 3.0
  (r0, c0), (r1, c1) = _cell(mi, -1.975, 3.525), _cell(mi, -0.475, 5.025)
  g[r0:r1, c0:c1] = 3.0
  g[r0 + 2:r1 - 2, c0 + 2:c1 - 2] = -5.0        # ...a room shut in by its walls
  r, c = _cell(mi, 6.5, 5.0)
  mi.forgotten[r:, c:c + 2] = True              # ...marks, in the unseen far corner
  mi._set_pose(0.0, -2.0, 0.0)
  goals = {(x, y): (x, y) for x in np.arange(-2.75, 7.0, 0.5) for y in np.arange(-2.75, 7.0, 0.5)}
  walks, metres = mi.walks_m(goals), mi._walks(goals, True)
  mi.forgotten[...] = False
  bare = mi.walks_m(goals)
  same = [n for n in goals if math.isfinite(bare[n]) and walks[n] == bare[n]]
  assert len(same) > 300 and sum(1 for x, _ in same if x > 3.0) > 100, len(same)
  assert all(metres[n] == pytest.approx(walks[n], abs=1e-9) for n in same)
  assert metres[(-1.25, 4.25)] == walks[(-1.25, 4.25)] == math.inf, "none reaches the shut room"
  assert any(metres[n] < walks[n] - 1.0 for n in goals), "the marks priced where on the way"

  def summed(*a, **kw):
    raise AssertionError("no mark: the search's cost itself")
  monkeypatch.setattr(mi, "ways_m", summed)
  assert mi._walks(goals, True) == bare


# ...floor never seen while a mark stands (#837 lane C; SimNotes, "A price on
# floor never seen while a mark stands"): the plain plan and all that ranks by
# its price count a metre of it `UNKNOWN_MARKED_COST`, so that the way home is
# the one it knows, never the ground west of the house. With no mark on the
# map nothing is priced otherwise than it was.

FAR = (6.525, 6.525)


def _gate(m, mark: bool, north: float | None = 3.0) -> tuple[int, int]:
  """The park's gate in small: floor it knows but for a band never seen, x 1
  to 4 m from the grid's foot to y = `north` (None: right across), a wall at
  x = -2 m; the robot at (0.5, 0), (4.5, 0) straight across 3 m of the band
  or 9 m round its north end. With `mark`, one cell in the grid's far corner
  a wall a `doubt` fix forgot; that cell."""
  g = m.grid.grid
  g[...] = -5.0
  c0, c1 = _cell(m, 1.0, 0.0)[1], _cell(m, 4.0, 0.0)[1]
  g[:None if north is None else _cell(m, 0.0, north)[0], c0:c1] = 0.0
  g[:, _cell(m, -2.0, 0.0)[1]] = 3.0
  cell = _cell(m, *FAR)
  g[cell] = 0.0
  m.forgotten[...] = False
  m.forgotten[cell] = mark
  m._set_pose(0.5, 0.0, 0.0)
  return cell


ACROSS = (4.5, 0.0)


@pytest.mark.parametrize("how", ["floor", "doubt", "lidar"])
def test_with_no_mark_every_plan_is_priced_and_made_as_it_was(mi, monkeypatch, how):
  # ...today's robot, one under `doubt` before its first fix, and the LIDAR's
  # whatever is marked: `map_costs` at 2 to the bit, so the same plan
  monkeypatch.setattr(mi, "fix_keeps", "floor" if how == "floor" else "doubt")
  monkeypatch.setattr(mi, "sensors", "lidar" if how == "lidar" else "cameras")
  _gate(mi, mark=how == "lidar")
  planning = mi._planning_grid()
  cost, dear = mi._plan_costs(planning)
  assert dear is None and np.array_equal(cost, optimistic.map_costs(planning, mi.INFLATION_CELLS, 2.0))
  way = mi._plan_optimistic(*ACROSS)
  assert max(abs(y) for _, y in way) < 0.2 and mi._unseen_on(way), "straight across floor never seen"


def test_one_mark_anywhere_makes_a_metre_never_seen_cost_four_and_a_metre_seen_what_it_did(mi):
  cell = _gate(mi, mark=True)
  planning = mi._planning_grid()
  bare = optimistic.map_costs(planning, mi.INFLATION_CELLS, 2.0)
  cost, _ = mi._plan_costs(planning)
  ys, xs = np.indices(cost.shape)
  clear = np.abs(ys - cell[0]) + np.abs(xs - cell[1]) > mi.INFLATION_CELLS
  unseen, floor = clear & (bare == 2.0), clear & (bare == 1.0)
  assert unseen.sum() > 5000 < floor.sum()
  assert (cost[unseen] == 4.0).all() and (cost[floor] == 1.0).all()
  assert np.array_equal(np.isinf(cost), np.isinf(bare)) and np.isinf(cost).any(), "it shuts nothing"
  assert cost[cell] == 4.0 + optimistic.OLD_WALL_COST + optimistic.OLD_NEAR_COST


def test_with_a_mark_the_plan_goes_the_way_it_knows_and_the_last_marks_end_sends_it_across_again(mi):
  # ...read off the marks as they stand, never off the plan before: a mark a
  # hit ends, one floor seen there ends, and the price with the last of them
  cell = _gate(mi, mark=True)
  other = cell[0] - 40, cell[1]
  mi.grid.grid[other], mi.forgotten[other] = 0.0, True
  known = mi._plan_optimistic(*ACROSS)
  assert all(y > 3.0 for x, y in known if 1.0 < x < 4.0) and known[-1][0] > 4.0, "round, over floor it knows"
  mi.grid.grid[other] = -5.0
  assert mi._plan_optimistic(*ACROSS) == known, "a mark stands still"
  mi.grid.grid[cell] = 3.0
  way = mi._plan_optimistic(*ACROSS)
  assert max(abs(y) for _, y in way) < 0.2 and mi._unseen_on(way)


@pytest.mark.parametrize("how", ["floor", "doubt"])
def test_the_fix_that_forgets_the_walls_brings_the_price_and_the_next_one_keeps_it(mi, monkeypatch, how):
  monkeypatch.setattr(mi, "fix_keeps", how)
  _gate(mi, mark=False)                        # ...its wall at x = -2 m, law until the fix
  band = _cell(mi, 2.5, 0.0)
  for _ in range(3):
    assert mi._plan_costs(mi._planning_grid())[0][band] == (4.0 if mi.forgotten.any() else 2.0)
    mi.keep_map()
    assert mi.forgotten.any() == (how == "doubt")


def test_a_walks_length_and_a_doubting_plan_count_floor_never_seen_as_they_did(mi):
  # ...the marks choose the way, never its length; and the doubting plan,
  # asked only where the walls shut the plain one off, keeps its own price
  _gate(mi, mark=True, north=None)
  metres, price = mi.walk_m(*ACROSS), mi.walks_m({0: ACROSS})[0]
  mi.grid.grid[_cell(mi, -2.5, 0.0)] = 3.0     # ...a wall laid long ago: old
  mi.walked_m = 50.0
  planning, band = mi._planning_grid(), _cell(mi, 2.5, 0.0)
  assert mi._doubted_costs(planning)[band] == 2.0 and mi._plan_costs(planning)[0][band] == 4.0
  mi.forgotten[...] = False
  assert metres == mi.walk_m(*ACROSS) == mi.walks_m({0: ACROSS})[0]
  assert price - metres == pytest.approx(2.0 * 3.0, abs=0.15), "3 m never seen, at 4 and not 2"


@pytest.mark.parametrize("mark", [True, False])
def test_what_ranks_by_the_plans_price_takes_the_place_it_knows_the_way_to(cams, mi, mark):
  # ...a charge's station, a search's viewpoint: one 4 m off across the band,
  # one some 9 m off over floor it knows
  _gate(mi, mark, north=None)
  known = (-1.0, 6.5)
  mi._set_pose(0.5, -1.5, 0.0)
  goals = {"across": (4.5, -1.5), "known": known}
  assert mi.nearest_by_walk(goals) == ("known" if mark else "across")
  *_, walk, _ = mi._search_map([], (0.5, -1.5))
  assert (walk(*known) < walk(4.5, -1.5)) == mark
  # ...but an explore's next place is chosen off the map alone (`plan_frontier`)
  path, status = cams.plan_frontier(set())
  mi.forgotten[...] = False
  assert status == "ok" and cams.plan_frontier(set()) == (path, status)


def test_the_way_another_robot_is_asked_off_is_the_one_the_price_picks(mi, monkeypatch):
  # ...one resting on the way it knows: planned as if it were not there
  # (`_route_past`), at the price every plan of a marked map is made at
  _gate(mi, mark=True)
  known = mi._plan_optimistic(*ACROSS)
  x, y = max(known, key=lambda p: p[1])
  monkeypatch.setattr(mi, "others", [lambda: KeepClear(x, y, root="r2_pluggybot", resting=True)])
  assert mi._plan_near(*ACROSS) != known
  assert mi._route_past("r2_pluggybot", *ACROSS) == known


# ...and beside the SECOND PLAN (`Navigator._second_way`; SimNotes, "The door
# its own map shuts"), taken where it is 15 cheaper: priced as the plain plan
# is (`Navigator._marks_price`), or it is cheaper than every way round a mark
# or round floor never seen and undoes both rules above (git's merge of them).

@pytest.fixture
def yard(mi, monkeypatch):
  """`mi` on a blank map 17 m by 20 m: the body's own 10 m have no room for a
  way over 15 dearer than one at 2 a metre and cheaper than that one at 4."""
  with monkeypatch.context() as m:
    grid = OccupancyGrid(-1.0, -1.0, 16.0, 19.0, mi.grid.resolution)
    m.setattr(mi, "grid", grid)
    for name, blank in (("low", 0.0), ("wall_walk", -np.inf), ("forgotten", False)):
      m.setattr(mi, name, np.full(grid.grid.shape, blank, dtype=getattr(mi, name).dtype))
    m.setattr(mi, "_marks_layer", None)
    yield mi


def _routed(m, cost, goal) -> tuple[list, float]:
  """The way over the map costs `cost` to `goal` as a plan answers it (every
  other lattice cell, and the last), and what it costs the planner."""
  lattice, cells, _ = m._lattice_route(cost, np.isfinite(cost), *goal, None)
  g, side = m.grid, optimistic.BLOCK * m.grid.resolution
  pts = [(g.x_min + (cx + 0.5) * side, g.y_min + (cy + 0.5) * side) for cx, cy in cells]
  way = pts[2::2]
  return way + ([] if way[-1:] == pts[-1:] else [pts[-1]]), optimistic.way_cost(lattice, cells, side)


def _unmarked(m) -> np.ndarray:
  """The second plan's costs as they are on a map with no mark, whatever is
  marked on this one: floor never seen at 2, and no wall forgotten."""
  return optimistic.second_costs(m._planning_grid(), m._lone_walls(), m.INFLATION_CELLS, 2.0)


def test_with_a_mark_the_second_plan_never_crosses_the_floor_the_first_went_round(yard):
  """12 m never seen on the straight way, some 43 m round it over floor it
  knows, and one mark in a far corner: at 4 a metre the first plan goes round,
  and the walk with it, though at 2 a second one across saves over 15."""
  m, goal = yard, (13.5, 0.0)
  g = m.grid.grid
  g[...] = -5.0
  g[:_cell(m, 0.0, 15.5)[0], _cell(m, 1.0, 0.0)[1]:_cell(m, 13.0, 0.0)[1]] = 0.0
  corner = _cell(m, 15.5, 18.5)
  g[corner], m.forgotten[corner] = 0.0, True
  m._set_pose(0.5, 0.0, 0.0)
  known, cost = _routed(m, m._plan_costs(m._planning_grid())[0], goal)
  assert all(y > 15.4 for x, y in known if 1.2 < x < 12.8), "round, over floor it knows"
  assert cost - _routed(m, _unmarked(m), goal)[1] > m.SECOND_SAVES, "...and across saves the toll at 2"
  assert m._plan_optimistic(*goal) == known and m._way_by == ""
  m.forgotten[...] = False
  across = m._plan_optimistic(*goal)
  assert max(y for _, y in across) < 0.2 and m._way_by == "", "with no mark the first goes across"


def test_the_second_plan_never_crosses_the_forgotten_wall_the_first_went_round(mi):
  """...and a wall a `doubt` fix forgot between kept floors, its door over 15 m
  round: the first plan goes by the door, and the walk with it, though a second
  one that knew no marks saves over 15 through the wall."""
  _far_door(mi, door=(6.0, 7.0))
  known, cost = _routed(mi, mi._plan_costs(mi._planning_grid())[0], BEHIND)
  assert max(y for _, y in known) > 6.0
  assert cost - _routed(mi, _unmarked(mi), BEHIND)[1] > mi.SECOND_SAVES, "...unmarked, through it saves the toll"
  assert mi._plan_optimistic(*BEHIND) == known and mi._way_by == ""


def _shut_door(m) -> tuple[float, float]:
  """On the yard, floor all seen, a wall hit often across x = 2.0 m from the
  grid's foot to y = 12 m, its near door (y 0 to 1) shut by one stray hit in
  the middle of it, the robot 1.5 m before it; the goal, 1.5 m behind it. By
  the wall's far end it is over 25 m."""
  g = m.grid.grid
  g[...] = -5.0
  g[:_cell(m, 0.0, 12.0)[0], _cell(m, 2.0, 0.0)[1]] = 3.0
  g[_cell(m, 0.0, 0.0)[0]:_cell(m, 0.0, 1.0)[0], _cell(m, 2.0, 0.0)[1]] = -5.0
  g[_cell(m, 2.0, 0.5)] = L_OCC
  m._set_pose(0.5, 0.5, 0.0)
  return 3.5, 0.5


def _through_the_door(way) -> bool:
  return max(y for _, y in way) < 1.0


@pytest.fixture
def limits(monkeypatch):
  """How far each search went, m of the planner's cost, as they come."""
  search, out = optimistic.Lattice.search, []
  monkeypatch.setattr(optimistic.Lattice, "search",
                      lambda self, source, limit=np.inf: out.append(limit) or search(self, source, limit))
  return out


@pytest.mark.parametrize("how", ["floor", "doubt", "doubt, its last mark ended"])
def test_with_no_mark_the_second_plan_is_what_it_was_to_the_bit(yard, monkeypatch, limits, how):
  """Its way and how far each search went, the costs in it, for today's robot,
  for one under `doubt` before its first fix, and once its last mark ended."""
  m = yard
  monkeypatch.setattr(m, "fix_keeps", how.split(",")[0])
  goal = _shut_door(m)
  if "ended" in how:
    corner = _cell(m, 15.5, 18.5)
    m.grid.grid[corner], m.forgotten[corner] = 0.0, True
    assert m._plan_costs(m._planning_grid())[1] is not None
    m.grid.grid[corner] = -5.0
  planning = m._planning_grid()
  _routed(m, optimistic.map_costs(planning, m.INFLATION_CELLS, 2.0), goal)
  way, _ = _routed(m, _unmarked(m), goal)
  was, limits[:] = list(limits), []
  assert m._plan_optimistic(*goal) == way and m._way_by == "second" and limits == was
  assert _through_the_door(way)


def test_beside_a_mark_the_second_plan_still_opens_the_shut_door_its_search_bounded(yard, limits):
  """A mark takes nothing from the second plan but its bad ways: the door one
  stray hit shut is walked through as it was. Neither the mark's price nor
  the lone cell's (some 200 a metre each) is in its search's bound, and its
  way is the one a search of the whole lattice finds."""
  m = yard
  goal = _shut_door(m)
  as_it_was = m._plan_optimistic(*goal)
  corner = _cell(m, 15.5, 18.5)
  m.grid.grid[corner], m.forgotten[corner] = 0.0, True
  limits.clear()
  way = m._plan_optimistic(*goal)
  assert m._way_by == "second" and way == as_it_was and _through_the_door(way)
  # ...the dearest cell left: floor it knows on the 7th cell off a wall
  assert limits[-1] == pytest.approx((1.0 + optimistic.OLD_NEAR_COST) * 3.0 + optimistic.LIMIT_SLACK_M)
  cost, dear = m._second_costs(m._planning_grid())
  for cell in (corner, _cell(m, 2.0, 0.5)):
    assert dear[tuple(v // optimistic.BLOCK for v in cell)]
  assert _routed(m, cost, goal)[0] == way and limits[-1] > 500.0, "...by a search nothing bounds"


# ...and beside THE TOLL at a wall's unseen end (`Navigator._end_tolls`; SimNotes,
# "A wall goes on past its seen end"): after a fix the robot sees a piece of a
# wall again, and the rest of it, marked and unseen, is where the toll lies too.

def test_a_cell_both_marked_and_tolled_is_paid_for_once_by_each_rule_in_every_plan(yard, monkeypatch):
  """The mark decides there: some 20 m of floor to cross the cell, the toll 2
  more. Today's plan and the second pay both and floor never seen at 4, the
  doubting plan both and that floor at 2. No search's bound counts the toll, nor
  today's or the second's a mark. ⚠ The marks' lattice and the tolls' are of one
  shape: this fails wherever one is taken for the other."""
  m, planned = yard, []
  (seen, c), (end, _), (last, _) = _cell(m, 2.0, 0.0), _cell(m, 2.0, 2.0), _cell(m, 2.0, 5.0)
  m.grid.grid[seen:end, c], m.forgotten[end:last, c] = 3.0, True
  m._set_pose(0.5, 1.0, 0.0)
  planning, n = m._planning_grid(), m.INFLATION_CELLS
  marks, tolls = optimistic.doubt_layer(m._marked(), n), m._end_tolls(planning)
  monkeypatch.setattr(optimistic, "route", lambda graph, lattice, start, goal, dearest:
                      planned.append((lattice.copy(), dearest)) or (None, False))
  assert m._plan_optimistic(4.0, 1.0) is None
  costs = (optimistic.map_costs(planning, n, 4.0) + marks,
           optimistic.second_costs(planning, m._lone_walls(), n, 4.0) + marks,
           optimistic.doubted_costs(planning, m._old_walls() | m._marked(), n, 2.0))
  for (lattice, _), cost in zip(planned, costs, strict=True):
    assert np.array_equal(lattice, optimistic.coarsen(cost) + tolls)
  both = tuple(i // optimistic.BLOCK for i in _cell(m, 2.0, 2.5))
  assert [lattice[both] for lattice, _ in planned] == [4.0 + 204.0 + 20.0] * 2 + [2.0 + 204.0 + 20.0]
  assert [dearest for _, dearest in planned] == [4.0, 4.0 + optimistic.OLD_NEAR_COST, 2.0 + 204.0]
  with pytest.raises(TypeError, match="positional"):   # ...and neither goes by position
    m._lattice_route(costs[0].copy(), planning <= 0.5, 4.0, 1.0, None, tolls)
