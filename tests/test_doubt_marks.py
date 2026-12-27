"""With no LIDAR, a wall a `doubt` fix forgets stays costly ground (#837
lane B; `HumanoidMission.fix_keeps` `doubt`, `keep_map`, `forgotten`,
`_marked`): the plain plan and the doubting plan price it as an old wall
(`optimistic.doubted_costs`) until the D435 hits it again (law) or sees
floor through it. Each rule pinned by a direct call on one body on a bare
floor, its map made up. docs/SimNotes.md, "A station's fix keeps the
camera robot's map", has the story."""

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import FIX_KEEPS, KEPT_FLOOR, LOW_OCC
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
