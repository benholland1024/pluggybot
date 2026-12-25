"""The D435's far returns as evidence for a plan alone (#837 lane B;
`mapping.far`): each rule pinned on synthetic grids -- a band
over the unseen that turns a plan, never over floor the map has seen and
never solid unless `SOLID_Z` says so, and nothing of it under the LIDAR."""

import math
from types import SimpleNamespace

import numpy as np

from pluggybot import navigator as nav
from pluggybot.humanoid.mission import HumanoidMission
from pluggybot.mapping import far
from pluggybot.mapping import optimistic as op
from pluggybot.mapping.occupancy_grid import OccupancyGrid

FREE, UNSEEN = -5.0, 0.0


class _Nav(nav.Navigator):
  """The planner's own `self` over a synthetic map at 5 cm, with a far layer
  (`layer`) or none, as `test_unknown._Nav`."""

  REPLAN_HOLD_S = 0.0

  def __init__(self, logodds, at, layer=None):
    rows, cols = logodds.shape
    self.data = SimpleNamespace(time=0.0)
    self.grid = OccupancyGrid(0.0, 0.0, cols * 0.05, rows * 0.05, resolution=0.05)
    self.grid.grid[:] = logodds
    self._at, self.others, self.OPTIMISTIC, self.layer = at, [], True, layer

  @property
  def pose(self):
    return (*self._at, 0.0)

  def _far_costs(self, planning):
    if self.layer is None:
      return None
    return self.layer.costs(planning, self.INFLATION_CELLS, self.UNKNOWN_COST)


def _wall_seen_far(grid, x, y0, y1, z=6.0):
  """A far layer holding a wall's returns along x, y0..y1, from z away."""
  layer = far.FarLayer(grid.grid.shape)
  ys = np.arange(y0, y1, 0.02)
  layer.lay(grid, np.full(len(ys), x), ys, np.full(len(ys), 0.5), np.full(len(ys), z))
  return layer


def test_a_far_wall_in_the_unknown_turns_a_plan_round_its_end():
  """THE FAILURE (s_store's slide): the plan ran straight through floor it
  had not seen into a wall the camera had seen past its map's 3 m. With the
  far layer the plan goes round the wall's end; without it, straight on."""
  g = np.full((100, 120), UNSEEN)
  plain = _Nav(g, (1.0, 2.5))
  straight = plain._plan_to(5.0, 2.5)
  across = [y for x, y in straight if 2.9 <= x <= 3.1]
  assert across and all(abs(y - 2.5) < 0.2 for y in across), "the premise: straight on"
  seen = _Nav(g, (1.0, 2.5))
  seen.layer = _wall_seen_far(seen.grid, 3.0, 1.5, 3.5)
  path = seen._plan_to(5.0, 2.5)
  across = [y for x, y in path if 2.9 <= x <= 3.1]
  assert across and all(y >= 3.5 or y <= 1.5 for y in across), "round the wall's end"


def test_the_band_is_priced_over_the_unseen_alone_and_is_never_solid():
  g = OccupancyGrid(0.0, 0.0, 6.0, 5.0, resolution=0.05)
  g.grid[:, :62] = FREE                       # seen floor up to x 3.1 m
  layer = _wall_seen_far(g, 3.0, 1.5, 3.5)
  cost = layer.costs(g.grid, 7, op.UNKNOWN_COST)
  assert cost[50, 60] == 1.0, "floor the map has seen keeps its price"
  assert cost[50, 63] == far.PRICE, "the unseen beside a far wall costs the band's price"
  assert np.isfinite(cost).all(), "never solid"
  assert cost[50, 80] == op.UNKNOWN_COST and cost[10, 63] == op.UNKNOWN_COST, "only within the inflation"
  assert np.array_equal(far.FarLayer(g.grid.shape).costs(g.grid, 7, 2.0), op.map_costs(g.grid, 7, 2.0))


def test_a_far_return_near_enough_is_the_plans_wall_with_solid_z(monkeypatch):
  monkeypatch.setattr(far, "SOLID_Z", 5.0)
  g = OccupancyGrid(0.0, 0.0, 6.0, 5.0, resolution=0.05)
  near = _wall_seen_far(g, 3.0, 1.5, 3.5, z=4.0)
  cost = near.costs(g.grid, 7, op.UNKNOWN_COST)
  assert np.isinf(cost[50, 60]) and np.isinf(cost[50, 66]), "a wall, grown"
  beyond = _wall_seen_far(g, 3.0, 1.5, 3.5, z=6.0)
  assert np.isfinite(beyond.costs(g.grid, 7, op.UNKNOWN_COST)).all(), "past it, a band"


def test_a_return_under_a_walls_height_lays_nothing_and_a_drop_forgets_all():
  g = OccupancyGrid(0.0, 0.0, 6.0, 5.0, resolution=0.05)
  layer = far.FarLayer(g.grid.shape)
  assert layer.lay(g, np.array([3.0]), np.array([2.0]), np.array([far.WALL_Z - 0.01]), np.array([6.0])) == 0
  assert layer.lay(g, np.array([3.0]), np.array([2.0]), np.array([far.WALL_Z + 0.01]), np.array([6.0])) == 1
  layer.forget()
  assert not layer.wall.any()


def test_the_lidar_plans_by_its_map_alone():
  """Under the LIDAR no far layer is built (`HumanoidMission.far` None), and
  its plan's costs are the map's."""
  assert HumanoidMission._far_costs(SimpleNamespace(far=None), np.zeros((4, 4))) is None
  assert nav.Navigator._far_costs(None, np.zeros((4, 4))) is None
  assert math.isclose(far.PRICE, 6.0)


def test_the_far_layer_rides_a_save():
  """What decides its plans comes back with the map (`kept_state`): the far
  walls, the next pass and its stream."""
  from test_camera_map import _body  # noqa: I001 -- tests/ is on sys.path
  a, b = _body(), _body()
  a.mission.far.wall[10, 12], a.mission.far.near[11, 12] = True, True
  a.mission._far_next = 12.5
  a.mission._far_rng.random(3)
  state, arrays = a.mission.kept_state()
  assert b.mission.restore_kept(state, arrays)
  assert b.mission.far.wall[10, 12] and b.mission.far.near[11, 12] and b.mission.far.wall.sum() == 1
  assert b.mission._far_next == 12.5
  assert b.mission._far_rng.random() == a.mission._far_rng.random()
