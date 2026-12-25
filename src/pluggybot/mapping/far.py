"""The depth camera's far returns as evidence for a PLAN alone (#837 lane B;
`perception.depth.DepthCamera.far`; SimNotes, "Seeing past 3 m"): where a far return met
something above `WALL_Z`, a cell its map has not seen costs a plan `PRICE` a
metre within the walls' inflation of it -- never solid, never the map's,
never the front stop's or the heading's. With `SOLID_Z` set, a wall return
that near (axial) is laid as the map's own wall for the plan instead, its
inflation never crossed, and only those past it a band."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_cdt

from pluggybot.mapping import optimistic
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH

#: A return this high over the floor is a wall's, m: the replay's (`farscore.py`).
#: ⚠ From the D435's 40 deg pitch its top ray is 11 deg under the horizon
#: (8.5 deg at the picture's corners): at 5 m it sees a wall's bottom 0.3 m.
WALL_Z = 0.30
#: What a metre through the band costs, as a floor metre is 1 and an unseen 2:
#: the replay's far6 (`farscore.py`).
PRICE = 6.0
#: A wall return nearer than this (axial) is the map's own wall for a plan, m;
#: None: none is (the replay's far6, flown first).
SOLID_Z: float | None = None


class FarLayer:
  """Every far wall return a robot has laid since its map was last dropped,
  by cell of its map's grid (`lay`), and the plan's costs with them
  (`costs`)."""

  def __init__(self, shape: tuple[int, int]) -> None:
    self.wall = np.zeros(shape, dtype=bool)
    self.near = np.zeros(shape, dtype=bool)

  def forget(self) -> None:
    self.wall[:] = False
    self.near[:] = False

  def lay(self, grid, wx: np.ndarray, wy: np.ndarray, hz: np.ndarray, z: np.ndarray) -> int:
    """Returns at (wx, wy) in the belief's world, hz over the floor, z their
    axial depth, into the grid's cells; how many walls it laid."""
    ix = np.floor((wx - grid.x_min) / grid.resolution).astype(np.int64)
    iy = np.floor((wy - grid.y_min) / grid.resolution).astype(np.int64)
    rows, cols = self.wall.shape
    w = (hz > WALL_Z) & (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    self.wall[iy[w], ix[w]] = True
    if SOLID_Z is not None:
      n = w & (z <= SOLID_Z)
      self.near[iy[n], ix[n]] = True
    return int(w.sum())

  def costs(self, planning: np.ndarray, inflation_cells: int,
            unknown_cost: float) -> np.ndarray:
    """`optimistic.map_costs` over `planning`, the far walls in: over cells
    the map has not seen, the near ones walls (`SOLID_Z`), the rest a band
    `inflation_cells` wide at `PRICE`."""
    unseen = (planning >= FREE_THRESH) & (planning <= OCC_THRESH)
    near = unseen & self.near
    if near.any():
      planning = planning.copy()
      planning[near] = OCC_THRESH + 1.0
    cost = optimistic.map_costs(planning, inflation_cells, unknown_cost)
    mark = self.wall & ~self.near
    if mark.any():
      band = ((distance_transform_cdt(~mark, metric="taxicab") <= inflation_cells)
              & unseen & ~near & np.isfinite(cost))
      cost[band] = np.maximum(cost[band], PRICE)
    return cost
