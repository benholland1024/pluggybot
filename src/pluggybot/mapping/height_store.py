"""The height map as the store: #633's spike under the cameras' senses (#837 loop, A58), off by default.

Per 5 cm cell of the grid's own lattice it keeps the floor's height seen there (`ground`, NaN never seen)
and the lowest point seen above it in the camera's band (`bottom`, inf none), beside the grid's own
evidence. Its one rule that today's grid lacks: a FLOOR POINT IN A CELL is evidence that nothing STANDS
there (`fold`): it takes `FLOOR_VOTE` of log-odds from a cell whose `bottom` is under `STAND_Z`, never
from an overhang (the ray that saw the floor crossed that cell's column only in its lowest centimetres),
never from a cell the same frame hit in the band (#559's thin pole), and -- `only_old` -- only from a
wall last hit `FRESH_M` of walk back. The design draft and the pins are A58's (loop-1225).
"""
from __future__ import annotations

import math

import numpy as np

#: Log-odds a frame's floor takes from a cell where something was laid standing.
FLOOR_VOTE = 1.0
#: m: a thing whose lowest point seen is under this stands on the floor (a wall's lowest band point is
#: the band's own floor, 0.08 m); a table top's (0.7 m) is an overhang and keeps its evidence.
STAND_Z = 0.15


class HeightStore:
  """`ground` and `bottom` for an `OccupancyGrid`'s cells; `fold` after the grid's own fold."""

  def __init__(self, grid) -> None:
    self.grid = grid
    shape = grid.grid.shape
    self.ground = np.full(shape, np.nan, dtype=np.float16)
    self.bottom = np.full(shape, np.inf, dtype=np.float16)
    #: Cells voted down since it was built, for the instruments (never saved)
    self.votes = 0

  def fold(self, points: np.ndarray, pose, band: tuple[float, float], floor_z: float,
           wall_walk: np.ndarray | None = None, walked_m: float = 0.0, fresh_m: float = 0.0,
           only_old: bool = False, vote: float = FLOOR_VOTE) -> np.ndarray:
    """One levelled frame's points (forward, left, up off the pelvis) placed through `pose`: the band's
    lower `bottom`, the floor's set `ground` and vote down what stands there. Returns the cells voted."""
    g = self.grid
    if not len(points):
      return np.zeros(0, dtype=np.int64)
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    wx = x + c * points[:, 0] - s * points[:, 1]
    wy = y + s * points[:, 0] + c * points[:, 1]
    rows, cols = g.grid.shape
    ix = np.floor((wx - g.x_min) / g.resolution).astype(np.int64)
    iy = np.floor((wy - g.y_min) / g.resolution).astype(np.int64)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    z = points[:, 2]
    flat = iy * cols + ix
    inband = ok & (z >= band[0]) & (z <= band[1])
    floor = ok & (z < floor_z)
    hit = np.unique(flat[inband])
    np.minimum.at(self.bottom.reshape(-1), flat[inband], z[inband].astype(np.float16))
    cells, inv = np.unique(flat[floor], return_inverse=True)
    if not len(cells):
      return cells
    mean = (np.bincount(inv, weights=z[floor]) / np.bincount(inv)).astype(np.float16)
    old = self.ground.flat[cells]
    self.ground.flat[cells] = np.where(np.isnan(old), mean, (old * 0.8 + mean * 0.2).astype(np.float16))
    # ...a cell the frame hits in the band is no floor in it (#559), and the floor clears only what stands
    keep = ~np.isin(cells, hit) & (self.bottom.flat[cells] <= STAND_Z) & (g.grid.flat[cells] > -5.0)
    if only_old and wall_walk is not None:
      keep &= wall_walk.flat[cells] < walked_m - fresh_m
    voted = cells[keep]
    self.votes += len(voted)
    # ...the voted cells alone (a pass over the served house's grid is a millisecond a frame)
    g.grid.flat[voted] = np.maximum(g.grid.flat[voted] - vote, -5.0)
    return voted

  def forget(self) -> None:
    """Nothing seen (the map forgotten: a stand-up, a fix that drops it, a true death)."""
    self.ground[...] = np.nan
    self.bottom[...] = np.inf

  def restore_kept(self, arrays: dict) -> None:
    """The mission's save's arrays (`heightGround`, `heightBottom`) put back; a save without them is
    nothing seen."""
    self.forget()
    for name, mine in (("heightGround", self.ground), ("heightBottom", self.bottom)):
      if name in arrays and arrays[name].shape == mine.shape:
        mine[...] = arrays[name]
