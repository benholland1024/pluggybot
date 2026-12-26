"""A map kept at a station's fix (#837 lane C): with no LIDAR the robot
cannot fill a dropped map again as it walks, so a fix that moves the belief
keeps the map -- as it lies, moved as one piece, or each cell by its share of
the fix (`HumanoidMission.keep_map`; docs/SimNotes.md, "A station's fix keeps
the camera robot's map")."""

from __future__ import annotations

import numpy as np

#: How a fix keeps the map (`HumanoidMission.fix_keeps`): `drop` it as the
#: LIDAR's does, leave it as it `lies`, move it as one piece (`whole`), or
#: move each cell by its `share` of the fix.
KEEPS = ("drop", "lies", "whole", "share")


def shares(walk: np.ndarray, walls: np.ndarray, since: float, now: float) -> np.ndarray:
  """Each cell's share of a fix's move (rows, cols), within 0 and 1: a wall
  cell's is the walk it was last hit at (`walk`, `HumanoidMission.
  wall_walk`) past the walk at which the place was last known (`since`: the
  start or the last fix), over the walk since then (`now - since`) -- the
  legs' error grows along the walk from nothing where the place was known,
  so a wall laid just before the fix carries all of its error and one laid
  just after the last none. ⚠ An ASSUMPTION of the drift's shape: a straight
  line in the walk. A cell that is no wall (floor, unknown) takes its
  nearest wall's: the floor beside a wall was seen in the frames that laid
  it. No wall at all: nothing moves."""
  from scipy import ndimage
  have = walls & np.isfinite(walk)
  out = np.zeros(walk.shape, dtype=np.float64)
  if not have.any():
    return out
  span = max(float(now) - float(since), 1e-9)
  own = np.clip((walk.astype(np.float64) - float(since)) / span, 0.0, 1.0)
  _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
  return own[iy, ix]


def move_cells(layers: list[np.ndarray], sx: np.ndarray, sy: np.ndarray,
               key: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
  """Every layer (rows, cols) moved by (`sx`, `sy`) cells, read by LOOKING
  BACK: a cell takes the value at its own place less its shift, rounded to
  a cell, so none is left empty inside what moved. Where a neighbour's
  shift rounds otherwise (a step in the shift), the largest `key` (the
  map's log-odds) of those reads wins: a wall one cell thick stays one wall,
  thickened by a cell at the step, never broken. Every layer is read from
  the source that won. Returns them, and whether that source lay on the
  grid (off it, the caller says what each layer reads). Lane C's round 3
  (`loop-cam-walls` b5e8f456), as built there."""
  rows, cols = key.shape
  iy, ix = np.mgrid[0:rows, 0:cols]
  rx = np.rint(np.broadcast_to(sx, key.shape)).astype(np.int64)
  ry = np.rint(np.broadcast_to(sy, key.shape)).astype(np.int64)
  best = np.full(key.shape, -np.inf)
  src_y, src_x, valid = iy.copy(), ix.copy(), np.zeros(key.shape, bool)
  for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
    ny, nx = np.clip(iy + dy, 0, rows - 1), np.clip(ix + dx, 0, cols - 1)
    yy, xx = iy - ry[ny, nx], ix - rx[ny, nx]
    ok = (yy >= 0) & (yy < rows) & (xx >= 0) & (xx < cols)
    v = np.where(ok, key[np.clip(yy, 0, rows - 1), np.clip(xx, 0, cols - 1)], -np.inf)
    win = v > best
    best = np.where(win, v, best)
    src_y, src_x, valid = np.where(win, yy, src_y), np.where(win, xx, src_x), np.where(win, ok, valid)
  sy_, sx_ = np.clip(src_y, 0, rows - 1), np.clip(src_x, 0, cols - 1)
  return [layer[sy_, sx_].astype(layer.dtype, copy=False) for layer in layers], valid
