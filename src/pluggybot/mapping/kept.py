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
               key: np.ndarray, maxed: tuple[int, ...] = ()
               ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
  """Every layer (rows, cols) moved FORWARD: each cell to its own place plus
  its shift (`sx`, `sy` cells), rounded to a cell. Where two land on one
  cell the larger `key` (the map's log-odds) wins, and every layer goes with
  the winner: a wall landing on floor stays a wall however far the shift
  steps. ⚠ Unknown (0) ranks below every cell seen: raw, it beat floor
  (below 0) and erased it. ⚠ Never read back (a cell taking what its shift points back at):
  that looks only a cell aside for a neighbour's shift, and a step of 8
  cells lost a wall whole and copied floor twice. A layer in `maxed` (its
  index) takes instead the largest of its own seen values landing there
  (unknown, 0, only where all are): a low thing under floor the grid ranks
  surer stays, or the planner's layer lost it and a plan went through it.
  Returns the layers (zero
  where nothing landed: the caller says what each reads there), where
  something landed, and the cells whose value lost a cell to a larger one
  (where they came from); a cell moved off the grid is neither."""
  rows, cols = key.shape
  iy, ix = np.mgrid[0:rows, 0:cols]
  ty = (iy + np.rint(np.broadcast_to(sy, key.shape)).astype(np.int64)).ravel()
  tx = (ix + np.rint(np.broadcast_to(sx, key.shape)).astype(np.int64)).ravel()
  src = np.flatnonzero((ty >= 0) & (ty < rows) & (tx >= 0) & (tx < cols))
  dst = ty[src] * cols + tx[src]
  rank = np.where(key == 0, -np.inf, key).ravel()
  order = np.lexsort((rank[src], dst))          # ...by cell, the largest rank last
  src, dst = src[order], dst[order]
  win = np.ones(dst.size, bool)
  win[:-1] = dst[1:] != dst[:-1]
  landed, lost = np.zeros(key.size, bool), np.zeros(key.size, bool)
  landed[dst[win]] = True
  lost[src[~win]] = True
  out = []
  for i, layer in enumerate(layers):
    moved = np.zeros_like(layer)
    if i in maxed:
      flat = layer.reshape(-1)
      best = np.full(key.size, -np.inf)
      np.maximum.at(best, dst, np.where(flat[src] == 0, -np.inf, flat[src]))
      moved.reshape(-1)[...] = np.where(np.isfinite(best), best, 0)
    else:
      moved.reshape(-1)[dst[win]] = layer.reshape(-1)[src[win]]
    out.append(moved)
  return out, landed.reshape(key.shape), lost.reshape(key.shape)


def holes(key: np.ndarray, sx: np.ndarray, sy: np.ndarray, landed: np.ndarray) -> int:
  """How many cells `move_cells` left with nothing on them whose own shift
  points back at a cell seen before the move (`key` not 0): the holes a step
  in the shift opened inside what was seen. A move's trailing edge is none
  (it points back off the grid or past what was seen), nor is any cell of a
  move in one piece."""
  rows, cols = key.shape
  iy, ix = np.mgrid[0:rows, 0:cols]
  yy = iy - np.rint(np.broadcast_to(sy, key.shape)).astype(np.int64)
  xx = ix - np.rint(np.broadcast_to(sx, key.shape)).astype(np.int64)
  ok = (yy >= 0) & (yy < rows) & (xx >= 0) & (xx < cols) & ~landed
  return int((key[yy[ok], xx[ok]] != 0).sum())
