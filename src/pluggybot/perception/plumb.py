"""Which way an upright tag faces, off one look (SimNotes, "An upright tag's
turn").

A tag small in the picture looks almost the same turned the other way, and the
detector's own rotation is either of the two turns, or a reflection with the
face to the back. A place's tag hangs plumb and a robot knows its own level:
one angle is left, the turn about the vertical, and how the tag's level edges
slope across the picture says which of the two it is.
"""

from __future__ import annotations

import math

import numpy as np

#: How far a look is doubted: each corner, px, and the robot's level, rad about
#: each level axis. MEASURED: a plumb tag's corners fit to 0.2 px (median), and
#: the level a robot believes is 0.8 deg off as it walks (median), 2.4 the most
#: read. ⚠ With the level taken as exact and limits in pixels alone, 8 turns of
#: 2,711 came out 10-57 deg wrong at a walk's error: tags near the eye's height
#: seen almost square-on.
CORNER_PX = 0.3
LEVEL_RAD = math.radians(1.0)
#: A turn is taken where its misfit is at most `MISFIT` sigmas squared (a tag
#: face up is past it, and one rolled 10 deg on its wall almost always), no other
#: turn comes within `RIVAL` of it, and its own doubt is at most `DOUBT_RAD`.
MISFIT = 9.0
RIVAL = 12.0
DOUBT_RAD = math.radians(4.0)
#: Two dips of the misfit nearer than this are one turn.
ONE_TURN_RAD = math.radians(6.0)

#: The turns tried, off the way back to the camera, `_STEP` apart: a face is
#: read only from in front of it.
_STEP = math.radians(2.0)
_TURNS = _STEP * np.arange(-45, 46)
#: The detector's corners about the tag's middle, half sides (right, down), as
#: seen from in front of it.
_SQUARE = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], dtype=float)


def plumb_turn(corners, lens, cam) -> float | None:
  """Which way an upright tag's face points, out of it: rad, in the frame `cam`
  is given in, or None where this look does not settle it.

  `corners` are the detector's four, px; `lens` its camera's (fx, fy, cx, cy);
  `cam` that camera's attitude (MuJoCo's: x right, y up, looking along its -z)
  in a frame whose z is up. ⚠ `cam` is what the robot BELIEVES, never the
  sim's. Lengths are in half sides of the tag: its size changes nothing."""
  fx, fy, cx, cy = lens
  px = np.asarray(corners, dtype=float)
  # the detector's own axes: x right, y down, z ahead
  look = np.asarray(cam, dtype=float) @ np.diag([1.0, -1.0, -1.0])
  px = _bottom_first(px, -look[2, :2])
  a, b = (px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy
  ahead = look @ (a.mean(), b.mean(), 1.0)
  turns = math.atan2(-ahead[1], -ahead[0]) + _TURNS

  s, c = np.sin(turns), np.cos(turns)
  zero, one = np.zeros_like(turns), np.ones_like(turns)
  along, out, up = (np.stack(v, axis=1)[:, None] @ look
                    for v in ((-s, c, zero), (c, s, zero), (zero, zero, one)))
  right, down = (_SQUARE[None, :, k, None] for k in (0, 1))
  plumb = right * along - down * up
  # ...and how its corners move as it rolls on its wall or leans off it: a
  # level read wrong is the same thing to one look
  rolled, leaned = -right * up - down * along, down * out

  def off_ray(v):
    return np.concatenate([a * v[..., 2] - v[..., 0], b * v[..., 2] - v[..., 1]], axis=1)
  o, i = np.zeros(4), np.ones(4)
  where = np.concatenate([np.stack([i, o, -a], 1), np.stack([o, i, -b], 1)])
  rows = np.concatenate([np.repeat(where[None], len(turns), 0),
                         -off_ray(rolled)[..., None], -off_ray(leaned)[..., None]], axis=2)
  asked = off_ray(plumb)
  held = np.diag([0.0, 0.0, 0.0, 1.0, 1.0]) / LEVEL_RAD ** 2
  # its range, by its size in the picture, then by the best fit's own
  far = 2.0 * fx / max(math.sqrt(_area(px)), 1e-6)
  for _ in range(2):
    w = (fx / far / CORNER_PX) ** 2
    fit = np.linalg.solve(w * np.einsum("nij,nik->njk", rows, rows) + held,
                          w * np.einsum("nij,ni->nj", rows, asked)[..., None])[..., 0]
    off = np.einsum("nij,nj->ni", rows, fit) - asked
    cost = w * (off ** 2).sum(axis=1) + (fit[:, 3:] ** 2).sum(axis=1) / LEVEL_RAD ** 2
    far = float(fit[int(cost.argmin()), 2])
    if far <= 0.0:
      return None
  return _settled(turns, cost)


def _settled(turns: np.ndarray, cost: np.ndarray) -> float | None:
  """The turn at the misfit's lowest dip, where that is one a look settles."""
  dips = []
  for k in 1 + np.flatnonzero((cost[1:-1] <= cost[:-2]) & (cost[1:-1] < cost[2:])):
    bend = cost[k - 1] - 2.0 * cost[k] + cost[k + 1]
    tilt = cost[k - 1] - cost[k + 1]
    dips.append((cost[k] - tilt ** 2 / (8.0 * bend),
                 turns[k] + _STEP * tilt / (2.0 * bend), _STEP * math.sqrt(2.0 / bend)))
  if not dips:
    return None
  misfit, turn, doubt = min(dips)
  if misfit > MISFIT or doubt > DOUBT_RAD:
    return None
  if any(abs(t - turn) > ONE_TURN_RAD and m - misfit < RIVAL for m, t, _ in dips):
    return None
  return math.remainder(float(turn), 2.0 * math.pi)


def _bottom_first(px: np.ndarray, down: np.ndarray) -> np.ndarray:
  """The corners in `_SQUARE`'s order as the tag HANGS, whichever way up it is
  drawn on its plate: its lowest side in the picture is its bottom."""
  down = down / max(float(np.linalg.norm(down)), 1e-9)
  asked = _SQUARE @ np.array([[down[1], -down[0]], down])
  rel = px - px.mean(axis=0)
  return np.roll(px, -max(range(4), key=lambda k: float((np.roll(rel, -k, axis=0) * asked).sum())),
                 axis=0)


def _area(px: np.ndarray) -> float:
  x, y = px[:, 0], px[:, 1]
  return 0.5 * abs(float(np.dot(np.roll(x, 1), y) - np.dot(x, np.roll(y, 1))))
