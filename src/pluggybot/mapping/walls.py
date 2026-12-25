"""The heading from the walls the depth camera sees (#837, lane C): with no
LIDAR the belief is the legs' and the gyro's, and the gyro's offset left
after its calibration turns the heading by up to 3 deg a minute. A
building's walls are straight and square to each other, so a straight run
of a vertical face in one levelled frame says the robot's heading against
the building's axes, with no map and no matching: ⚠ an ASSUMPTION about
buildings, true of most and not of all (docs/SimNotes.md, "The heading
from the walls").

`faces` keeps what stands up in a frame, `runs` finds its straight runs,
`judge` gates each against the axes and `WallHeading` holds the axes and
says, frame by frame, the turn to believe and why it took or refused it.

Deterministic: no threads, no random draws, and no BLAS product (every sum
is numpy's own loop in a fixed order), as `scan_match`.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

#: The band a face is read in, m over the floor: over skirting and what
#: lies on the floor, under the top of the D435's view a metre out.
FACE_MIN_Z, FACE_MAX_Z = 0.25, 1.30
#: The cells a frame's points are binned into on the floor, m.
FACE_CELL_M = 0.04
#: A cell is a FACE where its points stand at least this high: a wall, a
#: cupboard's side; a table's top (3 cm thick) and a bed's are not.
FACE_RISE_M = 0.12
#: How far a face lies from the camera at most, m: the D435's range.
FACE_RANGE_M = 3.0
#: A line holds the face cells within this of it, m.
INLIER_M = 0.03
#: Collinear cells further apart than this along a line are two runs, m: a
#: door between two stretches of one wall.
RUN_GAP_M = 0.25
#: The directions searched, rad apart (over half a turn: a line has no
#: sign), and the offsets binned, m.
SEARCH_STEP_RAD = math.radians(1.0)
OFFSET_BIN_M = 0.02
#: The most runs a frame is read for.
MAX_RUNS = 4
#: THE GATES. A run shorter than this is no evidence, m...
RUN_MIN_M = 0.8
#: ...nor one of fewer cells...
RUN_MIN_CELLS = 15
#: ...nor one whose cells lie further than this off its line, RMS, m...
RUN_RMS_M = 0.012
#: ...nor one bowed more than this over its length (the sagitta of the
#: parabola fitted along it), m: a round room's wall.
RUN_SAG_M = 0.012
#: ...nor one further than this off the nearest axis, rad, once the gyro
#: has carried the heading `GATE_GROW_S`... (it grows by the part's worst
#: offset, `imu.GYRO_BIAS`, a second, to `GATE_MAX_RAD`).
GATE_RAD = math.radians(3.0)
GATE_MAX_RAD = math.radians(10.0)
GATE_RATE = math.radians(0.05)
#: A frame's runs, accepted, turn the belief by this share of what they say:
#: five frames a second, about a second's smoothing.
GAIN = 0.3
#: The axes are learnt from the runs seen within this of a heading known
#: from outside (the commissioned start, a station's fix), s: the gyro's
#: worst offset turns it 0.5 deg in that time...
LEARN_S = 10.0
#: ...from at least this many frames' runs, agreeing within LEARN_SPREAD_RAD.
LEARN_FRAMES = 5
LEARN_SPREAD_RAD = math.radians(1.0)


def wrap_quarter(a):
  """An angle wrapped to (-45, 45] deg: a direction against square axes."""
  q = math.pi / 2
  return a - q * np.round(a / q) if isinstance(a, np.ndarray) else a - q * round(a / q)


class Run(NamedTuple):
  """A straight run of face in a frame: its direction (rad, in the frame,
  in (-90, 90] deg: a line has no sign), its length, how far its cells lie
  off its line (RMS) and how far it bows (the sagitta), m, its cells and
  its middle in the frame."""
  angle: float
  length: float
  rms: float
  sag: float
  cells: int
  mid: tuple[float, float]


def faces(points: np.ndarray, eye=(0.0, 0.0)) -> np.ndarray:
  """The middles (m, 2) of the floor cells a levelled frame's points (n, 3:
  forward, left, up over the floor) stand up in by `FACE_RISE_M` or more,
  within `FACE_RANGE_M` of the eye: the frame's vertical faces."""
  if not len(points):
    return np.zeros((0, 2))
  z = points[:, 2]
  far = np.hypot(points[:, 0] - eye[0], points[:, 1] - eye[1])
  p = points[(z >= FACE_MIN_Z) & (z <= FACE_MAX_Z) & (far <= FACE_RANGE_M)]
  if not len(p):
    return np.zeros((0, 2))
  ij = np.floor(p[:, :2] / FACE_CELL_M).astype(np.int64)
  key = ij[:, 0] * 1_000_003 + ij[:, 1]
  uniq, inv = np.unique(key, return_inverse=True)
  lo = np.full(len(uniq), np.inf)
  hi = np.full(len(uniq), -np.inf)
  np.minimum.at(lo, inv, p[:, 2])
  np.maximum.at(hi, inv, p[:, 2])
  n = np.bincount(inv, minlength=len(uniq)).astype(float)
  sx = np.bincount(inv, weights=p[:, 0], minlength=len(uniq))
  sy = np.bincount(inv, weights=p[:, 1], minlength=len(uniq))
  up = (hi - lo) >= FACE_RISE_M
  return np.stack([sx[up] / n[up], sy[up] / n[up]], axis=1)


def _fit(xy: np.ndarray):
  """The total-least-squares line through cells: (direction, RMS off it,
  sagitta, length, middle)."""
  m = xy.mean(axis=0)
  d = xy - m
  sxx, syy, sxy = float(np.sum(d[:, 0] * d[:, 0])), float(np.sum(d[:, 1] * d[:, 1])), float(np.sum(d[:, 0] * d[:, 1]))
  ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
  c, s = math.cos(ang), math.sin(ang)
  u = d[:, 0] * c + d[:, 1] * s
  v = -d[:, 0] * s + d[:, 1] * c
  length = float(u.max() - u.min())
  rms = float(math.sqrt(np.sum(v * v) / len(v)))
  sag = 0.0
  if len(u) >= 5 and length > 0:
    # v = a + b u + k u^2: the bow is k (L/2)^2 over the run's own middle
    uc = u - 0.5 * (u.max() + u.min())
    A = np.stack([np.ones_like(uc), uc, uc * uc], axis=1)
    ata = np.einsum("ni,nj->ij", A, A)
    atv = np.einsum("ni,n->i", A, v)
    try:
      k = float(np.linalg.solve(ata, atv)[2])
      sag = abs(k) * (length / 2) ** 2
    except np.linalg.LinAlgError:
      sag = math.inf
  if ang <= -math.pi / 2:
    ang += math.pi
  elif ang > math.pi / 2:
    ang -= math.pi
  mid = (float(m[0] + c * 0.5 * (u.max() + u.min())), float(m[1] + s * 0.5 * (u.max() + u.min())))
  return ang, rms, sag, length, mid


def runs(cells: np.ndarray) -> list[Run]:
  """A frame's straight runs of face, longest line first: each direction
  over half a turn (`SEARCH_STEP_RAD`) bins the cells' offsets along its
  normal (`OFFSET_BIN_M`), the fullest pair of bins is a line, its cells
  within `INLIER_M` split where they part by `RUN_GAP_M`, its longest
  stretch fitted afresh; that line's cells are taken out and the next
  sought, `MAX_RUNS` at most."""
  out: list[Run] = []
  left = cells
  angs = np.arange(0.0, math.pi, SEARCH_STEP_RAD)
  nx, ny = -np.sin(angs), np.cos(angs)
  while len(out) < MAX_RUNS and len(left) >= RUN_MIN_CELLS:
    off = left[:, 0][None, :] * nx[:, None] + left[:, 1][None, :] * ny[:, None]
    lo = float(off.min())
    b = np.floor((off - lo) / OFFSET_BIN_M).astype(np.int64)
    nb = int(b.max()) + 2
    flat = (np.arange(len(angs))[:, None] * nb + b).ravel()
    hist = np.bincount(flat, minlength=len(angs) * nb).reshape(len(angs), nb).astype(float)
    pair = hist[:, :-1] + hist[:, 1:]
    i, j = np.unravel_index(int(np.argmax(pair)), pair.shape)
    if pair[i, j] < RUN_MIN_CELLS:
      break
    d0 = lo + (j + 1) * OFFSET_BIN_M
    on = np.abs(off[i] - d0) <= INLIER_M
    a = angs[i]
    if int(on.sum()) >= 3:
      # ...the line fitted afresh to its cells and its cells taken again: the
      # search's step is coarser than a long run's own direction
      a, _, _, _, (mx, my) = _fit(left[on])
      on = np.abs(-(left[:, 0] - mx) * math.sin(a) + (left[:, 1] - my) * math.cos(a)) <= INLIER_M
    u = left[on, 0] * math.cos(a) + left[on, 1] * math.sin(a)
    order = np.argsort(u, kind="stable")
    us = u[order]
    cuts = np.flatnonzero(np.diff(us) > RUN_GAP_M) + 1
    pieces = np.split(order, cuts)
    best = max(pieces, key=lambda p: (float(u[p].max() - u[p].min()), len(p)))
    pts = left[on][best]
    if len(pts) >= 3:
      ang, rms, sag, length, mid = _fit(pts)
      out.append(Run(ang, length, rms, sag, len(pts), mid))
    left = left[~on]
  return out


def judge(run: Run, axis: float | None, gate: float = GATE_RAD) -> str:
  """A run's verdict: `short`, `crooked` (off its line, or bowed), `off_axis`
  (further than `gate` from the nearest of the axes, `axis` their direction
  in the frame), else `wall`."""
  if run.length < RUN_MIN_M or run.cells < RUN_MIN_CELLS:
    return "short"
  if run.rms > RUN_RMS_M or run.sag > RUN_SAG_M:
    return "crooked"
  if axis is not None and abs(wrap_quarter(run.angle - axis)) > gate:
    return "off_axis"
  return "wall"


class Seen(NamedTuple):
  """One frame's verdict (`WallHeading.see`): `why` -- `turned` (the belief
  turned by `turn`, rad), `learnt` (the axes learnt this frame), `learning`
  (a wall seen while the heading is known, the axes not yet agreed),
  `no_axes` (none learnt, the heading not known), `no_face`, `short`,
  `crooked` or `off_axis` (the best refusal of its runs) -- the heading's
  error its walls read (the belief less the truth, rad, or None), the gate
  it was judged at, and its runs' verdicts."""
  why: str
  turn: float
  error: float | None
  gate: float
  verdicts: tuple[str, ...]


#: The refusals, best first: the one a frame is said to have met.
REFUSALS = ("off_axis", "crooked", "short", "no_face")


class WallHeading:
  """The building's axes and the heading they hold (#837). The axes are
  never told: they are learnt from the walls seen within `LEARN_S` of a
  heading known from outside (`known`: the commissioned start, a station's
  fix), and then each frame's walls, judged against them, turn the belief
  by `GAIN` of what they read. The gate round an axis grows while the gyro
  alone carries the heading (`GATE_RATE`), from `GATE_RAD` after a frame
  it took to `GATE_MAX_RAD`."""

  def __init__(self) -> None:
    #: The axes' direction in the world, rad, wrapped to a quarter turn:
    #: None until learnt.
    self.axis: float | None = None
    #: When the heading was last known from outside, s (None: never).
    self.known_t: float | None = None
    #: The learning frames' directions, rad (each frame's runs' mean).
    self.learn: list[float] = []
    #: When a frame last turned the belief (or the axes were learnt), s.
    self.took_t: float | None = None
    #: Every verdict, counted.
    self.counts: dict[str, int] = {}

  def known(self, t: float) -> None:
    """The heading was just set from outside (the commissioned start, a
    station's fix): the gate is the narrow one again, and walls seen within
    `LEARN_S` may teach the axes if none are learnt."""
    self.known_t = float(t)
    self.took_t = float(t)
    self.learn = []

  def gate(self, t: float) -> float:
    if self.took_t is None:
      return GATE_MAX_RAD
    return min(GATE_RAD + GATE_RATE * max(0.0, t - self.took_t), GATE_MAX_RAD)

  def see(self, cells: np.ndarray, heading: float, t: float) -> Seen:
    """One levelled frame's face cells (`faces`), the believed heading and
    the time: the turn to believe and why."""
    found = runs(cells)
    gate = self.gate(t)
    axis = None if self.axis is None else wrap_quarter(self.axis - heading)
    verdicts = tuple(judge(r, axis, gate) for r in found)
    good = [r for r, v in zip(found, verdicts) if v == "wall"]
    if not good:
      why = next((w for w in REFUSALS if w in verdicts), "no_face")
      return self._said(Seen(why, 0.0, None, gate, verdicts))
    w = np.array([r.length for r in good])
    if self.axis is None:
      if self.known_t is None or t - self.known_t > LEARN_S:
        return self._said(Seen("no_axes", 0.0, None, gate, verdicts))
      # ...each run's world direction on the quarter, averaged as 4x angles
      dirs = np.array([heading + r.angle for r in good])
      self.learn.append(math.atan2(float(np.sum(w * np.sin(4 * dirs))), float(np.sum(w * np.cos(4 * dirs)))) / 4)
      a = np.array(self.learn)
      mean = math.atan2(float(np.sum(np.sin(4 * a))), float(np.sum(np.cos(4 * a)))) / 4
      spread = float(np.max(np.abs(wrap_quarter(a - mean))))
      if len(a) >= LEARN_FRAMES and spread <= LEARN_SPREAD_RAD:
        self.axis = wrap_quarter(mean)
        self.took_t = float(t)
        return self._said(Seen("learnt", 0.0, 0.0, gate, verdicts))
      return self._said(Seen("learning", 0.0, None, gate, verdicts))
    # ...a run at `axis + err` in the frame is a wall at the axes' direction
    # seen from a heading `err` more than the belief's: the belief is `err`
    # ahead of the truth
    err = float(np.sum(w * wrap_quarter(np.array([r.angle for r in good]) - axis)) / np.sum(w))
    self.took_t = float(t)
    return self._said(Seen("turned", -GAIN * err, err, gate, verdicts))

  def _said(self, seen: Seen) -> Seen:
    self.counts[seen.why] = self.counts.get(seen.why, 0) + 1
    return seen

  def kept_state(self) -> dict:
    return {"axis": self.axis, "knownT": self.known_t, "learn": list(self.learn),
            "tookT": self.took_t, "counts": dict(self.counts)}

  def restore_kept(self, state: dict) -> None:
    self.axis = state.get("axis")
    self.known_t = state.get("knownT")
    self.learn = list(state.get("learn", []))
    self.took_t = state.get("tookT")
    self.counts = dict(state.get("counts", {}))
