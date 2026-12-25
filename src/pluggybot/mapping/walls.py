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
RUN_RMS_M = 0.010
#: ...nor one bowed more than this over its length (the sagitta of the
#: parabola fitted along it), m: a round room's wall.
RUN_SAG_M = 0.012
#: ...nor one further off what the axes and the heading's model predict
#: than three of its standard deviations, at least GATE_MIN_RAD and at most
#: GATE_MAX_RAD (`WallHeading`).
GATE_MIN_RAD = math.radians(1.0)
GATE_MAX_RAD = math.radians(10.0)

# THE HEADING'S MODEL (`WallHeading`): the error is the gyro's offset times
# the time it turned unheld plus its scale error times its turn (MEASURED,
# round 0 of #837's lane C: fitted so, 42 walks gave back each flight's own
# drawn offset and scale at corr 0.999 and 0.997). Its prior is the part's
# datasheet (`perception/imu.py`)...
#: ...the offset left after calibration, rad/s (1 sigma: its stated bound)...
PRIOR_BIAS = math.radians(0.05)
#: ...the scale's tolerance...
PRIOR_SCALE = 0.005
#: ...and each drifts as a random walk this fast, per root second: the
#: offset with temperature (0.01 deg/s in 10 min), the scale hardly.
WALK_BIAS = math.radians(0.01) / math.sqrt(600.0)
WALK_SCALE = 1e-5
#: One run's direction, 1 sigma, rad, for a run a metre long (a longer one
#: weighs as its length): MEASURED on s_store k1's frames against the truth,
#: runs 1.5 m and longer read 0.09 deg at the median, 0.22 at p90.
RUN_SD_RAD = math.radians(0.15)
#: The heading as known from outside, 1 sigma, rad: the commissioned start
#: (a body put where it boots), a station's fix (its tags' look).
KNOWN_SD_RAD = math.radians(0.1)
FIX_SD_RAD = math.radians(1.0)
#: A belief's turn between two frames under this is the hold's, rad: still
#: at rest it turns by its rounding alone (`imu.HeadingHold`, ~1e-16).
HELD_RAD = 1e-9
#: The axes before any wall: unknown on the quarter turn, 1 sigma, rad.
AXES_SD_RAD = math.radians(45.0)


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


def judge(run: Run, axis: float | None, gate: float = GATE_MAX_RAD) -> str:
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
  turned by `turn`, rad, its walls taken), `no_axes` (no heading known yet:
  nothing can teach the axes), `no_face`, `short`, `crooked` or
  `off_axis` (the best refusal of its runs) -- the turn, the heading's
  error its walls and model read (the belief less the truth, rad, or None),
  the gate it was judged at, and its runs' verdicts."""
  why: str
  turn: float
  error: float | None
  gate: float
  verdicts: tuple[str, ...]


#: The refusals, best first: the one a frame is said to have met.
REFUSALS = ("off_axis", "crooked", "short", "no_face")


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """A small matrix product in numpy's own loop (never a BLAS product)."""
  return np.einsum("ij,jk->ik", a, b)


class WallHeading:
  """The building's axes and the heading they hold (#837), a Kalman filter
  on four numbers: the axes' direction in the world (`alpha`, on the
  quarter turn), the belief's heading error (`e`, the belief less the
  truth), and the gyro's offset and scale error left in it (`b`, `s`). The
  axes are never told: a heading known from outside (`known`: the
  commissioned start, a station's fix) sets `e` near zero, and the walls
  seen after it teach `alpha` as well as the heading allows -- and later
  walls, seen after more time and more turning, the gyro's own offset and
  scale, so the gyro carries the heading the better between walls. Each
  frame's error is turned out of the belief (and `e` with it)."""

  def __init__(self) -> None:
    #: (alpha, e, b, s) and their covariance.
    self.x = np.zeros(4)
    self.P = np.diag([AXES_SD_RAD ** 2, 0.0, PRIOR_BIAS ** 2, PRIOR_SCALE ** 2])
    #: When the heading was last known from outside, s (None: never).
    self.known_t: float | None = None
    #: The heading after the last frame's turn, and when, (rad, s): the
    #: gyro's turn and time since are what the model carries.
    self.last: tuple[float, float] | None = None
    #: Whether a wall has taught the axes yet.
    self.taught = False
    #: Every verdict, counted.
    self.counts: dict[str, int] = {}

  @property
  def axis(self) -> float | None:
    """The axes' direction in the world, rad, or None before a wall."""
    return float(self.x[0]) if self.taught else None

  def known(self, t: float, heading: float, sd: float = KNOWN_SD_RAD) -> None:
    """The heading was just set from outside to `heading`, within `sd`."""
    self.x[1] = 0.0
    self.P[1, :] = 0.0
    self.P[:, 1] = 0.0
    self.P[1, 1] = sd * sd
    self.known_t = float(t)
    self.last = (float(heading), float(t))

  def _predict(self, heading: float, t: float) -> None:
    """The model carried from the last frame: the gyro turned the belief
    `dth` and walked `dtau` of time unheld (a heading held still at rest,
    `imu.HeadingHold`, turns by nothing and gathers no offset)."""
    if self.last is None:
      self.last = (heading, t)
      return
    dth = math.remainder(heading - self.last[0], math.tau)
    dt = max(0.0, t - self.last[1])
    # ...a heading the hold kept still turned by nothing but its rounding
    dtau = dt if abs(dth) > HELD_RAD else 0.0
    F = np.eye(4)
    F[1, 2], F[1, 3] = dtau, dth
    self.x = np.einsum("ij,j->i", F, self.x)
    self.P = _mul(_mul(F, self.P), F.T)
    self.P[2, 2] += WALK_BIAS ** 2 * dt
    self.P[3, 3] += WALK_SCALE ** 2 * dt
    self.last = (heading, t)

  def gate(self) -> float:
    """How far a run may lie off what the axes and the model predict, rad."""
    sd = math.sqrt(self.P[0, 0] + 2 * self.P[0, 1] + self.P[1, 1] + RUN_SD_RAD ** 2)
    return min(max(3.0 * sd, GATE_MIN_RAD), GATE_MAX_RAD)

  def see(self, cells: np.ndarray, heading: float, t: float) -> Seen:
    """One levelled frame's face cells (`faces`), the believed heading and
    the time: the turn to believe and why."""
    found = runs(cells)
    if self.known_t is None:
      return self._said(Seen("no_axes", 0.0, None, GATE_MAX_RAD, tuple(judge(r, None) for r in found)))
    self._predict(heading, t)
    verdicts = []
    took = 0
    for r in found:
      v = judge(r, None)
      if v == "wall":
        o = heading + r.angle
        gate = self.gate() if self.taught else GATE_MAX_RAD
        y = wrap_quarter(o - self.x[0] - self.x[1])
        if self.taught and abs(y) > gate:
          v = "off_axis"
        else:
          if not self.taught:
            # ...the first wall says where the axes lie, as well as the
            # heading is known: on the quarter turn nearest the belief's
            self.x[0] = wrap_quarter(o - self.x[1])
            self.taught = True
            y = 0.0
          h = np.array([1.0, 1.0, 0.0, 0.0])
          ph = np.einsum("ij,j->i", self.P, h)
          S = float(h @ ph) + RUN_SD_RAD ** 2 / max(r.length, 0.1)
          k = ph / S
          self.x = self.x + k * y
          self.P = self.P - np.outer(k, ph)
          self.x[0] = wrap_quarter(self.x[0])
          took += 1
      verdicts.append(v)
    verdicts = tuple(verdicts)
    if not took:
      why = next((w for w in REFUSALS if w in verdicts), "no_face")
      return self._said(Seen(why, 0.0, None, self.gate(), verdicts))
    err = float(self.x[1])
    # ...the error turned out of the belief, and out of the model with it
    self.x[1] = 0.0
    self.last = (heading - err, t)
    return self._said(Seen("turned", -err, err, self.gate(), verdicts))

  def _said(self, seen: Seen) -> Seen:
    self.counts[seen.why] = self.counts.get(seen.why, 0) + 1
    return seen

  def kept_state(self) -> dict:
    return {"x": self.x.tolist(), "P": self.P.tolist(), "knownT": self.known_t,
            "last": None if self.last is None else list(self.last), "taught": self.taught,
            "counts": dict(self.counts)}

  def restore_kept(self, state: dict) -> None:
    fresh = WallHeading()
    self.x = np.array(state.get("x", fresh.x), dtype=float)
    self.P = np.array(state.get("P", fresh.P), dtype=float)
    self.known_t = state.get("knownT")
    last = state.get("last")
    self.last = None if last is None else (float(last[0]), float(last[1]))
    self.taught = bool(state.get("taught", False))
    self.counts = dict(state.get("counts", {}))
