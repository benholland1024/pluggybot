"""The heading from the walls the depth camera sees (#837, lane C): with no
LIDAR the belief is the legs' and the gyro's, and the gyro's offset left
after its calibration turns the heading by up to 3 deg a minute. A
building's walls are straight and square to each other, so a straight run
of a vertical face in one levelled frame says the robot's heading against
the building's axes, with no map and no matching: ⚠ an ASSUMPTION about
buildings, true of most and not of all (docs/SimNotes.md, "The heading
from the walls").

`faces` keeps what stands up in a frame, `runs` finds its straight runs,
`judge` gates each against the part's own noise and the axes, and
`WallHeading` holds the axes and says, frame by frame, the turn to believe
and why it took or refused it.

Deterministic: no threads, no random draws, and no BLAS product (every sum
is numpy's own loop in a fixed order), as `scan_match`.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from pluggybot.perception.depth import NOISE_K, SHEET_BIAS_K
from pluggybot.perception.imu import BIAS_MAX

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
#: A line holds the face cells within this of it, m, or within
#: `INLIER_SDS` of the part's noise across it where that is wider.
INLIER_M = 0.03
INLIER_SDS = 2.5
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
#: ...but one this long is a wall as it stands with its plug in, m, where no
#: longer one is seen: the balancer creeps the body round on the charger, 10-19
#: deg in 25 min, until all it has in view is half a metre of the wall its
#: station hangs on (0.52-0.69 m, within 0.21 deg of the axes all the while).
#: Within `GATE_MIN_RAD` alone, however wide the gate: further off it is short,
#: and opens no doubt...
PLUGGED_RUN_M = 0.5
#: ...nor one of fewer cells...
RUN_MIN_CELLS = 15
#: The axes are taught by no run shorter than this, m: a 0.84 m run read
#: 3.3 deg off them (round 1's first form, p_lab_from_store k0, the store's
#: dividing wall's end), and every wall after was refused against it.
TEACH_MIN_M = 1.5
#: ...nor one whose points lie further off its line than the part's noise
#: explains (`Run.excess`, RMS, m: the share of their scatter the noise
#: model leaves over)...
RUN_RMS_M = 0.008
#: ...nor one bowed more than this over its length (the sagitta of the
#: parabola fitted along it, m) past three of the bow's own standard error:
#: a round room's wall...
RUN_SAG_M = 0.012
#: ...nor one further off what the axes and the heading's model predict
#: than three of its standard deviations, at least GATE_MIN_RAD and at most
#: GATE_MAX_RAD (`WallHeading`)...
GATE_MIN_RAD = math.radians(1.0)
GATE_MAX_RAD = math.radians(10.0)
#: ...and a frame whose runs disagree with each other, on the quarter turn,
#: by more than three of their joint standard deviations, at least this,
#: is refused whole (`disagree`): one of them is no wall of the building.
DISAGREE_MIN_RAD = math.radians(1.0)
#: THE DOUBT. Frames whose walls all agree with each other and none with
#: what the axes and the model predict, refused (`off_axis`) for this long
#: running, at least `DOUBT_FRAMES` of them within `DOUBT_SPREAD_RAD` of
#: their median, say the belief is wrong: the model's error is opened to
#: take them (`WallHeading.see`). MEASURED in a made scene: a 3 deg face
#: alone after a 30 s gap turned the belief 3 deg, and the room's true walls
#: were refused for the next 60 s without it. Running: two of them further
#: apart than `DOUBT_S` are two doubts; and a doubt that has run its length
#: further off than the widest gate can open to is ended, never kept
#: growing (a slanted wall stood before for an hour).
DOUBT_S = 3.0
DOUBT_FRAMES = 10
DOUBT_SPREAD_RAD = math.radians(1.0)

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
#: weighs as its length), over its fit's own: MEASURED on s_store k1's
#: frames against the truth, runs 1.5 m and longer read 0.09 deg at the
#: median, 0.22 at p90.
RUN_SD_RAD = math.radians(0.15)
#: The heading as known from outside, 1 sigma, rad: the commissioned start
#: (a body put where it boots), a station's fix (its tags' look).
KNOWN_SD_RAD = math.radians(0.1)
FIX_SD_RAD = math.radians(1.0)
#: A belief's turn between two frames under this is the hold's, rad: still
#: at rest it turns by its rounding alone (`imu.HeadingHold`, ~1e-16). ⚠ Met
#: only where a robot's frames fall ON its odometry's ticks, one place of five
#: that it keeps until an arm's move (every held pair of six drawer flights);
#: between two ticks a frame reads the gyro's turn since the last, ~1e-5 (1 of
#: 22,047 held pairs of three charges was under this). So no rule may rest on
#: it alone: a plain rest and a plug in are told by their own words
#: (`see(held=, plugged=)`).
HELD_RAD = 1e-9
#: The axes before any wall: unknown on the quarter turn, 1 sigma, rad.
AXES_SD_RAD = math.radians(45.0)
# THE UNIT'S OWN BIAS (`WallHeading(unit=True)`, C101; SimNotes, "The D435's
# bias, learnt from the walls"): a reading z + b z^2 turns a wall seen off
# to one side, and by how much hangs on where it is seen, so walls seen at
# several offsets tell b from a heading's error.
#: ...before any wall, 1 sigma, 1/m: the sheet bounds it either way at two
#: of these; its sign is told by nothing...
PRIOR_UNIT = SHEET_BIAS_K / 2
#: ...and one run's error counted once in this many frames (5 s of them):
#: frames of one wall share it. Counted every frame, the estimate's sd fell
#: to 0.0001 while it stood 0.0004-0.0022 off (three flights replayed).
RUN_FRAMES = 25.0
#: ...and none of them while the robot stands where it last learnt of it: it
#: learns again once it has walked this far (m; a frame's walk is 0.06-0.1)
#: or turned this far. The heading hold is no word of a rest: it begins 30 s
#: after a stop, and never with a hand out.
VIEW_M = 0.05
VIEW_RAD = math.radians(2.0)
#: Where the eye stands over the floor when its caller does not say, m.
EYE_Z_M = 1.26


def wrap_quarter(a):
  """An angle wrapped to (-45, 45] deg: a direction against square axes."""
  q = math.pi / 2
  return a - q * np.round(a / q) if isinstance(a, np.ndarray) else a - q * round(a / q)


class Faces(NamedTuple):
  """A frame's vertical faces (`faces`): the middles of its face cells
  (m, 2), each cell's noise across the floor (m, 2: the part's sigma along
  its rays, horizontal, as a vector along them), and the points the cells
  hold (k, 2), which cell each is in, and each one's noise likewise; and
  where each point goes for a unit of the camera's bias, across the floor
  (k, 2, m per 1/m: `faces`' `axis`), or None where nobody asked."""
  cells: np.ndarray
  cray: np.ndarray
  pts: np.ndarray
  of: np.ndarray
  ray: np.ndarray
  bow: np.ndarray | None = None

  def __len__(self) -> int:
    return len(self.cells)


class Run(NamedTuple):
  """A straight run of face in a frame: its direction (rad, in the frame,
  in (-90, 90] deg: a line has no sign), its length, how far its points lie
  off its line (RMS) and how much of that the part's noise leaves over
  (`excess`), how far it bows (the sagitta) and that bow's standard error,
  m, its cells, its middle in the frame, and its direction's standard
  deviation from its own fit, rad; and how far a unit of the camera's bias
  turns it, rad per 1/m, off its own points (`Faces.bow`)."""
  angle: float
  length: float
  rms: float
  sag: float
  cells: int
  mid: tuple[float, float]
  excess: float = 0.0
  sag_se: float = 0.0
  sd: float = 0.0
  lean: float = 0.0


def faces(points: np.ndarray, eye=(0.0, 0.0, EYE_Z_M), noise_k: float = NOISE_K,
          noise_frac: float = 0.0, axis=None) -> Faces:
  """The floor cells a levelled frame's points (n, 3: forward, left, up
  over the floor) stand up in by `FACE_RISE_M` or more, within
  `FACE_RANGE_M` of the eye (`eye`: forward, left, up): the frame's vertical
  faces, with the part's noise along each ray (`noise_k` t^2 + `noise_frac`
  t at t m, `perception.depth`'s model -- its bound: off the axis a ray's
  is less). `axis`: the way the camera looks, in the same frame, where its
  bias is to be learnt (`Faces.bow`: a point moves along its ray by its
  axial depth squared, times the bias)."""
  none = Faces(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, np.int64), np.zeros((0, 2)))
  if not len(points):
    return none
  ex, ey = float(eye[0]), float(eye[1])
  ez = float(eye[2]) if len(eye) > 2 else EYE_Z_M
  z = points[:, 2]
  far = np.hypot(points[:, 0] - ex, points[:, 1] - ey)
  p = points[(z >= FACE_MIN_Z) & (z <= FACE_MAX_Z) & (far <= FACE_RANGE_M)]
  if not len(p):
    return none
  ij = np.floor(p[:, :2] / FACE_CELL_M).astype(np.int64)
  key = ij[:, 0] * 1_000_003 + ij[:, 1]
  uniq, inv = np.unique(key, return_inverse=True)
  lo = np.full(len(uniq), np.inf)
  hi = np.full(len(uniq), -np.inf)
  np.minimum.at(lo, inv, p[:, 2])
  np.maximum.at(hi, inv, p[:, 2])
  up = (hi - lo) >= FACE_RISE_M
  if not up.any():
    return none
  dx, dy, dz = p[:, 0] - ex, p[:, 1] - ey, p[:, 2] - ez
  t = np.sqrt(dx * dx + dy * dy + dz * dz)
  sig = noise_k * t * t + noise_frac * t                      # sigma along the ray, m
  ray = np.stack([sig * dx / np.maximum(t, 1e-6), sig * dy / np.maximum(t, 1e-6)], axis=1)
  n = np.bincount(inv, minlength=len(uniq)).astype(float)
  cx = np.bincount(inv, weights=p[:, 0], minlength=len(uniq)) / n
  cy = np.bincount(inv, weights=p[:, 1], minlength=len(uniq)) / n
  rx = np.bincount(inv, weights=ray[:, 0], minlength=len(uniq)) / n
  ry = np.bincount(inv, weights=ray[:, 1], minlength=len(uniq)) / n
  idx = np.full(len(uniq), -1, np.int64)
  idx[up] = np.arange(int(up.sum()))
  keep = up[inv]
  bow = None
  if axis is not None:
    axial = (dx * float(axis[0]) + dy * float(axis[1]) + dz * float(axis[2]))[keep]
    bow = np.stack([dx[keep] * axial, dy[keep] * axial], axis=1)
  return Faces(np.stack([cx[up], cy[up]], axis=1), np.stack([rx[up], ry[up]], axis=1),
               p[keep, :2].copy(), idx[inv[keep]], ray[keep], bow)


def _fit(xy: np.ndarray):
  """The total-least-squares line through points: (direction, RMS off it,
  sagitta, length, middle, the sagitta's standard error, the direction's
  standard deviation, the residuals). ⚠ Bare: with the part's noise along
  the rays taken out of the scatter first, the heading locked out at the
  datasheet's 2 % (s_store k1's frames: 7 % of frames taken, against 56 %
  bare; SimNotes, "The heading from the walls")."""
  m = xy.mean(axis=0)
  d = xy - m
  sxx, syy, sxy = float(np.sum(d[:, 0] * d[:, 0])), float(np.sum(d[:, 1] * d[:, 1])), float(np.sum(d[:, 0] * d[:, 1]))
  ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
  c, s = math.cos(ang), math.sin(ang)
  u = d[:, 0] * c + d[:, 1] * s
  v = -d[:, 0] * s + d[:, 1] * c
  length = float(u.max() - u.min())
  ss = float(np.sum(v * v))
  rms = float(math.sqrt(ss / len(v)))
  spread = float(np.sum(u * u))
  sd = math.sqrt(ss / max(len(v) - 2, 1) / spread) if spread > 0 else math.inf
  sag, sag_se = 0.0, 0.0
  if len(u) >= 5 and length > 0:
    # v = a + b u + k u^2: the bow is k (L/2)^2 over the run's own middle
    uc = u - 0.5 * (u.max() + u.min())
    A = np.stack([np.ones_like(uc), uc, uc * uc], axis=1)
    ata = np.einsum("ni,nj->ij", A, A)
    atv = np.einsum("ni,n->i", A, v)
    try:
      coef = np.linalg.solve(ata, atv)
      r = v - np.einsum("ni,i->n", A, coef)
      var_k = float(np.sum(r * r)) / max(len(v) - 3, 1) * float(np.linalg.inv(ata)[2, 2])
      sag = abs(float(coef[2])) * (length / 2) ** 2
      sag_se = math.sqrt(max(var_k, 0.0)) * (length / 2) ** 2
    except np.linalg.LinAlgError:
      sag = math.inf
  if ang <= -math.pi / 2:
    ang += math.pi
  elif ang > math.pi / 2:
    ang -= math.pi
  mid = (float(m[0] + c * 0.5 * (u.max() + u.min())), float(m[1] + s * 0.5 * (u.max() + u.min())))
  return ang, rms, sag, length, mid, sag_se, sd, v


def _lean(xy: np.ndarray, bow: np.ndarray, a: float) -> float:
  """How far a unit of the camera's bias turns the line at `a` through these
  points, rad per 1/m: the slope along it of what the bias moves them
  across it."""
  c, s = math.cos(a), math.sin(a)
  u = (xy[:, 0] - xy[:, 0].mean()) * c + (xy[:, 1] - xy[:, 1].mean()) * s
  spread = float(np.sum(u * u))
  return float(np.sum(u * (bow[:, 1] * c - bow[:, 0] * s))) / spread if spread > 0 else 0.0


def _band(f: Faces, idx: np.ndarray, a: float) -> np.ndarray:
  """How far off a line at `a` each of the cells `idx` may lie: `INLIER_M`,
  or `INLIER_SDS` of the part's noise across the line where that is wider."""
  across = np.abs(-f.cray[idx, 0] * math.sin(a) + f.cray[idx, 1] * math.cos(a))
  return np.maximum(INLIER_M, INLIER_SDS * across)


def runs(f: Faces) -> list[Run]:
  """A frame's straight runs of face, longest line first: each direction
  over half a turn (`SEARCH_STEP_RAD`) bins the cells' offsets along its
  normal (`OFFSET_BIN_M`), the fullest pair of bins is a line, its cells
  within `_band` split where they part by `RUN_GAP_M`, and its longest
  stretch's POINTS fitted afresh and judged against the part's noise
  across it; that line's cells are taken out and the next sought,
  `MAX_RUNS` at most."""
  out: list[Run] = []
  left = np.arange(len(f.cells))
  angs = np.arange(0.0, math.pi, SEARCH_STEP_RAD)
  nx, ny = -np.sin(angs), np.cos(angs)
  owner = np.zeros(len(f.cells), bool)
  while len(out) < MAX_RUNS and len(left) >= RUN_MIN_CELLS:
    xy = f.cells[left]
    off = xy[:, 0][None, :] * nx[:, None] + xy[:, 1][None, :] * ny[:, None]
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
    a = float(angs[i])
    on = np.abs(off[i] - d0) <= _band(f, left, a)
    if int(on.sum()) >= 3:
      # ...the line fitted afresh to its cells and its cells taken again: the
      # search's step is coarser than a long run's own direction
      a, _, _, _, (mx, my), _, _, _ = _fit(xy[on])
      on = np.abs(-(xy[:, 0] - mx) * math.sin(a) + (xy[:, 1] - my) * math.cos(a)) <= _band(f, left, a)
    u = xy[on, 0] * math.cos(a) + xy[on, 1] * math.sin(a)
    order = np.argsort(u, kind="stable")
    cuts = np.flatnonzero(np.diff(u[order]) > RUN_GAP_M) + 1
    pieces = np.split(order, cuts)
    best = max(pieces, key=lambda p: (float(u[p].max() - u[p].min()), len(p)))
    cells = left[on][best]
    if len(cells) >= 3:
      owner[:] = False
      owner[cells] = True
      mine = owner[f.of]
      pts = f.pts[mine]
      ang, rms, sag, length, mid, sag_se, sd, v = _fit(pts)
      # ...and what the part's noise explains of the points' scatter across it
      across = -f.ray[mine, 0] * math.sin(ang) + f.ray[mine, 1] * math.cos(ang)
      excess = math.sqrt(max(0.0, float(np.mean(v * v)) - float(np.mean(across * across))))
      lean = 0.0 if f.bow is None else _lean(pts, f.bow[mine], ang)
      out.append(Run(ang, length, rms, sag, len(cells), mid, excess, sag_se, sd, lean))
    left = left[~on]
  return out


def judge(run: Run, axis: float | None, gate: float = GATE_MAX_RAD, least: float = RUN_MIN_M) -> str:
  """A run's verdict: `short` (of `least`, m), `crooked` (off its line past
  the part's noise, or bowed past its own error), `off_axis` (further than
  `gate` from the nearest of the axes, `axis` their direction in the frame),
  else `wall`."""
  if run.length < least or run.cells < RUN_MIN_CELLS:
    return "short"
  if run.excess > RUN_RMS_M or run.sag > RUN_SAG_M + 3.0 * run.sag_se:
    return "crooked"
  if axis is not None and abs(wrap_quarter(run.angle - axis)) > gate:
    return "off_axis"
  return "wall"


class Seen(NamedTuple):
  """One frame's verdict (`WallHeading.see`): `why` -- `turned` (the belief
  turned by `turn`, rad, its walls taken), `no_axes` (no heading known yet:
  nothing can teach the axes), `no_face`, `short`, `crooked`, `off_axis` or
  `disagree` (the best refusal of its runs) -- the turn, the heading's
  error its walls and model read (the belief less the truth, rad, or None),
  the gate it was judged at, its runs' verdicts, the longest wall it took, m,
  and the runs as the frame gave them."""
  why: str
  turn: float
  error: float | None
  gate: float
  verdicts: tuple[str, ...]
  length: float = 0.0
  runs: tuple[Run, ...] = ()


#: The refusals, best first: the one a frame is said to have met.
REFUSALS = ("disagree", "off_axis", "crooked", "short", "no_face")


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """A small matrix product in numpy's own loop (never a BLAS product)."""
  return np.einsum("ij,jk->ik", a, b)


class WallHeading:
  """The building's axes and the heading they hold (#837), a Kalman filter
  on four numbers: the axes' direction in the world (`alpha`, on the
  quarter turn), the belief's heading error (`e`, the belief less the
  truth), and the gyro's offset and scale error left in it (`b`, `s`). The
  axes are never told: a heading known from outside (`known`: the
  commissioned start; `fixed`: a station's fix) sets `e`, and the walls
  seen after it teach `alpha` as well as the heading allows -- and later
  walls, seen after more time and more turning, the gyro's own offset and
  scale, so the gyro carries the heading the better between walls. Each
  frame's error is turned out of the belief (and `e` with it). What a
  stand-up and a true death forget is `forget`'s.

  `unit`: a fifth number, the depth camera's own bias (`PRIOR_UNIT`, 1/m),
  which each run reads through its `lean` beside the heading's error: asked
  only where the stack is told a camera noisier than the part's
  (`HumanoidMission`). One wall at one offset cannot tell the two apart,
  and leaves it where it was."""

  def __init__(self, unit: bool = False) -> None:
    #: (alpha, e, b, s), and with `unit` the camera's bias; their covariance.
    self.x = np.zeros(5 if unit else 4)
    self.P = np.diag([AXES_SD_RAD ** 2, 0.0, PRIOR_BIAS ** 2, PRIOR_SCALE ** 2, PRIOR_UNIT ** 2][:len(self.x)])
    #: When the heading was last known from outside, s (None: never).
    self.known_t: float | None = None
    #: The heading after the last frame's turn, and when, (rad, s): the
    #: gyro's turn and time since are what the model carries.
    self.last: tuple[float, float] | None = None
    #: When the heading was last put right, by a wall taken or a word from
    #: outside, s: what the belief is off by since is what the gyro ran on.
    self.right_t = -math.inf
    #: Whether a wall has taught the axes yet.
    self.taught = False
    #: Every verdict, counted.
    self.counts: dict[str, int] = {}
    #: The frames refused `off_axis` since a wall was last taken, each with
    #: what its walls said against the prediction, (t, rad): `DOUBT_S`.
    self.doubts: list[tuple[float, float]] = []
    #: With `unit`: where the robot last learnt of the bias (x, y, heading).
    self.unit_at: tuple[float, float, float] | None = None
    #: The heading hold's offset (`imu.HeadingHold.bias`, rad/s) as the last
    #: frame found it (None: not yet): the model's offset is what it leaves.
    self.hold_bias: float | None = None

  @property
  def axis(self) -> float | None:
    """The axes' direction in the world, rad, or None before a wall."""
    return float(self.x[0]) if self.taught else None

  @property
  def unit_bias(self) -> tuple[float, float] | None:
    """The depth camera's bias as its walls tell it and its standard
    deviation, 1/m; None where it is not asked for."""
    return None if len(self.x) < 5 else (float(self.x[4]), math.sqrt(max(float(self.P[4, 4]), 0.0)))

  def known(self, t: float, heading: float, sd: float = KNOWN_SD_RAD) -> None:
    """The heading was just set from outside to `heading`, within `sd`."""
    self.x[1] = 0.0
    self.P[1, :] = 0.0
    self.P[:, 1] = 0.0
    self.P[1, 1] = sd * sd
    self.known_t = self.right_t = float(t)
    self.last = (float(heading), float(t))
    self.doubts = []                      # ...doubted against what it no longer predicts

  def fixed(self, t: float, before: float, after: float, sd: float = FIX_SD_RAD) -> bool:
    """A station's fix moved the belief's heading from `before` to `after`
    (the station's, within `sd`): what the walls held is weighed against
    it, and the belief left at `after`. A fix further from what the axes
    and the model held than three of their joint standard deviations says
    the axes were wrong -- the commissioned station outranks them -- and
    they are forgotten, to be taught again from the next wall. Returns
    whether the axes were kept."""
    if self.known_t is None:
      self.known(t, after, sd)
      return True
    self._predict(before, t)
    z = math.remainder(before - after, math.tau)  # the error the station says the belief had
    S = float(self.P[1, 1]) + sd * sd
    innov = z - float(self.x[1])
    kept = not self.taught or abs(innov) <= 3.0 * math.sqrt(S)
    if not kept:
      # ...and what the walls taught of the gyro's offset doubted with them,
      # as `_doubt` doubts it: a heading off by more than the model allowed
      # is mostly a wrong offset
      pb = max(float(self.P[2, 2]), PRIOR_BIAS ** 2)
      self.forget()
      self.known(t, after, sd)
      self.P[2, :] = 0.0
      self.P[:, 2] = 0.0
      self.P[2, 2] = pb
      self._doubt_unit()
      return False
    k = self.P[:, 1] / S
    self.x = self.x + k * innov
    self.P = self.P - np.outer(k, self.P[1, :])
    # ...and the belief moved to `after`: its error moves with it
    self.x[1] -= z
    self.x[0] = wrap_quarter(self.x[0])
    self.known_t = self.right_t = float(t)
    self.last = (float(after), float(t))
    self.doubts = []
    return True

  def forget(self, parts: bool = False) -> None:
    """The building's axes forgotten (a stand-up, a true death: knowledge of
    the world, gone with the map), and with `parts` (a true death: a new
    robot) the gyro's offset and scale too, and the camera's bias, back to the
    datasheets'."""
    self.taught = False
    self.doubts = []
    self.x[0] = 0.0
    self.P[0, :] = 0.0
    self.P[:, 0] = 0.0
    self.P[0, 0] = AXES_SD_RAD ** 2
    if parts:
      self.x[2:] = 0.0
      self.P[2:, :] = 0.0
      self.P[:, 2:] = 0.0
      self.P[2, 2], self.P[3, 3] = PRIOR_BIAS ** 2, PRIOR_SCALE ** 2
      if len(self.x) > 4:
        self.P[4, 4] = PRIOR_UNIT ** 2
        self.unit_at = None
      self.hold_bias = None               # ...what the hold leaves, from the next frame

  def held(self, bias: float) -> None:
    """The heading hold's offset as this frame finds it (`imu.HeadingHold.
    bias`, rad/s): what it learnt since the last frame -- at a rest, settled
    -- comes off the model's offset, which is what the hold leaves. Kept,
    the walls' offset counted the hold's again, and the next walls after a
    gap were refused by the turn it predicted."""
    if self.hold_bias is not None:
      self.x[2] -= bias - self.hold_bias
    self.hold_bias = float(bias)

  def _predict(self, heading: float, t: float, held: bool = False, plugged: bool = False) -> None:
    """The model carried from the last frame: the gyro turned the belief
    `dth` and walked `dtau` of time.

    ⚠ Between the odometry's ticks a heading the hold keeps still gathers the
    offset left all the same (`HELD_RAD`): the error reckoned grows by it
    while the belief turns by nothing. `plugged`, its plug in: that is right,
    what the hold learnt there is the body's own creep, so time passes
    whatever the heading does -- on the ticks none did, its walls taught it
    nothing of the creep, and 25 minutes ended up to 7.6 deg off. `held`, a
    plain rest: the body stands, so the error stays within `GATE_MIN_RAD`, or
    what it was, and only the gate widens. Gathered for 20 min to 2 h with no
    wall in view, it was past the widest gate (0.0086 to 0.0015 deg/s of
    offset wrong) and the true walls refused until the next charge; after
    three hours the first was taken, a quarter turn off."""
    if self.last is None:
      self.last = (heading, t)
      return
    dth = math.remainder(heading - self.last[0], math.tau)
    dt = max(0.0, t - self.last[1])
    # ...a heading the hold kept still turned by nothing but its rounding
    dtau = dt if plugged or abs(dth) > HELD_RAD else 0.0
    F = np.eye(len(self.x))
    F[1, 2], F[1, 3] = dtau, dth
    most = max(abs(float(self.x[1])), GATE_MIN_RAD)
    self.x = np.einsum("ij,j->i", F, self.x)
    if held:
      self.x[1] = min(max(float(self.x[1]), -most), most)
    self.P = _mul(_mul(F, self.P), F.T)
    self.P[2, 2] += WALK_BIAS ** 2 * dt
    self.P[3, 3] += WALK_SCALE ** 2 * dt
    self.last = (heading, t)

  def gate(self, lean: float = 0.0) -> float:
    """How far a run may lie off what the axes and the model predict, rad:
    wider by what is not known of the camera's bias, for a run it leans."""
    var = self.P[0, 0] + 2 * self.P[0, 1] + self.P[1, 1] + RUN_SD_RAD ** 2
    if len(self.x) > 4:
      var += 2 * lean * (self.P[0, 4] + self.P[1, 4]) + lean * lean * self.P[4, 4]
    sd = math.sqrt(max(var, 0.0))
    return min(max(3.0 * sd, GATE_MIN_RAD), GATE_MAX_RAD)

  def see(self, f: Faces, heading: float, t: float, at: tuple[float, float] | None = None,
          doubting: bool = True, least: float = RUN_MIN_M, held: bool = False, plugged: bool = False) -> Seen:
    """One levelled frame's faces (`faces`), the believed heading and the
    time: the turn to believe and why. `at`: where the robot believes it
    stands, m, for what it learns of its camera (None: a new place each
    frame). `doubting`: whether its refusals may open the doubt (`_doubt`);
    a look at a hand's work may not (`HumanoidMission._hold_step`), where
    one slanted face can be all there is to see for minutes. `least`: how
    long a run is a wall, m (`PLUGGED_RUN_M`). `held`: whether the heading is
    held still at a plain rest; `plugged`: whether its plug is in (`_predict`)."""
    raw = found = tuple(runs(f))
    unit = len(self.x) > 4
    share = RUN_FRAMES if unit else 1.0
    if self.known_t is None:
      return self._said(Seen("no_axes", 0.0, None, GATE_MAX_RAD, tuple(judge(r, None) for r in found), runs=raw))
    # ...a robot that stands sees one view again and again, its camera's
    # fixed pattern with it: nothing more is learnt of the camera there
    was = self.unit_at
    still = (unit and at is not None and was is not None and math.hypot(at[0] - was[0], at[1] - was[1]) < VIEW_M
             and abs(math.remainder(heading - was[2], math.tau)) < VIEW_RAD)
    self._predict(heading, t, held, plugged)
    gate = self.gate() if self.taught else GATE_MAX_RAD
    verdicts = [judge(r, None, least=least) for r in found]
    # ...each wall's direction against the axes as predicted, and its weight
    base = float(self.x[0] + self.x[1]) if self.taught else None
    if unit:
      # ...as the camera's bias, as known before this frame, turned it
      found = [r._replace(angle=r.angle - r.lean * float(self.x[4])) for r in found]
    b0 = float(self.x[4]) if unit else 0.0
    cand, wide = [], []
    for n, (r, v) in enumerate(zip(found, verdicts)):
      if v != "wall":
        continue
      o = heading + r.angle
      ref = base if base is not None else heading + found[next(i for i, w in enumerate(verdicts) if w == "wall")].angle
      y = wrap_quarter(o - ref)
      # ...a run too short for a wall elsewhere through the least gate alone: a
      # thing beside the plug turns it by that at most, and its station's own
      # wall, inside it still, turns it back
      if self.taught and abs(y) > ((self.gate(r.lean) if unit else gate) if r.length >= RUN_MIN_M else GATE_MIN_RAD):
        if r.length < RUN_MIN_M:
          verdicts[n] = "short"
          continue
        verdicts[n] = "off_axis"
        wide.append(y)
        continue
      cand.append((n, o, y, RUN_SD_RAD ** 2 / max(r.length, 0.1) + r.sd ** 2))
    if any(found[c[0]].length >= RUN_MIN_M for c in cand):
      # ...where a wall speaks, one too short for one elsewhere has no word
      for n, *_ in (c for c in cand if found[c[0]].length < RUN_MIN_M):
        verdicts[n] = "short"
      cand = [c for c in cand if verdicts[c[0]] == "wall"]
    # ...and walls that disagree with each other: one of them is none
    for a in range(len(cand)):
      for b in range(a + 1, len(cand)):
        var = cand[a][3] + cand[b][3]
        if unit:
          # ...by more than what is not known of the camera's bias parts them
          var += (found[cand[a][0]].lean - found[cand[b][0]].lean) ** 2 * float(self.P[4, 4])
        if abs(wrap_quarter(cand[a][2] - cand[b][2])) > max(DISAGREE_MIN_RAD, 3.0 * math.sqrt(var)):
          for n, *_ in cand:
            verdicts[n] = "disagree"
          cand = []
          break
      if not cand:
        break
    if not self.taught:
      # ...the axes taught by a long wall alone: the others wait for them,
      # too short to teach
      for c in cand:
        if found[c[0]].length < TEACH_MIN_M:
          verdicts[c[0]] = "short"
      cand = sorted((c for c in cand if found[c[0]].length >= TEACH_MIN_M), key=lambda c: -found[c[0]].length)
    took = 0.0
    for n, o, _, R in cand:
      if not self.taught:
        # ...the first wall says where the axes lie, as well as the heading
        # is known: on the quarter turn nearest the belief's
        self.x[0] = wrap_quarter(o - self.x[1])
        self.taught = True
      y = wrap_quarter(o - self.x[0] - self.x[1])
      h = np.array([1.0, 1.0, 0.0, 0.0])
      if unit:
        y = wrap_quarter(y - found[n].lean * (float(self.x[4]) - b0))
        h = np.append(h, found[n].lean)
      ph = np.einsum("ij,j->i", self.P, h)
      S = float(h @ ph) + share * R
      k = ph / S
      if still:
        k[4] = 0.0
        self.P = self.P - np.outer(k, ph) - np.outer(ph, k) + S * np.outer(k, k)
      else:
        self.P = self.P - np.outer(k, ph)
      self.x = self.x + k * y
      self.x[0] = wrap_quarter(self.x[0])
      took = max(took, found[n].length)
    verdicts = tuple(verdicts)
    if not took:
      why = next((w for w in REFUSALS if w in verdicts), "no_face")
      if why == "off_axis" and not cand and doubting:
        self._doubt(t, wide)
      elif why == "disagree":
        self.doubts = []
      return self._said(Seen(why, 0.0, None, gate, verdicts, runs=raw))
    # ...of its gyro's offset no more than the part can have, the hold's share
    # with it, as the hold keeps its own: a long face alone in view that itself
    # turned taught it 0.57 deg/s, eleven times the sheet's, and was followed
    hold = self.hold_bias or 0.0
    self.x[2] = min(max(float(self.x[2]), -BIAS_MAX - hold), BIAS_MAX - hold)
    self.doubts = []
    if unit and at is not None and not still:
      self.unit_at = (float(at[0]), float(at[1]), float(heading - self.x[1]))
    err = float(self.x[1])
    # ...the error turned out of the belief, and out of the model with it
    self.x[1] = 0.0
    self.last = (heading - err, t)
    self.right_t = float(t)
    return self._said(Seen("turned", -err, err, gate, verdicts, took, raw))

  def _doubt(self, t: float, ys: list[float]) -> None:
    """A frame's walls all refused off the prediction (`ys`, rad): kept
    while they agree, and once they have agreed `DOUBT_S` running, the
    model's error opened to take them -- the next such frame is taken."""
    y = float(np.median(ys))
    if max(abs(wrap_quarter(v - y)) for v in ys) > DOUBT_SPREAD_RAD:
      self.doubts = []
      return
    if self.doubts and t - self.doubts[-1][0] > DOUBT_S:
      self.doubts = []                    # ...a doubt, never two
    self.doubts.append((float(t), y))
    med = float(np.median([d[1] for d in self.doubts]))
    if any(abs(wrap_quarter(d[1] - med)) > DOUBT_SPREAD_RAD for d in self.doubts):
      self.doubts = [d for d in self.doubts if abs(wrap_quarter(d[1] - y)) <= DOUBT_SPREAD_RAD]
      return
    if len(self.doubts) < DOUBT_FRAMES or self.doubts[-1][0] - self.doubts[0][0] < DOUBT_S:
      return
    if abs(med) + GATE_MIN_RAD > GATE_MAX_RAD:
      self.doubts = []                    # ...further off than the gate may open: ended
      return
    # ...and what the walls it took last taught of the gyro's offset with
    # it: a wrong take over a long gap is mostly a wrong offset, and held
    # sure, the walls taken after it could not pull it back
    pe, pb = max(float(self.P[1, 1]), ((abs(med) + GATE_MIN_RAD) / 3.0) ** 2), max(float(self.P[2, 2]), PRIOR_BIAS ** 2)
    self.P[1:3, :] = 0.0
    self.P[:, 1:3] = 0.0
    self.P[1, 1], self.P[2, 2] = pe, pb
    self._doubt_unit()
    self.doubts = []
    self.counts["doubted"] = self.counts.get("doubted", 0) + 1

  def _doubt_unit(self) -> None:
    """The camera's bias as unsure as before any wall, its value kept: held
    sure, a wrong one would turn every wall after it and stay. What was read
    through it (the axes) stays tied to it, and moves with it when the walls
    say it again."""
    if len(self.x) > 4 and self.P[4, 4] < PRIOR_UNIT ** 2:
      g = self.P[:, 4] / max(float(self.P[4, 4]), 1e-18)
      self.P = self.P + (PRIOR_UNIT ** 2 - float(self.P[4, 4])) * np.outer(g, g)
      self.unit_at = None

  def _said(self, seen: Seen) -> Seen:
    self.counts[seen.why] = self.counts.get(seen.why, 0) + 1
    return seen

  def kept_state(self) -> dict:
    return {"x": self.x.tolist(), "P": self.P.tolist(), "knownT": self.known_t,
            "last": None if self.last is None else list(self.last), "taught": self.taught,
            "rightT": self.right_t,
            "counts": dict(self.counts), "doubts": [list(d) for d in self.doubts],
            "holdBias": self.hold_bias,
            **({} if len(self.x) < 5 else {"unitAt": None if self.unit_at is None else list(self.unit_at)})}

  def restore_kept(self, state: dict) -> None:
    fresh = WallHeading(unit=len(self.x) > 4)
    x, P = np.array(state.get("x", fresh.x), dtype=float), np.array(state.get("P", fresh.P), dtype=float)
    # ...what a save of the other kind (with or without the camera's bias)
    # holds of this one, the rest a new robot's
    n = min(len(x), len(fresh.x))
    self.x, self.P = fresh.x, fresh.P
    self.x[:n], self.P[:n, :n] = x[:n], P[:n, :n]
    self.known_t = state.get("knownT")
    last = state.get("last")
    self.last = None if last is None else (float(last[0]), float(last[1]))
    self.right_t = float(state.get("rightT", fresh.right_t))
    self.taught = bool(state.get("taught", False))
    self.counts = dict(state.get("counts", {}))
    self.doubts = [(float(d[0]), float(d[1])) for d in state.get("doubts", [])]
    at = state.get("unitAt")
    self.unit_at = None if at is None else tuple(float(v) for v in at)
    hold = state.get("holdBias")
    self.hold_bias = None if hold is None else float(hold)
