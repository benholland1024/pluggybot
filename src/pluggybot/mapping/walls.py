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

from pluggybot.perception.depth import NOISE_K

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
#: at rest it turns by its rounding alone (`imu.HeadingHold`, ~1e-16).
HELD_RAD = 1e-9
#: The axes before any wall: unknown on the quarter turn, 1 sigma, rad.
AXES_SD_RAD = math.radians(45.0)
#: Where the eye stands over the floor when its caller does not say, m.
EYE_Z_M = 1.26

# THE PLACE FROM WALLS SEEN AGAIN (`WallPlace`): with the heading held, a
# wall taken is a line along one of the building's axes, and a wall of the
# map's own along it, laid more than `FRESH_M` of walk back, says across it
# how far the belief has moved since (docs/SimNotes.md, "The place from
# walls seen again").
#: The place's doubt where it is known (the commissioned start, a station's
#: fix), 1 sigma along each axis, m...
PLACE_SD_M = 0.05
#: ...and how much it grows a metre walked: the exact legs' count (within
#: 0.2 % on the course, round 2) and the held heading's 0.1-0.2 deg across
#: (0.2-0.35 %). MEASURED c70-v2: dev camera walks ended 0.06 m off at the
#: median, s_store's 80 m 0.17-0.35 m (0.2-0.45 %).
PLACE_FRAC = 0.004
#: A map wall's offset across, read off its 5 cm cells, 1 sigma, m: a face
#: lies anywhere in its cell (1.4 cm), and a thin wall seen from both sides
#: is two faces 4 cm apart in one or two cells.
PIN_SD_M = 0.02
#: A map wall is a candidate where its cells cover this share of the run
#: seen, at least: a corner of an old wall is no wall seen again.
PIN_SUPPORT = 0.4
#: Two offsets across further apart than this are two walls, m.
PIN_SPLIT_M = 0.075
#: How far across a wall seen the map is looked in, m, whatever the doubt:
#: past it another wall is likelier than drift (round 1's offline rows: the
#: candidates outside the gate were other walls 5-9 m off; a room is 3-4 m).
PIN_REACH_M = 1.0
#: The most pins kept for whoever reads them (`WallPlace.pins`).
PINS_KEPT = 64


def wrap_quarter(a):
  """An angle wrapped to (-45, 45] deg: a direction against square axes."""
  q = math.pi / 2
  return a - q * np.round(a / q) if isinstance(a, np.ndarray) else a - q * round(a / q)


class Faces(NamedTuple):
  """A frame's vertical faces (`faces`): the middles of its face cells
  (m, 2), each cell's noise across the floor (m, 2: the part's sigma along
  its rays, horizontal, as a vector along them), and the points the cells
  hold (k, 2), which cell each is in, and each one's noise likewise."""
  cells: np.ndarray
  cray: np.ndarray
  pts: np.ndarray
  of: np.ndarray
  ray: np.ndarray

  def __len__(self) -> int:
    return len(self.cells)


class Run(NamedTuple):
  """A straight run of face in a frame: its direction (rad, in the frame,
  in (-90, 90] deg: a line has no sign), its length, how far its points lie
  off its line (RMS) and how much of that the part's noise leaves over
  (`excess`), how far it bows (the sagitta) and that bow's standard error,
  m, its cells, its middle in the frame, and its direction's standard
  deviation from its own fit, rad."""
  angle: float
  length: float
  rms: float
  sag: float
  cells: int
  mid: tuple[float, float]
  excess: float = 0.0
  sag_se: float = 0.0
  sd: float = 0.0


def faces(points: np.ndarray, eye=(0.0, 0.0, EYE_Z_M), noise_k: float = NOISE_K,
          noise_frac: float = 0.0) -> Faces:
  """The floor cells a levelled frame's points (n, 3: forward, left, up
  over the floor) stand up in by `FACE_RISE_M` or more, within
  `FACE_RANGE_M` of the eye (`eye`: forward, left, up): the frame's vertical
  faces, with the part's noise along each ray (`noise_k` t^2 + `noise_frac`
  t at t m, `perception.depth`'s model -- its bound: off the axis a ray's
  is less)."""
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
  return Faces(np.stack([cx[up], cy[up]], axis=1), np.stack([rx[up], ry[up]], axis=1),
               p[keep, :2].copy(), idx[inv[keep]], ray[keep])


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
      out.append(Run(ang, length, rms, sag, len(cells), mid, excess, sag_se, sd))
    left = left[~on]
  return out


def judge(run: Run, axis: float | None, gate: float = GATE_MAX_RAD) -> str:
  """A run's verdict: `short`, `crooked` (off its line past the part's
  noise, or bowed past its own error), `off_axis` (further than `gate` from
  the nearest of the axes, `axis` their direction in the frame), else
  `wall`."""
  if run.length < RUN_MIN_M or run.cells < RUN_MIN_CELLS:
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
  the gate it was judged at, its runs' verdicts, the longest wall it took,
  m, and the walls it took, each (direction, middle, length) in the frame."""
  why: str
  turn: float
  error: float | None
  gate: float
  verdicts: tuple[str, ...]
  length: float = 0.0
  taken: tuple = ()


#: The refusals, best first: the one a frame is said to have met.
REFUSALS = ("disagree", "off_axis", "crooked", "short", "no_face")


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """A small matrix product in numpy's own loop (never a BLAS product)."""
  return np.einsum("ij,jk->ik", a, b)


class Pin(NamedTuple):
  """A wall's word on the place (`WallPlace.pin`): `why` -- `pinned` (the
  belief moves `shift` m along the wall's normal, away from it where
  positive), `ambiguous` (two walls of the map inside their gates), `new`
  (none) -- what the wall seen lay off the map's (m, or None), that wall's
  gate, m, and its stamp (its doubt as laid, m)."""
  why: str
  shift: float = 0.0
  off: float | None = None
  gate: float = 0.0
  stamp: float | None = None


def candidates(offs: np.ndarray, along: np.ndarray, stamps: np.ndarray,
               cell: float) -> list[tuple[float, float, float]]:
  """The map's walls in a strip across a wall seen: its old wall cells'
  offsets across (`offs`, m), places along (m) and doubts as laid
  (`stamps`, m) split where the offsets part by `PIN_SPLIT_M`; each wall
  (its offset, the length along it its cells cover, their median doubt)."""
  if not len(offs):
    return []
  order = np.argsort(offs, kind="stable")
  o = offs[order]
  out = []
  for part in np.split(order, np.flatnonzero(np.diff(o) > PIN_SPLIT_M) + 1):
    covered = len(np.unique(np.floor(along[part] / cell).astype(np.int64))) * cell
    out.append((float(np.mean(offs[part])), float(covered), float(np.median(stamps[part]))))
  return out


class WallPlace:
  """The place's doubt along the building's two axes (`u`, the axes'
  direction, and `v`, a quarter turn on), 1 sigma, m, as the legs carry it
  from where it was last known, and the walls seen again that bring it in
  (`pin`): a wall pins the place across it alone. A map's cells are stamped
  with `sd` as they are laid, the doubt a pin weighs them by."""

  def __init__(self) -> None:
    self.sd = np.full(2, PLACE_SD_M)
    #: The belief's place at the last frame (None: none since it was known).
    self.last: tuple[float, float] | None = None
    #: The last `PINS_KEPT` pins, each (seq, t, axis, shift, belief before x,
    #: y, the wall's stamp, the doubt before, the gap: the wall seen less the
    #: map's): read by an instrument, never by what decides.
    self.pins: list[tuple] = []
    self.seq = 0

  def known(self) -> None:
    """The place was just set from outside (a start, a stand-up, a fix)."""
    self.sd[:] = PLACE_SD_M
    self.last = None

  def grow(self, x: float, y: float) -> None:
    """The belief's place at this frame: the walk since the last, doubted."""
    if self.last is not None:
      self.sd += PLACE_FRAC * math.hypot(x - self.last[0], y - self.last[1])
    self.last = (float(x), float(y))

  def pin(self, axis: int, seen: float, walls: list[tuple[float, float, float]], length: float) -> Pin:
    """A wall seen at offset `seen` across it (m, along its normal, the
    building's axis `axis`: 0 `u`, 1 `v`), `length` long, against the map's
    walls along it (`candidates`). One inside its gate -- three of the
    joint doubt of the place now, the wall as laid and its offset's reading
    -- moves the place by its weight: the two doubts taken as independent,
    which weighs the map less than drift they share would (a wall laid
    after a pin is as true as the pin made the place). Two: refused."""
    sd = float(self.sd[axis])
    inside = []
    for off, covered, stamp in walls:
      var = sd * sd + stamp * stamp + PIN_SD_M * PIN_SD_M
      gate = min(3.0 * math.sqrt(var), PIN_REACH_M)
      if covered >= PIN_SUPPORT * length and abs(seen - off) <= gate:
        inside.append((off, var, gate, stamp))
    if not inside:
      return Pin("new")
    if len(inside) > 1:
      return Pin("ambiguous", 0.0, None, max(g for _, _, g, _ in inside))
    off, var, gate, stamp = inside[0]
    k = sd * sd / var
    self.sd[axis] = math.sqrt(sd * sd * (var - sd * sd) / var)
    return Pin("pinned", k * (seen - off), seen - off, gate, stamp)

  def told(self, t: float, axis: int, pin: Pin, x: float, y: float, sd: float) -> None:
    """A pin taken at the belief's place (`x`, `y`) with the place's doubt
    across it `sd` before it, kept for an instrument (`pins`)."""
    self.seq += 1
    self.pins.append((self.seq, float(t), int(axis), float(pin.shift), float(x), float(y),
                      float(pin.stamp), float(sd), float(pin.off)))
    del self.pins[:-PINS_KEPT]

  def kept_state(self) -> dict:
    return {"sd": self.sd.tolist(), "last": None if self.last is None else list(self.last)}

  def restore_kept(self, state: dict) -> None:
    self.sd = np.array(state.get("sd", [PLACE_SD_M, PLACE_SD_M]), dtype=float)
    last = state.get("last")
    self.last = None if last is None else (float(last[0]), float(last[1]))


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
  stand-up and a true death forget is `forget`'s."""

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
    #: The frames refused `off_axis` since a wall was last taken, each with
    #: what its walls said against the prediction, (t, rad): `DOUBT_S`.
    self.doubts: list[tuple[float, float]] = []
    #: The heading hold's offset (`imu.HeadingHold.bias`, rad/s) as the last
    #: frame found it (None: not yet): the model's offset is what it leaves.
    self.hold_bias: float | None = None
    #: The place the walls seen again hold (`WallPlace`), known where the
    #: heading is.
    self.place = WallPlace()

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
    self.doubts = []                      # ...doubted against what it no longer predicts
    self.place.known()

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
      return False
    k = self.P[:, 1] / S
    self.x = self.x + k * innov
    self.P = self.P - np.outer(k, self.P[1, :])
    # ...and the belief moved to `after`: its error moves with it
    self.x[1] -= z
    self.x[0] = wrap_quarter(self.x[0])
    self.known_t = float(t)
    self.last = (float(after), float(t))
    self.doubts = []
    self.place.known()                    # ...the station's place too
    return True

  def forget(self, parts: bool = False) -> None:
    """The building's axes forgotten (a stand-up, a true death: knowledge of
    the world, gone with the map), and with `parts` (a true death: a new
    robot) the gyro's offset and scale too, back to the datasheet's."""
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

  def see(self, f: Faces, heading: float, t: float) -> Seen:
    """One levelled frame's faces (`faces`), the believed heading and the
    time: the turn to believe and why."""
    found = runs(f)
    if self.known_t is None:
      return self._said(Seen("no_axes", 0.0, None, GATE_MAX_RAD, tuple(judge(r, None) for r in found)))
    self._predict(heading, t)
    gate = self.gate() if self.taught else GATE_MAX_RAD
    verdicts = [judge(r, None) for r in found]
    # ...each wall's direction against the axes as predicted, and its weight
    base = float(self.x[0] + self.x[1]) if self.taught else None
    cand, wide = [], []
    for n, (r, v) in enumerate(zip(found, verdicts)):
      if v != "wall":
        continue
      o = heading + r.angle
      ref = base if base is not None else heading + found[next(i for i, w in enumerate(verdicts) if w == "wall")].angle
      y = wrap_quarter(o - ref)
      if self.taught and abs(y) > gate:
        verdicts[n] = "off_axis"
        wide.append(y)
        continue
      cand.append((n, o, y, RUN_SD_RAD ** 2 / max(r.length, 0.1) + r.sd ** 2))
    # ...and walls that disagree with each other: one of them is none
    for a in range(len(cand)):
      for b in range(a + 1, len(cand)):
        if abs(wrap_quarter(cand[a][2] - cand[b][2])) > max(DISAGREE_MIN_RAD, 3.0 * math.sqrt(cand[a][3] + cand[b][3])):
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
    took, taken = 0.0, []
    for n, o, _, R in cand:
      if not self.taught:
        # ...the first wall says where the axes lie, as well as the heading
        # is known: on the quarter turn nearest the belief's
        self.x[0] = wrap_quarter(o - self.x[1])
        self.taught = True
      y = wrap_quarter(o - self.x[0] - self.x[1])
      h = np.array([1.0, 1.0, 0.0, 0.0])
      ph = np.einsum("ij,j->i", self.P, h)
      k = ph / (float(h @ ph) + R)
      self.x = self.x + k * y
      self.P = self.P - np.outer(k, ph)
      self.x[0] = wrap_quarter(self.x[0])
      took = max(took, found[n].length)
      taken.append((found[n].angle, found[n].mid, found[n].length))
    verdicts = tuple(verdicts)
    if not took:
      why = next((w for w in REFUSALS if w in verdicts), "no_face")
      if why == "off_axis" and not cand:
        self._doubt(t, wide)
      elif why == "disagree":
        self.doubts = []
      return self._said(Seen(why, 0.0, None, gate, verdicts))
    self.doubts = []
    err = float(self.x[1])
    # ...the error turned out of the belief, and out of the model with it
    self.x[1] = 0.0
    self.last = (heading - err, t)
    return self._said(Seen("turned", -err, err, gate, verdicts, took, tuple(taken)))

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
    self.doubts = []
    self.counts["doubted"] = self.counts.get("doubted", 0) + 1

  def _said(self, seen: Seen) -> Seen:
    self.counts[seen.why] = self.counts.get(seen.why, 0) + 1
    return seen

  def kept_state(self) -> dict:
    return {"x": self.x.tolist(), "P": self.P.tolist(), "knownT": self.known_t,
            "last": None if self.last is None else list(self.last), "taught": self.taught,
            "counts": dict(self.counts), "doubts": [list(d) for d in self.doubts],
            "holdBias": self.hold_bias, "place": self.place.kept_state()}

  def restore_kept(self, state: dict) -> None:
    fresh = WallHeading()
    self.x = np.array(state.get("x", fresh.x), dtype=float)
    self.P = np.array(state.get("P", fresh.P), dtype=float)
    self.known_t = state.get("knownT")
    last = state.get("last")
    self.last = None if last is None else (float(last[0]), float(last[1]))
    self.taught = bool(state.get("taught", False))
    self.counts = dict(state.get("counts", {}))
    self.doubts = [(float(d[0]), float(d[1])) for d in state.get("doubts", [])]
    hold = state.get("holdBias")
    self.hold_bias = None if hold is None else float(hold)
    self.place.restore_kept(state.get("place", {}))


# ---- a map moved at a fix (#837 lane C round 3, Part 1) ---------------------


def shares(stamps: np.ndarray, sd: np.ndarray) -> np.ndarray:
  """Each cell's share of a fix's shift along each of the building's axes
  (2, rows, cols): its stamp (`WallPlace.sd` as a frame laid it) over the
  place's doubt at the fix, within 0 and 1. A cell with no stamp (floor a
  frame cleared, never a hit; unknown floor) takes its nearest stamped
  cell's: the floor beside a wall was seen in the frames that laid it. None
  stamped at all: no cell moves."""
  from scipy import ndimage
  have = np.isfinite(stamps[0])
  out = np.zeros(stamps.shape, dtype=np.float64)
  if not have.any():
    return out
  _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
  for a in range(2):
    out[a] = np.clip(stamps[a][iy, ix] / max(float(sd[a]), 1e-9), 0.0, 1.0)
  return out


def residual(stamps: np.ndarray, share: np.ndarray) -> np.ndarray:
  """A moved cell's doubt after a fix, along each axis: its stamp shrunk by
  the share it was moved by (`stamp * sqrt(1 - share)`, a Brownian bridge's
  shape: the share is a straight line between two known places and the
  drift between is not, so the middle's guess is the least sure), and never
  under `PLACE_SD_M`, the fix's own. ⚠ An ASSUMPTION of the drift's shape."""
  return np.where(np.isfinite(stamps), np.maximum(PLACE_SD_M, stamps * np.sqrt(np.clip(1.0 - share, 0.0, 1.0))),
                  stamps)


def move_cells(layers: list[np.ndarray], sx: np.ndarray, sy: np.ndarray,
               key: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
  """Every layer (rows, cols) moved by (`sx`, `sy`) cells, read by LOOKING
  BACK: a cell takes the value at its own place less its shift, rounded to
  a cell, so none is left empty inside what moved. Where a neighbour's
  shift rounds otherwise (a step in the shift), the largest `key` (the
  map's log-odds) of those reads wins: a wall one cell thick stays one wall,
  thickened by a cell at the step, never broken. Every layer is read from
  the source that won. Returns them, and where that source lay on the
  grid: off it, `key` reads 0 (unknown) and the caller says what the rest
  read."""
  rows, cols = key.shape
  iy, ix = np.mgrid[0:rows, 0:cols]
  rx, ry = np.rint(sx).astype(np.int64), np.rint(sy).astype(np.int64)
  best = np.full(key.shape, -np.inf)
  src_y, src_x, valid = iy.copy(), ix.copy(), np.zeros(key.shape, bool)
  for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
    ny, nx = np.clip(iy + dy, 0, rows - 1), np.clip(ix + dx, 0, cols - 1)
    yy, xx = iy - ry[ny, nx], ix - rx[ny, nx]
    ok = (yy >= 0) & (yy < rows) & (xx >= 0) & (xx < cols)
    v = np.where(ok, key[np.clip(yy, 0, rows - 1), np.clip(xx, 0, cols - 1)], 0.0)
    win = v > best
    best = np.where(win, v, best)
    src_y, src_x, valid = np.where(win, yy, src_y), np.where(win, xx, src_x), np.where(win, ok, valid)
  sy_, sx_ = np.clip(src_y, 0, rows - 1), np.clip(src_x, 0, cols - 1)
  out = []
  for layer in layers:
    moved = layer[sy_, sx_]
    if layer is key:
      moved = np.where(valid, moved, 0.0)
    out.append(moved.astype(layer.dtype, copy=False))
  return out, valid
