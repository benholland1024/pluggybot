"""THE COLOUR PAIR'S REMEMBERED VIEWS (#837 lane C; SimNotes, "Placed by
remembered views"): C69's method, frozen there, as a robot carries it.

A VIEW is laid where the robot believes it stands and no view lies within
`NODE_M` and `NODE_DEG` of it: its left picture's ORB corners, each with the
depth the pair gives (the corner followed into the right picture along its
row), and the camera's pose in the believed world. A QUERY is one left
picture: its ORB corners matched to each remembered view within `LOCAL_M`
and `LOCAL_DEG` of where the robot believes its camera is (local search
only), the view's points put into the query's picture by EPnP with RANSAC,
refined; the verdict (`decide`) wants `MIN_INLIERS` inliers on `MIN_CELLS`
cells of a 4 x 3 grid, the pose upright where the robot's own legs and IMU
put its camera (`MAX_DZ_M`, `MAX_TILT_DEG`), and no rival: another view
with `RIVAL_SHARE` of the inliers whose pose lies elsewhere. Every number is
C69's (loop-1225, `scripts/camera_replace.py`'s `R`), frozen on its walk
"luca"; the stereo's are `scripts/camera_vo.py`'s `P`; the noise is the
pair's assumed one (`pair.json`). OpenCV (`cv2`) is imported where a
picture is read; the rules pinned without pictures need none.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

#: Where no view lies within these of the belief, the pair lays one (m, deg).
NODE_M, NODE_DEG = 0.5, 20.0
#: One left picture re-placed every this far the belief walks, m.
QUERY_M = 1.0
#: ...against a view laid at least this much nearer its last placing than the
#: belief is now (each view's `anchor`, the walk since the belief was last
#: made right when it was laid; `Placer.anchor_m`), m: a view laid on the
#: same stretch sits where the drifting belief laid it, so a match to it only
#: adds its own error (C76's routes: 507 of 507 such, each a 2 cm kick at the
#: median kept by the next view laid, the belief 0.31 m off at s_store's end
#: where it was 0.13 m with none; C75's step 1: only views laid 10 m or more
#: back gained). 0 is C75's first rule: every view near, laid whatever the
#: anchor. SimNotes, "Placed by remembered views".
GAIN_M = 10.0
#: Local search: the views within these of where the robot believes its
#: camera is (m, deg).
LOCAL_M, LOCAL_DEG = 2.5, 60.0
#: ORB: corners a picture, FAST's threshold; the matches' ratio test.
ORB_N, ORB_FAST, RATIO = 1500, 5, 0.8
#: PnP RANSAC's reprojection bound, px.
RANSAC_PX = 2.0
#: The verdict: inliers, cells of the 4 x 3 grid they cover.
MIN_INLIERS, MIN_CELLS = 20, 3
#: A rival: a candidate with this share of the best's inliers whose pose lies
#: further than these from the best's (m, deg).
RIVAL_SHARE, RIVAL_M, RIVAL_DEG = 0.8, 0.75, 10.0
#: Upright: the found camera within these of the height and tilt the robot's
#: own legs and IMU give it (m, deg).
MAX_DZ_M, MAX_TILT_DEG = 0.05, 4.0
#: The pair's depth: Lucas-Kanade along the row (`camera_vo.py`'s `P`).
LK_WIN, LK_LEVELS, FB_PX, STEREO_DY_PX, MIN_DISP_PX = 21, 4, 0.7, 0.8, 0.7
Z_MIN_M, Z_MAX_M = 0.3, 20.0
#: The imager's noise, assumed (no sheet read): shot noise on a 10,000 e-
#: full well at 255 DN, read noise 2.2 e- (`pair.json`).
FULL_WELL_E, READ_E = 10000.0, 2.2


def _cv2():
  import cv2
  cv2.setNumThreads(1)
  return cv2


@dataclasses.dataclass(frozen=True)
class Lens:
  """A picture's pinhole: focal lengths and centre, px, and the pair's
  baseline, m (square pixels; the centre a pixel's middle)."""
  fx: float
  fy: float
  cx: float
  cy: float
  width: int
  height: int
  baseline_m: float

  @classmethod
  def of(cls, fovy_deg: float, width: int, height: int, baseline_m: float) -> "Lens":
    f = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return cls(f, f, width / 2 - 0.5, height / 2 - 0.5, width, height, baseline_m)

  @property
  def K(self) -> np.ndarray:
    return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


def grey(rgb: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
  """A colour picture as the imager's grey, with its noise drawn from `rng`
  (none without one)."""
  g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
  if rng is not None:
    sigma = np.sqrt(g / 255.0 * FULL_WELL_E + READ_E * READ_E) * 255.0 / FULL_WELL_E
    g = g + rng.standard_normal(g.shape).astype(np.float32) * sigma
  return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def cam_R(fwd, up) -> np.ndarray:
  """World <- camera (x right, y down, z ahead) from the camera's forward
  and up directions."""
  f = np.asarray(fwd, float)
  u = np.asarray(up, float)
  r = np.cross(f, u)
  r /= np.linalg.norm(r)
  return np.stack([r, -u / np.linalg.norm(u), f / np.linalg.norm(f)], axis=1)


def planar(R: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
  """A camera pose's place on the floor and the heading it looks along."""
  return float(p[0]), float(p[1]), math.atan2(float(R[1, 2]), float(R[0, 2]))


def cells(uv: np.ndarray, width: int, height: int, nx: int = 4, ny: int = 3) -> int:
  """How many cells of an `nx` x `ny` grid over the picture hold a point."""
  if len(uv) == 0:
    return 0
  cx = np.clip((uv[:, 0] / width * nx).astype(int), 0, nx - 1)
  cy = np.clip((uv[:, 1] / height * ny).astype(int), 0, ny - 1)
  return len(set(zip(cx.tolist(), cy.tolist())))


def rot_deg(R: np.ndarray) -> float:
  return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def features(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """A grey picture's ORB corners, strongest first: (uv (n, 2), des (n, 32))."""
  cv2 = _cv2()
  orb = cv2.ORB_create(ORB_N, fastThreshold=ORB_FAST, edgeThreshold=19, patchSize=19)
  kps, des = orb.detectAndCompute(g, None)
  if not kps:
    return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
  order = np.argsort([-kp.response for kp in kps], kind="stable")
  uv = np.array([kps[i].pt for i in order], np.float32).reshape(-1, 2)
  return uv, des[order]


def depth(L: np.ndarray, R: np.ndarray, uv: np.ndarray, lens: Lens) -> tuple[np.ndarray, np.ndarray]:
  """The left camera's 3-D points (x right, y down, z ahead) of corners `uv`
  followed into the right picture along their row, and which of `uv` they
  are: (X (m, 3), ok (n,))."""
  cv2 = _cv2()
  if len(uv) == 0:
    return np.zeros((0, 3)), np.zeros(0, bool)
  lk = dict(winSize=(LK_WIN, LK_WIN), maxLevel=LK_LEVELS,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
  pts = uv.astype(np.float32).copy()
  guess = pts.copy()
  guess[:, 0] -= lens.fx * lens.baseline_m / 3.0
  pr, st, _ = cv2.calcOpticalFlowPyrLK(L, R, pts, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
  pb, st2, _ = cv2.calcOpticalFlowPyrLK(R, L, pr, pts.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
  d = pts[:, 0] - pr[:, 0]
  ok = ((st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pts, axis=1) < FB_PX)
        & (np.abs(pr[:, 1] - pts[:, 1]) < STEREO_DY_PX) & (d > MIN_DISP_PX))
  z = lens.fx * lens.baseline_m / np.maximum(d, 1e-6)
  X = np.stack([(pts[:, 0] - lens.cx) * z / lens.fx, (pts[:, 1] - lens.cy) * z / lens.fy, z], axis=1)
  ok &= (z > Z_MIN_M) & (z < Z_MAX_M)
  return X[ok], ok


@dataclasses.dataclass(eq=False)
class View:
  """One remembered view: its corners with depth (camera frame) and the
  camera's pose where the robot believed it stood (world <- camera), laid at
  sim time `t` after `walked` m of the belief's walk, `anchor` m of it since
  the belief was last made right (a station's fix since lowers it: `fixed`)."""
  uv: np.ndarray
  des: np.ndarray
  X: np.ndarray
  R: np.ndarray
  p: np.ndarray
  t: float
  walked: float
  anchor: float = 0.0

  @property
  def at(self) -> tuple[float, float, float]:
    return planar(self.R, self.p)


def lay(L: np.ndarray, R: np.ndarray, lens: Lens, Rwc: np.ndarray, pwc: np.ndarray,
        t: float, walked: float, anchor: float = 0.0) -> View:
  """A view of the grey pair (`L`, `R`) taken with the camera at (`Rwc`,
  `pwc`) in the believed world."""
  uv, des = features(L)
  X, ok = depth(L, R, uv, lens)
  return View(uv[ok], des[ok], X, np.asarray(Rwc, float), np.asarray(pwc, float), float(t), float(walked),
              float(anchor))


@dataclasses.dataclass(frozen=True)
class Try:
  """One candidate's answer: its view, the inliers, their cells, and the
  query's camera pose it gives (world <- camera)."""
  view: View
  n: int
  cells: int
  R: np.ndarray
  p: np.ndarray


def try_view(uv: np.ndarray, des: np.ndarray, v: View, lens: Lens, bf=None) -> Try | None:
  """The query's camera pose from one remembered view, or None."""
  cv2 = _cv2()
  if len(v.des) < 6 or len(des) < 6:
    return None
  bf = bf or cv2.BFMatcher(cv2.NORM_HAMMING)
  m = bf.knnMatch(v.des, des, k=2)
  good = [a for a, *b in m if b and a.distance < RATIO * b[0].distance]
  if len(good) < 6:
    return None
  X = v.X[[g.queryIdx for g in good]].astype(np.float64)
  q = uv[[g.trainIdx for g in good]].astype(np.float64)
  ok, rvec, tvec, inl = cv2.solvePnPRansac(X, q, lens.K, None, iterationsCount=300, reprojectionError=RANSAC_PX,
                                           confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
  if not ok or inl is None or len(inl) < 6:
    return None
  inl = inl[:, 0]
  rvec, tvec = cv2.solvePnPRefineLM(X[inl], q[inl], lens.K, None, rvec, tvec)
  Rqv, _ = cv2.Rodrigues(rvec)
  Rw = v.R @ Rqv.T
  pw = v.p - Rw @ tvec[:, 0]
  return Try(v, len(inl), cells(q[inl], lens.width, lens.height), Rw, pw)


def upright(Rw: np.ndarray, pw: np.ndarray, z: float, pitch_deg: float) -> tuple[float, float]:
  """How far a found camera pose is off the height `z` and the pitch the
  robot's own legs and IMU give its camera, and off level across: (m, deg)."""
  fwd = Rw[:, 2]
  pitch = math.degrees(math.asin(max(-1.0, min(1.0, -fwd[2]))))
  roll = math.degrees(math.asin(max(-1.0, min(1.0, Rw[2, 0]))))
  return abs(float(pw[2]) - z), max(abs(pitch - pitch_deg), abs(roll))


def decide(tries: list, z: float, pitch_deg: float) -> tuple[Try | None, str]:
  """The best of `tries` and the verdict: "ok", or the first reason it is
  refused -- `none` (no candidate answered), `few`, `spread`, `upright`,
  `rival`."""
  tries = sorted((t for t in tries if t is not None), key=lambda t: -t.n)
  if not tries:
    return None, "none"
  best = tries[0]
  if best.n < MIN_INLIERS:
    return best, "few"
  if best.cells < MIN_CELLS:
    return best, "spread"
  dz, dtilt = upright(best.R, best.p, z, pitch_deg)
  if dz > MAX_DZ_M or dtilt > MAX_TILT_DEG:
    return best, "upright"
  for other in tries[1:]:
    if other.n < RIVAL_SHARE * best.n:
      break
    if np.linalg.norm(other.p - best.p) > RIVAL_M or rot_deg(other.R.T @ best.R) > RIVAL_DEG:
      return best, "rival"
  return best, "ok"


def _said(anchor: float) -> float | None:
  """An anchor for a row: m, or None where infinite (after a fall)."""
  return round(float(anchor), 3) if math.isfinite(anchor) else None


def _wrap(a: float) -> float:
  return math.remainder(a, math.tau)


def near(at: tuple, other: tuple, m: float, deg: float) -> bool:
  return (math.hypot(at[0] - other[0], at[1] - other[1]) < m
          and abs(math.degrees(_wrap(at[2] - other[2]))) < deg)


class Memory:
  """The views a robot has laid, in the order it laid them; their cameras'
  planar poses kept as one array (`_planar`), asked at every physics step."""

  def __init__(self) -> None:
    self.views: list[View] = []
    self._key: tuple | None = None
    self._poses = np.zeros((0, 4))

  def moved(self) -> None:
    """Views moved in place (a station's fix): their poses read afresh."""
    self._key = None

  def _planar(self) -> np.ndarray:
    """Every view's camera (x, y, heading) and its anchor."""
    key = (id(self.views), len(self.views))
    if key != self._key:
      n0 = len(self._poses) if self._key is not None and self._key[0] == key[0] and self._key[1] <= key[1] else 0
      fresh = [(*v.at, v.anchor) for v in self.views[n0:]]
      self._poses = np.concatenate([self._poses[:n0], np.array(fresh, float).reshape(-1, 4)])
      self._key = key
    return self._poses

  def _near(self, at: tuple, m: float, deg: float, below: float = math.inf) -> np.ndarray:
    P = self._planar()
    d = P[:, 2] - at[2]
    turn = np.abs(np.degrees(d - math.tau * np.round(d / math.tau)))
    return (np.hypot(at[0] - P[:, 0], at[1] - P[:, 1]) < m) & (turn < deg) & (P[:, 3] <= below)

  def wants(self, at: tuple) -> bool:
    """No view within `NODE_M` and `NODE_DEG` of the camera at `at`."""
    return not bool(self._near(at, NODE_M, NODE_DEG).any())

  def candidates(self, at: tuple, below: float = math.inf) -> list[View]:
    """The views within `LOCAL_M` and `LOCAL_DEG` of the camera at `at`
    whose anchor is at most `below`."""
    return [self.views[i] for i in np.flatnonzero(self._near(at, LOCAL_M, LOCAL_DEG, below))]

  def place(self, g: np.ndarray, lens: Lens, at: tuple, z: float, pitch_deg: float, below: float = math.inf):
    """A grey left picture taken with the camera believed at `at`, re-placed
    against the views whose anchor is at most `below`:
    (best Try or None, verdict, every candidate's Try)."""
    cv2 = _cv2()
    uv, des = features(g)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    tries = [try_view(uv, des, v, lens, bf) for v in self.candidates(at, below)]
    best, why = decide(tries, z, pitch_deg)
    return best, why, tries

  def forget(self) -> None:
    self.views, self._key = [], None


#: A re-placing that would move the belief further than this is refused
#: (`far`), but while a placing window is open after a fall, where its own
#: half-width bounds it (C75: the map laid at the belief stays laid, so a
#: re-placing never moves the belief further than a dock's kept fix may,
#: `humanoid.body.KEEP_FIX_MAX_M`).
MOVE_MAX_M = 0.5
#: ...and, outside a placing window, one that moves it further than the legs
#: can have drifted since the matched view was laid: `DRIFT_SHARE` of the
#: anchor gap (the query's anchor less the view's), never under
#: `MOVE_FLOOR_M` (`move_bound`). FITTED (C79) on the 67 asks of two
#: two-lap flights and six walks that passed the count gate: it refuses all
#: 11 wrong ones and 1 of 56 right ones. Thin margins: the largest right move
#: under the floor is 14 mm short of it, the smallest wrong one over its
#: bound 16 mm past it, the one wrong re-placing accepted (laps draw 0,
#: 605 s) 55 mm past its bound. The share lies inside the legs' own drift
#: (0.27 % to about 1.5 % of the walk), so a right correction after slow
#: walking, where they drift most, can be refused.
MOVE_FLOOR_M = 0.25
DRIFT_SHARE = 0.0075
#: ...and one whose camera looks further than this off the heading the
#: robot holds (its walls' and gyro's) is refused (`turned`): C75's dry run
#: on C69's luca, every wrong answer 4.3-10.5 deg off, every right one under
#: 2.7, the walls' heading 1.31 deg off at most over chain A's 20 draws.
TURN_MAX_DEG = 3.0
#: A step whose belief moved further than this was a jump (a fix, a warp, a
#: re-placing), never walked, m.
JUMP_M = 0.05
#: An ask not answered in this long, sim s, is given up (a lost capture).
ASK_WAIT_S = 2.0
#: An instrument's log of every lay and query, kept this long.
LOG_KEPT = 4000


def move_bound(bound_m: float, gap_m: float, window: bool) -> float:
  """The furthest a re-placing may move the belief, m: `bound_m` in a
  placing window, outside one no further than the legs' drift over the
  anchor gap (`DRIFT_SHARE`, `MOVE_FLOOR_M`; an infinite gap, the belief
  unplaced since a fall, leaves `bound_m`)."""
  return bound_m if window else min(bound_m, max(MOVE_FLOOR_M, DRIFT_SHARE * gap_m))


@dataclasses.dataclass(frozen=True)
class Plan:
  """THE SWITCH's value (`HumanoidMission.view_plan`): one left picture
  re-placed every `query_m` the belief walks against the views anchored at
  least `gain_m` nearer a placing than the belief (`GAIN_M`; 0, C75's first
  rule), and every picture of the pair drawn at `size` (width, height; the
  stream's 728 x 544, half, a quarter)."""
  query_m: float = QUERY_M
  size: tuple = (728, 544)
  gain_m: float = GAIN_M

  def said(self) -> dict:
    return {"queryM": self.query_m, "size": list(self.size), "gainM": self.gain_m}


@dataclasses.dataclass(frozen=True)
class Seen:
  """Where the robot believed its camera stood at a step: world <- camera
  (`R`, `p`), its body's believed pose, and the walk its views count."""
  R: np.ndarray
  p: np.ndarray
  body: tuple
  walk: float


class Placer:
  """One robot's remembered views, its asks for pictures and what it does
  with each delivered (`HumanoidMission._views_step`)."""

  def __init__(self, plan: Plan, fovy_deg: float, baseline_m: float, rng: np.random.Generator) -> None:
    self.plan = plan
    self.lens = Lens.of(fovy_deg, plan.size[0], plan.size[1], baseline_m)
    self.memory = Memory()
    self.rng = rng
    #: the belief's walk (jumps left out, `JUMP_M`), the next query's, and
    #: the walk where its dead reckoning last began afresh -- a station's fix,
    #: a stand-up, an accepted re-placing, a fall -- the views since alone
    #: moved and re-anchored at a fix (`fixed`)
    self.walk, self.next_query, self.fixed_walk = 0.0, 0.0, 0.0
    #: the walk before which no `blocked` row is said again
    self.next_blocked = 0.0
    self.last_xy: tuple | None = None
    #: the jumps its belief made (a fix, a warp, a re-placing), which end an
    #: ask in flight
    self.jumps = 0
    #: the walk at which the belief was as good as last made right
    #: (`anchor_m` = walk - this; -inf, nothing has placed it since a fall),
    #: and this and `fixed_walk` at the fall (put back where the walls'
    #: window places it)
    self.anchor_at, self.fall_anchor_at, self.fall_fixed_walk = 0.0, None, None
    #: the ask in flight: (kind, asked at, falls then, jumps then), and where the camera
    #: stood at each step since (a capture's time keys it)
    self.asked: tuple | None = None
    self.seen: dict[float, Seen] = {}
    self.counts: dict[str, int] = {}
    self.log: list[dict] = []

  def _count(self, key: str, n: int = 1) -> None:
    self.counts[key] = self.counts.get(key, 0) + n

  def walked(self, x: float, y: float) -> None:
    """A step's belief: its move counted, but a jump's."""
    if self.last_xy is not None:
      d = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
      if d < JUMP_M:
        self.walk += d
      else:
        self.jumps += 1
    self.last_xy = (x, y)

  @property
  def anchor_m(self) -> float:
    """The walk since the belief was last made right: from the start, a
    station's fix or a stand-up, or the view an accepted re-placing matched
    (its anchor); infinite from a fall till something places it."""
    return self.walk - self.anchor_at

  def _below(self, anchor: float) -> float:
    """The highest anchor a view may have to be matched at `anchor`."""
    return math.inf if self.plan.gain_m <= 0 else anchor - self.plan.gain_m

  def _lays(self) -> bool:
    """A view is laid only at a belief something has placed (C75's first
    rule lays at any)."""
    return self.plan.gain_m <= 0 or math.isfinite(self.anchor_at)

  def put_right(self) -> None:
    """The belief made right (a station's fix, a stand-up): anchor 0, and
    its dead reckoning begun afresh."""
    self.anchor_at, self.fall_anchor_at, self.fall_fixed_walk = self.walk, None, None
    self.fixed_walk = self.walk

  def unanchor(self, placing: bool = False) -> None:
    """A fall: nothing places the belief till a fix, a stand-up, a view or
    the walls' window (`placed_again`), back to its anchor at THIS fall: one
    it lay unplaced at stays unplaced (a window bound, or none opened, left
    the map laid since at that belief) -- but a fall inside the last fall's
    open window (`placing`), which laid nothing in, keeps that fall's."""
    held = math.isfinite(self.anchor_at)
    if held or not placing:
      self.fall_anchor_at = self.anchor_at if held else None
      self.fall_fixed_walk = self.fixed_walk if held else None
    self.anchor_at, self.fixed_walk = -math.inf, self.walk

  def placed_again(self) -> None:
    """The walls' window after a fall placed the belief onto the map laid
    before it: no better than it was at the fall, its dead reckoning joined
    up again."""
    if not math.isfinite(self.anchor_at) and self.fall_anchor_at is not None:
      self.anchor_at, self.fixed_walk = self.fall_anchor_at, self.fall_fixed_walk
      self.fall_anchor_at = self.fall_fixed_walk = None

  def want(self, at: tuple) -> str | None:
    """What to ask for with the camera believed at `at`: `lay` (a pair, no
    view near), `both` (a pair, and its left re-placed first), `query`
    (a left picture), or None."""
    if self.asked is not None:
      return None
    due = self.walk >= self.next_query and bool(self.memory.candidates(at, self._below(self.anchor_m)))
    if self.memory.wants(at) and self._lays():
      return "both" if due else "lay"
    return "query" if due else None

  def blocked(self, at: tuple) -> dict | None:
    """A view not laid at `at` only because one lies near anchored `GAIN_M`
    or more above the belief (no view replaces another): its row, both
    anchors, once a `NODE_M` walked -- an instrument's count, deciding nothing."""
    if self.plan.gain_m <= 0 or self.walk < self.next_blocked or not self._lays():
      return None
    near = self.memory._near(at, NODE_M, NODE_DEG)
    if not near.any():
      return None
    best = float(self.memory._planar()[near, 3].min())
    if best < self.anchor_m + self.plan.gain_m:
      return None
    self.next_blocked = self.walk + NODE_M
    return {"kind": "blocked", "walk": round(self.walk, 3), "at": [round(v, 4) for v in at],
            "anchorM": _said(self.anchor_m), "viewAnchorM": round(best, 3)}

  def ask(self, kind: str, t: float, falls: int) -> tuple:
    """The cameras an ask names, at the plan's size."""
    self.asked = (kind, float(t), int(falls), self.jumps)
    self.seen = {}
    self._count(kind)
    self._count("pictures", 1 if kind == "query" else 2)
    return ("L",) if kind == "query" else ("L", "R"), tuple(self.plan.size)

  def drop(self) -> None:
    """The ask in flight given up: its pose is gone, or it went unanswered."""
    self.asked, self.seen = None, {}
    self._count("dropped")

  def got(self, images: dict, seen: Seen, bound_m: float = MOVE_MAX_M, window: bool = False) -> dict:
    """A delivered ask, its pictures taken where `seen` says: a query's
    verdict and, accepted, the move its camera gives the body (`move`, x and
    y: the heading is the walls'), and a lay's view. A move past
    `move_bound` is refused (`far`): `bound_m` in a placing window
    (`window`), the legs' drift since the matched view outside one. The
    entry for the log."""
    kind = self.asked[0]
    self.asked, self.seen = None, {}
    at = planar(seen.R, seen.p)
    z = float(seen.p[2])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(seen.R[2, 2])))))
    L = grey(images["L"], self.rng)
    entry = {"kind": kind, "walk": round(seen.walk, 3), "at": [round(v, 4) for v in at]}
    # ...the anchor at the capture: nothing moves it while an ask waits (a
    # fall, a fix or a jump drops the ask)
    anchor = seen.walk - self.anchor_at
    if kind in ("query", "both"):
      self.next_query = self.walk + self.plan.query_m
      entry["anchorM"] = _said(anchor)
      best, why, tries = self.memory.place(L, self.lens, at, z, pitch, self._below(anchor))
      entry.update(cands=len(tries), why=why)
      if best is not None:
        found = planar(best.R, best.p)
        move = (found[0] - at[0], found[1] - at[1])
        turn = abs(math.degrees(_wrap(found[2] - at[2])))
        entry.update(n=best.n, cells=best.cells, found=[round(v, 4) for v in found],
                     moveM=round(math.hypot(*move), 4), turnDeg=round(turn, 3),
                     viewWalk=round(best.view.walked, 3), viewAnchorM=round(best.view.anchor, 3))
        if why == "ok" and turn > TURN_MAX_DEG:
          why = entry["why"] = "turned"
        elif why == "ok" and math.hypot(*move) > move_bound(bound_m, anchor - best.view.anchor, window):
          why = entry["why"] = "far"
        if why == "ok":
          entry["move"] = [float(move[0]), float(move[1])]
          # ...the belief now as good as the view it matched
          self.anchor_at, self.fixed_walk = seen.walk - best.view.anchor, seen.walk
          anchor = best.view.anchor
      self._count(f"query:{why}")
    if kind in ("lay", "both") and self._lays():
      R = grey(images["R"], self.rng)
      # ...where the query just put the camera, when it was accepted: laid at
      # the pose before it, the corrected belief's newest view pulled it back
      p = seen.p if "move" not in entry else seen.p + np.array([entry["move"][0], entry["move"][1], 0.0])
      v = lay(L, R, self.lens, seen.R, p, 0.0, seen.walk, anchor if math.isfinite(anchor) else 0.0)
      self.memory.views.append(v)
      entry["laid"] = int(len(v.X))
      entry["laidAnchorM"] = _said(anchor)
      self._count("views")
    return entry

  def fixed(self, before: tuple, after: tuple) -> int:
    """A station's fix moved the belief from `before` to `after` (x, y,
    heading): every view laid since the last fix is moved by its share of
    that move, the share growing with the walk since that fix to the whole
    at this one -- the drift spread back over the loop. How many moved."""
    span = self.walk - self.fixed_walk
    th = _wrap(after[2] - before[2])
    shift = np.array([after[0] - before[0], after[1] - before[1]])
    pivot = np.array([before[0], before[1]])
    n = 0
    for v in self.memory.views:
      if v.walked <= self.fixed_walk or span <= 0:
        continue
      w = min(1.0, (v.walked - self.fixed_walk) / span)
      c, s = math.cos(w * th), math.sin(w * th)
      turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
      xy = turn[:2, :2] @ (v.p[:2] - pivot) + pivot + w * shift
      v.p = np.array([xy[0], xy[1], v.p[2]])
      v.R = turn @ v.R
      # ...as good now as its walk to the nearer of the two fixes: the spread
      # leaves the most error midway
      v.anchor = min(v.anchor, self.walk - v.walked)
      n += 1
    self.memory.moved()
    self.fixed_walk = self.walk
    self.put_right()
    self.last_xy = (after[0], after[1])
    if self.asked is not None:
      self.drop()
    return n

  def forget(self) -> None:
    """A true death: a new robot remembers nothing."""
    self.memory.forget()
    self.walk = self.next_query = self.fixed_walk = self.next_blocked = 0.0
    self.last_xy, self.asked, self.seen, self.jumps = None, None, {}, 0
    self.anchor_at, self.fall_anchor_at, self.fall_fixed_walk = 0.0, None, None

  # ---- a restart (#345) -------------------------------------------------

  def kept_state(self) -> tuple[dict, dict]:
    vs = self.memory.views
    n = [len(v.X) for v in vs]
    state = {"plan": self.plan.said(), "walk": self.walk, "nextQuery": self.next_query,
             "nextBlocked": self.next_blocked,
             "fixedWalk": self.fixed_walk, "lastXY": None if self.last_xy is None else list(self.last_xy),
             "jumps": self.jumps,
             "anchorAt": self.anchor_at if math.isfinite(self.anchor_at) else None,
             "fallAnchorAt": self.fall_anchor_at, "fallFixedWalk": self.fall_fixed_walk,
             "asked": None if self.asked is None else list(self.asked),
             "seen": [[t, s.R.tolist(), s.p.tolist(), list(s.body), s.walk] for t, s in self.seen.items()],
             "counts": dict(self.counts), "rng": self.rng.bit_generator.state}
    arrays = {"viewsN": np.array(n, np.int64),
              "viewsUV": np.concatenate([v.uv for v in vs]) if vs else np.zeros((0, 2), np.float32),
              "viewsDes": np.concatenate([v.des for v in vs]) if vs else np.zeros((0, 32), np.uint8),
              "viewsX": np.concatenate([v.X for v in vs]) if vs else np.zeros((0, 3)),
              "viewsR": np.array([v.R for v in vs]).reshape(-1, 3, 3),
              "viewsP": np.array([v.p for v in vs]).reshape(-1, 3),
              "viewsWalked": np.array([v.walked for v in vs], float),
              "viewsAnchor": np.array([v.anchor for v in vs], float)}
    return state, arrays

  def restore_kept(self, state: dict | None, arrays: dict) -> None:
    self.forget()
    if state is None:
      return
    self.walk, self.next_query = float(state["walk"]), float(state["nextQuery"])
    self.next_blocked = float(state.get("nextBlocked", 0.0))
    self.fixed_walk = float(state["fixedWalk"])
    self.last_xy = None if state["lastXY"] is None else tuple(state["lastXY"])
    a = state["asked"]
    self.jumps = int(state["jumps"])
    a_at = state.get("anchorAt", 0.0)
    self.anchor_at = -math.inf if a_at is None else float(a_at)
    self.fall_anchor_at = state.get("fallAnchorAt")
    # ...a save from before the start was kept with it: that save's own start
    self.fall_fixed_walk = state.get("fallFixedWalk", None if self.fall_anchor_at is None else self.fixed_walk)
    self.asked = None if a is None else (str(a[0]), float(a[1]), int(a[2]), int(a[3]))
    self.seen = {float(t): Seen(np.array(R), np.array(p), tuple(b), float(w)) for t, R, p, b, w in state["seen"]}
    self.counts = dict(state["counts"])
    self.rng.bit_generator.state = state["rng"]
    k = 0
    for i, n in enumerate(arrays["viewsN"]):
      n = int(n)
      self.memory.views.append(View(arrays["viewsUV"][k:k + n], arrays["viewsDes"][k:k + n], arrays["viewsX"][k:k + n],
                                    arrays["viewsR"][i], arrays["viewsP"][i], 0.0, float(arrays["viewsWalked"][i]),
                                    float(arrays["viewsAnchor"][i]) if "viewsAnchor" in arrays else 0.0))
      k += n
