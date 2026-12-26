"""The other robot in a D435 frame, by depth alone (#837 lane B): with no LIDAR
the camera's pixels carry no owner, so a body is FOUND among them where the
other robot's word -- and what the last sighting taught of that word -- says
to look (`find`), and carried between sightings by its word (`PeerTrack`).

Nothing here reads the simulator: the points are the part's (a range a pixel,
its noise and dropout), the word is what the other robot says over the
network (its believed pose, with its own drift in it). docs/SimNotes.md, "The
other robot by camera", has the measurements behind each number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

#: A body's points lie this high: off the floor's noise, under a standing
#: humanoid's head (1.55 m).
Z_LO, Z_HI = 0.15, 1.70
#: The cell its points are joined in, m: a body 0.1 m off a wall stays apart
#: from it at 3 m (the D435's noise 0.0036 z^2: 3 cm).
VOXEL_M = 0.07
#: Fewer points than this is no body (one standing at 3 m gives ~270 of the
#: 120x70 frame's, at 2 m ~600).
MIN_POINTS = 30
#: Standing: its points reach at least this high (a chair's seat is 0.45 m,
#: but its back rises past it: the shape and the gate tell them apart too).
TOP_STANDING_M = 0.45
#: ...and its footprint spans at most this, each axis's 5-95 % (its hips 0.45 m).
SPAN_STANDING_M = 0.45
#: Lying: at most this long and this high.
SPAN_LYING_M, TOP_LYING_M = 1.4, 0.7
#: The camera sees the near surface: the body's middle lies this far on along the ray.
PUSH_M = 0.10
#: The points searched reach this far past the gate: a body's whole width.
MEMBER_M = 0.40
#: Under this is the floor (its noise 3 cm at 3 m); a found body's own points
#: run from here up, its feet with them: the lowest a frame folds into the
#: layer (`LOW_MIN_Z`, 0.08 m) is above it.
FOOT_Z = 0.04
#: A robot that says it is plugged in stands where the station's fix put it
#: (its word right to centimetres): pressed to the station, its points join
#: the station's and no body is found, so the points this near its word are
#: its own all the same -- out of the map, into the drive -- and no sighting.
PLUGGED_KEEP_M = 0.35
#: What a robot's word says to look for: standing; lying (down: fallen or
#: getting up); either (dead and not down: a death leaves the body as it stood).
SHAPES = ("standing", "lying", "either")


def shape_for(down: bool, dead: bool) -> str:
  return "lying" if down else "either" if dead else "standing"


def _body_like(q: np.ndarray, shape: str) -> bool:
  span = float((np.percentile(q[:, :2], 95, axis=0) - np.percentile(q[:, :2], 5, axis=0)).max())
  top = float(np.percentile(q[:, 2], 98))
  standing = span <= SPAN_STANDING_M and top >= TOP_STANDING_M
  lying = span <= SPAN_LYING_M and top <= TOP_LYING_M
  return {"standing": standing, "lying": lying, "either": standing or lying}[shape]


def _nearest(p: np.ndarray, gate, radius: float, shape: str, voxel: float):
  """The body-like cluster of `p` (joined in `voxel` cells, 26-connected:
  two cells reach 0.14 m, so a body nearer a wall, side on, joins it and is
  found nowhere) whose middle is
  nearest `gate` within `radius`: its middle, its points' cells and the
  cells' origin, or None."""
  o = p.min(axis=0)
  idx = np.floor((p - o) / voxel).astype(np.int64)
  grid = np.zeros(idx.max(axis=0) + 1, bool)
  grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
  lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
  of = lab[idx[:, 0], idx[:, 1], idx[:, 2]]
  counts = np.bincount(of, minlength=n + 1)
  best, best_d = None, math.inf
  for k in np.flatnonzero(counts >= MIN_POINTS):
    if k == 0:
      continue
    q = p[of == k]
    mid = np.median(q[:, :2], axis=0)
    d = math.hypot(mid[0] - gate[0], mid[1] - gate[1])
    if d <= radius and d < best_d and _body_like(q, shape):
      best, best_d = (mid, idx[of == k, :2], o), d
  return best


def find(points: np.ndarray, gate: tuple[float, float], radius: float,
         shape: str = "standing") -> tuple[np.ndarray, np.ndarray] | None:
  """The body nearest `gate` among `points` -- the robot frame (x ahead, y
  left, z over the floor), every pixel the part returned -- whose middle
  lies within `radius` of it, of the `shape` its word says (`SHAPES`):
  joined in `VOXEL_M` cells. Returns its
  placement (x, y) and which rows of `points` are its own -- every point
  from `FOOT_Z` to `Z_HI` over its cells or the cells beside them, never a
  disc's -- or None."""
  if not len(points):
    return None
  band = (points[:, 2] >= Z_LO) & (points[:, 2] <= Z_HI)
  near = band & (np.hypot(points[:, 0] - gate[0], points[:, 1] - gate[1]) <= radius + MEMBER_M)
  p = points[near]
  if len(p) < MIN_POINTS:
    return None
  got = _nearest(p, gate, radius, shape, VOXEL_M)
  if got is None:
    return None
  mid, cells, o = got
  place = mid + PUSH_M * mid / max(1e-6, float(np.hypot(*mid)))
  # ...its own: over its cells and the ring beside them, feet to head
  cols = np.zeros(cells.max(axis=0) + 3, bool)
  cols[cells[:, 0] + 1, cells[:, 1] + 1] = True
  cols = ndimage.binary_dilation(cols, structure=np.ones((3, 3), bool))
  at = np.floor((points[:, :2] - o[:2]) / VOXEL_M).astype(np.int64) + 1
  inside = ((points[:, 2] >= FOOT_Z) & (points[:, 2] <= Z_HI) & (at >= 0).all(axis=1)
            & (at[:, 0] < cols.shape[0]) & (at[:, 1] < cols.shape[1]))
  members = np.zeros(len(points), bool)
  members[inside] = cols[at[inside, 0], at[inside, 1]]
  return place, members


#: The gate round where a robot never yet seen should be: its word alone,
#: both robots' drifts in it (a lane-C camera chain ends 0.18 m off at the
#: median, 0.5 m at most), m.
GATE_UNSEEN_M = 1.5
#: Round a sighting carried by its word: this, and `DOUBT_PER_M` of every
#: metre either robot moved since, up to `GATE_UNSEEN_M`.
GATE_SEEN_M = 0.6
#: A walk's drift is 2-4 % of its distance (`odometry`, lane C's courses).
DOUBT_PER_M = 0.05


#: The word moved more than a walk could between two frames (0.5 m/s, 0.2 s):
#: its belief jumped (a station's fix, a map dropped), and the offset goes.
WORD_JUMP_M = 0.3
#: This robot's own belief moved this far by a correction (`odo.corrected`,
#: the knees' memory's `KNEE_JUMP_M` / `KNEE_JUMP_RAD`): the offset goes.
BELIEF_JUMP_M, BELIEF_JUMP_RAD = 0.10, math.radians(3.0)


@dataclass
class PeerTrack:
  """One other robot as this robot's camera knows it: where it was last
  found (`at`, this robot's map, and when, `t`), what its word said then
  (`word_then`) -- so the OFFSET between where it was seen and where it says
  it was, carried onto what it says now, places it between sightings -- how
  far this robot had walked then (`walked_then`) and its own corrections
  then (`corrected_then`). `loose`: the gate as wide as an unseen robot's
  until it is seen again (its word said it was down: a fall moves the body,
  never its belief)."""
  t: float | None = None
  at: tuple[float, float] | None = None
  word_then: tuple[float, float] | None = None
  walked_then: float = 0.0
  corrected_then: tuple[float, float, float] = (0.0, 0.0, 0.0)
  last_word: tuple[float, float] | None = None
  loose: bool = False

  def offset(self) -> tuple[float, float]:
    if self.at is None or self.word_then is None:
      return 0.0, 0.0
    return self.at[0] - self.word_then[0], self.at[1] - self.word_then[1]

  def place(self, word) -> tuple[float, float]:
    """Where its word puts it now, carried by the last sighting's offset."""
    ox, oy = self.offset()
    return float(word[0]) + ox, float(word[1]) + oy

  def radius(self, word, walked: float) -> float:
    """How far from `place` to look: the doubt both walks since added."""
    if self.at is None or self.word_then is None or self.loose:
      return GATE_UNSEEN_M
    moved = math.dist(word, self.word_then) + abs(walked - self.walked_then)
    return min(GATE_UNSEEN_M, GATE_SEEN_M + DOUBT_PER_M * moved)

  def heard(self, word, corrected, standing: bool = True) -> None:
    """What its word says now, before a frame is searched: a jump of its
    belief or of this robot's own drops the offset; a word that it is down
    loosens the gate until it is seen again."""
    word = (float(word[0]), float(word[1]))
    c = tuple(float(v) for v in corrected)
    jumped = self.last_word is not None and math.dist(word, self.last_word) > WORD_JUMP_M
    d = [c[i] - self.corrected_then[i] for i in range(3)]
    mine = self.at is not None and (math.hypot(d[0], d[1]) > BELIEF_JUMP_M
                                    or abs(math.remainder(d[2], math.tau)) > BELIEF_JUMP_RAD)
    if jumped or mine:
      self.at = self.word_then = None
    if not standing:
      self.loose = True
    self.last_word = word

  def saw(self, t: float, at, word, walked: float, corrected=(0.0, 0.0, 0.0)) -> None:
    self.t, self.at = t, (float(at[0]), float(at[1]))
    self.word_then, self.walked_then = (float(word[0]), float(word[1])), float(walked)
    self.corrected_then = tuple(float(v) for v in corrected)
    self.loose = False

  def kept(self) -> list:
    return [self.t, None if self.at is None else list(self.at),
            None if self.word_then is None else list(self.word_then), self.walked_then,
            list(self.corrected_then), None if self.last_word is None else list(self.last_word), self.loose]

  @classmethod
  def back(cls, kept: list) -> "PeerTrack":
    t, at, word, walked, corrected, last, loose = kept
    return cls(t=t, at=None if at is None else tuple(at), word_then=None if word is None else tuple(word),
               walked_then=float(walked), corrected_then=tuple(corrected),
               last_word=None if last is None else tuple(last), loose=bool(loose))
