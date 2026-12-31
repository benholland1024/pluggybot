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

from pluggybot.body import SEAT_HELD_M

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
#: ...and its footprint spans at most this, each axis's 5-95 % (its hips 0.45 m),
#: and at least `SPAN_BODY_M` on its wider axis (its legs apart, its trunk
#: 0.2 m deep): a post, a jamb or a table's leg is narrower.
SPAN_STANDING_M, SPAN_BODY_M = 0.45, 0.15
#: ...but a body continuing a track seen within `TRACK_KEEP_S`, in its gate,
#: may span this (`HumanoidMission._found_peers`): strict to begin, lenient to
#: go on. A robot head-on read 0.45-0.46 m, ON `SPAN_STANDING_M`, and was
#: missed every other frame; offline, in a 0.6 m gate round the truth, 0.55
#: found every head-on and follow frame and nothing out of view.
SPAN_CONTINUE_M = 0.55
#: Lying: at most this long and this high.
SPAN_LYING_M, TOP_LYING_M = 1.4, 0.7
#: The camera sees the near surface: the body's middle lies this far on along the ray.
PUSH_M = 0.10
#: Two body-like clusters in one gate whose middles' distances from it differ
#: by less than this: neither is taken (furniture nearer a word 0.6 m off than
#: its robot). With `SPAN_BODY_M`, offline: wrong finds 8 -> 2 of 1,174 in
#: view, finds 1,113 -> 1,102, false finds out of view 1 -> 0 of 1,458.
AMBIGUOUS_M = 0.5
#: ...at most this share of the gate's radius: a gate narrowed by a fresh
#: sighting trusts the nearer (its robot at 0.1 m, a chair back at 0.5 m).
AMBIGUOUS_SHARE = 0.5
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
#: A robot seen within `TRACK_KEEP_S`, its track not loose (`PeerTrack.fresh`),
#: that a frame does not find is kept off the map all the same: the points
#: this near where its track places it, m, leave for the drive unseen
#: (`HumanoidMission._found_peers`). Its body's reach from its middle (0.3 m)
#: and round 1's carried p90 (0.23 m). A head-on body read 0.45-0.46 m wide,
#: at `SPAN_STANDING_M`, missed every other frame and was laid in the other's
#: map as a wall it planned round. Past `TRACK_KEEP_S` (ten frames) a miss is
#: the map's again: a place carried that long may be off the body.
TRACK_KEEP_M, TRACK_KEEP_S = 0.5, 2.0
#: What a robot's word says to look for: standing; lying (down: fallen or
#: getting up); either (dead and not down: a death leaves the body as it stood).
SHAPES = ("standing", "lying", "either")
#: ⚠ A body with a point this few columns from the picture's left or right
#: edge is CUT by it, and teaches no offset (`HumanoidMission._found_peers`)
#: unless this robot's own belief is young after its fall
#: (`placing.Window.young`; 178 of the 295 teaches in windows of 60 s at most
#: were cut, and 117 put the place nearer its robot):
#: only its inner side is in the picture, and its middle lies on that side,
#: toward the picture's middle. B50's near-spot flights, sightings under 1.2
#: m: wholly in view (266), the place at most 0.07 m off across the line to
#: it; cut by a side edge (557), 215 over 0.10 m, 522 toward the picture's
#: middle -- at the seat, the picture's middle is the seat, and a robot 0.54-
#: 0.60 m beside it was placed on it (SimNotes, "The other robot by camera").
EDGE_COLS = 2


def columns(z: np.ndarray, n: int) -> np.ndarray | None:
  """Each of a frame's `n` points' column in its picture `z`, its points
  being `z`'s valid pixels in reading order (`DepthCamera.frame`); None
  where they are not (a frame built otherwise)."""
  if z.ndim != 2:
    return None
  valid = np.flatnonzero(~np.isnan(z).ravel())
  return valid % z.shape[1] if len(valid) == n else None


def cut(cols: np.ndarray | None, width: int, rows: np.ndarray) -> bool:
  """Whether the points `rows` reach `EDGE_COLS` of the picture's side edge."""
  if cols is None or not len(rows):
    return False
  c = cols[rows]
  return bool((c < EDGE_COLS).any() or (c >= width - EDGE_COLS).any())


def shape_for(down: bool, dead: bool) -> str:
  return "lying" if down else "either" if dead else "standing"


def _body_like(q: np.ndarray, shape: str, span_max: float = SPAN_STANDING_M) -> bool:
  span = float((np.percentile(q[:, :2], 95, axis=0) - np.percentile(q[:, :2], 5, axis=0)).max())
  top = float(np.percentile(q[:, 2], 98))
  standing = SPAN_BODY_M <= span <= span_max and top >= TOP_STANDING_M
  lying = span <= SPAN_LYING_M and top <= TOP_LYING_M
  return {"standing": standing, "lying": lying, "either": standing or lying}[shape]


def _clusters(points: np.ndarray, gate, radius: float, shape: str,
              span_max: float = SPAN_STANDING_M) -> list[tuple[float, np.ndarray, np.ndarray]]:
  """Every body-like cluster among `points` (at a body's heights, joined in
  `VOXEL_M` cells, 26-connected: two cells reach 0.14 m, so a body nearer a
  wall, side on, joins it and is found nowhere) whose middle lies within
  `radius` of `gate`, nearest first: its distance, its placement (its middle,
  the near surface pushed on along the ray) and which rows of `points` are
  its own -- every point from `FOOT_Z` to `Z_HI` over its cells or the cells
  beside them, never a disc's."""
  if not len(points):
    return []
  band = (points[:, 2] >= Z_LO) & (points[:, 2] <= Z_HI)
  near = band & (np.hypot(points[:, 0] - gate[0], points[:, 1] - gate[1]) <= radius + MEMBER_M)
  p = points[near]
  if len(p) < MIN_POINTS:
    return []
  o = p.min(axis=0)
  idx = np.floor((p - o) / VOXEL_M).astype(np.int64)
  grid = np.zeros(idx.max(axis=0) + 1, bool)
  grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
  lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
  of = lab[idx[:, 0], idx[:, 1], idx[:, 2]]
  counts = np.bincount(of, minlength=n + 1)
  at = np.floor((points[:, :2] - o[:2]) / VOXEL_M).astype(np.int64) + 1
  tall = (points[:, 2] >= FOOT_Z) & (points[:, 2] <= Z_HI) & (at >= 0).all(axis=1)
  found = []
  for k in np.flatnonzero(counts >= MIN_POINTS):
    if k == 0:
      continue
    q = p[of == k]
    mid = np.median(q[:, :2], axis=0)
    d = math.hypot(mid[0] - gate[0], mid[1] - gate[1])
    if d > radius or not _body_like(q, shape, span_max):
      continue
    cells = idx[of == k, :2]
    cols = np.zeros(cells.max(axis=0) + 3, bool)
    cols[cells[:, 0] + 1, cells[:, 1] + 1] = True
    cols = ndimage.binary_dilation(cols, structure=np.ones((3, 3), bool))
    inside = tall & (at[:, 0] < cols.shape[0]) & (at[:, 1] < cols.shape[1])
    members = np.zeros(len(points), bool)
    members[inside] = cols[at[inside, 0], at[inside, 1]]
    found.append((d, mid + PUSH_M * mid / max(1e-6, float(np.hypot(*mid))), members))
  return sorted(found, key=lambda f: f[0])


def find(points: np.ndarray, gate: tuple[float, float], radius: float, shape: str = "standing",
         span_max: float = SPAN_STANDING_M) -> tuple[np.ndarray | None, np.ndarray] | None:
  """The body nearest `gate` among `points` -- the robot frame (x ahead, y
  left, z over the floor), every pixel the part returned -- whose middle
  lies within `radius` of it, of the `shape` its word says (`SHAPES`), by
  `AMBIGUOUS_M` (or `AMBIGUOUS_SHARE` of a narrower gate) nearer than any
  other (`_clusters`): its placement (x, y)
  and which rows of `points` are its own; or, two alike, no placement (None)
  and the rows of each; or None. `span_max`: how wide one standing may be."""
  found = _clusters(points, gate, radius, shape, span_max)
  if not found:
    return None
  same = _alike(found, radius)
  if len(same) > 1:
    return None, np.logical_or.reduce([f[2] for f in same])
  return found[0][1], found[0][2]


def _alike(found: list, radius: float) -> list:
  return [f for f in found if f[0] - found[0][0] < min(AMBIGUOUS_M, AMBIGUOUS_SHARE * radius)]


def alike(points: np.ndarray, gate: tuple[float, float], radius: float, shape: str = "standing",
          span_max: float = SPAN_STANDING_M) -> list[np.ndarray]:
  """Where each of the bodies `find` found too alike to take lies (its
  placements, nearest the gate first), or [] where it took one or none."""
  found = _clusters(points, gate, radius, shape, span_max)
  same = _alike(found, radius) if found else []
  return [f[1] for f in same] if len(same) > 1 else []


def bodies(points: np.ndarray, gate: tuple[float, float], radius: float) -> list[tuple[np.ndarray, np.ndarray]]:
  """Every body standing or lying among `points` within `radius` of `gate`:
  (placement, its rows) each, nearest first."""
  return [(place, members) for _, place, members in _clusters(points, gate, radius, "either")]


#: How far from the word of a robot UNACCOUNTED (its word said it was down,
#: or this robot fell, since it was last seen, and its gate found nobody) a
#: body is looked for, on floor this robot's map holds measured free -- never
#: unknown floor, where unmapped furniture stands (`HumanoidMission._found_peers`):
#: a fall moves a body 0.7 m, and both beliefs' drifts add to it.
REANCHOR_M = 3.0
#: ...and how many frames running one such body, alone, must persist --
#: each within `REANCHOR_HOLD_M` of the last and `REANCHOR_GAP_S` after it --
#: to re-anchor its track, with one robot alone unaccounted.
REANCHOR_FRAMES, REANCHOR_HOLD_M, REANCHOR_GAP_S = 3, 0.3, 1.0
#: ...but never while, over the whole run, the word has walked `REANCHOR_WALK_M`
#: or more from its first and the place moved less than `REANCHOR_MOVED` of
#: that from its first: a robot's place walks with its word, a still thing's
#: does not (round 2's head_on d k0, furniture 1.9 m off: 0.02 m over a 0.17 m
#: walk; the least of 61 right first teaches 0.83 of its walk; SimNotes, "The
#: other robot by camera")
REANCHOR_WALK_M, REANCHOR_MOVED = 0.10, 0.5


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
#: ⚠ On the SUM since the lesson, of which its walls' turns under a degree are
#: none (`mission.WALLS_TOLD_RAD`): a charge's added up to 3 deg in minutes.
BELIEF_JUMP_M, BELIEF_JUMP_RAD = 0.10, math.radians(3.0)
#: ⚠ A BODY'S WIDTH (`body.SEAT_HELD_M`): a body found farther than this from
#: where a TAUGHT track places it teaches that track nothing, unless the track
#: is loose or this robot's own belief is young after a fall
#: (`placing.Window.young`); one holding the place taught drops the offset
#: (`PeerTrack.held_still`; `HumanoidMission._found_peers`). Unbarred, one
#: frame named a station's charger box, inside the gate round a robot out of
#: view, for that robot and moved its place 0.79 m, to 0.95 m off it: the
#: eight wrong lessons flown moved it 0.62-0.83 m, and no right one outside
#: the placing window more than 0.46 m. ⚠ FIXED, not grown
#: with the gate: a wrong lesson moves the place a hand or a step keeps off,
#: a refused right one leaves the old offset and the body kept off unnamed;
#: so after a long walk unseen a right move past it is refused until either
#: belief jumps (SimNotes, "The other robot by camera").
RETEACH_JUMP_M = SEAT_HELD_M
#: ⚠ A HAND KEEPS OFF A ROBOT ITS LOOK CANNOT SEE WHERE ITS TRACK PLACES IT
#: (`PeerTrack.sure`, `HumanoidMission.keep_out`) only while both robots
#: together have walked no more than this since the lesson, m: this robot's
#: own walk as `walked_m` counts it (0.7 m a radian turned in it, about twice
#: its path), the other's its word's path alone. A place off by more than the
#: other's own body (`reach.OTHER_BODY_M`, 0.28 m) refuses more good reaches
#: than it saves bad ones. Counted so over the camera pairs' 2.2 h of 12-31,
#: one place in ten was off by 0.04-0.2 m or more in every step up to 60, and
#: by 1.5 at 60-90, where one belief had slipped (SimNotes, "The other robot
#: by camera").
ARMS_PLACE_WALK_M = 60.0
#: The other's walk is counted off its word as this robot's own is off its
#: belief (`mission.WALK_GRAIN_M`): once over this, m, and then whole.
WORD_GRAIN_M = 0.01


@dataclass
class PeerTrack:
  """One other robot as this robot's camera knows it: where it was last
  found (`at`, this robot's map, and when, `t`), what its word said then
  (`word_then`) -- so the OFFSET between where it was seen and where it says
  it was, carried onto what it says now, places it between sightings -- how
  far this robot had walked then (`walked_then`) and its own corrections
  then (`corrected_then`; moved since by its place hold's own,
  `HumanoidMission._no_jump`, and by its walls' small turns, `_walls_turn`),
  and its own falls then (`falls_then`). `loose`:
  the gate as wide as an unseen robot's until it is seen again (its word
  said it was down, or this robot fell: a fall moves the body, never its
  belief). `still`: the frames running a body held the place taught while
  its word walked (`held_still`). `word_walked`: how far its word has WALKED
  since, its path, where `radius` reads how far it has got (`sure`), last
  counted at `counted`."""
  t: float | None = None
  at: tuple[float, float] | None = None
  word_then: tuple[float, float] | None = None
  walked_then: float = 0.0
  corrected_then: tuple[float, float, float] = (0.0, 0.0, 0.0)
  last_word: tuple[float, float] | None = None
  loose: bool = False
  falls_then: int = 0
  cand: tuple | None = None
  still: tuple[float, int] | None = None
  word_walked: float = 0.0
  counted: tuple[float, float] | None = None

  def offset(self) -> tuple[float, float]:
    if self.at is None or self.word_then is None:
      return 0.0, 0.0
    return self.at[0] - self.word_then[0], self.at[1] - self.word_then[1]

  def place(self, word) -> tuple[float, float]:
    """Where its word puts it now, carried by the last sighting's offset."""
    ox, oy = self.offset()
    return float(word[0]) + ox, float(word[1]) + oy

  def fresh(self, t: float) -> bool:
    """Seen within `TRACK_KEEP_S` of `t`, its gate not loosened since."""
    return self.at is not None and not self.loose and t - self.t <= TRACK_KEEP_S

  def radius(self, word, walked: float) -> float:
    """How far from `place` to look: the doubt both walks since added."""
    if self.at is None or self.word_then is None or self.loose:
      return GATE_UNSEEN_M
    moved = math.dist(word, self.word_then) + abs(walked - self.walked_then)
    return min(GATE_UNSEEN_M, GATE_SEEN_M + DOUBT_PER_M * moved)

  def sure(self, walked: float) -> bool:
    """Whether a hand is kept off its place with nobody in the look: taught,
    its gate not loosened since, and both robots' walks since, together,
    `ARMS_PLACE_WALK_M` at most (`walked`: this robot's own count now). ⚠ The
    other's PATH: at one drawer for an hour and a half, a robot's belief crept
    0.7 m off its body in 36 m of small walks that got it nowhere."""
    return (self.at is not None and not self.loose
            and self.word_walked + abs(walked - self.walked_then) <= ARMS_PLACE_WALK_M)

  def heard(self, word, corrected, standing: bool = True, falls: int = 0) -> None:
    """What its word says now, before a frame is searched: a jump of its
    belief or of this robot's own drops the offset; a word that it is down,
    or a fall of this robot's own since the sighting (`falls`, its count: a
    fall moves its body and not its belief), loosens the gate until it is
    seen again."""
    word = (float(word[0]), float(word[1]))
    c = tuple(float(v) for v in corrected)
    jumped = self.last_word is not None and math.dist(word, self.last_word) > WORD_JUMP_M
    d = [c[i] - self.corrected_then[i] for i in range(3)]
    mine = self.at is not None and (math.hypot(d[0], d[1]) > BELIEF_JUMP_M
                                    or abs(math.remainder(d[2], math.tau)) > BELIEF_JUMP_RAD)
    if jumped or mine:
      self.at = self.word_then = None
    if not standing or falls > self.falls_then:
      self.loose = True
    if self.counted is not None:
      gone = math.dist(word, self.counted)
      if gone > WORD_GRAIN_M:
        self.word_walked, self.counted = self.word_walked + gone, word
    self.last_word = word

  def saw(self, t: float, at, word, walked: float, corrected=(0.0, 0.0, 0.0), falls: int = 0) -> None:
    self.t, self.at, self.falls_then = t, (float(at[0]), float(at[1])), int(falls)
    self.word_then, self.walked_then = (float(word[0]), float(word[1])), float(walked)
    self.corrected_then = tuple(float(v) for v in corrected)
    self.word_walked, self.counted = 0.0, self.word_then
    self.loose, self.cand, self.still = False, None, None

  def seen(self, t: float) -> None:
    """Seen near its place but taught nothing (a body cut by the picture's
    edge, `EDGE_COLS`): fresh again (`TRACK_KEEP_S`), its offset kept."""
    self.t, self.still = t, None

  def candidate(self, t: float, at, word, walked: float, corrected, falls: int) -> bool:
    """One body alone near its word, unaccounted (`REANCHOR_*`): seen so
    `REANCHOR_FRAMES` frames running, the track learns from it (True) --
    unless it held still while the word walked (`REANCHOR_WALK_M`). Both
    distances are the farthest from the run's FIRST frame, over the whole
    run, so a run refused goes on refused while the place holds, however
    the word walks after; it ends, as any run, at a gap or a jump of the
    place, and begins again at either belief's jump, as an offset goes
    (`WORD_JUMP_M`, `BELIEF_JUMP_M`): a word jumped is no walk."""
    at = (float(at[0]), float(at[1]))
    w = (float(word[0]), float(word[1]))
    cor = tuple(float(v) for v in corrected)
    c = self.cand
    if c is not None and c[0] == t:
      return False
    if c is not None:
      d = [cor[i] - c[8][i] for i in range(3)]
      jumped = (math.dist(w, c[7]) > WORD_JUMP_M or math.hypot(d[0], d[1]) > BELIEF_JUMP_M
                or abs(math.remainder(d[2], math.tau)) > BELIEF_JUMP_RAD)
    if c is not None and t - c[0] <= REANCHOR_GAP_S and math.dist(at, c[1]) <= REANCHOR_HOLD_M and not jumped:
      self.cand = (float(t), at, c[2] + 1, c[3], c[4], max(c[5], math.dist(at, c[3])),
                   max(c[6], math.dist(w, c[4])), w, cor)
    else:
      self.cand = (float(t), at, 1, at, w, 0.0, 0.0, w, cor)
    n, moved, walk = self.cand[2], self.cand[5], self.cand[6]
    if n < REANCHOR_FRAMES or (walk >= REANCHOR_WALK_M and moved < REANCHOR_MOVED * walk):
      return False
    self.saw(t, at, word, walked, corrected, falls)
    return True

  def held_still(self, t: float, at, word) -> bool:
    """Whether a body found at `at`, too far from this track's place to teach
    it (`RETEACH_JUMP_M`), has held the place the track was taught at while
    its word walked from what it said then -- within `REANCHOR_HOLD_M`, and
    `REANCHOR_MOVED` of the walk (`REANCHOR_WALK_M` at least), as `candidate`
    refuses a still thing -- `REANCHOR_FRAMES` frames running, each within
    `REANCHOR_GAP_S` of the last (`still`, kept); a frame found elsewhere
    begins the run again. A robot's place walks with its word, so the lesson
    was a thing (B50's near-spot mall flight: a first teach 1.49 m off, its
    thing refused 799 frames as the word walked 0.69 m away)."""
    if self.at is None or self.word_then is None:
      self.still = None
      return False
    walk = math.dist((float(word[0]), float(word[1])), self.word_then)
    held = math.dist((float(at[0]), float(at[1])), self.at)
    if walk < REANCHOR_WALK_M or held >= min(REANCHOR_HOLD_M, REANCHOR_MOVED * walk):
      self.still = None
      return False
    s = self.still
    if s is not None and s[0] == t:
      return False
    n = s[1] + 1 if s is not None and t - s[0] <= REANCHOR_GAP_S else 1
    self.still = (float(t), n)
    return n >= REANCHOR_FRAMES

  def kept(self) -> list:
    return [self.t, None if self.at is None else list(self.at),
            None if self.word_then is None else list(self.word_then), self.walked_then,
            list(self.corrected_then), None if self.last_word is None else list(self.last_word), self.loose,
            self.falls_then, None if self.cand is None else [self.cand[0], list(self.cand[1]), self.cand[2],
                                                               list(self.cand[3]), list(self.cand[4]), self.cand[5],
                                                               self.cand[6], list(self.cand[7]), list(self.cand[8])],
            None if self.still is None else list(self.still),
            [self.word_walked, None if self.counted is None else list(self.counted)]]

  @classmethod
  def back(cls, kept: list) -> "PeerTrack":
    t, at, word, walked, corrected, last, loose, *later = kept
    falls, cand, still, gone = (later + [0, None, None, None][len(later):])[:4]
    if gone is None:
      # ...a save from before its walk was counted: how far its word has got
      gone = [0.0 if word is None or last is None else math.dist(word, last), last]
    return cls(t=t, at=None if at is None else tuple(at), word_then=None if word is None else tuple(word),
               walked_then=float(walked), corrected_then=tuple(corrected),
               last_word=None if last is None else tuple(last), loose=bool(loose), falls_then=int(falls),
               cand=None if cand is None or len(cand) < 9 else (float(cand[0]), tuple(cand[1]), int(cand[2]),
                                                                 tuple(cand[3]), tuple(cand[4]), float(cand[5]),
                                                                 float(cand[6]), tuple(cand[7]), tuple(cand[8])),
               still=None if still is None else (float(still[0]), int(still[1])),
               word_walked=float(gone[0]), counted=None if gone[1] is None else tuple(gone[1]))
