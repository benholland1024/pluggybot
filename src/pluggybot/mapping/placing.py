"""PLACED AGAIN AFTER A FALL, WITH NO LIDAR (#837 lane C; SimNotes, "Placed
again after a fall"): no sole is planted through a get-up, so the legs count
none of the 0.7-0.9 m it moves the body, and with no matcher nothing took it
back but a station. Up again, the D435's level frames are fitted to the map
laid before the fall -- and laid into it only once placed -- and the belief is
moved along each way the walls fix (a corridor fixes its width, never its
length).

`Window` is the fit; `HumanoidMission` opens one as a get-up stands
(`_open_placing`) and holds the map while it is open (`_fold_map`)."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, signal

from pluggybot.mapping.frontier import OCC_THRESH

#: THE GET-UP'S MOVE FROM A FALL BACKWARD, m, in the frame of the heading at
#: the fall's count (forward, left): MEASURED on the 47 typical (below) of
#: 60 back falls of the long chain (`c71-falls`, draws 0-9, both stacks;
#: the fall rows' truth): the body ended -0.67 m forward and +0.27 m left of
#: where the count found it, and less this the median left over was 0.10 m
#: (90th 0.17, worst 0.19) -- the belief, left where the fall began, 0.73.
GETUP_M = (-0.673, 0.274)
#: ...A TYPICAL GET-UP, the one it was measured on, told by what the robot
#: itself knows (never its fall row): one that stood within `TYPICAL_S` of
#: the count, turned within `TYPICAL_TURN_DEG` by the gyro, from a fall its
#: IMU leaned toward `TYPICAL_TOWARD_DEG` at the count (its top, in its own
#: frame: -180 straight back, -90 its right). MEASURED: the other 13 of the
#: 60 stood in 2.9-18 s or fell another way and moved 0.30-1.44 m off the
#: vector. The lean's bound is 15 deg wider than the fall rows' -130: the
#: IMU's filter read 13 deg off the truth at the count (lane, draw 0) --
#: and 15 deg past straight back, read across the wrap (`typical`): a fall
#: straight back (its row -178) read +170 at the count (door, draw 4).
TYPICAL_S = 2.6
TYPICAL_TURN_DEG = (-125.0, -70.0)
TYPICAL_TOWARD_DEG = (-195.0, -115.0)
#: The search's half width round the belief, m: after a typical get-up's
#: move, twice its left-over's worst (0.19 m); after any other, its whole
#: move from where the fall began, its way unknown: the 60 back falls'
#: offsets at the stand reached 1.23 m, the door's front pushes 0.35-0.56
#: (C71's calibration). ⚠ Never round the back fall's move: a front fall's
#: truth lay 1.2 m from it, and a wall seen through the door, aliased 1.8 m
#: behind, won the fit. A wider window holds more false peaks (C71's
#: probes: the door's next 0.64 of the best at 1.6 m). ⚠ A narrow window
#: whose best lands on its edge WIDENS to `WIDE_HALF_M` (`Window.widen`): the
#: gate let in a back push of 70 N s whose body stood 0.51 m from the move,
#: and a lane's corridor ran its best to the edge every fit, the narrow
#: window ending at its bound with nothing fixed (C71's calibration).
TYPICAL_HALF_M = 0.40
WIDE_HALF_M = 1.50
#: ...and in heading, rad: the belief's heading as the get-up stood was within
#: 1.4 deg of the truth in all 60 falls (the gyro holds it), so 2 deg; the
#: heading itself is the walls' to turn (`walls.WallHeading`), never this.
HALF_RAD = math.radians(2.0)
STEP_RAD = math.radians(0.5)
#: A wall point's weight falls off with its distance to the nearest wall cell
#: as exp(-d^2 / 2 sigma^2): a cell is 5 cm, a D435 return at 3 m ~2 cm.
SIGMA_M = 0.08
#: THE PEAK: offsets scoring at least `PEAK_SHARE` of the best, weighted by
#: what they score past it. A way is FIXED where the peak's spread along it is
#: under `TIGHT_SD_M` and no other peak (`RIVAL_SHARE` of the best or more,
#: `RIVAL_APART_M` or more from it) lies more than `RIVAL_AXIS_M` along it
#: (a corridor's length is a row of rivals along it, never across it).
#: MEASURED by C71's probes: the door's peak 0.015 by 0.07 m; the corridor's
#: 0.035 across, 0.25+ along (cut by the search's edge).
PEAK_SHARE = 0.95
TIGHT_SD_M = 0.10
RIVAL_SHARE = 0.8
RIVAL_APART_M = 0.35
RIVAL_AXIS_M = 0.20
#: The fewest wall points (one a 5 cm cell) a fit is made on, and the most
#: kept (the newest).
MIN_POINTS = 150
MAX_POINTS = 4000
#: ...and the fewest ON the map's walls at the best (its score times its
#: points) for any way to be fixed: 2.5 m of wall at one point a cell. The
#: park's frames put 16-22 there (score 0.03 of 550-720 points) and still
#: read a tight peak; the door's 98-258, the corridor's 85. A window opens
#: only over a field holding as many wall cells: with fewer it ends at its
#: bound, the map held for nothing (`HumanoidMission._open_placing`).
MIN_ON_WALLS = 50.0
#: ...AND THE LEAST SHARE of its points there, its score, at every fit: a window
#: that has stood and walked holds 500-1500 points, and by the count alone one in
#: ten fixed a way. MEASURED by geometry (r2_fall's review, C148): over a map of
#: 72-215 wall cells, none within 3 m, a belief 0.1-0.3 m off went 1.3-1.7 m off
#: in 5 of 63 tries, the highest wrong share 0.16; the lowest right one, of 177
#: second looks, 0.33. ⚠ Held to the second look alone it is not enough: refused
#: there, a first fit made the same move in 3 of the 5.
MIN_SHARE = 0.25
#: A fit at most once in this, s (one is ~10-30 ms: nine FFT correlations).
FIT_EVERY_S = 1.0
#: THE BOUND: a window not placed by this much walk, m, is closed and the map
#: laid again as before. ⚠ METRES, NEVER A CLOCK (C148): a served robot up from
#: a fall stands and waits for its mind -- the 8 that lived on stood 307-672 s
#: before their first step -- and one spot shows it one view: 60 s ended every
#: window there, one way fixed or none, the belief 0.3-1.1 m off for 11-21 min.
BOUND_M = 10.0
#: THE SECOND LOOK (`Window.fit`'s `again`): from this much walk on, m, all the
#: window's points are fitted once more from where it opened, as if no way had
#: been fixed, and a fit that fixes both ways at once is taken, the window's
#: end. ⚠ Until then a way the first walls fixed is never judged again, and the
#: longer one view is looked at the oftener it is the wrong wall. MEASURED by
#: geometry on 53 falls drawn for it, 300 s of standing first, over 0.30 m off
#: the robot's own map after its walk: 15 without it, 8 with it (26 at the
#: clock's end, 23 never placed); of 21 good to 0.15 m, 7 and 1 made so.
AGAIN_M = 4.0
#: ...ITS BELIEF IS YOUNG for this long from the open, s, or until both ways are
#: fixed (`Window.young`): only so long is the other robot's track taught by any
#: body (`HumanoidMission._found_peers`: the offset kept is the worse error under
#: a belief off by a fall). Never for the whole window: it stands open till its
#: robot has walked, however long that stands, and furniture would teach the track.
YOUNG_S = 60.0
#: ...AND UPRIGHT AGAIN AFTER HANGING BY AN ARM (`HumanoidMission._hangs`,
#: `_open_hung`; C148): what its legs counted as something held an arm and the
#: trunk hung off it, summed, m, from which its place is searched as after a fall
#: that is not typical. MEASURED on the one hang of two camera days: 0.19 m at
#: 10 s, 0.24 at 12, 0.30 at 14, the belief 0.13, 0.18 and 0.25 m off by then,
#: and 1.5 m after 75 s, for good.
HUNG_M = 0.30
#: The field's reach past the window, m: a D435 wall point lies within ~4 m
#: of the eye.
FIELD_PAST_M = 5.0
CELL_M = 0.05
#: A WALL POINT STANDS ABOVE THE FRAME'S OWN FLOOR, never above the IMU's
#: level (`above_floor`): a get-up pulls the attitude 1.5-3 deg off and its
#: first steps hold it 1-2 deg off for 8 s and more, and floor 2-4 m out so
#: levelled reads 0.08 m high, the wall band -- a typical get-up's first
#: frames were wall points every one, and the fit on them moved a belief 0.07
#: m from the truth 0.25 m the wrong way (C71, lane, draw 2). The floor: a
#: plane through the levelled points under `FLOOR_FIT_Z`, `FLOOR_NEAR_M` to
#: `FLOOR_FAR_M` out, fitted again on those within `FLOOR_KEEP_M` of it
#: (fitted once, low furniture tilted it 1.8 deg at rest); a frame with fewer
#: than `FLOOR_MIN_N` floor points gives the window nothing. MEASURED on ten
#: falls: 0 of 11,147 fake wall points kept, 0.06 % of the real lost.
FLOOR_FIT_Z = 0.20
FLOOR_NEAR_M, FLOOR_FAR_M = 0.6, 4.0
FLOOR_KEEP_M = 0.03
FLOOR_MIN_N = 30


def above_floor(points: np.ndarray, low: float, high: float) -> np.ndarray:
  """A level frame's points (x, y, z: its level frame, z over the floor its
  legs stand on) standing `low` to `high` above the floor the frame itself
  holds (`FLOOR_FIT_Z`), their z so measured; none where it holds too little
  floor."""
  none = np.zeros((0, 3))
  if not len(points):
    return none
  z = points[:, 2]
  r = np.hypot(points[:, 0], points[:, 1])
  floor = (z < FLOOR_FIT_Z) & (r >= FLOOR_NEAR_M) & (r <= FLOOR_FAR_M)
  a =np.column_stack([np.ones(len(points)), points[:, 0], points[:, 1]])
  plane = np.linalg.lstsq(a[floor], z[floor], rcond=None)[0]
  floor &= np.abs(z - a @ plane) < FLOOR_KEEP_M
  if floor.sum() < FLOOR_MIN_N:
    return none
  height = z - a @ np.linalg.lstsq(a[floor], z[floor], rcond=None)[0]
  keep = (height >= low) & (height <= high)
  return np.column_stack([points[keep, :2], height[keep]])


def typical(seconds: float, turn_deg: float, toward_deg: float | None) -> bool:
  """Whether a get-up was the kind `GETUP_M` was measured on."""
  lo, hi = TYPICAL_TOWARD_DEG
  return (toward_deg is not None and seconds <= TYPICAL_S
          and TYPICAL_TURN_DEG[0] <= turn_deg <= TYPICAL_TURN_DEG[1]
          and (toward_deg - lo) % 360.0 + lo <= hi)


def getup_move(heading: float) -> tuple[float, float]:
  """`GETUP_M` in the world, for a fall counted at `heading`."""
  c, s = math.cos(heading), math.sin(heading)
  f, l_ = GETUP_M
  return c * f - s * l_, s * f + c * l_


def thinned(points: np.ndarray) -> np.ndarray:
  """One point a `CELL_M` cell (the first)."""
  if not len(points):
    return points
  _, keep = np.unique(np.floor(points / CELL_M).astype(np.int64), axis=0, return_index=True)
  return points[np.sort(keep)]


class Fit:
  """One fit: the best `offset` (dx, dy, m) and `turn` (rad) about where
  the belief stood, its `score` (the points' mean weight), how many points, and each
  way judged: (unit vector, spread m, a rival along it, fixed)."""

  def __init__(self, offset, turn, score, n, ways, edge=False):
    self.offset, self.turn, self.score, self.n, self.ways = offset, turn, score, n, ways
    #: ...the best on the search's square edge: no way fixed
    self.edge = edge

  def correction(self) -> np.ndarray:
    """The move along the fixed ways."""
    d = np.zeros(2)
    for e, _, _, fixed in self.ways:
      if fixed:
        d += float(np.dot(self.offset, e)) * e
    return d


class Window:
  """A placing window: the map as the fall left it, made a field of weights
  once at the open (nothing is laid while it is open), the frames' wall
  points gathered as the belief placed them, and the ways fixed so far
  (`fixed`: unit vectors), searched `half_m` either side of `centre`, the
  belief as the window opened, moved with each fix."""

  def __init__(self, grid, centre, half_m: float, walked_m: float,
               fixed: list | None = None, last_fit_t: float | None = None,
               field_at=None, t0: float = 0.0) -> None:
    self.grid = grid
    self.centre = np.array(centre, dtype=float)
    #: ...where the field was laid out round (the centre at the open): kept,
    #: or a restore lays it out round a moved centre and fits otherwise
    self.field_at = np.array(centre if field_at is None else field_at, dtype=float)
    self.half_m, self.walked0, self.t0 = float(half_m), float(walked_m), float(t0)
    self.fixed = [np.asarray(e, dtype=float) for e in (fixed or [])]
    self.last_fit_t = last_fit_t
    self.points = np.zeros((0, 2))
    self._field()

  def _field(self) -> None:
    g = self.grid
    res = g.resolution
    reach = self.half_m + FIELD_PAST_M
    rows, cols = g.grid.shape
    cx, cy = self.field_at
    self.ix0 = max(int(math.floor((cx - reach - g.x_min) / res)), 0)
    self.iy0 = max(int(math.floor((cy - reach - g.y_min) / res)), 0)
    ix1 = min(int(math.ceil((cx + reach - g.x_min) / res)), cols)
    iy1 = min(int(math.ceil((cy + reach - g.y_min) / res)), rows)
    occ = g.grid[self.iy0:iy1, self.ix0:ix1] > OCC_THRESH
    self.walls = int(occ.sum())
    if not occ.any():
      self.field = np.zeros(occ.shape)
      return
    d = ndimage.distance_transform_edt(~occ) * res
    self.field = np.exp(-0.5 * (d / SIGMA_M) ** 2)

  def add(self, points: np.ndarray) -> None:
    """A frame's wall points, in the world as the belief places them now."""
    if len(points):
      self.points = thinned(np.concatenate([self.points, points]))[-MAX_POINTS:]

  def placed(self, d: np.ndarray, ways: list) -> None:
    """The belief moved by `d` along `ways`, now fixed: the points it
    placed and the centre with it."""
    self.points = self.points + d
    self.centre = self.centre + d
    self.fixed.extend(np.asarray(e, dtype=float) for e in ways)

  def turned(self, turn: float, about) -> None:
    """The belief's heading turned by `turn` (the walls') where it stands,
    `about` (x, y): the points it placed turned with it, as its next frame
    will be placed."""
    if not len(self.points):
      return
    c, s = math.cos(turn), math.sin(turn)
    rel = self.points - np.asarray(about, dtype=float)
    self.points = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], axis=1) \
        + np.asarray(about, dtype=float)

  def widen(self) -> None:
    """The search to `WIDE_HALF_M`, its field laid again round where it
    opened."""
    self.half_m = WIDE_HALF_M
    self._field()

  @property
  def moved(self) -> np.ndarray:
    """What its fixes have moved the belief by since it opened."""
    return self.centre - self.field_at

  def again(self, walked_m: float) -> bool:
    """Whether the second look is due (`AGAIN_M`)."""
    return walked_m - self.walked0 >= AGAIN_M

  def ends(self, walked_m: float) -> bool:
    """At the bound."""
    return walked_m - self.walked0 >= BOUND_M

  def young(self, t: float) -> bool:
    """Whether the belief is still as its fall left it (`YOUNG_S`)."""
    return t - self.t0 < YOUNG_S and len(self.fixed) < 2

  def due(self, t: float) -> bool:
    return self.last_fit_t is None or t - self.last_fit_t >= FIT_EVERY_S - 1e-9

  def fit(self, t: float, about=None, again: bool = False) -> Fit | None:
    """The points against the field, its turns tried about `about`, where
    the belief stands (the centre if None), or None where there are too few
    or no walls to fit them to. `again`: the second look (`AGAIN_M`), the
    points where they would lie had no way been fixed since the window
    opened, its offset from there, and both ways judged afresh."""
    self.last_fit_t = float(t)
    n = len(self.points)
    if n < MIN_POINTS or not self.walls:
      return None
    g = self.grid
    res = g.resolution
    k = int(round(self.half_m / res))
    rows, cols = self.field.shape
    pad = np.pad(self.field, k)
    best_s, best_turn, per = -1.0, 0.0, None
    # ⚠ About the belief, so the offset is its own move (the turn is the
    # walls'): about the centre, the offset took up the turn's swing of the
    # belief, 13 cm at 5 m and 1.5 deg
    pivot = self.centre if about is None else np.asarray(about, dtype=float)
    rel = self.points - pivot
    if again:
      pivot = pivot - self.moved
    for turn in np.arange(-HALF_RAD, HALF_RAD + 1e-12, STEP_RAD):
      c, s = math.cos(turn), math.sin(turn)
      q = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], axis=1) + pivot
      ix = np.floor((q[:, 0] - g.x_min) / res).astype(np.int64) - self.ix0
      iy = np.floor((q[:, 1] - g.y_min) / res).astype(np.int64) - self.iy0
      ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
      if not ok.any():
        continue
      ix, iy = ix[ok], iy[ok]
      x0, y0 = int(ix.min()), int(iy.min())
      hist = np.zeros((int(iy.max()) - y0 + 1, int(ix.max()) - x0 + 1))
      np.add.at(hist, (iy - y0, ix - x0), 1.0)
      sub = pad[y0:y0 + hist.shape[0] + 2 * k, x0:x0 + hist.shape[1] + 2 * k]
      scores = signal.correlate(sub, hist, mode="valid", method="fft") / n
      per = scores if per is None else np.maximum(per, scores)
      m = float(scores.max())
      if m > best_s:
        best_s, best_turn = m, float(turn)
    if per is None or best_s <= 0.0:
      return None
    return self._judge(per, best_s, best_turn, n, k, res, [] if again else self.fixed)

  def _judge(self, per: np.ndarray, best: float, turn: float, n: int, k: int, res: float,
             fixed: list) -> Fit:
    offs = (np.arange(2 * k + 1) - k) * res
    jy, jx = np.unravel_index(int(np.argmax(per)), per.shape)
    at = np.array([offs[jx], offs[jy]])
    gy, gx = np.meshgrid(offs, offs, indexing="ij")
    w = np.clip(per - PEAK_SHARE * best, 0.0, None)
    peak = w > 0
    if peak.sum() > 1:
      pts = np.stack([gx[peak], gy[peak]])
      cov = np.cov(pts, aweights=w[peak]) + np.eye(2) * res * res / 12.0
    else:
      cov = np.eye(2) * res * res / 12.0
    span = 2 * int(round(RIVAL_APART_M / res)) + 1
    tops = (per == ndimage.maximum_filter(per, size=span, mode="constant", cval=-1.0)) \
        & (per >= RIVAL_SHARE * best)
    rivals = np.stack([gx[tops], gy[tops]], axis=1) - at
    rivals = rivals[np.hypot(rivals[:, 0], rivals[:, 1]) >= RIVAL_APART_M]
    if fixed:
      e = fixed[0]
      axes = [np.array([-e[1], e[0]])] if len(fixed) == 1 else []
    else:
      _, vec = np.linalg.eigh(cov)
      axes = [vec[:, 0], vec[:, 1]]
    # ...a best on the search square's edge may lie past it, and a way judged
    # there may be cut short (the ways are the peak's, never the square's):
    # it fixes none
    edge = float(np.max(np.abs(at))) >= self.half_m - res - 1e-9
    ways = []
    for e in axes:
      sd = float(math.sqrt(max(float(e @ cov @ e), 0.0)))
      rival = bool(len(rivals) and np.any(np.abs(rivals @ e) > RIVAL_AXIS_M))
      ways.append((e, sd, rival, sd < TIGHT_SD_M and not rival and not edge
                   and best * n >= MIN_ON_WALLS and best >= MIN_SHARE))
    return Fit(at, turn, best, n, ways, edge)

  def kept_state(self) -> tuple[dict, dict]:
    return ({"centre": [float(v) for v in self.centre],
             "fieldAt": [float(v) for v in self.field_at], "halfM": self.half_m, "t0": self.t0,
             "walked0": self.walked0, "fixed": [[float(v) for v in e] for e in self.fixed],
             "lastFitT": self.last_fit_t},
            {"placingPoints": self.points.copy()})

  @classmethod
  def from_kept(cls, grid, state: dict, arrays: dict) -> "Window":
    w = cls(grid, state["centre"], state["halfM"], state["walked0"],
            fixed=state["fixed"], last_fit_t=state["lastFitT"], field_at=state["fieldAt"],
            t0=state["t0"])
    w.points = np.asarray(arrays["placingPoints"], dtype=float).reshape(-1, 2)
    return w
