"""Scan matching (issue #386): each LIDAR scan is aligned against the robot's
own map BEFORE it is fused, and the pose it aligns to is the one the map is
laid through, the planner plans from and the other robot is told.

Hector SLAM's method (Kohlbrecher et al. 2011): Gauss-Newton on a smooth
function of the map -- here the SIGNED DISTANCE to the nearest wall, a
chamfer transform of the occupied cells read between cell centres, so a
point pulls on the pose from up to `REACH_M` away and its residual is
metres. Odometry's prediction is a term of the same fit (a robust prior),
the scan may fix only the directions its walls face (`DEGENERATE`), a fit
the map disagrees with is past the field's reach and a bounded search
finds where to fit from (`_search`) -- as does one that slid or that the
walls only partly agree with (`DOUBT_*`, issue #681) -- a robot its map
keeps refusing is lost past that search and searches wider (`_relocate`,
issue #422), up from a fall a take stands only where a wider look holds no
better place, and a fit that slid is looked round as well (`_outdone`, issue
#681), and a scan goes into the map only when a fit was taken and the robot
has moved (`Match.fuse`, `ScanMatcher.fuses`).
docs/SimNotes.md, "The map stays true under drift", "Lost after a long
explore, and found again", "The storeroom keeps an error" and "A get-up
moves the body past the search's window", has why each piece is there and
what it measured.

Deterministic: no threads, and every sum is numpy's own loop in a fixed
order -- never a BLAS product, whose summation order is the library's.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import ndimage

from pluggybot.mapping.frontier import OCC_THRESH

#: How far a scan point is pulled from, m: past it the field is flat and a
#: point pulls on nothing -- new geometry, a door that opened, a moved bin.
REACH_M = 0.30
#: Unseen cells this close behind a wall are its inside, cells: a thin wall
#: is one cell, and its returns land on both sides of that cell's centre.
BEHIND_CELLS = 2.0
#: Returns at or past this range are left out, m: the map's own reach
#: (`lidar.MAX_RANGE`) since #560, the park's middle 8 m from its nearest
#: fence. ⚠ A WALL AT THE REACH IS SEEN SHORT where its long draws are
#: clipped to "no return": the C1 2D LIDAR's far wall pulled the pose 32 mm
#: a scan, so its cut was 6.5 m. The band's sigma there is 2.4 cm and it
#: reads a surface by its returns' median: matched from the true pose where
#: a scan has returns 7.5-8 m out, the pull was 1.0 mm (p95 2.1) at 8.0
#: against 0.8 (1.9) at 6.5, and the park's middle went from its heading
#: unpinned at 71 % of places to 26 % (`lidar_spike.py --probe`, the band);
#: flown, the belief's worst error was a median 0.13 m against 0.15 (the
#: drift spike, eight flights an arm on one pod; SimNotes, "The grown world").
MATCH_RANGE_M = 8.0
#: ...and returns nearer than this, m: what the hands work on -- the
#: station's box, the plug in the hand, a drawer, a door -- each low surface
#: struck by one ring or two at the part's noisiest (4 cm at 0.2 m), where a
#: far wall is struck by ten. MEASURED (#581's stage 2): with them, a dock's
#: matcher moved the belief 40-67 cm in 16-19 s, a seat step walked by the
#: belief stopped 3.6 cm inside the seat, and 2 of 3 wide starts never lined
#: up; without them, 26-41 cm, and 3 of 3 docked.
MATCH_MIN_M = 1.0
#: The field is recomputed after this much travel from where it was, m, or
#: this many fused scans: 5 ms a refresh; a fresher field did no better.
REFRESH_M = 1.0
REFRESH_SCANS = 20
#: The field's window, m either way: a point outside it pulls on nothing.
#: ⚠ SHORT OF MATCH_RANGE_M AND A REFRESH'S TRAVEL ON PURPOSE (#560): grown
#: to their 9 m, the static probe pinned the park's middle better (19 % of
#: places unpinned against 26) on a map laid from the true poses, but flown
#: on the robot's own map the drift spike's worst error was a median 0.21 m
#: against 0.13 at 7.5 (the same eight flights, five worse, one 0.13 to 0.47).
WINDOW_M = 7.5
#: The robust weight's scale, m (Cauchy): a point this far off its wall
#: counts half, one three times as far a tenth.
ROBUST_M = 0.05
#: A point this close to a mapped wall at the matched pose is an inlier, m,
#: and a match needs MIN_INLIERS of them: fewer is a map too thin to say
#: where the robot is (a day's first scans, a new room).
INLIER_M = 0.10
MIN_INLIERS = 40
#: Gauss-Newton iterations, at most, and the step under which it stops.
MAX_ITER = 8
CONVERGED_M = 5e-4
#: The most one scan may move the pose: past it the fit may have found
#: another wall to sit on, so its correction is never taken -- the bounded
#: search's pose may be (DOUBT_*), else the scan is refused and not fused
#: ("slid").
MAX_STEP_M = 0.15
MAX_STEP_RAD = math.radians(5.0)
#: ODOMETRY'S PRIOR, in points' worth (a unit-gradient point adds 1): how
#: hard the fit is held to the pose odometry predicted. Without it every
#: scan put the map's quantisation into the pose -- a wall's surface lies
#: anywhere in the 5 cm cell it marks -- and with perfect odometry the
#: house read 5-12 cm and 0.8 deg off (MEASURED, replayed flights).
PRIOR_XY = 300.0
PRIOR_TH = 300.0
#: ...and it is ROBUST (Cauchy): a disagreement past this is odometry
#: wrong, not the map, and the prior lets go. MEASURED: wheels spinning on
#: the lab's feed plate pumped ~10 mm of travel a scan for 12 s; a plain
#: prior held on to it, the fit left its basin and turned the pose 12 deg
#: to explain it, and the robot drove home 3.4 m out.
PRIOR_SCALE = 0.005
#: A direction whose information, read off the walls' SMOOTHED normals over
#: the inliers, is under this share of the points in the fit (and under
#: DEGENERATE points in all) is one the walls do not fix: there the pose
#: stays odometry's. MEASURED on synthetic scans: a straight corridor
#: 0.003 along it, a room 0.34 at its weakest. Off the raw gradient a
#: corridor read 0.12 -- 5 cm cells make a straight wall step -- and a
#: threshold that held it also held the lab's weak direction during the
#: plate's pump, where odometry was the thing that was wrong.
DEGENERATE_SHARE = 0.05
DEGENERATE = 12.0
#: The walls' normals are read off the field averaged over a box this many
#: cells wide (`refresh`).
NORMAL_BOX_CELLS = 5
#: Rotation against translation, m: one radian at LEVER_M is LEVER_M metres.
LEVER_M = 1.0
#: A fit whose inliers are under this share of the points on mapped cells
#: is "inconsistent": the pose is off by more than the fit reaches. The
#: search (`_search`) then looks this far round the prediction, in these
#: turns, and a pose it finds must put this share on walls to be taken.
LOST_SHARE = 0.5
SEARCH_M = 0.6
SEARCH_RAD = math.radians(6.0)
SEARCH_STEP_RAD = math.radians(1.0)
FOUND_SHARE = 0.75
#: ⚠ A FIT THE WALLS ONLY PARTLY AGREE WITH IS DOUBTED (issue #681): one
#: that held a direction, or whose weakest direction rests on under
#: DOUBT_WEAK_SHARE of its points, with under DOUBT_HELD_SHARE of them on
#: walls, is searched as an inconsistent one is -- and a slid one too -- a
#: pose found taken only at DOUBT_FOUND_SHARE with every direction fixed,
#: and never one this rule would doubt; found nothing, it is what it was
#: ("doubted": the fit's correction stands and its scan is laid in, as `ok`;
#: a slid one stays refused). MEASURED at the storeroom's counter: the side
#: walls kept a fit `ok` 0.3-0.4 m off along the counter at 40 of 40 poses,
#: its scan laid in, and the copy kept the error for hours (Luca, 11-08,
#: 0.58 m); toward the counter its front, its props and the wall behind
#: "fix" that direction on 0.05-0.19 of the points (median 0.075). ⚠ NEVER
#: ON THE SHARE ALONE: a copy of the room already in the map lowers a right
#: belief's share as an error does, and doubted under 0.8 on walls, the
#: search took the copy (35 of 40 poses round the counter on a live map of
#: 11-09, the base none), where the right belief's weakest direction rests
#: on 0.12-0.30. From the truth over the house, 17 fits of 7,840 are
#: doubted, and 2 moved over 0.1 m (the stairs, the base's own). ⚠ NOT LAID
#: IN, doubted scans starved the map of new ground: from the mall's station
#: no walk found a route.
DOUBT_HELD_SHARE = 0.95
DOUBT_WEAK_SHARE = 0.10
DOUBT_FOUND_SHARE = 0.9
#: ⚠ A SLID FIT'S SEARCH IS TAKEN ONLY WHERE THE FIT SLID, within
#: DOUBT_SLID_M and DOUBT_SLID_RAD of its correction: on a live map of 11-09
#: a belief 0.1 m off slid 0.17 m toward one copy of the counter and the
#: search found another 0.25 m away (13 poses of 40, the base refusing all);
#: the counter's take-backs ended within 0.053 m and 0.74 deg of the slide.
DOUBT_SLID_M = 0.08
DOUBT_SLID_RAD = math.radians(1.5)
#: ⚠ ...AND A DOUBT IS SEARCHED AT MOST ONCE IN DOUBT_EVERY SCANS THE
#: MATCHER IS HANDED (a second at the LIDAR's rate), afresh wherever the
#: belief is put somewhere new (a fix, a relocation; a stand-up forgets the
#: map); between, a fit is what it was. ⚠ NOT AFRESH AT `fuse_next`: the
#: Navigator calls it at every scan it does not map. A search costs ~25 ms
#: against a match's 0.5, and standing among clutter the map lacked, 600 of
#: 600 scans in a minute were doubted (#681's review).
DOUBT_EVERY = 10
#: ⚠ ...AND ITS SEARCH TAKES ONLY THE ONE PLACE IN ITS WINDOW THAT EXPLAINS
#: THE SCAN: none UNIQUE_M or more from the best puts DOUBT_RIVAL_SHARE of
#: the best's points on walls, each place at its best turn (the search's own
#: cell counts, where RIVAL_SHARE weighs the wide search's fitted inliers).
#: MEASURED on a drift flight (seed 19 from the hall): along a sidewalk -- a
#: wall and a fence, parallel, nothing across -- every place scored
#: 0.95-1.00 of the best, and the search took the best 25 times, each a few
#: points ahead and up to 0.6 m behind the robot, until it was 5.95 m off;
#: at the counter the rival is the alias 0.6 m east, 0.75 of the truth. ⚠ IN
#: ITS WINDOW ONLY: a belief further off than SEARCH_M along a fence of
#: panels a metre apart was taken onto the alias a metre from the truth (the
#: base kept its 0.75 m); the served sidewalks repeat nothing.
DOUBT_RIVAL_SHARE = 0.9
#: ⚠ ...AND ONLY A PLACE THAT PUTS DOUBT_GAIN AS MANY OF THE SCAN'S POINTS ON
#: WALLS AS THE FIT IT WOULD REPLACE (`at`: never the pose asked about, which
#: a fit corrected across a sidewalk would make a gain of anything along
#: it): on open ground a weakly fixed fit's search found places 1.00-1.11 as
#: good, each a coin toss (four takes on the street in 5 s of a drift flight
#: moved the belief 10 cm away and 9 cm back), where the counter's
#: take-backs gained 1.21-2.1 over the fit (medians 1.34-1.74 by map).
DOUBT_GAIN = 1.2
#: ⚠ A ROBOT ITS MAP KEEPS REFUSING IS LOST PAST THE SEARCH'S REACH (issue
#: #422): after LOST_RUN scans running "inconsistent" -- any other verdict
#: breaks the run -- and every LOST_RUN more, the search looks WIDE_M and
#: WIDE_RAD round the belief (`_relocate`): on a lattice WIDE_STRIDE cells
#: apart with the walls widened to cover it, then cell by cell round its
#: best. A pose it finds must clear FOUND_SHARE with all three directions
#: fixed; explain the scan best of the WIDE_TRIES best PLACES (lattice poses
#: UNIQUE_M apart at any heading: one spot at three headings is one place,
#: and would hide a second), none of the others found explaining it as well
#: (RIVAL_SHARE); and be found AGAIN by the next wide search, the same
#: correction within UNIQUE_M and UNIQUE_RAD. ⚠ ONCE IS A
#: COINCIDENCE: on a sidewalk whose thin wall the map had eroded (#401), a
#: pose 1.8 m along it explained a scan better than the truth did, and the
#: next search took a different one.
LOST_RUN = 10
WIDE_M = 2.0
WIDE_RAD = math.radians(15.0)
WIDE_STRIDE = 4
WIDE_TRIES = 3
UNIQUE_M = 0.5
UNIQUE_RAD = math.radians(5.0)
#: ...and a second place found stops a relocation only if it puts this
#: share of the best's inliers on walls: a twin room explains the scan as
#: well, to the noise. MEASURED: a pose 2 m off, most of the scan past the
#: map's edge and the rest on its walls, was "found" with 216 inliers where
#: the truth had 359 (0.60), and refused a relocation the truth had earned.
RIVAL_SHARE = 0.9
#: ⚠ A ROBOT UP FROM A FALL SEARCHES EVERY HEADING (issue #690): its
#: odometry is held through the get-up and its heading is its IMU's, so a
#: heading the fall turned unseen stays turned, past WIDE_RAD for good (the
#: other robot's blocking interrupt, 11-12: 120 deg, refused for 26 minutes).
#: After `fell`, the next TURNED_SEARCHES wide searches that find nothing
#: (the served one runs first) look again at every heading (`_turned`): the
#: lattice WIDE_STRIDE cells and TURNED_STEP_RAD apart within WIDE_M, scored
#: on at most TURNED_POINTS returns within TURNED_RANGE_M, the walls widened
#: by the step's arc there; its TURNED_TRIES best poses, two at one place
#: TURNED_ALIAS_RAD apart counted two, each searched cell by cell and fitted;
#: one taken as the wide search takes one (FOUND_SHARE with every direction
#: fixed, no rival at TURNED_RIVAL_SHARE at any heading), found AGAIN by the
#: next, carried there by odometry. MEASURED (docs/SimNotes.md, "A heading
#: lost in a fall, searched for at every heading"): in the lobby, a scan
#: turned 180 deg fits as well as the truth, so half its knocked get-ups are
#: refused, never taken wrong; ~0.1 s a search.
TURNED_SEARCHES = 6
TURNED_TRIES = 5
TURNED_STEP_RAD = math.radians(2.0)
TURNED_RANGE_M = 6.0
TURNED_POINTS = 150
TURNED_ALIAS_RAD = math.radians(20.0)
#: ⚠ ...ITS RIVAL A FIND THIS SHARE AS GOOD, not RIVAL_SHARE's 0.9: at every
#: heading a hall's half turn is always looked at, and it can explain the
#: scan better than the truth. MEASURED in the lobby: over 1,062 knocked
#: get-ups, at 0.9 one was taken onto it walking on, 3.03 m and 180 deg off
#: (the truth 0.889, then 0.867, of the half turn's points on walls); at 0.8
#: none, and 517 taken right where 0.9 took 525.
TURNED_RIVAL_SHARE = 0.8
#: ⚠ ...AND ONLY WHILE THE BELIEF IS WITHIN TURNED_NEAR_M OF WHERE IT STOOD
#: UP: walked on with its heading off, it has walked another way than the
#: body, the truth leaves the lattice and the hall's scan turned half round
#: is left to fit unrivalled. MEASURED, walking on knocked 120 deg in the
#: lobby: the poses taken right were found 0.02-0.88 m from the stand's
#: belief (all but three within 0.5), 5 of 118 taken onto the half turn,
#: 1.4-4.7 m off, at 1.24-1.73 m.
TURNED_NEAR_M = 0.5
#: ⚠ UP FROM A FALL A TAKE STANDS ONLY WHERE A WIDER LOOK HOLDS NO BETTER
#: PLACE (issue #681's fourth round; `fell`, `_outdone`): a get-up moves the
#: body with the odometry held -- at the storeroom's counter a median 0.87 m,
#: past SEARCH_M in 72 falls of 84 -- so the truth lies outside the bounded
#: search's window, and its best inside it, or the fit itself, was the place
#: where the counter's face lies on the wall 0.6 m behind it: 76 % of the
#: scan on walls, every direction fixed, `ok` ever after (19 of 84 falls
#: ended 0.4-1.1 m off; live on 11-14, four of five, kept 33-87 minutes).
#: The fall's doubt ends with the first take that stands, a fix or a warp --
#: once the belief has walked FALLEN_NEAR_M from where it stood up or the
#: wide search last put it, that search's own reach (further on, a first fit
#: is not a get-up's to answer for) -- or with its FALLEN_LOOKS wider looks,
#: a second of scans apart,
#: the last of them made only to find again what the one before found: a
#: take two better places outdo, the look unable to tell them apart, was
#: else refused, and a fit that only ever slid looked round, for as long as
#: the robot stood there. ⚠ So such a take is the base's again some five
#: seconds on: the bound's price (docs/SimNotes.md, "A get-up moves the
#: body past the search's window").
FALLEN_NEAR_M = 2.0
FALLEN_LOOKS = 6
#: ⚠ THE STATION LAYS THE MAP AFRESH ROUND IT (issues #422, #681): once the
#: dock's fix has put the belief in its frame and dropped the map laid on the
#: old one (`anchored`, `HumanoidBody.anchor_at_dock`; the lost search's fix
#: opens none: it walks on at once), the next ANCHORED_SCANS scans that go
#: into the map are laid at that belief, unmatched -- 30, ten a second, is
#: 3 s. ⚠ LAID AS THEY COME (#741): held to one every 5 s, the
#: window lasted 146 s docked, and the legs' reckoning, unmatched through
#: it, carried a re-docked belief 3 cm, the region laid along it; a window
#: of one scan slid the fits 3 cm along the lobby against walls one scan
#: thick -- and standing still, no other scan is laid (FUSE_*).
ANCHORED_SCANS = 30
#: A scan is fused only once the pose has moved this far or turned this
#: much since the last one fused -- ⚠ NEVER ON TIME ALONE BUT IN AN
#: ANCHOR'S WINDOW (#741's option 4, #681): standing still, a scan laid
#: every 5 s at a belief a few mm off walked the map and the belief
#: together -- on a kept map, docked 13 cm to 43 cm in an hour, at the
#: counter 0.8-8.8 cm in 28 minutes; laid only as it moves, 13.1 cm flat and
#: 0.4-0.8 -- and every scan fused, docked, 0.15 m in 388 s (SimNotes,
#: "A station's fix that moves the belief drops the map").
FUSE_M = 0.01
FUSE_RAD = math.radians(0.5)

NO_STEP = (0.0, 0.0, 0.0)
#: The verdicts that move the pose, and those whose scan may be fused
#: (`Match.fuse`): matched, found by the search, doubted and found nothing
#: better (as `ok`), laid at an anchor, or too little map under it to say --
#: never a scan whose fit slid or whose map disagreed, nor the one the wide
#: search relocated by (the next, matched from there, is).
ACCEPTED = frozenset({"ok", "found", "relocated", "doubted"})
FUSED = frozenset({"ok", "found", "doubted", "anchored", "no map", "sparse", "unconstrained"})
#: ...and a scan its fit, or the doubt's search from it, took: what was
#: "ok" before #681 is among these, doubted or found by the search where it
#: stood (an inconsistent fit's "found", the base's, is rare: none in 60 of
#: its drift flights). An instrument counting matched scans counts these
#: (`lidar_spike.py --probe`, the drift spike's `--done` and zone table).
FIT_TAKEN = frozenset({"ok", "doubted", "found"})
#: ...and the verdicts that refuse a scan: neither taken nor laid in -- the
#: run a robot is told of once it lasts a minute (`navigator.Refusals`,
#: issue #697), `outdone` among them.
REFUSED = frozenset({"inconsistent", "slid", "outdone"})
#: ⚠ A MATCHER THAT LAYS ONLY WHAT IT PLACED (`ScanMatcher.placed`; #816's
#: stage 2, an instrument's lever, never served) keeps these out of the map
#: -- a scan it had too little map under to place, too few points on walls,
#: or no direction fixed -- but while the pose is known (`pose_known`): laid
#: at the legs' reckoning, the depth camera's narrow view drifted its belief
#: 0.98 m in a 240 s explore, 60 % of its scans too sparse to match, and the
#: walls it laid twice shut its doors (SimNotes, "The D435's band alone").
UNPLACED = frozenset({"no map", "sparse", "unconstrained"})
#: ...and the pose is known for this many scans laid after the belief was put
#: where the world says it is -- a start, a stand-up's warp, a station's fix
#: that dropped the map -- the start's look round being ~32 of the depth
#: camera's frames at 5 Hz, and a fix's anchor's window (ANCHORED_SCANS) its
#: first 30; a fall ends it, as it ends an anchor's.
KNOWN_SCANS = 40


class Match(NamedTuple):
  """One scan's alignment. `pose` is where to lay the scan: the matched pose
  if `accepted`, else the one asked about."""
  pose: tuple[float, float, float]
  accepted: bool
  #: "ok", "found" (by the search, the fit having been inconsistent, slid or
  #: doubted), "doubted" (the walls only partly agreed, DOUBT_*, and the
  #: search found nothing better or waits its DOUBT_EVERY: as "ok"),
  #: "relocated" (by the wide search, the robot lost past the search's
  #: reach), "anchored" (not matched: laid at an anchor's belief,
  #: ANCHORED_SCANS), or why not: "no map" (nothing mapped near), "sparse"
  #: (fewer than MIN_INLIERS), "unconstrained" (no direction fixed), "slid"
  #: (past MAX_STEP, and the search found nothing where the fit slid, or
  #: waits), "inconsistent" (the map disagreed, and the search found
  #: nothing it agreed with), "outdone" (up from a fall, a wider look holds
  #: a better place than the fit's or its search's take, `_outdone`).
  why: str
  inliers: int
  #: The inliers' RMS distance to the map at the matched pose, m.
  rms_m: float
  #: The fit's weakest direction: its information, and the unit direction
  #: (x, y, LEVER_M * theta) it points along.
  weakest: float
  weak_dir: tuple[float, float, float]
  #: How many of the three directions odometry kept (0 = a full fit).
  held: int
  #: The correction applied, (dx m, dy m, dtheta rad); zero if refused.
  step: tuple[float, float, float]

  @property
  def fuse(self) -> bool:
    return self.why in FUSED


def _solve3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """a x = b for a 3x3, by Cramer's rule in floats: a tenth of
  `np.linalg.solve`'s overhead, and the fit makes a few a scan."""
  (a00, a01, a02), (a10, a11, a12), (a20, a21, a22) = a.tolist()
  b0, b1, b2 = b.tolist()
  c00 = a11 * a22 - a12 * a21
  c01 = a12 * a20 - a10 * a22
  c02 = a10 * a21 - a11 * a20
  det = a00 * c00 + a01 * c01 + a02 * c02
  x0 = (b0 * c00 + a01 * (a12 * b2 - b1 * a22) + a02 * (b1 * a21 - a11 * b2)) / det
  x1 = (a00 * (b1 * a22 - a12 * b2) + b0 * c01 + a02 * (a10 * b2 - b1 * a20)) / det
  x2 = (a00 * (a11 * b2 - b1 * a21) + a01 * (b1 * a20 - a10 * b2) + b0 * c02) / det
  return np.array([x0, x1, x2])


def _apart(a, b) -> tuple[float, float]:
  """How far apart two poses, or two corrections, (x, y, theta) are: metres
  and radians turned."""
  return (math.hypot(a[0] - b[0], a[1] - b[1]),
          abs(math.atan2(math.sin(a[2] - b[2]), math.cos(a[2] - b[2]))))


def _same(a, b) -> bool:
  """Two poses, or two corrections, the wide search found are one: within
  UNIQUE_M and UNIQUE_RAD of each other."""
  m, rad = _apart(a, b)
  return m < UNIQUE_M and rad < UNIQUE_RAD


def _carried(found, then, now) -> tuple[float, float, float]:
  """Where a pose `found` from the belief `then` is, carried by odometry to
  the belief `now`: found + (now - then) in `then`'s frame. A heading off by
  a turn walks the belief off another way than the body, and the two
  corrections differ by that; the pose carried does not."""
  c, s = math.cos(then[2]), math.sin(then[2])
  dx, dy = now[0] - then[0], now[1] - then[1]
  fx, fy = c * dx + s * dy, -s * dx + c * dy
  c, s = math.cos(found[2]), math.sin(found[2])
  return (found[0] + c * fx - s * fy, found[1] + s * fx + c * fy, found[2] + now[2] - then[2])


def _near(a, b) -> bool:
  """A pose the doubt's search found is where a slid fit slid (`b`, its
  correction along the directions the walls fix): within DOUBT_SLID_M and
  DOUBT_SLID_RAD."""
  m, rad = _apart(a, b)
  return m <= DOUBT_SLID_M and rad <= DOUBT_SLID_RAD


def _rival(places: np.ndarray, shifts: np.ndarray, best_at) -> int:
  """The most points on walls at any place, of a search's `places` (each
  place's most at any turn, [dy, dx] over `shifts`, m), UNIQUE_M or more
  from the best's shift `best_at` (dx, dy, dtheta); 0 if there is none."""
  apart = np.hypot(shifts[:, None] - best_at[1], shifts[None, :] - best_at[0])
  far = apart >= UNIQUE_M - 1e-9                # whole cells: 0.5 m reads 0.49999...
  return int(places[far].max()) if far.any() else 0


def _rivalled(found: list, best, share: float = RIVAL_SHARE) -> bool:
  """Whether another of the places `found` (each a pose and `Match`'s
  fields), elsewhere (`_same`), explains the scan as well as `best` does:
  `share` of its inliers."""
  return any(not _same(at, best[0]) and kw["inliers"] >= share * best[1]["inliers"]
             for at, kw in found)


def _normals(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """The walls' unit normals over a field: its gradient once averaged over
  NORMAL_BOX_CELLS, unseen cells left out of the average."""
  known = ~np.isnan(field)
  weight = ndimage.uniform_filter(known.astype(float), NORMAL_BOX_CELLS)
  smooth = ndimage.uniform_filter(np.where(known, field, 0.0), NORMAL_BOX_CELLS)
  smooth /= np.maximum(weight, 1e-9)
  nx, ny = np.zeros_like(smooth), np.zeros_like(smooth)
  nx[:, 1:-1] = smooth[:, 2:] - smooth[:, :-2]
  ny[1:-1, :] = smooth[2:, :] - smooth[:-2, :]
  norm = np.hypot(nx, ny)
  norm[norm < 1e-12] = np.inf
  return nx / norm, ny / norm


class ScanMatcher:
  """Aligns scans against one `OccupancyGrid` (the robot's own). `origin`
  is the sensor's (forward, left) offset from the pose point, as
  `OccupancyGrid.update` takes it."""

  def __init__(self, grid, origin: tuple[float, float] = (0.0, 0.0),
               max_range: float = 8.0, placed: bool = False) -> None:
    self.grid = grid
    self.origin = origin
    self.max_range = max_range
    #: Whether a scan it could not place stays out of the map but while the
    #: pose is known (UNPLACED, `pose_known`), and the scans still to be laid
    #: so (KNOWN_SCANS).
    self.placed = placed
    self.known = 0
    #: How far out, m, a point is trusted as a near one; past it its say in
    #: the fit, its share of the walls' information and the distance it may
    #: lie off a wall as an inlier scale with its noise, as its range squared
    #: (`_scales`, `Levers.reach_m`'s: a depth camera read past its range).
    #: None, as served: every point alike. And the scales of the scan being
    #: matched, m (None: alike).
    self.trust_m: float | None = None
    self._scale: np.ndarray | None = None
    #: The signed distance over the window last computed, m (NaN unseen),
    #: its lower corner in grid cells (ix, iy), and the walls' normals.
    self.field: np.ndarray | None = None
    self.normals: tuple[np.ndarray, np.ndarray] | None = None
    self.corner = (0, 0)
    #: Where the field was computed (world x, y) and the scans fused since.
    self.at: tuple[float, float] | None = None
    self.fused_since = 0
    #: The pose of the last scan fused (`fuses`).
    self.fused_pose: tuple[float, float, float] | None = None
    #: Every verdict over a life, and the matches held along a direction.
    self.counts: dict[str, int] = {}
    self.last: Match | None = None
    #: The scans running the map has refused ("inconsistent"): at LOST_RUN,
    #: the wide search (`_relocate`); and the correction the last one found,
    #: (dx, dy, dtheta), until the next finds it again.
    self.lost_run = 0
    self.pending: tuple[float, float, float] | None = None
    #: Scans still to be laid at an anchor's belief, unmatched (`anchored`).
    self.anchoring = 0
    #: Scans before a doubted or slid fit may be searched again (DOUBT_EVERY).
    self.doubt_wait = 0
    #: Wide searches left at every heading since a fall (`fell`), and what
    #: the last one found: (the pose, the belief it was found from).
    self.turned_left = 0
    self.turned_seen: tuple[tuple, tuple] | None = None
    #: ...and where the belief stood up: the first scan matched since.
    self.turned_from: tuple[float, float] | None = None
    #: Up from a fall (`fell`) and no take has stood since (`fallen`,
    #: FALLEN_*): the wider looks left to it, the scans before the next may
    #: be made, and what the last one held (`_outdone`): the correction (dx,
    #: dy, dtheta) to the one place it found, until the next finds it again,
    #: or places it could not tell apart (`rivals`).
    self.looks_left = 0
    self.wider_wait = 0
    self.better: tuple[float, float, float] | None = None
    self.rivals = False

  # ---- the field ------------------------------------------------------------

  def refresh(self, x: float, y: float) -> None:
    """Recompute the field over the window around (x, y)."""
    g = self.grid
    res = g.resolution
    rows, cols = g.grid.shape
    half = int(round(WINDOW_M / res))
    cx, cy = g.world_to_cell(x, y)
    x0, y0 = max(cx - half, 0), max(cy - half, 0)
    x1, y1 = min(cx + half, cols), min(cy + half, rows)
    self.at, self.fused_since = (x, y), 0
    self.field = self.normals = None
    if x1 - x0 < 2 or y1 - y0 < 2:
      return
    window = g.grid[y0:y1, x0:x1]
    occupied = window > OCC_THRESH
    seen = window != 0.0
    # Seen and not a wall is free here, even with mixed evidence: a wall met
    # at a grazing angle is hit and passed in turn.
    free = seen & ~occupied
    if not occupied.any() or not free.any():
      return
    # SIGNED, zero on the centre of a wall's first cell (a return lands
    # anywhere in the cell it marks), + in front, - inside measured from the
    # FREE side: a wall seen through ranging noise is a band of cells deep,
    # and measured unsigned a point in it pulled on nothing, measured from
    # its back one past the middle was pushed out through the wall. The
    # chamfer transform, not the Euclidean: 4x cheaper, and across a
    # straight wall the same zero and the same normal.
    outside = ndimage.distance_transform_cdt(~occupied, metric="taxicab").astype(float)
    inside = ndimage.distance_transform_cdt(~free, metric="taxicab").astype(float)
    reach = REACH_M / res
    d = np.where(free, np.minimum(outside, reach), -np.minimum(inside - 1.0, reach))
    # A cell never seen is no information: pulled to the nearest known
    # cell, a return off new geometry would drag the pose to the edge of
    # what was mapped.
    d[~seen & (outside > BEHIND_CELLS)] = np.nan
    d *= res
    self.field, self.corner = d, (x0, y0)
    self.normals = _normals(d)

  def _stale(self, x: float, y: float) -> bool:
    return (self.at is None or self.fused_since >= REFRESH_SCANS
            or math.hypot(x - self.at[0], y - self.at[1]) > REFRESH_M)

  # ---- when a scan goes into the map ------------------------------------------

  def fuses(self, match: Match) -> bool:
    """Whether the scan just matched goes into the map: its verdict allows
    it -- one it could not place, with `placed`, only while the pose is
    known (UNPLACED) -- and the robot has moved since the last one fused
    (FUSE_*) -- never on time alone -- or it is an anchor's (`anchored`),
    laid as it comes."""
    if not match.fuse:
      return False
    if self.placed and match.why in UNPLACED and not self.known:
      self.counts["unlaid"] = self.counts.get("unlaid", 0) + 1
      return False
    if self.fused_pose is None or self.anchoring:
      return True
    x, y, th = match.pose
    fx, fy, fth = self.fused_pose
    turned = abs(math.atan2(math.sin(th - fth), math.cos(th - fth)))
    return math.hypot(x - fx, y - fy) >= FUSE_M or turned >= FUSE_RAD

  def anchored(self, on: bool = True) -> None:
    """The belief was just put where the world says it is to millimetres
    (the station's tags) and the map laid on the old one dropped: the next
    ANCHORED_SCANS scans fused are laid at it, unmatched, the next of them
    at once. `on=False` closes the window: the belief was put somewhere else
    since."""
    self.anchoring = ANCHORED_SCANS if on else 0
    self.doubt_wait = 0
    # ...and either way the belief stands somewhere new: a search at every
    # heading armed by a fall before is over (TURNED_*), and the fall's
    # doubt of the pose (FALLEN_NEAR_M)
    self.turned_left, self.turned_seen, self.turned_from = 0, None, None
    self._settled()
    if on:
      self.lost_run, self.pending, self.fused_pose = 0, None, None

  def pose_known(self) -> None:
    """The belief was just put where the world says it is -- a start, a
    stand-up's warp, a station's fix that dropped the map: with `placed`,
    the next KNOWN_SCANS scans laid may be ones it could not place, at the
    legs' reckoning (UNPLACED). ⚠ A FIX'S TOO, NOT ONLY THE DOCK'S: the lost
    search's drops the map and walks on, and nothing it saw after could be
    placed against a map that held nothing."""
    self.known = KNOWN_SCANS if self.placed else 0

  def fell(self) -> None:
    """The robot is up from a fall (issue #690): until a scan fits, its next
    TURNED_SEARCHES wide searches that find nothing look at every heading
    (`_turned`). The run of refusals starts again, and what its wide search
    found before the fall goes: the fall moved the body under it -- by more
    than the bounded search reaches, as often as not, so until a take stands
    each is checked by a wider look, and a fit that slid looked round
    (`fallen`, `_outdone`, issue #681)."""
    self.turned_left, self.turned_seen, self.turned_from = TURNED_SEARCHES, None, None
    self.lost_run, self.pending = 0, None
    self._settled()
    self.looks_left = FALLEN_LOOKS
    # ...and an anchor's window is over: laid unmatched at a belief the
    # get-up moved, it lays the room again where it is not (#741's review);
    # and so is the pose's being known (`pose_known`)
    self.anchoring = self.known = 0

  @property
  def fallen(self) -> bool:
    """Up from a fall, and the pose still in doubt: wider looks are left to
    it (FALLEN_LOOKS)."""
    return self.looks_left > 0

  def _settled(self) -> None:
    """The fall's doubt of the pose is over (FALLEN_*)."""
    self.looks_left, self.wider_wait = 0, 0
    self.better, self.rivals = None, False

  def _put(self) -> None:
    """The wide search, or the search at every heading, just put the belief
    somewhere new. Up from a fall that is a take as any other -- a get-up
    carried the body 2.47 m, past the wide search's reach, and its best in
    reach was the counter's face on the wall behind it -- so the fall's
    doubt begins again there: the next scan's take is looked round at once,
    from where the belief was put, which is where its 2 m (FALLEN_NEAR_M)
    and its looks (FALLEN_LOOKS) are counted from."""
    if self.fallen:
      self._settled()
      self.looks_left, self.turned_from = FALLEN_LOOKS, None

  def fuse_next(self) -> None:
    """The next scan the verdict allows is fused, moved or not: a robot back
    on its feet after a fall maps again at once."""
    self.fused_pose = None

  def fused(self, pose) -> None:
    """The scan just matched went into the map at `pose`."""
    self.fused_since += 1
    self.fused_pose = tuple(float(v) for v in pose)
    if self.anchoring:
      self.anchoring -= 1
    if self.known:
      self.known -= 1

  # ---- the fit ----------------------------------------------------------------

  def points(self, angles, ranges, origin=None) -> np.ndarray:
    """The scan's returns from MATCH_MIN_M to short of MATCH_RANGE_M as (N,
    2) points in the pose's frame, taken from `origin` (None: `origin`'s);
    a ray that hit nothing is not a point."""
    angles = np.asarray(angles, dtype=float)
    ranges = np.asarray(ranges, dtype=float)
    hit = (ranges >= MATCH_MIN_M) & (ranges < min(self.max_range - 1e-6, MATCH_RANGE_M))
    a, r = angles[hit], ranges[hit]
    fwd, left = self.origin if origin is None else origin
    return np.stack([fwd + r * np.cos(a), left + r * np.sin(a)], axis=1)

  def _scales(self, pts: np.ndarray, origin=None) -> np.ndarray | None:
    """Each point's scale, m (`trust_m`): `ROBUST_M` out to `trust_m` from
    the sensor, and past it growing as its range squared, as a stereo
    camera's noise does; None without `trust_m`."""
    if self.trust_m is None:
      return None
    fwd, left = self.origin if origin is None else origin
    r = np.hypot(pts[:, 0] - fwd, pts[:, 1] - left)
    return ROBUST_M * np.maximum(1.0, (r / self.trust_m) ** 2)

  def _inliers(self, d: np.ndarray) -> np.ndarray:
    """Which distances lie within `INLIER_M` of a wall -- each point's
    scaled with it (`_scales`)."""
    if self._scale is None:
      return np.abs(d) < INLIER_M
    return np.abs(d) < INLIER_M * self._scale / ROBUST_M

  def _world(self, pose, pts: np.ndarray):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]

  def distance(self, pose, pts: np.ndarray):
    """Each point's signed distance to the map at `pose`, m, its gradient
    (d/dx, d/dy, d/dtheta), and `live`: the points on mapped cells."""
    x, y, _ = pose
    wx, wy = self._world(pose, pts)
    g, f = self.grid, self.field
    res = g.resolution
    # Cell centres at integer coordinates: the four cells round a point.
    u = (wx - g.x_min) / res - 0.5 - self.corner[0]
    v = (wy - g.y_min) / res - 0.5 - self.corner[1]
    i = np.floor(u).astype(np.int64)
    j = np.floor(v).astype(np.int64)
    h, w = f.shape
    live = (i >= 0) & (i < w - 1) & (j >= 0) & (j < h - 1)
    k = np.where(live, j * w + i, 0)
    fu, fv = u - i, v - j
    flat = f.ravel()
    d00, d10 = flat[k], flat[k + 1]
    d01, d11 = flat[k + w], flat[k + w + 1]
    a, b = d10 - d00, d11 - d01
    top = d00 + fu * a
    bottom = d01 + fu * b
    d = top + fv * (bottom - top)
    gx = (a + fv * (b - a)) / res
    gy = (bottom - top) / res
    live &= ~np.isnan(d)
    d, gx, gy = (np.where(live, arr, 0.0) for arr in (d, gx, gy))
    # d(wx, wy)/dtheta is the point's offset from the pose, turned 90 deg.
    gth = gx * -(wy - y) + gy * (wx - x)
    return d, gx, gy, gth, live

  def match(self, pose, angles, ranges, origin=None) -> Match:
    """Align one scan, taken at the believed `pose` from `origin` (None:
    `origin`'s), against the map."""
    x0, y0, th0 = (float(v) for v in pose)
    self.doubt_wait = max(self.doubt_wait - 1, 0)
    self.wider_wait = max(self.wider_wait - 1, 0)
    if (self.turned_left or self.fallen) and self.turned_from is None:
      self.turned_from = (x0, y0)
    elif self.turned_left or self.fallen:
      walked = math.hypot(x0 - self.turned_from[0], y0 - self.turned_from[1])
      if self.turned_left and walked > TURNED_NEAR_M:
        # ...walked on from where it stood up: over (TURNED_NEAR_M)
        self.turned_left, self.turned_seen = 0, None
      if self.fallen and walked > FALLEN_NEAR_M:
        # ...and further on, so is the fall's doubt of the pose
        self._settled()
    if self.anchoring:
      return self._done(pose, "anchored")
    if self.field is None or self._stale(x0, y0):
      self.refresh(x0, y0)
    pts = self.points(angles, ranges, origin)
    self._scale = self._scales(pts, origin)
    if self.field is None or len(pts) < MIN_INLIERS:
      return self._done(pose, "no map" if self.field is None else "sparse")
    asked = (x0, y0, th0)
    at, why, kw = self._verdict(asked, pts)
    if self.fallen and (why in ACCEPTED or why == "slid"):
      # Up from a fall and no take has stood since: this one stands only
      # where a wider look holds no better place, and a fit that slid --
      # refused, and no refusal of the run the wide search waits on -- is
      # looked round as well (`_outdone`)
      outdone, better = self._outdone(asked, pts, (at, kw) if why in ACCEPTED else None)
      if better is not None:
        # ...found again by this look: taken as the wide search's finds are
        self.doubt_wait = 0
        self._settled()
        return self._done(better[0], "relocated", **better[1])
      if outdone:
        return self._done(asked, "outdone", **{k: v for k, v in kw.items() if k != "step"})
      if why in ACCEPTED:
        # ...and a take that stands ends the fall's doubt of the pose
        self._settled()
    if why != "inconsistent":
      return self._done(at, why, **kw)
    # ...and refused for long enough, the robot is lost past the search's
    # reach: search wider (LOST_RUN), and take what it finds the second time
    self.lost_run += 1
    if self.lost_run % LOST_RUN == 0:
      wide = self._relocate(asked, pts)
      seen, self.pending = self.pending, None if wide is None else wide[1]["step"]
      if wide is not None and seen is not None and _same(seen, self.pending):
        self.doubt_wait = 0
        self._put()
        return self._done(wide[0], "relocated", **wide[1])
      # ...and up from a fall, at every heading (TURNED_*): only where the
      # served search found nothing, which in the lobby a turned search
      # would refuse for the scan turned 180 deg
      if wide is not None:
        self.turned_seen = None
      elif self.turned_left:
        turned = self._turned(asked, pts)
        if turned is not None:
          self.doubt_wait = 0
          self._put()
          return self._done(turned[0], "relocated", **turned[1])
    return self._done(at, why, **kw)

  def _verdict(self, asked, pts: np.ndarray):
    """The fit's verdict from the pose asked about, or its search's: (the
    pose to lay the scan at, why, the rest of `Match`)."""
    at, why, kw = self._judge(asked, pts, self._fit(asked, pts))
    slid_to = kw.pop("slid_to", None)
    if why not in ("inconsistent", "doubted", "slid"):
      return at, why, kw
    # Most of the scan on mapped cells and too little of it on walls: the
    # pose is off by more than the fit reaches -- a wheel pump while the
    # robot was tilted and unmatched left it 0.45 m out, the fit could not
    # pull it back, and every scan fused painted a second copy of the house.
    # Search round the prediction, fit from the best, and take it only if
    # the walls agree; else the scan is refused and NOT fused. A fit that
    # slid or that the walls only partly agree with gets the doubt's search
    # (DOUBT_*), once in DOUBT_EVERY scans, and else is what it was: slid
    # refused, doubted laid in as ok.
    doubt = why != "inconsistent"
    if doubt and self.doubt_wait:
      return at, why, kw
    if doubt:
      self.doubt_wait = DOUBT_EVERY
    start = self._search(asked, pts, unique=doubt, against=at)
    if start is not None:
      found_at, found, found_kw = self._judge(asked, pts, self._fit(start, pts),
                                              found=True, doubt=doubt)
      if found == "found" and (slid_to is None or _near(found_at, slid_to)):
        return found_at, found, found_kw
    return at, why, kw

  def _fit(self, start, pts: np.ndarray):
    """Gauss-Newton from `start`, odometry's prior centred on it: the pose
    it converged to, and the normal matrix, distances and liveness there."""
    x0, y0, th0 = start
    x, y, th = start
    prior = np.array([PRIOR_XY, PRIOR_XY, PRIOR_TH])
    for _ in range(MAX_ITER):
      hess, grad, d, live = self._normal((x, y, th), pts)
      off = np.array([x - x0, y - y0, (th - th0) * LEVER_M])
      apart = np.array([math.hypot(off[0], off[1])] * 2 + [abs(off[2])])
      lam = prior / (1.0 + (apart / PRIOR_SCALE) ** 2)
      step = _solve3(hess + np.diag(lam), -(grad + lam * off))
      x, y, th = x + step[0], y + step[1], th + step[2] / LEVER_M
      if math.hypot(step[0], step[1]) < CONVERGED_M and abs(step[2]) < CONVERGED_M:
        break
    else:
      hess, grad, d, live = self._normal((x, y, th), pts)
    return (x, y, th), d, live

  def _judge(self, asked, pts, fit, found: bool = False, doubt: bool = False):
    """The verdict on a fit: (the pose to lay the scan at, why, the rest of
    `Match`). Which directions the walls fix is read where the fit ENDED
    (offset, a room's points sit off its walls and it looks like a
    corridor), and the correction is kept only along those (Zhang, Kaess &
    Singh 2016, "solution remapping"). Converged, the last evaluation is the
    final pose's to within CONVERGED_M."""
    (x, y, th), d, live = fit
    x0, y0, th0 = asked
    info, vec = self._directions((x, y, th), pts, d, live)
    keep = info >= max(DEGENERATE, DEGENERATE_SHARE * float(live.sum()))
    total = np.array([x - x0, y - y0, (th - th0) * LEVER_M])
    kept = vec[:, keep] @ (vec[:, keep].T @ total)
    dx, dy, dth = float(kept[0]), float(kept[1]), float(kept[2]) / LEVER_M
    inl = live & self._inliers(d)
    n, n_live = int(inl.sum()), int(live.sum())
    kw = dict(inliers=n, rms_m=float(np.sqrt(np.mean(d[inl] ** 2))) if n else math.inf,
              weakest=float(info[0]), weak_dir=tuple(float(v) for v in vec[:, 0]),
              held=int(3 - keep.sum()))
    fit_pose = (x0 + dx, y0 + dy, th0 + dth)
    # a fit the doubt distrusts: one direction held or weakly fixed (DOUBT_*)
    doubtful = ((not keep.all() or info[0] < DOUBT_WEAK_SHARE * n_live)
                and n < DOUBT_HELD_SHARE * n_live)
    if found:
      # the doubt's take at its own bar, and never one it would doubt again
      share = DOUBT_FOUND_SHARE if doubt else FOUND_SHARE     # ...as they read now
      if (n >= MIN_INLIERS and n >= share * n_live and keep.all()
          and not (doubt and doubtful)):
        return fit_pose, "found", dict(step=(dx, dy, dth), **kw)
      return asked, "inconsistent", kw
    if n_live >= MIN_INLIERS and n < LOST_SHARE * n_live:
      return asked, "inconsistent", kw
    if not keep.any():
      return asked, "unconstrained", kw
    if n < MIN_INLIERS:
      return asked, "sparse", kw
    if math.hypot(dx, dy) > MAX_STEP_M or abs(dth) > MAX_STEP_RAD:
      # ...and where it slid, for the doubt's search (`_verdict` takes it
      # out of the fields `_done` is handed)
      return asked, "slid", dict(slid_to=fit_pose, **kw)
    if doubtful:
      return fit_pose, "doubted", dict(step=(dx, dy, dth), **kw)
    return fit_pose, "ok", dict(step=(dx, dy, dth), **kw)

  def _search(self, pose, pts: np.ndarray, reach_m: float = SEARCH_M,
              reach_rad: float = SEARCH_RAD, unique: bool = False, against=None):
    """The pose within `reach_m` and `reach_rad` of `pose` at which the most
    of the scan lands on a mapped wall (|d| < INLIER_M, the nearest cell):
    brute force over whole-cell shifts and SEARCH_STEP_RAD turns. None if
    no candidate beats `pose` itself -- or, `unique`, if none beats the pose
    `against` (the fit it would replace; None: `pose`) by DOUBT_GAIN, or a
    place UNIQUE_M from the best puts DOUBT_RIVAL_SHARE as many on walls
    (`_rival`)."""
    g, f = self.grid, self.field
    res = g.resolution
    on_wall = np.abs(np.nan_to_num(f, nan=np.inf)) < INLIER_M
    h, w = f.shape
    n = int(round(reach_m / res))
    shifts = np.arange(-n, n + 1)
    x0, y0, th0 = pose
    best, best_at = -1, None
    # each place's most at any turn, [dy, dx]: one spot turned is one place
    places = np.zeros((len(shifts), len(shifts)), dtype=np.int64) if unique else None
    for dth in np.arange(-reach_rad, reach_rad + 1e-12, SEARCH_STEP_RAD):
      wx, wy = self._world((x0, y0, th0 + dth), pts)
      i = np.floor((wx - g.x_min) / res).astype(np.int64) - self.corner[0]
      j = np.floor((wy - g.y_min) / res).astype(np.int64) - self.corner[1]
      ii = i[None, None, :] + shifts[None, :, None]
      jj = j[None, None, :] + shifts[:, None, None]
      inside = (ii >= 0) & (ii < w) & (jj >= 0) & (jj < h)
      hits = on_wall[np.where(inside, jj, 0), np.where(inside, ii, 0)] & inside
      score = hits.sum(axis=2)
      if unique:
        np.maximum(places, score, out=places)
      k = int(np.argmax(score))
      if score.flat[k] > best:
        best, best_at = int(score.flat[k]), (float(shifts[k % len(shifts)]) * res,
                                             float(shifts[k // len(shifts)]) * res, float(dth))
    here = self._on_wall_count(pose, pts, on_wall)
    if best_at is None or best <= here:
      return None
    kept = here if against is None else self._on_wall_count(against, pts, on_wall)
    if unique and (best < DOUBT_GAIN * kept
                   or _rival(places, shifts * res, best_at) >= DOUBT_RIVAL_SHARE * best):
      return None
    return (x0 + best_at[0], y0 + best_at[1], th0 + best_at[2])

  def _outdone(self, pose, pts: np.ndarray, near):
    """Up from a fall (FALLEN_*): whether a wider look holds a better place
    than `near`, a take (its pose, `Match`'s fields; None for a fit that
    slid, which nothing outdoes) -- and that place, as `_relocate` gives
    one, once two looks running found it: (outdone, the place or None).

    A look is made once in LOST_RUN scans: its places (`_look`), with the
    take one more of them. The take stands where it is the best, a rival of
    the best (RIVAL_SHARE: the look cannot tell them apart) or one PLACE
    (UNIQUE_M) with the best or a rival of it -- which of two rivals has the
    more points is a scan's noise; else it is outdone, and the best -- where
    no other place rivals it -- waits (`better`) for the next look to find it
    again:
    once is a coincidence. While it waits a take stands only as that place
    itself, as near as a slid fit's search must be (`_near`) -- between two
    looks, and at the look that finds the place again -- or it is outdone;
    places the look could not tell apart (`rivals`) outdo every take; and a
    look that held no place leaves the take the base's. The last of its
    FALLEN_LOOKS is made only to find again what the one before found (as
    `_turned`'s last), and the doubt is over."""
    if self.wider_wait:
      if near is None:
        return False, None
      if self.better is None:
        return self.rivals, None
      return not _near(near[1]["step"], self.better), None
    self.looks_left -= 1
    if not self.looks_left and self.better is None:
      self._settled()
      return False, None
    self.wider_wait = LOST_RUN
    seen, self.better, self.rivals = self.better, None, False
    found = self._look(pose, pts, near)
    outdone, again = False, None
    if near is not None:
      found = [near] + found
    if found:
      best = max(found, key=lambda f: f[1]["inliers"])
      # ...the best and what the look cannot tell from it
      tops = [f for f in found if f[1]["inliers"] >= RIVAL_SHARE * best[1]["inliers"]]
      rivals = _rivalled(found, best)
      # ...the place that waited, found again: a take stands only as that
      # place itself, as between two looks
      waited = not rivals and seen is not None and _same(seen, best[1]["step"])
      if near is None or not (
          any(f is near for f in tops)
          or (_near(near[1]["step"], best[1]["step"]) if waited
              else any(_same(f[0], near[0]) for f in tops))):
        outdone, self.rivals = near is not None, rivals
        if not rivals:
          self.better = best[1]["step"]
          if waited:
            again = best
    if not self.looks_left and again is None:
      self._settled()
    return outdone, again

  def _look(self, pose, pts: np.ndarray, near) -> list:
    """A wider look's places, up from a fall (`_outdone`): the wide search's
    (`_wide_found`: its best places, each at the heading the scan fits it
    best within WIDE_RAD), judged as the doubt's takes are
    (DOUBT_FOUND_SHARE, never a fit the doubt would doubt) and kept only
    within UNIQUE_RAD of the heading of the take `near` -- of `pose`'s, for
    a fit that slid.

    ⚠ A get-up moves the body, and the heading is the IMU's, right to 1.6
    deg through every fall flown. MEASURED from the truth at 7,840 places
    over the house: by the hall's flight, where the band's view of the
    steps changes with the stance and a scan from the truth puts 0.61-0.75
    of its points on walls, poses turned 14-16 deg put 0.78-0.96 there, and
    weighed as the wide search finds its places a right belief up from a
    fall was refused at 11 places and moved at 3 (0.2-1.4 m, 13-16 deg).
    ⚠ AND THE LATTICE IS THE WIDE SEARCH'S, AT EVERY HEADING: a place the
    scan fits best turned is none at the take's heading either -- laid at
    the take's heading alone (a third of the work), the look found those
    places there too, at the doubt's bar, and three right beliefs by the
    flight were refused and moved 0.5-1.7 m."""
    at = pose if near is None else near[0]
    return [f for f in self._wide_found(pose, pts, doubt=True)
            if _apart(f[0], at)[1] < UNIQUE_RAD]

  def _relocate(self, pose, pts: np.ndarray):
    """The wide search (LOST_RUN): the one pose within WIDE_M and WIDE_RAD of
    `pose` the map agrees with, as (pose, `Match`'s fields), or None: of the
    places it found (`_wide_found`) the one with the most inliers, unless
    another found elsewhere explains the scan as well (RIVAL_SHARE)."""
    found = self._wide_found(pose, pts)
    if not found:
      return None
    best = max(found, key=lambda f: f[1]["inliers"])
    return None if _rivalled(found, best) else best

  def _wide_found(self, pose, pts: np.ndarray, doubt: bool = False) -> list:
    """The places the wide search finds: each of the best lattice places
    (`_wide_candidates`) searched cell by cell round it and fitted, those
    judged "found" -- at the doubt's bar, `doubt` (`_look`) -- as (pose,
    `Match`'s fields)."""
    found = []
    for start in self._wide_candidates(pose, pts):
      fine = self._search(start, pts, reach_m=WIDE_STRIDE * self.grid.resolution,
                          reach_rad=SEARCH_STEP_RAD) or start
      at, why, kw = self._judge(pose, pts, self._fit(fine, pts), found=True, doubt=doubt)
      if why == "found":
        found.append((at, kw))
    return found

  def _wide_candidates(self, pose, pts: np.ndarray) -> list[tuple[float, float, float]]:
    """The WIDE_TRIES best poses of a lattice WIDE_STRIDE cells and
    SEARCH_STEP_RAD apart within WIDE_M and WIDE_RAD of `pose`, each scored
    by its points within half a stride of a mapped wall, and each UNIQUE_M
    from those taken before it at ANY heading: one place a candidate."""
    g, f = self.grid, self.field
    res = g.resolution
    on_wall = (np.abs(np.nan_to_num(f, nan=np.inf)) < INLIER_M).astype(np.uint8)
    near = ndimage.maximum_filter(on_wall, size=WIDE_STRIDE + 1) > 0
    h, w = near.shape
    n = int(round(WIDE_M / res / WIDE_STRIDE))
    shifts = np.arange(-n, n + 1) * WIDE_STRIDE
    turns = np.arange(-WIDE_RAD, WIDE_RAD + 1e-12, SEARCH_STEP_RAD)
    x0, y0, th0 = pose
    scores = np.empty((len(turns), len(shifts), len(shifts)), dtype=np.int64)
    for k, dth in enumerate(turns):
      wx, wy = self._world((x0, y0, th0 + dth), pts)
      i = np.floor((wx - g.x_min) / res).astype(np.int64) - self.corner[0]
      j = np.floor((wy - g.y_min) / res).astype(np.int64) - self.corner[1]
      ii = i[None, None, :] + shifts[None, :, None]
      jj = j[None, None, :] + shifts[:, None, None]
      inside = (ii >= 0) & (ii < w) & (jj >= 0) & (jj < h)
      scores[k] = (near[np.where(inside, jj, 0), np.where(inside, ii, 0)] & inside).sum(axis=2)
    out: list[tuple[float, float, float]] = []
    for flat in np.argsort(-scores, axis=None, kind="stable"):
      k, a, b = np.unravel_index(int(flat), scores.shape)
      cand = (x0 + float(shifts[b]) * res, y0 + float(shifts[a]) * res, th0 + float(turns[k]))
      if any(math.hypot(cand[0] - c[0], cand[1] - c[1]) < UNIQUE_M for c in out):
        continue
      out.append(cand)
      if len(out) == WIDE_TRIES:
        break
    return out

  def _turned(self, pose, pts: np.ndarray):
    """The wide search at every heading, up from a fall (TURNED_*): the pose
    it finds, as `_relocate`'s, if the last one found it too -- carried from
    the belief it was found from to this one -- else None. The last of
    them runs only to confirm the one before: what it found alone, no
    search after it would."""
    self.turned_left -= 1
    if not self.turned_left and self.turned_seen is None:
      return None
    found = self._relocate_turned(pose, pts)
    seen, self.turned_seen = self.turned_seen, None if found is None else (found[0], tuple(pose))
    if found is None or seen is None:
      return None
    return found if _same(_carried(seen[0], seen[1], pose), found[0]) else None

  def _relocate_turned(self, pose, pts: np.ndarray):
    """The one pose within WIDE_M of `pose`, at any heading, the map agrees
    with, as `_relocate`'s, or None: `_turned_candidates`' each searched cell
    by cell and fitted, the "found" one with the most inliers taken unless
    another found explains the scan nearly as well (TURNED_RIVAL_SHARE)."""
    found = []
    for start in self._turned_candidates(pose, pts):
      fine = self._search(start, pts, reach_m=WIDE_STRIDE * self.grid.resolution,
                          reach_rad=TURNED_STEP_RAD) or start
      at, why, kw = self._judge(pose, pts, self._fit(fine, pts), found=True)
      if why == "found":
        found.append((at, kw))
    if not found:
      return None
    best = max(found, key=lambda f: f[1]["inliers"])
    return None if _rivalled(found, best, TURNED_RIVAL_SHARE) else best

  def _turned_candidates(self, pose, pts: np.ndarray) -> list[tuple[float, float, float]]:
    """The TURNED_TRIES best poses of a lattice WIDE_STRIDE cells and
    TURNED_STEP_RAD apart within WIDE_M of `pose`, at every heading, each
    scored by its returns within TURNED_RANGE_M (TURNED_POINTS at most)
    within half a stride and the step's arc of a mapped wall; one UNIQUE_M
    from those taken before it, or TURNED_ALIAS_RAD turned from them, is
    another."""
    g, f = self.grid, self.field
    res = g.resolution
    near_pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < TURNED_RANGE_M]
    if len(near_pts) < MIN_INLIERS:
      # ...too few to score a place by: every lattice pose would read alike
      return []
    if len(near_pts) > TURNED_POINTS:
      near_pts = near_pts[np.linspace(0, len(near_pts) - 1, TURNED_POINTS).round().astype(np.int64)]
    on_wall = (np.abs(np.nan_to_num(f, nan=np.inf)) < INLIER_M).astype(np.uint8)
    widen = WIDE_STRIDE / 2 + TURNED_RANGE_M * math.sin(TURNED_STEP_RAD / 2) / res
    near = ndimage.maximum_filter(on_wall, size=2 * math.ceil(widen) + 1) > 0
    h, w = near.shape
    n = int(round(WIDE_M / res / WIDE_STRIDE))
    shifts = np.arange(-n, n + 1) * WIDE_STRIDE
    turns = np.arange(0.0, 2 * math.pi - 1e-9, TURNED_STEP_RAD)
    x0, y0, th0 = pose
    scores = np.empty((len(turns), len(shifts), len(shifts)), dtype=np.int64)
    for k, dth in enumerate(turns):
      wx, wy = self._world((x0, y0, th0 + dth), near_pts)
      i = np.floor((wx - g.x_min) / res).astype(np.int64) - self.corner[0]
      j = np.floor((wy - g.y_min) / res).astype(np.int64) - self.corner[1]
      ii = i[None, None, :] + shifts[None, :, None]
      jj = j[None, None, :] + shifts[:, None, None]
      inside = (ii >= 0) & (ii < w) & (jj >= 0) & (jj < h)
      scores[k] = (near[np.where(inside, jj, 0), np.where(inside, ii, 0)] & inside).sum(axis=2)
    out: list[tuple[float, float, float]] = []
    for flat in np.argsort(-scores, axis=None, kind="stable"):
      k, a, b = np.unravel_index(int(flat), scores.shape)
      cand = (x0 + float(shifts[b]) * res, y0 + float(shifts[a]) * res, th0 + float(turns[k]))
      if any(math.hypot(cand[0] - c[0], cand[1] - c[1]) < UNIQUE_M
             and abs(math.remainder(cand[2] - c[2], 2 * math.pi)) < TURNED_ALIAS_RAD for c in out):
        continue
      out.append(cand)
      if len(out) == TURNED_TRIES:
        break
    return out

  def _on_wall_count(self, pose, pts, on_wall) -> int:
    g = self.grid
    wx, wy = self._world(pose, pts)
    i = np.floor((wx - g.x_min) / g.resolution).astype(np.int64) - self.corner[0]
    j = np.floor((wy - g.y_min) / g.resolution).astype(np.int64) - self.corner[1]
    h, w = on_wall.shape
    inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    return int((on_wall[np.where(inside, j, 0), np.where(inside, i, 0)] & inside).sum())

  def _normal(self, pose, pts: np.ndarray):
    """The fit's normal matrix and gradient at `pose` (rotation scaled by
    LEVER_M, Cauchy-weighted), and the points' distances and liveness."""
    d, gx, gy, gth, live = self.distance(pose, pts)
    if self._scale is None:
      w = np.where(live, 1.0 / (1.0 + (d / ROBUST_M) ** 2), 0.0)
    else:
      # ...each point Cauchy-weighted at its own scale, its say as its noise
      s = self._scale
      w = np.where(live, (ROBUST_M / s) ** 2 / (1.0 + (d / s) ** 2), 0.0)
    jac = np.stack((gx, gy, gth / LEVER_M))
    hess = np.einsum("in,jn->ij", jac * w, jac)
    grad = np.einsum("in,n->i", jac, w * d)
    return hess, grad, d, live

  def _directions(self, pose, pts, d, live):
    """The information the inliers' SMOOTHED wall normals carry, as its
    eigenvalues (ascending) and eigenvectors, rotation scaled by LEVER_M."""
    x, y, _ = pose
    wx, wy = self._world(pose, pts)
    g = self.grid
    i = np.floor((wx - g.x_min) / g.resolution).astype(np.int64) - self.corner[0]
    j = np.floor((wy - g.y_min) / g.resolution).astype(np.int64) - self.corner[1]
    nx_map, ny_map = self.normals
    h, w = nx_map.shape
    use = live & self._inliers(d) & (i >= 0) & (i < w) & (j >= 0) & (j < h)
    i, j = np.where(use, i, 0), np.where(use, j, 0)
    nx = np.where(use, nx_map[j, i], 0.0)
    ny = np.where(use, ny_map[j, i], 0.0)
    jac = np.stack((nx, ny, (nx * -(wy - y) + ny * (wx - x)) / LEVER_M))
    if self._scale is None:
      return np.linalg.eigh(np.einsum("in,jn->ij", jac, jac))
    return np.linalg.eigh(np.einsum("in,jn->ij", jac * (ROBUST_M / self._scale) ** 2, jac))

  def _done(self, pose, why: str, inliers: int = 0, rms_m: float = math.inf,
            weakest: float = 0.0, weak_dir=(0.0, 0.0, 0.0), held: int = 3,
            step=NO_STEP) -> Match:
    m = Match(tuple(float(v) for v in pose), why in ACCEPTED, why, inliers,
              rms_m, weakest, tuple(weak_dir), held, tuple(step))
    if why != "inconsistent":
      # any other verdict breaks the run of refusals, and what the wide
      # search found in it (LOST_RUN)
      self.lost_run, self.pending, self.turned_seen = 0, None, None
    if why in ACCEPTED:
      # ...and a scan that fits ends the search at every heading (TURNED_*)
      self.turned_left = 0
    self.counts[why] = self.counts.get(why, 0) + 1
    if why in ACCEPTED and held:
      self.counts["held"] = self.counts.get("held", 0) + 1
    self.last = m
    return m

  # ---- a restart (issue #345) ---------------------------------------------------

  def forget(self) -> None:
    """The map it matched against is gone (issue #419, a true death): no
    field, nothing fused, and a new life's verdicts counted from zero. ⚠ The
    pose's being known stays (`pose_known`): a stand-up warps the body there
    first and drops the map after."""
    self.field = self.normals = None
    self.corner, self.at, self.fused_since = (0, 0), None, 0
    self.fused_pose = None
    self.counts, self.last = {}, None
    self.lost_run, self.pending, self.anchoring = 0, None, 0
    self.doubt_wait = 0
    self.turned_left, self.turned_seen, self.turned_from = 0, None, None
    self._settled()

  def kept_state(self) -> tuple[dict, dict]:
    """The field is the map as it was when last computed, not as it is now,
    so it is kept whole (its normals are its own function)."""
    state = {"corner": list(self.corner),
             "at": None if self.at is None else list(self.at),
             "fusedSince": self.fused_since,
             "fusedPose": None if self.fused_pose is None else list(self.fused_pose),
             "counts": dict(self.counts), "lostRun": self.lost_run,
             "pending": None if self.pending is None else list(self.pending),
             "anchoring": self.anchoring, "windowAtDrop": True,
             "doubtWait": self.doubt_wait, "turnedLeft": self.turned_left,
             "turnedSeen": None if self.turned_seen is None else [list(p) for p in self.turned_seen],
             "turnedFrom": None if self.turned_from is None else list(self.turned_from),
             "looksLeft": self.looks_left, "widerWait": self.wider_wait,
             "better": None if self.better is None else list(self.better),
             "rivals": self.rivals,
             # ...and a lever's (`placed`), only where it is on: the served
             # save is the same
             **({"knownLeft": self.known} if self.placed else {})}
    return state, ({} if self.field is None else {"matchField": self.field})

  def restore_kept(self, state: dict, arrays: dict) -> None:
    self.corner = tuple(int(v) for v in state["corner"])
    self.at = None if state["at"] is None else tuple(float(v) for v in state["at"])
    self.fused_since = int(state["fusedSince"])
    if state.get("fusedPose") is not None:
      self.fused_pose = tuple(float(v) for v in state["fusedPose"])
    self.counts = dict(state.get("counts", {}))
    self.lost_run = int(state.get("lostRun", 0))
    pending = state.get("pending")
    self.pending = None if pending is None else tuple(float(v) for v in pending)
    # ...and its window was a fix's that KEPT the map (a relay pending or
    # done, `relay`, `relayM`): laid on unmatched, its scans would be a second
    # room beside the kept one, so it is closed
    self.anchoring = int(state.get("anchoring", 0)) if state.get("windowAtDrop") else 0
    self.doubt_wait = int(state.get("doubtWait", 0))
    self.turned_left = int(state.get("turnedLeft", 0))
    seen = state.get("turnedSeen")
    self.turned_seen = None if seen is None else tuple(tuple(float(v) for v in p) for p in seen)
    since = state.get("turnedFrom")
    self.turned_from = None if since is None else tuple(float(v) for v in since)
    self.looks_left = int(state.get("looksLeft", 0))
    self.wider_wait = int(state.get("widerWait", 0))
    better = state.get("better")
    self.better = None if better is None else tuple(float(v) for v in better)
    self.rivals = bool(state.get("rivals", False))
    self.known = int(state.get("knownLeft", 0))
    self.field = arrays.get("matchField")
    self.normals = None if self.field is None else _normals(self.field)
