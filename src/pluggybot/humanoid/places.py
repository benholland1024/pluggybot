"""Finding a place (issue #419; on the humanoid, #559's stage 3): the place
memory its navigation camera feeds, and the search a job's `find` walks when
the robot has not found the place yet. A mixin: `HumanoidMission` is the
rest of the body.

LOOKING. One decode of its NAVIGATION camera, the head's Camera Module 3
pitched for the tags on the walls (`humanoid.model`'s `nav_pitch_deg`), goes
through `see_places`: each place tag in it is placed through its model of
itself as its odometry last posed it (its legs' encoders and its IMU, every
tick), and through its stance into its map. Walking, the body also looks
every `LOOK_MOVED_M` walked or `LOOK_TURNED_RAD` turned, at most every
`LOOK_EVERY_S`: what it finds in its free time it remembers, and a robot
standing still spends no render.

FINDING (`find_routine`). Where it should be first: where it was found,
or where the row's drawing puts it off a sign already read
(`Places.expected`) -- facing it from its standoff, a look (the other
robot standing across it waited for, then a look again from there: #783's
`_wait_across_routine`) and a look round, the walk there given what a walk
that long needs (`guess_patience`). Else to `near` -- a job's address, in the map -- over
#399's planner (or, where its plan's stand-in for it is a detour, to the floor it
has seen nearest it on its own side: #787's `address_floor`), and a search round
it: a look-around (`LOOK_AROUND_DEG` turns, a
look after each) from each viewpoint `next_viewpoint` picks, the frontiers
of its own map nearest `near` and then a lattice round it -- inside the
address's building, as its own map holds it (`building`), its rooms it has
not seen first (#796); with no LIDAR, what a look-around had in open sight is
no such room (`_looked_at`), and an open edge it walks for is a way on, passed
with no look-around (#837) -- until the tag is in view or its patience runs out.
Every walk stops the moment the tag is seen, on or off an errand. A search
whose walks to its viewpoints took it nowhere new to look from gave up, in
its last walk's words, and was never "not found".

⚠ NO PRESS, AND NO PLATE KEPT OFF: no verb presses a plate, and its walks
keep off none -- one crossing a plate presses it (#559, stage 4: a humanoid
on a pad when it learned the sign planned no walk off it).

MEASURED (`home.storeroom`'s row from the storeroom's door, 5.5 m off, and
from in front of the counter, 0.8 m): the 120 mm tags decode across the
room and from where a robot works at the counter.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import mujoco
import numpy as np

from pluggybot.activity import cage
from pluggybot.body import SEAT_HELD_M
from pluggybot.control import wrap_angle
from pluggybot.mapping.places import Places
from pluggybot.navigator import DRIVE_STOPPED
from pluggybot.perception.lidar import MAX_RANGE
from pluggybot.perception.plumb import plumb_turn
from pluggybot.perception.tags import STATION_TAG_IDS
from pluggybot.tick import Routine

#: The camera a place is looked for by: the head's, pitched for the walls.
NAV_CAMERA = "nav_eye"

#: A walking body looks for places every this far walked or this far
#: turned, and at most this often (s): 4 looks a second would be 32 ms
#: each on the served box.
LOOK_MOVED_M = 1.0
LOOK_TURNED_RAD = math.radians(45.0)
LOOK_EVERY_S = 0.5
#: The search: a look-around is this many degrees a turn, and the
#: viewpoints a lattice this far apart within `SEARCH_RADIUS_M` of the
#: address; a look-around within `LOOKED_M` of one covers it. MEASURED on
#: the lab's signs by the quadrupeds' nose camera (#419): square-on past
#: 5 m, 55 deg off to 4 m, so 2.5 m apart leaves no floor unread.
LOOK_AROUND_DEG = 60.0
SEARCH_STEP_M = 2.5
SEARCH_RADIUS_M = 7.5
LOOKED_M = 1.25
#: ...and a lattice point on floor the map knows, this near a look-around,
#: has been looked over, m: the signs read 55 deg off their face to 4 m.
LOOKED_OVER_M = 3.5
#: Where no walk from the address reaches a viewpoint, it ranks this far
#: behind every one a walk does, m: after them all, never out of the search.
UNWALKED_M = 1000.0
#: A walk to one viewpoint gives up after this long, s.
VIEWPOINT_PATIENCE_S = 90.0
#: ...and a walk to where a place should be (a guess: where it was found,
#: or where its row's drawing puts it) this long a metre of the walk there
#: over its map (`Navigator.walk_m`), where that is the longer (#698;
#: SimNotes, "Places, not coordinates"). MEASURED from the mall's station:
#: at the charge's 6 (`lifecycle.CHARGE_WALK_S_M`) two walks the map read
#: 27 m -- through a wall its own rays had carved out (#401) -- ran out at
#: 162 s; at 10 the slowest of 111 took 228 of its 269.
GUESS_WALK_S_M = 10.0
#: Where a place it expects is looked at from, m out of its tag's face:
#: the quadrupeds' (#419), where the neighbours' signs 1 m either side
#: were inside their camera's half-field and one look there fit the row.
STANDOFF_M = 1.8
#: ⚠ A LOOK FROM THERE THAT THE OTHER ROBOT STANDS ACROSS WAITS FOR IT,
#: this long at most, s, out of the find's own patience (#783; SimNotes,
#: "Places, not coordinates"): a robot its LIDAR sees, standing between its
#: head and the place within a body's width of the line (`body.SEAT_HELD_M`;
#: MEASURED, static rays at the counter's row: a standing robot hides part
#: of a sign within 0.25 m of it -- an arm out, a body turned and the
#: guess's own error are the rest). One standing still there is most often
#: one thinking, and the cap is a median answer (11-28's 203, 138 s of wall
#: at the world's 0.79x real time, 110 s of its own). A robot that stays
#: longer is left to the search as before.
HIDDEN_WAIT_S = 120.0
#: ...standing still, its senses stepped, reading that again this often, s.
HIDDEN_POLL_S = 0.5
#: ⚠ A WALK FOR THE ADDRESS WHOSE STAND-IN IS A DETOUR GOES TO THE FLOOR IT
#: HAS SEEN NEAREST THE ADDRESS, ON ITS OWN SIDE (#787, `address_floor`;
#: SimNotes, "Places, not coordinates"): a sign's coordinates 5 cm off the
#: storeroom's east wall stood in 0.60 m east, in the unknown outside it,
#: where the floor it had seen lay 1.00 m west. That floor within this of the
#: address, m: a step of the search's own lattice.
ADDRESS_FLOOR_M = SEARCH_STEP_M
#: ...each stretch of it within this further than its nearest, joined on the
#: lattice, a side, its own the one its walk comes to first, m: past a 0.6 m
#: counter by a 4 cm wall the far side is up to 0.7 m nearer (#787's 0.40).
ADDRESS_SIDE_M = 1.0
#: ...and only where the planner's walk to the stand-in is longer than its
#: walk there by this, m as it prices them, no robot's disc taken out (they
#: move: a detour a disc makes is not counted): twice the search's radius.
#: MEASURED on #787's map: 27.6 against 0.9 (walked, 53-89 m round the
#: building).
ADDRESS_DETOUR_M = 2.0 * SEARCH_RADIUS_M
#: ...a stand-in judged so judged again once this has passed, s: walking in,
#: its map lays the walls on the way round and the walk there grows, and a
#: judging is a plan's work (MEASURED, 57 ms on the dev box).
ADDRESS_REJUDGE_S = 10.0
#: ⚠ THE ADDRESS'S BUILDING'S ROOMS BEFORE THE LATTICE GOES FURTHER OUT (#796,
#: `building`): its building is its own map's walls, the solid cells joined
#: across every gap under this, m. This world's doors are 1.0-1.5 m and its
#: streets and alleys 3 m or more; on three flights' maps of the mall (#796)
#: 1.6 to 2.4 m joined it alike, and 1.0 m left 34-35 of 64 rays on it, its
#: walls broken at its doors. ⚠ A door wider than this splits a building's
#: walls: fewer than `BUILDING_RAYS_MIN` rays on one piece is no building,
#: and the search goes as it did. ⚠ And anything solid within this of its
#: walls joins them, its rectangle grown round it: on a swept map of the
#: town the house's gardens are inside its building, beyond its address's
#: `SEARCH_RADIUS_M`, and the mall and the facility are apart.
DOOR_M = 1.6
#: ...the piece most of this many rays from the address meet first within
#: the LIDAR's reach, and only where at least `BUILDING_RAYS_MIN` do: a
#: building walls its address on at least half its sides.
BUILDING_RAYS = 64
BUILDING_RAYS_MIN = 32
BUILDING_REACH_M = MAX_RANGE
#: ...its footprint the smallest rectangle round that piece's cells, a point
#: inside it only this far in, m: a frontier cell 5 cm past an outer wall is
#: outside.
INSIDE_M = 0.15


def off_line(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
  """How far (px, py) stands off the line from (ax, ay) to (bx, by), m, where
  it stands between them -- its foot on the line inside the segment -- else
  inf: beside or behind (ax, ay) it is in no look from there to (bx, by)."""
  dx, dy = bx - ax, by - ay
  l2 = dx * dx + dy * dy
  t = ((px - ax) * dx + (py - ay) * dy) / l2 if l2 > 0.0 else -1.0
  if not 0.0 < t < 1.0:
    return math.inf
  return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def next_viewpoint(near: tuple[float, float], here: tuple[float, float],
                   looked, tried, wall, frontier=(), seen=None, walk=None,
                   known=None, inside: Callable[[float, float], bool] | None = None,
                   open_edge: Callable[[float, float], bool] | None = None,
                   ) -> tuple[float, float] | None:
  """The next viewpoint of a search round `near`, within `SEARCH_RADIUS_M`
  of it. First the robot's OWN FLOOR: a FRONTIER of its map -- known floor
  meeting the unknown, the way into a room it has not seen -- or a point of
  a lattice `SEARCH_STEP_M` apart round `near` on floor the map knows
  (`known(x, y)`) that no look-around has looked over (`seen(x, y)`),
  whichever is the shorter WALK from `near` (`walk(x, y)`, over the map;
  the straight line where none is given). With none left, a lattice point
  in space it has not mapped, by the same walk. Never one within `LOOKED_M`
  of a look-around (`looked`) or of a viewpoint `tried`, nor on a
  `wall(x, y)` it knows; in each of these two, one no walk reaches comes
  after every one a walk does, by the straight line (a map drifted far
  enough can cut the walk's field short, and the search must not end on
  it); of those as near `near`, the nearest `here`. With `inside(x, y)` --
  the address's building, as its own map holds it (`building`) -- inside it
  first: the lattice points in space it has not mapped that a walk reaches,
  then its own floor, then those no walk reaches, before every point
  outside; then outside it, its own floor and then the lattice it has not
  mapped, as above. With `open_edge(x, y)` too -- the building's open edges
  (`Building.open_edge`) --, its frontier cells inside that are open edges
  come right after the lattice inside that a walk reaches, before the rest
  of its own floor inside; every other group as before.

  ⚠ ROUND THE ADDRESS, NEVER ROUND THE ROBOT: nearest the robot first
  walked #419's first flight out of the house, round the building and into
  the street (600 s, not found). ⚠ AND THE MAP BEFORE THE LATTICE IN THE
  UNKNOWN: from the facility's address, which is in its storeroom, the
  lattice's first nine viewpoints were the storeroom's and its walls' (600
  s, not found, twice); the storeroom's frontier is its door, and the
  lobby's the lab's door. ⚠ AND BY THE WALK, WITH THE FLOOR IT HAS NOT
  LOOKED AT BESIDE ITS FRONTIERS (#403): after an explore the only frontiers
  near the address were outside the building -- metres off in a straight
  line, a long walk by the way in -- and the lab's floor, mapped through its
  door and never looked at, came after all of them: three finds of three
  failed. ⚠ AND THE BUILDING'S ROOMS IT HAS NOT SEEN BEFORE THE LATTICE GOES
  FURTHER OUT (#796): from the mall's address, the shop it had not seen came
  after every floor its map held, the alley's too: out of its 600 s. ⚠ AND
  WITH NO LIDAR, WHERE ITS RECTANGLE HAS NO WALL ACROSS IT BEFORE THE REST OF
  ITS FLOOR (#837): the camera map's walls end 2.7 m from where the depth
  camera looked, its rectangle ended at the dining room's wall, and the shop
  behind it came after the dining room's own corners: out of its 600 s in 15
  searches of 48."""
  def dist(x: float, y: float) -> float:
    straight = math.hypot(x - near[0], y - near[1])
    if walk is None:
      return straight
    w = walk(x, y)
    return w if math.isfinite(w) else UNWALKED_M + straight

  def ok(x: float, y: float, lattice: bool) -> bool:
    if math.hypot(x - near[0], y - near[1]) > SEARCH_RADIUS_M + 1e-9:
      return False
    if any(math.hypot(x - lx, y - ly) < LOOKED_M for lx, ly in (*looked, *tried)):
      return False
    return not wall(x, y) and not (lattice and seen is not None and seen(x, y))

  def pick(points) -> tuple[float, float] | None:
    best, best_d = None, (math.inf, math.inf)
    for x, y, lattice in points:
      d = (round(dist(x, y), 3), math.hypot(x - here[0], y - here[1]))
      if d < best_d and ok(x, y, lattice):
        best, best_d = (round(x, 3), round(y, 3)), d
    return best

  n = int(SEARCH_RADIUS_M // SEARCH_STEP_M)
  lattice = [(near[0] + i * SEARCH_STEP_M, near[1] + j * SEARCH_STEP_M)
             for i in range(-n, n + 1) for j in range(-n, n + 1)]
  mapped = [(x, y) for x, y in lattice if known is not None and known(x, y)]
  own = ([(float(x), float(y), False) for x, y in frontier]
         + [(x, y, True) for x, y in mapped])
  unmapped = [(x, y, True) for x, y in lattice if (x, y) not in mapped]
  tiers = [own, unmapped]
  if inside is not None:
    # ...a lattice point inside that no walk reaches (a closet its map has
    # walled) after its own floor, but before anything outside: a door the
    # walks' lattice holds shut leaves the room behind it inf too
    reached = [p for p in unmapped if inside(p[0], p[1])
               and (walk is None or math.isfinite(walk(p[0], p[1])))]
    own_in = [p for p in own if inside(p[0], p[1])]
    # ...an open edge no walk reaches stays with the rest of its floor inside
    edge = [open_edge is not None and not p[2] and open_edge(p[0], p[1])
            and (walk is None or math.isfinite(walk(p[0], p[1]))) for p in own_in]
    tiers = [reached, [p for p, e in zip(own_in, edge) if e],
             [p for p, e in zip(own_in, edge) if not e],
             [p for p in unmapped if inside(p[0], p[1]) and p not in reached],
             [p for p in own if not inside(p[0], p[1])],
             [p for p in unmapped if not inside(p[0], p[1])]]
  for points in tiers:
    found = pick(points)
    if found is not None:
      return found
  return None


def own_floor(passes: np.ndarray, reached: np.ndarray, stand: tuple[int, int] | None,
              near: tuple[int, int]) -> tuple[int, int] | None:
  """The cell a find's walks are measured from where no walk from its
  address's own floor reaches the robot (#837, `HumanoidPlaces._search_map`):
  the one nearest the address's, `near`, of the floor the robot can get to
  -- where that is the larger of the two. None, the address's own floor as
  before, where a walk reaches the robot, where its floor is no larger, or
  where it stands on none. Cells are (ix, iy) of the planner's lattice:
  `stand`, the one the robot's own walks start from; `passes` and `reached`,
  [iy, ix], what a body could stand on and what the walks from the address
  reach.

  ⚠ ONE FREE SQUARE IN A TABLE IS FLOOR TO A MAP: it lay half a square nearer
  the mall's address than the dining room's floor, no walk led out of it, and
  with every walk "no way" nothing counted as new, unseen floor 3 m in front
  of the robot neither: out of its 600 s. ⚠ THE LARGER ALONE: the robot itself
  may stand in such a hole. ⚠ NOT AT A HOLE ALONE: ground nobody has seen
  passes too, so the robot's floor is as a rule the larger, and where the map
  shuts the address's own room (a false square in its doorway) with the robot
  outside, those of the building's places on the robot's side come first and
  that room's last."""
  from scipy import ndimage
  if stand is None or reached[stand[1], stand[0]]:
    return None
  pieces, _ = ndimage.label(passes)       # joined by their sides, as the lattice's walks are
  ys, xs = np.nonzero(pieces == pieces[stand[1], stand[0]])
  if len(xs) <= np.count_nonzero(reached):
    return None
  k = int(np.argmin((xs - near[0]) ** 2 + (ys - near[1]) ** 2))
  return int(xs[k]), int(ys[k])


def building(solid: np.ndarray, resolution: float, origin: tuple[float, float],
             near: tuple[float, float]) -> Building | None:
  """The building `near` is in, off a map's solid cells (`solid`, [iy, ix],
  `resolution` m a cell, cell (0, 0)'s corner at `origin`): its walls joined
  across every gap under `DOOR_M`, the piece most of `BUILDING_RAYS` rays
  from `near` meet first within `BUILDING_REACH_M` -- each first out of any
  solid `near` itself is in (the mall's address is on a table's edge) --
  where at least `BUILDING_RAYS_MIN` do, and the smallest rectangle round
  that piece's cells its footprint. Returns its `Building`, called as
  `inside(x, y)`: is (x, y) `INSIDE_M` or more within it? None for no
  building -- nothing on the map round `near`, or no piece walling it on
  half its sides.

  ⚠ ITS OWN MAP, NEVER THE WORLD'S ROOMS: a job gives its building's address
  and no more (#419). ⚠ AND NOT THE PLACES IT HAS FOUND: each hangs on a
  wall its map already holds, and adds nothing to the piece."""
  from scipy import ndimage
  rows, cols = solid.shape
  if not solid.any():
    return None
  joined = ndimage.distance_transform_edt(~solid) <= 0.5 * DOOR_M / resolution
  pieces, _ = ndimage.label(joined, structure=np.ones((3, 3), dtype=bool))
  step = 0.5 * resolution
  along = np.arange(int(BUILDING_REACH_M / step) + 1) * step
  turn = np.arange(BUILDING_RAYS) * (2.0 * math.pi / BUILDING_RAYS)
  ix = np.floor((near[0] + np.outer(np.cos(turn), along) - origin[0]) / resolution).astype(np.int64)
  iy = np.floor((near[1] + np.outer(np.sin(turn), along) - origin[1]) / resolution).astype(np.int64)
  # ...a ray ends where it leaves the map, and meets a wall only once out
  on = np.logical_and.accumulate((ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows), axis=1)
  hit = np.zeros(on.shape, dtype=bool)
  hit[on] = solid[iy[on], ix[on]]
  meets = hit & np.logical_or.accumulate(on & ~hit, axis=1)
  rays = meets.any(axis=1)
  first = meets.argmax(axis=1)[rays]
  met = pieces[iy[rays, first], ix[rays, first]]
  if not met.size:
    return None
  ids, counts = np.unique(met, return_counts=True)
  if counts.max() < BUILDING_RAYS_MIN:
    return None
  piece = pieces == ids[counts.argmax()]
  cy, cx = np.nonzero(solid & piece)
  rect = _rectangle(np.column_stack([origin[0] + (cx + 0.5) * resolution,
                                     origin[1] + (cy + 0.5) * resolution]))
  if rect is None:
    return None
  return Building(rect, piece, resolution, origin)


class Building:
  """The building round an address, as its own map holds it (`building`):
  its rectangle `rect` (`_rectangle`'s), and its walls: its own piece of
  the map's solid cells joined across every gap under `DOOR_M` (`joined`,
  [iy, ix], `resolution` m a cell, cell (0, 0)'s corner at `origin`).
  Called with (x, y): is it `INSIDE_M` or more within the rectangle?"""

  def __init__(self, rect: tuple[float, ...], joined: np.ndarray, resolution: float,
               origin: tuple[float, float]) -> None:
    self.rect = rect
    self._joined = joined
    self._resolution = resolution
    self._origin = origin

  def __call__(self, x: float, y: float) -> bool:
    c, s, u0, u1, v0, v1 = self.rect
    u, v = x * c + y * s, y * c - x * s
    return u0 + INSIDE_M <= u <= u1 - INSIDE_M and v0 + INSIDE_M <= v <= v1 - INSIDE_M

  def _walled(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Is each of (x, y) (arrays) on a joined wall? Off the map is not."""
    rows, cols = self._joined.shape
    ix = np.floor((x - self._origin[0]) / self._resolution).astype(np.int64)
    iy = np.floor((y - self._origin[1]) / self._resolution).astype(np.int64)
    on = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    out = np.zeros(ix.shape, dtype=bool)
    out[on] = self._joined[iy[on], ix[on]]
    return out

  def open_edge(self, x: float, y: float) -> bool:
    """Is (x, y) an OPEN EDGE: within `SEARCH_STEP_M` of a side of the
    rectangle, inside it along that side's normal, with none of the
    building's walls on the straight line from it to that side (sampled
    every half cell, both ends too)? A side the map holds a wall along is
    shut; a table standing free of the walls shuts nothing.

    ⚠ JOINED, NEVER THE BARE CELLS: the depth camera leaves holes 0.15-0.95
    m wide in a wall it saw, and through them 153-178 of the
    dining room's frontier cells read open (#837)."""
    if self._walled(np.array([x]), np.array([y]))[0]:
      return False
    c, s, u0, u1, v0, v1 = self.rect
    u, v = x * c + y * s, y * c - x * s
    for d, (tu, tv) in ((u - u0, (u0, v)), (u1 - u, (u1, v)), (v - v0, (u, v0)), (v1 - v, (u, v1))):
      if not 0.0 < d <= SEARCH_STEP_M:
        continue
      ex, ey = tu * c - tv * s, tu * s + tv * c
      m = int(d / (0.5 * self._resolution)) + 1
      k = np.arange(m + 1)
      if not self._walled(x + (ex - x) * k / m, y + (ey - y) * k / m).any():
        return True
    return False


def _rectangle(points: np.ndarray) -> tuple[float, ...] | None:
  """The smallest rectangle round `points` (n, 2): (c, s, u0, u1, v0, v1),
  its sides along (c, s) and (-s, c) and its extents along them, u = x c + y
  s and v = y c - x s; None for points on one line."""
  from scipy.spatial import ConvexHull, QhullError
  try:
    hull = points[ConvexHull(points).vertices]
  except QhullError:
    return None
  best = None
  for dx, dy in np.diff(np.vstack([hull, hull[:1]]), axis=0):
    a = math.atan2(dy, dx)
    c, s = math.cos(a), math.sin(a)
    u, v = hull @ np.array([c, s]), hull @ np.array([-s, c])
    area = float((u.max() - u.min()) * (v.max() - v.min()))
    if best is None or area < best[0]:
      best = (area, c, s, float(u.min()), float(u.max()), float(v.min()), float(v.max()))
  return best[1:]


def world_places(model) -> tuple[list[int], tuple]:
  """The place tags the house puts up, and their fixtures: the lab's plate
  signs, the whiteboards' tags (#406) and the task areas' (#407), where the
  world has them -- each where its body is."""
  from pluggybot.home import areas
  from pluggybot.perception.tags import BOARD_TAG_IDS
  from pluggybot.home.boards import board_fixture
  signs = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lab_feed_sign") >= 0
  boards = [name for name, (tag, _) in BOARD_TAG_IDS.items()
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_tag{tag}") >= 0]
  found = {t for area, tags in areas.area_tags().items() for t, *_ in tags
           if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{area}_tag{t}") >= 0}
  ids = [*(cage.PLATE_TAGS.values() if signs else ()),
         *(t for name in boards for t in BOARD_TAG_IDS[name]), *sorted(found)]
  fixtures = (((cage.sign_row(),) if signs else ())
              + tuple(board_fixture(name) for name in boards)
              + tuple(f for f in areas.area_fixtures() if set(f.layout) <= found))
  return ids, fixtures


def place_tags(model) -> tuple[list[int], tuple]:
  """The place tags this world puts up, and their fixtures: the house's
  (`world_places`), the storeroom's counter's row (#559), the restaurant's
  place card, one tag and no fixture, out while its job is (#560), the
  shop shelf's slot labels, out while its job is (#736), and the loading
  zone's pair where a house has it (#761) -- and the checkout's (#764)."""
  from pluggybot.home import restaurant, storeroom
  from pluggybot.perception.tags import PLACE_TAG_IDS
  ids, fixtures = world_places(model)
  if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                       f"store_tag{storeroom.TAGS[storeroom.PROPS[0]]}") >= 0:
    ids, fixtures = [*ids, *storeroom.TAGS.values()], (*fixtures, storeroom.fixture())
  if restaurant.present(model):
    ids = [*ids, *PLACE_TAG_IDS]
  # ...and the shop shelf's slot labels, out while its job is (#736)
  from pluggybot.home import store
  if store.present(model):
    from pluggybot.perception.tags import LABEL_TAG_IDS
    ids = [*ids, *LABEL_TAG_IDS]
  # ...and the loading zone's pair on its rack, where its job is (#761): an
  # area's pair, its fixture as `home.areas.area_fixtures` draws one
  if store.loading_present(model):
    from pluggybot.mapping.places import Fixture
    (left, lx, ly, _), (right, rx, ry, _) = store.loading_tags()
    half = math.hypot(lx - rx, ly - ry) / 2.0
    ids = [*ids, left, right]
    fixtures = (*fixtures, Fixture(layout={left: (half, 0.0), right: (-half, 0.0)},
                                   facing=math.pi / 2))
  # ...and the checkout's, where a house has it (#764): its counter's pair,
  # an area's fixture, and the scanner's tag alone (never the mat's face-up
  # one: `checkout.TAGS`)
  from pluggybot.home import checkout
  if checkout.present(model):
    from pluggybot.mapping.places import Fixture
    (left, lx, ly, _), (right, rx, ry, _) = checkout.pair_tags()
    half = math.hypot(lx - rx, ly - ry) / 2.0
    ids = [*ids, *checkout.TAGS]
    fixtures = (*fixtures, Fixture(layout={left: (half, 0.0), right: (-half, 0.0)},
                                   facing=math.pi / 2))
  return ids, fixtures


class HumanoidPlaces:
  """The places' search on `HumanoidMission` (the module docstring)."""

  def _init_places(self, model) -> None:
    ids, fixtures = place_tags(model)
    #: What it has found (`mapping.places`), of the places its world puts up.
    self.places = Places(ids=ids, fixtures=fixtures)
    #: When and from where it last looked for places (the walking look).
    self._place_look: tuple[float, tuple[float, float, float] | None] = (-math.inf, None)
    #: The last find's record.
    self.last_find: dict | None = None
    #: ...and where a search went on as two of #837's rules have it (`Body.searches_opened`).
    self.searches_opened: list[dict] = []
    #: ...and its search, where its interrupt stopped it (`find_routine`'s
    #: `resume`, #692): taken by the next find, whatever it is.
    self._find_kept: dict | None = None
    #: The newest look of its head's camera that saw a station (#572,
    #: `see_station`), or None.
    self.station_sighting: dict | None = None
    #: Its world's stations, {name: (frame, tags)}, and the one a charge goes
    #: to: the body's to set (`HumanoidBody.choose_station`, #560).
    self.stations: dict = {}
    self.station: str | None = None
    self._nav_tags = None

  def _place_detector(self):
    if self._nav_tags is None:
      from pluggybot.perception.tags import PAIR_PICTURE, TagDetector
      # ...the camera head's whole picture (#837), every row its sensor has
      size = PAIR_PICTURE if self.head_kind == "cameras" else {}
      self._nav_tags = TagDetector(self.model, self.handle.el(NAV_CAMERA), **size)
    return self._nav_tags

  def close_places(self) -> None:
    if self._nav_tags is not None:
      self._nav_tags.close()
      self._nav_tags = None

  # ---- looking ------------------------------------------------------------------

  def _stance_frame(self) -> tuple[float, float, float]:
    """Its stance in the map, (x, y, heading): its pelvis where it believes
    it, less where its odometry's model of itself puts the pelvis over its
    feet (`HumanoidBody.stance`'s reading)."""
    x, y, yaw = self.pose
    sm = self.odo.sm
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, sm.d.qpos[3:7])
    r = rot.reshape(3, 3)
    syaw = yaw - math.atan2(r[1, 0], r[0, 0])
    c, s = math.cos(syaw), math.sin(syaw)
    px, py = float(sm.d.qpos[0]), float(sm.d.qpos[1])
    return x - (c * px - s * py), y - (s * px + c * py), syaw

  def _placed(self, dets: dict, ids) -> tuple[np.ndarray, dict]:
    """Each of `ids` one decode holds, in the map frame: the camera placed
    through its model of itself as its odometry last posed it (the stance
    frame), and the stance into the map. (Its eye, {id: (where the tag is,
    which way its face points out of it, rad)})."""
    sm = self.odo.sm
    mujoco.mj_camlight(sm.m, sm.d)
    cam = sm.m.camera(NAV_CAMERA).id
    origin, rot = sm.d.cam_xpos[cam].copy(), sm.d.cam_xmat[cam].reshape(3, 3).copy()
    sx, sy, syaw = self._stance_frame()
    c, s = math.cos(syaw), math.sin(syaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out = {}
    for i in ids:
      d = dets[i]
      tx, ty, tz = d["t"]
      # the detector's camera is x right, y down, z ahead; MuJoCo's looks
      # along its -z with y up
      p = rz @ (origin + rot @ np.array([tx, -ty, -tz])) + [sx, sy, 0.0]
      nx, ny, nz = d["normal"]
      n = rz @ (rot @ np.array([nx, -ny, -nz]))             # into the face
      out[i] = (p, math.atan2(-n[1], -n[0]))               # ...and out of it
    return rz @ origin + [sx, sy, 0.0], out

  def _eye_turned(self) -> np.ndarray:
    """Its head's camera's attitude (MuJoCo's axes) in the map frame, as
    `_placed` places it: its own belief, by its IMU and its joints."""
    sm = self.odo.sm
    mujoco.mj_camlight(sm.m, sm.d)
    yaw = self._stance_frame()[2]
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            @ sm.d.cam_xmat[sm.m.camera(NAV_CAMERA).id].reshape(3, 3))

  def see_places(self, dets: dict) -> list[int]:
    """Every place tag in one decode into the memory, in the map frame
    (`_placed`): where the tag is, where it was seen from and, off a look
    that settles it, which way its face points -- solved upright
    (`perception.plumb`: `places.ids` hang plumb, every one), by the level
    the robot itself believes."""
    ids = [i for i in dets if i in self.places.ids]
    if not ids:
      return []
    eye, placed = self._placed(dets, ids)
    cam = self._eye_turned()
    t = float(self.data.time)
    for i in ids:
      p, _ = placed[i]
      self.places.see(i, float(p[0]), float(p[1]), t,
                      math.atan2(eye[1] - p[1], eye[0] - p[0]),
                      plumb_turn(dets[i]["corners"], dets[i]["lens"], cam))
    return ids

  def see_station(self, dets: dict) -> None:
    """A charging station's tags in one decode of the head's camera (#572),
    in the map frame (`_placed`): `station_sighting`, the newest such look
    -- when, from where, which station (#560: its pair says which) and each
    tag seen, where it is and which way its face points by its own
    rotation; of two in one look, the one more of whose tags it saw, the
    nearer. A station is commissioned, never a place: what it learns here
    is where its belief puts what it saw."""
    stations = self.stations or {"station": (None, STATION_TAG_IDS)}
    best = None
    for name, (_, tags) in stations.items():
      ids = [i for i in tags if i in dets]
      if ids:
        near = min(float(np.linalg.norm(dets[i]["t"])) for i in ids)
        if best is None or (len(ids), -near) > (len(best[1]), -best[3]):
          best = (name, ids, tags, near)
    if best is None:
      return
    name, ids, tags, _ = best
    eye, placed = self._placed(dets, ids)
    self.station_sighting = {
      "t": float(self.data.time), "eye": (float(eye[0]), float(eye[1])),
      "station": name, "ids": tuple(tags),
      "tags": {i: (tuple(float(v) for v in p), out) for i, (p, out) in placed.items()}}

  def _place_look_kept(self) -> list:
    """The walking look's last look, when and from where, for a restart
    (#345): forgotten, a restored robot looked at its first step."""
    t, at = self._place_look
    return [t if math.isfinite(t) else None,
            None if at is None else [float(v) for v in at]]

  def _place_look_back(self, kept) -> None:
    """`_place_look_kept` put back; None (a save from before it, or places
    that did not come back) looks anew."""
    t, at = kept if kept is not None else (None, None)
    self._place_look = (-math.inf if t is None else float(t),
                        None if at is None else tuple(float(v) for v in at))

  def look_for_places(self) -> list[int]:
    """One look now: the place tags it decoded -- and its station's, if in
    view (`see_station`)."""
    self._place_look = (float(self.data.time), self.pose)
    dets = self._place_detector().detect(self.data)
    self.see_station(dets)
    return self.see_places(dets)

  def _place_step(self) -> None:
    """The walking look (the module docstring) on its feet and level, never
    while the get-up policy has the body."""
    if not self.places.ids or self.legs == "getup" or not self.level():
      return
    t = float(self.data.time)
    last_t, last = self._place_look
    if t - last_t < LOOK_EVERY_S:
      return
    x, y, th = self.pose
    if last is not None and math.hypot(x - last[0], y - last[1]) < LOOK_MOVED_M \
        and abs(math.remainder(th - last[2], 2 * math.pi)) < LOOK_TURNED_RAD:
      return
    self.look_for_places()

  def _look_around_routine(self, stop) -> Routine:
    """Turn a full circle in `LOOK_AROUND_DEG` steps, a look after each;
    True as soon as `stop()` is."""
    for _ in range(int(round(360.0 / LOOK_AROUND_DEG))):
      self.look_for_places()
      if stop():
        return True
      yield from self._turn_by_routine(LOOK_AROUND_DEG)
    self.look_for_places()
    return bool(stop())

  # ---- finding --------------------------------------------------------------------

  def _building(self, near: tuple[float, float],
                ) -> tuple[Building | None, Callable[[float, float], bool] | None]:
    """The building `near` is in, off its own planning map (`building`), and
    its open edges (`Building.open_edge`) with no LIDAR: `(inside,
    open_edge)`, each None for none.

    ⚠ WITH A LIDAR, NO OPEN EDGES: its rays map walls 5-8 m off, and its
    rectangle reached the shop's row (#837); its finds' order is #796's."""
    from pluggybot.mapping.frontier import OCC_THRESH
    g = self.grid
    inside = building(self._planning_grid() > OCC_THRESH, g.resolution, (g.x_min, g.y_min), near)
    return inside, None if inside is None or self.sensors == "lidar" else inside.open_edge

  def _sight(self) -> Callable[[float, float, float, float], bool]:
    """`in_sight(ax, ay, bx, by)`: does its own map hold nothing solid on the
    straight line between them? What it has not mapped is not solid."""
    from pluggybot.mapping.frontier import OCC_THRESH
    g = self.grid
    # the LIDAR's walls are what the nose camera cannot see through; the
    # layer under its plane (the cage, the signs) is below the camera's eye
    blocks = g.grid > OCC_THRESH
    rows, cols = blocks.shape

    def in_sight(ax: float, ay: float, bx: float, by: float) -> bool:
      n = int(math.hypot(bx - ax, by - ay) / (0.5 * g.resolution)) + 1
      t = np.linspace(0.0, 1.0, n + 1)
      ix = np.floor((ax + (bx - ax) * t - g.x_min) / g.resolution).astype(np.int64)
      iy = np.floor((ay + (by - ay) * t - g.y_min) / g.resolution).astype(np.int64)
      ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
      return not blocks[iy[ok], ix[ok]].any()

    return in_sight

  def _looked_at(self, looked, known, inside, open_edge, after_all=()):
    """A search's `known` and `open_edge` with no LIDAR (#837): inside the
    building, what a look-around (`looked`) had IN OPEN SIGHT -- within
    `BUILDING_REACH_M` of it, nothing solid on its own map between -- counts
    as floor the map knows, never as a room it has not seen, and an open edge
    there is no way on: both wait with the rest of its floor inside. A
    look-around made at a way on AFTER ALL, as it led on to nothing new
    (`after_all`, those of `looked`), shuts no way on.

    ⚠ THE DEPTH CAMERA MAPS 4 m ROUND A LOOK AND A LIDAR 8, so the far end of
    a room the camera robot had looked round in ranked as a room not seen,
    ahead of the shop's (SimNotes, "With no LIDAR, what a look round had in
    open sight is no unseen room"). ⚠ Not all of it as a LIDAR's map has it: a
    wall its map does not hold yet is open floor here, and the room behind it
    waits. ⚠ ONLY WITH NO LOOK-AROUND AT AN OPEN EDGE (`find_routine`): with
    one, each edge down a corridor is in sight of the last one's, and none is
    a way on. ⚠ AND ONE MADE THERE AFTER ALL SHUTS NONE: it is the look that
    uncovers the way on, and shut by it the robot turned back one door short
    of the shop, out of its 600 s. Nor does one made after all where the
    robot's own interrupt had stopped its walk to any viewpoint: resumed, the
    find goes on from there as from a way on."""
    in_sight = self._sight()

    def looked_at(x: float, y: float, by) -> bool:
      return any(math.hypot(x - lx, y - ly) <= BUILDING_REACH_M and in_sight(lx, ly, x, y)
                 for lx, ly in by)

    shut_by = [q for q in looked if q not in after_all]
    return (lambda x, y: known(x, y) or (inside(x, y) and looked_at(x, y, looked)),
            lambda x, y: open_edge(x, y) and not looked_at(x, y, shut_by))

  def _search_map(self, looked, near: tuple[float, float],
                  here: tuple[float, float] | None = None):
    """What a search's next viewpoint is picked over, off the planning map:
    `wall(x, y)` -- a known wall or its inflation --, `seen(x, y)` -- known
    floor within `LOOKED_OVER_M` of a look-around WITH NO WALL BETWEEN --,
    `known(x, y)` -- floor the map knows --, `walk(x, y)` -- how far it is
    to walk from `near` over the map, the planner's costs (`optimistic`),
    inf where no walk gets there -- and the frontier cells a body could
    stand on, as world points. With `here`, where the robot stands (a find's
    with no LIDAR), the walks are measured from the floor it can get to
    where none from `near` reaches it (`own_floor`).

    ⚠ IN SIGHT, NOT IN REACH (#403): a look-around in the lobby had marked
    the lab's floor, 3 m off through a wall, looked over."""
    from scipy.ndimage import distance_transform_edt

    from pluggybot.mapping import optimistic
    from pluggybot.mapping.astar import nearest_traversable
    from pluggybot.mapping.frontier import FREE_THRESH, find_frontiers, inflated
    g = self.grid
    grid = self._planning_grid()
    rows, cols = grid.shape
    walls = inflated(grid, self.INFLATION_CELLS)
    cells = find_frontiers(grid, traversable=(grid < FREE_THRESH) & ~walls)
    frontier = np.column_stack([g.x_min + (cells[:, 0] + 0.5) * g.resolution,
                                g.y_min + (cells[:, 1] + 0.5) * g.resolution])
    in_sight = self._sight()

    def cell(x: float, y: float) -> tuple[int, int] | None:
      cx, cy = g.world_to_cell(x, y)
      return (cx, cy) if 0 <= cx < cols and 0 <= cy < rows else None

    def wall(x: float, y: float) -> bool:
      c = cell(x, y)
      return c is None or bool(walls[c[1], c[0]])

    def known(x: float, y: float) -> bool:
      c = cell(x, y)
      return c is not None and bool(grid[c[1], c[0]] < FREE_THRESH)

    def seen(x: float, y: float) -> bool:
      return known(x, y) and any(
        math.hypot(x - lx, y - ly) <= LOOKED_OVER_M and in_sight(lx, ly, x, y)
        for lx, ly in looked)

    # THE WALK FROM THE ADDRESS: one Dijkstra over the lattice the walks plan
    # on, from the lattice cell nearest the address a body could stand on
    b = optimistic.BLOCK
    cost = optimistic.coarsen(optimistic.map_costs(grid, self.INFLATION_CELLS,
                                                   self.UNKNOWN_COST), b)
    lat = optimistic.lattice_for(cost.shape, g.resolution * b)
    passes = np.isfinite(cost)
    nx, ny = g.world_to_cell(near[0], near[1])
    src = nearest_traversable(passes, (nx // b, ny // b), radius=optimistic.ESCAPE_CELLS)
    if src is None:
      return wall, seen, frontier, None, known
    lat.weigh(cost)

    def walks_from(at: tuple[int, int]) -> np.ndarray:
      return lat.search(at[1] * cost.shape[1] + at[0])[0].reshape(cost.shape)

    field = walks_from(src)
    if here is not None:
      # ...or from the floor the robot can get to, off the cell its own walks
      # start from
      hx, hy = g.world_to_cell(here[0], here[1])
      stand = nearest_traversable(passes, (hx // b, hy // b), radius=optimistic.ESCAPE_CELLS)
      own = own_floor(passes, np.isfinite(field), stand, (nx // b, ny // b))
      if own is not None:
        field, side = walks_from(own), g.resolution * b
        at, was = ([round(g.x_min + (cx + 0.5) * side, 2), round(g.y_min + (cy + 0.5) * side, 2)]
                   for cx, cy in (own, src))
        self.searches_opened.append({"t": round(float(self.data.time), 2), "act": "walk",
                                     "near": [round(near[0], 2), round(near[1], 2)],
                                     "at": at, "was": was})
    # a point whose own lattice cell does not pass (a frontier at the edge
    # of the floor) is read off the nearest one that does
    finite = np.isfinite(field)
    _, (ny_, nx_) = distance_transform_edt(~finite, return_indices=True)

    def walk(x: float, y: float) -> float:
      c = cell(x, y)
      if c is None:
        return math.inf
      ly, lx = c[1] // b, c[0] // b
      jy, jx = int(ny_[ly, lx]), int(nx_[ly, lx])
      if math.hypot(jy - ly, jx - lx) > 2:
        return math.inf
      return float(field[jy, jx])

    return wall, seen, frontier, walk, known

  def _across(self, at: tuple[float, float], eye=None) -> str | None:
    """The other robot standing across its look at `at` (#783), its root, or
    None: one its LIDAR sees (`seen_at`), standing where `others` places it
    at its body -- `seen`, standing or walking (#675), or `resting` --
    between `eye` (its head where none is given: its navigation camera,
    placed as a look places it, `_placed`) and `at`, within `SEAT_HELD_M` of
    the line (`off_line`).
    Never one placed only where it says it is, nor one down or dead
    (`KeepClear` says neither of those `seen` nor `resting`): on the floor
    it is under the line to a sign, and dead it does not move until the
    world stands it up."""
    bodies = [b for b in self._bodies() if b.root and (b.seen or b.resting)
              and self.seen_at(b.root) is not None]
    if not bodies:
      return None
    if eye is None:
      eye, _ = self._placed({}, ())
    for b in bodies:
      if off_line(b.x, b.y, float(eye[0]), float(eye[1]), at[0], at[1]) <= SEAT_HELD_M:
        return b.root
    return None

  def _wait_across_routine(self, at: tuple[float, float], halt, until: float) -> Routine:
    """Stand still while the other robot stands across its look at `at`
    (`_across`), its senses stepped, reading that again every
    `HIDDEN_POLL_S` along the line it looked along, from where it looked --
    so one asked aside meanwhile (it rests standing) waits on the look it
    walks back to take -- until none does, `HIDDEN_WAIT_S` is over, or `halt()`
    (the place seen, its interrupt), and never more than a physics step past
    `until`, the find's own end, so the find is over where its time is. The
    wait's record on the find's trail -- whom it waited for, how long, and
    whether one still stood across as it ended -- or None where none stood
    across."""
    who = self._across(at)
    if who is None:
      return None
    eye, _ = self._placed({}, ())
    t0 = float(self.data.time)
    end = min(until, t0 + HIDDEN_WAIT_S)
    dt = self.model.opt.timestep
    across = who
    while not halt():
      left = end - float(self.data.time)
      if left <= 0.0:
        break
      # ...a step at least: under half of one the hold steps nothing
      yield from self._drive_routine(max(dt, min(HIDDEN_POLL_S, left)), 0.0, 0.0)
      across = self._across(at, eye)
      if across is None:
        break
    return {"waitedFor": who, "seconds": round(float(self.data.time) - t0, 1),
            "across": across is not None}

  def _seen_cell(self, x: float, y: float) -> bool:
    """Has its map seen the cell (x, y) lies in -- free or solid, the
    planner's grid's word (`_planning_at`)?"""
    from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH
    v = self._planning_at(x, y)
    return v is not None and not FREE_THRESH <= v <= OCC_THRESH

  def address_floor(self, near: tuple[float, float],
                    stand: tuple[float, float] | None) -> tuple[float, float] | None:
    """Where a find's walk for its address `near` goes instead (#787), or
    None -- to `near` itself, as before. Only where its map holds that no
    body stands on `near` (its planner's lattice cell no floor, the map's
    doing, never another robot's disc) and has seen `near`'s own cell, and
    `stand` -- the plan's stand-in for `near` -- is a DETOUR: the planner's
    walk to it longer than the walk to the floor it has seen nearest `near`
    by more than `ADDRESS_DETOUR_M`, both from where it stands and priced as
    the planner prices them but for a wall's unseen end (`_end_tolls`, in
    neither), no robot's disc taken out, the stand-in's read as `walks_m`
    reads a goal's (and none, no detour). That
    floor is one a body stands on, within `ADDRESS_FLOOR_M` of `near`, ON ITS
    OWN SIDE: of each stretch of it within `ADDRESS_SIDE_M` further than the
    nearest (joined on the lattice), the one its walk comes to first, at its
    point nearest `near`."""
    from scipy import ndimage

    from pluggybot.mapping import optimistic
    from pluggybot.mapping.frontier import FREE_THRESH
    if stand is None or not self._seen_cell(*near):
      return None
    g, b = self.grid, optimistic.BLOCK
    planning = self._planning_grid()
    cx, cy = g.world_to_cell(near[0], near[1])
    full = optimistic.map_costs(planning, self.INFLATION_CELLS, self.UNKNOWN_COST)
    cost = optimistic.coarsen(full, b)
    lx, ly = cx // b, cy // b
    if np.isfinite(cost[ly, lx]):
      return None                       # ...a body stands there by its map
    full[planning >= FREE_THRESH] = np.inf
    seen = optimistic.coarsen(full, b)
    side = g.resolution * b
    n = int(math.ceil(ADDRESS_FLOOR_M / side))
    y0, y1 = max(ly - n, 0), min(ly + n + 1, seen.shape[0])
    x0, x1 = max(lx - n, 0), min(lx + n + 1, seen.shape[1])
    ys, xs = np.mgrid[y0:y1, x0:x1]
    wx, wy = g.x_min + (xs + 0.5) * side, g.y_min + (ys + 0.5) * side
    d = np.hypot(wx - near[0], wy - near[1])
    floor = np.isfinite(seen[y0:y1, x0:x1]) & (d <= ADDRESS_FLOOR_M)
    if not floor.any():
      return None
    ring = floor & (d <= d[floor].min() + ADDRESS_SIDE_M)
    field = self.walk_field(cost, self.pose_xy())
    walk = field[y0:y1, x0:x1]
    reached = ring & np.isfinite(walk)
    if not reached.any():
      return None
    labels, _ = ndimage.label(ring)
    mine = labels == labels.flat[int(np.argmin(np.where(reached, walk, np.inf)))]
    k = int(np.lexsort((np.where(mine, walk, np.inf).ravel(), np.where(mine, d, np.inf).ravel()))[0])
    # ...the walk to the stand-in as `walks_m` reads a goal's, the least over
    # its lattice cell and the eight round it: the map moves between a plan
    # and this, and a stand-in no walk reaches is no detour
    sx, sy = (v // b for v in g.world_to_cell(stand[0], stand[1]))
    to = field[max(sy - 1, 0):sy + 2, max(sx - 1, 0):sx + 2]
    to = float(to.min()) if to.size else math.inf
    if not (math.isfinite(to) and to - walk.flat[k] > ADDRESS_DETOUR_M):
      return None
    return round(float(wx.flat[k]), 3), round(float(wy.flat[k]), 3)

  def find_routine(self, tag: int, near: tuple[float, float] | None,
                   patience: float, stop=None, resume: bool = False) -> Routine:
    """Find the place `tag` marks (the module docstring). Returns its
    record: `found`, `why` ("found", "not found" -- every viewpoint looked
    from, or `passed` --, "gave up" -- every viewpoint walked for, and no
    walk to one took it anywhere new to look from, the last its `walk` --,
    "out of time" after `patience` s, or "interrupted" by `stop`, which says
    the robot's own interrupt is due: its verb asks it, #692), the `seconds`
    it took, whether it was `remembered`, how many `guesses`, `viewpoints`
    and look-`arounds`, whether it `passed` a way on with no look round there
    (#837; else unsaid), where the place is (`at`) once found, and its
    `trail`, in order: each walk -- what to (`to`: "guess", where the place
    should be; "address"; "floor", the floor it has seen by the address that
    a walk for it went to instead, #787; "viewpoint") and how it ended (its
    `last_drive`) -- and each look round (`lookedAt`) and each wait for the
    other robot across a look (`waitedFor`); then where the belief stood
    (`err` against the truth, a trace's). Out of time, a walk ends where it
    stands and a look-around at its next look.

    `resume` goes on with the search its `stop` last ended, for this tag
    and address, `patience` s more: where it has walked and looked, the
    step it was cut short in to take again, its record one find, its
    `seconds` the searching alone; else it searches afresh."""
    tag = int(tag)
    t0 = float(self.data.time)
    until = t0 + float(patience)
    kept, self._find_kept = self._find_kept, None
    if not (resume and kept is not None and (kept["tag"], kept["near"]) == (tag, near)):
      kept = None
    rec = kept["rec"] if kept else {
      "tag": tag, "remembered": self.places.get(tag) is not None,
      "near": None if near is None else [round(near[0], 2), round(near[1], 2)],
      "guesses": 0, "viewpoints": 0, "arounds": 0, "trail": []}
    began_t, searched = (kept["t"], kept["searched"]) if kept else (t0, 0.0)
    self.last_find = rec

    def seen() -> bool:
      p = self.places.get(tag)
      return p is not None and p.seen_t >= began_t

    def left() -> float:
      return until - float(self.data.time)

    def halt() -> bool:
      return seen() or left() <= 0.0 or (stop is not None and bool(stop()))

    def ended() -> str:
      """Why a walk or a look-around ended the find: "" if it goes on. Out
      of time before its `stop`: there is no search left to ask about."""
      if seen():
        return "found"
      if left() <= 0.0:
        return "out of time"
      return "interrupted" if stop is not None and stop() else ""

    def done(why: str) -> dict:
      p = self.places.get(tag)
      rec.update(found=why == "found", why=why,
                 seconds=round(searched + float(self.data.time) - t0, 1),
                 err=self.truth_error(),
                 **({"at": [round(p.x, 3), round(p.y, 3)]} if p is not None and why == "found"
                    else {}))
      return rec

    def walked(to: str, x: float, y: float, why: str | None = None, **more) -> None:
      """The walk just taken, on the trail: the body's record of it, where
      that record is this walk's, and one the find stopped saying what
      stopped it -- `why`, else "found", "out of time" or "interrupted"."""
      d = self.last_drive
      mine = d is not None and math.hypot(d["goal"][0] - x, d["goal"][1] - y) < 1e-6
      entry = {"to": to, **(d if mine else {"goal": (float(x), float(y))}), **more}
      if entry.get("why") == DRIVE_STOPPED:
        entry["why"] = why or ended() or DRIVE_STOPPED
      rec["trail"].append(entry)

    def looked_round(at: tuple[float, float]) -> None:
      looked.append(at)
      rec["trail"].append({"lookedAt": [round(at[0], 2), round(at[1], 2)]})

    if tag not in self.places.ids:
      return done("not a place")
    yield from self.stand_routine()
    self.look_for_places()
    if seen():
      return done("found")
    looked: list[tuple[float, float]] = []      # where a look-around was done
    guessed: list[tuple[float, float]] = []     # ...and where it was expected
    tried: list = []                            # viewpoints walked to
    began = 0                                   # ...and the looks before the first
    passed, at_edge = None, False   # where a walk to a way on left it (#837)
    owed, after_all = None, []      # ...where one is looked round from after all, and those looks
    went_near = near is None
    if kept:
      looked, guessed, tried = kept["looked"], kept["guessed"], kept["tried"]
      began, went_near = kept["began"], kept["wentNear"]
      # ...and stopped on the way to a viewpoint, with no LIDAR, it goes on as
      # from a way on: looked round from there, a corridor's next edges would
      # wait. A look round its stop cut short is taken again.
      passed = self.pose_xy() if kept["walking"] else None
      owed, after_all = kept["owed"], kept["afterAll"]
    cut = None              # the step its stop cut short: what it had booked before it
    walking = False         # ...and whether that was a walk to a viewpoint, with no LIDAR

    def booked() -> tuple:
      return (len(guessed), len(tried), went_near, began,
              rec["guesses"], rec["viewpoints"], rec["arounds"])

    while not ended():
      mark = booked()
      guess = self.places.expected(tag)
      if guess is not None and not any(math.hypot(guess[0] - gx, guess[1] - gy) < LOOKED_M
                                       for gx, gy in guessed):
        # WHERE IT SHOULD BE: where it was found, or where the fixture's
        # drawing puts it off a sign already read -- facing it from its
        # standoff, a look, and a look round
        guessed.append(guess[:2])
        rec["guesses"] += 1
        gx, gy, gf = guess
        sx, sy = gx + STANDOFF_M * math.cos(gf), gy + STANDOFF_M * math.sin(gf)
        yield from self.drive_to_routine(sx, sy, timeout=min(left(), self.guess_patience(sx, sy)),
                                         stop=halt)
        walked("guess", sx, sy)
        if ended():
          cut = mark
          break
        yield from self.face_routine(wrap_angle(gf + math.pi))
        self.look_for_places()
        if ended():
          cut = mark
          break
        # ...THE OTHER ROBOT ACROSS THAT LOOK waited for, then a look again
        # from there (#783)
        waited = yield from self._wait_across_routine((gx, gy), halt, until)
        if waited is not None:
          rec["trail"].append(waited)
          if ended():
            cut = mark
            break
          x, y = self.pose_xy()
          if math.hypot(x - sx, y - sy) > LOOKED_M:
            # ...asked aside as it waited -- standing still, it rests (#415)
            # -- back to where it looked from
            yield from self.drive_to_routine(sx, sy, timeout=min(left(), self.guess_patience(sx, sy)),
                                             stop=halt)
            walked("guess", sx, sy)
            if ended():
              cut = mark
              break
            x, y = self.pose_xy()
          yield from self.face_routine(math.atan2(gy - y, gx - x))
          self.look_for_places()
          if ended():
            cut = mark
            break
        rec["arounds"] += 1
        if (yield from self._look_around_routine(halt)):
          cut = mark
          break
        looked_round(self.pose_xy())
        continue
      if not went_near:
        # ...else THE ADDRESS, looking as it walks -- or, where its plan's
        # stand-in for it is a detour, the floor it has seen nearest it, on
        # its own side (#787, `address_floor`): asked of the walk's own first
        # plan, and of its plans' stand-ins as it walks, each again once
        # `ADDRESS_REJUDGE_S` has passed; taken once
        went_near = True
        floor, instead, judged = None, None, {}

        def detour() -> bool:
          """The plan stands in for the address by its map's doing, the
          address's own cell seen: is it a detour (`address_floor`)? Each
          stand-in judged again only once `ADDRESS_REJUDGE_S` has passed."""
          nonlocal floor, instead
          t = float(self.data.time)
          if (floor is not None or self._stand_in is None or self._kept_by is None
              or t - judged.get(self._stand_in, -math.inf) < ADDRESS_REJUDGE_S
              or not self._seen_cell(*near)):
            return False
          judged[self._stand_in] = t
          floor = self.address_floor(near, self._stand_in)
          instead = None if floor is None else [round(float(v), 3) for v in self._stand_in]
          return floor is not None
        # ...the walk's first plan, made again as the walk begins: none left in
        # its memo, or a walk whose first step makes none takes this one
        self._plan_near(near[0], near[1])
        if not detour():
          yield from self.drive_to_routine(near[0], near[1], timeout=left(),
                                           stop=lambda: halt() or detour())
          walked("address", *near, why="detour" if floor is not None else None)
        if floor is not None and not ended():
          yield from self.drive_to_routine(floor[0], floor[1], timeout=left(), stop=halt)
          walked("floor", *floor, address=list(near), insteadOf=instead)
        if ended():
          cut = mark
          break
        continue
      here = self.pose_xy()
      fresh = not any(math.hypot(here[0] - lx, here[1] - ly) < LOOKED_M for lx, ly in looked)
      if fresh and here != passed:
        rec["arounds"] += 1
        if (yield from self._look_around_routine(halt)):
          cut = mark
          break
        looked_round(here)
        if owed is not None and math.dist(here, owed) < LOOKED_M:
          after_all.append(here)
        continue
      centre = near if near is not None else here
      wall, seen_over, frontier, walk, known = self._search_map(
        looked, centre, None if self.sensors == "lidar" else here)
      inside, open_edge = (None, None) if near is None else self._building(near)
      if open_edge is not None:
        known, open_edge = self._looked_at(looked, known, inside, open_edge, after_all)
      vp = next_viewpoint(centre, here, looked, tried, wall, frontier, seen_over,
                          walk, known, inside, open_edge)
      indoors = vp is not None and open_edge is not None and inside(*vp)
      way_on = (indoors and open_edge(*vp)
                and any(math.dist(vp, f) < 1e-3 for f in frontier))
      if here == passed and not (way_on or (indoors and not known(*vp))):
        # ...a way on that led to nothing new, no room unseen and no way on, is
        # looked round from after all, before its own floor is gone over: a
        # look that shuts no way on (`_looked_at`)
        passed, owed = None, here if fresh else None
        continue
      if fresh and at_edge:
        rec["passed"] = True
      if way_on and after_all and not self._looked_at(after_all, known, inside, open_edge)[1](*vp):
        self.searches_opened.append({"t": round(float(self.data.time), 2), "act": "way",
                                     "near": rec["near"], "at": list(vp)})
      if vp is None:
        # ⚠ NOT FOUND MEANS LOOKED (#439): the other robot resting in front
        # of the dock with nowhere to step, every walk gave up where it
        # stood, the lattice ran out in 23 s, and the find said it had
        # looked from every place near there -- Rowan took the board's tags
        # for moved. A search none of whose viewpoints' walks took it
        # anywhere new to look from gave up, in the last walk's words.
        if tried and len(looked) == began:
          rec["walk"] = next((w for w in reversed(rec["trail"]) if "to" in w), None)
          return done("gave up")
        return done("not found")
      if not tried:
        began = len(looked)
      tried.append(vp)
      rec["viewpoints"] += 1
      arrived = yield from self.drive_to_routine(vp[0], vp[1], stop=halt,
                                                 timeout=min(left(), VIEWPOINT_PATIENCE_S))
      walked("viewpoint", *vp)
      if ended():
        cut, walking = mark, open_edge is not None
        break
      # ⚠ A WAY ON IS PASSED, NOT LOOKED ROUND FROM (#837, `_looked_at`), WHERE
      # A WALK SHORT OF IT ENDED TOO: a look round in a corridor makes its next
      # edges wait. The next pick is made from there, and only one that is
      # nothing new has it look round first. One reached took the search
      # somewhere, so this one never "gave up" (`began`).
      passed, at_edge = self.pose_xy() if way_on else None, way_on
      if way_on and arrived:
        began = -1
    why = ended()
    if why == "interrupted":
      # ...kept for `resume`, the step its stop cut short unbooked so it is
      # taken again: a walk to a viewpoint or the address, a guess, a look
      if cut is not None:
        del guessed[cut[0]:], tried[cut[1]:]
        went_near, began = cut[2], cut[3]
        rec.update(guesses=cut[4], viewpoints=cut[5], arounds=cut[6])
      self._find_kept = {"tag": tag, "near": near, "rec": rec, "t": began_t,
                         "searched": searched + float(self.data.time) - t0,
                         "looked": looked, "guessed": guessed, "tried": tried,
                         "began": began, "wentNear": went_near, "walking": walking,
                         "owed": owed, "afterAll": after_all}
    return done(why)

  def guess_patience(self, x: float, y: float) -> float:
    """What a walk to where a place should be, at (x, y), is given, s:
    `GUESS_WALK_S_M` a metre of the walk there over its own map
    (`walk_m`), or `VIEWPOINT_PATIENCE_S` for a near one (#698)."""
    return max(VIEWPOINT_PATIENCE_S, GUESS_WALK_S_M * self.walk_m(x, y))

  # ---- what the search asks of its body ------------------------------------------

  def stand_routine(self):
    """On its feet already: it rests standing."""
    return
    yield

  def _turn_by_routine(self, degrees: float):
    """A turn where it stands by `degrees`, the look-around's step."""
    yield from self.face_routine(math.remainder(self.pose[2] + math.radians(degrees),
                                                2 * math.pi))
