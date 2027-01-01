"""With no LIDAR a step's walk past what its look sees goes over floor its
D435 saw before (#837): `FloorMemory` (`humanoid/mission.py`), `seen_before`
and `_past_look` (`humanoid/body.py`), `Body.lost_grip`
(`procedure/steps.py`). Each clause pinned as cheaply as it fails for the
right reason: a memory built by hand, or folded from made-up pictures, and
judged by a direct call; a body on a bare floor where the claim is about a
step. docs/SimNotes.md, "A step over floor it saw", has the story."""

import dataclasses
import math
import types

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import body as B
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import (HAND_OVER_DUE_S, HANDS_HOME_DUE_S, STEP_LEVEL_WAIT_S, STEP_LOW_M, STEP_NEARER_M,
                                     STEP_OWN_M, STEP_SEEN_HALF_M, STEP_STOP_S, STEP_V, STEP_VIEW_RAD, STEP_WALL_M,
                                     TURN_STOP_RAD, seen_before)
from pluggybot.humanoid.mission import (_DISC, DEPTH_PERIOD, FLOOR_FREE_S, FLOOR_KEEP_M, FLOOR_RING_LOW, KNEE_JUMP_M,
                                        KNEE_JUMP_RAD, KNEE_M, KNEE_S, KNEE_Z, LOW_MIN_Z, OVER_Z, STEP_SEEN_CELL_M,
                                        STEP_SEEN_TOL_M, FloorMemory, KneeMemory, _cell_centres, _cell_keys, _ring_at,
                                        _seen_past, seen_columns, wall_floor)
from pluggybot.perception.depth import MAX_Z, MIN_Z, NOISE_K, SHEET_K, DepthPicture
from pluggybot.procedure import steps
from test_hands import _Life, _stub
from test_step_look import EYE, FOCAL, SHELF, SIZE, _picture, _turn

CELL = STEP_SEEN_CELL_M
#: A 0.5 m step's walk along +x from the pelvis: where it would stop.
WALK = 0.5 + STEP_V * STEP_STOP_S
#: ...and as far as its look reads its way.
REACH = WALK + STEP_WALL_M
POSE = (0.0, 0.0, 0.0)


def _memory(free=(), met=(), t: float = 0.0) -> FloorMemory:
  """A memory holding cells seen free (`free`, floor points) and met (`met`:
  those points kept, their cells met), all at time `t`."""
  return _mem((free, False, t), (met, True, t))


def _mem(*groups) -> FloorMemory:
  """A memory of floor points' cells by groups of (points, met, time) -- and
  a fourth, whether a met group is known low (`low`; True where not given,
  as of its time) -- a later group's word on a cell replacing an earlier's; a
  met group's points kept."""
  word: dict[int, tuple[float, bool, bool]] = {}
  pts = []
  for points, met, t, *low in groups:
    points = np.array(points, dtype=float).reshape(-1, 2)
    for k in _cell_keys(points):
      word[int(k)] = (float(t), bool(met), bool(met and (not low or low[0])))
    if met:
      pts.append(points)
  keys = np.array(sorted(word), dtype=np.int64)
  pts = np.concatenate(pts) if pts else np.zeros((0, 2))
  pts = pts[np.array([word[int(k)][1] for k in _cell_keys(pts)], dtype=bool)] if len(pts) else pts
  mem = FloorMemory()
  mem.restore_kept({"seen": [0.0, 0.0, 0.0]}, {
    "floorKeys": keys, "floorT": np.array([word[int(k)][0] for k in keys]),
    "floorMet": np.array([word[int(k)][1] for k in keys], dtype=bool),
    "floorLow": np.array([word[int(k)][2] for k in keys], dtype=bool),
    "floorLowT": np.array([word[int(k)][0] if word[int(k)][2] else 0.0 for k in keys]), "floorPts": pts})
  return mem


#: A room's far wall, m ahead of the pelvis: what a ray at the head's height
#: over a low thing reads (log entry 331's RD2).
ROOM_BACK = 2.5


def _counter_picture(face_x: float, top: float, deep: float = 0.6, half: float = math.inf,
                     back: float = ROOM_BACK, hang=None, drop=None) -> DepthPicture:
  """A made-up D435 picture over a bare floor with a counter across the way
  (`test_step_look._picture`'s camera): its face `face_x` m ahead of the
  pelvis, its top `top` m up, `deep` m deep, `half` m either side -- a wall
  across the room `back` m ahead -- and where given (`hang`: x, z from, z
  to, m) a board hung across the way; NaN where `drop` (a mask over the
  picture) says no reading came back."""
  rows, cols = SIZE
  turn = _turn()
  v, u = np.meshgrid(np.arange(rows) - rows / 2 + 0.5, np.arange(cols) - cols / 2 + 0.5,
                     indexing="ij")
  d = np.stack([u / FOCAL, -v / FOCAL, -np.ones_like(u)], axis=-1) @ turn.T
  with np.errstate(divide="ignore", invalid="ignore"):
    t = np.where(d[..., 2] < 0.0, EYE[2] / -d[..., 2], np.inf)
    tf = np.where(d[..., 0] > 0.0, (face_x - EYE[0]) / d[..., 0], np.inf)
    zf = EYE[2] + tf * d[..., 2]
    t = np.where((zf >= 0.0) & (zf <= top) & (np.abs(EYE[1] + tf * d[..., 1]) <= half),
                 np.minimum(t, tf), t)
    tt = np.where(d[..., 2] < 0.0, (top - EYE[2]) / d[..., 2], np.inf)
    xt = EYE[0] + tt * d[..., 0]
    t = np.where((xt >= face_x) & (xt <= face_x + deep) & (np.abs(EYE[1] + tt * d[..., 1]) <= half),
                 np.minimum(t, tt), t)
    tb = np.where(d[..., 0] > 0.0, (back - EYE[0]) / d[..., 0], np.inf)
    t = np.where(EYE[2] + tb * d[..., 2] >= 0.0, np.minimum(t, tb), t)
    if hang is not None:
      th = np.where(d[..., 0] > 0.0, (hang[0] - EYE[0]) / d[..., 0], np.inf)
      zh = EYE[2] + th * d[..., 2]
      t = np.where((zh >= hang[1]) & (zh <= hang[2]), np.minimum(t, th), t)
  z = np.where((t >= MIN_Z) & (t <= MAX_Z), t, np.nan)
  if drop is not None:
    z = np.where(drop, np.nan, z)
  pts = EYE + d[~np.isnan(z)] * z[~np.isnan(z)][:, None]
  return DepthPicture(z=z, points=pts, eye=EYE, turn=turn, focal=FOCAL, near=MIN_Z, reach=MAX_Z,
                      noise_k=NOISE_K)


def _corridor_cells(half=STEP_SEEN_HALF_M, reach=REACH):
  """Every floor point of the way along +x from the pelvis that a step's
  look asks, `unseen_along`'s lattice."""
  along = np.arange(0.0, reach + 1e-9, CELL)
  across = np.arange(-half, half + 1e-9, CELL)
  S, L = (a.ravel() for a in np.meshgrid(along, across, indexing="ij"))
  return np.stack([S, L], axis=1)[np.hypot(S, L) > STEP_OWN_M]


def _judge(mem, t, way=(1.0, 0.0), corrected=(0.0, 0.0, 0.0), walk=WALK, pose=POSE):
  return seen_before(mem, (0.0, 0.0), *way, walk, pose, corrected, t)


def test_floor_seen_free_counts_for_seven_minutes_and_a_thing_met_as_long():
  """Every cell of the way seen free goes until `FLOOR_FREE_S`, then the
  first is refused; a thing met across it (its points kept) ends the way
  short of it while it counts -- `FLOOR_FREE_S` too, never only the knees'
  `KNEE_S` (log entry 320: the clear's bin, seen once, was met 72-256 s
  before its steps) -- and past that is a cell that no longer counts --
  refused there, never stepped through. Along the way or across it."""
  assert (FLOOR_FREE_S, KNEE_S) == (420.0, 60.0)
  free = _corridor_cells()
  mem = _memory(free=free)
  assert _judge(mem, FLOOR_FREE_S - 0.1) is None
  assert _judge(mem, FLOOR_FREE_S + 0.1) == pytest.approx(STEP_OWN_M, abs=CELL)
  # ...its points two cells deep: the look counts a cell behind a face it met;
  # the floor seen again since, the face not
  wall = free[(free[:, 0] > 0.39) & (free[:, 0] < 0.43)]
  for turn in (0.0, 90.0, -90.0):
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    rot = np.array([[c, s], [-s, c]])
    mem = _mem((free[free[:, 0] < 0.39] @ rot, False, 100.0), (wall @ rot, True, 0.0))
    for t in (KNEE_S - 0.1, KNEE_S + 140.0, FLOOR_FREE_S - 0.1):
      assert _judge(mem, t, way=(c, s)) is None, (turn, t)
    assert _judge(mem, FLOOR_FREE_S + 0.1, way=(c, s)) == pytest.approx(0.4, abs=1e-9), turn
  # ...and floor never seen is refused where it begins
  assert _judge(_memory(free=free[free[:, 0] < 0.3]), 1.0) == pytest.approx(0.3, abs=1e-9)
  assert _judge(FloorMemory(), 1.0) == pytest.approx(STEP_OWN_M, abs=CELL)


def test_a_cell_met_counts_and_gives_its_point_until_seven_minutes():
  """A cell the memory met counts as long as one seen free (`counts`), and
  its point is a step's to keep off (`met_points`) as long -- 200 s on,
  past the knees' `KNEE_S`, both; past `FLOOR_FREE_S`, neither."""
  met = [(0.4, 0.1)]
  mem = _memory(free=[(0.2, 0.0)], met=met)
  for t, held in ((KNEE_S + 140.0, True), (FLOOR_FREE_S - 0.1, True), (FLOOR_FREE_S + 0.1, False)):
    assert mem.counts(np.array(met + [(0.2, 0.0)]), t, POSE).tolist() == [held, held], t
    pts = mem.met_points(t, POSE)
    assert pts.tolist() == ([list(met[0])] if held else []), t


#: The clear's bin, as `_counter_picture` draws it: its top 0.45 m up, 0.4 m
#: deep and 0.2 m either side.
BIN = {"top": 0.45, "deep": 0.4, "half": 0.2}


def _bin(face_x: float) -> DepthPicture:
  return _counter_picture(face_x, **BIN)


def test_a_cell_known_low_counts_seven_minutes_and_one_met_but_not_known_low_the_knees_minute():
  """ONLY A CELL IT KNOWS LOW GETS SEVEN MINUTES (#837's second review of log
  entry 320): a met cell known low counts, and gives its point,
  `FLOOR_FREE_S`; one met but not known low, `KNEE_S`, as before entry 320;
  free floor beside them seven minutes either way."""
  low, other, free = [(0.4, 0.1)], [(0.4, -0.1)], [(0.2, 0.0)]
  mem = _mem((free, False, 0.0), (low, True, 0.0), (other, True, 0.0, False))
  assert mem.low.tolist() == [bool(k in _cell_keys(np.array(low))) for k in mem.keys] and mem.low.sum() == 1
  for t, has_low, has_other in ((KNEE_S - 0.1, True, True), (KNEE_S + 0.1, True, False),
                                (KNEE_S + 140.0, True, False), (FLOOR_FREE_S + 0.1, False, False)):
    assert mem.counts(np.array(low + other + free), t, POSE).tolist() == [has_low, has_other, has_low], t
    assert sorted(map(tuple, mem.met_points(t, POSE).tolist())) == sorted(
      (low if has_low else []) + (other if has_other else [])), t


def test_a_wall_met_with_its_head_height_out_of_the_picture_counts_the_knees_minute():
  """A WALL SEEN FROM 1.3 M IS MET ONLY AT ITS KNEES (#837's second review):
  the D435 sees `OVER_Z` only 0.19-1.1 m ahead, so its frame holds no point
  at the head's height there, and its cells, never known low, count
  `KNEE_S` and give their points no longer; seen from 0.6 m, where it holds
  one, the same."""
  for wall_x in (1.3, 0.6):
    pic = _picture(wall_x=wall_x)
    assert bool((pic.points[:, 2] >= OVER_Z).any()) is (wall_x < 1.0), "premise"
    mem = FloorMemory()
    mem.fold(pic, 0.0, POSE, POSE)
    face = np.abs(_cell_centres(mem.keys)[:, 0] - wall_x) < 1e-9
    assert mem.met[face].all() and face.sum() > 5 and not mem.low.any(), wall_x
    pts = _cell_centres(mem.keys[face])
    assert mem.counts(pts, KNEE_S - 1.0, POSE).all() and not mem.counts(pts, KNEE_S + 1.0, POSE).any(), wall_x
    assert len(mem.met_points(KNEE_S - 1.0, POSE)) and not len(mem.met_points(KNEE_S + 1.0, POSE)), wall_x
  # ...and no ray goes on past the head height of a column behind the camera,
  # wherever its mirror image would fall
  q = np.array([(0.45, 0.0), (0.45, 0.2)])
  assert _seen_past(pic, q, OVER_Z).all()
  assert not _seen_past(pic, 2.0 * EYE[:2] - q, 2.0 * EYE[2] - OVER_Z).any()


@pytest.mark.parametrize("told", (NOISE_K, SHEET_K), ids=("part", "sheet"))
def test_a_bin_is_known_low_from_a_frame_that_had_its_head_height_in_the_picture_and_kept_so_from_further(told):
  """A BIN SEEN FROM 0.6 M, ITS HEAD HEIGHT IN THE PICTURE AND NOTHING THERE,
  IS KNOWN LOW AND COUNTS SEVEN MINUTES (#837's second review); first seen from
  1.4 m, where that height lies above the picture, a minute -- and five after
  a nearer frame; known low, a farther frame that meets it again keeps it
  so, counting from that frame -- but not once a frame saw its floor free
  there, nor once the memory forgot it: met from afar, that is a first
  meeting. At the data sheet's told noise too, where no floor lay as far past
  the ray 8 cm over it as was asked (`_seen_past`'s `floor`)."""
  face = [(1.4, y) for y in (-0.15, 0.0, 0.15)]
  near, far = (0.8, 0.0, 0.0), POSE

  def seen(pic):
    return dataclasses.replace(pic, noise_k=told)
  assert not (_bin(0.6).points[:, 2] >= OVER_Z).any(), "premise: nothing at the head's height"
  # ...from 0.6 m
  mem = FloorMemory()
  mem.fold(seen(_bin(0.6)), 0.0, near, POSE)
  at = mem.met & (np.abs(_cell_centres(mem.keys)[:, 0] - 1.4) < 0.45)
  assert at.sum() > 50 and np.array_equal(mem.low, at) and mem.counts(np.array(face), 0.0, POSE).all()
  for t, counts in ((KNEE_S + 140.0, True), (FLOOR_FREE_S + 1.0, False)):
    assert bool(mem.counts(np.array(face), t, POSE).all()) is counts, t
  # ...first from 1.4 m: a minute; then from 0.6 m, five
  mem = FloorMemory()
  mem.fold(seen(_bin(1.4)), 0.0, far, POSE)
  assert mem.met.any() and not mem.low.any() and mem.counts(np.array(face), 0.0, POSE).all()
  assert not mem.counts(np.array(face), KNEE_S + 1.0, POSE).any()
  mem.fold(seen(_bin(0.6)), 10.0, near, POSE)
  assert mem.counts(np.array(face), 10.0 + KNEE_S + 140.0, POSE).all()
  # ...known low from 0.6 m, then met again from 1.4 m
  mem = FloorMemory()
  mem.fold(seen(_bin(0.6)), 0.0, near, POSE)
  mem.fold(seen(_bin(1.4)), 100.0, far, POSE)
  k = _cell_keys(np.array(face))
  assert mem.t[np.isin(mem.keys, k)].tolist() == [100.0] * 3 and mem.low[np.isin(mem.keys, k)].all()
  assert mem.counts(np.array(face), 100.0 + KNEE_S + 140.0, POSE).all()
  assert not mem.counts(np.array(face), 100.0 + FLOOR_FREE_S + 1.0, POSE).any()
  # ...the bin taken away and brought back, or the memory forgotten between
  for between in ("free", "forgot"):
    mem = FloorMemory()
    mem.fold(seen(_bin(0.6)), 0.0, near, POSE)
    if between == "free":
      mem.fold(seen(_picture()), 50.0, near, POSE)
      assert not mem.met[np.isin(mem.keys, k)].any(), "premise: its floor seen free"
    else:
      mem.forget()
    mem.fold(seen(_bin(1.4)), 100.0, far, POSE)
    assert mem.counts(np.array(face), 100.0 + KNEE_S - 1.0, POSE).all(), between
    assert not mem.counts(np.array(face), 100.0 + KNEE_S + 1.0, POSE).any(), between


def test_a_cell_met_from_past_the_knees_is_never_made_known_low_but_keeps_what_a_nearer_frame_knew(monkeypatch):
  """PAST `KNEE_M` A FRAME MAKES NO MET CELL KNOWN LOW, WHATEVER ITS PICTURE
  HOLDS (C95, lane C's ring merged with lane A's flag): there its pixels are
  coarser than a thin tall thing, and the D435 framed `OVER_Z` out to 1.85 m
  in `shelf checkout 1`'s frames. Every head height seen past here, a thing met
  first from 1.8 m counts a minute; met from 1.2 m it is known low, and met
  again from 1.8 m it stays so, counting from that frame."""
  monkeypatch.setattr("pluggybot.humanoid.mission._seen_past",
                      lambda pic, q, *a, **kw: np.ones(len(q), dtype=bool))
  face = np.array([(1.8, y) for y in (-0.1, 0.0, 0.1)])
  near, far = (0.6, 0.0, 0.0), POSE

  def seen_from(pose):
    return _points([(fx - pose[0], fy, 0.3) for fx, fy in face])

  k = _cell_keys(face)
  # ...first from 1.8 m: a minute
  mem = FloorMemory()
  mem.fold(seen_from(far), 0.0, far, POSE)
  assert mem.met[np.isin(mem.keys, k)].sum() == 3 and not mem.low.any()
  assert mem.counts(face, KNEE_S - 1.0, POSE).all() and not mem.counts(face, KNEE_S + 1.0, POSE).any()
  # ...from 1.2 m known low, then met again from 1.8 m: kept so
  mem = FloorMemory()
  mem.fold(seen_from(near), 0.0, near, POSE)
  assert mem.low[np.isin(mem.keys, k)].sum() == 3, "premise: a nearer frame makes it known low"
  mem.fold(seen_from(far), 100.0, far, POSE)
  assert mem.t[np.isin(mem.keys, k)].tolist() == [100.0] * 3 and mem.low[np.isin(mem.keys, k)].all()
  assert mem.counts(face, 100.0 + KNEE_S + 140.0, POSE).all()


def test_a_word_known_low_that_no_longer_counts_passes_nothing_on():
  """A STALE WORD PASSES ITS CLASS ON TO NONE (log entry 331's RD3): a bin
  known low from 0.6 m, kept past `FLOOR_FREE_S`, then met from 1.3 m, its
  head height out of the picture, is met as for the first time -- a minute;
  met so inside the window, known low still, as of its first look (log entry
  339's RD9: at 300 s its flag outlasts the new word's minute)."""
  face = [(1.4, y) for y in (-0.15, 0.0, 0.15)]
  k = _cell_keys(np.array(face))
  for later, low in ((FLOOR_FREE_S + 1.0, False), (300.0, True)):
    mem = FloorMemory()
    mem.fold(_bin(0.6), 0.0, (0.8, 0.0, 0.0), POSE)
    assert mem.low[np.isin(mem.keys, k)].all(), "premise: known low from 0.6 m"
    mem.fold(_bin(1.3), later, (0.1, 0.0, 0.0), POSE)
    held = np.isin(mem.keys, k)
    assert held.sum() == 3 and mem.t[held].tolist() == [later] * 3 and mem.met[held].all(), "premise: met again"
    assert bool(mem.low[held].all()) is low and bool(mem.low[held].any()) is low, later
    assert bool(mem.counts(np.array(face), later + KNEE_S + 1.0, POSE).all()) is low, later


def _head_pixel(pic, q):
  """Where the point `OVER_Z` over each floor point `q` falls in `pic`: its
  row and column unrounded, how far along the axis it lies, and what its
  pixel read (nan: nothing, or outside the picture)."""
  p = (np.column_stack([q, np.full(len(q), OVER_Z)]) - pic.eye) @ pic.turn
  a = -p[:, 2]
  rows, cols = pic.z.shape
  v, u = -pic.focal * p[:, 1] / a + rows / 2 - 0.5, pic.focal * p[:, 0] / a + cols / 2 - 0.5
  r, c = np.rint(v).astype(int), np.rint(u).astype(int)
  inside = (a > 1e-6) & (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
  read = np.full(len(q), np.nan)
  read[inside] = pic.z[r[inside], c[inside]]
  return v, u, a, read


def _dropped_over(x: float) -> DepthPicture:
  """A bin `x` m ahead with nothing behind it, the head-height pixel over
  each cell of its face's column within 0.1 m of the way read as nothing (a
  shadow, a lost return)."""
  ys = np.arange(-0.1, 0.1 + 1e-9, CELL)
  v, u, _, _ = _head_pixel(_counter_picture(x, **BIN, back=math.inf), np.stack([np.full(len(ys), x), ys], axis=1))
  drop = np.zeros(SIZE, dtype=bool)
  drop[np.rint(v).astype(int), np.rint(u).astype(int)] = True
  return _counter_picture(x, **BIN, back=math.inf, drop=drop)


@pytest.mark.parametrize("case", ["wall", "nothing", "dropped", "nearer", "room"])
def test_a_cell_is_known_low_only_where_its_ray_at_head_height_went_on_past_it(case):
  """KNOWN LOW ONLY WHERE THE RAY AT THE HEAD'S HEIGHT WENT ON BEYOND THE CELL
  (log entry 331's RD2; `_seen_past`): the pixel its middle at `OVER_Z`
  falls on must hold a reading further than it by more than
  `STEP_SEEN_TOL_M` and three sigmas -- or none, where that ray,
  unobstructed, meets the floor beyond the part's range (log entry 336's
  RD6). Not enough, each leaving its met cells a minute by their own word (a
  cell known low beside one may lend it more): a wall whose cells' head
  height falls in the upper half of the top row (that pixel's ray meets
  the wall just under `OVER_Z`: no tall point); a bin 0.45 m ahead whose
  head-height pixels read nothing where the floor they look at lies in range
  (a shadow, a lost return); a bin whose head height a board hung nearer
  hides. A bin with the room's far wall behind it is known low, as before,
  and so is one 0.9 m ahead with nothing behind it: open room, whose
  head-height pixels read nothing because their floor lies past the range."""
  x = {"wall": 1.125, "dropped": 0.45}.get(case, 0.9)
  pic = {"wall": lambda: _picture(wall_x=x), "nothing": lambda: _counter_picture(x, **BIN, back=math.inf),
         "dropped": lambda: _dropped_over(x), "nearer": lambda: _counter_picture(x, **BIN, hang=(0.55, 1.1, 1.3)),
         "room": lambda: _counter_picture(x, **BIN)}[case]()
  mem = FloorMemory()
  mem.fold(pic, 0.0, POSE, POSE)
  mid = _cell_centres(mem.keys)
  cells = mem.met & (np.abs(mid[:, 0] - x) < 1e-9) & (np.abs(mid[:, 1]) <= 0.1)
  v, u, a, read = _head_pixel(pic, mid[cells])
  rows, cols = pic.z.shape
  tall = pic.points[pic.points[:, 2] >= OVER_Z]
  assert cells.sum() >= 5 and ((v >= -0.5) & (v < rows - 0.5) & (u >= -0.5) & (u < cols - 0.5)).all(), (
    "premise: met, its head height inside the picture")
  assert not len(tall) or tall[:, 0].max() < x - 0.3, "premise: no point at the head's height near it"
  if case == "wall":
    assert ((v >= -0.5) & (v < 0.0)).all() and np.allclose(read, a, atol=0.02), "premise: the top row's upper half"
  elif case in ("nothing", "dropped"):
    floor = a * EYE[2] / (EYE[2] - OVER_Z)
    assert np.isnan(read).all(), "premise: read nothing"
    assert ((floor > MAX_Z + 0.2) if case == "nothing" else (floor < MAX_Z - 0.2)).all(), (
      "premise: the floor its ray looks at past the range, or in it")
  elif case == "nearer":
    assert (read < a - 0.2).all(), "premise: read a thing nearer"
  else:
    assert (read > a + STEP_SEEN_TOL_M + 3.0 * NOISE_K * a * a).all(), "premise: read past it"
  low = case in ("room", "nothing")
  assert bool(mem.low[cells].all()) is low and bool(mem.low[cells].any()) is low
  pts = _cell_centres(mem.keys[cells])
  later = mem.counts(pts, KNEE_S + 140.0, POSE, beside=False)
  assert bool(later.all()) is bool(later.any()) is low and mem.counts(pts, KNEE_S - 1.0, POSE).all()
  # ...the lost return's as long as the cells of its top 2.5 cm behind it, over
  # which the picture did read (`FloorMemory._by_a_low_one`); no other's
  assert bool(mem.counts(pts, KNEE_S + 140.0, POSE).all()) is (low or case == "dropped")


def test_a_ray_goes_on_past_a_cell_by_the_tolerance_and_three_sigmas_of_the_told_noise():
  """`_seen_past`'s margin (log entry 331's RD2): the head-height pixel over
  a cell reads past it only further than `STEP_SEEN_TOL_M` and three sigmas
  of the picture's told noise (`noise_k`, as `seen_columns`) -- 3.5 sigmas
  past, yes; 2.5, no, nor at the column or nearer; told ten times the noise,
  3.5 of the part's sigmas, no. Nothing read there is past: 0.95 m ahead its
  ray meets the floor beyond the range (log entry 336's RD6)."""
  pic = _counter_picture(0.9, **BIN)
  q = np.array([(0.95, 0.0)])
  v, u, a, _ = _head_pixel(pic, q)
  r, c, a = int(np.rint(v[0])), int(np.rint(u[0])), float(a[0])
  sigma = NOISE_K * a * a
  for read, k, past in ((a + STEP_SEEN_TOL_M + 3.5 * sigma, 1.0, True), (a + STEP_SEEN_TOL_M + 2.5 * sigma, 1.0, False),
                        (a, 1.0, False), (a - 0.3, 1.0, False), (np.nan, 1.0, True),
                        (a + STEP_SEEN_TOL_M + 3.5 * sigma, 10.0, False), (a + STEP_SEEN_TOL_M + 31.0 * sigma, 10.0, True)):
    z = pic.z.copy()
    z[r, c] = read
    got = _seen_past(dataclasses.replace(pic, z=z, noise_k=k * NOISE_K), q, OVER_Z)
    assert bool(got[0]) is past, (read - a, k)


def test_a_pixel_that_read_nothing_is_past_only_where_its_ray_meets_the_floor_beyond_the_range():
  """AN EMPTY PIXEL IS OPEN ROOM ONLY WHERE ITS RAY COULD MEET NOTHING IN
  RANGE (log entry 336's RD6; `_seen_past`): the head-height pixel over a
  cell read nothing -- past where the ray through that point, unobstructed,
  meets the floor further along its axis than the picture's `reach` (the
  point's axial depth times the eye's height over the eye's height less
  `OVER_Z`), never where it meets it nearer: 0.45 and 0.5 m ahead no, 0.6,
  0.7 and 0.9 m yes; told a 2 m reach, 0.45 m too; told 4 m, only 0.9 m. A
  ray level or rising never meets the floor: a camera facing level, the
  empty pixel of a point at its eye's height or above is past."""
  pic = _counter_picture(0.9, **BIN)
  xs = np.array([0.45, 0.5, 0.6, 0.7, 0.9])
  q = np.stack([xs, np.zeros(len(xs))], axis=1)
  v, u, a, _ = _head_pixel(pic, q)
  z = pic.z.copy()
  z[np.rint(v).astype(int), np.rint(u).astype(int)] = np.nan
  floor = a * EYE[2] / (EYE[2] - OVER_Z)
  assert (np.abs(floor - MAX_Z) > 0.2).all() and (np.abs(floor - 4.0) > 0.2).all(), "premise: clear of each range"
  for reach, past in ((MAX_Z, [False, False, True, True, True]), (2.0, [True] * 5),
                      (4.0, [False, False, False, False, True])):
    assert _seen_past(dataclasses.replace(pic, z=z, reach=reach), q, OVER_Z).tolist() == past, reach
  level = dataclasses.replace(pic, z=np.full(SIZE, np.nan), turn=_turn(0.0))
  for over in (0.0, 0.1):
    assert _seen_past(level, np.array([(1.0, 0.0)]), EYE[2] + over).tolist() == [True], over


def test_a_point_at_head_height_within_the_tolerance_of_a_cell_unknows_it_from_any_frame():
  """A FRAME THAT MEETS A POINT AT `OVER_Z` AND UP IN A CELL OR WITHIN
  `STEP_SEEN_TOL_M` OF IT MAKES IT TALL (#837's second review): one 0.04 m
  beside the bin's last cell, in the frame that saw the bin or in a later
  one that met nothing of the bin, leaves that cell a minute; the cell
  beside it, 0.065 m off the point, stays known low."""
  pic = _bin(0.6)
  mem = FloorMemory()
  mem.fold(pic, 0.0, POSE, POSE)
  mid = _cell_centres(mem.keys)
  edge = mem.met & (np.abs(mid[:, 0] - 0.6) < 1e-9)
  y = mid[edge, 1].max()
  assert mem.low[edge].all() and y > 0.15, "premise"
  point = (0.6, y + CELL / 2 + 0.04, OVER_Z + 0.1)
  last, inside = np.array([(0.6, y)]), np.array([(0.6, y - CELL)])
  for later in (False, True):
    mem = FloorMemory()
    if later:
      mem.fold(pic, 0.0, POSE, POSE)
      mem.fold(_points([point]), 5.0, POSE, POSE)
    else:
      mem.fold(dataclasses.replace(pic, points=np.concatenate((pic.points, [point]))), 5.0, POSE, POSE)
    assert not mem.counts(last, 5.0 + KNEE_S + 1.0, POSE).any(), later
    assert mem.counts(inside, 5.0 + KNEE_S + 1.0, POSE).all(), later
    assert not mem.counts(np.array([point[:2]]), 5.0 + KNEE_S + 1.0, POSE).any(), later


def test_the_newest_frame_that_has_a_cells_head_height_in_the_picture_decides():
  """A wall's face met from 0.6 m is tall; a counter 0.5 m high met there by
  a newer frame from as near is known low across the way and ends it for
  seven minutes (far to a side its head height lies past the picture's
  edge: not known low)."""
  wall, counter = _picture(wall_x=0.6), _counter_picture(0.6, 0.5)
  assert (wall.points[:, 2] >= OVER_Z).any() and not (counter.points[:, 2] >= OVER_Z).any(), "premise"
  mem = FloorMemory()
  mem.fold(wall, 0.0, POSE, POSE)
  assert _judge(mem, KNEE_S - 1.0, walk=0.6) is None
  assert _judge(mem, KNEE_S + 1.0, walk=0.6) == pytest.approx(0.6, abs=CELL)
  for first in (None, wall):
    mem = FloorMemory()
    if first is not None:
      mem.fold(first, 0.0, POSE, POSE)
    mem.fold(counter, 10.0, POSE, POSE)
    mid = _cell_centres(mem.keys)
    face = mem.met & (np.abs(mid[:, 0] - 0.6) < 1e-9)
    way = face & (np.abs(mid[:, 1]) <= 0.2)
    assert way.sum() > 10 and mem.low[way].all() and not mem.low[face & (np.abs(mid[:, 1]) > 0.8)].any(), (
      first is None)
    assert _judge(mem, 10.0 + KNEE_S + 140.0, walk=0.6) is None, first is None
    assert _judge(mem, 10.0 + FLOOR_FREE_S + 1.0, walk=0.6) is not None, first is None


def test_a_restore_keeps_which_met_cells_were_known_low_and_an_old_save_none():
  """A save carries which met cells were known low (`floorLow`): restored, it
  judges alike a minute on and five; a save without the flag restores no
  met cell known low (`KNEE_S`)."""
  low, other = [(0.4, 0.1)], [(0.4, -0.1)]
  mem = _mem((DISC, False, 0.0), (low, True, 0.0), (other, True, 0.0, False))
  state, arrays = mem.kept_state()
  assert arrays["floorLow"].sum() == 1
  got = FloorMemory()
  got.restore_kept(state, arrays)
  old = FloorMemory()
  old.restore_kept(state, {k: v for k, v in arrays.items() if k != "floorLow"})
  assert np.array_equal(got.low, mem.low) and not old.low.any() and old.met.sum() == 2
  for t in (KNEE_S - 1.0, KNEE_S + 140.0):
    assert np.array_equal(got.met_points(t, POSE), mem.met_points(t, POSE)), t
    assert (_judge(got, t, walk=0.3, way=(0.0, 1.0)) == _judge(mem, t, walk=0.3, way=(0.0, 1.0))), t
  assert len(old.met_points(KNEE_S - 1.0, POSE)) == 2 and not len(old.met_points(KNEE_S + 1.0, POSE))


def test_the_ways_own_cells_are_the_looks_and_a_thing_met_ends_it_within_its_band():
  """The way's own cells are `unseen_along`'s corridor: one inside left
  unseen refuses there, a row just outside it is none of them (the walk
  keeps its distance from it); a thing met ends the way only within its band
  (its half and a cell)."""
  free = _corridor_cells()
  assert _judge(_memory(free=free), 1.0) is None
  ys = np.unique(np.rint(free[:, 1] / CELL)) * CELL
  outside = [(s, y) for s in np.arange(0.0, REACH, CELL) for y in (ys.min() - CELL, ys.max() + CELL)]
  assert _judge(_mem((_without(DISC, outside), False, 0.0)), 1.0) is None
  hole = free[~((np.abs(free[:, 0] - 0.45) < 1e-9) & (free[:, 1] == free[:, 1].max()))]
  assert _judge(_memory(free=hole), 1.0) == pytest.approx(0.45, abs=1e-9)
  # ...a thing met at the band's edge ends it, one past it does not
  short = free[free[:, 0] < 0.54]
  edge = STEP_SEEN_HALF_M + CELL - 0.005
  assert _judge(_memory(free=short, met=[(0.5, edge)]), 1.0) is None
  assert _judge(_memory(free=short, met=[(0.5, edge + 0.01)]), 1.0) == pytest.approx(0.55, abs=1e-9)


#: Every floor cell within `FLOOR_KEEP_M` of the pelvis, and a chair's foot 0.15 m
#: beside a 0.3 m step's way along +x, out of the way's own band.
DISC = _DISC * CELL
CHAIR = np.array([(x, y) for x in (0.275, 0.3, 0.325) for y in (0.15, 0.175)])
#: ...and that step's walk, where it would stop.
STEP3 = 0.3 + STEP_V * STEP_STOP_S


def _without(points, gone):
  return points[~np.isin(_cell_keys(points), _cell_keys(np.asarray(gone).reshape(-1, 2)))]


def test_a_remembered_walk_comes_no_nearer_to_floor_its_memory_does_not_vouch_for():
  """BESIDE ITS WAY'S OWN CELLS, A REMEMBERED WALK BRINGS ITS PELVIS NO
  NEARER THAN IT STANDS -- BY MORE THAN `STEP_NEARER_M` -- TO A CELL WITHIN
  `STEP_LOW_M` OF ITS WAY THE MEMORY DOES NOT VOUCH FOR (`_Room`'s rule over
  it): a chair beside the way met past `FLOOR_FREE_S` refuses, never seen
  or seen free past it too; met within it -- 200 s on as well, past the
  knees' `KNEE_S` -- it is `_Room`'s and the walk goes, and seen free since
  it goes. One past where the walk would stop is no part of it, nor one
  beside where it starts in place of one ahead."""
  assert (STEP_LOW_M, STEP_NEARER_M) == (0.20, 0.02)
  t = FLOOR_FREE_S + 1.0
  # ...the pelvis 0.31 m off at the start, 0.15 abreast: refused once 0.2 off
  assert _judge(_mem((DISC, False, 100.0), (CHAIR, True, 0.0)), t, walk=STEP3) == pytest.approx(0.15)
  for t_in in (KNEE_S - 1.0, KNEE_S + 140.0, FLOOR_FREE_S - 1.0):
    assert _judge(_mem((DISC, False, 100.0), (CHAIR, True, 0.0)), t_in, walk=STEP3) is None, t_in
  assert _judge(_mem((DISC, False, 100.0), (CHAIR, True, 0.0), (CHAIR, False, 110.0)), t,
                walk=STEP3) is None
  assert _judge(_mem((_without(DISC, CHAIR), False, 0.0)), 1.0, walk=STEP3) == pytest.approx(0.15)
  assert _judge(_mem((DISC, False, 100.0), (CHAIR, False, 0.0)), FLOOR_FREE_S + 1.0,
                walk=STEP3) == pytest.approx(0.15)
  # ...past the walk's end, and the walk asked on past it
  far = CHAIR + (0.3, 0.0)
  assert _judge(_mem((DISC, False, 100.0), (far, True, 0.0)), t, walk=STEP3) is None
  assert _judge(_mem((DISC, False, 100.0), (far, True, 0.0)), t, walk=STEP3 + 0.3) is not None
  # ...a thing abreast of the start, 0.12 off, stands in for no chair ahead
  beside = [(0.0, -0.125)]
  assert _judge(_mem((DISC, False, 100.0), (CHAIR, True, 0.0), (beside, True, 0.0)), t,
                walk=STEP3) == pytest.approx(0.15)


def test_a_thing_met_across_the_way_hides_nothing_a_remembered_walk_asks():
  """A box's face met within `FLOOR_FREE_S` across the way ends it (its walk
  is `_Room`'s, its pelvis kept `STEP_LOW_M` off): the floor hidden behind
  the face, never seen, is asked by nobody; once the face no longer counts
  the way is refused at it."""
  box = DISC[(DISC[:, 0] >= 0.44) & (DISC[:, 0] <= 0.8) & (np.abs(DISC[:, 1]) <= 0.3)]
  face = DISC[(np.abs(DISC[:, 0] - 0.4) < 1e-9) & (np.abs(DISC[:, 1]) <= 0.3)]
  # ...the cell behind its face seen past it (the reading's tolerance), the
  # rest of the box never
  mem = _mem((_without(DISC, box), False, 100.0), (face, True, 0.0))
  assert _judge(mem, KNEE_S + 140.0, walk=STEP3) is None
  assert _judge(mem, FLOOR_FREE_S + 1.0, walk=STEP3) == pytest.approx(0.4, abs=1e-9)


def test_a_remembered_walk_along_a_counter_keeps_its_distance_and_goes():
  """A counter's face 0.175 m beside the way, met past `FLOOR_FREE_S` (from
  up close its D435 sees the top alone): a walk along it goes, and one
  slanting toward it 1.5 deg still goes (it comes under `STEP_NEARER_M`
  nearer); one slanting 4.7 deg comes 3 cm nearer and is refused."""
  counter = DISC[DISC[:, 1] >= 0.17]
  mem = _mem((DISC, False, 100.0), (counter, True, 0.0))
  t = FLOOR_FREE_S + 1.0
  assert _judge(mem, t, walk=STEP3) is None
  assert _judge(mem, t, way=(math.cos(math.radians(1.5)), math.sin(math.radians(1.5))),
                walk=STEP3) is None
  assert _judge(mem, t, way=(math.cos(math.radians(4.7)), math.sin(math.radians(4.7))),
                walk=STEP3) is not None


def test_inside_the_cone_no_memory_is_asked_and_past_it_the_body_asks_the_rule(bare):
  """Wired into the body: past `STEP_VIEW_RAD` its walk is judged by the
  memory with the chair beside it -- refused -- and seen free since it goes;
  inside the cone the memory is never asked, the chair or not."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  mi = b.mission
  x, y, yaw = (float(v) for v in mi.pose)
  c, s = math.cos(yaw), math.sin(yaw)
  # ...a chair's foot 0.15 m behind a sidestep's way to the left, as its
  # belief lays the floor now, met `FLOOR_FREE_S` and a second ago, the
  # floor seen 100 s ago
  chair = np.array([(-dy, dx) for dx, dy in CHAIR])
  chair = np.stack([x + c * chair[:, 0] - s * chair[:, 1], y + s * chair[:, 0] + c * chair[:, 1]], axis=1)
  then = float(b._d.time) - FLOOR_FREE_S - 1.0
  try:
    for met, refused in ((chair, True), (np.zeros((0, 2)), False)):
      mi.seen_floor = _mem((DISC + (x, y), False, float(b._d.time) - 100.0), (met, True, then))
      mi.seen_floor.seen = mi.odo.corrected.copy()
      assert b._past_look([(0.0, 0.3)], 0.0) is refused
      assert not b._past_look([(0.3, 0.0)], 0.0)
  finally:
    mi.seen_floor.forget()


def test_each_cells_newest_frame_decides():
  """A wall seen across the way and then, in a newer frame, floor seen free
  there: free counts (seven minutes); floor seen free and then a thing met
  there: the thing counts (as long, met at the knees alone; a wall a minute),
  and once it no longer does the way is refused -- the older free sighting
  never stands in for it."""
  wall, bare, counter = _picture(wall_x=0.6), _picture(), _counter_picture(0.6, 0.5)
  mem = FloorMemory()
  mem.fold(wall, 0.0, POSE, POSE)
  assert mem.met.any(), "premise: the wall's face is met"
  mem.fold(bare, 10.0, POSE, POSE)
  assert not mem.met.any(), "a face seen low and empty is free"
  assert _judge(mem, 100.0, walk=0.6) is None
  for thing, lasts in ((counter, FLOOR_FREE_S), (wall, KNEE_S)):
    mem = FloorMemory()
    mem.fold(bare, 0.0, POSE, POSE)
    assert _judge(mem, 100.0, walk=0.6) is None, "premise: the floor alone goes"
    mem.fold(thing, 10.0, POSE, POSE)
    assert _judge(mem, 50.0, walk=0.6) is None
    assert _judge(mem, 10.0 + lasts - 1.0, walk=0.6) is None, lasts
    assert _judge(mem, 10.0 + lasts + 1.0, walk=0.6) is not None, lasts


def test_a_met_word_goes_only_where_a_frame_saw_its_cell_at_the_knees():
  """FROM UP CLOSE ITS D435 SEES ONLY A COUNTER'S TOP (0.9 m, a height no
  step keeps off): a cell that holds a met word is written free only where a
  ray met or passed its column from `LOW_MIN_Z` to `KNEE_Z`, so the face met
  walking in stays met at its own age, counting or expired -- past
  `FLOOR_FREE_S` a step into the counter is refused at its face, never let
  go over it. Inside it the face ends the way, as before."""
  far, near = _counter_picture(0.65, 0.9, half=0.3), _counter_picture(0.25, 0.9, half=0.3)
  at = (0.4, 0.0, 0.0)
  for t_near in (10.0, FLOOR_FREE_S + 5.0):
    mem = FloorMemory()
    mem.fold(far, 0.0, POSE, POSE)
    face = mem.keys[mem.met & (np.abs(_cell_centres(mem.keys)[:, 0] - 0.65) < 1e-9)]
    assert len(face) > 10, "premise: the face is met walking in"
    # ...0.4 m on, its face 0.25 m off the pelvis, seen over its top alone
    xy = _cell_centres(face) - at[:2]
    assert seen_columns(near, xy).all() and not seen_columns(near, xy, top=KNEE_Z).any(), "premise"
    mem.fold(near, t_near, at, POSE)
    word = {int(k): (float(t), bool(m)) for k, t, m in zip(mem.keys, mem.t, mem.met)}
    assert all(word.get(int(k)) == (0.0, True) for k in face), ("the face's word stays, at its age", t_near)
    if t_near < FLOOR_FREE_S:
      assert _judge(mem, FLOOR_FREE_S - 1.0, pose=at) is None
    assert _judge(mem, FLOOR_FREE_S + 6.0, pose=at) == pytest.approx(0.25, abs=CELL)


def test_floor_nobody_met_seen_only_from_above_is_written_free():
  """STANDING, ITS D435 SEES NO FLOOR WITHIN 0.34 M OF ITS PELVIS AT THE
  KNEES (the field's refusals, a patch beside its feet it never saw low): a
  cell that holds no met word is written free where a ray met or passed its
  column at any height, as the look reads a way, and a walk over it goes."""
  bare = _picture()
  patch = np.array([(x, y) for x in np.arange(0.2, 0.3001, CELL) for y in np.arange(-0.05, 0.0501, CELL)])
  assert seen_columns(bare, patch).all() and not seen_columns(bare, patch, top=KNEE_Z).any(), "premise"
  pk = set(int(k) for k in _cell_keys(patch))
  mem = _mem((DISC[np.array([int(k) not in pk for k in _cell_keys(DISC)])], False, 0.0))
  assert _judge(mem, 1.0) == pytest.approx(0.2, abs=CELL), "premise: the patch never seen is refused"
  mem.fold(bare, 1.0, POSE, POSE)
  word = {int(k): (float(t), bool(m)) for k, t, m in zip(mem.keys, mem.t, mem.met)}
  assert all(word.get(k) == (1.0, False) for k in pk)
  assert _judge(mem, 2.0) is None


def _held_within(mem, at) -> bool:
  """Whether every cell `mem` holds, met or free, lies within its reach of
  the pelvis at `at`, `FLOOR_KEEP_M`."""
  return bool((np.hypot(*(_cell_centres(mem.keys) - at).T) <= FLOOR_KEEP_M).all())


def test_a_fold_writes_the_floor_it_saw_out_to_its_reach_and_none_past():
  """A FRAME'S FLOOR IS WRITTEN AS FAR AS THE MEMORY KEEPS IT (`FLOOR_KEEP_M`;
  log entry 325: written within `KNEE_M` alone, the shelf's carry asked floor
  its D435 saw only 1.50-1.55 m off): a bare frame's cells 1.6-1.9 m from
  the pelvis that a ray met or passed are written free; none it saw 2.1 m
  off is."""
  bare = _picture()
  ij = np.array([(i, j) for i in range(-95, 96) for j in range(-95, 96)])
  q = ij * CELL
  r = np.hypot(*q.T)
  seen = seen_columns(bare, q)
  mem = FloorMemory()
  mem.fold(bare, 0.0, POSE, POSE)
  word = {int(k): bool(m) for k, m in zip(mem.keys, mem.met)}
  ring, far = seen & (r >= 1.6) & (r <= 1.9), seen & (np.abs(r - 2.1) <= CELL)
  assert ring.sum() > 500 and far.sum() > 50, "premise: floor seen 1.6-1.9 m and 2.1 m off"
  assert all(word.get(int(k)) is False for k in _cell_keys(q[ring]))
  assert not any(int(k) in word for k in _cell_keys(q[far]))


#: The lowest heights of a column a fold asks past `KNEE_M`, floor in view.
RING_TOP = LOW_MIN_Z + (FLOOR_RING_LOW - 1) * CELL


def _words(pic) -> dict[int, bool]:
  mem = FloorMemory()
  mem.fold(pic, 0.0, POSE, POSE)
  return {int(k): bool(m) for k, m in zip(mem.keys, mem.met)}


def test_past_the_knees_floor_a_low_box_hides_is_not_written_though_a_ray_passed_higher():
  """PAST `KNEE_M` A FRAME WRITES A CELL FREE ONLY WHERE A RAY MET OR PASSED
  ITS COLUMN AT ITS `FLOOR_RING_LOW` LOWEST HEIGHTS IN VIEW (log entry 327:
  asked at every height, the columns hidden behind the shop's shelf cost the
  fold most of its time): behind a box 0.5 m high across the way, floor 1.5-2.0
  m off that it hides, seen only higher, is not written; the same floor
  1.3-1.5 m off is written free, as before."""
  pic = _counter_picture(1.2, 0.5, deep=0.05)
  ij = np.array([(i, j) for i in range(-82, 83) for j in range(-82, 83)])
  q = ij * CELL
  r = np.hypot(*q.T)
  hidden = seen_columns(pic, q) & ~seen_columns(pic, q, top=RING_TOP)
  ring, near = hidden & (r > KNEE_M) & (r <= FLOOR_KEEP_M), hidden & (r > 1.3) & (r <= KNEE_M)
  assert ring.sum() > 100 and near.sum() > 50, "premise: floor behind the box seen only higher"
  word = _words(pic)
  assert not any(int(k) in word for k in _cell_keys(q[ring]))
  assert all(word.get(int(k)) is False for k in _cell_keys(q[near]))


def test_past_the_knees_a_cell_is_written_by_its_three_lowest_heights_in_view():
  """...THE LOWEST THREE, NOT THE LOWEST ONE: on a bare floor, a cell 1.75 m
  off whose lowest height's pixel reads nothing is written free by the next
  two; one whose three lowest heights' pixels read nothing is not, though a
  ray passed it higher; within `KNEE_M` such a cell is written free."""
  bare = _picture()
  zs = np.arange(LOW_MIN_Z, EYE[2], CELL)
  cells = ((1.75, -0.3, 1), (1.75, 0.3, FLOOR_RING_LOW), (1.4, 0.3, FLOOR_RING_LOW))
  drop = np.zeros(SIZE, dtype=bool)
  for x, y, n in cells:
    p = np.rint(bare.project(np.column_stack([np.full(len(zs), x), np.full(len(zs), y), zs]))).astype(int)
    drop[p[:n, 0], p[:n, 1]] = True
  pic = _picture(drop=drop)
  xy = np.array([c[:2] for c in cells])
  assert list(seen_columns(pic, xy, top=LOW_MIN_Z)) == [False] * 3, "premise: the lowest reads nothing"
  assert list(seen_columns(pic, xy, top=RING_TOP)) == [True, False, False], "premise"
  assert seen_columns(pic, xy).all(), "premise: each passed higher"
  word = _words(pic)
  assert [word.get(int(k)) for k in _cell_keys(xy)] == [False, None, False]


def _word(mem, key):
  """The word `mem` holds on cell `key`: (its time, met), or None."""
  i = np.flatnonzero(mem.keys == key)
  return (float(mem.t[i[0]]), bool(mem.met[i[0]])) if len(i) else None


def test_past_the_knees_a_low_point_is_met_only_above_its_told_noise():
  """PAST `KNEE_M` A POINT AT ITS KNEES IS MET ONLY FROM `wall_floor` UP, BY
  THE PICTURE'S TOLD NOISE (log entry 329's RC2: at the datasheet's 0.01 a
  floor point's height there errs by 3 cm): told 0.01, a point 1.8 m off
  reading 0.10 m high lays no met word, and its cell loses a free word it
  held (log entry 334's RC4: it vouches for nothing until a later frame
  writes it), keeps a met word at its own age, and gains nothing, though
  the frame's rays passed it low; one 0.30 m high lays one. At the part's figure the 0.10 m point
  lays one, as it does within `KNEE_M` at both."""
  bare = _picture()
  sheet = dataclasses.replace(bare, noise_k=SHEET_K)
  far, near = np.array([1.8, 0.0]), np.array([1.2, 0.0])
  assert seen_columns(bare, np.array([far]), top=RING_TOP).all(), "premise: its column passed low"
  floor = wall_floor(np.array([(*far, 0.1)]), EYE, -_turn()[:, 2], SHEET_K)[0]
  assert 0.10 < floor < 0.30, ("premise: 0.10 m under the told noise's floor there", floor)

  def fold(pic, xy, z, held=None):
    mem = FloorMemory() if held is None else _mem((np.array([xy]), held, 0.0))
    mem.fold(dataclasses.replace(pic, points=np.vstack([pic.points, (*xy, z)])), 2.0, POSE, POSE)
    return _word(mem, _cell_keys(np.array([xy]))[0]), bool(np.isclose(mem.pts, xy).all(axis=1).any())

  assert fold(sheet, far, 0.10) == (None, False)
  assert fold(sheet, far, 0.10, held=False) == (None, False)
  assert fold(sheet, far, 0.10, held=True)[0] == (0.0, True)
  assert fold(sheet, far, 0.30) == ((2.0, True), True)
  assert fold(bare, far, 0.10) == ((2.0, True), True)
  for pic in (bare, sheet):
    assert fold(pic, near, 0.10) == ((2.0, True), True)


def test_past_the_knees_a_thing_met_is_never_written_free():
  """PAST `KNEE_M` A FRAME WRITES NO FREE WORD OVER A MET ONE (log entry
  329's RC3: a pixel there is 2.8-3.7 cm wide at the thing, so a 3 cm leg
  falls between two): a leg met from 1.2 m, then a bare frame from 1.8 m
  whose rays pass its column low -- its cell stays met at its first time, so
  past `KNEE_S` it does not count and a way over it is refused; the same
  frame from 1.2 m writes it free, as before, and the way goes."""
  leg = np.array([(1.2, 0.0)])
  strip = np.array([(x, y) for x in np.arange(0.5, 1.9, CELL) for y in np.arange(-0.3, 0.301, CELL)])
  bare, t = _picture(), KNEE_S + 5.0
  for back, word in ((-0.6, (0.0, True)), (0.0, (1.0, False))):
    mem = _mem((strip, False, 0.0))
    mem.fold(_points([(1.2, 0.0, 0.3)]), 0.0, POSE, POSE)
    assert _word(mem, _cell_keys(leg)[0]) == (0.0, True), "premise: the leg met from 1.2 m"
    assert seen_columns(bare, leg - (back, 0.0), top=KNEE_Z).all(), "premise: its column passed low"
    mem.fold(bare, 1.0, (back, 0.0, 0.0), POSE)
    assert _word(mem, _cell_keys(leg)[0]) == word, back
    assert bool(mem.counts(leg, t, POSE)[0]) is (back == 0.0), back
    judged = _judge(mem, t, walk=0.1, pose=(0.95, 0.0, 0.0))
    assert (judged is None) is (back == 0.0), (back, judged)


def test_the_memory_holds_floor_within_reach_and_a_jump_forgets_it():
  """A fold writes the cells within `FLOOR_KEEP_M` of the pelvis and keeps
  those within it, met or free; a jump of its belief past `KNEE_JUMP_M` or
  `KNEE_JUMP_RAD` forgets them all, a smaller one nothing."""
  mem = FloorMemory()
  mem.fold(_picture(wall_x=1.2), 0.0, POSE, POSE)
  assert len(mem.keys) and mem.met.any(), "premise: floor and a wall's face"
  assert _held_within(mem, (0.0, 0.0)), "written within its reach"
  mem.fold(_picture(), 1.0, (1.0, 0.0, 0.0), POSE)
  assert _held_within(mem, (1.0, 0.0))
  assert (mem.t[np.hypot(*_cell_centres(mem.keys).T) < 0.3] == 0.0).any(), "premise: old floor kept"
  mem.fold(_picture(), 2.0, (4.0, 0.0, 0.0), POSE)
  assert _held_within(mem, (4.0, 0.0))
  assert len(mem.keys) and not (mem.t == 0.0).any(), "walked off, the floor it saw first is gone"
  for jump, gone in (((0.9 * KNEE_JUMP_M, 0.0, 0.0), False), ((1.1 * KNEE_JUMP_M, 0.0, 0.0), True),
                     ((0.0, 0.0, 1.1 * KNEE_JUMP_RAD), True)):
    mem = FloorMemory()
    mem.fold(_picture(), 0.0, POSE, POSE)
    n = len(mem.keys)
    mem.counts(np.zeros((1, 2)), 1.0, jump)
    assert len(mem.keys) == (0 if gone else n), jump


def _blind() -> DepthPicture:
  """A frame that read nothing: its fold writes no cell and drops what lies
  past reach."""
  return _picture(drop=np.ones(SIZE, dtype=bool))


def _walk(mem, x_from: float, x_to: float, t: float, stride: float = 0.05) -> None:
  """Its pelvis walked along x from `x_from` to `x_to` in strides, a blind
  frame folded at each (the memory's reach judged as it goes)."""
  n = max(1, int(math.ceil(abs(x_to - x_from) / stride - 1e-9)))
  for k in range(1, n + 1):
    mem.fold(_blind(), t, (x_from + (x_to - x_from) * k / n, 0.0, 0.0), POSE)


def test_floor_seen_free_is_kept_out_to_its_reach_and_a_thing_met_as_far():
  """WORKING ALONG A COUNTER THE ROBOT STANDS 1.5 M FROM THE FLOOR AT ITS
  FAR END IT SAW FREE WALKING IN (`FLOOR_KEEP_M`): a cell seen free is kept
  while the pelvis stays within `FLOOR_KEEP_M` of it -- walked 1.9 m off and
  back, the way over it still goes -- and dropped past that, the way refused
  at the first such cell; a cell met is kept as far, its points with it, and
  past that dropped with them, its way refused there afresh -- never stepped
  through on an older word. Each walked off in short strides and in one."""
  assert (KNEE_M, FLOOR_KEEP_M) == (1.5, 2.0)
  free = _corridor_cells()
  for far, stride in ((1.9, 0.05), (1.9, 3.0), (2.05, 0.05), (2.05, 3.0)):
    mem = _memory(free=free)
    _walk(mem, 0.0, 0.0, 0.5)
    mid = _cell_centres(_cell_keys(free))
    far_mid = mid[np.argmax(mid[:, 0] * 10.0 + np.abs(mid[:, 1]))]
    off = far_mid[0] - math.sqrt(far ** 2 - far_mid[1] ** 2)
    r = np.hypot(mid[:, 0] - off, mid[:, 1])
    assert r.max() == pytest.approx(far, abs=1e-6) and (r > KNEE_M).sum() > 20, "premise"
    _walk(mem, 0.0, off, 1.0, stride)
    assert _held_within(mem, (off, 0.0))
    _walk(mem, off, 0.0, 2.0)
    if far < FLOOR_KEEP_M:
      assert len(mem.keys) == len(free)
      assert _judge(mem, 3.0) is None
    else:
      gone = r > FLOOR_KEEP_M
      assert len(mem.keys) == len(free) - gone.sum()
      assert _judge(mem, 3.0) == pytest.approx(free[gone, 0].min(), abs=1e-9)
  # ...a wall met across the way, its points two cells deep, ends it short of
  # them while it is within reach, 1.9 m off and back; walked past that, the
  # floor there is unknown
  wall = free[(free[:, 0] > 0.39) & (free[:, 0] < 0.43)]
  floor = free[free[:, 0] < 0.39]
  wall_mid = _cell_centres(np.unique(_cell_keys(wall)))
  for far, stride in ((1.9, 0.05), (1.9, 3.0), (2.05, 0.05), (2.05, 3.0)):
    off = 0.425 - math.sqrt(far ** 2 - np.abs(wall_mid[:, 1]).max() ** 2)
    assert np.hypot(wall_mid[:, 0] - off, wall_mid[:, 1]).min() > KNEE_M, "premise: all past the knees' reach"
    mem = _memory(free=floor, met=wall)
    _walk(mem, 0.0, 0.0, 0.5)
    _walk(mem, 0.0, off, 1.0, stride)
    assert _held_within(mem, (off, 0.0))
    kept = far < FLOOR_KEEP_M
    assert len(mem.met_points(1.0, POSE)) == (len(wall) if kept else 0)
    assert mem.met.sum() == (len(wall_mid) if kept else 0)
    _walk(mem, off, 0.0, 2.0)
    r = np.hypot(*(_cell_centres(_cell_keys(floor)) - (off, 0.0)).T)
    assert len(mem.keys) == (r <= FLOOR_KEEP_M).sum() + (len(wall_mid) if kept else 0)
    assert _judge(mem, 3.0) == (None if kept else pytest.approx(min(0.4, floor[r > FLOOR_KEEP_M, 0].min(initial=9.0)),
                                                                  abs=1e-9)), (far, stride)


def test_the_ring_holds_every_cell_within_reach_in_its_own_place():
  """THE RING (`_RING`) SPANS MORE THAN THE CELLS WITHIN `FLOOR_KEEP_M` OF
  ANY PELVIS: no two share a place, so a memory holds the whole disc round
  it, restored or written -- floor kept 1.95 m behind is still there after
  a frame written 2.0 m ahead of it on the far side."""
  for centre in ((0.0, 0.0), (0.012, -0.0117), (5.31, -2.77)):
    c = np.array(centre)
    ij = np.rint(c / CELL) + np.array([(i, j) for i in range(-82, 83) for j in range(-82, 83)])
    disc = ij[np.hypot(*(ij * CELL - c).T) <= FLOOR_KEEP_M] * CELL
    keys = _cell_keys(disc)
    assert len(np.unique(_ring_at(keys))) == len(keys), centre
    mem = _mem((disc, False, 0.0))
    assert len(mem.keys) == len(keys), centre
    mem.fold(_blind(), 1.0, (*centre, 0.0), POSE)
    assert np.array_equal(mem.keys, np.sort(keys)), centre
  mem = FloorMemory()
  mem.fold(_picture(), 0.0, POSE, POSE)
  _walk(mem, 0.0, -0.45, 1.0)
  ahead = mem.keys
  assert np.hypot(*(_cell_centres(ahead) - (-0.45, 0.0)).T).max() > 1.9, "premise: floor kept 1.95 m off"
  mem.fold(_picture(), 2.0, (-0.45, 0.0, math.pi), POSE)
  assert _cell_centres(mem.keys)[:, 0].min() < -2.4, "premise: floor written 2.0 m behind it"
  assert np.isin(ahead, mem.keys).all()
  assert (mem.t[np.isin(mem.keys, ahead)] == 0.0).all()


def test_a_restore_keeps_the_free_floor_out_to_its_reach_and_judges_alike():
  """A restart keeps what the save holds -- floor seen free and met out to
  `FLOOR_KEEP_M` -- and the restored memory drops, keeps and judges as the
  one that walked on."""
  mem = FloorMemory()
  mem.fold(_picture(), 0.0, POSE, POSE)
  mem.fold(_picture(wall_x=0.6), 1.0, POSE, POSE)
  _walk(mem, 0.0, -0.45, 2.0)
  r = np.hypot(*(_cell_centres(mem.keys) - (-0.45, 0.0)).T)
  assert (r[~mem.met] > KNEE_M).sum() > 50 and mem.met.any(), "premise: free floor past the knees' reach"
  state, arrays = mem.kept_state()
  got = FloorMemory()
  got.restore_kept(state, arrays)
  met_far = False
  for x in (-0.45, -0.6, -0.8, -1.0, -1.2, -1.45):
    for m in (mem, got):
      m.fold(_blind(), 3.0, (x, 0.0, 0.0), POSE)
    for k in ("keys", "t", "met", "low", "pts"):
      assert np.array_equal(getattr(got, k), getattr(mem, k)), (x, k)
    met_far |= bool((np.hypot(*(_cell_centres(mem.keys[mem.met]) - (x, 0.0)).T) > KNEE_M).any())
    # ...at once, and with the wall's met word 199 s old (never known low:
    # no longer counting, `KNEE_S`)
    for deg, tj in ((d, tj) for d in (0.0, 30.0, 90.0, 180.0, -90.0) for tj in (4.0, 200.0)):
      way = (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
      assert (_judge(got, tj, way=way, walk=1.0, pose=(x, 0.0, 0.0))
              == _judge(mem, tj, way=way, walk=1.0, pose=(x, 0.0, 0.0))), (x, deg, tj)
    assert np.array_equal(got.met_points(200.0, POSE), mem.met_points(200.0, POSE)), x
  assert met_far, "premise: the wall held met past the knees' reach"
  assert not mem.met.any() and len(mem.keys), "premise: the wall dropped past its reach, floor kept"


def test_a_counters_face_met_stays_met_walked_off_past_the_knees_and_back():
  """A MET WORD DROPPED SOONER THAN FREE FLOOR LET A COUNTER'S FACE BE
  WRITTEN FREE (#837's review): met low walking in, walked more than
  `KNEE_M` off along the counter and back -- in strides and in one -- and
  seen from over its top up close, its cells still hold their met word at its
  age, its points with it: a remembered walk toward it is cut short of it
  while it counts (`FLOOR_FREE_S`), and refused at it after."""
  far, near = _counter_picture(0.65, 0.9, half=0.3), _counter_picture(0.25, 0.9, half=0.3)
  at = (0.4, 0.0, 0.0)
  for off, stride, t_near in ((o, st, tn) for o in (0.65 - 1.75, 0.65 - 1.95) for st in (0.05, 3.0)
                              for tn in (10.0, FLOOR_FREE_S + 5.0)):
    mem = FloorMemory()
    mem.fold(far, 0.0, POSE, POSE)
    face = mem.keys[mem.met & (np.abs(_cell_centres(mem.keys)[:, 0] - 0.65) < 1e-9)]
    assert len(face) > 10, "premise: the face is met walking in"
    r = np.hypot(*(_cell_centres(face) - (off, 0.0)).T)
    assert (r > KNEE_M).all() and (r < FLOOR_KEEP_M).all(), "premise: walked off past the knees' reach"
    n = len(mem.met_points(1.0, POSE))
    _walk(mem, 0.0, off, 1.0, stride)
    _walk(mem, off, at[0], 2.0, stride)
    xy = _cell_centres(face) - at[:2]
    assert seen_columns(near, xy).all() and not seen_columns(near, xy, top=KNEE_Z).any(), "premise"
    mem.fold(near, t_near, at, POSE)
    word = {int(k): (float(t), bool(m)) for k, t, m in zip(mem.keys, mem.t, mem.met)}
    assert all(word.get(int(k)) == (0.0, True) for k in face), (off, stride, t_near)
    pts = mem.met_points(FLOOR_FREE_S - 1.0, POSE)
    assert (np.abs(pts[:, 0] - 0.65) < 0.02).sum() == n, (off, stride, t_near)
    assert _judge(mem, FLOOR_FREE_S + 6.0, pose=at) == pytest.approx(0.25, abs=CELL), (off, stride, t_near)


def _points(xyz) -> DepthPicture:
  """A frame whose pixels read nothing but whose points are `xyz` (k x 3, its
  level frame from the pelvis): its fold writes no free cell."""
  return dataclasses.replace(_blind(), points=np.array(xyz, dtype=float).reshape(-1, 3))


def test_a_thing_met_out_to_its_reach_is_written_met_and_ends_a_remembered_walk():
  """A POINT AT A HEIGHT A STEP KEEPS OFF, MET UP TO `FLOOR_KEEP_M` FROM THE
  PELVIS, IS WRITTEN MET, AS ONE NEARER IS (log entry 325; it once dropped a
  cell held free past `KNEE_M`, #837's review): 1.8 m off at its knees' or
  its head's height, its cell is met in place of the free word, its point
  kept, and a remembered walk along that way ends short of it -- the floor
  past it, never seen, is not asked; a cell met there takes the newer word;
  one not held is written met; a point at a height no step keeps off
  changes nothing, nor one further than `FLOOR_KEEP_M`."""
  strip = np.array([(x, y) for x in np.arange(-0.45, 1.4251, CELL) for y in np.arange(-0.25, 0.2501, CELL)])
  cell = _cell_keys(np.array([(1.4, 0.0)]))
  back = (-0.4, 0.0, 0.0)

  def state(m):
    return [getattr(m, k).copy() for k in ("keys", "t", "met", "pts")]

  def word(m, k):
    i = np.flatnonzero(m.keys == k)
    return (float(m.t[i[0]]), bool(m.met[i[0]])) if len(i) else None

  for z, met in ((0.3, True), (1.2, True), (0.9, False), (0.05, False)):
    mem = _mem((strip, False, 0.0))
    _walk(mem, 0.0, back[0], 1.0)
    assert mem.counts(np.array([(1.4, 0.0)]), 2.0, POSE).all(), "premise: held free 1.8 m off"
    assert _judge(mem, 2.0, walk=1.7, pose=back) == pytest.approx(1.85, abs=1e-9), "premise: unseen past it"
    was = state(mem)
    mem.fold(_points([(1.8, 0.0, z)]), 2.0, back, POSE)
    if met:
      assert np.array_equal(mem.keys, was[0]) and word(mem, cell[0]) == (2.0, True), z
      assert np.allclose(mem.met_points(2.0, POSE), [(1.4, 0.0)]), z
      assert _judge(mem, 2.0, walk=1.7, pose=back) is None, z
    else:
      assert all(np.array_equal(a, b) for a, b in zip(state(mem), was)), z
  # ...a cell met there takes the newer word
  mem = _mem((strip, False, 0.0), (np.array([(1.4, 0.0)]), True, 0.0))
  _walk(mem, 0.0, back[0], 1.0)
  assert word(mem, cell[0]) == (0.0, True), "premise: the met cell held 1.8 m off"
  mem.fold(_points([(1.8, 0.0, 0.3)]), 2.0, back, POSE)
  assert word(mem, cell[0]) == (2.0, True)
  # ...a point in a cell not held is written met; one past `FLOOR_KEEP_M` touches nothing
  mem = _mem((strip, False, 0.0))
  _walk(mem, 0.0, back[0], 1.0)
  beside = _cell_keys(np.array([(1.4, 0.3)]))[0]
  assert word(mem, beside) is None, "premise"
  mem.fold(_points([(1.8, 0.3, 0.3)]), 2.0, back, POSE)
  assert word(mem, beside) == (2.0, True)
  mem = _mem((strip, False, 0.0))
  _walk(mem, 0.0, back[0], 1.0)
  was = state(mem)
  mem.fold(_points([(2.1, 0.0, 0.3)]), 2.0, back, POSE)
  assert all(np.array_equal(a, b) for a, b in zip(state(mem), was))


def test_the_shelfs_carry_goes_over_floor_seen_only_from_its_reach():
  """THE SHELF'S CARRY (log entry 325, C91's mechanism 1): a sidestep to the
  right whose way's far cells the D435 saw only from 1.50-1.55 m off --
  past `KNEE_M`, within `FLOOR_KEEP_M` -- goes over the floor one bare frame
  wrote: the floor that frame saw, cut at `KNEE_M`, refuses it; cut at
  1.55 m it goes."""
  bare = _picture()
  ij = np.array([(i, j) for i in range(-90, 91) for j in range(-90, 91)])
  floor = ij[np.hypot(*ij.T) * CELL <= FLOOR_KEEP_M] * CELL
  floor = floor[seen_columns(bare, floor)]
  r = np.hypot(*floor.T)
  at, way, walk = (1.29, 0.0, 0.0), (0.0, -1.0), STEP3
  assert _judge(_mem((floor[r <= KNEE_M], False, 0.0)), 1.0, way=way, walk=walk, pose=at) is not None, \
      "premise: its way's far cells past the knees"
  assert _judge(_mem((floor[r <= 1.55], False, 0.0)), 1.0, way=way, walk=walk, pose=at) is None, \
      "premise: seen within 1.55 m"
  mem = FloorMemory()
  mem.fold(bare, 0.0, POSE, POSE)
  assert _judge(mem, 1.0, way=way, walk=walk, pose=at) is None


def _plain(pic, q, top=None):
  """The step's reading asked plainly: every height of every column at once,
  up to `top` (the camera's where None), each point laid by the pinhole
  (`DepthPicture.project`)."""
  zs = np.arange(LOW_MIN_Z, (float(pic.eye[2]) if top is None else top) + 1e-9, CELL)
  rows, cols = pic.z.shape
  pts = np.stack([np.repeat(q[:, 0], len(zs)), np.repeat(q[:, 1], len(zs)), np.tile(zs, len(q))], axis=1)
  axial = -((pts - pic.eye) @ pic.turn)[:, 2]
  ahead = axial > 1e-6
  rc = np.full((len(pts), 2), -1, dtype=np.int64)
  rc[ahead] = np.rint(pic.project(pts[ahead])).astype(np.int64)
  inside = ahead & (rc[:, 0] >= 0) & (rc[:, 0] < rows) & (rc[:, 1] >= 0) & (rc[:, 1] < cols)
  read = np.full(len(pts), np.nan)
  read[inside] = pic.z[rc[inside, 0], rc[inside, 1]]
  with np.errstate(invalid="ignore"):
    met = read >= axial - STEP_SEEN_TOL_M - 3.0 * pic.noise_k * axial * axial
  return met.reshape(len(q), len(zs)).any(axis=1)


def test_a_frames_reading_is_the_looks_own_asked_a_few_heights_at_a_time():
  """`seen_columns` -- only a column between its picture's corners'
  bearings framed, only its heights inside the view asked, a few at a time
  -- reads every cell of a fold's disc and round it as the plain reading
  does, whichever way the camera turns: pitched as built, shallow, or so
  steep the picture holds the floor straight below -- up to the camera (the
  look's) and up to the knees (a fold's, `KNEE_Z`), and over a counter whose
  top alone it sees up close."""
  rng = np.random.default_rng(7)
  drop = rng.random((70, 120)) < 0.05
  q = np.concatenate((_DISC[::4] * CELL, rng.uniform(-1.7, 1.7, (1000, 2))))
  for base in (_picture(wall_x=0.6, drop=drop), _counter_picture(0.25, 0.9)):
    low = 0
    for pitch, yaw in ((40.0, 0.7), (40.0, 180.0), (15.0, -115.0), (80.0, 0.0)):
      pitch, yaw = math.radians(pitch), math.radians(yaw)
      cz, sz = math.cos(yaw), math.sin(yaw)
      turn = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ _turn(pitch)
      pic = DepthPicture(z=base.z, points=base.points, eye=np.array([0.05, -0.03, 1.25]), turn=turn,
                         focal=base.focal, near=base.near, reach=base.reach, noise_k=base.noise_k)
      for top in (None, KNEE_Z):
        fast = seen_columns(pic, q) if top is None else seen_columns(pic, q, top=top)
        plain = _plain(pic, q, top)
        assert (plain.any() or top is not None) and (~plain).any(), "premise: some seen, some not"
        assert np.array_equal(fast, plain), (pitch, yaw, top, int((fast != plain).sum()))
        low += int(plain.sum()) if top is not None else 0
    assert low > 100, "premise: some seen at the knees"
  # ...and as built over the counter up close: the cells under its top seen
  # at some height, none at the knees
  pic = _counter_picture(0.25, 0.9)
  under = np.array([(x, 0.0) for x in np.arange(0.3, 0.8, CELL)])
  assert seen_columns(pic, under).all() and not seen_columns(pic, under, top=KNEE_Z).any()


def _floor_body(scenery: str = "", **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, **{"noise": "switch", "sensors": "cameras", **kw})


@pytest.fixture(scope="module")
def bare():
  return _floor_body()


def test_a_fall_a_get_up_new_drivers_and_a_lost_grip_forget_the_floor():
  """What it saw of the floor goes where no leg counts how the body moved --
  new drivers (a start, a stand-up), a get-up's end, a fall -- and where a
  hand verb says its grip lost what it held (`lost_grip`)."""
  b = _floor_body()
  mi = b.mission
  for forget in (mi.fresh_drivers, mi._stood_up, b.lost_grip, mi._fell):
    b.start_at(0.0, 0.0, 0.0)
    b.run(b.hold_routine(0.3))
    assert len(mi.seen_floor.keys), "premise: it saw the floor"
    forget()
    assert not len(mi.seen_floor.keys), forget.__name__


def test_only_a_lost_grip_a_verb_did_not_ask_for_is_told():
  """A verb that ends with a hand empty that held as it began, or whose
  report says its grip let go or a hand dropped what it held, tells the body
  (`lost_grip`); `open_hand` and `withdraw` were asked to let go -- but only
  a hand that is out as they begin (`Body.working`, and that hand neither
  carried at its side nor left where its way home was held): carried at its
  side, what it lets go falls to the floor and is told, and so is another
  hand that lost its grip meanwhile. A verb whose hands held nothing tells
  nothing."""
  def verb(name, rep, empty=True):
    def run(life, args):
      if empty:
        life.body.grips["left"] = False
      return rep
      yield
    return steps.Verb(name, {}, run, "")

  def told(name, rep, held=True, empty=True, out=True, carried=False, stuck=False, hand="left"):
    body = _stub()
    body.grips["left"] = held
    body.working = out
    if carried:
      body.carried.add("left")
    if stuck:
      body.held_arms.add("left")
    life = _Life(body)
    gen = steps._verb_routine(life, verb(name, rep, empty), {"hand": hand})
    with pytest.raises(StopIteration):
      next(gen)
    return body.grips_lost
  assert told("reach", {"ok": True}) == 1
  assert steps.ASKED_LET_GO == ("open_hand", "withdraw")
  for let_go in ("open_hand", "withdraw"):
    assert told(let_go, {"ok": True}) == 0, let_go
    assert told(let_go, {"ok": True}, carried=True) == 1, let_go
    assert told(let_go, {"ok": True}, out=False) == 1, let_go
    assert told(let_go, {"ok": True}, stuck=True) == 1, let_go
    assert told(let_go, {"ok": True}, hand="right") == 1, let_go
  assert told("move_hand", {"ok": False, "why": "let go"}, empty=False) == 1
  assert told("step", {"ok": True, "dropped": ["left"]}, empty=False) == 1
  assert told("reach", {"ok": True}, held=False) == 0
  assert told("close_hand", {"ok": True}, empty=False) == 0


def test_a_grip_lost_between_verbs_is_told_before_the_next_verb_runs():
  """A hand that held as the last verb ended and is empty as the next
  begins -- what it held lost in a walk that is no verb -- tells the body
  (`lost_grip`) before that verb runs; one that still holds tells nothing."""
  body = _stub()
  life = _Life(body)
  body.grips["left"] = True
  seen = []

  def run(life, args):
    seen.append(life.body.grips_lost)
    return {"ok": True}
    yield

  def call():
    gen = steps._verb_routine(life, steps.Verb("wait", {}, run, ""), {})
    with pytest.raises(StopIteration):
      next(gen)
  call()
  call()
  assert seen == [0, 0]
  body.grips["left"] = False
  call()
  assert seen == [0, 0, 1]
  call()
  assert body.grips_lost == 1


def test_a_step_whose_lift_lost_its_grip_forgets_the_floor_before_its_walk_is_judged(
    bare, monkeypatch):
  """A hand that held as the step began and is empty once its legs are
  handed over -- the lift lost what it held -- forgets the floor before the
  walk past its look is judged by memory: refused, "unseenWalk". Still
  held, the same step goes."""
  b = bare
  mi = b.mission
  grip, told = {}, []
  monkeypatch.setattr(b, "gripped", lambda side: grip.get(side, False))
  forget = b.lost_grip
  monkeypatch.setattr(b, "lost_grip", lambda: told.append(1) or forget())
  lift = mi.to_walk_routine

  def lifted():
    yield from lift()
    grip["left"] = grip.get("left") and not grip.get("drops")
  monkeypatch.setattr(mi, "to_walk_routine", lifted)
  try:
    for drops, why in ((False, "stepped"), (True, "blocked")):
      b.start_at(0.0, 0.0, 0.0)
      b.run(b.hold_routine(0.3))
      grip.update(left=True, drops=drops)
      x, y, _ = (float(v) for v in mi.pose)
      mi.seen_floor = _mem((DISC + (x, y), False, float(b._d.time) - 1.0))
      mi.seen_floor.seen = mi.odo.corrected.copy()
      told.clear()
      rep = b.run(b.step_routine(0.0, 0.2, 0.0))
      assert rep["why"] == why and len(told) == drops, (drops, rep)
      if drops:
        assert rep["keptOff"]["by"] == "unseenWalk"
  finally:
    mi.seen_floor.forget()


def test_a_restore_keeps_the_floor_it_saw_and_judges_alike(bare):
  """The memory rides a save (`kept_state`): restored into another body it
  holds the same cells and judges every way alike."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.5))
  b.run(b.step_routine(0.0, 0.0, math.pi / 2))
  mi = b.mission
  assert len(mi.seen_floor.keys) and mi.seen_floor.met.sum() == 0
  state, arrays = b.kept_state()
  other = _floor_body()
  other.restore_kept(state, arrays)
  got = other.mission.seen_floor
  for k in ("keys", "t", "met", "low", "pts"):
    assert np.array_equal(getattr(got, k), getattr(mi.seen_floor, k)), k
  t = float(b._d.time)
  for deg in (0.0, 45.0, 90.0, 180.0, -90.0):
    way = (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
    assert (seen_before(got, (0.0, 0.0), *way, WALK, mi.pose, mi.odo.corrected, t)
            == seen_before(mi.seen_floor, (0.0, 0.0), *way, WALK, mi.pose, mi.odo.corrected, t))


def test_under_the_lidar_or_its_net_nothing_is_remembered():
  """Only a robot with no LIDAR keeps the floor: one on the LIDAR, or
  under an instrument's safety net, folds nothing."""
  for kw in ({"sensors": "lidar"}, {"net": True}):
    b = _floor_body(**kw)
    b.start_at(0.0, 0.0, 0.0)
    b.run(b.hold_routine(0.5))
    assert not len(b.mission.seen_floor.keys), kw


def test_past_what_a_look_sees_only_a_step_of_its_own_is_remembered(bare, monkeypatch):
  """Inside `STEP_VIEW_RAD` a step whose look is level never asks its memory;
  past it, a step the unplug asks (`remember` false) or one taken with its plug in is
  refused whatever the memory holds -- the unplug's step back is its own
  rule -- and any other goes where its memory holds it."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: asked.append(a) or None)
  near = 0.9 * STEP_VIEW_RAD
  ahead = [(0.3 * math.cos(near), 0.3 * math.sin(near))]
  assert not b._past_look(ahead, 0.0) and not b._past_look(ahead, 0.0, remember=False) and not asked
  monkeypatch.setattr(b, "charging", lambda: True)
  assert not b._past_look(ahead, 0.0) and not asked
  monkeypatch.setattr(b, "charging", lambda: False)
  assert b.run(b.step_routine(0.2, 0.0, 0.0))["why"] == "stepped" and not asked
  side = [(0.0, 0.2)]
  assert not b._past_look(side, 0.0) and len(asked) == 1
  assert b._past_look(side, 0.0, remember=False) and len(asked) == 1
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0, way_in=True))
  assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t0
  monkeypatch.setattr(b, "charging", lambda: True)
  assert b._past_look(side, 0.0) and len(asked) == 1
  monkeypatch.setattr(b, "charging", lambda: False)
  # ...each walk of a step from where the one before it ends, turned
  asked.clear()
  assert not b._past_look([(0.0, 0.2), (0.0, 0.3)], math.pi / 2)
  ox, oy = b.mission.head_origin()
  start = (-oy, ox)
  assert [a[3] for a in asked] == [pytest.approx(start), pytest.approx((start[0] - 0.2, start[1]))]
  assert [a[:2] for a in asked] == [pytest.approx((-1.0, 0.0)), pytest.approx((-1.0, 0.0))]
  # ...its pelvis's way too, out to where each walk would stop
  assert [a[4] for a in asked] == [pytest.approx((0.0, 0.0)), pytest.approx((-0.2, 0.0))]
  assert [a[2] for a in asked] == [pytest.approx(n + STEP_V * STEP_STOP_S) for n in (0.2, 0.3)]


def test_the_other_robot_still_keeps_a_remembered_step_off(bare, monkeypatch):
  """A step its memory would let go is still kept off another robot
  (`_kept_off`), before it turns or its legs move."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: None)
  keep = {"by": "keep", "m": 0.5, "keepM": 0.65}
  monkeypatch.setattr(b, "_kept_off", lambda *a, **kw: keep)
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "keep" and float(b._d.time) == t0


#: A box standing 0.7 m to the left of the start: its face at 0.6 m.
BOX = '<geom name="box" type="box" pos="0 0.7 0.4" size="0.3 0.1 0.4"/>'


def test_a_sidestep_over_floor_seen_stops_short_of_what_it_met_by_its_knees():
  """Walked in toward a box, then turned away from it, a sidestep toward it
  goes over the floor its D435 saw walking in -- the way ends short of the
  box's face, met within `KNEE_S` -- and its walk stops on what its knees'
  memory holds (`_Room`), `STEP_LOW_M` off; with nothing remembered it never
  moves."""
  b = _floor_body(scenery=BOX)
  b.start_at(0.0, -0.4, math.pi / 2)
  b.run(b.hold_routine(0.5))
  assert b.run(b.step_routine(0.4, 0.0, 0.0))["why"] == "stepped"
  mi = b.mission
  assert mi.seen_floor.met.any(), "premise: it met the box's face"
  rep = b.run(b.step_routine(0.0, 0.5, -math.pi / 2))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "low", rep
  assert 0.6 - b.true_pose()[1] > 0.15
  b.start_at(0.0, 0.0, 0.0)
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.3, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t0


def test_a_remembered_sidestep_keeps_off_what_its_floor_memory_met_with_its_knees_holding_nothing(
    monkeypatch):
  """A WALK ITS FLOOR MEMORY LET GO KEEPS ITS PELVIS `STEP_LOW_M` OFF WHAT
  THAT MEMORY MET (log entry 320, `_Room`): the box's face met walking in,
  its knees' memory holding nothing of it (as `KNEE_S` after its last
  frame), the sidestep toward it stops "low", short of it by the truth --
  never walked into it."""
  b = _floor_body(scenery=BOX)
  b.start_at(0.0, -0.4, math.pi / 2)
  b.run(b.hold_routine(0.5))
  assert b.run(b.step_routine(0.4, 0.0, 0.0))["why"] == "stepped"
  mi = b.mission
  assert mi.seen_floor.met.any(), "premise: it met the box's face"
  monkeypatch.setattr(mi.knee, "near", lambda *a, **kw: np.zeros((0, 2)))
  rep = b.run(b.step_routine(0.0, 0.5, -math.pi / 2))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "low", rep
  assert 0.6 - b.true_pose()[1] > 0.15


def test_only_a_walk_its_floor_memory_let_go_keeps_off_what_that_memory_met(bare, monkeypatch):
  """Past `STEP_VIEW_RAD` a walk its memory judged reads what that memory met
  as its knees' -- the very keep its judgement filled (`_Room(keep=)`); a
  walk inside the cone whose look is level, one back the way in, and any under
  the LIDAR never do -- and a room that does stops a walk `STEP_LOW_M` off a point the
  knees' memory does not hold, by `_Room`'s own rule: begun nearer, along
  but no nearer."""
  made = []
  held = {"met": np.array([[9.0, 9.0]]), "cut": None, "corrected": np.zeros(3)}

  class Room(B._Room):
    def __init__(self, *a, **kw):
      super().__init__(*a, **kw)
      made.append(self.keep)

    def kept(self, carry, went):
      return {"by": "low", "m": 0.0, "keepM": STEP_LOW_M, "room": self}

  lidar = _floor_body(sensors="lidar")
  for b in (bare, lidar):
    b.start_at(0.0, 0.0, 0.0)
    b.run(b.hold_routine(0.3))
  monkeypatch.setattr(B, "_Room", Room)
  for b in (bare, lidar):
    monkeypatch.setattr(b, "_remembered", lambda *a, keep=None, **kw: None if keep is None else keep.update(held))
    monkeypatch.setattr(b, "_unseen", lambda *a, **kw: None)
  near = 0.9 * STEP_VIEW_RAD
  for b, way, kw, want in ((bare, (0.0, 0.2), {}, True), (bare, (0.2 * math.cos(near), 0.2 * math.sin(near)), {}, False),
                           (bare, (0.0, -0.2), {}, True), (lidar, (0.0, 0.2), {}, False)):
    made.clear()
    assert b.run(b.step_routine(*way, 0.0, **kw))["keptOff"]["by"] == "low"
    assert [k is not None for k in made] == [want], (way, b is lidar)
    assert not want or made[0]["met"] is held["met"]
  monkeypatch.setattr(bare, "_back_the_way_in", lambda *a, **kw: True)
  made.clear()
  assert bare.run(bare.step_routine(-0.2, 0.0, 0.0, way_in=True))["keptOff"]["by"] == "low"
  assert made == [None]
  monkeypatch.undo()
  # ...and the rule itself, by a direct call, turned: a face 0.3 m to its
  # left that the floor memory met 200 s ago and the knees hold nothing of;
  # then one the knees hold, the floor memory's 1 m to its right
  b = bare
  b.start_at(0.0, 0.0, 0.7)
  mi = b.mission
  x, y, yaw = (float(v) for v in mi.pose)
  t = float(b._d.time)
  along = (-0.05, -0.025, 0.0, 0.025, 0.05)

  def left(d):
    return [(x - math.sin(yaw) * d + math.cos(yaw) * a, y + math.cos(yaw) * d + math.sin(yaw) * a) for a in along]

  try:
    for floor, knee in ((left(0.3), []), (left(-1.0), [(a, 0.3) for a in along])):
      mi.seen_floor = _mem((floor, True, t - 200.0))
      mi.seen_floor.seen = mi.odo.corrected.copy()
      monkeypatch.setattr(mi.knee, "near", lambda *a, k=knee, **kw: np.array(k, dtype=float).reshape(-1, 2))
      for remembered, ux, uy in ((True, 0.0, 1.0), (False, 0.0, 1.0), (True, 1.0, 0.0)):
        stops = uy == 1.0 and (remembered or bool(knee))
        keep = ({"met": mi.seen_floor.met_points(t, mi.odo.corrected), "cut": None,
                 "corrected": mi.odo.corrected.copy()} if remembered else None)
        room = B._Room(mi, ux, uy, t, t, keep)
        assert room.kept(0.05, 0.0) is None, "not yet within STEP_LOW_M"
        got = room.kept(0.12, 0.0)
        assert (got is not None and got["by"] == "low" and got["m"] == pytest.approx(0.3, abs=0.01)) is stops, (
          remembered, ux, knee)
        assert (room.now("low") == pytest.approx(0.3, abs=0.01)) is stops, (remembered, ux, knee)
  finally:
    mi.seen_floor.forget()


def _beside(mi, a: float, d: float) -> tuple[float, float]:
  """The floor point `a` m ahead of the pelvis and `d` m to its left, as its
  belief lays its world now."""
  x, y, yaw = (float(v) for v in mi.pose)
  return (x + math.cos(yaw) * a - math.sin(yaw) * d, y + math.sin(yaw) * a + math.cos(yaw) * d)


def test_a_remembered_walk_keeps_off_what_its_memory_held_as_it_was_judged_however_old_that_grows(
    bare, monkeypatch):
  """THE POINTS A REMEMBERED WALK KEEPS OFF ARE THOSE ITS FLOOR MEMORY MET AND
  COUNTED AS IT WAS JUDGED (#837's review of log entry 320): taken once by
  `seen_before`, held for the walk, laid from its pelvis as it goes -- a
  face met 10 s short of `FLOOR_FREE_S` before the judgement, 0.3 m to its left, still stops a walk
  toward it 20 s on, when the memory gives that point no more
  (`met_points`), and once the memory has forgotten it -- by the held points
  alone too, the point its way was cut at aside."""
  b = bare
  b.start_at(0.0, 0.0, 0.7)
  mi = b.mission
  x, y, _ = (float(v) for v in mi.pose)
  t = float(b._d.time)
  face = [_beside(mi, a, 0.3) for a in (-0.05, -0.025, 0.0, 0.025, 0.05)]
  monkeypatch.setattr(mi.knee, "near", lambda *a, **kw: np.zeros((0, 2)))
  try:
    mi.seen_floor = _mem((DISC + (x, y), False, t - 100.0), (face, True, t - FLOOR_FREE_S + 10.0))
    mi.seen_floor.seen = mi.odo.corrected.copy()
    keep = {}
    assert seen_before(mi.seen_floor, mi.head_origin(), 0.0, 1.0, STEP3, mi.pose, mi.odo.corrected, t,
                       keep=keep) is None
    assert len(keep["met"]) == len(face) and keep["cut"] is not None
    rooms = [B._Room(mi, 0.0, 1.0, t, t, k) for k in (keep, {**keep, "cut": None})]
    for dt, forget in ((0.0, False), (20.0, False), (20.0, True)):
      b._d.time = t + dt
      if forget:
        mi.seen_floor.forget()
      assert bool(len(mi.seen_floor.met_points(t + dt, mi.odo.corrected))) is (dt == 0.0), "premise"
      for room in rooms:
        got = room.kept(0.12, 0.0)
        assert got is not None and got["by"] == "low" and got["m"] == pytest.approx(0.3, abs=0.01), (
          dt, forget, room.keep["cut"] is None)
  finally:
    b._d.time = t
    mi.seen_floor.forget()


def test_a_thing_met_only_from_the_ring_stops_a_remembered_walk_short_of_it(bare):
  """RC1 (log entry 329): A POINT THE FLOOR MEMORY MET ONLY FROM 1.8 M, WHICH
  THE KNEES' MEMORY NEVER HELD, LYING IN A REMEMBERED WALK'S WAY, STOPS THAT
  WALK `STEP_LOW_M` SHORT OF IT: met by a frame taken 1.8 m off it (past
  `KNEE_M`, written by lane C's ring), the judgement passes over the floor
  seen free up to it and cuts the way there (`seen_before`), and only what
  that judgement held keeps the walk off it (`_Room(keep=)`) -- the knees'
  memory alone, as lane C's branch had it, let the walk on."""
  b = bare
  b.start_at(0.0, 0.0, 0.7)
  mi = b.mission
  x, y, yaw = (float(v) for v in mi.pose)
  t = float(b._d.time)
  thing = np.array([_beside(mi, a, 0.3) for a in (-0.05, -0.025, 0.0, 0.025, 0.05)])
  # ...where it stood as it met the thing: 1.8 m off it, facing it
  fx, fy = _beside(mi, 0.0, 0.3 - 1.8)
  fyaw = yaw + math.pi / 2
  c, s = math.cos(fyaw), math.sin(fyaw)
  dx, dy = thing[:, 0] - fx, thing[:, 1] - fy
  seen = _points(np.column_stack([c * dx + s * dy, c * dy - s * dx, np.full(len(thing), 0.3)]))
  try:
    mi.seen_floor = _mem((DISC + (x, y), False, t - 100.0))
    mi.seen_floor.seen = mi.odo.corrected.copy()
    mi.seen_floor.fold(seen, t - 5.0, (fx, fy, fyaw), mi.odo.corrected)
    held = np.isin(mi.seen_floor.keys, _cell_keys(thing))
    assert held.sum() == len(np.unique(_cell_keys(thing))) and mi.seen_floor.met[held].all(), "premise: met from 1.8 m"
    assert B._Room(mi, 0.0, 1.0, t, t, None).kept(0.12, 0.0) is None, "premise: the knees' memory holds nothing"
    keep = {}
    assert seen_before(mi.seen_floor, mi.head_origin(), 0.0, 1.0, STEP3, mi.pose, mi.odo.corrected, t,
                       keep=keep) is None
    assert len(keep["met"]) == len(thing) and keep["cut"] is not None
    room = B._Room(mi, 0.0, 1.0, t, t, keep)
    assert room.kept(0.05, 0.0) is None, "not yet within STEP_LOW_M"
    got = room.kept(0.12, 0.0)
    assert got is not None and got["by"] == "low" and got["keepM"] == STEP_LOW_M, got
    assert got["m"] == pytest.approx(0.3, abs=0.01)
  finally:
    mi.seen_floor.forget()


def test_a_remembered_walk_stops_short_of_the_point_its_way_was_cut_at_however_few_lie_there(
    bare, monkeypatch):
  """A REMEMBERED WALK NEVER GOES PAST WHAT ITS MEMORY WAS ASKED FOR (#837's
  review of log entry 320): one point met in its way's band cuts the strip
  there (`seen_before`), and its pelvis stops `STEP_LOW_M` short of that
  point, "low" -- alone or with a second, where the third-nearest rule
  (`STEP_NEAREST`) reads nothing -- by `_Room`'s own rule: begun nearer,
  along but no nearer. A point behind it is none of it."""
  b = bare
  b.start_at(0.0, 0.0, 0.7)
  mi = b.mission
  x, y, _ = (float(v) for v in mi.pose)
  t = float(b._d.time)
  monkeypatch.setattr(mi.knee, "near", lambda *a, **kw: np.zeros((0, 2)))

  def room_for(pts):
    mi.seen_floor = _mem((DISC + (x, y), False, t - 100.0), (pts, True, t - 100.0))
    mi.seen_floor.seen = mi.odo.corrected.copy()
    keep = {}
    assert seen_before(mi.seen_floor, mi.head_origin(), 0.0, 1.0, STEP3, mi.pose, mi.odo.corrected, t,
                       keep=keep) is None
    assert keep["cut"] == pytest.approx(pts[0], abs=1e-9)
    return B._Room(mi, 0.0, 1.0, t, t, keep)

  try:
    for pts in ([_beside(mi, 0.0, 0.3)], [_beside(mi, 0.0, 0.3), _beside(mi, 0.03, 0.4)]):
      room = room_for(pts)
      assert room.kept(0.05, 0.0) is None, "not yet within STEP_LOW_M"
      got = room.kept(0.12, 0.0)
      assert got is not None and got["by"] == "low" and got["m"] == pytest.approx(0.3, abs=0.01), len(pts)
      assert room.now("low") == pytest.approx(0.3, abs=0.01)
    # ...begun 0.15 m off, along but no nearer than `STEP_NEARER_M` less
    room = room_for([_beside(mi, 0.0, 0.15)])
    assert room.kept(0.01, 0.0) is None
    assert room.kept(0.03, 0.0)["by"] == "low"
    room = B._Room(mi, 0.0, 1.0, t, t, {"met": np.zeros((0, 2)), "cut": np.array(_beside(mi, 0.0, -0.3)),
                                        "corrected": mi.odo.corrected.copy()})
    assert room.kept(0.12, 0.0) is None and room.now("low") == math.inf
  finally:
    mi.seen_floor.forget()


def test_what_a_remembered_walk_holds_rides_its_legs_through_a_correction_of_its_belief(bare, monkeypatch):
  """WHAT A REMEMBERED WALK HOLDS RIDES ITS LEGS' RECKONING (#837's second
  review of log entry 320): the points it held as it was judged and the one
  its way was cut at are laid from where its legs have carried it, the
  corrections made to its belief since taken off (`seen_before`'s
  `corrected`, as `_by_legs`) -- so a correction in mid-walk, 0.05 m or
  0.15 m toward the face or away from it, or a turn far past the memory's
  bound (`KNEE_JUMP_M`, `KNEE_JUMP_RAD`) with a jump or alone, leaves the stop `STEP_LOW_M` off a
  face 0.3 m to its left where it was against its body."""
  b = bare
  b.start_at(0.0, 0.0, 0.7)
  mi = b.mission
  t = float(b._d.time)
  monkeypatch.setattr(mi.knee, "near", lambda *a, **kw: np.zeros((0, 2)))
  assert 0.15 > KNEE_JUMP_M and math.radians(45.0) > KNEE_JUMP_RAD, "premise: each past the memory's bound"
  try:
    for ahead, left, turn in ((0.0, 0.15, 0.0), (0.0, -0.15, 0.0), (0.0, 0.05, 0.0),
                              (0.3, 0.3, math.radians(45.0)), (0.0, 0.0, math.radians(45.0))):
      x, y, _ = (float(v) for v in mi.pose)
      face = [_beside(mi, a, 0.3) for a in (-0.05, -0.025, 0.0, 0.025, 0.05)]
      mi.seen_floor = _mem((DISC + (x, y), False, t - 100.0), (face, True, t - 100.0))
      mi.seen_floor.seen = mi.odo.corrected.copy()
      keep = {}
      assert seen_before(mi.seen_floor, mi.head_origin(), 0.0, 1.0, STEP3, mi.pose, mi.odo.corrected, t,
                         keep=keep) is None
      assert len(keep["met"]) == len(face) and keep["cut"] is not None
      rooms = [B._Room(mi, 0.0, 1.0, t, t, k) for k in (keep, {**keep, "met": np.zeros((0, 2))})]
      for room in rooms:
        assert room.kept(0.05, 0.0) is None, "premise: begun 0.3 m off"
      mi.odo.correct(*_beside(mi, ahead, left), float(mi.pose[2]) + turn)
      for room in rooms:
        assert room.kept(0.05, 0.0) is None, (ahead, left, turn)
        got = room.kept(0.12, 0.0)
        assert got is not None and got["by"] == "low" and got["m"] == pytest.approx(0.3, abs=0.01), (
          ahead, left, turn, len(room.keep["met"]))
        assert room.now("low") == pytest.approx(0.3, abs=0.01), (ahead, left, turn)
  finally:
    mi.seen_floor.forget()


class _Legs:
  """A mission whose belief its legs carry exactly and a correction moves as
  `StanceOdometry.correct` does: what `_Room` reads of it."""

  def __init__(self):
    self.pose = np.zeros(3)
    self.odo = type("Odo", (), {})()
    self.odo.corrected = np.zeros(3)
    self.over_returns = None
    self.knee = type("Knee", (), {"near": staticmethod(lambda *a: np.zeros((0, 2)))})()

  def look_scan(self):
    pass

  def walk(self, ahead: float, left: float) -> None:
    c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
    self.pose = self.pose + (c * ahead - s * left, s * ahead + c * left, 0.0)

  def correct(self, dx: float, dy: float, turn: float) -> None:
    self.pose = self.pose + (dx, dy, turn)
    self.odo.corrected = self.odo.corrected + (dx, dy, turn)


def test_what_a_remembered_walk_holds_stands_against_the_body_after_a_heading_correction_and_a_walk():
  """A CORRECTION IN MID-WALK MOVES WHAT THE WALK HOLDS AS IT MOVES THE BELIEF
  (log entry 331's RD4): the held points and the cut point take the same
  rigid motion about the pelvis, so after a 20 deg turn (and a 5 cm shift)
  of the belief 0.1 m in and 0.3 m walked after it, read every centimetre
  as the walk reads its room, the held stop stands against the body where
  the legs carried it, to 1 cm -- with no correction, as it always did."""
  face = np.array([(0.6 + a, 0.3) for a in (-0.05, -0.025, 0.0, 0.025, 0.05)])
  cut = np.array((0.55, 0.05))
  for turn in (math.radians(20.0), math.radians(-20.0), 0.0):
    mi = _Legs()
    room = B._Room(mi, 1.0, 0.0, 0.0, 0.0, {"met": face.copy(), "cut": cut.copy(),
                                            "corrected": mi.odo.corrected.copy()})
    for i in range(40):
      if i == 10:
        mi.correct(0.05 if turn else 0.0, 0.0, turn)
      mi.walk(0.01, 0.0)
      room.kept(0.0, (i + 1) * 0.01)
    # ...the legs carried it 0.4 m straight on from where the face was judged
    want = face - (0.4, 0.0)
    assert np.allclose(room._low(), want, atol=0.01), (turn, room._low() - want)
    assert room._cut(0.0)[0] == pytest.approx(math.hypot(*(cut - (0.4, 0.0))), abs=0.01), turn


def test_a_walk_judged_before_its_turn_asks_its_memory_as_of_that_judgement(bare, monkeypatch):
  """FLOOR A STEP JUDGED BEFORE ITS TURN IS NOT JUDGED OLDER AT ITS WALK (log
  entry 328): the walk asks the memory as of the judgement `_past_look` made
  before the turn (`_remembered(t=)`), so floor inside `FLOOR_FREE_S` then and
  past it once the turn is done still lets the walk go; floor already past it
  then is refused before the turn, as before. Its frames are kept out of the
  memory, which holds only what is set here -- and the body's own memory is
  put back after (log entry 331's RD5: the module's body kept one that folds
  nothing)."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  asked = []
  real = b._remembered
  monkeypatch.setattr(b, "_remembered",
                      lambda *a, **kw: asked.append((float(b._d.time), kw.get("t"))) or real(*a, **kw))
  try:
    for over in (-0.4, 0.4):
      x, y, _ = (float(v) for v in mi.pose)
      t0 = float(b._d.time)
      mem = _mem((DISC + (x, y), False, t0 - FLOOR_FREE_S - over))
      mem.fold = lambda *a, **kw: None
      mem.seen = mi.odo.corrected.copy()
      monkeypatch.setattr(mi, "seen_floor", mem)
      asked.clear()
      rep = b.run(b.step_routine(0.0, 0.2, math.pi / 2))
      if over < 0.0:
        walk = [a for a in asked if a[0] > t0]
        assert len(walk) == 1 and walk[0][0] - t0 > -over, ("premise: the window crossed in the turn", asked)
        assert rep["why"] == "stepped", rep
        assert walk[0][1] == pytest.approx(t0), asked
      else:
        assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t0, rep
        assert [a[0] for a in asked] == [t0]
  finally:
    mi.seen_floor.forget()


def test_a_walks_cells_its_held_points_and_its_sweep_are_asked_by_their_class():
  """THE CHECK'S TIME FOR THE SEVEN-MINUTE CLASS, THE WALK'S FOR THE REST, IN
  `counts` AND `met_points` ALIKE (log entry 331's RD1; `seen_before(now=)`):
  asked at 100 s for a walk at 106 s, a cell met and not known low 57 s old
  at the check -- in the way, at the band's edge, or beside the pelvis's
  sweep -- neither counts nor is held: refused in the way, cutting nothing at
  the edge, refused beside; one known low 417 s old at the check counts
  and is held, wherever it lies; with no walk's time, as of the check."""
  t, now = 100.0, 106.0
  for where, at in (("way", (0.4, 0.0)), ("edge", (0.4, STEP_SEEN_HALF_M + 0.02)), ("beside", (0.35, 0.13))):
    for low, age in ((False, KNEE_S - 3.0), (True, FLOOR_FREE_S - 3.0)):
      mem = _mem((DISC, False, t - 100.0), ([at], True, t - age, low))
      for w in (now, None):
        keep = {}
        got = seen_before(mem, (0.0, 0.0), 1.0, 0.0, WALK, POSE, POSE, t, keep=keep, now=w)
        held = low or w is None
        assert (len(keep["met"]) == 1) is held, (where, low, w)
        if where == "way":
          assert (got is None) is held and (keep["cut"] is not None) is held, (where, low, w, got)
        elif where == "edge":
          assert (keep["cut"] is not None) is held, (where, low, w, got)
        else:
          assert (got is None) is held and keep["cut"] is None, (where, low, w, got)


def test_a_wall_met_but_not_known_low_is_refused_before_the_turn_where_it_ages_out_before_the_walk(
    bare, monkeypatch):
  """A STEP IS REFUSED BEFORE IT TURNS FOR A CELL ITS WALK WOULD REFUSE (log
  entry 337's RD7; RD1 asks such a cell as of the walk): a wall's cells, met
  and not known low, inside `KNEE_S` at the check and past it when its walk
  is expected to begin -- its turn's least on, its hands home (log entry
  351's RD11, `_turn_s`), when the arms' memory, which keeps the head
  `STEP_WALL_M` off it, may have dropped it --
  refuse the step at its check (`unseen`), its heading unchanged and no time
  gone, where 347542db turned and then refused its walk (`unseenWalk`); the
  free floor beside them, asked as of the check, lets the same step go where
  the wall is still young when its walk is due."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  hx, _ = mi.head_origin()
  try:
    for young in (False, True):
      x, y, _ = (float(v) for v in mi.pose)
      t0 = float(b._d.time)
      # ...0.5 m out along the walk after the turn (the world's -x), across
      # its head's line
      wall = [(x - a, y + hx + d) for a in (0.5, 0.525) for d in np.arange(-0.1, 0.101, CELL)]
      mem = _mem((DISC + (x, y), False, t0 - 100.0),
                 (wall, True, t0 - KNEE_S + (30.0 if young else B._turn_s(math.pi / 2) - 0.5), False))
      mem.fold = lambda *a, **kw: None
      mem.seen = mi.odo.corrected.copy()
      monkeypatch.setattr(mi, "seen_floor", mem)
      heading = float(mi.pose[2])
      rep = b.run(b.step_routine(0.0, 0.2, math.pi / 2))
      if young:
        assert float(b._d.time) - t0 > 3.0, "premise: the turn takes over 3 s"
        assert rep["why"] == "stepped", rep
      else:
        assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and rep["turn"] == 0.0, rep
        assert float(b._d.time) == t0 and float(mi.pose[2]) == heading, "refused before it turned"
  finally:
    mi.seen_floor.forget()


def test_the_check_before_a_step_asks_as_of_when_its_walk_is_expected_to_begin(bare, monkeypatch):
  """THE CHECK'S `now` (log entries 337's RD7 and 351's RD11): a step asks its
  met cells not known low as of the check plus its legs' hand-over where an
  arm holds at its pose (`HAND_OVER_PHASES`; `HAND_OVER_DUE_S`) --
  `HANDS_HOME_DUE_S` with its hands home, one carried at its side or left
  held (log entry 360), or the walker holding the legs already, which
  `to_walk_routine` hands nothing --
  plus its turn's least (`_turn_s`; none under `TURN_STOP_RAD`), whatever
  its patience: never RD10's one bound for every step with no turn, 3.11 s
  on, with which 80 of 118 walks that began at once were asked that far
  ahead, nor the patience's end (log entry 339's RD8)."""
  b = bare
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_past_look", lambda walks, turn, remember=True, now=None: asked.append(now) or True)
  legs, phase = mi.legs, dict(mi.reach.phase)
  quarter = B._turn_s(math.pi / 2)
  try:
    for turn, kw, arm, walker, later in ((math.pi / 2, {}, "rest", False, quarter),
                                         (-0.2, {}, "rest", False, B._turn_s(0.2)),
                                         (0.05, {}, "rest", False, B._turn_s(0.05)),
                                         (0.0, {}, "rest", False, HANDS_HOME_DUE_S),
                                         (0.5 * TURN_STOP_RAD, {}, "rest", False, HANDS_HOME_DUE_S),
                                         (0.0, {"patience": 7.0}, "rest", False, HANDS_HOME_DUE_S),
                                         (math.pi / 2, {"patience": 7.0}, "rest", False, quarter),
                                         (0.0, {}, "hold", False, HAND_OVER_DUE_S),
                                         (math.pi / 2, {}, "hold", False, HAND_OVER_DUE_S + quarter),
                                         (0.0, {}, "held", False, HANDS_HOME_DUE_S),
                                         (0.0, {}, "carried", False, HANDS_HOME_DUE_S),
                                         (0.0, {}, "hold", True, HANDS_HOME_DUE_S)):
      asked.clear()
      mi.reach.phase["right"] = arm
      mi.legs = "walk" if walker else legs
      t = float(b._d.time)
      rep = b.run(b.step_routine(0.0, 0.2, turn, **kw))
      assert rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t, rep
      assert asked == [pytest.approx(t + later, abs=1e-9)], (turn, arm, walker, asked)
  finally:
    mi.legs = legs
    mi.reach.phase.update(phase)


#: the least of the 32 measured hand-overs, s: walks after a pull, an arm holding at its pose (log entry 350's rows,
#: `b80-step/prev80.tsv`: 1.686-3.39 s after the check)
HANDED_LEAST_S = 1.686


@pytest.mark.parametrize("arm, later", (("hold", HAND_OVER_DUE_S), ("held", HANDS_HOME_DUE_S),
                                        ("home", HANDS_HOME_DUE_S), ("blocked", HANDS_HOME_DUE_S),
                                        ("retreat", HANDS_HOME_DUE_S), ("pull", HANDS_HOME_DUE_S)))
def test_only_an_arm_holding_at_its_pose_is_asked_as_of_its_measured_hand_over(bare, monkeypatch, arm, later):
  """THE HAND-OVER WHERE IT WAS MEASURED (log entry 360's RD11.1 (a)): the
  check adds the legs' hand-over, `HAND_OVER_DUE_S`, the least of the 32
  measured (`HANDED_LEAST_S` rounded down: more errs long), for an arm
  holding at its pose (`hold`, where every one of those walks' pulls ended)
  -- and none for an arm left held, on its way home or out, stopped, or in
  any other phase: never measured, and counted, a walk that would have gone
  is refused (log entry 339's shelf start 4)."""
  assert HANDED_LEAST_S - 0.01 < HAND_OVER_DUE_S <= HANDED_LEAST_S
  b = bare
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_past_look", lambda walks, turn, remember=True, now=None: asked.append(now) or True)
  monkeypatch.setitem(mi.reach.phase, "right", arm)
  assert mi._hand_out(), "premise: an arm out, as RD11's first rule read it"
  t = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0))
  assert rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t, rep
  assert asked == [pytest.approx(t + later, abs=1e-9)], (arm, asked)


@pytest.mark.parametrize("jaws_open, later", ((True, HANDS_HOME_DUE_S), (False, HAND_OVER_DUE_S)))
def test_an_arm_holding_with_its_jaws_open_adds_no_hand_over(bare, monkeypatch, jaws_open, later):
  """THE HAND-OVER ONLY WITH THE JAWS SHUT (log entry 372's RD11.2): every
  measured hand-over came after a pull, its jaws shut on the handle, and
  `let_go_routine` spent `GRIP_S` opening them; an arm that got to its pose
  with its jaws open (`Gripper.opened`) lets go of nothing and goes home a
  grip's time sooner than any measured, so its step adds none -- counted,
  the check asked 0.6 s after its walk could begin."""
  b = bare
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_past_look", lambda walks, turn, remember=True, now=None: asked.append(now) or True)
  monkeypatch.setitem(mi.reach.phase, "right", "hold")
  monkeypatch.setattr(mi.reach.grippers["right"], "opened", lambda: jaws_open)
  t = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0))
  assert rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t, rep
  assert asked == [pytest.approx(t + later, abs=1e-9)], (jaws_open, asked)


def test_an_arm_drawing_in_to_its_rest_adds_no_hand_over(bare, monkeypatch):
  """AN ARM DRAWN IN (#798; log entry 360's RD11.1 (a)): one on its way to
  the rest a push drew it in to (`Reach.drawing`, its phase `rest`) adds no
  hand-over at the check: never measured, it goes no further than its rest
  -- RD11's first rule (`_hand_out`, which counts it) asked such a step
  1.68 s ahead."""
  b = bare
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_past_look", lambda walks, turn, remember=True, now=None: asked.append(now) or True)
  monkeypatch.setitem(mi.reach._draw_wait, "right", 0.0)
  assert mi.reach.phase["right"] == "rest" and mi.reach.drawing("right") and mi._hand_out(), "premise: drawing in"
  t = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0))
  assert rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t, rep
  assert asked == [pytest.approx(t + HANDS_HOME_DUE_S, abs=1e-9)], asked


#: A79's six turning steps at home (log entry 350; its hands home): each turn, rad, and how long after its check its
#: walk asked its memory, s -- its turn, three with a pulse or two after it (`TURN_PULSES`).
TURNED = ((0.7154, 1.436), (0.6983, 2.044), (0.6821, 2.59), (0.7161, 1.996), (0.7722, 1.46), (0.6998, 1.406))
#: ...and shelf start 4's three split steps' first walks: m ahead, and how long each took, s.
FIRST_WALKS = ((0.0695, 0.45), (0.0311, 0.322), (0.0275, 0.30))


def test_a_turns_and_a_first_walks_least_are_never_more_than_one_took():
  """THE LEAST, NEVER MORE (log entry 351's RD11): a turn's least (`_turn_s`:
  the walker's turn and its settle, no pulse) is within 4 ms of the time a
  turn with no pulse took and short of each that took one or two; a first
  walk's (`_walk_s`: its length at its pace less its stride's carry) is short
  of each split step's -- so the check asks no walk as of later than it
  began, which loses the walk (log entry 345)."""
  assert all(B._turn_s(turn) <= took + 0.004 for turn, took in TURNED)
  assert sum(abs(B._turn_s(turn) - took) < 0.03 for turn, took in TURNED) == 3, "three took no pulse"
  assert all(B._walk_s(ahead, 0.0) <= took for ahead, took in FIRST_WALKS)
  assert B._walk_s(-0.5, 0.0) == pytest.approx(0.5 / B.BACK_V - STEP_STOP_S)
  assert B._walk_s(0.5, 0.3) == pytest.approx(math.hypot(0.5, 0.3) / STEP_V - STEP_STOP_S)
  assert B._turn_s(0.5 * TURN_STOP_RAD) == 0.0 and B._turn_s(-math.pi) == B._turn_s(math.pi)


def _turn_took(turn: float, dt: float = 0.002, turned: float = 0.0) -> float:
  """How long `_turn_routine` takes to turn `turn` rad at its least, s, at
  the model's step: its stance `turned` already as it begins (the hand-over's
  shuffle, a settle's drift), then moved by nothing but its own commands, at
  their speed and never past the turn (a fake whose pelvis and stance are one
  heading), so the walker's turn ends within `TURN_STOP_RAD`."""
  head = [turned]

  def twist(vx, vy, w):
    head[0] += math.copysign(min(abs(w) * dt, abs(turn - head[0])), w) if w else 0.0
    yield

  me = types.SimpleNamespace(mission=types.SimpleNamespace(_twist_routine=twist, pose=None), stance=None,
                             _m=types.SimpleNamespace(opt=types.SimpleNamespace(timestep=dt)))
  turning = B.HumanoidBody._turn_routine(me, turn, lambda: None, lambda _at: (0.0, 0.0, head[0]), 0.0)
  return sum(1 for _ in turning) * dt


@pytest.mark.parametrize("deg", (0.6, 0.9, 1.5, 3.0, -3.0, 6.0, 6.5, 40.0, 90.0, -180.0))
def test_a_turns_least_is_what_its_routine_takes_at_its_least(deg):
  """A TURN'S LEAST IS ITS ROUTINE'S (RD11.1): `_turn_s` is never more than
  `_turn_routine` takes at its least, nor a step less -- over `TURN_BIG_RAD`
  the walker's turn and its settle; at or under it the first settle alone,
  0.5 s, where its stance had already turned (the routine pulses only if its
  stance is still off after it: one pulse and settle more asked a walk as of
  0.6 s later than it could begin)."""
  turn = math.radians(deg)
  took = _turn_took(turn, turned=turn if abs(turn) <= B.TURN_BIG_RAD else 0.0)
  assert took - 0.002 - 1e-9 <= B._turn_s(turn) <= took + 1e-9, (took, B._turn_s(turn))


def test_a_split_steps_second_walk_is_asked_as_of_its_first_walks_end(bare, monkeypatch):
  """EACH WALK OF A STEP AS OF ITS OWN START (log entry 351's RD11): the
  check hands `_past_look` its first walk's start, and a split step's second
  walk asks its memory that plus the first's least (`_walk_s`, at its pace:
  back at `BACK_V`) -- a first walk back, past what a look sees too, asked as
  of the start itself."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: asked.append(kw.get("now")))
  for first, ahead in (((0.2, 0.0), []), ((-0.2, 0.0), [10.0])):
    asked.clear()
    assert not b._past_look([first, (0.0, 0.4)], 0.0, now=10.0)
    assert asked == ahead + [pytest.approx(10.0 + B._walk_s(*first), abs=1e-12)], (first, asked)
  assert asked[1] == pytest.approx(10.0 + 0.2 / B.BACK_V - STEP_STOP_S)


def test_a_sidestep_with_its_hands_home_and_no_turn_is_asked_as_of_its_check(bare, monkeypatch):
  """A STEP WITH ITS HANDS HOME AND NO TURN IS ASKED AS OF ITS CHECK (log
  entry 351's RD11; log entry 345's RD10 asked every step with no turn 3.11
  s on, though 80 of 118 such walks began at once): a wall's cells, met and
  not known low, past `KNEE_S` at the check refuse a sidestep there
  (`unseen`), no time gone; 59.5 s old at a split step's check, 59.61 s once
  its first walk's least is on (`_walk_s`), they pass it, and its first walk,
  0.1 m ahead, takes longer: its second is refused at itself (`unseenWalk`),
  a first leg walked in vain, the least erring short by design."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  hx, _ = mi.head_origin()
  try:
    for (ahead, left), age in (((0.0, 0.2), KNEE_S + 0.5), ((0.1, 0.3), KNEE_S - 0.5)):
      assert len(B._step_walks(ahead, left)) == (2 if ahead else 1), "premise: split oblique, or not"
      x, y, _ = (float(v) for v in mi.pose)
      t0 = float(b._d.time)
      # ...0.5 m out along the sidestep (the world's +y), across its head's line
      wall = [(x + hx + d, y + a) for a in (0.5, 0.525) for d in np.arange(-0.1, 0.101, CELL)]
      mem = _mem((DISC + (x, y), False, t0 - 100.0), (wall, True, t0 - age, False))
      mem.fold = lambda *a, **kw: None
      mem.seen = mi.odo.corrected.copy()
      monkeypatch.setattr(mi, "seen_floor", mem)
      rep = b.run(b.step_routine(ahead, left, 0.0))
      if not ahead:
        assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"}, (ahead, rep)
        assert float(b._d.time) == t0, "refused at its check, before its legs were handed over"
      else:
        assert age + B._walk_s(ahead, 0.0) <= KNEE_S, "premise: it passes its check"
        assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk", (age, rep)
  finally:
    mi.seen_floor.forget()


def _then(*routines):
  """These routines one after another, as one."""
  for r in routines:
    yield from r


def _sidestep_by_a_wall(b, monkeypatch, turn: float, age: float, ahead: float = 0.0) -> list:
  """The body upright at the origin facing +x, and its floor memory (folding
  nothing) the floor round it seen free 100 s ago and a wall's cells met, not
  known low, `age` s ago, 0.5 m out across the way a sidestep left takes
  after `turn`, from `ahead` m along the way it then faces; returns the list
  each of its memory's asks goes into, (sim time, "check" -- the step's,
  positional origin -- or "walk")."""
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  x, y, _ = (float(v) for v in mi.pose)
  hx, _ = mi.head_origin()
  t0 = float(b._d.time)
  dots = [(a, d) for a in (0.5, 0.525) for d in np.arange(-0.1, 0.101, CELL)]
  c, s_ = math.cos(turn), math.sin(turn)
  wall = ([(x - a, y + hx + d) if turn else (x + hx + d, y + a) for a, d in dots] if turn in (0.0, math.pi / 2)
          and not ahead else [(x + c * (ahead + hx + d) - s_ * a, y + s_ * (ahead + hx + d) + c * a) for a, d in dots])
  mem = _mem((DISC + (x, y), False, t0 - 100.0), (wall, True, t0 - age, False))
  mem.fold = lambda *a, **kw: None
  mem.seen = mi.odo.corrected.copy()
  monkeypatch.setattr(mi, "seen_floor", mem)
  asked = []
  real = B.HumanoidBody._remembered.__get__(b)
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: asked.append(
    (float(b._d.time), "check" if len(a) > 3 else "walk")) or real(*a, **kw))
  return asked


@pytest.mark.parametrize("turn, age", ((0.0, KNEE_S - 14.0), (math.pi / 2, KNEE_S - 15.0), (0.0, KNEE_S - 1.0)),
                         ids=("no_turn", "quarter_turn", "hands_home_59"))
def test_a_step_walks_where_its_wall_still_counts_when_its_walk_is_due(bare, monkeypatch, turn, age):
  """ASKED AS OF WHEN ITS WALK IS EXPECTED TO BEGIN, NOT THE LATEST IT MAY
  (log entries 345's RD10 and 351's RD11): shelf start 4's sidestep -- no
  turn, its hands home, a wall's cells met and not known low 46 s old at its
  check -- walks, its walk's own check asked at once, where 58be2d51 asked as
  of the step's whole patience (61 s) and refused it at its check, four
  times over, and the candle was never lifted; a step that turns a quarter,
  its wall 45 s old at the check, walks too, where 58be2d51 asked as of its
  patience and its pulses (66 s); and with its hands home and no turn a wall
  59 s old at the check, its walk asked at once, where 87000ea7 asked it
  3.11 s on (RD10) and refused it there."""
  b = bare
  try:
    asked = _sidestep_by_a_wall(b, monkeypatch, turn, age)
    t0 = float(b._d.time)
    rep = b.run(b.step_routine(0.0, 0.2, turn))
    assert rep["why"] == "stepped", rep
    walks = [t for t, k in asked if k == "walk"]
    assert [t for t, k in asked if k == "check"] == [t0] and len(walks) == 1, asked
    if not turn:
      assert walks[0] == t0, "premise: its walk began at once"
  finally:
    b.mission.seen_floor.forget()


@pytest.mark.parametrize("turn, age, slow", ((math.pi / 2, KNEE_S - 3.0, 0.0), (0.0, KNEE_S - 4.0, 5.0)),
                         ids=("quarter_turn", "slow_hand_over"))
def test_a_wall_whose_word_runs_out_after_a_check_that_passed_is_refused_at_the_walk(bare, monkeypatch, turn, age,
                                                                                      slow):
  """THE WALK'S OWN CHECK IS THE GUARANTEE (log entries 345's RD10 and 351's
  RD11; log entry 331's RD1): a wall's cells, met and not known low, that
  still count when the walk is expected to begin -- 57 s old at a quarter
  turn's check (its least, `_turn_s`, on), 56 s at a sidestep with no turn
  and its hands home whose legs' hand-over takes 5 s all the same -- pass the
  check, and once past `KNEE_S` when the walk begins refuse it there
  (`unseenWalk`), after the turn or the hand-over: the check stands in for no
  walk."""
  b = bare
  mi = b.mission
  hand_over = mi.to_walk_routine
  try:
    asked = _sidestep_by_a_wall(b, monkeypatch, turn, age)
    if slow:
      monkeypatch.setattr(mi, "to_walk_routine", lambda: _then(b.hold_routine(slow), hand_over()))
    t0 = float(b._d.time)
    rep = b.run(b.step_routine(0.0, 0.2, turn))
    assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk", rep
    walks = [t for t, k in asked if k == "walk"]
    assert [t for t, k in asked if k == "check"] == [t0] and len(walks) == 1, asked
    assert walks[0] - t0 > KNEE_S - age, "premise: the wall aged out before the walk began"
  finally:
    mi.seen_floor.forget()


@pytest.mark.parametrize("turn, age", ((math.pi, KNEE_S - 4.0), (0.0, KNEE_S - 2.0)), ids=("half_turn_56", "no_turn_58"))
def test_a_step_with_an_arm_out_is_asked_as_of_its_hand_over_and_its_turn(bare, monkeypatch, turn, age):
  """AN ARM OUT ADDS ITS LEGS' HAND-OVER'S LEAST, A TURN ITS OWN (log entry
  351's RD11): a step with a hand out at its pose (`_hand_out`) that turns
  half round, a wall's cells met and not known low 56 s old at its check --
  61.5 s with `HAND_OVER_DUE_S` and its turn's least (`_turn_s`) on, 59.8 s
  by the turn's alone -- is refused at its check (`unseen`), its heading
  unchanged and no time gone, where 87000ea7 asked every turning step 2.45 s
  on, handed its arms over, turned and refused its walk there
  (`unseenWalk`); one with no turn, its wall 58 s old (59.68 s), walks after
  its hand-over, where 87000ea7 asked it 3.11 s on and refused it there."""
  b = bare
  mi = b.mission
  hand_over = mi.to_walk_routine

  def arms_home():
    # ...the hand-over an arm out makes: 1.7 s (32 at home took 1.69-3.39 s),
    # its arm home as it begins (a hand out with no goal holds nothing)
    mi.reach.phase["right"] = "rest"
    yield from b.hold_routine(1.7)
    yield from hand_over()
  try:
    asked = _sidestep_by_a_wall(b, monkeypatch, turn, age)
    monkeypatch.setattr(mi, "to_walk_routine", arms_home)
    mi.reach.phase["right"] = "hold"
    t0, heading = float(b._d.time), float(mi.pose[2])
    rep = b.run(b.step_routine(0.0, 0.2, turn))
    assert [t for t, k in asked if k == "check"] == [t0], asked
    if turn:
      assert age + B._turn_s(turn) <= KNEE_S, "premise: its turn alone passes the check"
      assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and rep["turn"] == 0.0, rep
      assert float(b._d.time) == t0 and float(mi.pose[2]) == heading, "refused before it turned"
    else:
      assert rep["why"] == "stepped", rep
      walks = [t for t, k in asked if k == "walk"]
      assert len(walks) == 1 and walks[0] - t0 >= HAND_OVER_DUE_S, ("premise: it walked after its hand-over", asked)
  finally:
    mi.reach.phase["right"] = "rest"
    mi.seen_floor.forget()


def test_a_split_steps_second_walk_is_refused_at_its_check_as_of_its_first_walks_end(bare, monkeypatch):
  """A SPLIT STEP'S SECOND WALK ADDS ITS FIRST WALK'S LEAST (log entry 351's
  RD11, `_walk_s`): a step half round and then 0.2 m ahead and 0.4 m left --
  split, its forward pace in the walker's dead band -- its hands home, whose
  sidestep's wall, met and not known low, is 56 s old at its check -- 60.3 s
  with its turn's least and its first walk's on, 59.8 s by the turn's alone
  -- is refused at its check (`unseen`), no time gone, where 87000ea7 asked
  both walks 2.45 s on, turned, walked the first and refused the second
  there (`unseenWalk`)."""
  b = bare
  mi = b.mission
  try:
    assert B._step_walks(0.2, 0.4) == [(0.2, 0.0), (0.0, 0.4)], "premise: split"
    asked = _sidestep_by_a_wall(b, monkeypatch, math.pi, KNEE_S - 4.0, ahead=0.2)
    assert KNEE_S - 4.0 + B._turn_s(math.pi) <= KNEE_S, "premise: its turn alone passes the check"
    t0, heading = float(b._d.time), float(mi.pose[2])
    rep = b.run(b.step_routine(0.2, 0.4, math.pi))
    assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and rep["turn"] == 0.0, rep
    assert float(b._d.time) == t0 and float(mi.pose[2]) == heading, "refused before it turned"
    assert [t for t, k in asked if k == "check"] == [t0], asked
  finally:
    mi.seen_floor.forget()


#: Cells of a bin's face 1.4 m out along the world's +x (`_bin`'s, seen from
#: 0.8 m back, within `KNEE_M`, or from 1.5 m, its head's height out of the
#: picture) that a frame from either meets: from 1.5 m none meets the middle.
FACE = [(1.4, y) for y in (-0.15, -0.05, 0.05, 0.15)]


def _bin_looks(looks) -> FloorMemory:
  """A memory of `FACE`, folded from each (time, how far back its pelvis
  stood, m) of `looks` in turn."""
  mem = FloorMemory()
  for t, back in looks:
    mem.fold(_bin(back), t, (1.4 - back, 0.0, 0.0), POSE)
  return mem


def test_a_flag_counts_seven_minutes_from_the_close_look_and_no_look_from_further_renews_it():
  """THE FLAG CARRIES ITS OWN TIME (log entry 339's RD9, the review's case): a
  bin known low from 0.8 m at 0 s and then met only from 1.5 m every 100 s
  -- each such look keeping the flag, none setting it -- counts its seven
  minutes from the close look alone: at 461 s, past them and `KNEE_S` past
  its last look, it no longer counts, where 3ea6c1d7's looks from further
  began its window again each time."""
  mem = _bin_looks([(0.0, 0.8)] + [(t, 1.5) for t in (100.0, 200.0, 300.0, 400.0)])
  held = np.isin(mem.keys, _cell_keys(np.array(FACE)))
  assert held.sum() == len(FACE) and mem.low[held].all() and mem.t[held].tolist() == [400.0] * len(FACE), "premise"
  assert mem.counts(np.array(FACE), FLOOR_FREE_S - 1.0, POSE).all()
  assert not mem.counts(np.array(FACE), 400.0 + KNEE_S + 1.0, POSE).any()
  assert mem.low_t[held].tolist() == [0.0] * len(FACE)


def test_a_cell_whose_flag_ran_out_is_asked_as_a_met_one_as_of_the_walk():
  """PAST ITS SEVEN MINUTES A FLAGGED CELL IS A MET ONE (log entry 339's RD9,
  as RD1 asks that class): the bin known low from 0.8 m at 0 s and met from
  1.5 m at 400 s, asked at 425 s, counts by its newest met word as of the
  check, and not as of a walk at 465 s, `KNEE_S` past it."""
  mem = _bin_looks([(0.0, 0.8), (400.0, 1.5)])
  assert mem.low[np.isin(mem.keys, _cell_keys(np.array(FACE)))].all(), "premise"
  assert mem.counts(np.array(FACE), 425.0, POSE).all()
  assert not mem.counts(np.array(FACE), 425.0, POSE, now=465.0).any()


def test_a_close_look_sets_the_flags_time_afresh():
  """A CLOSE LOOK RENEWS IT (log entry 339's RD9): the same bin looked at
  from 0.8 m again at 300 s counts to 720 s -- and no further, its last look
  from further at 400 s renewing nothing (3ea6c1d7 counted it to 820 s)."""
  mem = _bin_looks([(0.0, 0.8), (100.0, 1.5), (200.0, 1.5), (300.0, 0.8), (400.0, 1.5)])
  held = np.isin(mem.keys, _cell_keys(np.array(FACE)))
  assert held.sum() == len(FACE) and mem.low[held].all(), "premise"
  for t, counts in ((461.0, True), (300.0 + FLOOR_FREE_S - 1.0, True), (300.0 + FLOOR_FREE_S + 1.0, False)):
    assert mem.counts(np.array(FACE), t, POSE).tolist() == [counts] * len(FACE), t
  assert mem.low_t[held].tolist() == [300.0] * len(FACE)


def test_a_restore_keeps_the_flags_time():
  """THE FLAG'S TIME RIDES A SAVE (log entry 339's RD9): restored, a bin
  known low from a close look at 300 s and met from further at 400 s counts
  as it did -- at 461 s and to 720 s, no further, never from the look from
  further -- and a save from before the flag's time knows no cell low."""
  mem = _bin_looks([(0.0, 0.8), (300.0, 0.8), (400.0, 1.5)])
  state, arrays = mem.kept_state()
  back = FloorMemory()
  back.restore_kept(state, arrays)
  for t in (461.0, 719.0, 721.0):
    want = [t < 300.0 + FLOOR_FREE_S] * len(FACE)
    assert back.counts(np.array(FACE), t, POSE).tolist() == mem.counts(np.array(FACE), t, POSE).tolist() == want, t
  assert np.array_equal(back.low_t, mem.low_t) and np.array_equal(back.low, mem.low)
  old = FloorMemory()
  old.restore_kept(state, {k: v for k, v in arrays.items() if k != "floorLowT"})
  assert old.met.any() and not old.low.any()


def test_a_walks_look_taken_leaning_waits_for_a_level_one_and_at_its_bound_asks_its_memory(
    bare, monkeypatch):
  """A walk's look its memories did not keep (off level) is taken again,
  standing, until one is level -- then that look judges it, its memory never
  asked -- or until `STEP_LEVEL_WAIT_S`: then its memory is asked, and one
  that does not hold the way refuses it ("unseenWalk")."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  look, leaning, asked = mi._camera_look, [], []

  def lean():
    look()
    if leaning:
      leaning.pop()
      mi.look_folded = False
  monkeypatch.setattr(mi, "_camera_look", lean)
  monkeypatch.setattr(b, "_remembered",
                      lambda *a, **kw: asked.append(float(b._d.time)) or {"by": "unseen", "m": 0.25})
  leaning[:] = [1, 1, 1]
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "stepped" and not leaning and not asked
  leaning[:] = [1] * 1000
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk" and rep["keptOff"]["m"] == 0.25
  assert len(asked) == 1 and STEP_LEVEL_WAIT_S - 0.01 <= asked[0] - t0
  assert float(b._d.time) - t0 <= STEP_LEVEL_WAIT_S + 2.0


def _leans(b, monkeypatch, gone=(), met=()) -> list:
  """`b` where it starts, its IMU reading it off level from now on (`level`:
  none of its frames is kept), over floor its memory holds seen free but for
  the cells at `gone`, and a low thing met at `met` (floor points from its
  pelvis); its wait for a level look one more look long. Returns the walks
  its row marks (`lean_walks`)."""
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  x, y, yaw = (float(v) for v in mi.pose)
  c, s = math.cos(yaw), math.sin(yaw)

  def laid(pts):
    q = np.reshape(np.asarray(pts, dtype=float), (-1, 2))
    return np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], axis=1)
  t = float(b._d.time)
  mem = _mem((_without(DISC + (x, y), laid(gone)), False, t), (laid(met), True, t))
  mem.seen = mi.odo.corrected.copy()
  monkeypatch.setattr(mi, "seen_floor", mem)
  monkeypatch.setattr(mi, "lean_walks", [])
  monkeypatch.setattr(mi, "level", lambda: False)
  monkeypatch.setattr(B, "STEP_LEVEL_WAIT_S", DEPTH_PERIOD)
  return mi.lean_walks


def _never(what):
  def asked(*a, **kw):
    raise AssertionError(what)
  return asked


def test_a_step_whose_every_look_leans_goes_where_its_memory_holds_the_way(bare, monkeypatch):
  """A LOOK TAKEN LEANING IS NO LOOK (#837; SimNotes, "A step whose every
  look leans"): its wait out, the walk is asked of its memory of the floor --
  straight ahead, to the side, and each half of a split step -- and never of
  that look, and the flight's row marks each (`leanWalks`)."""
  b = bare
  acts = _leans(b, monkeypatch)
  monkeypatch.setattr(b, "_unseen", _never("a leaning look was taken at its word"))
  for way, degs in (((0.2, 0.0), [0.0]), ((0.0, 0.2), [90.0]), ((0.05, -0.1), [0.0, -90.0])):
    acts.clear()
    rep = b.run(b.step_routine(*way, 0.0))
    assert rep["why"] == "stepped", (way, rep)
    assert [(a["deg"], a["m"]) for a in acts] == [(d, None) for d in degs], (way, acts)
  assert b.lean_walks == acts and b.lean_walks is not acts, "a copy"


def test_a_step_whose_every_look_leans_is_refused_where_its_memory_does_not_hold_the_way(bare, monkeypatch):
  """...and where that memory does not hold a cell of the way, 0.45 m on, it
  is refused there, in the same words as at any look, whatever the leaning
  look saw; the row has how far on."""
  b = bare
  acts = _leans(b, monkeypatch, gone=[(0.45, y) for y in np.arange(-0.1, 0.101, CELL)])
  monkeypatch.setattr(b, "_unseen", lambda *a, **kw: None)
  at = b.true_pose()
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk", rep
  assert steps.STEP_KEPT_OFF["unseenWalk"].format(**rep["keptOff"]) == (
    "your step stopped before walking on: the look your depth camera took where you stood had not "
    "seen all of the way you would walk")
  ahead = 0.45 - b.mission.head_origin()[0]
  assert [a["deg"] for a in acts] == [0.0] and acts[0]["m"] == pytest.approx(ahead, abs=2 * CELL), acts
  assert rep["keptOff"]["m"] == acts[0]["m"]
  assert math.dist(at[:2], b.true_pose()[:2]) < 0.03


def test_a_step_whose_every_look_leans_stops_at_a_thing_its_memory_holds(bare, monkeypatch):
  """...and the walk it lets go, straight ahead, keeps off what that memory
  met as it was judged (`_Room(keep=)`), its knees' memory holding none."""
  b = bare
  acts = _leans(b, monkeypatch, met=[(0.5, y) for y in np.arange(-0.1, 0.101, CELL)])
  monkeypatch.setattr(b.mission.knee, "near", lambda *a, **kw: np.zeros((0, 2)))
  at = b.true_pose()
  rep = b.run(b.step_routine(0.6, 0.0, 0.0))
  assert acts and acts[0]["m"] is None and "shown" not in acts[0], acts
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "low" and rep["keptOff"]["keepM"] == STEP_LOW_M, rep
  assert 0.1 < math.dist(at[:2], b.true_pose()[:2]) < 0.5 - STEP_LOW_M + 0.05


#: A box 0.4 m tall across the way, its face 0.65 m ahead of the start.
STOOL = '<geom name="stool" type="box" pos="0.75 0 0.2" size="0.1 0.3 0.2"/>'


@pytest.mark.parametrize("scenery, face, by, keep_m", [
  (STOOL, 0.65, "low", STEP_LOW_M), (SHELF.replace('pos="1.2 ', 'pos="0.9 '), 0.7, "head", STEP_WALL_M)],
  ids=["stool", "shelf"])
def test_a_step_whose_every_look_leans_stops_at_what_that_look_shows(monkeypatch, scenery, face, by, keep_m):
  """WHAT A LEANING LOOK SHOWS CAN ONLY STOP THE WALK (#837's review of
  7af21847; `HumanoidMission.look_shows`, `_Room._shown`): a box come into its
  way since its last level frame, and a shelf last seen past its arms'
  memory's minute, each in no memory, stop the walk its memory of the floor
  lets go as near as a level look's does, said the same way, and the row says
  that look did. No memory learns of either."""
  b = _floor_body(scenery=scenery)
  mi = b.mission
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  ends = []
  for leaning in (False, True):
    if leaning:
      acts = _leans(b, monkeypatch)
      mi.knee.forget()
      mi.swing.forget()
    rep = b.run(b.step_routine(face - 0.1, 0.0, 0.0))
    assert rep["why"] == "blocked" and rep["keptOff"]["by"] == by and rep["keptOff"]["keepM"] == keep_m, (leaning, rep)
    ends.append(face - b.true_pose()[0])
    assert rep["keptOff"]["m"] == pytest.approx(ends[-1], abs=0.08), (leaning, ends, rep)
  assert ends[1] == pytest.approx(ends[0], abs=0.04), ends
  assert [(a["m"], a["shown"]["by"]) for a in acts] == [(None, by)], acts
  assert not len(mi.knee.pts) and not len(mi.swing.pts), "a memory learned of it"


def test_a_level_look_and_every_other_step_are_judged_as_before(bare, monkeypatch):
  """Only a leaning look is no look: a walk ahead whose look is level is that
  look's alone to judge, to the last digit; one with its plug in is refused
  at a leaning look, and the way back in goes unseen; and with a LIDAR none
  is taken. None of these asks its memory; and none, nor a sidestep whose
  look is level, is in the row."""
  b = bare
  acts = _leans(b, monkeypatch)
  monkeypatch.setattr(b.mission, "look_shows", _never("what its look shows was asked"))
  monkeypatch.setattr(b, "_remembered", _never("its memory was asked"))
  with monkeypatch.context() as m:
    m.setattr(b, "charging", lambda: True)
    rep = b.run(b.step_routine(0.2, 0.0, 0.0))
    assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk" and rep["keptOff"]["m"] == 0.0, rep
    m.setattr(b.mission, "plugged_by", "dock")
    assert b.run(b.step_routine(-0.2, 0.0, 0.0, way_in=True))["why"] == "stepped"
  monkeypatch.setattr(b.mission, "level", lambda: True)
  asked, word = [], [{"by": "unseen", "m": 0.123456789}, None]
  monkeypatch.setattr(b, "_unseen", lambda *a, **kw: asked.append((a, kw)) or word.pop(0))
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseenWalk", "m": 0.123456789}, rep
  assert b.run(b.step_routine(0.2, 0.0, 0.0))["why"] == "stepped"
  assert asked == [((1.0, 0.0, 0.2 + STEP_V * STEP_STOP_S + STEP_WALL_M), {})] * 2
  # ...and one past what a level look sees is its memory's, as ever, no lean
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: None)
  assert b.run(b.step_routine(0.0, 0.1, 0.0))["why"] == "stepped"
  assert acts == []
  lidar = _floor_body(sensors="lidar")
  lidar.start_at(0.0, 0.0, 0.0)
  lidar.run(lidar.hold_routine(0.3))
  monkeypatch.setattr(lidar.mission, "level", lambda: False)
  for name in ("_remembered", "_look_routine", "_unseen"):
    monkeypatch.setattr(lidar, name, _never(f"{name} with a LIDAR"))
  assert lidar.run(lidar.step_routine(0.2, 0.0, 0.0))["why"] == "stepped" and lidar.lean_walks == []


@pytest.mark.parametrize("off_deg, goes", [(2.4, True), (3.0, True), (9.8, True), (14.0, False)],
                         ids=["a left turn's", "its most", "a caught hand's most", "hung by an arm"])
def test_a_leaning_look_asks_its_memory_but_not_while_the_body_hangs_by_an_arm(bare, monkeypatch, off_deg, goes):
  """⚠ A TRUNK PULLED OFF THE POSTURE ITS LEGS HOLD IS NO LEAN (`maps`, 12 deg;
  SimNotes, "Hung by an arm"): its legs step on the spot and are counted, and the
  step would say it had gone. Its walk is refused at its look, its memory never
  asked and the row not marked. The lean a turn to the left leaves (2.4-3 deg), and
  the most that 20 steps with a caught hand had (9.8), ask that memory as ever."""
  b = bare
  acts = _leans(b, monkeypatch)
  monkeypatch.setattr(b.mission, "_held_pitch", lambda: math.radians(off_deg))
  if not goes:
    monkeypatch.setattr(b, "_remembered", _never("its memory was asked as it hung"))
  at = b.true_pose()
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  if goes:
    assert rep["why"] == "stepped" and [(a["deg"], a["m"]) for a in acts] == [(0.0, None)], (rep, acts)
  else:
    assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseenWalk", "m": 0.0}, rep
    assert acts == [] and math.dist(at[:2], b.true_pose()[:2]) < 0.03


class _Shown(_Legs):
  """...and holding at its knees' and at its head's height what is given it,
  from where it starts: (ahead, left), and for the head's whether it stands at
  `OVER_Z` and up; its head `head` (ahead, left) of its pelvis, its heading
  `yaw` as it starts."""

  def __init__(self, low=(), high=(), head=(0.0, 0.0), yaw=0.0):
    super().__init__()
    self.head, self.yaw0 = head, yaw
    self.pose[2] = yaw
    self.knee = KneeMemory()
    self.knee.pts, self.knee.t = self.world(low, 2), np.zeros(len(low))
    self.sensors, self.net, self.head_kept, self.data = "cameras", False, [], types.SimpleNamespace(time=0.0)
    self.high = self.world(high, 3)
    self.look_scan()

  def world(self, pts, n):
    """Points from where it starts on its world's floor plan."""
    q, c, s = np.reshape(np.array(pts, dtype=float), (-1, n)), math.cos(self.yaw0), math.sin(self.yaw0)
    return np.column_stack((q[:, :2] @ np.array([[c, s], [-s, c]]), q[:, 2:]))

  def look_scan(self):
    c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
    q = (self.high[:, :2] - self.pose[:2]) @ np.array([[c, -s], [s, c]]) - self.head
    self.over_returns = (self.data.time, np.arctan2(q[:, 1], q[:, 0]), np.hypot(q[:, 0], q[:, 1]), self.head)

  def tall_seen(self):
    return self.high[:, 2] > 0.0

  def head_origin(self):
    return self.head


def _goes(mi, keep, way=(0.0, 1.0), far=1.0, turn_at=None, later=None,
          carry=0.05) -> tuple[float, str | None, str | None]:
  """How far a walk `way` goes, a centimeter at a time, before its room stops
  it, its stride's `carry` walked, m (`far`: it never did), and by what
  (`kept`'s, and which of its leaning look's); `later` (step, points): what a
  frame of the walk shows at its head's height."""
  room = B._Room(mi, *way, 0.0, 0.0, {"corrected": mi.odo.corrected.copy(), **{k: mi.world(v, 2) for k, v in keep.items()}})
  for i in range(int(round(far / 0.01))):
    if later is not None and later[0] == i:
      mi.high = mi.world(later[1], 3)
      mi.data.time += 1.0
      mi.look_scan()
    got = room.kept(carry, i * 0.01)
    if got is not None:
      # ...its settle's scan first, as its report is read
      mi.data.time += 1.0
      mi.look_scan()
      assert room.now(got["by"]) == pytest.approx(got["m"], abs=0.011), "what its report says"
      return i * 0.01 + carry, got["by"], room.shown_by
    if turn_at == i:
      mi.correct(-0.05, 0.0, math.radians(20.0))
    mi.walk(0.01 * way[0], 0.01 * way[1])
  return far, None, room.shown_by


def test_what_a_leaning_look_shows_is_counted_with_what_it_remembers_and_only_stops_a_walk():
  """ONE START FOR BOTH, AS AFTER A LEVEL LOOK: along a counter 0.19 m off,
  which its memory holds beside it, a walk goes on past what the look shows
  further along; judged from a start of its own it stopped as it came abreast,
  where a level look's goes. ⚠ What its memory alone would stop at still stops
  it, however near the look shows a thing beside it. A wall at `OVER_Z` and up
  has a start of its own, as a level look's, past a board begun beside."""
  beside, on = [(0.19, a / 50) for a in range(-10, 11)], [(0.19, a / 50) for a in range(20, 60)]
  shown = {"low": np.array(on)}
  assert _goes(_Shown(low=beside), shown) == (1.0, None, None)
  far, by, k = _goes(_Shown(), shown)
  assert (by, k) == ("low", "low") and 0.3 < far < 0.4, "premise: those points alone stop it"
  # ...its memory's box in the way, 0.5 m on, and the look's thing by its foot
  box, foot = [(a / 50, 0.5) for a in range(-3, 4)], np.array([(0.1, a / 50) for a in range(0, 5)])
  alone = _goes(_Shown(low=box), {})
  assert alone[1:] == ("low", None) and alone[0] == pytest.approx(0.5 - STEP_LOW_M, abs=0.011)
  assert _goes(_Shown(low=box), {"low": foot}) == alone
  # ...at its head's: a board it is begun 0.2 m beside, a wall it leads to
  board, wall = [(0.2, a / 50, 0.0) for a in range(-10, 40)], np.array([(a / 50, 0.8) for a in range(-10, 11)])
  assert _goes(_Shown(high=board), {"high": wall, "tall": np.zeros((0, 2))})[1] == "head", "premise: 0.18 m off it"
  far, by, k = _goes(_Shown(high=board), {"high": wall, "tall": wall})
  assert (by, k) == ("head", "tall") and far == pytest.approx(0.8 - STEP_WALL_M, abs=0.011)
  far, by, k = _goes(_Shown(), {"high": wall, "tall": np.zeros((0, 2))})
  assert (by, k) == ("head", "high") and far == pytest.approx(0.8 - STEP_WALL_M, abs=0.011)
  # ...and two points its memory holds make, with one the look shows, the three a
  # stop asks for (`STEP_NEAREST`), the memory's laid as far on as it has walked
  two, one = np.array([(0.0, 0.6), (0.02, 0.6)]), np.array([(-0.02, 0.6)])
  for k, keep, tall in (("low", STEP_LOW_M, 0.0), ("high", STEP_WALL_M, 0.0), ("tall", STEP_WALL_M, 1.0)):
    holds = {"low": two} if k == "low" else {"high": np.column_stack((two, (tall, tall)))}
    assert _goes(_Shown(**holds), {})[1] is None and _goes(_Shown(), {k: one})[1] is None, "premise: neither is three"
    far, _, by = _goes(_Shown(**holds), {k: one})
    assert by == k and far == pytest.approx(0.6 - keep, abs=0.011), (k, far)
  # ...and the walk's start holds for a board its first level frame shows it, 0.26 m
  # off (`_shown_near`): its memory's own, read only there, lets it go nearer
  near = [(a / 50, 0.46, 0.0) for a in range(-3, 4)]
  own, walks = (_goes(_Shown(), k, later=(20, near), carry=0.01) for k in ({}, {"high": wall, "tall": wall}))
  assert own[0] > 0.225 and walks == (pytest.approx(0.21), "head", "high"), (own, walks)


def test_what_a_leaning_look_shows_rides_the_legs_through_a_correction_of_its_belief():
  """...and it is held as the rest is (`_Room._hold`): a correction of its
  belief by 5 cm and 20 deg in mid-walk leaves the stop where the thing stands
  against the body -- against its head, at its head's height, 5 cm behind its
  pelvis or ahead of it as it leans."""
  across = np.array([(0.6, a / 50) for a in range(-3, 4)])
  for k in ("low", "high", "tall"):
    for turn_at, head, yaw in ((None, -0.05, 2.0), (10, 0.05, 0.0)):
      far, by, shown = _goes(_Shown(head=(head, 0.0), yaw=yaw), {k: across}, way=(1.0, 0.0), turn_at=turn_at)
      keep = STEP_LOW_M if k == "low" else STEP_WALL_M + head
      assert shown == k and far == pytest.approx(0.6 - keep, abs=0.011), (k, turn_at, far)
