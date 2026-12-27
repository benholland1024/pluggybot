"""With no LIDAR a step's walk past what its look sees goes over floor its
D435 saw before (#837): `FloorMemory` (`humanoid/mission.py`), `seen_before`
and `_past_look` (`humanoid/body.py`), `Body.lost_grip`
(`procedure/steps.py`). Each clause pinned as cheaply as it fails for the
right reason: a memory built by hand, or folded from made-up pictures, and
judged by a direct call; a body on a bare floor where the claim is about a
step. docs/SimNotes.md, "A step over floor it saw", has the story."""

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import (STEP_LEVEL_WAIT_S, STEP_LOW_M, STEP_NEARER_M, STEP_OWN_M,
                                     STEP_SEEN_HALF_M, STEP_STOP_S, STEP_V, STEP_VIEW_RAD, STEP_WALL_M,
                                     seen_before)
from pluggybot.humanoid.mission import (_DISC, FLOOR_FREE_S, FLOOR_KEEP_M, FLOOR_RING_LOW, KNEE_JUMP_M, KNEE_JUMP_RAD,
                                        KNEE_M, KNEE_S, KNEE_Z, LOW_MIN_Z, STEP_SEEN_CELL_M, STEP_SEEN_TOL_M,
                                        FloorMemory, _cell_centres, _cell_keys, _ring_at, seen_columns,
                                        wall_floor)
from pluggybot.perception.depth import MAX_Z, MIN_Z, NOISE_K, SHEET_K, DepthPicture
from pluggybot.procedure import steps
from test_hands import _Life, _stub
from test_step_look import EYE, FOCAL, SIZE, _picture, _turn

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
  """A memory of floor points' cells by groups of (points, met, time), a
  later group's word on a cell replacing an earlier's; a met group's points
  kept."""
  word: dict[int, tuple[float, bool]] = {}
  pts = []
  for points, met, t in groups:
    points = np.array(points, dtype=float).reshape(-1, 2)
    for k in _cell_keys(points):
      word[int(k)] = (float(t), bool(met))
    if met:
      pts.append(points)
  keys = np.array(sorted(word), dtype=np.int64)
  pts = np.concatenate(pts) if pts else np.zeros((0, 2))
  pts = pts[np.array([word[int(k)][1] for k in _cell_keys(pts)], dtype=bool)] if len(pts) else pts
  mem = FloorMemory()
  mem.restore_kept({"seen": [0.0, 0.0, 0.0]}, {
    "floorKeys": keys, "floorT": np.array([word[int(k)][0] for k in keys]),
    "floorMet": np.array([word[int(k)][1] for k in keys], dtype=bool), "floorPts": pts})
  return mem


def _counter_picture(face_x: float, top: float, deep: float = 0.6, half: float = math.inf
                     ) -> DepthPicture:
  """A made-up D435 picture over a bare floor with a counter across the way
  (`test_step_look._picture`'s camera): its face `face_x` m ahead of the
  pelvis, its top `top` m up, `deep` m deep, `half` m either side."""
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
  z = np.where((t >= MIN_Z) & (t <= MAX_Z), t, np.nan)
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


def test_floor_seen_free_counts_for_five_minutes_and_a_thing_met_for_one():
  """Every cell of the way seen free goes until `FLOOR_FREE_S`, then the
  first is refused; a thing met across it (its points kept) ends the way
  short of it while it counts, `KNEE_S`, and past that is a cell that no
  longer counts -- refused there, never stepped through."""
  assert (FLOOR_FREE_S, KNEE_S) == (300.0, 60.0)
  free = _corridor_cells()
  mem = _memory(free=free)
  assert _judge(mem, FLOOR_FREE_S - 0.1) is None
  assert _judge(mem, FLOOR_FREE_S + 0.1) == pytest.approx(STEP_OWN_M, abs=CELL)
  # ...its points two cells deep: the look counts a cell behind a face it met
  wall = free[(free[:, 0] > 0.39) & (free[:, 0] < 0.43)]
  mem = _memory(free=free[free[:, 0] < 0.39], met=wall)
  assert _judge(mem, KNEE_S - 0.1) is None
  assert _judge(mem, KNEE_S + 0.1) == pytest.approx(0.4, abs=1e-9)
  # ...and floor never seen is refused where it begins
  assert _judge(_memory(free=free[free[:, 0] < 0.3]), 1.0) == pytest.approx(0.3, abs=1e-9)
  assert _judge(FloorMemory(), 1.0) == pytest.approx(STEP_OWN_M, abs=CELL)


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
  it): a chair beside the way met past `KNEE_S` refuses, never seen or
  seen free past `FLOOR_FREE_S` too; met within `KNEE_S` it is `_Room`'s and
  the walk goes, and seen free since it goes. One past where the walk would
  stop is no part of it, nor one beside where it starts in place of one
  ahead."""
  assert (STEP_LOW_M, STEP_NEARER_M) == (0.20, 0.02)
  t = KNEE_S + 1.0
  # ...the pelvis 0.31 m off at the start, 0.15 abreast: refused once 0.2 off
  assert _judge(_mem((DISC, False, 0.0), (CHAIR, True, 0.0)), t, walk=STEP3) == pytest.approx(0.15)
  assert _judge(_mem((DISC, False, 0.0), (CHAIR, True, 0.0)), KNEE_S - 1.0, walk=STEP3) is None
  assert _judge(_mem((DISC, False, 0.0), (CHAIR, True, 0.0), (CHAIR, False, 10.0)), t,
                walk=STEP3) is None
  assert _judge(_mem((_without(DISC, CHAIR), False, 0.0)), 1.0, walk=STEP3) == pytest.approx(0.15)
  assert _judge(_mem((DISC, False, 100.0), (CHAIR, False, 0.0)), FLOOR_FREE_S + 1.0,
                walk=STEP3) == pytest.approx(0.15)
  # ...past the walk's end, and the walk asked on past it
  far = CHAIR + (0.3, 0.0)
  assert _judge(_mem((DISC, False, 0.0), (far, True, 0.0)), t, walk=STEP3) is None
  assert _judge(_mem((DISC, False, 0.0), (far, True, 0.0)), t, walk=STEP3 + 0.3) is not None
  # ...a thing abreast of the start, 0.12 off, stands in for no chair ahead
  beside = [(0.0, -0.125)]
  assert _judge(_mem((DISC, False, 0.0), (CHAIR, True, 0.0), (beside, True, 0.0)), t,
                walk=STEP3) == pytest.approx(0.15)


def test_a_thing_met_across_the_way_hides_nothing_a_remembered_walk_asks():
  """A box's face met within `KNEE_S` across the way ends it (its walk is
  `_Room`'s, its pelvis kept `STEP_LOW_M` off): the floor hidden behind the
  face, never seen, is asked by nobody; once the face no longer counts the
  way is refused at it."""
  box = DISC[(DISC[:, 0] >= 0.44) & (DISC[:, 0] <= 0.8) & (np.abs(DISC[:, 1]) <= 0.3)]
  face = DISC[(np.abs(DISC[:, 0] - 0.4) < 1e-9) & (np.abs(DISC[:, 1]) <= 0.3)]
  # ...the cell behind its face seen past it (the reading's tolerance), the
  # rest of the box never
  mem = _mem((_without(DISC, box), False, 0.0), (face, True, 0.0))
  assert _judge(mem, KNEE_S - 1.0, walk=STEP3) is None
  assert _judge(mem, KNEE_S + 1.0, walk=STEP3) == pytest.approx(0.4, abs=1e-9)


def test_a_remembered_walk_along_a_counter_keeps_its_distance_and_goes():
  """A counter's face 0.175 m beside the way, met past `KNEE_S` (from up
  close its D435 sees the top alone): a walk along it goes, and one slanting
  toward it 1.5 deg still goes (it comes under `STEP_NEARER_M` nearer); one
  slanting 4.7 deg comes 3 cm nearer and is refused."""
  counter = DISC[DISC[:, 1] >= 0.17]
  mem = _mem((DISC, False, 0.0), (counter, True, 0.0))
  t = KNEE_S + 1.0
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
  # belief lays the floor now, met `KNEE_S` and a second ago
  chair = np.array([(-dy, dx) for dx, dy in CHAIR])
  chair = np.stack([x + c * chair[:, 0] - s * chair[:, 1], y + s * chair[:, 0] + c * chair[:, 1]], axis=1)
  then = float(b._d.time) - KNEE_S - 1.0
  try:
    for met, refused in ((chair, True), (np.zeros((0, 2)), False)):
      mi.seen_floor = _mem((DISC + (x, y), False, then), (met, True, then))
      mi.seen_floor.seen = mi.odo.corrected.copy()
      assert b._past_look([(0.0, 0.3)], 0.0) is refused
      assert not b._past_look([(0.3, 0.0)], 0.0)
  finally:
    mi.seen_floor.forget()


def test_each_cells_newest_frame_decides():
  """A wall seen across the way and then, in a newer frame, floor seen free
  there: free counts (five minutes); floor seen free and then a thing met
  there: the thing counts, and once it no longer does the way is refused
  there -- the older free sighting never stands in for it."""
  wall, bare = _picture(wall_x=0.6), _picture()
  mem = FloorMemory()
  mem.fold(wall, 0.0, POSE, POSE)
  assert mem.met.any(), "premise: the wall's face is met"
  mem.fold(bare, 10.0, POSE, POSE)
  assert not mem.met.any(), "a face seen low and empty is free"
  assert _judge(mem, 100.0, walk=0.6) is None
  mem = FloorMemory()
  mem.fold(bare, 0.0, POSE, POSE)
  assert _judge(mem, 100.0, walk=0.6) is None, "premise: the floor alone goes"
  mem.fold(wall, 10.0, POSE, POSE)
  assert _judge(mem, 50.0, walk=0.6) is None
  assert _judge(mem, 100.0, walk=0.6) is not None


def test_a_met_word_goes_only_where_a_frame_saw_its_cell_at_the_knees():
  """FROM UP CLOSE ITS D435 SEES ONLY A COUNTER'S TOP (0.9 m, a height no
  step keeps off): a cell that holds a met word is written free only where a
  ray met or passed its column from `LOW_MIN_Z` to `KNEE_Z`, so the face met
  walking in stays met at its own age, counting or expired -- past `KNEE_S`
  a step into the counter is refused at its face, never let go over it.
  Inside `KNEE_S` the face ends the way, as before."""
  far, near = _counter_picture(0.65, 0.9, half=0.3), _counter_picture(0.25, 0.9, half=0.3)
  at = (0.4, 0.0, 0.0)
  for t_near in (10.0, KNEE_S + 5.0):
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
    if t_near < KNEE_S:
      assert _judge(mem, KNEE_S - 1.0, pose=at) is None
    assert _judge(mem, KNEE_S + 6.0, pose=at) == pytest.approx(0.25, abs=CELL)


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
  reading 0.10 m high lays no met word, and its cell keeps what it held --
  free or met at its own age, or nothing -- though the frame's rays passed
  it low; one 0.30 m high lays one. At the part's figure the 0.10 m point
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
  assert fold(sheet, far, 0.10, held=False) == ((0.0, False), False)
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
    for k in ("keys", "t", "met", "pts"):
      assert np.array_equal(getattr(got, k), getattr(mem, k)), (x, k)
    met_far |= bool((np.hypot(*(_cell_centres(mem.keys[mem.met]) - (x, 0.0)).T) > KNEE_M).any())
    for deg in (0.0, 30.0, 90.0, 180.0, -90.0):
      way = (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
      assert (_judge(got, 4.0, way=way, walk=1.0, pose=(x, 0.0, 0.0))
              == _judge(mem, 4.0, way=way, walk=1.0, pose=(x, 0.0, 0.0))), (x, deg)
  assert met_far, "premise: the wall held met past the knees' reach"
  assert not mem.met.any() and len(mem.keys), "premise: the wall dropped past its reach, floor kept"


def test_a_counters_face_met_stays_met_walked_off_past_the_knees_and_back():
  """A MET WORD DROPPED SOONER THAN FREE FLOOR LET A COUNTER'S FACE BE
  WRITTEN FREE (#837's review): met low walking in, walked more than
  `KNEE_M` off along the counter and back -- in strides and in one -- and
  seen from over its top up close, its cells still hold their met word at its
  age, its points with it: a remembered walk toward it is cut short of it
  while it counts, and refused at it after."""
  far, near = _counter_picture(0.65, 0.9, half=0.3), _counter_picture(0.25, 0.9, half=0.3)
  at = (0.4, 0.0, 0.0)
  for off, stride, t_near in ((o, st, tn) for o in (0.65 - 1.75, 0.65 - 1.95) for st in (0.05, 3.0)
                              for tn in (10.0, KNEE_S + 5.0)):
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
    pts = mem.met_points(KNEE_S - 1.0, POSE)
    assert (np.abs(pts[:, 0] - 0.65) < 0.02).sum() == n, (off, stride, t_near)
    assert _judge(mem, KNEE_S + 6.0, pose=at) == pytest.approx(0.25, abs=CELL), (off, stride, t_near)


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
  for k in ("keys", "t", "met", "pts"):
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
  """Inside `STEP_VIEW_RAD` a step never asks its memory; past it, a step
  the unplug asks (`remember` false) or one taken with its plug in is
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


def test_a_walks_look_taken_leaning_waits_for_a_level_one_and_at_its_bound_refuses(
    bare, monkeypatch):
  """A walk's look its memories did not keep (off level) is taken again,
  standing, until one is level -- then the walk goes -- or until
  `STEP_LEVEL_WAIT_S`, then refused as before ("unseenWalk")."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  look, leaning = mi._camera_look, []

  def lean():
    look()
    if leaning:
      leaning.pop()
      mi.look_folded = False
  monkeypatch.setattr(mi, "_camera_look", lean)
  leaning[:] = [1, 1, 1]
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "stepped" and not leaning
  leaning[:] = [1] * 1000
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk"
  assert STEP_LEVEL_WAIT_S - 0.01 <= float(b._d.time) - t0 <= STEP_LEVEL_WAIT_S + 2.0
