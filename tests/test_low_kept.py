"""WHAT A ROBOT WITH NO LIDAR KNOWS STANDS LOW STAYS KNOWN THROUGH A FRAME THAT
READS ITS CELL FREE (#837): `FloorMemory.fold`'s flag, unless that frame saw
the floor bare there, and the record of where that let a step go
(`Body.low_kept`). Each clause by made-up pictures folded straight into a
memory, or a direct call. docs/SimNotes.md, "A low thing read free beside
itself", has the story."""

import math

import numpy as np
import pytest

from pluggybot.humanoid import body as B
from pluggybot.humanoid.body import STEP_LOW_M, seen_before
from pluggybot.humanoid.mission import (_RING, FLOOR_FREE_S, KNEE_S, KNEE_Z, LOW_MIN_Z, STEP_SEEN_CELL_M,
                                        STEP_SEEN_TOL_M, FloorMemory, _cell_centres, _cell_keys,
                                        _ring_at, _seen_past)
from test_step_floor import BIN, POSE, _bin, _counter_picture, _floor_body, _mem, _points
from test_step_look import _picture

#: Three cells of a bin's near face, its middle's and 15 cm either side, and
#: where the robot stands 0.6 m from it -- its head height over them in the
#: picture -- and 1.4 m, that height over the picture.
FACE = np.array([(1.4, y) for y in (-0.15, 0.0, 0.15)])
NEAR, FAR = (0.8, 0.0, 0.0), POSE


def _held(mem, xy=FACE) -> list[str]:
  """What the memory holds in the cells of `xy`: "free", "met", or "none"."""
  k = _cell_keys(np.asarray(xy, dtype=float))
  at = _ring_at(k)
  return ["none" if mem._key[a] != q else "met" if mem._met[a] else "free" for a, q in zip(at, k)]


def _known_low_at_0() -> FloorMemory:
  mem = FloorMemory()
  mem.fold(_bin(0.6), 0.0, NEAR, POSE)
  assert mem.low[np.isin(mem.keys, _cell_keys(FACE))].all(), "premise: known low from 0.6 m"
  return mem


#: What frees the face's cells with the bin still there: its face met 2 cm
#: past them, or a thin-walled bin seen from 0.35 m, whose rays pass over it
#: 0.45-0.60 m up and meet nothing at its knees by them -- the picture, and
#: from where.
def _thin(face_x: float):
  return _counter_picture(face_x, top=0.45, deep=0.01, half=0.2)


BESIDE, OVER = (_bin(0.62), NEAR), (_thin(0.35), (1.05, 0.0, 0.0))


def _nearest_knee(pic, pose, xy) -> float:
  p = pic.points[(pic.points[:, 2] >= LOW_MIN_Z) & (pic.points[:, 2] <= KNEE_Z), :2] + pose[:2]
  return float(np.min(np.hypot(*(p[None] - np.asarray(xy)[:, None]).transpose(2, 0, 1)))) if len(p) else math.inf


@pytest.mark.parametrize("how", ("beside", "over"))
def test_a_low_thing_read_free_with_it_still_there_is_low_when_met_again(how):
  """A BIN KNOWN LOW, ITS CELLS THEN WRITTEN FREE BY A FRAME THAT MET IT 2 CM
  BESIDE THEM, OR WHOSE RAYS PASSED OVER ITS TOP, and met again from where its
  head height is out of the picture: known low still, as of the frame that
  knew it -- neither the free word nor the new met one renews it -- so it
  counts until seven minutes from THAT, where it counted a minute from the
  last (the clear's step toward its bin, refused in 12 of 180 flights: in five
  of the six looked at, over one such cell)."""
  pic, pose = BESIDE if how == "beside" else OVER
  mem = _known_low_at_0()
  mem.fold(pic, 50.0, pose, POSE)
  assert _held(mem) == ["free"] * 3, "premise: written free"
  near = _nearest_knee(pic, pose, FACE)
  assert near < STEP_SEEN_TOL_M if how == "beside" else near > STEP_SEEN_TOL_M + 0.01, near
  assert not mem.met[np.isin(mem.keys, _cell_keys(FACE))].any() and not mem.low[
    np.isin(mem.keys, _cell_keys(FACE))].any(), "a free cell is no low thing until it is met"
  mem.fold(_bin(1.4), 100.0, FAR, POSE)
  held = np.isin(mem.keys, _cell_keys(FACE))
  assert mem.met[held].all() and mem.low[held].all() and mem.low_t[held].tolist() == [0.0] * 3
  for t, counts in ((100.0 + KNEE_S + 1.0, True), (FLOOR_FREE_S - 1.0, True), (FLOOR_FREE_S + 1.0, False)):
    assert bool(mem.counts(FACE, t, POSE).all()) is counts, t
    assert bool(mem.counts(FACE, t, POSE).any()) is counts, t
  assert not mem.counts(FACE, 100.0 + KNEE_S + 1.0, POSE, plain=True).any(), "without the rule: a minute"


@pytest.mark.parametrize("yaw", (0.0, math.pi / 2), ids=("ahead", "turned"))
def test_floor_seen_bare_takes_the_flag_from_a_cell_already_read_free_too(yaw):
  """THE BIN TAKEN AWAY: its cells read free beside it first, then its floor
  seen bare; a bin met there later is met as for the first time (the pinned
  test in `test_step_floor.py` has the same for a cell never read free).
  Facing along the map's axis, and a quarter turn from it."""
  c, s = math.cos(yaw), math.sin(yaw)
  face, near, far = FACE @ np.array([[c, s], [-s, c]]), (0.8 * c, 0.8 * s, yaw), (0.0, 0.0, yaw)
  mem = FloorMemory()
  mem.fold(_bin(0.6), 0.0, near, POSE)
  assert mem.low[np.isin(mem.keys, _cell_keys(face))].all(), "premise: known low from 0.6 m"
  mem.fold(BESIDE[0], 50.0, near, POSE)
  mem.fold(_picture(), 60.0, near, POSE)
  assert _held(mem, face) == ["free"] * 3
  mem.fold(_bin(1.4), 100.0, far, POSE)
  assert _held(mem, face) == ["met"] * 3 and not mem.low.any()
  assert not mem.counts(face, 100.0 + KNEE_S + 1.0, POSE).any()


@pytest.mark.parametrize("doubt", (False, True), ids=("met", "in_doubt"))
def test_floor_seen_past_a_corner_within_the_tolerance_is_not_bare(doubt):
  """A RAY PAST THE BIN'S CORNER, 4 CM OFF IT, SAW NO BARE FLOOR: the cell
  known low keeps its flag, though its ray `LOW_MIN_Z` up went on past it --
  the corner's points in doubt (`FloorShare`) or not."""
  cell = np.array([(1.4, 0.25)])
  mem = FloorMemory()
  mem.fold(_counter_picture(0.6, top=0.45, deep=0.4, half=0.26), 0.0, NEAR, POSE)
  assert mem.low[np.isin(mem.keys, _cell_keys(cell))].all(), "premise: known low"
  pic = _bin(0.6)
  assert _seen_past(pic, cell - (0.8, 0.0), LOW_MIN_Z).all(), "premise: its ray went on past"
  assert 0.0 < _nearest_knee(pic, NEAR, cell) - STEP_SEEN_CELL_M / 2 < STEP_SEEN_TOL_M, "premise: a corner by it"
  mem.fold(pic, 50.0, NEAR, POSE, doubt=np.full(len(pic.points), doubt))
  assert _held(mem, cell) == ["free"]
  mem.fold(_points([(1.4, 0.25, 0.3)]), 100.0, FAR, POSE)
  assert mem.low[np.isin(mem.keys, _cell_keys(cell))].all()


@pytest.mark.parametrize("between", ("beside", None), ids=("read_free_between", "never_read_free"))
def test_a_tall_thing_where_the_low_one_stood_is_low_only_until_its_head_height_is_met(between):
  """SOMETHING TALL PUT WHERE THE BIN STOOD, no frame having seen the floor
  bare between. Met with its head height in the picture, it is no low thing
  from then on, though its cells read free before (a point at `OVER_Z` within
  `STEP_SEEN_TOL_M` takes a free cell's flag too). ⚠ Met only with that height
  out of the picture, it is taken for the bin until the bin's own flag runs
  out -- the same answer as for cells no frame read free between (log entry
  339's RD9), and kept off `STEP_LOW_M` as any met thing."""
  for seen_tall in (True, False):
    mem = _known_low_at_0()
    if between:
      mem.fold(BESIDE[0], 50.0, NEAR, POSE)
    if seen_tall:
      # ...a wall's face 2 cm before the cells, from 0.6 m: a point at the
      # head's height within the tolerance, none in the cells themselves
      mem.fold(_points([(0.58, y, 1.2) for y in (-0.15, 0.0, 0.15)]), 60.0, NEAR, POSE)
      assert _held(mem) == ["free" if between else "met"] * 3, "premise: the cells keep their word"
    mem.fold(_picture(wall_x=1.4), 100.0, FAR, POSE)
    held = np.isin(mem.keys, _cell_keys(FACE))
    assert mem.met[held].all() and bool(mem.low[held].all()) is bool(mem.low[held].any()) is not seen_tall
    assert bool(mem.counts(FACE, 100.0 + KNEE_S + 1.0, POSE).all()) is not seen_tall
    assert not mem.counts(FACE, FLOOR_FREE_S + 1.0, POSE).any()


@pytest.mark.parametrize("lost", ("forgot", "jumped", "out_of_reach", "restored_old"))
def test_a_free_cells_flag_goes_with_all_it_remembers(lost):
  """A FREE CELL'S FLAG IS NO LONGER-LIVED THAN ITS WORD: forgotten with the
  floor (a fall, new drivers, a lost grip, `forget`), where the belief jumped,
  where the robot went out of reach -- and its place in the ring taken by the
  floor 6.4 m on says nothing of that floor. A save from before the rule
  holds none on a free cell."""
  mem = _known_low_at_0()
  mem.fold(BESIDE[0], 50.0, NEAR, POSE)
  dx, corrected = 0.0, POSE
  if lost == "forgot":
    mem.forget()
  elif lost == "jumped":
    corrected = (0.5, 0.0, 0.0)
  elif lost == "out_of_reach":
    dx = _RING * STEP_SEEN_CELL_M
  else:
    state, arrays = mem.kept_state()
    arrays = {**arrays, "floorLow": arrays["floorLow"] & arrays["floorMet"]}
    arrays.pop("floorOutlived")
    mem.restore_kept(state, arrays)
  there = FACE + (dx, 0.0)
  assert (_ring_at(_cell_keys(there)) == _ring_at(_cell_keys(FACE))).all(), "premise: the same places of the ring"
  # ...its cells there read free with a thing beside them, never known low
  mem.fold(BESIDE[0], 60.0, (dx + NEAR[0], 0.0, 0.0), corrected)
  assert _held(mem, there) == ["free"] * 3
  mem.fold(_bin(1.4), 100.0, (dx, 0.0, 0.0), corrected)
  assert _held(mem, there) == ["met"] * 3 and not mem.low[np.isin(mem.keys, _cell_keys(there))].any()
  assert not mem.counts(there, 100.0 + KNEE_S + 1.0, corrected).any()


def test_a_restart_keeps_a_free_cells_flag_its_time_and_that_it_outlived_a_free_word():
  """A SAVE CARRIES THE FLAG OF A CELL READ FREE (`floorLow`, no longer only a
  met one's), as of its own time: restored, the bin met again is known low
  until the same second; and that its flag outlived a free word, so the row
  still says where the rule let a step go."""
  mem = _known_low_at_0()
  mem.fold(BESIDE[0], 50.0, NEAR, POSE)
  other = FloorMemory()
  other.restore_kept(*mem.kept_state())
  for m in (mem, other):
    m.fold(_bin(1.4), 100.0, FAR, POSE)
    k = np.isin(m.keys, _cell_keys(FACE))
    assert m.low[k].all() and m.low_t[k].tolist() == [0.0] * 3
    assert m.counts(FACE, FLOOR_FREE_S - 1.0, POSE).all() and not m.counts(FACE, FLOOR_FREE_S + 1.0, POSE).any()
  again = FloorMemory()
  again.restore_kept(*other.kept_state())
  for m in (mem, other, again):
    assert np.isin(_cell_keys(FACE), _cell_keys(m.outlived(200.0))).all()
    assert not m.counts(FACE, 200.0, POSE, plain=True).any()


def test_the_rule_moves_the_flag_alone_and_no_word():
  """ALL ELSE THE MEMORY HOLDS IS AS WITHOUT THE RULE, frame for frame: each
  cell's word, its time, the points met, how low they stood -- and asked
  `plain`, it answers as were a free word to take the flag, which is what a
  row's record says the step would have been told. With points in doubt too:
  a cell whose met word no longer counts but by a flag that outlived a free
  word is written free as before."""
  def folded(rng, pose, x):
    pic = [_bin, _thin][int(rng.integers(2))](x)
    if rng.random() < 0.2:
      pic = _picture(wall_x=x)
    doubt = np.zeros(len(pic.points), dtype=bool)
    if rng.random() < 0.5:
      doubt = (pic.points[:, 2] < 0.3) & (rng.random(len(pic.points)) < 0.5)
    return pic, doubt

  rng = np.random.default_rng(7)
  # ...known low, read free beside itself, then met twice from afar
  frames = [(0.0, NEAR, _bin(0.6), None), (50.0, NEAR, _bin(0.62), None), (54.0, FAR, _bin(1.4), None),
            (55.0, FAR, _bin(1.4), None)]
  # ...the revived cells' met word 62 s old, a frame frees them with a point in doubt by them
  low = _bin(0.62)
  frames.append((117.0, NEAR, low, low.points[:, 2] < BIN["top"] + 0.1))
  for i in range(24):
    x = float(rng.uniform(0.3, 1.3))
    pose = (1.4 - x, float(rng.uniform(-0.1, 0.1)), 0.0)
    frames.append((130.0 + 21.0 * i, pose, *folded(rng, pose, x + float(rng.normal(0.0, 0.02)))))
  mem, was = FloorMemory(), FloorMemory()
  seen = 0
  for t, pose, pic, doubt in frames:
    doubt = np.zeros(len(pic.points), dtype=bool) if doubt is None else doubt
    for m in (mem, was):
      m.fold(pic, t, pose, POSE, doubt=doubt)
    # ...without the rule: a free word takes the flag
    was._low[~was._met] = False
    held = was._key >= 0
    assert np.array_equal(mem._key, was._key) and np.array_equal(mem.pts, was.pts), t
    for of in ("_t", "_met", "_z"):
      assert np.array_equal(getattr(mem, of)[held], getattr(was, of)[held]), (of, t)
    cells = _cell_centres(was.keys)
    for later in (0.0, KNEE_S + 1.0, 200.0, FLOOR_FREE_S - 100.0):
      plain, counts = (m.counts(cells, t + later, POSE, **kw) for m, kw in ((was, {}), (mem, {})))
      assert np.array_equal(mem.counts(cells, t + later, POSE, plain=True), plain), (t, later)
      assert (counts | ~plain).all(), "the rule only adds what counts"
      only = _cell_keys(mem.outlived(t + later))
      assert np.array_equal(np.sort(only), np.sort(was.keys[counts & ~plain])), (t, later)
      assert np.array_equal(mem.met_points(t + later, POSE, plain=True), was.met_points(t + later, POSE))
      seen += len(only)
  assert seen > 100, "premise: flags that outlived a free word, often"


def _all_seen_free() -> FloorMemory:
  """Floor seen free at 0 s, 1.8 m ahead of the pelvis and to its left, 1 m
  behind it and to its right."""
  free = np.stack([a.ravel() for a in np.meshgrid(*[np.arange(-1.0, 1.8, STEP_SEEN_CELL_M)] * 2)], axis=1)
  return _mem((free, False, 0.0))


def _low_thing(mem, cell) -> int:
  """...and a thing met then in one `cell`, known low by a flag that outlived
  a free word: its place in the ring."""
  mem.pts = np.array([cell], dtype=float)
  at = _ring_at(_cell_keys(mem.pts))[0]
  mem._met[at] = mem._low[at] = mem._outlived[at] = True
  return at


def test_a_step_whose_way_none_of_them_lies_by_is_judged_and_walked_as_without_the_rule():
  """THE ROW IS SILENT ONLY WHERE THE RULE HAD NO PART: wherever one such cell
  lies for which the judgement answers otherwise, or for which its walk would
  keep off otherwise (`_Room`: the point its way is cut at, and any
  `STEP_LOW_M` and more than a hand's breadth round its pelvis's way), it is
  counted by the way -- and one 0.45 m beside it is not. Without the rule it
  answers as with that flag gone. Facing along the map's axis, and turned."""
  walk, pelvis, head, t = 0.5, (0.0, 0.0), (0.08, 0.0), 100.0
  mem, other = _all_seen_free(), 0
  for (px, py, yaw), off in ((POSE, 0.0), ((0.25, -0.1, 0.7), 0.05)):
    for a, side in ((a, b) for a in np.arange(-0.5 + off, 1.3, 0.1) for b in np.arange(-0.5, 0.51, 0.05)):
      cell = (px + math.cos(yaw) * a - math.sin(yaw) * side, py + math.sin(yaw) * a + math.cos(yaw) * side)
      at = _low_thing(mem, cell)
      way = (mem, head, 1.0, 0.0, walk, (px, py, yaw), POSE, t, pelvis)
      keep: dict = {}
      without = seen_before(*way, plain=True)
      said = seen_before(*way, keep=keep) != without
      near = math.hypot(a - min(max(a, 0.0), walk), side) < STEP_LOW_M + 0.15
      n = B._by_the_way(mem.outlived(t), pelvis, 1.0, 0.0, walk, (px, py, yaw))
      assert n or not (said or near or keep["cut"] is not None), (a, side, yaw)
      assert not (n and abs(side) > 0.44), (a, side, yaw)
      other += said
      mem._low[at] = False
      assert seen_before(*way) == without, (a, side, yaw)
      mem._met[at] = mem._outlived[at] = False
  assert other > 50, "premise: many answer otherwise"


def test_the_body_writes_down_each_way_it_asked_with_such_a_cell_by_it(bare):
  """THE ROW'S RECORD (`Body.low_kept`): a sidestep's way asked of the floor's
  memory, a low thing by it whose flag outlived a free word: when, how many
  such cells, what the step would have been told without the rule -- refused
  at the thing, its met word 100 s old -- and what it was, let go (None); and
  so where that word's minute ends between the check and the walk it asks for
  (`now`). Nothing where the flag never crossed a free word, where the thing's
  met word still counts by itself, or where none lies by the way; and what the
  step is told is `seen_before`'s answer alone."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  mi = b.mission
  x, y, _ = (float(v) for v in mi.pose)
  now = float(b._d.time)
  try:
    for aside, only, met_ago, later, wrote in ((-0.45, True, 100.0, 0.0, 1), (-0.45, False, 100.0, 0.0, 0),
                                               (-0.45, True, KNEE_S - 5.0, 0.0, 0),
                                               (-0.45, True, KNEE_S - 5.0, 10.0, 1), (0.6, True, 100.0, 0.0, 0)):
      mi.seen_floor, mi.low_kept = _all_seen_free(), []
      mi.seen_floor.seen = mi.odo.corrected.copy()
      mi.seen_floor._t[:] = now - 100.0
      at = _low_thing(mi.seen_floor, (x, y + aside))
      mi.seen_floor._low_t[at], mi.seen_floor._t[at] = now - 200.0, now - met_ago
      mi.seen_floor._outlived[at] = only
      assert b._remembered(0.0, -1.0, 0.2, now=now + later) is None, "let go"
      assert len(b.low_kept) == wrote, (aside, only, met_ago, later)
      if wrote:
        row, = b.low_kept
        assert row == {"t": round(now, 2), "cells": 1, "without": pytest.approx(-aside, abs=0.03), "m": None}
        assert b.low_kept is not mi.low_kept, "a copy"
  finally:
    mi.seen_floor.forget()
    mi.low_kept = []


def test_a_robot_on_its_lidar_asks_none_of_it(monkeypatch):
  """THE LIDAR'S ROBOT IS AS IT WAS: it folds no frame into that memory, a
  sidestep of its own asks none, and its row holds no such field."""
  b = _floor_body(sensors="lidar")
  b.start_at(0.0, 0.0, 0.0)

  def asked(*a, **kw):
    raise AssertionError("the LIDAR's robot asked the floor's memory")
  monkeypatch.setattr(FloorMemory, "fold", asked)
  monkeypatch.setattr(FloorMemory, "counts", asked)
  monkeypatch.setattr(B, "seen_before", asked)
  assert b.run(b.step_routine(0.0, -0.1, 0.0))["why"] == "stepped"
  assert b.low_kept == []


@pytest.fixture(scope="module")
def bare():
  return _floor_body()
