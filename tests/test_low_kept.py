"""WHAT A ROBOT WITH NO LIDAR KNOWS STANDS LOW STAYS KNOWN THROUGH A FRAME THAT
READS ITS CELL FREE (#837): `FloorMemory.fold`'s flag, unless that frame saw
the floor bare there -- and a thing met at its foot alone is as low as the
cell beside it (`FloorMemory._by_a_low_one`, from "A LOW THING MET AT ITS
FOOT ALONE" on) -- and the record of where either let a step go
(`Body.low_kept`). Each clause by made-up pictures folded straight into a
memory, or a direct call. docs/SimNotes.md, "A low thing read free beside
itself" and "A low thing met at its foot alone", has the stories. `beside=False`
asks without the second rule: a cell by its own word and flag."""

import io
import json
import math

import numpy as np
import pytest

from pluggybot.humanoid import body as B
from pluggybot.humanoid.body import STEP_LOW_M, seen_before
from pluggybot.humanoid.mission import (_RING, FLOOR_FREE_S, KNEE_S, KNEE_Z, LOW_MIN_Z, OVER_Z,
                                        STEP_SEEN_CELL_M, STEP_SEEN_TOL_M, FloorMemory, _cell_centres,
                                        _cell_keys, _ring_at, _seen_past)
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
    assert bool(mem.counts(FACE, t, POSE, beside=False).all()) is counts, t
    assert bool(mem.counts(FACE, t, POSE, beside=False).any()) is counts, t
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
    assert bool(mem.counts(FACE, 100.0 + KNEE_S + 1.0, POSE).any()) is not seen_tall, "nor by a low cell beside them"
    assert not mem.counts(FACE, FLOOR_FREE_S + 1.0, POSE, beside=False).any()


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
  assert not mem.counts(there, 100.0 + KNEE_S + 1.0, corrected, beside=False).any()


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
    for t, counts in ((FLOOR_FREE_S - 1.0, True), (FLOOR_FREE_S + 1.0, False)):
      assert m.counts(FACE, t, POSE, beside=False).tolist() == [counts] * 3, t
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
    assert np.array_equal(mem._tall, was._tall), t
    cells = _cell_centres(was.keys)
    for later in (0.0, KNEE_S + 1.0, 200.0, FLOOR_FREE_S - 100.0):
      plain, counts = (m.counts(cells, t + later, POSE, beside=False) for m in (was, mem))
      assert np.array_equal(mem.counts(cells, t + later, POSE, plain=True), plain), (t, later)
      assert (counts | ~plain).all(), "the rule only adds what counts"
      only = _cell_keys(mem.outlived(t + later))
      assert np.array_equal(np.sort(only), np.sort(was.keys[counts & ~plain])), (t, later)
      assert np.array_equal(mem.met_points(t + later, POSE, plain=True),
                            was.met_points(t + later, POSE, beside=False))
      seen += len(only)
  assert seen > 100, "premise: flags that outlived a free word, often"


# --- A LOW THING MET AT ITS FOOT ALONE ---------------------------------------

#: A cell met at its foot alone, 0.5 m ahead -- where a frame that reads
#: nothing makes no cell known low -- the one 5 cm beyond it, and a tall
#: point that lies within the tolerance of the first, not of the second (6 cm
#: and 11 cm short of their middles: `_cells_near` measures to a cell's edge).
FOOT, LENDS, TALL = (0.5, 0.0), (0.55, 0.0), (0.44, 0.0, 1.2)


def _of(mem, xy) -> int:
  return int(_ring_at(_cell_keys(np.array([xy], dtype=float)))[0])


def _says(mem, xy, t, **kw) -> bool:
  return bool(mem.counts(np.array([xy], dtype=float), t, POSE, **kw)[0])


def test_a_low_thing_the_pictures_edge_runs_through_is_low_5_cm_past_that_edge():
  """A FRAME MAY HOLD A THING'S FOOT AND NOT THE AIR OVER IT: a counter 0.6 m
  ahead, across the way, met at its foot 1.07 m to either side and known low
  0.5 m, as far as the picture holds its head's height. A minute on, its cells
  within `STEP_SEEN_TOL_M` of one known low count as long as that one's flag,
  and none beyond them -- nor once a frame from further met them all again: a
  word lent is not lent on. (The clear's step toward its bin: one cell 2.5 cm
  past the edge, met 76 s before, refused it.)"""
  y = np.arange(-40, 41) * STEP_SEEN_CELL_M
  face = np.stack([np.full(len(y), 0.6), y], axis=1)
  mem = FloorMemory()
  mem.fold(_counter_picture(0.6, top=0.45, deep=0.4), 0.0, POSE, POSE)
  assert _held(mem, face) == ["met"] * len(y), "premise: met at its foot all along"
  known = mem._low[_ring_at(_cell_keys(face))]
  edge = float(np.abs(y[known]).max())
  assert np.array_equal(known, np.abs(y) <= edge + 1e-9) and 0.4 < edge < 0.6, "premise: the picture's edge through it"
  lent = np.abs(y) <= edge + STEP_SEEN_TOL_M + 1e-9
  assert (lent & ~known).sum() == 4
  for again in (None, 30.0):
    if again:
      mem.fold(_counter_picture(1.3, top=0.45, deep=0.4), again, (-0.7, 0.0, 0.0), POSE)
      assert (mem._t[_ring_at(_cell_keys(face[lent]))] == again).all(), "premise: met again"
    met = again or 0.0
    assert mem.counts(face[lent], met + KNEE_S - 1.0, POSE).all()
    for t in (met + KNEE_S + 20.0, FLOOR_FREE_S - 1.0):
      assert np.array_equal(mem.counts(face, t, POSE), lent), (again, t)
      assert np.array_equal(mem.counts(face, t, POSE, beside=False), known), (again, t)
      on = mem.met_points(t, POSE)
      on = np.abs(on[np.abs(on[:, 0] - 0.6) < 0.01, 1])
      assert edge + STEP_SEEN_CELL_M < on.max() < edge + STEP_SEEN_TOL_M + STEP_SEEN_CELL_M, "its points too"
    assert not mem.counts(face, FLOOR_FREE_S + 1.0, POSE).any(), again
    assert np.array_equal(mem._low[_ring_at(_cell_keys(face))], known), "asked, never written"


@pytest.mark.parametrize("word", ("met", "free"))
@pytest.mark.parametrize("off, lends", (((1, 0), True), ((1, 1), True), ((0, -2), True), ((2, 1), False),
                                        ((-3, 0), False)), ids=("2.5cm", "3.5cm", "5cm", "5.6cm", "7.5cm"))
def test_a_flag_is_lent_5_cm_and_no_longer_than_it_lasts_itself(off, lends, word):
  """A CELL MET AT ITS FOOT ALONE COUNTS BY A FLAG WITHIN `STEP_SEEN_TOL_M` OF
  IT, middle to middle, met or read free since, and not past that flag's own
  seven minutes, however late the foot was met: 80 s after its foot at 4 cm,
  not at 6 -- and as of the step's judgement, whenever its walk begins
  (`now`: the turn before it takes seconds), as the flag itself. Floor seen free
  too long ago borrows none: a flag says how high a thing stands, never that
  none does."""
  cell = (FOOT[0] + off[0] * STEP_SEEN_CELL_M, FOOT[1] + off[1] * STEP_SEEN_CELL_M)
  for foot_t in (10.0, 350.0):
    mem = _mem(([cell], True, 0.0), ([FOOT], True, foot_t, False))
    mem._met[_of(mem, cell)] = word == "met"
    assert _says(mem, FOOT, foot_t + KNEE_S - 1.0), "its own minute"
    for t, still in ((foot_t + KNEE_S + 5.0, True), (foot_t + 80.0, foot_t < 300.0), (FLOOR_FREE_S - 1.0, True),
                     (FLOOR_FREE_S + 1.0, False)):
      for now in (t, t + 5.0):
        own = now - foot_t <= KNEE_S
        assert _says(mem, FOOT, t, now=now) is (own or (lends and still)), (foot_t, t, now)
        assert (_says(mem, FOOT, t, now=now, beside=False) is _says(mem, FOOT, t, now=now, plain=True)
                is own), (foot_t, t, now)
  mem._met[_of(mem, FOOT)], mem._t[_of(mem, FOOT)] = False, -100.0
  assert not _says(mem, FOOT, FLOOR_FREE_S - 1.0)


def test_a_word_lent_lasts_no_longer_than_seven_minutes_from_its_own_cells_newest_look():
  """A FLAG THAT OTHER LOOKS RENEW LENDS NOTHING TO A CELL NO FRAME HELD SINCE:
  the foot met at 10 s, its neighbour's flag renewed at 400 s and 800 s,
  counts seven minutes from 10 s, as a cell's own flag can last no longer
  without a frame that met it (it counted at 1,619 s, 27 minutes on)."""
  mem = _mem(([LENDS], True, 0.0), ([FOOT], True, 10.0, False))
  at = _of(mem, LENDS)
  for renewed in (400.0, 800.0):
    mem._t[at] = mem._low_t[at] = renewed
    assert _says(mem, LENDS, renewed + FLOOR_FREE_S - 1.0)
    for t in (10.0 + FLOOR_FREE_S - 1.0, 10.0 + FLOOR_FREE_S + 1.0, renewed + 20.0, renewed + FLOOR_FREE_S - 1.0):
      for now in (t, t + 5.0):
        assert _says(mem, FOOT, t, now=now) is (t < 10.0 + FLOOR_FREE_S), (renewed, t, now)


def test_the_record_names_a_cell_by_the_rule_that_counts_it():
  """A FLAG OF ITS OWN THAT OUTLIVED A FREE WORD counts the foot (`outlived`)
  while it lasts, and once it has run out the neighbour's does (`beside_low`):
  one or the other, never both."""
  mem = _mem(([LENDS], True, 0.0), ([FOOT], True, 10.0, False))
  at = _of(mem, FOOT)
  mem._low[at] = mem._outlived[at] = True
  for own_t, own in ((0.0, True), (-400.0, False)):
    mem._low_t[at] = own_t
    assert _says(mem, FOOT, 100.0), own_t
    for cells, named in ((mem.outlived(100.0), own), (mem.beside_low(100.0), not own)):
      assert len(cells) == named and np.allclose(cells, FOOT), own_t


@pytest.mark.parametrize("when", ("before", "with", "after"))
def test_a_cell_a_tall_point_was_met_by_counts_by_no_neighbours_flag(when):
  """SOMETHING TALL BY A LOW THING'S SIDE: a point at `OVER_Z` and up within
  `STEP_SEEN_TOL_M` of a foot, in a frame before the one that met that foot,
  in it or after it, takes what flag that cell had -- and the cell 5 cm beyond
  it, itself 11 cm off that point, stays known low and lends it no word: a
  wall's foot is not low for the bin that stands against it."""
  foot = (*FOOT, 0.3)
  mem = _mem(([LENDS], True, 0.0))
  for i, xyz in enumerate({"before": ([TALL], [foot]), "with": ([foot, TALL],), "after": ([foot], [TALL])}[when]):
    mem.fold(_points(xyz), 5.0 + i, POSE, POSE)
  assert _held(mem, [FOOT, LENDS]) == ["met"] * 2 and not mem._low[_of(mem, FOOT)], "premise: met at its foot alone"
  assert _says(mem, FOOT, 50.0) and _says(mem, LENDS, 90.0), "its own minute, and the other's flag"
  assert not _says(mem, FOOT, 90.0)
  other = _mem(([LENDS], True, 0.0))
  other.fold(_points([foot]), 5.0, POSE, POSE)
  assert _says(other, FOOT, 90.0), "premise: with no tall point it borrows"


def _foot_met(mem, cell, t) -> None:
  """...and a thing at `cell` met at its foot alone, 0.4 m ahead: nearer than
  where a pixel that holds no reading says that nothing stands there."""
  mem.fold(_points([(0.4, 0.0, 0.3)]), t, (cell[0] - 0.4, cell[1], 0.0), POSE)
  assert _held(mem, [cell]) == ["met"] and not mem._low[_of(mem, cell)], "premise: met at its foot alone"


@pytest.mark.parametrize("cells, barred", ((3, True), (6, True), (7, False)), ids=("7.5cm", "15cm", "17.5cm"))
def test_a_tall_points_bar_reaches_as_far_as_the_belief_may_slide(cells, barred):
  """THE BAR IS WIDER THAN THE LENDING: a post before a bin seen tall, and its
  foot met alone once the belief has slid along the bin's face, by what one
  slide may be and the memory be kept (`KNEE_JUMP_M`): the bin's cells there
  hold their flags, 5 cm from the foot, and lend it none."""
  face = [(LENDS[0], i * STEP_SEEN_CELL_M) for i in range(-10, 11)]
  foot = (FOOT[0], cells * STEP_SEEN_CELL_M)
  mem = _mem((face, True, 0.0))
  mem.fold(_points([(*FOOT, 1.2)]), 5.0, POSE, POSE)
  _foot_met(mem, foot, 10.0)
  assert _says(mem, (LENDS[0], foot[1]), 90.0, beside=False), "premise: the bin there known low still"
  assert _says(mem, foot, 90.0) is not barred


@pytest.mark.parametrize("ends, barred", ((None, True), (0.95, True), (1.05, False), (1.9, False)),
                         ids=("a_wall", "within_a_pixel", "past_a_pixel", "at_1.02m"))
def test_a_thing_bars_that_ends_within_a_pixel_of_the_heads_height_and_no_lower(ends, barred):
  """THE RAY ASKED AT `OVER_Z` READS WHAT THE PIXEL IT FALLS ON HOLDS, up to
  half a pixel under it: a wall 1.04 m ahead of its eye is read there, no
  point of it at that height, and its foot, met alone after, is not low by
  the low thing behind it. One pixel, by the range from its eye, and no
  lower: 1 m ahead a thing that ends at 1.02 m, the house's door leaf, bars
  nothing."""
  wall, lends = (1.125, 0.0), (1.175, 0.0)
  mem = _mem(([lends], True, 0.0))
  pic = _picture(wall_x=wall[0])
  if ends is None:
    top = pic.points[np.abs(pic.points[:, 0] - wall[0]) < 0.01, 2].max()
    assert OVER_Z - 0.01 < top < OVER_Z, "premise: it ends just under that height"
  else:
    pic = _points([(pic.eye[0] + 1.0, 0.0, OVER_Z - ends / pic.focal)])
  mem.fold(pic, 5.0, POSE, POSE)
  _foot_met(mem, wall, 10.0)
  assert _says(mem, lends, 90.0), "premise: the other's flag"
  assert _says(mem, wall, 90.0) is not barred


@pytest.mark.parametrize("seen", ("nothing", "past"))
def test_a_bar_is_lifted_by_a_reading_further_on_and_by_no_empty_pixel(seen):
  """ITS OWN RAISED ARM'S PIXELS HOLD NO READING, whatever stands behind it:
  from 0.5 m ahead on, where a ray that meets nothing would hold none
  either, one such look took the bar off a post that stood there still. The
  room's wall read behind it does take it."""
  foot, lends = (0.9, 0.0), (0.95, 0.0)
  mem = _mem(([lends], True, 0.0))
  mem.fold(_points([(0.84, 0.0, 1.2)]), 5.0, POSE, POSE)
  over = _points([]) if seen == "nothing" else _counter_picture(lends[0], top=0.45, deep=0.4)
  assert _seen_past(over, np.array([foot]), OVER_Z).all(), "premise: as if past it"
  mem.fold(over, 10.0, POSE, POSE)
  _foot_met(mem, foot, 20.0)
  assert _says(mem, lends, 100.0), "premise: the other's flag"
  assert _says(mem, foot, 100.0) is (seen == "past")


def _on_disk(mem) -> tuple[dict, dict]:
  """What a restart reads of the memory: its state and arrays as a world's
  save holds them, written and read back."""
  state, arrays = mem.kept_state()
  file = io.BytesIO()
  np.savez(file, **arrays)
  return json.loads(json.dumps(state)), dict(np.load(io.BytesIO(file.getvalue())))


def _carried_on(mem) -> FloorMemory:
  """The memory a restart begins with."""
  other = FloorMemory()
  other.restore_kept(*_on_disk(mem))
  return other


@pytest.mark.parametrize("yaw", (0.0, math.pi / 2), ids=("ahead", "turned"))
@pytest.mark.parametrize("restart", ("none", "before", "after"))
def test_a_tall_thing_gone_from_beside_a_low_one_bars_no_longer(restart, yaw):
  """THE TALL THING GOES AWAY: the foot's cell borrows again once a frame saw
  past its own head's height, nothing met at its foot in it -- the low thing
  standing 5 cm beyond, known low as of that frame -- and not before; a
  restart ahead of that frame or behind it changes no answer, nor does which
  way of the floor plan the robot faces."""
  foot, at = _points([(*FOOT, 0.3)]), (0.0, 0.0, yaw)
  c, s = round(math.cos(yaw)), round(math.sin(yaw))
  there, lends = ((c * x - s * y, s * x + c * y) for x, y in (FOOT, LENDS))
  mem = _mem(([lends], True, 0.0))
  mem.fold(_points([TALL]), 5.0, at, POSE)
  mem.fold(foot, 10.0, at, POSE)
  if restart == "before":
    mem = _carried_on(mem)
  assert not _says(mem, there, 90.0), "barred"
  mem.fold(_counter_picture(LENDS[0], top=0.45, deep=0.4), 100.0, at, POSE)
  assert mem._low_t[_of(mem, lends)] == 100.0 and not mem._low[_of(mem, there)], "premise"
  if restart == "after":
    mem = _carried_on(mem)
  mem.fold(foot, 110.0, at, POSE)
  assert _held(mem, [there]) == ["met"] and not mem._low[_of(mem, there)], "premise: met at its foot alone"
  for t, lent in ((190.0, True), (100.0 + FLOOR_FREE_S - 1.0, True), (100.0 + FLOOR_FREE_S + 1.0, False)):
    assert _says(mem, there, t) is lent, t


def test_a_restart_in_the_middle_of_a_stand_answers_to_the_bit():
  """SAVED WITH BARS AND LENT WORDS IN IT, and both then shown the same looks:
  every word, time, flag, bar and point the memory holds, every cell it
  counts and every step it is asked, the same to the bit."""
  at, side = (0.1, -0.05, 0.4), (0.1, -0.05, 1.1)
  pole = [(0.6, 0.35, z) for z in (0.3, 0.5, 1.1, 1.3)]
  was = FloorMemory()
  was.fold(_counter_picture(0.6, top=0.45, deep=0.4), 0.0, at, POSE)
  was.fold(_points(pole), 5.0, at, POSE)
  was.fold(_counter_picture(1.3, top=0.45, deep=0.4), 40.0, (-0.6, -0.3, 0.4), POSE)
  assert len(was.beside_low(110.0)) > 2 and (was._tall >= 0).sum() > 50, "premise: words lent, cells barred"
  mem = _carried_on(was)
  looks = ((_points(pole[:2]), 45.0, at), (_counter_picture(0.7, top=0.45, deep=0.4), 90.0, side), (_bin(0.8), 200.0, at))
  lent = 0
  for look in (None, *looks):
    for m in (was, mem):
      if look is not None:
        m.fold(*look, POSE)
    t0 = 40.0 if look is None else look[1]
    (state, held), (state2, held2) = was.kept_state(), mem.kept_state()
    assert state == state2 and held.keys() == held2.keys(), t0
    for name in held:
      assert held[name].dtype == held2[name].dtype and held[name].tobytes() == held2[name].tobytes(), (t0, name)
    cells = _cell_centres(was.keys)
    for t in (t0, t0 + KNEE_S + 5.0, t0 + 200.0, t0 + FLOOR_FREE_S - 1.0):
      assert np.array_equal(was.counts(cells, t, POSE), mem.counts(cells, t, POSE)), t
      assert was.met_points(t, POSE).tobytes() == mem.met_points(t, POSE).tobytes(), t
      lent += len(was.beside_low(t))
      for way in np.arange(0.0, 2.0 * math.pi, 0.5):
        keeps: tuple[dict, dict] = {}, {}
        asked = [seen_before(m, (0.08, 0.0), math.cos(way), math.sin(way), 0.4, at, POSE, t, keep=k)
                 for m, k in zip((was, mem), keeps)]
        assert asked[0] == asked[1], (t, way)
        assert np.array_equal(*(np.asarray(k["cut"], dtype=float) for k in keeps), equal_nan=True), (t, way)
  assert lent > 20, "premise: words lent, often"


def _back(xyz):
  """The same place 1 m back, behind the robot: no frame from where it stands
  sees past anything there."""
  return (xyz[0] - 1.0, *xyz[1:])


def _one_lent_one_barred() -> FloorMemory:
  """A foot met at 10 s beside a cell known low at 0 s; and the same 1 m back,
  but a tall point met in the foot's place and the foot not yet."""
  mem = _mem(([LENDS, _back(LENDS)], True, 0.0))
  mem.fold(_points([(*FOOT, 0.3), _back(TALL)]), 10.0, POSE, POSE)
  assert _says(mem, FOOT, 100.0) and _held(mem, [_back(FOOT)]) == ["none"], "premise"
  return mem


def test_a_restart_keeps_what_is_lent_and_what_a_tall_point_barred():
  """A RESTART ANSWERS AS THE RUN IT CARRIES ON, a tall point's word on a cell
  no frame had met at its foot yet with it (`floorTall`); a save from before
  that word bars none."""
  was, old = _one_lent_one_barred(), FloorMemory()
  mem = _carried_on(was)
  state, arrays = was.kept_state()
  old.restore_kept(state, {k: v for k, v in arrays.items() if k != "floorTall"})
  for m, barred in ((was, True), (mem, True), (old, False)):
    m.fold(_points([(*FOOT, 0.3)]), 20.0, (-1.0, 0.0, 0.0), POSE)
    assert _held(m, [_back(FOOT)]) == ["met"] and not m._low[_of(m, _back(FOOT))], "premise: its foot alone"
    for t, lent in ((100.0, True), (FLOOR_FREE_S - 1.0, True), (FLOOR_FREE_S + 1.0, False)):
      assert _says(m, FOOT, t) is lent, t
      assert _says(m, _back(FOOT), t) is (lent and not barred), t


@pytest.mark.parametrize("lost", ("forgot", "jumped", "out_of_reach"))
def test_what_is_lent_and_what_is_barred_go_with_all_it_remembers(lost):
  """A FALL, A GET-UP, A LOST GRIP (`forget`), A JUMP OF THE BELIEF AND A WALK
  OUT OF REACH FORGET BOTH: the foot met alone again counts its minute, and a
  tall point met before bars nothing after."""
  mem, corrected = _one_lent_one_barred(), POSE
  if lost == "forgot":
    mem.forget()
  elif lost == "jumped":
    corrected = (0.5, 0.0, 0.0)
  else:
    mem.fold(_points([]), 50.0, (9.0, 0.0, 0.0), POSE)
  mem.fold(_points([(*FOOT, 0.3)]), 100.0, POSE, corrected)
  assert mem.counts(np.array([FOOT]), 100.0 + KNEE_S - 1.0, corrected).all()
  assert not mem.counts(np.array([FOOT]), 100.0 + KNEE_S + 1.0, corrected).any()
  mem.fold(_points([(*FOOT, 0.3)]), 110.0, (-1.0, 0.0, 0.0), corrected)
  at = _of(mem, _back(LENDS))
  mem._key[at], mem._low[at], mem._low_t[at] = _cell_keys(np.array([_back(LENDS)]))[0], True, 110.0
  assert mem.counts(np.array([_back(FOOT)]), 110.0 + KNEE_S + 1.0, corrected).all()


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


def _lent_thing(mem, cell) -> int:
  """...or met at its foot alone, beside a cell read free since its flag was
  set: that one's place in the ring."""
  at = _low_thing(mem, cell)
  mem._low[at] = mem._outlived[at] = False
  lends = _of(mem, (cell[0], cell[1] + STEP_SEEN_CELL_M))
  mem._low[lends] = True
  return lends


@pytest.mark.parametrize("rule", ("outlived", "beside"))
def test_a_step_whose_way_none_of_them_lies_by_is_judged_and_walked_as_without_the_rule(rule):
  """THE ROW IS SILENT ONLY WHERE THE RULE HAD NO PART: wherever one such cell
  lies for which the judgement answers otherwise, or for which its walk would
  keep off otherwise (`_Room`: the point its way is cut at, and any
  `STEP_LOW_M` and more than a hand's breadth round its pelvis's way), it is
  counted by the way -- and one 0.45 m beside it is not. Without the rule it
  answers as with that flag gone. Facing along the map's axis, and turned; a
  flag that outlived a free word, and (half as many places) a neighbour's."""
  walk, pelvis, head, t = 0.5, (0.0, 0.0), (0.08, 0.0), 100.0
  thing, cells, off_, by = {"outlived": (_low_thing, FloorMemory.outlived, {"plain": True}, 0.05),
                            "beside": (_lent_thing, FloorMemory.beside_low, {"beside": False}, 0.1)}[rule]
  mem, other = _all_seen_free(), 0
  for (px, py, yaw), off in ((POSE, 0.0), ((0.25, -0.1, 0.7), 0.05)):
    for a, side in ((a, b) for a in np.arange(-0.5 + off, 1.3, 0.1) for b in np.arange(-0.5, 0.51, by)):
      cell = (px + math.cos(yaw) * a - math.sin(yaw) * side, py + math.sin(yaw) * a + math.cos(yaw) * side)
      flag, at = thing(mem, cell), _of(mem, cell)
      way = (mem, head, 1.0, 0.0, walk, (px, py, yaw), POSE, t, pelvis)
      keep: dict = {}
      other_keep: dict = {}
      without = seen_before(*way, keep=other_keep, **off_)
      said = seen_before(*way, keep=keep) != without
      assert len(keep["met"]) == 1 and not len(other_keep["met"]), "without the rule its point is not kept off"
      near = math.hypot(a - min(max(a, 0.0), walk), side) < STEP_LOW_M + 0.15
      n = B._by_the_way(cells(mem, t), pelvis, 1.0, 0.0, walk, (px, py, yaw))
      assert n or not (said or near or keep["cut"] is not None), (a, side, yaw)
      assert not (n and abs(side) > 0.44), (a, side, yaw)
      other += said
      mem._low[flag] = False
      assert seen_before(*way) == without, (a, side, yaw)
      mem._met[at] = mem._outlived[at] = False
  assert other > 40, "premise: many answer otherwise"


def test_the_row_says_which_of_the_two_rules_let_a_step_go(bare):
  """...AND WHERE A CELL COUNTED ONLY BY A NEIGHBOUR'S FLAG (`beside_low`): how
  many of those lay by the way, and what the step would have been told without
  that rule alone. A step let go whose `withoutBeside` is a refusal owed it to
  that rule; one whose is not -- here a thing whose flag outlived a free word
  cuts the way short of the foot -- did not. The step's walk keeps off either:
  its point is in what `_Room` is handed. All of it as of the walk (`now`): a
  foot met 55 s before a check whose walk begins 10 s on counts by its
  neighbour alone, and so near that its point cuts the way, the step without
  that rule keeps off no such point: refused at the foot."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  mi = b.mission
  x, y, _ = (float(v) for v in mi.pose)
  now = float(b._d.time)

  def m(v):
    return None if v is None else pytest.approx(v, abs=0.03)
  try:
    for own, foot, ago, later, without, wrote in (
        (0.45, None, 100.0, 0.0, 0.45, {"cells": 1}),
        (None, 0.45, 100.0, 0.0, 0.45, {"cells": 0, "beside": 1, "withoutBeside": m(0.45)}),
        (None, 0.3, KNEE_S - 5.0, 10.0, 0.3, {"cells": 0, "beside": 1, "withoutBeside": m(0.3)}),
        (0.3, 0.45, 100.0, 0.0, 0.3, {"cells": 1, "beside": 1, "withoutBeside": None})):
      mi.seen_floor, mi.low_kept = _all_seen_free(), []
      mi.seen_floor.seen = mi.odo.corrected.copy()
      mi.seen_floor._t[:] = now - 100.0
      flags = [thing(mi.seen_floor, (x, y - aside))
               for thing, aside in ((_low_thing, own), (_lent_thing, foot)) if aside is not None]
      mi.seen_floor._low_t[flags] = now - 200.0
      mi.seen_floor.pts = np.array([(x, y - aside) for aside in (own, foot) if aside is not None])
      mi.seen_floor._t[_ring_at(_cell_keys(mi.seen_floor.pts))] = now - ago
      keep: dict = {}
      assert b._remembered(0.0, -1.0, 0.2, now=now + later, keep=keep) is None, "let go"
      row, = b.low_kept
      assert row == {"t": round(now, 2), "without": m(without), "m": None, **wrote}, (own, foot)
      assert len(keep["met"]) == len(flags), "kept off"
  finally:
    mi.seen_floor.forget()
    mi.low_kept = []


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
  for of in ("fold", "counts", "_by_a_low_one", "outlived", "beside_low"):
    monkeypatch.setattr(FloorMemory, of, asked)
  monkeypatch.setattr(B, "seen_before", asked)
  assert b.run(b.step_routine(0.0, -0.1, 0.0))["why"] == "stepped"
  assert b.low_kept == []


@pytest.fixture(scope="module")
def bare():
  return _floor_body()
