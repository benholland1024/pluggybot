"""The share its D435 reads long or short, learnt off its own floor, and what
its memories then take for a thing (#837, `mission.FloorShare`; docs/SimNotes.md,
"The floor read as a thing in the way"): each part of the rule by a direct
call, or on a body stood on a bare floor that looks where it stands."""

import dataclasses
import json

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import mission as M
from pluggybot.humanoid import model as hm
from pluggybot.perception.depth import NOISE_K, PRESETS, SHEET_K

TOLD = [n for n, u in PRESETS.items() if u.first.told > NOISE_K]


def _body(preset: str, scenery: str = "", **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="floor", **{"sensors": "cameras", "d435": PRESETS[preset], **kw})


def _held(mi) -> tuple[int, int, int]:
  """What its three memories of things in its way hold, points."""
  return len(mi.knee.pts), len(mi.swing.pts), len(mi.seen_floor.pts)


def _looks(mi, n: int = 8):
  for _ in range(n):
    mi._camera_look()


def _floor(n: int = 500, z: float = 0.02) -> np.ndarray:
  return np.column_stack([np.linspace(0.4, 1.4, n), np.zeros(n), np.full(n, z)])


@pytest.mark.parametrize("preset, share", [("flat-", -0.02), ("datasheet-", -0.015)])
def test_a_camera_that_reads_short_learns_it_and_its_floor_is_no_thing(preset, share):
  """THE FAULT: at the sheet's 2 % short the bare floor filled the memories of
  things in its way, and its steps were refused for it."""
  plain, mi = _body(preset).mission, _body(preset).mission
  plain.floor_share = None
  _looks(plain)
  assert min(_held(plain)) > 0, "premise: without the rule its floor is things in its way"
  _looks(mi)
  assert abs(mi.floor_share.share - share) < 0.004
  # ...once the frames before it was used are out of them
  for m in (mi.knee, mi.swing, mi.seen_floor):
    m.forget()
  _looks(mi, 1)
  assert _held(mi) == (0, 0, 0)
  assert mi.floor_share.mark()["points"] > 0


@pytest.mark.parametrize("preset", TOLD)
@pytest.mark.parametrize("high", [0.14, 0.18])
def test_the_lowest_real_things_in_the_house_are_still_things(preset, high):
  """A shelf's bottom board and the stairs' first step."""
  mi = _body(preset, f'<geom type="box" pos="1.2 0 {high / 2}" size="0.2 0.6 {high / 2}"/>').mission
  _looks(mi)
  assert min(_held(mi)) > 20
  x = mi.knee.near(mi.pose, mi.odo.corrected)[:, 0]
  assert np.abs(np.median(x) - 1.2) < 0.25


def test_at_the_parts_noise_and_under_the_lidar_it_has_none_and_nothing_moves():
  for mi in (_body("part").mission, _body("part", sensors="lidar").mission):
    assert mi.floor_share is None
    p, z = _floor(), np.ones((2, 2))
    out = mi._floor_out(p, z, level=True)
    assert out[0] is p and out[1] is z and out[2] is None
  assert _body("part").floor_share is None


def test_too_few_floor_points_teach_nothing_and_five_frames_come_before_its_use():
  s = M.FloorShare()
  s.learn(np.zeros((0, 3)), 1.25)
  s.learn(_floor(M.SHARE_MIN_POINTS - 1), 1.25)
  far = _floor()
  far[:, 0] += M.SHARE_REACH_M
  s.learn(far, 1.25)
  s.learn(_floor(z=M.SHARE_BAND_M), 1.25)
  assert (s.n, s.share) == (0, 0.0)
  for i in range(M.SHARE_FROM):
    assert s.out == 0.0, i
    s.learn(_floor(z=0.025), 1.25)
  assert s.out == pytest.approx(-0.02)
  # ...a running mean: one frame moves it by its part of `SHARE_FRAMES`
  for _ in range(M.SHARE_FRAMES):
    s.learn(_floor(z=0.025), 1.25)
  s.learn(_floor(z=0.0), 1.25)
  assert s.share == pytest.approx(-0.02 * (1 - 1 / M.SHARE_FRAMES))


@pytest.mark.parametrize("z, held", [(0.09, -M.SHARE_MAX), (-0.09, M.SHARE_MAX)])
def test_each_frame_is_held_within_what_the_sheet_and_its_legs_allow(z, held):
  """...as it enters the mean: a surface 9 cm high that filled the view for 25
  frames is left with the first bare one (held on its use alone, after 21)."""
  s = M.FloorShare()
  for _ in range(M.SHARE_FRAMES):
    s.learn(_floor(z=z), 1.25)
  assert s.out == pytest.approx(held) and s.mark()["share"] == round(s.out, 5)
  s.learn(_floor(z=0.0), 1.25)
  assert abs(s.out) < M.SHARE_MAX * 0.97


def test_a_frame_teaches_by_its_median_not_its_mean():
  p = _floor(z=0.0)
  p[::3, 2] = 0.09
  s = M.FloorShare()
  s.learn(p, 1.25)
  assert s.n == 1 and s.share == 0.0


def test_the_eyes_height_it_learns_by_is_its_self_models(monkeypatch):
  """THE FENCE: the legs' word of the pelvis's height, never the simulator's
  camera, which does not move here."""
  mi = _body("flat-").mission
  got = []
  monkeypatch.setattr(mi.floor_share, "learn", lambda p, eye_z: got.append(eye_z))
  mi._camera_look()
  mi.odo.sm.d.qpos[2] += 0.05
  mi._camera_look()
  assert got[1] - got[0] == pytest.approx(0.05, abs=1e-6)
  assert got[0] == pytest.approx(mi._eye_axis()[0][2] - 0.05, abs=1e-6)


def test_a_looks_picture_is_read_with_the_share_out(monkeypatch):
  """What a step's look reads its way off (`_unseen`)."""
  mi = _body("flat-").mission
  mi.floor_share.share, mi.floor_share.n = -0.02, 10
  told = []
  for m in (mi.knee, mi.swing, mi.seen_floor):
    monkeypatch.setattr(m, "fold", lambda p, *a, doubt=None, **kw: told.append(doubt))
  frames, cloud = [], mi._levelled
  monkeypatch.setattr(mi, "_levelled", lambda f, *a, **kw: frames.append(cloud(f, *a, **kw)) or frames[-1])
  mi._camera_look()
  assert np.allclose(mi.look_picture.z, frames[-1].z / (1.0 + mi.floor_share.out), equal_nan=True)
  assert not np.allclose(mi.look_picture.z, frames[-1].z, equal_nan=True)
  # ...and its three memories are told which of its points are in doubt
  assert len(told) == 3 and all(d is told[0] and d.any() for d in told)
  assert len(mi.look_picture.points) == (~told[0]).sum()


def test_a_look_asks_the_floor_beyond_a_point_in_doubt(monkeypatch):
  """No memory stops the walk at such a point: taken for the thing it would
  stop at, it let a step go over floor the look had not seen."""
  b = _body("flat-")
  mi = b.mission
  taken = mi._levelled

  def holed(f, *a, **kw):
    out = taken(f, *a, **kw)
    pts, r = out.points, np.hypot(out.points[:, 0], out.points[:, 1])
    gone = r > 1.0
    z = out.z.copy()
    rows, cols = np.nonzero(~np.isnan(z))
    z[rows[gone], cols[gone]] = np.nan
    return dataclasses.replace(out, z=z, points=pts[~gone])

  monkeypatch.setattr(mi, "_levelled", holed)
  monkeypatch.setattr(mi, "_floor_out", lambda p, z, level: (
    np.vstack([p * (1.0, 1.0, 0.0), [[0.9, 0.0, 0.09]]]), z, np.arange(len(p) + 1) == len(p)))
  mi._camera_look()
  assert b._unseen(1.0, 0.0, 1.3) is not None


def test_bare_floor_at_a_short_camera_is_no_way_unseen():
  b = _body("datasheet-")
  mi = b.mission
  mi.floor_share.share, mi.floor_share.n = -0.015, M.SHARE_FRAMES
  for _ in range(40):
    mi._camera_look()
    assert b._unseen(1.0, 0.0, 1.2) is None


@pytest.mark.parametrize("preset", ["noise", "flat-"])
def test_another_robot_lying_in_view_moves_the_share_little(preset):
  """A body 0.3 m high, 0.5 m by 1.7 m, on the floor in front."""
  bare = _body(preset).mission
  lying = _body(preset, '<geom type="box" pos="1.15 0 0.15" size="0.25 0.85 0.15"/>').mission
  for mi in (bare, lying):
    _looks(mi)
  assert lying.floor_share.n == 8
  assert abs(lying.floor_share.share - bare.floor_share.share) < 0.005


def test_the_margin_is_asked_after_the_share_is_out():
  eye, axis = np.array([0.08, 0.0, 1.25]), np.array([0.766, 0.0, -0.643])
  s = M.FloorShare()
  s.share, s.n = -0.02, M.SHARE_FROM
  want = np.array([[1.0, 0.0, 0.085], [1.0, 0.0, 0.14], [1.0, 0.0, 0.7], [1.0, 0.0, 0.06]])
  read, doubt = s.read(eye + (want - eye) * 0.98, eye, axis, SHEET_K)
  assert np.allclose(read, want) and list(doubt) == [True, False, False, False]
  # ...counted for a flight's row: at the knees' height as read, within
  # `KNEE_M`, and no thing now (the first in doubt, the last under it)
  assert s.taken == 2
  # ...as read, the first stood over the margin: asked before, it was a thing
  raw = eye + (np.array([[1.0, 0.0, 0.085]]) - eye) * 0.98
  assert raw[0, 2] >= M.wall_floor(raw, eye, axis, SHEET_K)[0]
  # ...its margin alone before the share is used
  s.n = 0
  assert s.read(np.array([[1.0, 0.0, 0.085]]), eye, axis, SHEET_K)[1].all()


def _box_frame(preset: str, x: float, high: float):
  """A level frame of a box on the floor, its front `x` m off, as the three
  memories read it: its points, their doubt, its picture."""
  mi = _body(preset, f'<geom type="box" pos="{x + 0.05} 0 {high / 2}" size="0.05 0.3 {high / 2}"/>').mission
  if mi.floor_share is not None:
    mi.floor_share.share, mi.floor_share.n = mi.depth.unit.scale, M.SHARE_FRAMES
  frame = mi._levelled(mi.depth.frame(mi.data, mi.waist_read()))
  p, z, doubt = mi._floor_out(frame.points, frame.z, level=False)
  return p, doubt, mi._picture(z, p, mi.depth, mi.waist_read())


class _Memories:
  """The three, folding a frame taken where its belief has it at `x`."""

  def __init__(self) -> None:
    self.knee, self.arms, self.floor = M.KneeMemory(), M.ArmsMemory(), M.FloorMemory()

  def fold(self, frame, t: float, x: float = 0.0) -> None:
    p, doubt, pic = frame
    pose = (x, 0.0, 0.0)
    self.knee.fold(p, t, pose, np.zeros(3), doubt=doubt)
    self.arms.fold(p, t, pose, np.zeros(3), doubt=doubt)
    self.floor.fold(pic, t, pose, np.zeros(3), doubt=doubt)

  def over(self, x0: float, x1: float) -> tuple[int, int, int]:
    """What they hold over the floor from `x0` to `x1`, 0.6 m wide."""
    def n(at):
      return int(((at[:, 0] >= x0) & (at[:, 0] <= x1) & (np.abs(at[:, 1]) <= 0.3)).sum())
    met = M._cell_centres(self.floor.keys[self.floor.met]) if self.floor.met.any() else np.zeros((0, 2))
    return n(self.knee.pts), n(self.arms.pts), n(met)


@pytest.mark.parametrize("preset", ["noise", "flat-", "datasheet-"])
def test_a_low_thing_met_from_near_stands_when_seen_again_from_further(preset):
  """THE FAULT: a box 10 cm high is over the margin from 0.75 m and under it
  from 1.35 m, and three frames from there wrote its floor free for 420 s."""
  near, far = _box_frame(preset, 0.75, 0.10), _box_frame(preset, 1.35, 0.10)
  m = _Memories()
  for i in range(3):
    m.fold(near, 0.2 * i)
  before = m.over(0.75, 0.85)
  assert min(before) > 15
  for i in range(3):
    m.fold(far, 1.0 + 0.2 * i, x=-0.6)
  after = m.over(0.75, 0.85)
  assert all(a >= 0.9 * b for a, b in zip(after, before)), (before, after)


def _made(points):
  """A picture of bare floor as the camera sees it, `points` (its frame)
  added to its cloud and in doubt."""
  mi = _body("noise").mission
  frame = mi._levelled(mi.depth.frame(mi.data, mi.waist_read()))
  p = np.vstack([frame.points * (1.0, 1.0, 0.0), points])
  doubt = np.arange(len(p)) >= len(frame.points)
  return p, doubt, mi._picture(frame.z, p, mi.depth, mi.waist_read())


def _word(m: _Memories, x: float) -> str:
  key = M._cell_keys(np.array([[x, 0.0]]))[0]
  at = np.flatnonzero(m.floor.keys == key)
  return "none" if not len(at) else "met" if m.floor.met[at[0]] else "free"


def test_a_point_in_doubt_makes_no_mark_and_takes_none_away():
  """Bare floor at a camera that reads short puts such points everywhere: a
  cell with no met word reads free all the same."""
  at = np.array([[1.0, 0.0, 0.09]])
  unsure, bare = _made(at), _made(np.zeros((0, 3)))
  met = (at, np.zeros(1, dtype=bool), None)
  m = _Memories()
  m.fold(unsure, 0.0)
  assert _word(m, 1.0) == "free" and m.over(0.9, 1.1) == (0, 0, 0)
  # ...and its free word is renewed
  m.fold(unsure, 5.0)
  assert m.floor.t[m.floor.keys == M._cell_keys(np.array([[1.0, 0.0]]))[0]] == [5.0]

  def marked() -> _Memories:
    m = _Memories()
    pic = unsure[2]
    m.fold((*met[:2], type(pic)(**{**vars(pic), "points": at})), 0.0)
    assert _word(m, 1.0) == "met" and m.over(0.9, 1.1) == (1, 1, 1)
    return m

  m = marked()
  m.fold(unsure, 1.0)
  assert _word(m, 1.0) == "met" and m.over(0.9, 1.1) == (1, 1, 1)
  # ...a frame with no such point there that saw past it clears it, as ever
  m.fold(bare, 2.0)
  assert _word(m, 1.0) == "free" and m.over(0.9, 1.1) == (0, 0, 0)
  # ...and its own clock ends it, though every frame holds one
  m = marked()
  m.fold(unsure, M.FLOOR_FREE_S + 1.0)
  assert _word(m, 1.0) == "free" and m.over(0.9, 1.1) == (0, 0, 0)


@pytest.mark.parametrize("x, word", [(1.485, "free"), (1.505, "free"), (1.515, "none"), (1.53, "none")])
def test_past_the_knees_reach_the_floors_own_rule_stands_with_no_ring_between(x, word):
  """By the cell's centre: a point in doubt past `KNEE_M` takes its cell's
  free word, one within it leaves it."""
  m = _Memories()
  m.fold(_made(np.zeros((0, 3))), 0.0)
  assert _word(m, x) == "free"
  m.fold(_made(np.array([[x, 0.0, 0.10]])), 1.0)
  assert _word(m, x) == word


def test_a_point_in_doubt_far_off_spares_nothing_higher_near():
  m = _Memories()
  m.arms.fold(np.array([[1.0, 0.0, 0.10], [1.0, 0.0, 0.20]]), 0.0, (0.0, 0.0, 0.0), np.zeros(3))
  p, doubt, _ = _made(np.array([[1.0, 0.0, 0.09], [2.8, 0.0, 0.20]]))
  m.arms.fold(p, 1.0, (0.0, 0.0, 0.0), np.zeros(3), doubt=doubt)
  assert m.arms.pts[:, 2] == pytest.approx([0.10], abs=0.02)


def test_a_point_in_doubt_keeps_nothing_that_stood_higher_in_the_arms_memory():
  m = _Memories()
  m.arms.fold(np.array([[1.0, 0.0, 0.10], [1.0, 0.0, 0.50]]), 0.0, (0.0, 0.0, 0.0), np.zeros(3))
  p, doubt, _ = _made(np.array([[1.0, 0.0, 0.09]]))
  m.arms.fold(p, 1.0, (0.0, 0.0, 0.0), np.zeros(3), doubt=doubt)
  assert m.arms.pts[:, 2] == pytest.approx([0.10], abs=0.02)


def _marks(m: _Memories, unsure, t: float, *z: float) -> None:
  """The floor's memory folds a frame whose only points stand over (1.0, 0) at
  the heights `z`, none in doubt; its rays meet or pass that cell, as a true
  frame's of a thing there do."""
  pic = dataclasses.replace(unsure[2], points=np.array([[1.0, 0.0, h] for h in z]))
  assert M.seen_columns(pic, np.array([[1.0, 0.0]])).all()
  m.floor.fold(pic, t, (0.0, 0.0, 0.0), np.zeros(3), doubt=np.zeros(len(z), dtype=bool))


def _after(m: _Memories, unsure, t: float = 2.0) -> str:
  m.floor.fold(unsure[2], t, (0.0, 0.0, 0.0), np.zeros(3), doubt=unsure[1])
  return _word(m, 1.0)


def test_a_point_in_doubt_keeps_no_floor_cell_whose_lowest_mark_stood_higher():
  """THE FAULT: one at 8.1 cm kept a mark made at 0.30 m, no later frame freed
  it, it ran out after 60 s, and a step was refused for floor "not seen"."""
  unsure = _made(np.array([[1.0, 0.0, 0.09]]))
  for frames, word in (((0.30,),), "free"), (((0.10, 0.30),), "met"), (((0.10,), (0.30,)), "met"):
    m = _Memories()
    for i, z in enumerate(frames):
      _marks(m, unsure, 0.1 * i, *z)
    assert _word(m, 1.0) == "met"
    assert _after(m, unsure) == word, frames
  # ...by the highest in doubt within reach, wherever it stands: a mark a
  # voxel over it stays, one further off says nothing
  for z, other, word in (0.105, None, "met"), (0.115, None, "free"), (0.115, (1.2, 0.3, 0.10), "met"), \
                        (0.115, (2.8, 0.0, 0.20), "free"):
    m = _Memories()
    _marks(m, unsure, 0.0, z)
    pts = [[1.0, 0.0, 0.09]] + ([list(other)] if other else [])
    assert _after(m, _made(np.array(pts))) == word, (z, other)


def test_a_frame_that_meets_only_a_post_keeps_the_rung_beside_it():
  """A rendered frame of a post, its foot hidden: its rays met the cell, and
  the lowest height began again at the post's."""
  _, _, pic = _box_frame("flat-", 1.0, 0.60)
  p = pic.points[(pic.points[:, 2] >= 0.25) & (pic.points[:, 2] <= M.KNEE_Z) & (pic.points[:, 0] < 1.05)]
  cells = np.unique(M._cell_keys(p[:, :2]))
  assert len(cells) > 10 and M.seen_columns(pic, M._cell_centres(cells)).mean() > 0.9
  at = M._cell_centres(cells)

  def over(z: float) -> np.ndarray:
    return np.column_stack([at, np.full(len(at), z)])
  floor = M.FloorMemory()
  for i, points in enumerate((over(0.10), p)):
    floor.fold(dataclasses.replace(pic, points=points), 0.2 * i, (0.0, 0.0, 0.0), np.zeros(3),
               doubt=np.zeros(len(points), dtype=bool))
  bare = _made(over(0.09))
  floor.fold(bare[2], 1.0, (0.0, 0.0, 0.0), np.zeros(3), doubt=bare[1])
  assert np.isin(cells, floor.keys[floor.met]).all()


def test_a_point_in_doubt_lends_its_height_to_no_other_cell():
  """One in doubt, listed first, and a sure one 0.30 m up in another cell: the
  sure one's cell is as high as its own point."""
  unsure = _made(np.array([[1.0, 0.0, 0.09]]))
  m = _Memories()
  pic = dataclasses.replace(unsure[2], points=np.array([[1.2, 0.3, 0.09], [1.0, 0.0, 0.30]]))
  m.floor.fold(pic, 0.0, (0.0, 0.0, 0.0), np.zeros(3), doubt=np.array([True, False]))
  assert _word(m, 1.0) == "met"
  assert _after(m, unsure) == "free"


def test_a_floor_cell_freed_forgets_how_low_it_was_marked():
  unsure, bare = _made(np.array([[1.0, 0.0, 0.09]])), _made(np.zeros((0, 3)))
  m = _Memories()
  _marks(m, unsure, 0.0, 0.10)
  assert _after(m, bare, 1.0) == "free"
  _marks(m, unsure, 2.0, 0.30)
  assert _after(m, unsure, 3.0) == "free"
  # ...and so does one forgotten where the belief jumps
  _marks(m, unsure, 4.0, 0.10)
  m.floor.forget()
  _marks(m, unsure, 5.0, 0.30)
  assert _after(m, unsure, 6.0) == "free"


def test_how_low_a_floor_cell_was_marked_rides_a_restart():
  unsure = _made(np.array([[1.0, 0.0, 0.09]]))
  for z, saved, word in (0.30, True, "free"), (0.10, True, "met"), (0.30, False, "met"):
    m, back = _Memories(), _Memories()
    _marks(m, unsure, 0.0, z)
    state, arrays = m.floor.kept_state()
    if not saved:  # a save from before it: the mark stays kept
      del arrays["floorZ"]
    back.floor.restore_kept(state, arrays)
    assert _after(back, unsure) == word, (z, saved)
  # ...and where nothing is ever in doubt a save has none
  m = _Memories()
  m.floor.fold(unsure[2], 0.0, (0.0, 0.0, 0.0), np.zeros(3))
  assert "floorZ" not in m.floor.kept_state()[1]


def test_a_leaning_look_teaches_nothing_and_a_level_one_does(monkeypatch):
  mi = _body("flat-").mission
  monkeypatch.setattr(mi, "level", lambda: False)
  mi._camera_look()
  assert mi.floor_share.n == 0
  monkeypatch.setattr(mi, "level", lambda: True)
  mi._camera_look()
  assert mi.floor_share.n == 1


def test_a_frame_teaches_once_before_every_memory_and_the_map_reads_it_as_it_is(monkeypatch):
  b = _body("flat-")
  mi = b.mission
  mi.floor_share.share, mi.floor_share.n = -0.02, 10
  raw, theirs = [], []
  for name in ("_walls_turn", "_fold_low", "_fold_map"):
    monkeypatch.setattr(mi, name, lambda p, *a: raw.append(p.copy()))
  for m in (mi.knee, mi.swing):
    monkeypatch.setattr(m, "fold", lambda p, *a, doubt, **kw: theirs.append((mi.floor_share.n, p.copy(), doubt)))
  monkeypatch.setattr(mi.seen_floor, "fold", lambda pic, *a, doubt: theirs.append(
    (mi.floor_share.n, pic.points.copy(), doubt, pic.z)))
  frame = mi._levelled(mi.depth.frame(mi.data, mi.waist_read()))
  t = float(mi.data.time)
  mi._frame, mi._frame_t, mi._frame_used_t, mi._frame_level = frame, t, t - 1.0, True
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  mi._layer_step()
  assert len(raw) == 3 and all(np.array_equal(p, frame.points) for p in raw)
  assert [x[0] for x in theirs] == [11, 11, 11]
  assert all(np.array_equal(x[1], theirs[0][1]) and np.array_equal(x[2], theirs[0][2]) for x in theirs)
  assert len(theirs[0][2]) == len(theirs[0][1]) and theirs[0][2].any()
  assert not np.array_equal(theirs[0][1], frame.points)
  k = mi.floor_share.out
  assert np.allclose(theirs[2][3], frame.z / (1.0 + k), equal_nan=True)


def test_nothing_of_the_units_own_error_reaches_it():
  """It is told its noise by the sheet and reads its parts: another unit's
  error behind the same picture changes nothing."""
  one, other = _body("flat-").mission, _body("datasheet").mission
  p, z = _floor(z=0.025), np.ones((2, 2))
  assert one.depth.unit != other.depth.unit and one.depth.noise_k == other.depth.noise_k
  for _ in range(6):
    a, b = one._floor_out(p, z, level=True), other._floor_out(p, z, level=True)
  assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
  assert one.floor_share.kept_state() == other.floor_share.kept_state()


def test_it_rides_a_restart_a_fall_and_a_dropped_map_and_ends_with_the_robot():
  b, back = _body("flat-"), _body("flat-")
  _looks(b.mission)
  kept = b.mission.floor_share.kept_state()
  state, arrays = b.mission.kept_state()
  state = json.loads(json.dumps(state))
  back.mission.restore_kept(state, arrays)
  assert back.mission.floor_share.kept_state() == kept
  # ...a save from before it: learnt afresh
  del state["floorShare"]
  back.mission.restore_kept(state, arrays)
  assert back.mission.floor_share.n == 0
  # ...the camera's, not the place's
  b.mission._fell()
  b.mission._stood_up()
  b.mission.fresh_drivers()
  b.forget_world()
  assert b.mission.floor_share.kept_state() == kept
  b.forget_world(new_robot=True)
  assert b.mission.floor_share.kept_state() == M.FloorShare().kept_state()
  assert "floorShare" not in _body("part").mission.kept_state()[0]


def test_a_flights_row_says_it_only_where_it_is_on():
  b = _body("flat-")
  _looks(b.mission, 6)
  mark = b.floor_share
  assert set(mark) == {"share", "frames", "used", "points"}
  assert (mark["frames"], mark["used"]) == (6, 6 - M.SHARE_FROM + 1)
