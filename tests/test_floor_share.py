"""The share its D435 reads long or short, learnt off its own floor, and what
its memories then take for a thing (#837, `mission.FloorShare`; docs/SimNotes.md,
"The floor read as a thing in the way"): each part of the rule by a direct
call, or on a body stood on a bare floor that looks where it stands."""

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
    assert out[0] is p and out[1] is z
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


@pytest.mark.parametrize("z, held", [(0.08, -M.SHARE_MAX), (-0.08, M.SHARE_MAX)])
def test_it_is_held_within_what_the_sheet_and_its_legs_allow(z, held):
  s = M.FloorShare()
  for _ in range(M.SHARE_FROM):
    s.learn(_floor(z=z), 1.25)
  assert abs(s.share) > M.SHARE_MAX and s.out == held


def test_the_margin_is_asked_after_the_share_is_out_and_only_where_the_knees_reach():
  """Past `KNEE_M` the floor's memory asks `wall_floor` itself, and a cell
  holding a point under it loses its free word: laid on the floor here, it
  would have kept it."""
  eye, axis = np.array([0.08, 0.0, 1.25]), np.array([0.766, 0.0, -0.643])
  s = M.FloorShare()
  s.share, s.n = -0.02, M.SHARE_FROM
  want = np.array([[1.0, 0.0, 0.085], [1.0, 0.0, 0.14], [1.8, 0.0, 0.085], [1.0, 0.0, 0.7]])
  read = s.read(eye + (want - eye) * 0.98, eye, axis, SHEET_K)
  want[0, 2] = 0.0
  assert np.allclose(read, want)
  # ...as read, the first stood over the margin: asked before, it was a thing
  raw = eye + (np.array([[1.0, 0.0, 0.085]]) - eye) * 0.98
  assert raw[0, 2] >= M.wall_floor(raw, eye, axis, SHEET_K)[0]
  # ...its margin alone before the share is used
  s.n = 0
  assert s.read(np.array([[1.0, 0.0, 0.085]]), eye, axis, SHEET_K)[0, 2] == 0.0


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
    monkeypatch.setattr(m, "fold", lambda p, *a, **kw: theirs.append((mi.floor_share.n, p.copy())))
  monkeypatch.setattr(mi.seen_floor, "fold", lambda pic, *a: theirs.append((mi.floor_share.n, pic.points.copy(), pic.z)))
  frame = mi._levelled(mi.depth.frame(mi.data, mi.waist_read()))
  t = float(mi.data.time)
  mi._frame, mi._frame_t, mi._frame_used_t, mi._frame_level = frame, t, t - 1.0, True
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  mi._layer_step()
  assert len(raw) == 3 and all(np.array_equal(p, frame.points) for p in raw)
  assert [x[0] for x in theirs] == [11, 11, 11]
  assert all(np.array_equal(x[1], theirs[0][1]) for x in theirs)
  assert not np.array_equal(theirs[0][1], frame.points)
  k = mi.floor_share.out
  assert np.allclose(theirs[2][2], frame.z / (1.0 + k), equal_nan=True)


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
