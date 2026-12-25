"""#837 lane C's offline placing from the camera pair (`scripts/camera_draw.py`,
`scripts/camera_vo.py`, `scripts/camera_replace.py`, `scripts/camera_walks.py`):
the rules the numbers rest on, each pinned with numbers made here. No sim, no
pictures, no OpenCV (the scripts run it through `uv run --with`)."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_draw as cd  # noqa: E402
import camera_replace as cr  # noqa: E402
import camera_vo as cv  # noqa: E402
import camera_walks as cw  # noqa: E402

MOUNT = {"x_m": 0.071, "z_m": 0.6, "baseline_m": 0.07, "pitch_down_deg": 15.0}
COLS = ["t", "hx", "hy", "hz", "hqw", "hqx", "hqy", "hqz"]


def _head(x=0.0, y=0.0, z=0.0, yaw=0.0):
  return np.array([0.0, x, y, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _mount():
  """The mount as camera_vo.run reads it off a first frame: head <- left camera (M, o)."""
  cams = cd.cameras(_head(), COLS, MOUNT)
  pos, fwd, up = cams["L"]
  return cv.cam_R(fwd, up), np.asarray(pos)


def test_the_left_camera_sits_left_of_the_heads_middle_pitched_down():
  cams = cd.cameras(_head(1.0, 2.0, 0.8, yaw=math.pi / 2), COLS, MOUNT)
  (pl, fwd, up), (pr, _, _) = cams["L"], cams["R"]
  # facing +y: left is -x, the mount's x is ahead (+y)
  assert np.allclose(pl, [1.0 - 0.035, 2.0 + 0.071, 1.4])
  assert np.allclose(pr, [1.0 + 0.035, 2.0 + 0.071, 1.4])
  assert np.allclose(fwd, [0.0, math.cos(math.radians(15)), -math.sin(math.radians(15))])
  assert abs(float(np.dot(fwd, up))) < 1e-12
  assert cd.pair_middle(cams) == pytest.approx([1.0, 2.071])


def _project(X, fx, fy, cx, cy):
  return np.array([fx * X[0] / X[2] + cx, fy * X[1] / X[2] + cy])


def test_each_lens_picture_is_a_pinhole_with_the_intrinsics_placing_reads():
  """The 3.6 mm picture is the render's middle, the 2.8 mm one the render area-resized: a point
  lands where `intrinsics` (and the stream's middle as the principal point) put it."""
  pair = {"lenses": {"f2.8": {"hfov_deg": 83.7}}, "part": {"sensor_px": [1456, 1088]}}
  Wr, Hr, fovy = cd.render_size(pair, "both")
  assert (Wr, Hr) == (936, 700)
  assert cd.RENDER_F_PX == pytest.approx((Hr / 2) / math.tan(math.radians(fovy) / 2))
  meta = {"renderFpx": cd.RENDER_F_PX, "W": Wr, "H": Hr, "fovy": fovy}
  X = np.array([0.4, -0.3, 2.5])
  u, v = _project(X, cd.RENDER_F_PX, cd.RENDER_F_PX, Wr / 2 - 0.5, Hr / 2 - 0.5)
  # f3.6: the middle 728x544
  fx, fy = cv.intrinsics("f3.6", meta)
  crop = (u - (Wr - 728) // 2, v - (Hr - 544) // 2)
  assert crop == pytest.approx(tuple(_project(X, fx, fy, 728 / 2 - 0.5, 544 / 2 - 0.5)))
  # f2.8: resized (a pixel centre u maps to (u + 0.5) s - 0.5)
  fx, fy = cv.intrinsics("f2.8", meta)
  assert (fx, fy) == pytest.approx((406.0, 405.6686), abs=1e-3)
  resized = ((u + 0.5) * 728 / Wr - 0.5, (v + 0.5) * 544 / Hr - 0.5)
  assert resized == pytest.approx(tuple(_project(X, fx, fy, 728 / 2 - 0.5, 544 / 2 - 0.5)))
  # ...which the lens's nominal focal length over the binned pixel is not
  assert cv.focal_px("f2.8", {"lenses": {"f2.8": {"focal_mm": 2.8}}, "part": {"pixel_um": 3.45}}) != pytest.approx(fx, abs=0.1)
  # f2.1: drawn at the stream's size, square pixels
  fx, fy = cv.intrinsics("f2.1", {"W": 728, "H": 544, "fovy": 83.6})
  assert fx == fy == pytest.approx(272 / math.tan(math.radians(41.8)))


def test_a_point_seen_by_both_cameras_comes_back_where_it_was():
  fx, fy, B, cx, cy = 406.0, 405.67, 0.07, 363.5, 271.5
  X = np.array([[0.4, -0.3, 2.5], [-1.0, 0.5, 6.0]])
  uvL = np.array([_project(p, fx, fy, cx, cy) for p in X])
  uvR = np.array([_project(p - [B, 0, 0], fx, fy, cx, cy) for p in X])     # the right camera B to the right
  assert np.allclose(uvR[:, 1], uvL[:, 1])
  got = cv.triangulate(uvL, uvL[:, 0] - uvR[:, 0], fx, fy, B, cx, cy)
  assert np.allclose(got, X)


def test_the_gyro_chain_composes_body_rates_in_order():
  dt = 0.01
  rates = np.zeros((201, 3))
  rates[1:101, 0] = math.radians(30)        # 0.3 rad about x first...
  rates[101:, 2] = math.radians(45)         # ...then 0.45 rad about z, in the turned frame
  G = cv.gyro_chain(rates, dt)
  def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
  def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
  assert np.allclose(G[0], np.eye(3))
  assert np.allclose(G[100], rx(math.radians(30)))
  assert np.allclose(G[200], rx(math.radians(30)) @ rz(math.radians(45)))
  assert not np.allclose(G[200], rz(math.radians(45)) @ rx(math.radians(30)))


def test_the_steps_verdict_refuses_in_order_and_on_the_gyro():
  P = cv.P
  ok = dict(inliers=P["min_inliers"], tracked=P["min_inliers"], spread=P["min_cells"], gyro_off_deg=P["gyro_deg"])
  assert cv.verdict(**ok) == ""
  assert cv.verdict(**{**ok, "inliers": P["min_inliers"] - 1}) == "few"
  assert cv.verdict(**{**ok, "tracked": int(P["min_inliers"] / P["min_ratio"]) + 1}) == "share"
  assert cv.verdict(**{**ok, "spread": P["min_cells"] - 1}) == "spread"
  assert cv.verdict(**{**ok, "gyro_off_deg": P["gyro_deg"] + 0.01}) == "gyro"
  # the first reason wins
  assert cv.verdict(inliers=1, tracked=100, spread=0, gyro_off_deg=9.0) == "few"
  assert cv.cells(np.array([[1, 1], [727, 543], [400, 300], [401, 301]]), 728, 544) == 3


def _walk(n=1201, speed=0.3, turn=0.0):
  """A straight walk at `speed` m/s along x, sampled at 10 Hz, heading turning `turn` rad/s."""
  t = np.arange(n) * 0.1
  true = np.stack([speed * t, np.zeros(n), np.zeros(n)], 1)
  return t, true


def test_the_windows_read_a_heading_drift_in_degrees_a_minute_and_a_scale_error_per_metre():
  t, true = _walk()
  drift = true.copy()
  drift[:, 2] = math.radians(1.5) * t / 60                     # 1.5 deg a minute
  hd, _ = cv.windows(drift, true, t, 60.0)
  assert np.allclose(hd, 1.5, atol=0.01)
  scaled = true.copy()
  scaled[:, 0] *= 1.02                                          # 2 % long
  hd, pm = cv.windows(scaled, true, t, 60.0)
  assert np.allclose(hd, 0.0) and np.allclose(pm, 0.02, atol=1e-3)
  fs = cv.from_start(scaled, true)
  assert fs["endPosM"] == pytest.approx(0.02 * true[-1, 0], abs=1e-3)


def test_the_fusion_follows_vo_where_accepted_and_the_legs_where_refused():
  t, true = _walk(301)
  gyro = np.zeros(len(t))                                       # the gyro: no turn
  vo = true.copy()
  vo[:, 2] = math.radians(2.0)                                  # VO says the heading is 2 deg
  legs = true.copy()
  legs[:, 0] *= 0.5                                             # the legs: half the distance
  out = cv.fuse(vo, legs, gyro, np.ones(len(t), bool), t)
  assert abs(math.degrees(out[-1, 2]) - 2.0) < 0.25            # pulled toward VO (wn 0.05: ~30 s)
  out = cv.fuse(vo, legs, gyro, np.zeros(len(t), bool), t)
  assert math.degrees(out[-1, 2]) == pytest.approx(2.0)          # the start's, carried by the gyro
  assert math.hypot(*(out[-1, :2] - out[0, :2])) == pytest.approx(0.5 * true[-1, 0])


def test_a_routes_walk_is_read_route_by_route_from_its_start():
  phase = ["look:a", "look:a", "a", "a", "look:b", "b", "b"]
  assert cv.route_segments(phase) == [("a", [0, 1, 2, 3]), ("b", [4, 5, 6])]
  assert cr.segments(np.array(phase), split=True) == [[0, 1, 2, 3], [4, 5, 6]]
  assert cr.segments(np.array(phase), want={"a", "b"}) == [[2, 3], [5, 6]]
  est = np.array([[5.0, 5.0, 1.0], [6.0, 5.0, 1.0]])
  true = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  e = cv.reanchor(est, true, 0)
  assert np.allclose(e[0], [0, 0, 0]) and np.allclose(e[1], [math.cos(-1.0), math.sin(-1.0), 0.0])


def test_a_belief_is_compared_with_a_remembered_view_in_the_cameras_own_frame():
  """A View's planar yaw is its camera's x axis (cam_R: x right, y down, z ahead), -90 deg from
  the head's heading: compared with the head's own heading, every view along the robot's way was
  60-120 deg off and 16 of 55 dev re-placings found no candidate at all."""
  M, o = _mount()
  head = (3.0, -1.0, 0.7)
  cams = cd.cameras(_head(head[0], head[1], 0.0, head[2]), COLS, MOUNT)
  pos, fwd, up = cams["L"]
  view_planar = (pos[0], pos[1], cv.yaw_of(cv.cam_R(fwd, up)))
  got = cr.belief_camera(head, M, o)
  assert got == pytest.approx(view_planar)
  assert abs(math.degrees(cv.wrap(view_planar[2] - head[2]))) == pytest.approx(90.0)


def _cam_pose(z=0.7924 + 0.6, pitch_deg=15.0, yaw=0.0, x=0.0):
  p = math.radians(pitch_deg)
  fwd = np.array([math.cos(p) * math.cos(yaw), math.cos(p) * math.sin(yaw), -math.sin(p)])
  up = np.array([math.sin(p) * math.cos(yaw), math.sin(p) * math.sin(yaw), math.cos(p)])
  return cv.cam_R(fwd, up), np.array([x, 0.0, z])


def _try(n, cells=6, **pose):
  Rw, pw = _cam_pose(**pose)
  return (SimpleNamespace(mount=MOUNT), (n, cells, Rw, pw))


def test_a_re_placing_is_refused_off_the_robots_own_height_and_tilt():
  assert cr.upright(*_cam_pose(), MOUNT) == pytest.approx((0.0, 0.0), abs=1e-9)
  dz, tilt = cr.upright(*_cam_pose(z=1.392 - 0.17), MOUNT)
  assert dz == pytest.approx(0.17, abs=1e-3)
  assert cr.decide([_try(100, z=1.392 - 0.17)])[1] == "upright"   # dev's one wrong global re-placing
  assert cr.decide([_try(100, pitch_deg=20.0)])[1] == "upright"
  assert cr.decide([_try(100, pitch_deg=18.0)])[1] == "ok"


def test_a_re_placing_needs_inliers_spread_and_no_rival_elsewhere():
  R = cr.R
  assert cr.decide([])[1] == "none"
  assert cr.decide([(None, None)])[1] == "none"
  assert cr.decide([_try(R["min_inliers"] - 1)])[1] == "few"
  assert cr.decide([_try(100, cells=R["min_cells"] - 1)])[1] == "spread"
  # a rival: nearly as many inliers, somewhere else
  assert cr.decide([_try(100), _try(int(100 * R["rival_share"]), x=R["rival_m"] + 0.1)])[1] == "rival"
  assert cr.decide([_try(100), _try(100, yaw=math.radians(R["rival_deg"] + 1))])[1] == "rival"
  # the same place seen twice is no rival; nor is a weaker answer elsewhere
  assert cr.decide([_try(100), _try(99, x=0.2)])[1] == "ok"
  assert cr.decide([_try(100), _try(int(100 * R["rival_share"]) - 1, x=5.0)])[1] == "ok"
  best, why = cr.decide([_try(40), _try(100, x=0.3)])
  assert why == "ok" and best[1][0] == 100
  assert cr.judged(0.25, 2.0) == "right" and cr.judged(0.3, 1.0) == "loose" and cr.judged(0.51, 0.0) == "wrong"


def test_views_are_laid_every_half_metre_or_twenty_degrees():
  poses = [(0.1 * i, 0.0, 0.0) for i in range(21)] + [(2.0, 0.0, math.radians(5 * i)) for i in range(1, 9)]
  marks = cr.walked_marks(poses, 0.5, 20.0)
  assert marks[:5] == [0, 5, 10, 15, 20]
  assert [poses[k][2] for k in marks[5:]] == pytest.approx([math.radians(20), math.radians(40)])
  assert cr.walked_marks(poses, 1.0, first=1.0)[:2] == [10, 20]


def test_a_lamp_change_is_a_new_set_of_lamps():
  fr = [{"lamps": {"L": [1, 2, 3]}}, {"lamps": {"L": [3, 2, 1]}}, {"lamps": {"L": [2, 3, 4]}}]
  assert cv.changes(fr).tolist() == [False, False, True]


def test_the_robots_bodies_are_its_roots_whole_subtree():
  # world 0; a table 1; the robot 2 with a leg 3, a head 4 and a hand 5 under the head; a cup 6
  model = SimpleNamespace(body_parentid=np.array([0, 0, 0, 2, 2, 4, 0]), nbody=7)
  assert cw.robot_bodies(model, inside=4) == [2, 3, 4, 5]


def test_the_other_robot_drawn_is_this_ones_bodies_later_and_never_on_top_of_the_cameras():
  names = np.array(["world", "pluggybot", "left_hand", "table"])
  xpos = np.zeros((3, 4, 3))
  xpos[:, 1, 0] = [0.0, 0.5, 3.0]                     # the robot's root walks along x
  xquat = np.tile([1.0, 0, 0, 0], (3, 4, 1))
  bodies = {"names": names, "xpos": xpos, "xquat": xquat}
  state, drawn = cd.state_at(bodies, 0, [1, 2], ghost_j=2, ghost_root="pluggybot", cam=[0.0, 0.0])
  assert drawn and state["names"][4:] == ["r2_pluggybot", "r2_left_hand"]
  assert state["pos"][4][0] == 3.0
  state, drawn = cd.state_at(bodies, 0, [1, 2], ghost_j=1, ghost_root="pluggybot", cam=[0.0, 0.0])
  assert not drawn and len(state["names"]) == 4      # 0.5 m off the cameras: not drawn


def test_a_vo_run_on_every_nth_frame_is_read_at_its_own_frames():
  """`combine` drew each query at the VO run's index: on a run of every 2nd frame, a query 1 m along
  was drawn from 0.5 m along."""
  frames = [{"tick": 10 * i} for i in range(9)]
  assert cr.frame_index(frames, [0, 20, 40, 60, 80]) == [0, 2, 4, 6, 8]
  assert cr.frame_index(frames, [10 * i for i in range(9)]) == list(range(9))


def test_the_legs_reckoning_is_carried_to_the_head_by_the_waist():
  odo = np.array([[1.0, 2.0, 0.3], [1.5, 2.0, 0.4]])
  got = cr.legs_track(odo, [0.0, -0.2])
  assert got[:, :2] == pytest.approx(odo[:, :2]) and got[:, 2] == pytest.approx([0.3, 0.2])
  assert odo[1, 2] == 0.4                                      # the legs' own left as they were


def test_the_pictures_read_count_the_left_every_step_the_right_at_keyframes_and_each_query():
  t, true = _walk(11, speed=1.0)                               # 0.1 m a frame
  true[6:, 0] = true[5, 0]                                     # still from the 6th frame on
  kf = np.zeros(11, bool)
  kf[[0, 4]] = True
  vo = cr.pictures(t, true, kf, vo=True, queries=[3])
  assert vo["walkedM"] == pytest.approx(0.5) and vo["walkingS"] == pytest.approx(0.5)
  assert vo["left"]["total"] == 12 and vo["right"]["total"] == 2 and vo["read"]["total"] == 14
  assert vo["pairsIfBoth"]["total"] == 11
  assert vo["left"]["perWalkingS"] == pytest.approx(6 / 0.5)   # frames 1-5 walking, the query in frame 3
  legs = cr.pictures(t, true, kf, vo=False, queries=[3, 5])
  assert legs["read"]["total"] == 2 and legs["right"]["total"] == 0
  assert legs["read"]["perM"] == pytest.approx(2 / 0.5)


def test_the_bar_is_the_flown_belief_against_the_truth():
  truth = np.array([[0.0, 0.0, 3.1], [1.0, 0.0, 0.0]])
  belief = np.array([[0.3, 0.4, -3.1], [1.0, 0.0, 0.0]])
  ep, eh = cr.bar_errors(belief, truth)
  assert ep == pytest.approx([0.5, 0.0]) and eh == pytest.approx([math.degrees(2 * math.pi - 6.2), 0.0])
  assert cr.spread([0.1, 0.2, 0.9]) == {"median": 0.2, "p95": 0.83, "max": 0.9, "n": 3}


def test_a_re_placing_against_a_memory_laid_off_is_judged_where_that_memory_puts_the_robot():
  """A memory laid at the robot's own estimate is off the world by that estimate's error, and every
  re-placing against it is too: judged against the world alone, all 13 of dev's were WRONG."""
  pose = np.array([2.0, 1.0, 0.3])
  assert cr.in_memory(pose, (np.zeros(2), np.zeros(2), 0.0)) == pytest.approx(pose)
  lay = (np.array([1.0, 1.0]), np.array([2.5, 1.0]), math.radians(10.0))   # laid 1.5 m on, turned 10 deg
  got = cr.in_memory(pose, lay)
  c, s = math.cos(math.radians(10.0)), math.sin(math.radians(10.0))
  assert got == pytest.approx([2.5 + c, 1.0 + s, 0.3 + math.radians(10.0)])
  assert cr.in_memory(np.array([1.0, 1.0, 0.0]), lay)[:2] == pytest.approx([2.5, 1.0])


def test_a_routes_walk_fuses_each_route_afresh_from_its_warp():
  """At a warp the legs' and IMU's heading is set to the truth's and VO's is not: one fusion across
  the warp pulled the heading back toward VO's pre-warp heading through the next route."""
  t, true = _walk(601)
  m = 300                                                      # the warp: the truth turns 90 deg at once
  true[m:, 2] = math.radians(90.0)
  gyro = true[:, 2].copy()                                     # the legs' and IMU's heading, set at the warp
  vo = true.copy()
  vo[m:, 2] = 0.0                                              # VO's carried on from before the warp
  acc = np.ones(len(t), bool)
  out = cv.fuse_routes(vo, true, gyro, acc, t, [list(range(m)), list(range(m, len(t)))])
  assert math.degrees(cv.wrap(out[-1, 2] - out[m, 2])) == pytest.approx(0.0, abs=1e-6)
  whole = cv.fuse(vo, true, gyro, acc, t)
  assert abs(math.degrees(cv.wrap(whole[-1, 2] - whole[m, 2]))) > 30.0


def _refused_walk(pelvis, waist):
  """Every frame refused and no noise: the estimate carried by `camera_vo.refused_step` from the
  truth's first pose, against the true left camera of a made-up body (the pelvis's x, y and heading a
  frame, the waist's angle a frame; the head on the pelvis's vertical). The worst gap, m."""
  M, o = _mount()

  def cam(k):
    x, y, yaw = pelvis[k]
    pos, fwd, up = cd.cameras(_head(x, y, 0.8, yaw=yaw + waist[k]), COLS, MOUNT)["L"]
    return cv.cam_R(fwd, up), np.asarray(pos)

  R, t = cam(0)
  worst = 0.0
  for k in range(1, len(pelvis)):
    (Rp, _), (Rt, tt) = cam(k - 1), cam(k)
    dx, dy = pelvis[k][0] - pelvis[k - 1][0], pelvis[k][1] - pelvis[k - 1][1]
    c, s = math.cos(pelvis[k - 1][2]), math.sin(pelvis[k - 1][2])
    R, t = cv.refused_step(R, t, Rp.T @ Rt, c * dx + s * dy, -s * dx + c * dy, waist[k - 1], M, o)
    worst = max(worst, float(np.linalg.norm(t - tt)))
  return worst


def test_a_refused_step_keeps_the_camera_on_its_lever_arm_and_the_legs_on_the_pelvis():
  """A refused frame's pose is the gyro's turn and the legs' step (C69's review): turned on the spot
  the camera swings round the head on its 8 cm arm, and a step is laid along the PELVIS's heading,
  never the head's, which the waist turns away from it."""
  n = 30
  turn = [(0.0, 0.0, math.radians(90.0) * k / (n - 1)) for k in range(n)]
  assert _refused_walk(turn, [0.0] * n) < 1e-3
  ahead = [(1.0 * k / (n - 1), 0.0, 0.0) for k in range(n)]
  assert _refused_walk(ahead, [0.5 * k / (n - 1) for k in range(n)]) < 1e-3


def test_a_routes_walk_draws_its_seed_again_after_every_warp():
  """`start_at` builds the drivers afresh with the mission's own draws, so a routes flight's seed is
  drawn after the warp, never before it (C69's review: hb1 and hb2 flew the first robot's draws while
  their json named their own)."""
  import mujoco
  from pluggybot.body import body_for
  from pluggybot.humanoid import model as hm
  from pluggybot.perception.imu import Imu
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=""))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data, noise="camera-walks")
  try:
    drawn = cw.start(body, (0.5, 0.0, 0.3), "h1")
    imu = body.mission.stand.trunk.imu
    assert np.allclose(imu.gyro_bias, Imu("drift:h1:pelvis").gyro_bias)
    assert drawn["gyroOffsetDegS"] == [round(math.degrees(v), 4) for v in imu.gyro_bias]
  finally:
    body.close()


def test_a_walk_makes_its_folder_before_the_flight_writes_into_it(tmp_path, monkeypatch):
  """`hds.fly` writes the dense log itself, before `save` makes the folder: a whole flight was lost."""
  class Flown(Exception):
    pass
  seen = {}

  def fly(seed, start, **kw):
    seen["folder"] = Path(kw["dense"]).parent.is_dir()
    raise Flown
  monkeypatch.setattr(cw.hds, "Tracker", cw.hds.Tracker)      # walk() sets it; put back after
  monkeypatch.setattr(cw.hds, "fly", fly)
  with pytest.raises(Flown):
    cw.walk("luca", tmp_path / "new" / "folder")
  assert seen["folder"]


def test_a_routes_flight_saves_what_it_flew_when_a_get_up_never_stands(tmp_path, monkeypatch):
  """A route whose get-up never stood (`Stuck`) ends the flight, and the routes before it are saved."""
  from pluggybot.lifecycle import Stuck

  class Body:
    falls, walks = 0, 0

    def start_at(self, *pose): pass
    def start_discovery(self): pass
    def look_around_routine(self): return "look"
    def go_to_routine(self, *goal, timeout): return "walk"
    def true_pose(self): return (0.0, 0.0, 0.0)
    def close(self): pass

    def run(self, routine):
      if routine == "walk":
        self.walks += 1
        if self.walks == 2:
          raise Stuck({"why": "stuck", "at": [0.0, 0.0], "fellT": 1.0, "t": 21.0})
      return True

  class Tracker:
    def __init__(self, body, dense): self.phase, self.head_rows = None, []
    def rebase(self): pass
  saved = []
  monkeypatch.setattr(cw.hds, "_life", lambda: (SimpleNamespace(data=SimpleNamespace(time=0.0)), Body(), None))
  monkeypatch.setattr(cw.hds, "draws", lambda body, seed: {})
  monkeypatch.setattr(cw, "CamTracker", Tracker)
  monkeypatch.setattr(cw, "ROUTES", {r: ((0.0, 0.0, 0.0), (1.0, 0.0)) for r in ("a", "b", "c")})
  monkeypatch.setattr(cw, "save", lambda out, name, tr, run: saved.append(run))
  cw.routes(["a", "b", "c"], "h1", tmp_path, "routes")
  assert len(saved) == 1
  assert [x["route"] for x in saved[0]["routes"]] == ["a"]
  assert saved[0]["stuck"]["route"] == "b"


def test_a_head_log_with_a_gap_is_refused_wherever_it_is_read(tmp_path, monkeypatch):
  """The head log's rows are the odometry's ticks, which a get-up skips: integrated as one 10 ms tick,
  the turn of a fall never entered the gyro's chain, and frames were picked as if 0.1 s apart."""
  cols = ["t", "hx", "hy", "hz", "hqw", "hqx", "hqy", "hqz", "waist", "aqw", "aqx", "aqy", "aqz", "gx", "gy", "gz"]
  t = np.arange(0.0, 2.0, 0.01)
  t[100:] += 3.0                                               # a get-up's 3 s, no rows
  rows = np.zeros((len(t), len(cols)))
  rows[:, 0], rows[:, cols.index("hqw")], rows[:, cols.index("aqw")] = t, 1.0, 1.0
  cv.even_rows(np.arange(0.0, 2.0, 0.01))
  with pytest.raises(ValueError, match="get-up"):
    cv.even_rows(t)
  seen = []                                                    # every reader asks the guard before reading on
  def guard(x):
    seen.append(np.asarray(x, float).copy())
    raise ValueError("refused")
  monkeypatch.setattr(cv, "even_rows", guard)
  np.savez(tmp_path / "w_head.npz", columns=np.array(cols), rows=rows)
  (tmp_path / "pair.json").write_text("{}")
  (tmp_path / "f").mkdir()
  (tmp_path / "f" / "frames.json").write_text('{"pair": {}, "frames": [{}]}')
  readers = {"gyro_check": lambda: cv.gyro_check(rows, cols),
             "camera_draw": lambda: cd.main([str(tmp_path / "w_head.npz"), str(tmp_path / "out"),
                                             "--pair", str(tmp_path / "pair.json")]),
             "camera_vo.run": lambda: cv.run(tmp_path / "f", str(tmp_path / "w"), "f2.8")}
  for name, read in readers.items():
    n = len(seen)
    try:
      read()
    except Exception:
      pass
    assert len(seen) == n + 1 and np.array_equal(seen[-1], t), f"{name} read the head log without the guard"


def test_a_memory_laid_at_the_estimate_of_a_routes_walk_is_fused_route_by_route():
  """A memory laid where the robot believed it stood, on a routes walk: one fusion across a warp laid
  the next route's views pulled toward VO's heading from before it (C69's review)."""
  t, true = _walk(601)
  m = 300
  true[m:, 2] = math.radians(90.0)
  gyro = true[:, 2].copy()
  vo = true.copy()
  vo[m:, 2] = 0.0
  acc = np.ones(len(t), bool)
  phase = np.array(["look:a"] * 20 + ["a"] * (m - 20) + ["look:b"] * 20 + ["b"] * (len(t) - m - 20))
  out = cr.memory_estimate(vo, true, gyro, acc, t, phase)
  assert math.degrees(cv.wrap(out[-1, 2] - out[m, 2])) == pytest.approx(0.0, abs=1e-6)
  one = cr.memory_estimate(vo, true, gyro, acc, t, np.array(["walk"] * len(t)))
  assert abs(math.degrees(cv.wrap(one[-1, 2] - one[m, 2]))) > 30.0


def test_the_blend_lays_a_refused_step_along_the_pelvis_and_turns_with_the_waist():
  """The blend's track is the head's (VO measures the head) and the legs and the gyro are the pelvis's:
  with every frame refused and the waist turned against the pelvis, the believed camera must stay on the
  true camera (C69's review: the step was laid along the head's heading, and the heading never turned
  with the waist)."""
  n = 201
  t = np.arange(n) * 0.1
  x = np.linspace(0.0, 1.0, n)                                  # the pelvis walks 1 m straight, heading 0
  waist = np.linspace(0.3, 0.8, n)                              # the waist turns 0.3 -> 0.8 rad against it
  legs = np.column_stack([x, np.zeros(n), np.zeros(n)])
  head = np.column_stack([x, np.zeros(n), waist])               # the head's body on the pelvis's vertical
  out = cv.fuse(head.copy(), legs, np.zeros(n), np.zeros(n, bool), t, waist=waist)
  o = (0.071, 0.035)                                            # a camera ahead of and left of the head's axis
  def camera(p):
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    return np.column_stack([p[:, 0] + c * o[0] - s * o[1], p[:, 1] + s * o[0] + c * o[1]])
  assert np.abs(camera(out) - camera(head)).max() < 1e-3
  segs = [list(range(100)), list(range(100, n))]
  out = cv.fuse_routes(head.copy(), legs, np.zeros(n), np.zeros(n, bool), t, segs, waist=waist)
  assert np.abs(camera(out) - camera(head)).max() < 1e-3


def test_the_draw_reads_each_recorded_array_once_a_frame():
  """An npz decompresses an array whole at every read: drawing the second robot's bodies read the
  quaternions once a body, 1.5 s of a frame whose eye took 0.17 s (C69's eye timing)."""
  n, own = 50, [3, 4, 5]
  arrays = {"names": np.array([f"b{i}" for i in range(8)]), "xpos": np.zeros((n, 8, 3)), "xquat": np.zeros((n, 8, 4))}
  arrays["xpos"][40, :, 0] = 5.0                               # the robot 30 s on stands 5 m off: drawn
  reads = {}
  class Archive(dict):
    def __getitem__(self, k):
      reads[k] = reads.get(k, 0) + 1
      return dict.__getitem__(self, k)
  state, drawn = cd.state_at(Archive(arrays), 10, own, 40, "b3", [0.0, 0.0])
  assert drawn and len(state["names"]) == 8 + len(own)
  assert max(reads.values()) == 1, reads
