"""The levers #816's stage 2 tries beside the depth camera's band, its second
round (`humanoid.mission.Levers`), each off by default and never served:
the map rule (`placed`), the waist sweep (`sweep`) and the massless tilt
(`tilt`). Direct calls, a made-up match and bodies in a small room, one
walking a metre: no flight."""

import copy
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import HumanoidBody
from pluggybot.humanoid import mission
from pluggybot.humanoid.mission import (DEPTH_PERIOD, SWEEP_AFTER_M, TILT_UP_RAD, WARP_M, Levers,
                                        Unpinned)
from pluggybot.mapping.occupancy_grid import OccupancyGrid
from pluggybot.mapping.scan_match import KNOWN_SCANS, UNPLACED, Match, ScanMatcher
from pluggybot.perception.depth import MAX_Z, NOISE_K, TILT_RATE, DepthCamera
from pluggybot.perception.lidar import Scan

#: A 4 x 3 m box room round the robot, which stands at the origin facing +x
#: (`test_d435_band.ROOM`).
ROOM = "".join(
  f'<geom name="wall_{i}" type="box" size="{sx} {sy} 1.2" pos="{x} {y} 1.2"/>'
  for i, (sx, sy, x, y) in enumerate([(0.02, 1.5, 3.0, 0.0), (0.02, 1.5, -1.0, 0.0),
                                      (2.0, 0.02, 1.0, 1.5), (2.0, 0.02, 1.0, -1.5)]))


#: A 5 x 2 m hall round the robot, its far wall 4 m ahead: past the depth
#: camera's 3 m, and inside the ~4.8 m its top rows bring down into the band
#: at the mount's pitch.
HALL = "".join(
  f'<geom name="hall_{i}" type="box" size="{sx} {sy} 1.2" pos="{x} {y} 1.2"/>'
  for i, (sx, sy, x, y) in enumerate([(0.02, 1.0, 4.0, 0.0), (0.02, 1.0, -1.0, 0.0),
                                      (2.5, 0.02, 1.5, 1.0), (2.5, 0.02, 1.5, -1.0)]))


#: One panel 5.5 m ahead on an open floor: past where the cull leaves out
#: what a 3 m range gate can never pass (~4.5 m at the image's corner).
PANEL = '<geom name="panel" type="box" size="0.05 0.4 1.2" pos="5.5 0 1.2"/>'


@pytest.fixture(scope="module")
def room():
  return _room()


def _match(why: str, pose=(0.0, 0.0, 0.0), held: int = 0) -> Match:
  """A made-up verdict on a scan taken at `pose`, `held` directions kept."""
  return Match(pose, why in ("ok", "found", "doubted"), why, 0, math.inf, 0.0, (0.0, 0.0, 0.0),
               held, (0.0, 0.0, 0.0))


def _room(scenery: str = ROOM):
  model = mujoco.MjSpec.from_string(hm.body_xml(hm.CHOSEN, scenery=scenery)).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return model, data


def test_levers_read_and_write_their_list():
  """An arm is a set of levers, read off the instruments' comma list and
  written back the same; an unknown one is refused, and the camera's own
  (`tilt`, `reach`) with the LIDAR's band."""
  lv = Levers.parse("tilt, placed,reach=6")
  assert lv == Levers(placed=True, tilt=True, reach_m=6.0)
  assert str(lv) == "placed,tilt,reach=6" and Levers.parse(str(lv)) == lv
  assert Levers.parse(None) == Levers.parse("") == Levers() and str(Levers()) == ""
  for bad in ("sweeps", "reach", "placed=1"):
    with pytest.raises(ValueError):
      Levers.parse(bad)


def test_a_matcher_that_lays_only_what_it_placed_keeps_the_rest_out_but_while_the_pose_is_known():
  """With `placed`, a scan the matcher could not place -- too little map
  under it, too few points on walls, no direction fixed -- stays out of the
  map, and one it placed goes in as ever; but for `KNOWN_SCANS` scans laid
  after the pose was put where the world says it is (`pose_known`), each
  goes in. A fall ends that window; the map's loss does not (a stand-up
  warps the body first and drops the map after). Off, every one goes in as
  before; and only a matcher with it on writes the window into a save."""
  grid = OccupancyGrid(x_min=-2, y_min=-2, x_max=2, y_max=2, resolution=0.05)
  base = ScanMatcher(grid)
  assert all(base.fuses(_match(why)) for why in UNPLACED)
  base.pose_known()
  assert base.known == 0 and "knownLeft" not in base.kept_state()[0]
  m = ScanMatcher(grid, placed=True)
  assert UNPLACED == {"no map", "sparse", "unconstrained"}
  assert not any(m.fuses(_match(why)) for why in UNPLACED)
  assert m.counts["unlaid"] == 3
  assert m.fuses(_match("ok")) and m.fuses(_match("anchored"))
  m.pose_known()
  for k in range(KNOWN_SCANS):
    pose = (0.02 * k, 0.0, 0.0)                     # ...moved past FUSE_M each time
    assert m.fuses(_match("sparse", pose)), k
    m.fused(pose)
  assert not m.fuses(_match("sparse", (1.0, 0.0, 0.0)))
  m.pose_known()
  m.forget()
  assert m.known == KNOWN_SCANS
  state, arrays = m.kept_state()
  back = ScanMatcher(grid, placed=True)
  back.restore_kept(state, arrays)
  assert back.known == KNOWN_SCANS
  m.fell()
  assert m.known == 0 and not m.fuses(_match("no map"))


def test_the_map_rule_reaches_the_robots_map_and_a_start_and_a_fix_open_its_window(room):
  """Through the body (`Levers(placed=True)`, `body_for`): the depth
  camera's first frame, nothing mapped under it ("no map"), stays out of
  the map until the pose is known -- a start (`start_at`), or a station's
  fix that moves the belief and drops the map (`_fix_at`) -- and then goes
  in. A body without the lever lays it at once, as round 1's did."""
  model, data = room
  t = float(data.time)
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                  levers=Levers(placed=True))
  assert isinstance(body, HumanoidBody)
  mi = body.mission
  try:
    assert mi.matcher.placed and mi.matcher.known == 0
    before = mi.grid.grid.copy()
    mi._scan_step()
    assert mi.matcher.last.why == "no map" and (mi.grid.grid == before).all()
    body.start_at(0.0, 0.0, 0.0)
    assert mi.matcher.known == KNOWN_SCANS
    data.time = t + DEPTH_PERIOD
    mi._scan_step()
    assert (mi.grid.grid != before).any() and mi.matcher.known == KNOWN_SCANS - 1
    # ...and a station's fix that moves the belief opens it again
    mi.matcher.known = 0
    frame = SimpleNamespace(to_world=lambda lx, ly: (lx + 1.0, ly), yaw=0.0)
    mi.stations, mi.station = {"here": (frame, (58, 59))}, "here"
    assert body._fix_at(SimpleNamespace(x=0.0, y=0.0, yaw=0.0)) is not None
    assert mi.matcher.known == KNOWN_SCANS and not mi.grid.grid.any()
  finally:
    data.time = t
    body.close()
  plain = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435")
  try:
    before = plain.mission.grid.grid.copy()
    plain.mission._scan_step()
    assert not plain.mission.matcher.placed
    assert plain.mission.matcher.last.why == "no map" and (plain.mission.grid.grid != before).any()
  finally:
    data.time = t
    plain.close()
  with pytest.raises(ValueError):
    HumanoidBody(model, data, realtime=False, levers=Levers(tilt=True))


def test_a_belief_walked_unpinned_counts_its_legs_never_a_correction_nor_a_warp():
  """The sweep's trigger (`Unpinned`): the belief's walk between two matched
  scans, from where the last match left it -- never the match's own jump,
  nor a warp's (`WARP_M`). A fit of every direction pinned it again, as do a
  relocation, an anchor's scan and any scan while the pose is known; a fit
  that held a direction does not. It rides a restart."""
  u = Unpinned()
  u.seen((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), _match("sparse"), known=False)
  u.seen((0.3, 0.0, 0.0), (0.4, 0.0, 0.0), _match("unconstrained"), known=False)
  assert u.m == pytest.approx(0.3)
  # ...walked 0.1 from where the last left it; the fit's 0.15 back is no walk
  u.seen((0.5, 0.0, 0.0), (0.35, 0.0, 0.0), _match("ok", held=1), known=False)
  assert u.m == pytest.approx(0.4) and u.pinned == 0
  u.seen((0.35 + WARP_M + 0.1, 0.0, 0.0), (1.0, 0.0, 0.0), _match("sparse"), known=False)
  assert u.m == pytest.approx(0.4)
  u.seen((1.1, 0.0, 0.0), (1.1, 0.0, 0.0), _match("ok"), known=False)
  assert u.m == 0.0 and u.pinned == 1
  for k, (why, known) in enumerate([("anchored", False), ("relocated", False), ("sparse", True)]):
    u.m = 1.0
    u.seen((1.1, 0.0, 0.0), (1.1, 0.0, 0.0), _match(why), known=known)
    assert u.m == 0.0 and u.pinned == 2 + k, why
  u.seen((1.6, 0.0, 0.0), (1.6, 0.0, 0.0), _match("sparse"), known=False)
  back = Unpinned()
  back.restore_kept(u.kept_state())
  assert (back.m, back.pinned, back.after) == (pytest.approx(0.5), 4, (1.6, 0.0))


def test_a_walk_sweeps_only_with_the_lever_its_belief_unpinned_on_its_feet_hands_at_rest(
    room, monkeypatch):
  """Whether a walk stops to sweep (`_look_again_due`): only with the lever,
  once the belief has walked `SWEEP_AFTER_M` unpinned -- fed by every scan
  matched (`_match`), pinned by any while the pose is known -- on its feet,
  and both hands at rest holding nothing; the lever is the depth camera's
  band's."""
  model, data = room
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                  levers=Levers(placed=True, sweep=True))
  mi = body.mission
  try:
    monkeypatch.setattr(mi.matcher, "match", lambda pose, *a, **kw: _match("sparse", tuple(pose)))
    mi._match([], [])
    x, y, th = mi.pose
    mi._set_pose(x + 0.2, y, th)
    mi._match([], [])
    assert mi.unpinned.m == pytest.approx(0.2)
    mi.matcher.known = 3
    mi._match([], [])
    assert mi.unpinned.m == 0.0
    assert not mi._look_again_due()
    mi.unpinned.m = SWEEP_AFTER_M
    # ...only where its map holds walls within the camera's reach: none yet
    assert not mi._look_again_due()
    cx, cy = mi.grid.world_to_cell(2.0, 0.0)
    mi.grid.grid[cy - 30:cy + 30, cx] = 5.0
    mi._frame_t = 1.0                              # ...read again at the next frame
    assert mi._look_again_due()
    cx, cy = mi.grid.world_to_cell(3.5, 0.0)       # ...past the camera's 3 m each way
    mi.grid.grid[:] = 0.0
    mi.grid.grid[cy - 30:cy + 30, cx] = 5.0
    mi._frame_t = 2.0
    assert not mi._look_again_due()
    mi.grid.grid[:] = 0.0
    cx, cy = mi.grid.world_to_cell(2.0, 0.0)
    mi.grid.grid[cy - 30:cy + 30, cx] = 5.0
    mi._frame_t = 3.0
    assert mi._look_again_due()
    side = hm.SIDES[0]
    mi.reach.phase[side] = "carried"
    assert not mi._look_again_due()
    mi.reach.phase[side] = "rest"
    mi.legs = "getup"
    assert not mi._look_again_due()
    mi.legs = "stand"
    assert mi._look_again_due()
  finally:
    body.close()
  off = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                 levers=Levers(placed=True))
  try:
    # ...walls in reach, as above: only the lever says no
    off.mission.unpinned.m = SWEEP_AFTER_M
    cx, cy = off.mission.grid.world_to_cell(2.0, 0.0)
    off.mission.grid.grid[cy - 30:cy + 30, cx] = 5.0
    assert off.mission._walls_near() and not off.mission._look_again_due()
  finally:
    off.close()
  with pytest.raises(ValueError):
    HumanoidBody(model, data, realtime=False, levers=Levers(sweep=True))


def test_a_walk_unpinned_stops_sweeps_its_waist_lays_what_it_sees_and_goes_on(monkeypatch):
  """THE SWEEP (`Levers.sweep`), shortened to 30 deg each side: a walk whose
  belief has gone `SWEEP_AFTER_M` unpinned stops -- its legs to the standing
  policy -- turns its waist to each side and home, every frame on the way
  gathered and none laid alone, matched as one view once it is home (the
  room's walls fix all three directions) and each frame laid, and goes on
  to arrive; the walk counts none of the sweep against its patience
  (`held_s`), and the belief's walk unpinned starts again."""
  model, data = _room()
  # ...30 deg, as 15 left the room's weakest direction (sideways and turning
  # together) under the matcher's DEGENERATE: held, no pin
  monkeypatch.setattr(mission, "SWEEP_RAD", math.radians(30.0))
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                  levers=Levers(placed=True, sweep=True))
  mi = body.mission
  try:
    body.start_at(0.0, 0.0, 0.0)
    assert mi.run(mi.drive_to_routine(0.3, 0.0, timeout=20.0)) and not mi.sweeps
    # ...every scan pinned while the pose is known (`start_at`'s window)
    assert mi.legs == "walk" and mi.held_s == 0.0 and mi.unpinned.m == 0.0
    assert mi._walls_near()                       # ...the room, laid at the start
    turned, alone, looks, laid, after = [], [], [], [], []
    turn, lay, look, whole = mi.reach.turn_waist, mi._lay, mi._look_again_routine, mi._look_whole
    update = mi.grid.update
    monkeypatch.setattr(mi.reach, "turn_waist", lambda w: (turned.append(w), turn(w))[1])

    def counted(scan):
      if mi._sweeping:
        alone.append(scan)
      lay(scan)

    def one_view():
      gathered, laid[:] = len(mi._looked), []
      seen = whole()
      looks.append((gathered, seen, len(laid), float(data.time) - mi.scanned_t))
      return seen
    monkeypatch.setattr(mi.grid, "update", lambda *a, **kw: (laid.append(a[0]), update(*a, **kw))[1])
    monkeypatch.setattr(mi, "_look_whole", one_view)

    def looked():
      yield from look()
      # ...counted afresh, pinned or not; and never twice in one walk here
      after.append(mi.unpinned.m)
      mi.unpinned.m = 0.0
    monkeypatch.setattr(mi, "_lay", counted)
    monkeypatch.setattr(mi, "_look_again_routine", looked)
    monkeypatch.setattr(mi.unpinned, "seen", lambda *a, **kw: None)
    mi.unpinned.m = SWEEP_AFTER_M
    t0 = float(data.time)
    assert mi.run(mi.drive_to_routine(0.9, 0.0, timeout=20.0))
    sweep, = mi.sweeps
    assert sweep["why"] == "swept" and after == [0.0], (sweep, after)
    assert [round(math.degrees(w), 6) for w in turned[:3]] == [30.0, -30.0, 0.0]
    (gathered, seen, n_laid, since), = looks
    assert not alone and gathered >= 8 and sweep["seen"] == seen, (len(alone), gathered, sweep)
    assert since < 0.25, since                    # ...whom each frame saw, kept as it came
    assert seen["frames"] == n_laid == gathered and seen["bearings"] > 100, seen
    assert seen["why"] == "ok" and seen["held"] == 0, seen
    assert mi.held_s == pytest.approx(sweep["s"], abs=0.01)
    assert mi.last_drive["seconds"] <= float(data.time) - t0 - sweep["s"] + 0.1
    assert mi.legs == "walk"
  finally:
    body.close()


def test_a_sweeps_frames_are_matched_as_one_view_and_laid_where_its_match_puts_them(room,
                                                                                   monkeypatch):
  """`_look_whole`: the sweep's frames, each through the belief it was taken
  at, binned by whole degree round the pelvis -- each degree its returns'
  median -- and matched once, from the pelvis; placed, each frame laid with
  its own free space through the belief that match puts it at; and, under
  `placed`, a view it could not place laid nowhere."""
  model, data = room
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                  levers=Levers(placed=True, sweep=True))
  mi = body.mission
  try:
    now, then = (1.0, 0.5, 0.3), (1.02, 0.47, 0.33)
    walls = np.array([[3.0, 1.0], [2.0, 2.5], [-0.5, 1.5]])
    frames = []
    # ...each degree's median the frame taken where `then` stood, exact only
    # through its own belief: the others read 5 cm long and 1 cm short
    for pose, eye, noise in ((now, (0.1, 0.0), 0.05), (then, (0.08, 0.03), 0.0),
                             (now, (0.09, -0.02), -0.01)):
      x, y, th = pose
      dx, dy = walls[:, 0] - x, walls[:, 1] - y
      fx = math.cos(th) * dx + math.sin(th) * dy - eye[0]
      fy = -math.sin(th) * dx + math.cos(th) * dy - eye[1]
      a = np.append(np.arctan2(fy, fx), 0.7)             # ...and a bearing free to max range
      r = np.append(np.hypot(fx, fy) + noise, mi.lidar.max_range)
      frames.append((pose, Scan(a, r, np.zeros(0), np.zeros(0), np.zeros(len(a)), eye,
                                free_to=np.full(len(a), np.inf))))
    # ...the match moving it less than a scan must move to be laid (FUSE_*):
    # the sweep's view is laid as one new look
    asked, laid, moved = [], [], (0.004, -0.003, 0.002)
    mi._set_pose(*now)
    mi.matcher.fused_pose = now

    def match(angles, ranges, origin):
      asked.append((np.asarray(angles), np.asarray(ranges), origin))
      x, y, th = mi.pose
      mi._set_pose(x + moved[0], y + moved[1], th + moved[2])
      return _match(why[0], mi.pose)
    monkeypatch.setattr(mi, "_match", match)
    monkeypatch.setattr(mi.grid, "update", lambda pose, *a, **kw: laid.append((pose, kw)))
    why = ["ok"]
    mi._looked = list(frames)
    seen = mi._look_whole()
    assert seen == {"why": "ok", "held": 0, "inliers": 0, "bearings": 3, "frames": 3}, seen
    (angles, ranges, origin), = asked
    dx, dy = walls[:, 0] - now[0], walls[:, 1] - now[1]
    want_a = np.arctan2(-math.sin(now[2]) * dx + math.cos(now[2]) * dy,
                        math.cos(now[2]) * dx + math.sin(now[2]) * dy)
    assert origin == (0.0, 0.0) and mi._looked == []
    k = np.argsort(want_a)
    assert np.allclose(np.sort(angles), np.radians(np.round(np.degrees(want_a[k]))))
    assert np.allclose(ranges[np.argsort(angles)], np.hypot(dx, dy)[k], atol=1e-9)
    assert len(laid) == 3 and all(kw["free_to"] is not None for _, kw in laid)
    for (pose, _), (fpose, scan) in zip(laid, frames):
      ex, ey = fpose[0] - now[0], fpose[1] - now[1]
      c, s_ = math.cos(moved[2]), math.sin(moved[2])
      want = (now[0] + moved[0] + c * ex - s_ * ey, now[1] + moved[1] + s_ * ex + c * ey,
              fpose[2] + moved[2])
      assert np.allclose(pose, want, atol=1e-12), (pose, want)
    # ...and one it could not place, the pose not known, laid nowhere
    why[0], laid[:] = "sparse", []
    mi.matcher.known = 0
    mi._looked = list(frames)
    assert mi._look_whole()["why"] == "sparse" and not laid
  finally:
    body.close()


def test_a_tilted_depth_stream_is_cast_and_laid_through_the_same_turn(room):
  """The massless tilt (`DepthCamera.tilt`): a frame tilted `TILT_UP_RAD` is
  cast and reconstructed through the same turn about the camera's own level
  axis, so every point it lays lands on the room's walls or floor as a frame
  at the mount's own pitch does -- and it looks up: its optical axis level,
  it sees no floor nearer than 2 m, where the mount's pitch sees it from
  half a metre."""
  model, data = room
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                  levers=Levers(placed=True, sweep=True, tilt=True))
  mi = body.mission
  try:
    x, y, yaw = mi.true_pose()                      # the sim's truth, checking the instrument
    c, s_ = math.cos(yaw), math.sin(yaw)
    out = {}
    for tilt in (0.0, TILT_UP_RAD):
      mi.depth.tilt = tilt
      pts = mi._levelled(mi.depth.frame(data, mi.waist_read())).points
      wx, wy, z = x + c * pts[:, 0] - s_ * pts[:, 1], y + s_ * pts[:, 0] + c * pts[:, 1], pts[:, 2]
      off = np.min(np.abs(np.stack([wx - 2.98, wx + 0.98, wy - 1.48, wy + 1.48, z])), axis=0)
      r = np.hypot(pts[:, 0], pts[:, 1])
      out[tilt] = (len(pts), float(np.mean(off <= 0.03 + 4 * 0.0036 * (r * r + z * z))),
                   float(r[z < 0.05].min()), float(np.median(z)))
    (n0, on0, floor0, z0), (n1, on1, floor1, z1) = out[0.0], out[TILT_UP_RAD]
    assert n0 > 4000 and n1 > 4000, out
    assert on0 > 0.97 and on1 > 0.97, out
    assert floor0 < 0.8 and floor1 > 2.0 and z1 > z0 + 0.4, out
  finally:
    mi.depth.tilt = 0.0
    body.close()


def test_a_sweep_with_the_tilt_looks_up_before_it_turns_and_back_before_it_walks(monkeypatch):
  """With the tilt (`Levers.tilt`), the sweep tilts the depth stream up
  `TILT_UP_RAD` at `TILT_RATE` before its waist turns, and back before its
  legs go to the walker; no frame taken tilted goes into what the knees,
  the arms and the planner's low layer remember (`_frame_level`)."""
  model, data = _room()
  monkeypatch.setattr(mission, "SWEEP_RAD", math.radians(5.0))
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435",
                  levers=Levers(placed=True, sweep=True, tilt=True))
  mi = body.mission
  try:
    body.start_at(0.0, 0.0, 0.0)
    turns, frames, walked, gathered = [], [], [], []
    turn, levelled, to_walk, band = (mi.reach.turn_waist, mi._levelled, mi.to_walk_routine,
                                     mi._d435_band)
    monkeypatch.setattr(mi.reach, "turn_waist", lambda w: (
      turns.append((float(data.time), mi.depth.tilt)), turn(w))[1])
    monkeypatch.setattr(mi, "_levelled", lambda f: (
      frames.append((mi.depth.tilt, mi._frame_level)), levelled(f))[1])
    monkeypatch.setattr(mi, "_d435_band", lambda f: (
      mi._sweeping and gathered.append(mi.depth.tilt), band(f))[1])

    def walk():
      walked.append(mi.depth.tilt)
      return (yield from to_walk())
    monkeypatch.setattr(mi, "to_walk_routine", walk)
    t0 = float(data.time)
    mi.run(mi._look_again_routine())
    sweep, = mi.sweeps
    assert sweep["why"] == "swept", sweep
    assert [tilt for _, tilt in turns[:3]] == [TILT_UP_RAD] * 3, turns
    assert turns[0][0] - t0 >= TILT_UP_RAD / TILT_RATE - 0.01
    assert walked == [0.0] and mi.depth.tilt == mi.tilt_goal == 0.0 and mi.legs == "walk"
    tilted = [level for tilt, level in frames if tilt]
    assert len(tilted) >= 3 and not any(tilted), frames
    # ...and the frames taken as the tilt moves gathered into its one view
    assert sum(0.0 < tilt < TILT_UP_RAD for tilt in gathered) >= 4, gathered
    assert mi.sweeps[0]["seen"]["frames"] == len(gathered), (mi.sweeps, len(gathered))
    body.run(body.hold_routine(0.5))
    assert frames[-1] == (0.0, True), frames
    # ...and one closed part-way (a stand-up lands in it) puts it back at once
    mi.unpinned.m = SWEEP_AFTER_M
    sweep = mi._look_again_routine()
    command = next(sweep)
    while not mi.depth.tilt or mi.legs != "stand":
      mi.stepper.step(command)
      command = sweep.send(None)
    sweep.close()
    assert mi.depth.tilt == mi.tilt_goal == 0.0 and not mi._sweeping
    assert mi.sweeps[-1]["why"] == "ended" and mi.unpinned.m == 0.0
  finally:
    body.close()


def test_the_levers_state_rides_a_restart_and_a_body_without_them_saves_none(room):
  """What the sweep and the tilt decide by goes into a save with them on
  (`kept_state`: the belief's walk unpinned, the tilt and its goal) and
  comes back (`restore_kept`); a body without them saves none of it, as
  served."""
  model, data = room
  lv = Levers(placed=True, sweep=True, tilt=True)
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435", levers=lv)
  mi = body.mission
  try:
    mi.unpinned.m, mi.unpinned.pinned, mi.unpinned.after = 1.25, 7, (0.5, -0.25)
    mi.depth.tilt, mi.tilt_goal = 0.25, TILT_UP_RAD
    state, arrays = mi.kept_state()
    mi.depth.tilt = 0.0
  finally:
    body.close()
  back = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435", levers=lv)
  try:
    back.mission.restore_kept(state, arrays)
    u = back.mission.unpinned
    assert (u.m, u.pinned, u.after) == (1.25, 7, (0.5, -0.25))
    assert (back.mission.depth.tilt, back.mission.tilt_goal) == (0.25, TILT_UP_RAD)
  finally:
    back.mission.depth.tilt = 0.0
    back.close()
  plain = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435")
  try:
    kept = plain.mission.kept_state()[0]
    assert "unpinned" not in kept and "tilt" not in kept and "knownLeft" not in kept["match"]
  finally:
    plain.close()


def test_the_band_reads_past_3_m_off_the_same_frame_its_near_points_the_same_bit_for_bit():
  """`Levers.reach_m` (`DepthCamera.band_reach`): a frame's pixels past the
  camera's 3 m, out to the reach, go to the band alone (`DepthFrame.far`),
  noised and dropped by the near pixels' own draws -- the near frames the
  same bit for bit, this one and the next -- each on the room's walls or
  floor within its noise; and the band reads the far wall ahead that the
  near frame cannot. The matcher trusts the near points (`trust_m`)."""
  model, data = _room(HALL)
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 7, 3), band="d435",
                  levers=Levers(placed=True, reach_m=6.0))
  mi = body.mission
  try:
    cam = mi.depth
    assert cam.band_reach == 6.0 and mi.matcher.trust_m == MAX_Z
    assert DepthCamera(model, band_reach=6.0).reach == 6.0   # ...cast as far as the band reads
    joints = mi.waist_read()
    state = copy.deepcopy(cam.rng.bit_generator.state)
    fars = [cam.frame(data, joints) for _ in range(2)]
    cam.rng.bit_generator.state = state
    cam.band_reach = None
    nears = [cam.frame(data, joints) for _ in range(2)]
    cam.band_reach = 3.6
    short = cam.frame(data, joints)
    cam.band_reach = 6.0
    for near, far in zip(nears, fars):
      assert len(near.far) == 0 and len(far.far) > 300, (len(near.far), len(far.far))
      assert np.array_equal(near.points, far.points)
      assert np.array_equal(near.z, far.z, equal_nan=True)
    near, far = nears[0], fars[0]
    # ...each one's depth along the camera's axis past the 3 m and inside the
    # reach, its noise allowed
    origin, mat = cam.mount.pose(joints)
    for frame, reach in ((far, 6.0), (short, 3.6)):
      axial = (frame.far - origin) @ -mat[:, 2]
      assert len(axial) > 50
      assert axial.min() > MAX_Z - 4 * NOISE_K * MAX_Z ** 2, axial.min()
      assert axial.max() < reach + 4 * NOISE_K * reach ** 2, (reach, axial.max())
    x, y, yaw = mi.true_pose()                      # the sim's truth, checking the instrument
    c, s_ = math.cos(yaw), math.sin(yaw)
    lv = mi._levelled(far)
    pts = lv.far
    wx, wy, z = x + c * pts[:, 0] - s_ * pts[:, 1], y + s_ * pts[:, 0] + c * pts[:, 1], pts[:, 2]
    off = np.min(np.abs(np.stack([wx - 3.98, wx + 0.98, wy - 0.98, wy + 0.98, z])), axis=0)
    r = np.hypot(pts[:, 0], pts[:, 1])
    assert np.mean(off <= 0.03 + 4 * NOISE_K * (r * r + z * z)) > 0.97
    ahead = []
    for frame in (mi._levelled(near), lv):
      scan = mi._d435_band(frame)
      a, rng = np.asarray(scan.angles), np.asarray(scan.ranges)
      wall = (np.abs(a) < math.radians(10.0)) & (rng < mi.lidar.max_range - 1e-6)
      ahead.append(rng[wall] * np.cos(a[wall]) + scan.origin[0])
    assert len(ahead[0]) == 0, ahead[0]
    assert len(ahead[1]) >= 15 and abs(np.median(ahead[1]) - (3.98 - x)) < 0.05, ahead[1]
  finally:
    body.close()


def test_the_cast_keeps_what_the_band_reads_past_3_m():
  """...and the cast's cull (`perception.cull`) leaves out only what lies past
  what the band reads, not what lies past the camera's own 3 m: a panel 5.5
  m ahead, the stream tilted up level, is read."""
  model, data = _room(PANEL)
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 8, 3), band="d435",
                  levers=Levers(placed=True, tilt=True, reach_m=6.0))
  mi = body.mission
  try:
    mi.depth.tilt = TILT_UP_RAD
    x, y, yaw = mi.true_pose()
    pts = mi._levelled(mi.depth.frame(data, mi.waist_read())).far
    wx = x + math.cos(yaw) * pts[:, 0] - math.sin(yaw) * pts[:, 1]
    on = (np.abs(wx - 5.45) < 0.2) & (pts[:, 2] > 0.3)   # ...the panel's, never the floor's
    assert on.sum() > 50, (len(pts), on.sum())
  finally:
    mi.depth.tilt = 0.0
    body.close()


def _hall_grid():
  """A mapped 6.2 x 5.2 m room: its walls at x -1.2 and 5, y -4 and 1.2,
  its inside seen free -- and the ranges, m, a scan from the origin facing
  +x reads at each whole degree."""
  grid = OccupancyGrid(x_min=-3, y_min=-6, x_max=8, y_max=3, resolution=0.05)
  xs = np.arange(grid.grid.shape[1]) * 0.05 - 3 + 0.025
  ys = np.arange(grid.grid.shape[0]) * 0.05 - 6 + 0.025
  inside = ((xs[None, :] > -1.2) & (xs[None, :] < 5.0)
            & (ys[:, None] > -4.0) & (ys[:, None] < 1.2))
  ring = ((xs[None, :] > -1.3) & (xs[None, :] < 5.1)
          & (ys[:, None] > -4.1) & (ys[:, None] < 1.3))
  grid.grid[inside] = -5.0
  grid.grid[ring & ~inside] = 5.0
  a = np.radians(np.arange(-180.0, 180.0))
  c, s = np.cos(a), np.sin(a)
  with np.errstate(divide="ignore"):
    walls = np.stack([np.where(c > 0, 5.0 / c, np.inf), np.where(c < 0, -1.2 / c, np.inf),
                      np.where(s > 0, 1.2 / s, np.inf), np.where(s < 0, -4.0 / s, np.inf)])
  return grid, a, walls.min(axis=0)


def test_a_matcher_trusting_near_points_lets_far_ones_lie_off_further_and_heeds_them_less():
  """`ScanMatcher.trust_m` (`Levers.reach_m`'s): a point past it may lie off
  its wall as far as its noise grows, its range squared, and still count --
  and pulls the fit less; every point within it, the fit is the same bit
  for bit."""
  grid, a, r = _hall_grid()

  def fit(trust, ranges):
    m = ScanMatcher(grid)
    m.trust_m = trust
    return m.match((0.0, 0.0, 0.0), a, ranges)

  near = np.where(r < 3.0, r, 8.0)
  assert fit(None, near) == fit(3.0, near)
  # ...12 cm short past 4.5 m: outside the stock 10 cm, inside the widened band
  far = r > 4.5
  short = np.where(far, r - 0.12, r)
  counted = {trust: fit(trust, short).inliers - (fit(trust, r).inliers - int(far.sum()))
             for trust in (None, 3.0)}
  assert far.sum() > 60 and counted[3.0] == far.sum() and counted[None] < 0.1 * far.sum(), counted
  # ...and 5 cm long past 3 m, every one an inlier either way: the fit pulled
  # less than half as far
  long = np.where(r > 3.0, r + 0.05, r)
  pulled = {}
  for trust in (None, 3.0):
    true, off = fit(trust, r), fit(trust, long)
    assert off.inliers == true.inliers == len(r)
    pulled[trust] = math.hypot(off.pose[0] - true.pose[0], off.pose[1] - true.pose[1])
  assert pulled[None] > 0.01 and pulled[3.0] < 0.5 * pulled[None], pulled


def test_a_wall_seen_only_far_off_fixes_less_for_a_matcher_trusting_near_points():
  """...and its share of the walls' information is as its noise: down a
  hall 2 m wide whose only grip on the way along it is its end wall 5 m
  off, the stock matcher fixes all three directions and the trusting one
  holds that one (odometry keeps it)."""
  grid = OccupancyGrid(x_min=-3, y_min=-3, x_max=8, y_max=3, resolution=0.05)
  xs = np.arange(grid.grid.shape[1]) * 0.05 - 3 + 0.025
  ys = np.arange(grid.grid.shape[0]) * 0.05 - 3 + 0.025
  inside = (xs[None, :] < 5.0) & (np.abs(ys[:, None]) < 1.0)
  grid.grid[inside] = -5.0
  grid.grid[(xs[None, :] < 5.1) & (np.abs(ys[:, None]) < 1.1) & ~inside] = 5.0
  a = np.radians(np.arange(-60.0, 61.0))
  with np.errstate(divide="ignore"):
    r = np.minimum(np.where(np.cos(a) > 0, 5.0 / np.cos(a), np.inf), 1.0 / np.abs(np.sin(a)))
  fits = {}
  for trust in (None, 3.0):
    m = ScanMatcher(grid)
    m.trust_m = trust
    fits[trust] = m.match((0.0, 0.0, 0.0), a, r)
  stock, trusting = fits[None], fits[3.0]
  assert stock.accepted and trusting.accepted, fits
  assert stock.held == 0 and trusting.held == 1, fits
  assert abs(trusting.weak_dir[0]) > 0.99 and trusting.weakest < 0.25 * stock.weakest, fits
  # ...and its end wall read 12 cm short, inside the widened band, counts as much
  m = ScanMatcher(grid)
  m.trust_m = 3.0
  short = m.match((0.0, 0.0, 0.0), a, np.where(r > 4.0, r - 0.12, r))
  assert short.held == 1 and short.weakest > 0.8 * trusting.weakest, (short, trusting)
