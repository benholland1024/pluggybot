"""The switch (#837): one option, `sensors`, builds the humanoid with no
LIDAR feeding it ("cameras") or as it is ("lidar", the default), and a
passive LIDAR may judge beside the cameras. Each rule pinned as cheaply as
it fails for the right reason: direct calls and made-up frames, a body on
a bare floor with one wall, one short walk where a claim is about a run.
docs/SimNotes.md, "The switch: a robot with no LIDAR feeding it", has the
table of what answers each thing the LIDAR did."""

import copy
import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pluggybot import continuation
from pluggybot.body import KeepClear, StubBody, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import LOW_OCC
from pluggybot.lifecycle import world_config
from pluggybot.navigator import SENSORS, SensorAbsent
from pluggybot.perception.depth import DepthFrame
from pluggybot.perception.lidar import Lidar
from pluggybot.procedure.steps import _pressed, STEP_KEPT_OFF

from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path

SRC = Path(__file__).resolve().parents[1] / "src" / "pluggybot"
#: A wall 1.5 m ahead of the start, across its way: something for the D435's
#: layer, the front stop and the judge to see.
WALL = '<geom name="wall" type="box" pos="1.5 0 0.6" size="0.05 1.5 0.6"/>'


def _body(scenery: str = WALL, **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="switch", **kw)


def _frame(points=(), peers=(), peer_geoms=()) -> DepthFrame:
  """A levelled D435 frame, made up: points and another robot's points in
  the robot's level frame (x ahead of the pelvis, z over the floor)."""
  return DepthFrame(z=np.zeros((1, 1)), points=np.asarray(points, dtype=float).reshape(-1, 3),
                    self_fraction=0.0, peers=np.asarray(peers, dtype=float).reshape(-1, 3),
                    peer_geoms=np.asarray(peer_geoms, dtype=np.int32))


def _same(a, b) -> bool:
  """Two kept arrays alike, a depth frame's no-returns (NaN) included."""
  a, b = np.asarray(a), np.asarray(b)
  return np.array_equal(a, b, equal_nan=a.dtype.kind == "f" and b.dtype.kind == "f")


@pytest.fixture(scope="module")
def cams():
  return _body(sensors="cameras")


def test_the_stack_is_the_lidar_unless_named_and_another_name_is_refused():
  """`body_for` with no `sensors` builds today's robot: its LIDAR, its
  matcher. An unknown stack, and a judge beside the LIDAR it is, refused."""
  assert SENSORS == ("lidar", "cameras")
  b = _body()
  assert b.sensors == "lidar" and isinstance(b.mission.lidar, Lidar)
  assert b.mission.matcher is not None and b.mission.judge is None
  with pytest.raises(ValueError, match="sensors"):
    _body(sensors="radar")
  with pytest.raises(ValueError, match="judge"):
    _body(judge=True)
  assert StubBody().sensors == "lidar"


def test_with_no_lidar_no_lidar_exists_and_a_reader_forgotten_fails_loudly(cams):
  """Under "cameras" no feeding LIDAR object exists: any reading asked of it
  raises, and neither `getattr` with a default nor `hasattr` turns that
  into a quiet answer; no matcher is built; the scan is such a reader (the
  look's scan is its D435's, `test_step_look.py`)."""
  mi = cams.mission
  assert cams.sensors == "cameras" and mi.matcher is None and mi.judge is None
  with pytest.raises(SensorAbsent):
    mi.lidar.band
  with pytest.raises(SensorAbsent):
    getattr(mi.lidar, "max_range", 8.0)
  with pytest.raises(SensorAbsent):
    hasattr(mi.lidar, "rng")
  with pytest.raises(SensorAbsent):
    mi.lidar.rng = None
  with pytest.raises(SensorAbsent):
    mi._scan()


def test_the_judge_changes_nothing_of_the_run_it_judges():
  """The same walk at the wall with the judge on and off: every joint, the
  belief, the D435's layer and the map bit for bit -- and the judge cast,
  and saw the wall its front stop's box would have stopped for."""
  runs = []
  for judge in (False, True):
    b = _body(sensors="cameras", judge=judge)
    b.run(b.go_to_routine(1.2, 0.0, timeout=4.0))
    mi = b.mission
    runs.append((b._d.qpos.copy(), b.pose, mi.low.copy(), mi.grid.grid.copy(), mi))
  (q0, p0, low0, g0, _), (q1, p1, low1, g1, mi) = runs
  assert np.array_equal(q0, q1) and p0 == p1
  assert np.array_equal(low0, low1) and np.array_equal(g0, g1)
  assert len(mi.judge_log) >= 30
  assert any(near is not None for _, near, _ in mi.judge_log), "its box never met the wall"


def test_a_judge_on_the_robots_own_noise_draws_a_stream_of_its_own():
  """Unkeyed, as a served body is, the judge's stream is seeded off the
  robot's root as the LIDAR's is -- never looked up among the served
  streams, where it has none -- and is neither the LIDAR's nor the other
  robot's."""
  from pluggybot.humanoid.senses import Noise
  from pluggybot.robot import SECOND
  first, second = Noise(), Noise(SECOND)
  assert len({first.seed("lidar-judge"), first.seed("lidar"), second.seed("lidar-judge")}) == 3


def test_the_judge_never_replays_the_lidar_arms_noise():
  """Keyed alike, as the instrument's paired arms are, the judge beside the
  cameras draws its own stream ("lidar-judge"), never the one today's LIDAR
  draws ("lidar"): the net arm's front stops agree with the lidar arm's by
  the stack alone, never by the same noise."""
  lidar, judged = _body().mission.lidar, _body(sensors="cameras", judge=True).mission.judge
  assert lidar.rng.bit_generator.state != judged.rng.bit_generator.state
  assert lidar.peer_rng.bit_generator.state != judged.peer_rng.bit_generator.state


def test_a_save_with_the_judge_and_one_without_are_the_same_robot():
  """The judge is no part of the robot: a save made with it on keeps what
  one made with it off keeps, key for key and array for array, and each
  restores into a body built the other way."""
  bodies = []
  for judge in (True, False):
    b = _body(sensors="cameras", judge=judge)
    b.run(b.hold_routine(0.5))
    bodies.append(b)
  (s_on, a_on), (s_off, a_off) = (b.mission.kept_state() for b in bodies)
  assert s_on == s_off and a_on.keys() == a_off.keys()
  assert all(_same(a_on[k], a_off[k]) for k in a_on)
  assert s_on["sensors"] == "cameras" and "lidarRng" not in s_on and "cameraSeen" in s_on
  for kept, arrays, judge in ((s_on, a_on, False), (s_off, a_off, True)):
    back = _body(sensors="cameras", judge=judge)
    back.run(back.hold_routine(0.5))
    assert back.mission.restore_kept(kept, arrays)
    again, again_arrays = back.mission.kept_state()
    assert again == kept and all(_same(again_arrays[k], arrays[k]) for k in arrays)


def test_a_save_of_one_stack_met_by_the_other_comes_back_as_a_changed_world(tmp_path):
  """A map and a belief are of the senses that laid them: a save of one
  stack restored into the other keeps the clock and the pack and puts back
  no body or map, saying why; the same stack is put back in place, and a
  save from before the switch is the LIDAR's."""
  def snap_of(sensors):
    body = StubBody(grid_bounds=world_config("home_humanoid")["grid_bounds"])
    body.sensors = sensors
    life = stub_life(body=body)
    life.begin(world_config(life.world)["start"], max_sim_time=60.0)
    life.battery.energy_wh = 0.42
    path = tmp_path / f"{sensors}.npz"
    continuation.write(continuation.capture([life], life.world_fingerprint), path)
    return continuation.read(path)

  for saved, now, in_place in (("lidar", "cameras", False), ("cameras", "lidar", False),
                               ("cameras", "cameras", True), (None, "lidar", True)):
    snap = snap_of(saved or "lidar")
    assert snap.meta["sensors"] == {"pluggybot": saved or "lidar"}
    if saved is None:
      del snap.meta["sensors"]
    body = StubBody(grid_bounds=world_config("home_humanoid")["grid_bounds"])
    body.sensors = now
    back = stub_life(body=body)
    back.begin(world_config(back.world)["start"], max_sim_time=60.0)
    continuation.restore([back], snap)
    assert back.battery.energy_wh == 0.42
    assert back.resumed["inPlace"] is in_place, (saved, now)
    assert back.resumed["why"] == ("" if in_place else continuation.SENSES_CHANGED)


def test_a_save_met_by_another_d435_unit_comes_back_as_one_of_other_senses_does(tmp_path):
  """What the walls taught a robot of its depth camera's bias, and its map,
  are that unit's (#837): met by another unit a save puts back no body or
  map, saying the senses changed; the same unit is put back in place. ⚠ A
  save that names no unit is the part's: every save from before the field,
  and every one of the part since."""
  from pluggybot.perception.depth import PART, PRESETS
  sheet, other = PRESETS["datasheet"].first, PRESETS["datasheet-"].first

  def life_with(unit):
    body = StubBody(grid_bounds=world_config("home_humanoid")["grid_bounds"])
    body.sensors, body.d435 = "cameras", unit
    life = stub_life(body=body)
    life.begin(world_config(life.world)["start"], max_sim_time=60.0)
    return life

  for saved, now, in_place in ((PART, PART, True), (sheet, sheet, True), (sheet, other, False),
                               (PART, sheet, False), (sheet, PART, False)):
    life = life_with(saved)
    path = tmp_path / "save.npz"
    continuation.write(continuation.capture([life], life.world_fingerprint), path)
    snap = continuation.read(path)
    assert ("d435" in snap.meta) is (saved != PART)
    back = life_with(now)
    continuation.restore([back], snap)
    assert back.resumed["inPlace"] is in_place, (saved, now)
    assert back.resumed["why"] == ("" if in_place else continuation.SENSES_CHANGED)


def test_the_walls_mask_follows_the_map_once_a_frame_with_no_scans(cams):
  """With no LIDAR no scan moves `_next_scan`: the mask that keeps the
  camera's layer off the map's walls is recomputed once a frame folded, so
  a wall in the map since the last frame is in it at the next."""
  mi = cams.mission
  x, y, _ = mi.pose
  first = mi._walls().copy()
  cx, cy = mi.grid.world_to_cell(x + 0.6, y)
  mi.grid.grid[cy, cx] = 4.0
  used = mi._frame_used_t
  try:
    mi._frame_used_t = float(cams._d.time) + 0.2     # a frame folded since
    assert mi._walls()[cy, cx] and not first[cy, cx]
  finally:
    mi.grid.grid[cy, cx] = 0.0
    mi._frame_used_t = used


def test_with_the_lidar_no_depth_frame_writes_the_map(monkeypatch):
  """The D435 maps only with no LIDAR (`test_camera_map.py`): with the LIDAR
  neither its layer nor its frames write the map."""
  lidar = _body(scenery="")
  m = lidar.mission
  floor, wall = [(0.8, 0.0, 0.0)] * 12, [(1.0, -0.5, 0.6)]
  frame = _frame(points=floor + wall)
  monkeypatch.setattr(m, "latest_depth", lambda: frame)
  monkeypatch.setattr(m, "_place_step", lambda: None)
  m._frame_t, m._frame_used_t, m._frame_level = 1.0, 0.0, True
  m._layer_step()
  assert m._frame_used_t == 1.0 and m.low.any()
  assert not m.grid.grid.any()


def test_the_front_stop_with_no_lidar_reads_the_layer_and_another_robot_in_its_box(cams):
  """The front stop reads what the D435's layer holds, and another robot's
  points in this frame, inside the LIDAR's box ahead -- and nothing beside,
  behind or past it."""
  mi = cams.mission
  saved = mi.low.copy()
  x, y, th = mi.pose

  def at(ahead, left):
    return mi.grid.world_to_cell(x + ahead * math.cos(th) - left * math.sin(th),
                                 y + ahead * math.sin(th) + left * math.cos(th))
  try:
    for (ahead, left), stops in (((0.3, 0.0), True), ((0.3, 0.45), False),
                                 ((-0.3, 0.0), False), ((0.6, 0.0), False)):
      mi.low[...] = 0.0
      cx, cy = at(ahead, left)
      mi.low[cy, cx] = LOW_OCC + 0.5
      assert mi._camera_blocked(_frame()) is stops, (ahead, left)
    mi.low[...] = 0.0
    mi.low[at(0.3, 0.0)[1], at(0.3, 0.0)[0]] = LOW_OCC - 0.5   # two frames' evidence: none
    assert not mi._camera_blocked(_frame())
    assert mi._camera_blocked(_frame(peers=[(0.3, 0.1, 1.0)], peer_geoms=[0]))
    assert not mi._camera_blocked(_frame(peers=[(0.3, 0.6, 1.0)], peer_geoms=[0]))
  finally:
    mi.low[...] = saved


def test_every_new_frame_with_no_lidar_stops_the_walk_and_sees_whatever_the_tilt(cams, monkeypatch):
  """Off level, or getting up, a frame goes into no layer -- but with no
  LIDAR it is still whom the robot saw and its front stop's, as every one of
  the LIDAR's scans was, whatever the tilt; once a frame, never again off
  the same one."""
  mi = cams.mission
  t = float(cams._d.time) + 5.0
  frame = _frame(peers=[(0.3, 0.0, 1.0)], peer_geoms=[901])
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  monkeypatch.setattr(mi, "level", lambda: False)
  monkeypatch.setattr(mi, "_frame_t", t)
  monkeypatch.setattr(mi, "peer_root_of", {901: "r2_pluggybot"})
  monkeypatch.setattr(mi, "seen_t", {})
  monkeypatch.setattr(mi, "backoff_until", 0.0)
  monkeypatch.setattr(mi, "_camera_used_t", -math.inf)
  used = mi._frame_used_t
  mi._look_step()
  assert mi.seen_t == {"r2_pluggybot": t} and mi.backoff_until > t
  assert mi._frame_used_t == used, "a frame off level went into the layer"
  monkeypatch.setattr(mi, "backoff_until", 0.0)
  mi._look_step()
  assert mi.backoff_until == 0.0


def test_whom_a_d435_frame_saw_is_whom_the_robot_saw_with_no_lidar(cams):
  """With no LIDAR the other robot is seen inside the D435's cone, by the
  sim's word for whose geom its points came off: `seen_at` answers it, the
  frame's time is the newest look, and its points are what a step's stop
  reads. A geom of no robot it knows sees nobody."""
  mi = cams.mission
  kept = dict(mi.peer_root_of), dict(mi.seen_t), mi.scanned_t, mi.peer_returns
  try:
    mi.peer_root_of.update({901: "r2_pluggybot", 902: "r2_pluggybot"})
    t = float(cams._d.time)
    seen = mi._camera_sighted(_frame(peers=[(1.0, 0.2, 1.0), (1.1, 0.2, 0.5)],
                                     peer_geoms=[901, 902]), t)
    assert seen == {"r2_pluggybot"} and mi.seen_at("r2_pluggybot") == t
    assert mi.scanned_t == t and len(mi.peer_returns[1]) == 2
    assert mi._camera_sighted(_frame(peers=[(1.0, 0.0, 1.0)], peer_geoms=[7]), t) == frozenset()
  finally:
    mi.peer_root_of.clear(), mi.peer_root_of.update(kept[0])
    mi.seen_t.clear(), mi.seen_t.update(kept[1])
    mi.scanned_t, mi.peer_returns = kept[2], kept[3]


def test_a_hands_look_with_no_lidar_is_its_d435s_and_alone_it_takes_none(cams, monkeypatch):
  """A hand's move looks for the other robot by its D435's newest frame (one
  taken now where the last is a period old); with no other robot about it
  takes nothing, bit for bit."""
  mi = cams.mission
  frames = []

  def latest():
    frames.append(1)
    return _frame(peers=[(0.8, 0.0, 1.0)], peer_geoms=[901])
  monkeypatch.setattr(mi, "latest_depth", latest)
  monkeypatch.setattr(mi, "others", [])
  monkeypatch.setattr(mi, "_looked", None)
  assert mi.look_round() == frozenset() and not frames
  monkeypatch.setattr(mi, "others", [lambda: (0.8, 0.0)])
  monkeypatch.setattr(mi, "peer_root_of", {901: "r2_pluggybot"})
  monkeypatch.setattr(mi, "seen_t", {})
  assert mi.look_round() == {"r2_pluggybot"} and frames == [1]


def test_a_hands_look_keeps_its_arm_off_a_body_it_saw_and_named_nobody(cams, monkeypatch):
  """A body the camera found near the word of a robot it has never yet
  placed is named by nothing until three frames hold it (`PeerTrack.
  candidate`), so one first seen in a hand's look was kept off by no arm
  (B48's review, finding 4). The arm keeps off where the camera SAW it --
  the cluster's own place, never the word's, teaching no offset -- and off
  both of two bodies alike in one gate (furniture kept off is no harm;
  named, it would teach a wrong offset)."""
  from test_peer_by_camera import _floor, _standing
  mi = cams.mission
  word = _on_map(mi, 0.3, -0.7)           # ...0.4 m off its body, 1.0 m to the right
  kc = KeepClear(9.0, 9.0, root="r2_pluggybot", word=word)
  for at in ([(0.0, -1.0)], [(0.0, -1.0), (0.6, -0.4)]):
    pts = np.vstack([_floor()] + [_standing(bx, by) for bx, by in at])
    seen = _hands_look(cams, monkeypatch, kc, pts, {})
    assert seen == frozenset() and mi.peer_tracks["r2_pluggybot"].at is None, "named, or taught, by one frame"
    _kept_off_at(mi, seen, [_on_map(mi, *p) for p in at])
  # ...but not a robot dead on its feet, nor either of two alike by one, as for one seen
  dead = KeepClear(9.0, 9.0, root="r2_pluggybot", word=word, dead=True)
  for at in ([(0.0, -1.0)], [(0.0, -1.0), (0.6, -0.4)]):
    seen = _hands_look(cams, monkeypatch, dead, np.vstack([_floor()] + [_standing(bx, by) for bx, by in at]), {})
    assert seen == frozenset() and mi.unnamed_seen[1] == [] and mi.keep_out(seen) == []


def _on_map(mi, ax, ay):
  """Where a point `ax` ahead and `ay` left of its pelvis lies in its map."""
  x, y, th = mi.pose
  return x + math.cos(th) * ax - math.sin(th) * ay, y + math.sin(th) * ax + math.cos(th) * ay


def _hands_look(cams, monkeypatch, kc, pts, tracks):
  """A hand's look whose newest D435 frame holds `pts`, with `kc` the one
  other robot and `tracks` what its camera knew of it: whom it saw."""
  mi = cams.mission
  t = float(cams.data.time)

  def latest():
    mi._frame_t = t
    return mi._found_peers(_frame(points=pts), t)
  monkeypatch.setattr(mi, "latest_depth", latest)
  monkeypatch.setattr(mi, "others", [lambda: kc])
  monkeypatch.setattr(mi, "peer_tracks", tracks)
  monkeypatch.setattr(mi, "seen_t", {})
  monkeypatch.setattr(mi, "_looked", None)
  monkeypatch.setattr(mi, "_frame_t", mi._frame_t)
  return mi.look_round()


def _kept_off_at(mi, seen, places):
  """`keep_out(seen)` is `places` (its map) in the stance frame, within 0.15 m."""
  sx, sy, syaw = mi._stance_frame()
  cs, ss = math.cos(syaw), math.sin(syaw)
  want = sorted(((cs * (wx - sx) + ss * (wy - sy), cs * (wy - sy) - ss * (wx - sx)) for wx, wy in places),
                key=lambda p: p[1])
  out = sorted(mi.keep_out(seen), key=lambda p: p[1])
  assert len(out) == len(want), (out, want)
  for got, w in zip(out, want):
    assert math.dist(got, w) < 0.15, (got, w)


def test_a_hands_look_keeps_its_arm_off_a_robot_its_fresh_track_places_and_the_look_missed(cams, monkeypatch):
  """A robot seen within `TRACK_KEEP_S` that the look's frame does not find
  (side on to a wall, at its span's bound) has its points kept off the map
  by its track, with no name: no arm kept off it (B49, task 1 (c)). The arm
  keeps off where the track places it -- its word carried by the offset its
  last sighting taught, this robot's own belief's error riding it. (One its
  word says is down has a loose track, never fresh: no such keep.)"""
  from test_peer_by_camera import _floor, _standing
  from pluggybot.perception.peers import GATE_SEEN_M, PeerTrack, find
  mi = cams.mission
  word = _on_map(mi, 0.3, -0.7)
  t = float(cams.data.time)
  wide = np.vstack([_floor(), _standing(0.0, -1.0, r=0.30)])
  assert find(wide, (0.0, -1.0), GATE_SEEN_M, span_max=0.55) is None, "the premise: missed"
  tr = PeerTrack(falls_then=mi.falls)
  tr.saw(t - 0.4, _on_map(mi, 0.0, -1.0), word, mi.walked_m, np.array(mi.odo.corrected, float), mi.falls)
  kc = KeepClear(9.0, 9.0, root="r2_pluggybot", word=word)
  seen = _hands_look(cams, monkeypatch, kc, wide, {"r2_pluggybot": tr})
  assert seen == frozenset() and tr.t == t - 0.4, "the premise: kept off unseen, not seen again"
  _kept_off_at(mi, seen, [_on_map(mi, 0.0, -1.0)])


def test_a_hands_look_keeps_its_arm_off_a_robot_plugged_in_at_its_word(cams, monkeypatch):
  """A robot plugged in pressed to its station is no body apart from it: its
  points near its word are kept off the map with no name, and no arm kept
  off it (B49, task 1 (d)). The arm keeps off its word as this robot places
  it (never yet seen: the word alone, this robot's belief's error riding it)
  -- but not one dead there, as for one seen (`keep_out`)."""
  from test_peer_by_camera import _floor, _standing
  mi = cams.mission
  word = _on_map(mi, 0.05, -0.95)
  rng = np.random.default_rng(3)
  station = np.column_stack([rng.uniform(-0.4, 0.4, 1500), rng.uniform(-1.4, -1.02, 1500),
                             rng.uniform(0.0, 1.0, 1500)])
  pts = np.vstack([_floor(), station, _standing(0.0, -1.0)])
  for dead, want in ((False, [word]), (True, [])):
    kc = KeepClear(9.0, 9.0, root="r2_pluggybot", word=word, plugged=_on_map(mi, 0.0, -1.4), dead=dead)
    seen = _hands_look(cams, monkeypatch, kc, pts, {})
    assert seen == frozenset() and mi.peer_tracks["r2_pluggybot"].at is None, "the premise: kept off unseen"
    _kept_off_at(mi, seen, want)


@pytest.mark.parametrize("ax, ay", [(-0.22, -0.64), (0.0, -0.9), (0.0, 0.7), (-0.8, 0.0)],
                         ids=["behind its shoulder", "square to its right", "to its left", "behind it"])
def test_a_hand_keeps_off_a_robot_beside_it_that_its_look_cannot_see(cams, monkeypatch, ax, ay):
  """Two robots at one counter stand side by side, and a hand's look with no
  LIDAR is one picture, ahead: with the other 0.68 m off behind its shoulder,
  a reach for a lever went as if alone, lay on that robot's hand and felled
  it, where the LIDAR's look refused. The arm keeps off where its track places
  it, its word carried by what the last sighting taught -- ⚠ one standing, its
  place sure (`PeerTrack.sure`), and never a robot its camera has not placed:
  a bare word is off by more than it is worth."""
  from test_peer_by_camera import _floor
  from pluggybot.perception.peers import ARMS_PLACE_WALK_M, PeerTrack
  mi, r2 = cams.mission, "r2_pluggybot"
  place, word = _on_map(mi, ax, ay), _on_map(mi, ax + 0.3, ay + 0.3)
  tr = PeerTrack(falls_then=mi.falls)
  tr.saw(float(cams.data.time) - 60.0, place, word, mi.walked_m, np.array(mi.odo.corrected, float), mi.falls)

  def kept(tracks, **said):
    monkeypatch.setattr(mi, "peer_tracks", dict(tracks))
    where = mi.placed(r2, word)
    seen = _hands_look(cams, monkeypatch, KeepClear(*where, root=r2, word=word, **said), _floor(), mi.peer_tracks)
    assert seen == frozenset() and mi.unnamed_seen[1] == [], "the premise: nobody in its picture"
    return mi.keep_out(seen)
  assert len(kept({r2: tr})) == 1
  _kept_off_at(mi, frozenset(), [place])
  assert kept({r2: tr}, down=True) == [] and kept({r2: tr}, dead=True) == [], "lying down, or dead"
  assert tr.loose, "...and its word said so"
  tr.loose = False
  assert kept({r2: tr}) and kept({}) == [], "never placed: at its bare word, nobody"
  monkeypatch.setattr(mi, "walked_m", mi.walked_m + ARMS_PLACE_WALK_M + 0.1)
  assert kept({r2: tr}) == [], "too far walked since"
  monkeypatch.undo()


def test_with_a_lidar_a_hand_keeps_off_nobody_its_look_did_not_see(cams, monkeypatch):
  """...whose look is all round: one it does not see stands behind a wall, or
  is not where it was. (The track is a camera's, and this robot keeps none.)"""
  from pluggybot.perception.peers import PeerTrack
  mi = cams.mission
  tr = PeerTrack(falls_then=mi.falls)
  place = _on_map(mi, 0.0, -0.7)
  tr.saw(float(cams.data.time), place, place, mi.walked_m, np.array(mi.odo.corrected, float), mi.falls)
  monkeypatch.setattr(mi, "peer_tracks", {"r2_pluggybot": tr})
  monkeypatch.setattr(mi, "others", [lambda: KeepClear(*place, root="r2_pluggybot", word=place)])
  assert len(mi.keep_out(frozenset())) == 1, "the premise: with no LIDAR, kept off"
  monkeypatch.setattr(mi, "sensors", "lidar")
  assert mi.keep_out(frozenset()) == []


def test_where_a_look_saw_a_body_it_named_nobody_comes_back_with_a_save(cams, monkeypatch):
  """Where its newest D435 frame saw a body it named nobody (`unnamed_seen`)
  is kept with that frame (B49's review): restored, a hand's look at the
  frame's own instant keeps its arm off it as before the save -- and a save
  from before the key comes back with none, and no error."""
  from test_peer_by_camera import _floor, _standing
  mi = cams.mission
  t = float(cams.data.time)
  pts = np.vstack([_floor(), _standing(0.0, -1.0)])

  def latest():
    if mi._frame_t != t:
      mi._frame_t = t
      mi._frame = mi._found_peers(_frame(points=pts), t)
    return mi._frame
  kc = KeepClear(9.0, 9.0, root="r2_pluggybot", word=_on_map(mi, 0.3, -0.7))
  for name, value in (("latest_depth", latest), ("others", [lambda: kc]), ("peer_tracks", {}),
                      ("seen_t", {}), ("_looked", None), ("_frame", mi._frame), ("_frame_t", -math.inf),
                      ("unnamed_seen", mi.unnamed_seen)):
    monkeypatch.setattr(mi, name, value)
  place = [_on_map(mi, 0.0, -1.0)]
  _kept_off_at(mi, mi.look_round(), place)
  state, arrays = mi.kept_state()
  state = json.loads(json.dumps(state))           # ...as a save writes it
  mi.unnamed_seen, mi._looked = None, None        # ...into a body that saw nothing
  assert mi.restore_kept(state, arrays)
  _kept_off_at(mi, mi.look_round(), place)
  del state["unnamed"]
  mi.unnamed_seen, mi._looked = (t, place), None
  assert mi.restore_kept(state, arrays) and mi.unnamed_seen is None
  assert mi.look_round() == frozenset() and mi.keep_out(frozenset()) == []


def test_a_step_with_no_lidar_past_what_its_camera_faces_is_refused_and_judges_no_press():
  """A step whose walk lies past what its D435 faces once it has turned has
  no look that could see its way (`test_step_look.py`): it does not go --
  refused before its turn or its legs move, as a step kept off another robot
  is (#670) -- `keptOff` "unseen" in true words, and no scan says where the
  body went, so its record carries none and says the press was judged by
  nothing. A turn on the spot is no walk, and goes."""
  b = _body(sensors="cameras")
  t0, q0 = float(b._d.time), b._d.qpos.copy()
  rep = b.run(b.step_routine(0.0, 0.2, 0.5))
  assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"}
  assert rep["seconds"] == 0.0 and float(b._d.time) == t0 and np.array_equal(b._d.qpos, q0)
  assert "mdx" not in rep and rep["pressed"] == "unjudged"
  turned = b.run(b.step_routine(0.0, 0.0, 0.5))
  assert turned["why"] != "blocked" and abs(turned["turn"]) > 0.25
  assert STEP_KEPT_OFF["unseen"].format(**rep["keptOff"]).startswith("your step did not go")
  assert _pressed({**rep, "why": "stepped", "dx": 0.2, "dy": 0.0}, 0.2, 0.0)["why"] == "stepped"


def test_explore_with_no_lidar_plans_to_the_edge_of_the_measured_floor(cams):
  """With no LIDAR the frontier is the edge of the floor the D435 measured,
  on the planning grid; with none measured yet the answer is a look round,
  never "nothing left unseen"."""
  mi = cams.mission
  saved = mi.grid.grid.copy(), mi.low.copy()
  try:
    mi.grid.grid[...] = 0.0
    mi.low[...] = 0.0
    assert cams.plan_frontier(set()) == (None, "only-near")
    cx, cy = mi.grid.world_to_cell(*mi.pose[:2])
    mi.grid.grid[cy - 20:cy + 21, cx - 20:cx + 21] = -3.0
    path, status = cams.plan_frontier(set())
    assert status == "ok" and path
    # ...and floor the layer's walls close all round is no frontier: their
    # far side unknown in the map, they are walls on the planning grid
    mi.low[cy - 21:cy + 22, cx - 21:cx + 22] = LOW_OCC + 1.0
    mi.low[cy - 20:cy + 21, cx - 20:cx + 21] = 0.0
    assert cams.plan_frontier(set()) == (None, "no-frontiers")
  finally:
    mi.grid.grid[...], mi.low[...] = saved


def test_in_sight_with_no_lidar_is_the_cameras_reach_over_floor_they_measured(cams):
  mi = cams.mission
  saved, low = mi.grid.grid.copy(), mi.low.copy()
  try:
    x, y, _ = mi.pose
    mi.grid.grid[...] = 0.0
    assert not mi.in_sight(x + 1.0, y)
    cx, cy = mi.grid.world_to_cell(x + 1.0, y)
    mi.grid.grid[cy, cx] = -3.0
    assert mi.in_sight(x + 1.0, y)
    mid, far = mi.grid.world_to_cell(x + 2.5, y), mi.grid.world_to_cell(x + 3.0, y)
    mi.grid.grid[mid[1], mid[0]] = mi.grid.grid[far[1], far[0]] = -3.0
    assert mi.in_sight(x + 2.5, y) and not mi.in_sight(x + 3.0, y)
    # ...and an obstacle the layer measured is seen, though the map holds
    # none there
    ox, oy = mi.grid.world_to_cell(x, y + 1.0)
    assert not mi.in_sight(x, y + 1.0)
    mi.low[oy, ox] = LOW_OCC + 0.5
    assert mi.in_sight(x, y + 1.0)
  finally:
    mi.grid.grid[...] = saved
    mi.low[...] = low


def test_nothing_that_steers_reads_the_judge():
  """The judge's casts go to `judge_log` and are read by instruments alone:
  no module under src/ but the mission that writes it names it, and the
  body names the judge only to tell it whose body the other robot is."""
  def naming(pattern):
    return sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
                  if re.search(pattern, p.read_text()))
  assert naming(r"\bjudge_log\b") == ["humanoid/mission.py"]
  assert naming(r"(mi|mission|self)\.judge\b(?!_|\()") == ["humanoid/body.py",
                                                             "humanoid/mission.py"]
  body = (SRC / "humanoid" / "body.py").read_text()
  assert re.findall(r"\.judge\b(?!_)[^\n]*", body) == [".judge is not None:",
                                                     ".judge.exclude_robot(root)"]


def test_a_lifecycle_hands_the_body_it_builds_what_an_instrument_names(monkeypatch):
  """`HubLifecycle(body_kw=)` reaches the body it builds (`body_for`): how an
  instrument flies the served pair on "cameras" (`scripts/stack_routes.py`).
  None named, none passed: a lifecycle built with no body is "lidar"."""
  from pluggybot import lifecycle
  stub = StubBody(grid_bounds=world_config("home_humanoid")["grid_bounds"])
  asked = []
  monkeypatch.setattr(lifecycle, "body_for", lambda model, data, **kw: asked.append(kw) or stub)
  for named in ({"sensors": "cameras", "noise": "k"}, None):
    lifecycle.HubLifecycle(stub.model, stub.data, realtime=False, body_kw=named)
  assert (asked[0]["sensors"], asked[0]["noise"]) == ("cameras", "k")
  assert "sensors" not in asked[1] and "noise" not in asked[1]


def test_the_safety_net_answers_its_three_and_nothing_else():
  """An instrument's safety net (#837): under "cameras" the judge's cast
  stops a walk the cameras let go on (the front stop's box), and gives a
  step's and a bow's room at the head's height -- each said in `net_log` --
  and nothing else: a cast leaves the robot's kept state as it was but for
  the head's height and the front stop's clock."""
  with pytest.raises(ValueError):
    _body(net=True)
  b = _body(sensors="cameras", net=True)
  mi = b.mission
  b.start_at(1.15, 0.0, 0.0)                     # the wall's face 0.30 m ahead
  mi.backoff_until, mi._next_judge = 0.0, 0.0
  # ...read as a save writes it (a kept state holds live lists and arrays)
  before, arrays = mi.kept_state()
  before, arrays = json.loads(json.dumps(before, default=str)), copy.deepcopy(arrays)
  mi._judge_step()
  after, arrays_after = mi.kept_state()
  after = json.loads(json.dumps(after, default=str))
  t = float(b._d.time)
  assert mi.net_log[-1]["net"] == "front" and mi.backoff_until > t
  assert {k for k in before if before[k] != after[k]} == {"over", "clocks"}
  assert {k for k in before["clocks"] if before["clocks"][k] != after["clocks"][k]} == {"backoff"}
  assert all(_same(arrays[k], arrays_after[k]) for k in arrays if k not in ("overA", "overR"))
  assert mi.over_returns[0] == t and len(mi.over_returns[1])
  # ...a step it lets go, and a bow it lets go as deep as the room in front allows
  b.start_at(0.0, 0.0, 0.0)
  rep = b.run(b.step_routine(0.1, 0.0, 0.0))
  assert rep["why"] != "blocked" and mi.net_log[-1]["net"] == "step"
  held = b.run(b.gaze_routine(0.5))
  assert mi.net_log[-1]["net"] == "bow" and (held is None or not held.get("unseen"))


def test_nothing_served_can_ask_for_the_safety_net():
  """The net is an instrument's: nothing that builds a served robot names it."""
  root = SRC.parents[1]
  for path in (root / "scripts" / "serve.py", SRC / "pair.py", SRC / "lifecycle.py"):
    assert not re.search(r"[\"']net[\"']|\bnet\s*=", path.read_text()), path
