"""The colour cameras' frames off the website's eye (#837): the due rule, the
lost rule and the refusal, on a FAKE eye (a thread answering canned bytes),
never a browser."""
import http.server
import json
import math
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pluggybot.body import StubBody
from pluggybot.perception import eye_frames
from pluggybot.robot import FIRST

MODEL = Path(__file__).resolve().parents[1] / "models/humanoid.xml"
#: The site's `frames.spec.ts` hashes the same scene to the same literal.
TWIN = {
  "bodies": [
    {"name": "a", "dynamic": True, "pos": [0, 0, 0], "quat": [1, 0, 0, 0],
     "geoms": [{"type": "box", "size": [0.1, 0.2, 5e-7], "pos": [-1e-7, 0, 1.5],
                "quat": [1, 0, 0, 0], "rgba": [0.5, 0.25, 1, 1], "texture": None}]},
    {"name": "w", "dynamic": False, "pos": [1.25, -2.0000025, 0], "quat": [0.7071068, 0, 0, -0.7071068],
     "geoms": [{"type": "plane", "size": [3, 3, 0.1], "pos": [0, 0, 0], "quat": [1, 0, 0, 0],
                "rgba": [1, 1, 1, 1], "texture": "tagtex87"}]},
  ],
  "textures": [{"name": "tagtex87", "file": "tagtex87.png", "width": 240, "height": 240}],
}
#: The provisional pair, drawn tiny: the rules are the same at 4 x 3.
SMALL = dict(eye_frames.PAIR, width=4, height=3)


class FakeEye:
  """`eye.js --frames` as a sim sees it: POST /frames answered after `delay`
  wall seconds with `status`, or with one JSON line and every camera's
  pixels (each byte the request's count, or `fill(request)`), passed through
  `mangle(header, pixels)` where given."""

  def __init__(self, delay=0.0, status=200, fill=None, mangle=None):
    self.delay, self.status, self.requests = delay, status, []
    self.fill, self.mangle = fill, mangle
    eye = self

    class Handler(http.server.BaseHTTPRequestHandler):
      def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        eye.requests.append(request)
        time.sleep(eye.delay)
        if eye.status != 200:
          body = json.dumps({"error": "frames: wrong world"}).encode()
          self.send_response(eye.status)
        else:
          cams, pixels, off = [], b"", 0
          for c in request["cameras"]:
            n = c["width"] * c["height"] * 3
            cams.append({"robot": c["robot"], "name": c["name"], "width": c["width"],
                         "height": c["height"], "offset": off})
            pixels += bytes([(eye.fill(request) if eye.fill else len(eye.requests)) % 256]) * n
            off += n
          head = {"t": request["t"], "renderer": "fake", "world": request["world"], "cameras": cams,
                  "ms": {"pose": 0, "render": 0, "read": 0, "encode": 0}}
          if eye.mangle:
            head, pixels = eye.mangle(head, pixels)
          body = json.dumps(head).encode() + b"\n" + pixels
          self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

      def log_message(self, *a):
        pass

    self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
    threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

  def close(self):
    self.server.shutdown()
    self.server.server_close()


@pytest.fixture
def world():
  m = mujoco.MjModel.from_xml_path(str(MODEL))
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  return m, d


def fly(ex, until, dt):
  """Step the exchange alone over sim time (no physics): each delivery's
  (step time, capture time)."""
  seen, last = [], None
  for k in range(int(round(until / dt)) + 1):
    t = k * dt
    ex.step(t)
    f = ex.frames("")
    if f is not None and f is not last:
      seen.append((round(t, 6), round(f.t, 6)))
      last = f
  return seen


def test_the_census_is_the_sites_line_for_line():
  # half a micrometre rounds UP, as JavaScript's does (Python's round: 0)
  assert eye_frames.census_lines(TWIN).split("\n")[1].split()[2] == "100000,200000,1"
  assert eye_frames.census(TWIN) == "26b81b465b5b7334"


def test_a_picture_arrives_latency_after_its_capture_however_slow_the_eye(world):
  m, d = world
  dt = m.opt.timestep
  runs = []
  for delay in (0.0, 0.05):
    eye = FakeEye(delay=delay)
    try:
      ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL)
      ex.join(FIRST)
      runs.append(fly(ex, 0.6, dt))
      assert (ex.sent, ex.delivered, ex.lost, ex.replayable) == (3, 3, 0, True)
    finally:
      eye.close()
  period, latency = eye_frames.PROFILES["bench"]
  # captured every period from the first step, each delivered at the first
  # step at or past capture + latency: the same steps for a fast and a slow eye
  assert runs[0] == runs[1]
  assert [c for _, c in runs[0]] == pytest.approx([0.0, period, 2 * period])
  for arrived, captured in runs[0]:
    assert captured + latency - 1e-9 <= arrived < captured + latency + dt


def test_one_request_is_the_whole_world_and_both_cameras_where_the_head_is(world):
  m, d = world
  eye = FakeEye()
  try:
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL)
    ex.join(FIRST)
    fly(ex, 0.12, m.opt.timestep)
    request = eye.requests[0]
    f = ex.frames("")
  finally:
    eye.close()
  dyn = [m.body(b).name for b in range(m.nbody) if eye_frames.dynamic_flags(m)[b]]
  assert sorted(request["poses"]) == sorted(dyn)
  L, R = request["cameras"]
  assert (L["name"], R["name"]) == ("L", "R")
  assert math.dist(L["pos"], R["pos"]) == pytest.approx(0.07)
  head = m.body("waist_yaw_link").id
  ahead = d.xmat[head].reshape(3, 3)[:, 0]
  # pitched 15 deg down off the head's forward
  assert float(np.dot(L["forward"], ahead)) == pytest.approx(math.cos(math.radians(15)))
  assert L["forward"][2] < 0
  assert set(f.images) == {"L", "R"} and f.images["L"].shape == (3, 4, 3)


def test_a_body_with_no_name_is_posed_by_the_name_the_scene_gives_it():
  # the census and the site's scene name an unnamed body `body_<id>`: posed
  # by "", two such bodies were one key and neither was ever moved
  from pluggybot.telemetry.scene import scene_dict
  m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom type="plane" size="5 5 0.1"/>'
    '<body pos="0 0 1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>'
    '<body pos="1 0 1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>'
    '</worldbody></mujoco>')
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  ex = eye_frames.FrameExchange(m, d, "http://unused", "toy", "bench")
  scene = [b["name"] for b in scene_dict(m, "toy")["bodies"] if b["dynamic"]]
  assert sorted(ex.request(0.0)["poses"]) == sorted(scene) == ["body_1", "body_2"]


def _one_camera_short(head, pixels):
  head["cameras"] = head["cameras"][:1]
  return head, pixels


def _bytes_short(head, pixels):
  return head, pixels[:-5]


@pytest.mark.parametrize("mangle", [_one_camera_short, _bytes_short])
def test_a_reply_that_does_not_answer_its_request_is_lost_never_a_picture_nor_a_crash(world, mangle):
  # a camera left out kept the robot's last pictures as its newest, uncounted;
  # pixels short raised from numpy on the physics seam
  m, d = world
  eye = FakeEye(mangle=mangle)
  try:
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL)
    ex.join(FIRST)
    seen = fly(ex, 0.12, m.opt.timestep)
  finally:
    eye.close()
  assert seen == [] and ex.frames("") is None
  assert (ex.sent, ex.delivered, ex.lost, ex.replayable) == (1, 0, 1, False)
  assert "does not answer the request" in ex.why_lost


def test_the_forward_camera_is_one_a_robot_at_the_pairs_middle_with_its_lens(world):
  m, d = world
  eye = FakeEye()
  try:
    lay = eye_frames.EyeSpec(eye.url, "humanoid", cameras="forward", fovy_deg=83.6).layout()
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=dict(lay, width=4, height=3))
    ex.join(FIRST)
    fly(ex, 0.12, m.opt.timestep)
    (F,) = eye.requests[0]["cameras"]
  finally:
    eye.close()
  pair = eye_frames.FrameExchange(m, d, "http://unused", "humanoid", "bench", pair=SMALL)
  pair.join(FIRST)
  L, R = pair.cameras()
  assert (F["name"], F["fovy"]) == ("F", 83.6)
  assert F["pos"] == pytest.approx([(a + b) / 2 for a, b in zip(L["pos"], R["pos"])])
  assert F["forward"] == pytest.approx(L["forward"]) and F["anchor"] == pytest.approx(L["anchor"])
  with pytest.raises(ValueError):
    eye_frames.EyeSpec(eye.url, "humanoid", cameras="three").layout()


def test_a_profile_never_has_two_captures_in_flight(world, monkeypatch):
  # due latency after its capture, the next taken a period after: a latency
  # past the period would need a second capture in flight, which the exchange
  # does not keep (`pending` is one)
  for name, (period, latency) in eye_frames.PROFILES.items():
    assert 0 < latency <= period, name
  monkeypatch.setitem(eye_frames.PROFILES, "late", (0.1, 0.2))
  with pytest.raises(ValueError):
    eye_frames.FrameExchange(*world, "http://unused", "humanoid", "late")


def test_a_reply_past_the_wait_is_lost_counted_and_the_flight_no_longer_replays(world):
  m, d = world
  eye = FakeEye(delay=1.0)
  try:
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL, wait_s=0.2)
    ex.join(FIRST)
    seen = fly(ex, 0.12, m.opt.timestep)
  finally:
    eye.close()
  assert seen == []
  assert (ex.sent, ex.delivered, ex.lost, ex.replayable) == (1, 0, 1, False)
  assert ex.why_lost


def test_a_restart_carries_the_captures_on_as_the_straight_flight_took_them(world):
  # saved with a capture in flight and one delivered: the restored exchange
  # holds the newest pictures at once and is handed the rest at the same steps
  m, d = world
  dt = m.opt.timestep
  eye = FakeEye()
  try:
    straight = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL)
    straight.join(FIRST)
    k_save = int(round(0.3 / dt))            # past the 0.25 s capture, before its 0.35 s delivery
    for k in range(k_save + 1):
      straight.step(k * dt)
    assert straight.pending is not None and straight.frames("").t == 0.0
    kept = json.loads(json.dumps(straight.kept_state()))
    restored = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL)
    restored.join(FIRST)
    restored.restore_kept(kept)
    assert restored.frames("").t == 0.0 and restored.frames("").images["L"].shape == (3, 4, 3)
    seen = {id(ex): [] for ex in (straight, restored)}
    for k in range(k_save + 1, int(round(0.9 / dt)) + 1):
      for ex in (straight, restored):
        before = ex.frames("")
        ex.step(k * dt)
        if ex.frames("") is not before:
          seen[id(ex)].append((k, ex.frames("").t))
  finally:
    eye.close()
  assert seen[id(straight)] == seen[id(restored)] and len(seen[id(straight)]) == 3
  assert (restored.sent, restored.delivered, restored.lost) == (straight.sent, straight.delivered, straight.lost)


def test_an_asked_eye_draws_only_what_a_robot_asks_at_the_size_it_asks(world):
  # the remembered views' eye (`asked`): no capture at a period, and an ask's
  # capture holds only the named cameras at the asked size, due its latency on
  m, d = world
  dt = m.opt.timestep
  eye = FakeEye()
  try:
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "asked", pair=SMALL)
    ex.join(FIRST)
    assert fly(ex, 0.3, dt) == [] and ex.sent == 0
    k_ask = int(round(0.4 / dt))
    ex.ask("", ("L",), (8, 6))
    seen, last = [], None
    for k in range(k_ask, int(round(1.2 / dt)) + 1):
      ex.step(k * dt)
      f = ex.frames("")
      if f is not None and f is not last:
        seen.append((k * dt, f.t))
        last = f
  finally:
    eye.close()
  (arrived, captured), = seen
  assert captured == pytest.approx(k_ask * dt)
  assert captured + eye_frames.PROFILES["asked"][1] - 1e-9 <= arrived < captured + 0.1 + dt
  (cam,) = eye.requests[0]["cameras"]
  assert (cam["name"], cam["width"], cam["height"]) == ("L", 8, 6)
  assert set(last.images) == {"L"} and last.images["L"].shape == (6, 8, 3)
  assert ex.sent == 1 and not ex.asked


def test_an_ask_not_yet_sent_rides_a_restart_and_an_asked_eye_stays_quiet_without_one(world):
  m, d = world
  eye = FakeEye()
  try:
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "asked", pair=SMALL)
    ex.join(FIRST)
    ex.ask("", ("L", "R"), (8, 6))
    kept = json.loads(json.dumps(ex.kept_state()))
    quiet = json.loads(json.dumps(eye_frames.FrameExchange(m, d, eye.url, "humanoid", "asked",
                                                           pair=SMALL).kept_state()))
    for state, sends in ((kept, 1), (quiet, 0)):
      back = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "asked", pair=SMALL)
      back.join(FIRST)
      back.restore_kept(state)
      fly(back, 0.3, m.opt.timestep)
      assert back.sent == sends
  finally:
    eye.close()
  assert [c["name"] for c in eye.requests[0]["cameras"]] == ["L", "R"]


def test_a_world_the_eye_does_not_draw_stops_the_flight(world):
  m, d = world
  eye = FakeEye(status=409)
  try:
    ex = eye_frames.FrameExchange(m, d, eye.url, "humanoid", "bench", pair=SMALL)
    ex.join(FIRST)
    with pytest.raises(eye_frames.EyeRefused, match="wrong world"):
      fly(ex, 0.12, m.opt.timestep)
  finally:
    eye.close()


def test_the_eye_draws_for_the_cameras_never_beside_the_lidar(world):
  from pluggybot.humanoid.mission import HumanoidMission
  m, d = world
  with pytest.raises(ValueError, match="colour cameras"):
    HumanoidMission(m, d, sensors="lidar", eye=eye_frames.EyeSpec("http://127.0.0.1:9", "humanoid"))


def test_every_physics_step_of_a_robot_steps_its_eye_booked_or_not(world):
  # a capture or a delivery waits for no routine: the mission's own seam
  from pluggybot.humanoid.mission import HumanoidMission
  m, d = world
  mission = HumanoidMission(m, d, sensors="cameras", eye=eye_frames.EyeSpec("http://127.0.0.1:9", "humanoid"))
  times = []
  mission.eye = type("Rec", (), {"step": lambda self, t: times.append(t)})()
  for _ in range(5):
    mission.stepper.step((0.0, 0.0, 0.0))
  assert times == pytest.approx([m.opt.timestep * k for k in range(1, 6)])


def test_a_stub_answers_the_frames_the_test_set():
  body = StubBody.__new__(StubBody)
  body.frames = None
  assert body.camera_frames() is None
  body.frames = eye_frames.Frames(t=1.0, images={}, renderer="fake")
  assert body.camera_frames().t == 1.0
