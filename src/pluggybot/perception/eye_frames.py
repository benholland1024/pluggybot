"""The robot's colour cameras, drawn by the website's eye (#837).

Under `sensors="cameras"`, with an eye given, every robot's pair of colour
cameras is drawn at one physics step every `period` of sim time: the first
robot's `_after_physics` at the step builds ONE request for the whole world
(every dynamic body's pose at that step, every camera of every robot) and
sends it to the eye (`renderer/eye.js --frames PORT`, the site's) on a thread
while the physics goes on. ⚠ The poses are the step's forward pass, as every
sensor's here: one `timestep` behind `data.time`, which stamps them. The pictures are DUE `latency` of sim time
after their capture: at the due step the world waits on the wall clock for the
reply, so in sim time a picture always arrives exactly `latency` after it was
taken, however fast the eye draws, and a flight replays.

A reply later than `WAIT_S` of wall time is LOST: nothing is delivered for that
capture, it is counted (`lost`), and the flight can no longer replay (the loss
came off the wall clock: `replayable`). A world the eye does not draw is
REFUSED (`EyeRefused`): a wrong picture is a refused flight, never a silent
one. Every picture carries its CAPTURE time: a consumer places it at the pose
the robot had then, never where it stands when the picture arrives.

Under the camera head (`humanoid.model.HumanoidSpec.head`, #837) the pair is
the model's own: its left camera `nav_eye`, its right `eye_right`, at their
lens's field. Under the LIDAR head `PAIR` stands in for them, #837's
provisional pair, and every number that depends on it says so. Standard
library and numpy only: the served image carries no client beyond them.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import threading
import urllib.error
import urllib.request
import weakref

import mujoco
import numpy as np

from pluggybot.robot import FIRST, RobotHandle
from pluggybot.telemetry.protocol import dynamic_flags
from pluggybot.telemetry.scene import scene_dict

#: (period, latency), sim seconds. `bench`: what this desk's GPU eye can keep
#: up with. `box`: what the deployed box's eye could deliver on its one CPU,
#: the served world paced to real time (wall seconds = sim seconds): both
#: robots' pairs at 728 x 544, 9.8 s on one core at full clock (#837's
#: measurement of the box's CPU eye). `boxForward`: ONE forward camera a robot
#: for both robots (`FORWARD`), 5.0 s (f2.8; 4.5 f2.1). A `look` the mind asks
#: for is drawn by another eye process, which shares only the box's CPU.
PROFILES = {"bench": (0.25, 0.1), "box": (10.0, 10.0), "boxForward": (5.0, 5.0),
            "asked": (math.inf, 0.1)}
#: ...`asked`: none at a period; a robot's pictures only where it ASKS for them
#: (`FrameExchange.ask`, the remembered views', `perception/views.py`), each
#: due the bench's latency after its capture.
#: The longest the world waits at a due step for a reply, wall seconds; past it
#: the capture is lost (a flight's eye that has died, not one that is slow).
WAIT_S = 60.0

#: The provisional pair (#837's, before the camera head): two cameras on
#: the head's body (`waist_yaw_link`, which turns with the waist), their middle
#: `x_m` ahead of and `z_m` above its origin, `baseline_m` apart, pitched
#: `pitch_down_deg` down, each drawn at the 2.8 mm lens's stream (728 x 544, fy
#: 405.67 px, so fovy 67.68 deg), hiding the housing they sit in.
PAIR = {"body": "waist_yaw_link", "x_m": 0.071, "z_m": 0.6, "baseline_m": 0.07,
        "pitch_down_deg": 15.0, "width": 728, "height": 544,
        "fovy_deg": math.degrees(2 * math.atan(272 / 405.67)),
        "hide": ("waist_yaw_link", "nav_cam_body"), "cameras": ("L", "R")}
#: ONE forward camera a robot, at the pair's middle (`F`): lane B's far walls
#: for planning (#837), the stream's lens; the widest lens #837 measured has a
#: fovy of 83.6.
FORWARD = dict(PAIR, cameras=("F",))
#: Where each named camera sits across the pair: left, right, middle.
_SIDE = {"L": 1.0, "R": -1.0, "F": 0.0}


@dataclasses.dataclass(frozen=True)
class EyeSpec:
  """Which eye draws a flight's cameras: its address (`http://127.0.0.1:PORT`,
  `eye.js --frames`), the world's name as the site carries it (a scene it
  vendors: `home_humanoid`, `home_humanoid_pair`), the `PROFILES` key, which
  cameras (`pair`, or `forward`: `FORWARD`) and their lens's vertical field
  (None: the stream's; under the camera head, the model's, and no other)."""
  url: str
  world: str
  profile: str = "bench"
  cameras: str = "pair"
  fovy_deg: float | None = None

  def layout(self) -> dict:
    if self.cameras not in ("pair", "forward"):
      raise ValueError(f"cameras {self.cameras!r}: pair or forward")
    p = dict(FORWARD if self.cameras == "forward" else PAIR)
    if self.fovy_deg is not None:
      p["fovy_deg"] = float(self.fovy_deg)
    return p


class EyeRefused(RuntimeError):
  """The eye will not draw this world (or this request): the flight stops."""


def census_lines(scene: dict) -> str:
  """The world a scene draws, as both repositories say it (the site's
  `frames.ts`, `censusLines`, line for line): every body by name, whether it
  moves, a still body's place, every geom's type, size, place, colour and
  texture, every texture's name and size; numbers in micrometres, rounded
  half up as JavaScript's `Math.floor(x + 0.5)` (Python's `round` is half
  to even). ⚠ A texture's pixels are not in it."""
  def ints(v):
    return ",".join(str(math.floor(x * 1e6 + 0.5)) for x in v)
  lines = []
  for b in scene["bodies"]:
    lines.append(f"B {b['name']} 1" if b["dynamic"]
                 else f"B {b['name']} 0 {ints(b['pos'])} {ints(b['quat'])}")
    for g in b["geoms"]:
      lines.append(f"G {g['type']} {ints(g['size'])} {ints(g['pos'])} {ints(g['quat'])} "
                   f"{ints(g['rgba'])} {g['texture'] or '-'}")
  for t in scene["textures"]:
    lines.append(f"T {t['name']} {t['width']} {t['height']}")
  return "\n".join(lines)


def census(scene: dict) -> str:
  return hashlib.sha256(census_lines(scene).encode()).hexdigest()[:16]


@dataclasses.dataclass(frozen=True)
class Frames:
  """One robot's pictures from one capture: `t`, the sim time they were taken
  at (place them at the robot's pose THEN); `images`, camera name -> uint8
  array (height, width, 3), RGB, top row first; `renderer`, what drew them."""
  t: float
  images: dict
  renderer: str


@dataclasses.dataclass
class _Pending:
  t: float
  due: float
  request: dict
  thread: threading.Thread
  reply: dict


def _post(url: str, request: dict, out: dict, wait_s: float) -> None:
  """The request's round trip, on its own thread: `out` gets `header` and
  `pixels`, or `error` (and `refused` for a reply that is the eye's no)."""
  body = json.dumps(request).encode()
  ask = urllib.request.Request(f"{url}/frames", data=body, headers={"content-type": "application/json"})
  try:
    with urllib.request.urlopen(ask, timeout=wait_s) as r:
      raw = r.read()
    cut = raw.index(b"\n")
    out["header"] = json.loads(raw[:cut])
    out["pixels"] = raw[cut + 1:]
  except urllib.error.HTTPError as e:
    out["refused"] = True
    out["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
  except Exception as e:  # noqa: BLE001 - every failure of the leg is a lost capture, said
    out["error"] = f"{type(e).__name__}: {e}"


def _unanswered(request: dict, reply: dict) -> str:
  """What in a reply does not answer its request, or '': every camera asked
  for and no other, each at its size, its pixels inside the reply's bytes."""
  try:
    want = {(c["robot"], c["name"]): (c["width"], c["height"]) for c in request["cameras"]}
    got = {(c["robot"], c["name"]): c for c in reply["header"]["cameras"]}
    if set(got) != set(want):
      return f"cameras {sorted(got)} for {sorted(want)}"
    for key, c in got.items():
      w, h = want[key]
      if (c["width"], c["height"]) != (w, h):
        return f"camera {key} {c['width']} x {c['height']} for {w} x {h}"
      if not isinstance(c["offset"], int) or c["offset"] < 0 or c["offset"] + w * h * 3 > len(reply["pixels"]):
        return f"camera {key}'s pixels outside the reply's {len(reply['pixels'])} bytes"
  except (KeyError, TypeError) as e:
    return f"no {e} in it"
  return ""


class FrameExchange:
  """One world's cameras and the eye that draws them, shared by its robots
  (`exchange_for`). `step(t)` from every robot's `_look_step`; `frames(prefix)`
  the newest pictures delivered to that robot."""

  def __init__(self, model, data, url: str, model_name: str, profile: str = "bench",
               pair: dict | None = None, wait_s: float = WAIT_S) -> None:
    self.model, self.data, self.url = model, data, url.rstrip("/")
    self.period, self.latency = PROFILES[profile]
    if self.latency > self.period:
      raise ValueError(f"profile {profile}: latency {self.latency} s past its period {self.period} s")
    self.profile = profile
    self.pair = dict(PAIR if pair is None else pair)
    self.wait_s = wait_s
    self.world = {"model": model_name, "census": census(scene_dict(model, model_name))}
    dyn = dynamic_flags(model)
    # named as `scene_dict` names them, which the census and the site's scene
    # are built from: an unnamed body is `body_<id>` there
    self._bodies = [(model.body(b).name or f"body_{b}", b) for b in range(model.nbody) if dyn[b]]
    self.robots: dict[str, RobotHandle] = {}
    # ...at once, or never where only an ask sends one (`asked`)
    self._next = -math.inf if math.isfinite(self.period) else math.inf
    self.pending: _Pending | None = None
    self.latest: dict[str, Frames] = {}
    self.sent = self.delivered = self.lost = 0
    self.replayable = True
    self.why_lost = ""
    #: the request whose pictures are `latest` (a restart asks for them again)
    self._latest_request: dict | None = None
    self._restored: dict | None = None
    #: what each robot asked for and was not yet sent (`ask`): prefix ->
    #: (camera names, (width, height))
    self.asked: dict[str, tuple] = {}

  def join(self, handle: RobotHandle = FIRST) -> None:
    """A robot's cameras are drawn with every capture from now on."""
    self.robots[handle.prefix] = handle

  def ask(self, prefix: str, names: tuple, size: tuple) -> None:
    """This robot's `names` cameras (`L`, `R`) drawn at `size` (width,
    height) at the next step no capture is in flight: that capture holds
    only what was asked, by every robot that asked."""
    self.asked[prefix] = (tuple(names), (int(size[0]), int(size[1])))

  # ---- the request ------------------------------------------------------

  def cameras(self) -> list[dict]:
    """Every camera of every robot that joined, at the present step: a camera
    head's own (`_model_pair`), else `pair`'s."""
    p = self.pair
    pitch = math.radians(p["pitch_down_deg"])
    out = []
    for prefix, handle in self.robots.items():
      if _camera_head(self.model, handle):
        out += self._model_pair(prefix, handle)
        continue
      bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, handle.el(p["body"]))
      R = self.data.xmat[bid].reshape(3, 3)
      o = self.data.xpos[bid]
      fwd = R @ np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
      up = R @ np.array([math.sin(pitch), 0.0, math.cos(pitch)])
      mid = o + R @ np.array([p["x_m"], 0.0, p["z_m"]])
      hide = [handle.el(n) for n in p["hide"]
              if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, handle.el(n)) >= 0]
      for name in p.get("cameras", ("L", "R")):
        pos = o + R @ np.array([p["x_m"], _SIDE[name] * p["baseline_m"] / 2, p["z_m"]])
        out.append({"robot": prefix, "name": name, "pos": [float(v) for v in pos],
                    "forward": [float(v) for v in fwd], "up": [float(v) for v in up],
                    "fovy": float(p["fovy_deg"]), "width": int(p["width"]), "height": int(p["height"]),
                    "anchor": [float(mid[0]), float(mid[1])], "hide": hide})
    return out

  def _model_pair(self, prefix: str, handle: RobotHandle) -> list[dict]:
    """A camera head's pair as its model places it (#837): `L` its `nav_eye`,
    `R` its `eye_right`, `F` their middle, each at the model's field and the
    stream's size, hiding the housing they sit in (`eyes_body`)."""
    m, d, p = self.model, self.data, self.pair
    ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, handle.el(c))
           for n, c in (("L", "nav_eye"), ("R", "eye_right"))}
    at = {n: d.cam_xpos[i].copy() for n, i in ids.items()}
    at["F"] = (at["L"] + at["R"]) / 2
    R = d.cam_xmat[ids["L"]].reshape(3, 3)
    fwd, up = -R[:, 2], R[:, 1]
    hide = [handle.el("eyes_body")]
    return [{"robot": prefix, "name": name, "pos": [float(v) for v in at[name]],
             "forward": [float(v) for v in fwd], "up": [float(v) for v in up],
             "fovy": float(m.cam_fovy[ids["L"]]), "width": int(p["width"]), "height": int(p["height"]),
             "anchor": [float(at["F"][0]), float(at["F"][1])], "hide": hide}
            for name in p.get("cameras", ("L", "R"))]

  def request(self, t: float) -> dict:
    """The whole world at this step: every dynamic body where it is."""
    poses = {name: [float(v) for v in self.data.xpos[b]] + [float(v) for v in self.data.xquat[b]]
             for name, b in self._bodies}
    return {"t": float(t), "world": self.world, "poses": poses, "cameras": self.cameras()}

  # ---- the step ---------------------------------------------------------

  def step(self, t: float) -> None:
    """At every physics step of every robot: deliver what is due, then take
    what is due to be taken. Idempotent within a step."""
    if self.pending is not None and t >= self.pending.due - 1e-9:
      self._collect()
    if self.pending is None and self.robots and (self.asked or t >= self._next - 1e-9):
      self._send(t)

  def _send(self, t: float) -> None:
    request = self.request(t)
    if self.asked:
      # ...what was asked, and no other camera
      want, self.asked = self.asked, {}
      request["cameras"] = [dict(c, width=want[c["robot"]][1][0], height=want[c["robot"]][1][1])
                            for c in request["cameras"]
                            if c["robot"] in want and c["name"] in want[c["robot"]][0]]
    reply: dict = {}
    thread = threading.Thread(target=_post, args=(self.url, request, reply, self.wait_s), daemon=True)
    thread.start()
    self.pending = _Pending(t=t, due=t + self.latency, request=request, thread=thread, reply=reply)
    self._next = t + self.period
    self.sent += 1

  def _collect(self) -> None:
    p = self.pending
    self.pending = None
    p.thread.join(self.wait_s)
    if self._failed(p.t, p.thread, p.reply, p.request):
      return
    self._latest_request = p.request
    self._deliver(p.t, p.reply["header"], p.reply["pixels"])

  def _failed(self, t: float, thread: threading.Thread, reply: dict, request: dict) -> bool:
    """A reply that never came or came wrong: refused (raised) or lost. One
    that does not answer its request (`_unanswered`) is lost."""
    if not thread.is_alive() and "error" not in reply:
      wrong = _unanswered(request, reply)
      if not wrong:
        return False
      reply = {"error": f"the reply does not answer the request: {wrong}"}
    if reply.get("refused"):
      raise EyeRefused(f"the eye refused the capture at {t:.3f} s: {reply['error']}")
    self.lost += 1
    self.replayable = False
    self.why_lost = reply.get("error", f"no reply in {self.wait_s:.0f} s")
    return True

  def _deliver(self, t: float, header: dict, pixels: bytes) -> None:
    self._unpack(t, header, pixels)
    self.delivered += 1

  def _unpack(self, t: float, header: dict, pixels: bytes) -> None:
    images: dict[str, dict] = {}
    for c in header["cameras"]:
      n = c["width"] * c["height"] * 3
      img = np.frombuffer(pixels, dtype=np.uint8, count=n, offset=c["offset"]).reshape(c["height"], c["width"], 3)
      images.setdefault(c["robot"], {})[c["name"]] = img
    for prefix, imgs in images.items():
      self.latest[prefix] = Frames(t=t, images=imgs, renderer=header.get("renderer", ""))

  def frames(self, prefix: str = "") -> Frames | None:
    """The newest pictures delivered to this robot, or None yet."""
    return self.latest.get(prefix)

  # ---- a restart (#345) -------------------------------------------------

  def kept_state(self) -> dict:
    """What a restart carries: the next capture's time, the capture in flight
    and the newest delivered one -- each as its whole request, since the poses
    it was taken at are gone from the world -- and the counts."""
    p = self.pending
    return {"next": self._next if math.isfinite(self._next) else None,
            "pending": None if p is None else {"t": p.t, "due": p.due, "request": p.request},
            "latest": self._latest_request,
            "counts": [self.sent, self.delivered, self.lost],
            "replayable": self.replayable, "whyLost": self.why_lost,
            **({"asked": {k: [list(n), list(sz)] for k, (n, sz) in self.asked.items()}} if self.asked else {})}

  def restore_kept(self, state: dict | None) -> None:
    """`kept_state` put back: the eye asked AGAIN for the newest pictures (at
    once, so a robot restored holds what it held) and for the capture in
    flight (due when it was), so a flight carried on from a save is handed the
    straight flight's pictures at the same steps. Once per save: a pair's two
    robots carry the same."""
    if state is None or state == self._restored:
      return
    self._restored = state
    self._next = ((-math.inf if math.isfinite(self.period) else math.inf) if state["next"] is None
                  else float(state["next"]))
    self.sent, self.delivered, self.lost = (int(v) for v in state["counts"])
    self.replayable, self.why_lost = bool(state["replayable"]), str(state["whyLost"])
    self.latest, self._latest_request, self.pending = {}, None, None
    self.asked = {k: (tuple(n), tuple(sz)) for k, (n, sz) in state.get("asked", {}).items()}
    if state["latest"] is not None:
      reply: dict = {}
      thread = threading.Thread(target=_post, args=(self.url, state["latest"], reply, self.wait_s), daemon=True)
      thread.start()
      thread.join(self.wait_s)
      if not self._failed(state["latest"]["t"], thread, reply, state["latest"]):
        self._latest_request = state["latest"]
        self._unpack(float(state["latest"]["t"]), reply["header"], reply["pixels"])
    p = state["pending"]
    if p is not None:
      reply = {}
      thread = threading.Thread(target=_post, args=(self.url, p["request"], reply, self.wait_s), daemon=True)
      thread.start()
      self.pending = _Pending(t=float(p["t"]), due=float(p["due"]), request=p["request"],
                              thread=thread, reply=reply)


#: Held by the robots' missions (`HumanoidMission.eye`), so a world's
#: exchange goes with its robots.
_EXCHANGES: "weakref.WeakValueDictionary[int, FrameExchange]" = weakref.WeakValueDictionary()


def _camera_head(model, handle: RobotHandle) -> bool:
  """Whether the robot wears the camera head (`humanoid.model.head_of`)."""
  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, handle.el("eye_right")) >= 0


def exchange_for(model, data, spec: EyeSpec) -> FrameExchange:
  """The ONE exchange of this world (its `MjData`), made by the first robot
  that asks: a pair's two bodies share it, so one request carries all four
  cameras. Keyed by the data object itself, never only its id (an id is
  handed on to the next object once one is freed)."""
  if spec.fovy_deg is not None and _camera_head(model, FIRST):
    raise ValueError("the camera head's lens is its model's: name no fovy for it")
  ex = _EXCHANGES.get(id(data))
  if ex is None or ex.data is not data:
    ex = FrameExchange(model, data, spec.url, spec.world, spec.profile, pair=spec.layout())
    _EXCHANGES[id(data)] = ex
  return ex
