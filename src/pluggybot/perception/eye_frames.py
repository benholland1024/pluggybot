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

The two cameras have no part yet (#837's lane A, task 3): until then `PAIR` is
lane C's provisional pair (loop-1225 c69's pair.json), and every number that
depends on it says so. Standard library and numpy only: the served image
carries no client beyond them.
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
#: up with. `box`: what the deployed box could deliver on its eye's one CPU,
#: off A56's software timings of a lit pair for both robots (#837, loop-1225).
PROFILES = {"bench": (0.25, 0.1), "box": (0.25, 0.1)}
#: The longest the world waits at a due step for a reply, wall seconds; past it
#: the capture is lost (a flight's eye that has died, not one that is slow).
WAIT_S = 60.0

#: The provisional pair (loop-1225 c69's pair.json, lane C's): two cameras on
#: the head's body (`waist_yaw_link`, which turns with the waist), their middle
#: `x_m` ahead of and `z_m` above its origin, `baseline_m` apart, pitched
#: `pitch_down_deg` down, each drawn at the 2.8 mm lens's stream (728 x 544, fy
#: 405.67 px, so fovy 67.68 deg), hiding the housing they sit in.
PAIR = {"body": "waist_yaw_link", "x_m": 0.071, "z_m": 0.6, "baseline_m": 0.07,
        "pitch_down_deg": 15.0, "width": 728, "height": 544,
        "fovy_deg": math.degrees(2 * math.atan(272 / 405.67)),
        "hide": ("waist_yaw_link", "nav_cam_body")}


@dataclasses.dataclass(frozen=True)
class EyeSpec:
  """Which eye draws a flight's cameras: its address (`http://127.0.0.1:PORT`,
  `eye.js --frames`), the world's name as the site carries it (a scene it
  vendors: `home_humanoid`, `home_humanoid_pair`), and the `PROFILES` key."""
  url: str
  world: str
  profile: str = "bench"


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
    self._bodies = [(model.body(b).name, b) for b in range(model.nbody) if dyn[b]]
    self.robots: dict[str, RobotHandle] = {}
    self._next = -math.inf
    self.pending: _Pending | None = None
    self.latest: dict[str, Frames] = {}
    self.sent = self.delivered = self.lost = 0
    self.replayable = True
    self.why_lost = ""

  def join(self, handle: RobotHandle = FIRST) -> None:
    """A robot's cameras are drawn with every capture from now on."""
    self.robots[handle.prefix] = handle

  # ---- the request ------------------------------------------------------

  def cameras(self) -> list[dict]:
    """Every camera of every robot that joined, at the present step."""
    p = self.pair
    pitch = math.radians(p["pitch_down_deg"])
    out = []
    for prefix, handle in self.robots.items():
      bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, handle.el(p["body"]))
      R = self.data.xmat[bid].reshape(3, 3)
      o = self.data.xpos[bid]
      fwd = R @ np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
      up = R @ np.array([math.sin(pitch), 0.0, math.cos(pitch)])
      mid = o + R @ np.array([p["x_m"], 0.0, p["z_m"]])
      hide = [handle.el(n) for n in p["hide"]
              if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, handle.el(n)) >= 0]
      for name, side in (("L", 1.0), ("R", -1.0)):
        pos = o + R @ np.array([p["x_m"], side * p["baseline_m"] / 2, p["z_m"]])
        out.append({"robot": prefix, "name": name, "pos": [float(v) for v in pos],
                    "forward": [float(v) for v in fwd], "up": [float(v) for v in up],
                    "fovy": float(p["fovy_deg"]), "width": int(p["width"]), "height": int(p["height"]),
                    "anchor": [float(mid[0]), float(mid[1])], "hide": hide})
    return out

  def request(self, t: float) -> dict:
    """The whole world at this step: every dynamic body where it is."""
    poses = {name: [float(v) for v in self.data.xpos[b]] + [float(v) for v in self.data.xquat[b]]
             for name, b in self._bodies}
    return {"t": float(t), "world": self.world, "poses": poses, "cameras": self.cameras()}

  # ---- the step ---------------------------------------------------------

  def step(self, t: float) -> None:
    """At every booked step of every robot: deliver what is due, then take
    what is due to be taken. Idempotent within a step."""
    if self.pending is not None and t >= self.pending.due - 1e-9:
      self._collect()
    if self.pending is None and self.robots and t >= self._next - 1e-9:
      self._send(t)

  def _send(self, t: float) -> None:
    request = self.request(t)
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
    if p.thread.is_alive() or "error" in p.reply:
      if p.reply.get("refused"):
        raise EyeRefused(f"the eye refused the capture at {p.t:.3f} s: {p.reply['error']}")
      self.lost += 1
      self.replayable = False
      self.why_lost = p.reply.get("error", f"no reply in {self.wait_s:.0f} s")
      return
    self._deliver(p.t, p.reply["header"], p.reply["pixels"])

  def _deliver(self, t: float, header: dict, pixels: bytes) -> None:
    images: dict[str, dict] = {}
    for c in header["cameras"]:
      n = c["width"] * c["height"] * 3
      img = np.frombuffer(pixels, dtype=np.uint8, count=n, offset=c["offset"]).reshape(c["height"], c["width"], 3)
      images.setdefault(c["robot"], {})[c["name"]] = img
    for prefix, imgs in images.items():
      self.latest[prefix] = Frames(t=t, images=imgs, renderer=header.get("renderer", ""))
    self.delivered += 1

  def frames(self, prefix: str = "") -> Frames | None:
    """The newest pictures delivered to this robot, or None yet."""
    return self.latest.get(prefix)


#: Held by the robots' missions (`HumanoidMission.eye`), so a world's
#: exchange goes with its robots.
_EXCHANGES: "weakref.WeakValueDictionary[int, FrameExchange]" = weakref.WeakValueDictionary()


def exchange_for(model, data, spec: EyeSpec) -> FrameExchange:
  """The ONE exchange of this world (its `MjData`), made by the first robot
  that asks: a pair's two bodies share it, so one request carries all four
  cameras. Keyed by the data object itself, never only its id (an id is
  handed on to the next object once one is freed)."""
  ex = _EXCHANGES.get(id(data))
  if ex is None or ex.data is not data:
    ex = FrameExchange(model, data, spec.url, spec.world, spec.profile)
    _EXCHANGES[id(data)] = ex
  return ex
