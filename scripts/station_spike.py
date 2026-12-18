"""The humanoid's charging station (issue #559, stage 2; SimNotes, "The
humanoid's charging station"), measured as #378's dock was: the humanoid in
the house, its station on the living room's wall.

    MUJOCO_GL=egl uv run python scripts/station_spike.py            # filmstrip
    ... --approach [--n N] [--parallel P]   # from round the standoff: docked
                                # and unplugged or why not, tries, steps, time
    ... --hold [--seconds S]    # plugged in: the pack's gain, W, and the plug held
    ... --fall                  # shoved over plugged in: the breakaway, the
                                # plug home, the robot up again
    ... --anatomy               # #596's scene, the first robot's plug-in taken
                                # apart: the looks, the plug in its jaws, its
                                # feet and its belief since the look, the port
    ... --seats [--parallel P]  # started at seats over what the seat check
                                # accepts (3 cm in to 6 cm back, 6 cm across,
                                # 6 deg): plugged in and unplugged or why not
    ... --walk-in [--explore 120,240] [--parallel P]   # explored, walked out
                                # across the house on its own map, then the
                                # loop's own charge path: docked or why not
    ... --lost [--n N] [--parallel P]   # a fresh robot 2 m out, its belief set
                                # 0.4-1 m wrong: the loop's charge path, its
                                # lost search and the fix off the station
    ... --lost --far [--from near,house,street] [--n N] [--explore S]
                                # from further off (#572): its belief 1-5 m
                                # and 5-20 deg wrong, 2 m out, in the house's
                                # rooms or across the street; how each ended
    ... --lost-table rows.json  # --far's table again, from its --out
    ... --reach                 # how far its cameras read the station's tags:
                                # each camera's tags decoded, out of the face and
                                # off its axis, and the head camera's fit (#572)
    ... --view [plug|fall|lost] # a scene in the viewer, looped (MUJOCO_GL unset)
    ... --strip [plug|lost]     # a scene's filmstrip
    ... --lost-from P --lost-off X,Y,DEG   # the lost scene from elsewhere
    ... --out rows.json         # the rows
    ... --noise KEY             # every trial draws KEY's noise, not its own
                                # (a row's `noise`; `robot` the robot's own)
    ... --views [--out rows.json]   # what each trial's start gives the LIDAR's and
                                # the depth camera's bands to see, turned round,
                                # and the camera's pictures (#816's stage 2)
    ... --band d435             # every trial's scan the depth camera's band,
                                # never the LIDAR's (#816's stage 2; a row's
                                # `band`)

Every trial is its own process and flies the served body off its own senses
(the station off its tags, its port off its model of itself); the truth
(where the plug is, whether it fell) is ours, read to grade it -- every
trial's row says where each try let the plug go against the port (`letGo`).
Each trial draws noise of its own, keyed by its scene and its start
(`trial_noise`, #560), so a trial flown again alone (`--one-seat OFF`) is the
batch's flight; a scene that grades nothing draws the robot's own.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

def _child(*args: str) -> list[str]:
  """A trial's process: this script with `args`."""
  return [sys.executable, __file__, *args]


#: A filmstrip's tile, px, and its row.
TILE_W, TILE_H, ROW = 480, 360, 4
#: The viewer's camera a scene, fixed from the robot's right (`side`): the
#: point it looks at in the station's frame (m) and how far off it stands --
#: the fall's wide enough for where the shove throws the robot, 1.8 m out
#: and 0.7 m across, and the plug's flight home. Then its elevation, deg,
#: and the physics steps between the viewer's frames.
VIEW_CAM = {"plug": ((-0.45, 0.075, 0.75), 2.0), "fall": ((-0.95, 0.35, 0.6), 3.2),
            "lost": ((-1.2, 0.3, 0.7), 3.8)}
VIEW_ELEVATION_DEG, SYNC_EVERY = -15.0, 10


def side(station) -> float:
  """A camera's azimuth, deg, on the robot's right as it faces the station,
  where its hand works. ⚠ The station is on the wall the robot faces: at
  the viewer's default azimuth, in front of the robot, the camera stood
  outside the house and the view was the back of that wall."""
  return math.degrees(station.yaw) + 90.0


#: Which station a scene stands at (`--station`), for its children too.
STATION_ENV = "STATION_SPIKE_AT"
#: ...and the noise every trial draws (`--noise`), for its children too.
NOISE_ENV = "STATION_SPIKE_NOISE"
#: ...and where every trial's scan comes from (`--band`), for its children too.
BAND_ENV = "STATION_SPIKE_BAND"
#: ...and the levers switched on beside it (`--levers`), for its children too.
LEVERS_ENV = "STATION_SPIKE_LEVERS"


def band_source() -> str:
  """Where a trial's scan comes from (`--band`; `humanoid.mission.
  BAND_SOURCES`): the LIDAR's band unless told."""
  return os.environ.get(BAND_ENV) or "lidar"


def levers():
  """The levers switched on beside the band (`--levers`; `humanoid.mission.
  Levers`): none unless told."""
  from pluggybot.humanoid.mission import Levers
  return Levers.parse(os.environ.get(LEVERS_ENV))


def trial_noise(kind: str, spec) -> str:
  """The noise a trial draws (`humanoid.senses.Noise`): its scene's, its
  station's and its start's -- every trial its own, as it starts from a
  place of its own (#560) -- or `--noise`'s."""
  over = os.environ.get(NOISE_ENV)
  return over or f"{kind}:{os.environ.get(STATION_ENV, 'station')}:{json.dumps(spec)}"


def world(off=(0.0, 0.0, 0.0), at_seat: bool = False, noise: str | None = None):
  """The house, one humanoid at the station's standoff -- or seat -- off by
  `off` (m along and across, deg) in the station's frame, its activities
  hooked, drawing `noise`'s noise (`--noise`'s, else the robot's own), its
  scan off `--band`'s source; (model, data, body, station activity)."""
  from pluggybot.activity import station as st
  from pluggybot.body import body_for
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  from pluggybot.robot import world_spec
  cfg = world_config(HUMANOID_HOME)
  model = world_spec(cfg["model"]).compile()
  data = mujoco.MjData(model)
  body = body_for(model, data, noise=noise or os.environ.get(NOISE_ENV), band=band_source(),
                  levers=levers())
  # ...at the house's station, or another's (`--station`, #560): the
  # children of a batch read it from the environment
  name = os.environ.get(STATION_ENV, "station")
  body.mission.station = name
  s = body._station
  x0 = st.SEAT_X if at_seat else st.STANDOFF_X
  x, y = s.to_world(x0 - off[0], st.SEAT_Y + off[1])
  body.start_at(x, y, s.yaw + math.radians(off[2]))
  acts = cfg["activities"](model, data)
  station = next(a for a in acts if a.name == name)
  body.step_hooks.append(acts.step_hook(model, data))
  body.run(body.hold_routine(1.0))
  return model, data, body, station


def let_goes(body) -> list:
  """Where the plug-in let the plug go against the port, a try at a time
  (mm: across it, + to the robot's left; up; out of the port's face): the
  sim's truth, read to grade the trial, never the robot's (#596: the port
  takes a plug let go within 22 mm across and 15 out). The list fills as
  the tries let go."""
  from pluggybot.humanoid import charge
  m, d = body._m, body._d
  port = m.site(f"{body.handle.prefix}charge_port").id
  face = m.site(f"{body.mission.station}_plug_face").id
  pull, grip, out, pushed = body.pull_routine, body.grip_routine, [], [False]

  def push(side, way, force, *a, **kw):
    pushed[0] = pushed[0] or force == charge.PUSH_N
    return (yield from pull(side, way, force, *a, **kw))

  def let_go(side, closed, *a, **kw):
    if pushed[0] and not closed:
      pushed[0] = False
      n = d.site_xmat[port].reshape(3, 3)[:, 2]
      left = np.cross((0.0, 0.0, 1.0), n)
      left = left / np.linalg.norm(left)
      v = d.site_xpos[face] - d.site_xpos[port]
      out.append([round(float(v @ e) * 1000, 1) for e in (left, np.cross(n, left), n)])
    return (yield from grip(side, closed, *a, **kw))
  body.pull_routine, body.grip_routine = push, let_go
  return out


def let_go_line(rows: list[dict]) -> str:
  """Every trial's let-goes (`let_goes`), across the port: how many, their
  middle (signed: + to the robot's left), how far off they spread, and how
  many the port could take there (`station.CAPTURE_LATERAL_M`)."""
  from pluggybot.activity import station as st
  across = np.array([p[0] for r in rows for p in r.get("letGo") or ()])
  if not len(across):
    return "let go: none read"
  a = np.abs(across)
  return (f"let go {len(a)} times: across the port, the median {np.median(across):+.1f} mm, off it "
          f"the 90th percentile {np.percentile(a, 90):.1f} and the worst {a.max():.1f}; "
          f"within {st.CAPTURE_LATERAL_M * 1000:.0f} mm {int((a <= st.CAPTURE_LATERAL_M * 1000).sum())}")


def trial(off) -> dict:
  """From `off` round the standoff: docked, a few seconds charging,
  unplugged."""
  noise = trial_noise("approach", list(off))
  model, data, body, station = world(off, noise=noise)
  let_go = let_goes(body)
  t0 = float(data.time)
  why = body.run(body.dock_routine())
  out = {"off": list(off), "noise": noise, "band": band_source(), "levers": str(levers()), "dock": why, "dockS": round(float(data.time) - t0, 1),
         "charging": body.charging(), "falls": body.falls, "letGo": let_go}
  trace = list(body._charge_trace)
  out["seatSteps"] = sum(1 for t in trace if "seat" in t) - 1
  out["pushes"] = sum(1 for t in trace if "try" in t)
  if body.charging():
    body.run(body.dock_hold_routine(5.0))
    t1 = float(data.time)
    body.run(body.undock_routine())
    body.run(body.hold_routine(4.0))
    out.update(undock=next((t["undock"] for t in body._charge_trace if "undock" in t), "unplugged"),
               undockS=round(float(data.time) - t1, 1), unplugged=not body.charging(),
               parked=bool(station.flags["parked"]), breaks=station.breaks)
  out["fallsAfter"] = body.falls
  return out


def approach(n: int, parallel: int, seed: int = 559) -> list[dict]:
  """The starts: a grid of three (head on, and 0.2 m and 20 deg off each
  way), then `n` drawn round the standoff (+-0.2 m along, +-0.25 m across,
  +-25 deg) -- one process a trial."""
  rng = np.random.default_rng(seed)
  starts = [(0.0, 0.0, 0.0), (0.0, 0.2, 20.0), (0.0, -0.2, -20.0)]
  starts += [tuple(float(round(v, 3)) for v in (rng.uniform(-0.2, 0.2), rng.uniform(-0.25, 0.25),
                                                rng.uniform(-25, 25))) for _ in range(n)]

  def run(off):
    cmd = _child("--one", json.dumps(off))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    try:
      return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return {"off": list(off), "dock": "crashed", "stderr": r.stderr[-400:]}

  with ThreadPoolExecutor(parallel) as pool:
    rows = list(pool.map(run, starts))
  print(f"{'start (m, m, deg)':22s} {'dock':40s} {'s':>5s} {'steps':>5s} {'push':>4s}  {'unplug':12s} {'s':>5s} falls")
  for r in rows:
    print(f"{str(tuple(r['off'])):22s} {r['dock'][:40]:40s} {r.get('dockS', 0):5.1f} "
          f"{r.get('seatSteps', 0):5d} {r.get('pushes', 0):4d}  {str(r.get('undock', '-'))[:12]:12s} "
          f"{r.get('undockS', 0):5.1f} {r.get('fallsAfter', '-')}")
  docked = [r for r in rows if r["dock"] == "docked"]
  unplugged = [r for r in docked if r.get("unplugged") and r.get("parked")]
  print(f"docked {len(docked)} of {len(rows)}; unplugged and parked {len(unplugged)} of {len(docked)}; "
        f"falls {sum(r.get('fallsAfter', 0) for r in rows)}")
  print(let_go_line(rows))
  return rows


#: `--seats`' grid, in the station's frame: how far behind the seat (m, +
#: away from the wall), to its left (m) and turned to its left (deg).
SEAT_BACKS, SEAT_LEFTS, SEAT_TURNS = ((-0.03, 0.0, 0.03, 0.06), (-0.06, -0.04, -0.02, 0.0, 0.02,
                                                                0.04, 0.06), (-6, -3, 0, 3, 6))


def seat_trial(off) -> dict:
  """From the seat `off` (as `--seats` draws it): the station fitted from
  the standoff first and again at the seat, the standoff's fit kept where
  the seat's sees no pair -- as `dock_routine` keeps it -- then the plug-in
  and, plugged in, the unplug and the plug home."""
  from pluggybot.activity import station as st
  from pluggybot.humanoid import charge
  noise = trial_noise("seat", list(off))
  model, data, body, station = world(noise=noise)
  first = charge.look(body)
  s = body._station
  x, y = s.to_world(st.SEAT_X - off[0], st.SEAT_Y + off[1])
  body.start_at(x, y, s.yaw + math.radians(off[2]))
  body.run(body.hold_routine(1.0))
  seen = charge.look(body) or first
  out = {"off": list(off), "noise": noise, "band": band_source(), "levers": str(levers()),
         "lookedAtSeat": charge.look(body) is not None}
  if seen is None:
    return {**out, "why": "no look"}
  trace = []
  let_go = let_goes(body)
  t0 = float(data.time)
  why = body.run(charge.plug_in_routine(body, seen, trace))
  out.update(why=why, s=round(float(data.time) - t0, 1), tries=len(trace),
             swing=trace[-1]["swing"] if trace else None, falls=body.falls, letGo=let_go)
  if why == "plugged in":
    t1 = float(data.time)
    out["unplug"] = body.run(charge.unplug_routine(body, seen, []))
    body.run(body.hold_routine(4.0))
    out.update(unplugS=round(float(data.time) - t1, 1), parked=bool(station.flags["parked"]),
               fallsAfter=body.falls)
  return out


def seats(parallel: int) -> list[dict]:
  """Every seat of `SEAT_*`'s grid, one process a trial."""
  import itertools
  offs = list(itertools.product(SEAT_BACKS, SEAT_LEFTS, SEAT_TURNS))

  def run(off):
    cmd = _child("--one-seat", json.dumps(off))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    try:
      return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return {"off": list(off), "why": "crashed", "stderr": r.stderr[-400:]}

  with ThreadPoolExecutor(parallel) as pool:
    rows = list(pool.map(run, offs))
  for r in rows:
    if r.get("why") != "plugged in" or r.get("unplug") != "unplugged" or not r.get("parked"):
      print(f"{str(tuple(r['off'])):22s} {r.get('why', '')[:50]:50s} {r.get('unplug', '-')}")
  docked = [r for r in rows if r.get("why") == "plugged in"]
  home = [r for r in docked if r.get("unplug") == "unplugged" and r.get("parked")]
  print(f"plugged in {len(docked)} of {len(rows)} (swung {sum(r['swing'] == 20 for r in docked)}, "
        f"straight across {sum(r['swing'] == 0 for r in docked)}); unplugged and the plug home "
        f"{len(home)} of {len(docked)}; falls {sum(r.get('fallsAfter', r.get('falls', 0)) for r in rows)}")
  print(let_go_line(rows))
  return rows


#: Where `--walk-in` sends the robot before the loop sends it to charge: the
#: house's spawns and rooms across it from the station
#: (`models/home_world.meta.json`), and the facility's across the street.
WALK_IN_FROM = {"bedroom": (1.5, 4.5), "hall": (-3.5, 1.0), "kitchen": (-8.5, 4.0),
                "workshop": (-8.5, -2.0), "garden": (7.5, 2.0), "garden_south": (3.0, -4.0),
                "lobby": (20.5, 0.0), "lab": (25.0, 2.0)}


def walk_in(place: str, explore_s: float) -> dict:
  """The loop's own charge path (`HubLifecycle.go_charge`) from `place`: a
  fresh humanoid explores for `explore_s`, walks there on its own map, and
  is sent to charge -- the walk to the standoff on its belief, the station
  off its tags, the plug-in. Docked or why not, how far its belief was off
  (m, deg) there and at the end, the times."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  cfg = world_config(HUMANOID_HOME)
  noise = trial_noise("walk-in", [place, explore_s])
  life, body, station = _life(noise)
  data = life.data
  life.blacklist, life.floor_explored = set(), False

  def off():
    (bx, by, bh), (tx, ty, th) = body.pose, body.true_pose()
    turn = abs((bh - th + math.pi) % (2 * math.pi) - math.pi)
    return [round(math.hypot(bx - tx, by - ty), 3), round(math.degrees(turn), 1)]

  out = {"place": place, "exploreS": explore_s, "noise": noise, "band": band_source(), "levers": str(levers())}
  try:
    body.start_at(*cfg["start"])
    body.start_discovery()
    body.run(body.look_around_routine())
    life.explore(budget=explore_s, mark_done=False)
    x, y = WALK_IN_FROM[place]
    t0 = float(data.time)
    out["there"] = bool(body.run(body.go_to_routine(x, y, timeout=300.0)))
    out["outWhy"] = "" if out["there"] else life.drive_why(x, y)
    tx, ty, _ = body.true_pose()
    out.update(outS=round(float(data.time) - t0, 1), fromM=round(math.hypot(tx - x, ty - y), 2),
               offThere=off(), parked=bool(station.flags["parked"]))
    t1 = float(data.time)
    let_go = let_goes(body)
    out["docked"] = bool(life.go_charge())
    out.update(why=life.charge_failure, inS=round(float(data.time) - t1, 1), offEnd=off(),
               tries=sum(1 for t in body._charge_trace if "try" in t), falls=body.falls,
               trace=body.charge_trace(), letGo=let_go)
  finally:
    body.close()
  return out


def walk_ins(explores: tuple, parallel: int) -> list[dict]:
  """Every place in `WALK_IN_FROM` after each explore -- one process a
  trial."""
  trials = [(p, e) for e in explores for p in WALK_IN_FROM]

  def run(t):
    cmd = _child("--one-walk-in", json.dumps(t))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    try:
      return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return {"place": t[0], "exploreS": t[1], "docked": False, "why": "crashed",
              "stderr": r.stderr[-400:]}

  with ThreadPoolExecutor(parallel) as pool:
    rows = list(pool.map(run, trials))
  print(f"{'from':13s} {'explore':>7s} {'there':>5s} {'out s':>6s} {'off there':>12s} "
        f"{'docked':>6s} {'in s':>6s} {'off end':>12s} {'tries':>5s} falls  why not")
  for r in rows:
    print(f"{r['place']:13s} {r['exploreS']:7.0f} {str(r.get('there', '-')):>5s} "
          f"{r.get('outS', 0):6.1f} {str(r.get('offThere', '-')):>12s} {str(r['docked']):>6s} "
          f"{r.get('inS', 0):6.1f} {str(r.get('offEnd', '-')):>12s} {r.get('tries', 0):5d} "
          f"{r.get('falls', '-')!s:>5s}  {r.get('why', '')}")
  print(f"docked {sum(r['docked'] for r in rows)} of {len(rows)}")
  print(let_go_line(rows))
  return rows


def _life(noise: str | None = None):
  """The humanoid's house and a lifecycle on it, as the loop runs one: the
  station's activity hooked, no deadline, its body drawing `noise`'s noise
  (`--noise`'s, else the robot's own) and its scan off `--band`'s source.
  (life, body, station)."""
  from pluggybot.body import body_for
  from pluggybot.lifecycle import HUMANOID_HOME, HubLifecycle, points_ledger, world_config
  from pluggybot.robot import world_spec
  cfg = world_config(HUMANOID_HOME)
  model = world_spec(cfg["model"]).compile()
  data = mujoco.MjData(model)
  body = body_for(model, data, realtime=False, grid_bounds=cfg["grid_bounds"],
                  noise=noise or os.environ.get(NOISE_ENV), band=band_source(),
                  levers=levers())
  life = HubLifecycle(model, data, body=body, battery_wh=cfg["hosting_battery_wh"],
                      grid_bounds=cfg["grid_bounds"],
                      low_battery_wh=cfg["low_battery_wh"], ledger=points_ledger(None),
                      world=HUMANOID_HOME, errands=[], near_field=True)
  acts = cfg["activities"](model, data)
  station = next(a for a in acts if a.name == "station")
  life.body.step_hooks.append(acts.step_hook(model, data))
  life.max_sim_time = life.explore_deadline = 1e9
  return life, life.body, station


#: `--lost`'s start, in the station's frame (m): 2 m out on the seat's line,
#: facing the station -- past 1.07 m, so the tags are not in view.
LOST_FROM_X = -2.0
#: ...and `--view lost`'s and `--strip lost`'s belief, set this wrong: 0.7 m
#: nearer the wall than it is, so the walk to the standoff ends 1.45 m off
#: the station's face, where its tags are above the colour camera's view.
LOST_SCENE_OFF = (0.7, 0.0, 0.0)
#: `--lost --far`'s starts (#572): 2 m out, the house's places and the
#: facility's across the street (`WALK_IN_FROM`), and the storeroom whose
#: counter the jobs are at (#559's stage 3) -- each facing the station. ⚠
#: NOT THE WORKSHOP'S WALK-IN GOAL, its table's middle: started there, the
#: robot was thrown out of the table, and laid its map wedged against it.
LOST_FROM = {"station": None, **WALK_IN_FROM, "workshop": (-8.5, -0.8), "store": (25.0, -3.0)}
#: ...in the far table's three groups (`--from` takes a group's name too).
LOST_GROUPS = {"near": ("station",),
               "house": ("bedroom", "hall", "kitchen", "workshop", "garden", "garden_south"),
               "street": ("lobby", "lab", "store")}
#: ...its belief set this far wrong, m, and turned this much, deg, either
#: way: what the live pair's had drifted to (#572). 2 m out, a grid of each
#: (`FAR_GRID_M` by `FAR_GRID_DEG`, a bearing and a side drawn); elsewhere,
#: drawn.
FAR_M, FAR_DEG = (1.0, 5.0), (5.0, 20.0)
FAR_GRID_M, FAR_GRID_DEG = (1.0, 2.0, 3.0, 4.0, 5.0), (5.0, 12.0, 20.0)


def zone_of(x: float, y: float) -> str:
  """The house's zone a point is in (`home.ZONES`), or "?"."""
  from pluggybot.home import world as home
  for z in home.ZONES:
    (x0, y0), (x1, y1) = z["min"], z["max"]
    if x0 <= x <= x1 and y0 <= y <= y1:
      return z["name"]
  return "?"


def lost_start(body, off, place: str = "station") -> None:
  """`body` at `place` -- `LOST_FROM_X` facing the station, or one of
  `LOST_FROM` facing it -- its belief put `off` wrong (m along the
  station's +x, m across it, deg)."""
  from pluggybot.activity import station as st
  s = body._station
  if LOST_FROM[place] is None:
    (x, y), yaw = s.to_world(LOST_FROM_X, st.SEAT_Y), s.yaw
  else:
    x, y = LOST_FROM[place]
    cx, cy = s.to_world(0.0, 0.0)
    yaw = math.atan2(cy - y, cx - x)
  body.start_at(x, y, yaw)
  dx, dy = s.to_world(off[0], off[1])
  body.mission._set_pose(x + dx - s.x, y + dy - s.y, yaw + math.radians(off[2]))


def _off(belief, truth) -> list:
  """How far a belief is from the truth: m, and deg (+ turned left of it)."""
  (bx, by, bh), (tx, ty, th) = belief, truth
  return [round(math.hypot(bx - tx, by - ty), 3),
          round(math.degrees(math.remainder(bh - th, 2 * math.pi)), 1)]


def _wire(p) -> tuple:
  """A belief event's pose (`navigator.wire_pose`) back as (x, y, rad)."""
  return p["x"], p["y"], math.radians(p["yawDeg"])


def lost_trial(off, place: str = "station", explore_s: float = 0.0) -> dict:
  """A fresh humanoid at `place` (`lost_start`), its belief put `off`
  wrong (m along the station's +x, m across it, deg) on an empty map --
  explored `explore_s` first, if any, laying its map through that belief
  as the live pair's were -- and the loop's own charge path
  (`HubLifecycle.go_charge`): docked or why not, the belief's error at the
  start, as the charge began, where the lost search began (and where the
  robot truly was) and at the end (m, deg), how the walk to the standoff
  last ended, and the belief's records (`lost`, `fixed`, `searched`)."""
  noise = trial_noise("lost", {"off": list(off), "from": place, "explore": explore_s})
  life, body, station = _life(noise)

  def err():
    return _off(body.pose, body.true_pose())

  try:
    lost_start(body, off, place)
    out = {"off": list(off), "from": place, "noise": noise, "band": band_source(), "levers": str(levers()),
           "offStart": err()}
    if explore_s:
      life.blacklist, life.floor_explored = set(), False
      body.start_discovery()
      body.run(body.look_around_routine())
      life.explore(budget=explore_s, mark_done=False)
    out.update(exploreS=explore_s, offCharge=err())
    t0 = float(life.data.time)
    let_go = let_goes(body)
    out["docked"] = bool(life.go_charge())
    walk = body.last_drive or {}
    out.update(why=life.charge_failure, s=round(float(life.data.time) - t0, 1), offEnd=err(),
               zoneEnd=zone_of(*body.true_pose()[:2]), falls=body.falls,
               walk={"why": walk.get("why"), "shortM": walk.get("shortM")}, letGo=let_go)
    events = []
    for e in body.belief_events:
      rec = {k: v for k, v in e.items() if k in ("why", "fixture", "found", "ended", "seconds",
                                                  "viewpoints", "arounds", "dropped", "atM")}
      truth = _wire(e["truth"])
      rec.update(off=_off(_wire(e["before"]), truth), zone=zone_of(*truth[:2]))
      events.append(rec)
    out["events"] = events
    out["outcome"] = outcome(out)
  finally:
    body.close()
  return out


def outcome(r: dict) -> str:
  """How a lost trial ended: docked without a search (the station in sight
  where its walk ended), found by the search and docked, found and not
  docked, not found and docked all the same (a retried walk ended in
  sight of it), not found, or never searched -- its walk gave up further
  from the standoff than the board decides from."""
  if r.get("why") == "crashed":
    return "crashed"
  searched = next((e for e in r.get("events", []) if e["why"] == "searched"), None)
  if searched is None:
    return "docked" if r["docked"] else "never searched"
  if searched["found"]:
    return "found, docked" if r["docked"] else "found, not docked"
  return "missed, docked" if r["docked"] else "not found"


def losts(n: int, parallel: int, seed: int = 476) -> list[dict]:
  """Four set wrong each way -- 0.7 m out from the wall, in toward it, and
  either way along it -- and `n` drawn 0.4-1 m off in any direction and up
  to 5 deg turned, one process a trial."""
  rng = np.random.default_rng(seed)
  offs = [(-0.7, 0.0, 0.0), (0.7, 0.0, 0.0), (0.0, 0.7, 0.0), (0.0, -0.7, 0.0)]
  for _ in range(n):
    r, a = rng.uniform(0.4, 1.0), rng.uniform(-math.pi, math.pi)
    offs.append(tuple(float(round(v, 3)) for v in (r * math.cos(a), r * math.sin(a),
                                                     rng.uniform(-5.0, 5.0))))
  rows = _fly_losts([(off, "station", 0.0) for off in offs], parallel)
  print(f"{'belief set off (m, m, deg)':28s} {'docked':>6s} {'s':>6s} {'off end':>14s}  "
        f"searched  why not")
  for r in rows:
    found = next((e for e in r.get("events", []) if e["why"] == "searched"), None)
    print(f"{str(tuple(r['off'])):28s} {str(r['docked']):>6s} {r.get('s', 0):6.1f} "
          f"{str(r.get('offEnd', '-')):>14s}  "
          f"{'-' if found is None else (found['ended'] + ' ' + str(found['seconds']) + ' s'):9s} "
          f"{r.get('why', '')}")
  print(f"docked {sum(r['docked'] for r in rows)} of {len(rows)}")
  print(let_go_line(rows))
  return rows


def far_losts(places: list[str], n: int, parallel: int, explore_s: float = 0.0,
              seed: int = 572) -> list[dict]:
  """`--lost --far` (#572): from each of `places` (`LOST_FROM`), the belief
  set `FAR_M` and `FAR_DEG` wrong -- 2 m out, every cell of the grid; from
  anywhere else, `n` drawn -- a bearing and a side drawn for each, one
  process a trial."""
  rng = np.random.default_rng(seed)
  trials = []
  for place in places:
    cells = ([(r, deg) for r in FAR_GRID_M for deg in FAR_GRID_DEG] if LOST_FROM[place] is None
             else [(rng.uniform(*FAR_M), rng.uniform(*FAR_DEG)) for _ in range(n)])
    for r, deg in cells:
      a, side = rng.uniform(-math.pi, math.pi), rng.choice((-1.0, 1.0))
      off = tuple(float(round(v, 3)) for v in (r * math.cos(a), r * math.sin(a), side * deg))
      trials.append((off, place, explore_s))
  rows = _fly_losts(trials, parallel)
  lost_table(rows)
  return rows


def _fly_losts(trials: list, parallel: int) -> list[dict]:
  """Each `(off, place, explore_s)` a `lost_trial` in a process of its own."""
  def run(t):
    off, place, explore_s = t
    cmd = _child("--one-lost", json.dumps(
      {"off": list(off), "from": place, "explore": explore_s}))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    try:
      return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return {"off": list(off), "from": place, "docked": False, "why": "crashed",
              "outcome": "crashed", "stderr": r.stderr[-400:]}

  with ThreadPoolExecutor(parallel) as pool:
    return list(pool.map(run, trials))


#: `--views`' turns at each start, deg left of facing the station.
VIEW_TURNS = tuple(range(0, 360, 45))


def views(out_png: str = "station_spike_views.png", tilt_deg: float = 0.0) -> list[dict]:
  """What each trial's start gives the two bands to see (#816's stage 2, the
  fair-trial count): the standoff (`--approach`), 2 m out (`--lost`), and
  each of `LOST_FROM`'s places (`--lost --far`, `--walk-in`), facing the
  station and turned `VIEW_TURNS` round from it, laid level by the truth:
  per band the bearings it struck and how many the matcher could take (1 m
  out to short of 8, `ScanMatcher.points`), and the depth camera's free
  bearings -- its depth stream tilted up `tilt_deg` (`DepthCamera.tilt`,
  `--levers tilt`'s). Its depth picture facing the station each place,
  `out_png`."""
  from PIL import Image, ImageDraw
  from pluggybot.activity import station as st
  from pluggybot.mapping.scan_match import MATCH_MIN_M, MATCH_RANGE_M, MIN_INLIERS
  from pluggybot.perception.depth import DepthFrame
  model, data, body, _ = world()
  mi, s = body.mission, body._station
  root = mi.root
  mi.depth.tilt = mi.tilt_goal = math.radians(tilt_deg)  # ...held there (`_after_physics`)
  places = {"standoff": (s.to_world(st.STANDOFF_X, st.SEAT_Y), s.yaw),
            "2 m out": (s.to_world(LOST_FROM_X, st.SEAT_Y), s.yaw)}
  cx, cy = s.to_world(0.0, 0.0)
  for name, at in LOST_FROM.items():
    if at is not None:
      places[name] = (at, math.atan2(cy - at[1], cx - at[0]))
  top = min(mi.lidar.max_range - 1e-6, MATCH_RANGE_M)

  def counts(ranges):
    hit = ranges < mi.lidar.max_range - 1e-6
    return int(hit.sum()), int((hit & (ranges >= MATCH_MIN_M) & (ranges < top)).sum())

  rows, tiles = [], []
  for name, ((x, y), yaw) in places.items():
    for turn in VIEW_TURNS:
      body.start_at(x, y, yaw + math.radians(turn))
      body.run(body.hold_routine(0.2))
      rot = data.xmat[root].reshape(3, 3)
      th = math.atan2(rot[1, 0], rot[0, 0])
      c, s_ = math.cos(th), math.sin(th)
      lv = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]]) @ rot
      h, joints = float(data.xpos[root][2]), mi.waist_read()
      assert mi.depth.tilt == math.radians(tilt_deg)
      raw = mi.depth.frame(data, joints)
      pts = raw.points @ lv.T
      pts[:, 2] += h
      d = mi.depth.band(DepthFrame(z=raw.z, points=pts, self_fraction=raw.self_fraction),
                        lv, h, joints=joints, max_range=mi.lidar.max_range)
      ld = mi.lidar.band(data, lv, h, joints=joints)
      (dh, dm), (lh, lm) = counts(d.ranges), counts(ld.ranges)
      tx, ty, _ = body.true_pose()
      rows.append({"place": name, "turnDeg": turn, "tiltDeg": tilt_deg, "zone": zone_of(tx, ty), "d435": dh,
                   "d435Match": dm, "d435Free": int(len(d.ranges) - dh), "lidar": lh,
                   "lidarMatch": lm})
      if turn == 0:
        z = raw.z
        img = np.where(np.isnan(z), 0, 255 * (1 - np.clip(z / mi.depth.max_z, 0, 1))).astype(np.uint8)
        tile = Image.fromarray(img).convert("RGB").resize((360, 210), Image.NEAREST)
        ImageDraw.Draw(tile).text((6, 4), f"{name} ({zone_of(tx, ty)}): struck {dh}, "
                                  f"matcher {dm}", fill=(255, 60, 60))
        tiles.append(tile)
  body.close()
  print(f"{'place':14s} {'zone':14s} | D435 matcher points facing the station, and turned "
        f"{', '.join(str(t) for t in VIEW_TURNS[1:])} | enough | LIDAR's")
  for name in places:
    rs = [r for r in rows if r["place"] == name]
    turned = " ".join(f"{r['d435Match']:4d}" for r in rs[1:])
    enough = sum(r["d435Match"] >= MIN_INLIERS for r in rs)
    lidar = [r["lidarMatch"] for r in rs]
    print(f"{name:14s} {rs[0]['zone']:14s} | {rs[0]['d435Match']:4d}  {turned} | "
          f"{enough}/{len(rs)} | {min(lidar)}-{max(lidar)}")
  cols = 4
  sheet = Image.new("RGB", (cols * 360, math.ceil(len(tiles) / cols) * 210), (0, 0, 0))
  for k, tile in enumerate(tiles):
    sheet.paste(tile, ((k % cols) * 360, (k // cols) * 210))
  sheet.save(out_png)
  print(f"wrote {out_png}: its depth picture facing the station, each place "
        f"(near bright, {mi.depth.max_z:.0f} m dark, no reading black); 'enough' = the "
        f"matcher's {MIN_INLIERS} points")
  return rows


def _set_off(r: dict) -> tuple[float, float]:
  """A trial's belief as it was set wrong: m, and deg."""
  return math.hypot(r["off"][0], r["off"][1]), r["off"][2]


def lost_table(rows: list[dict]) -> None:
  """A far lost sweep: a line a trial -- where from, how wrong its belief
  was set, as its charge began and where the search began (and where it
  truly was), how it ended -- then how each group and each band of the set
  error ended."""
  for r in rows:
    r["outcome"] = outcome(r)
  print(f"{'from':12s} {'set m/deg':>11s} {'at charge':>13s} {'at search':>13s} "
        f"{'truly in':12s} {'outcome':17s} {'search s':>8s} {'s':>6s} {'end':>13s}  why not")
  for r in rows:
    m, deg = _set_off(r)
    lost = next((e for e in r.get("events", []) if e["why"] == "lost"), None)
    found = next((e for e in r.get("events", []) if e["why"] == "searched"), None)
    print(f"{r.get('from', 'station'):12s} {m:5.2f}/{deg:+5.1f} "
          f"{str(r.get('offCharge', '-')):>13s} {str(lost['off'] if lost else '-'):>13s} "
          f"{lost['zone'] if lost else r.get('zoneEnd', '-'):12s} {r['outcome']:17s} "
          f"{found['seconds'] if found else '-':>8} {r.get('s', 0):6.1f} "
          f"{str(r.get('offEnd', '-')):>13s}  {'' if r['docked'] else r.get('why', '')}")
  kinds = ("docked", "found, docked", "found, not docked", "missed, docked", "not found",
           "never searched", "crashed")

  def line(label, rs):
    if not rs:
      return
    mix = ", ".join(f"{k} {sum(r.get('outcome') == k for r in rs)}" for k in kinds
                    if any(r.get("outcome") == k for r in rs))
    print(f"  {label:26s} docked {sum(r['docked'] for r in rs):2d} of {len(rs):2d}  ({mix})")

  print("== how they ended")
  for group, places in LOST_GROUPS.items():
    line(group, [r for r in rows if r.get("from", "station") in places])
  for lo, hi in ((1.0, 2.0), (2.0, 3.0), (3.0, 5.01)):
    line(f"set {lo:g}-{min(hi, 5):g} m off", [r for r in rows if lo <= _set_off(r)[0] < hi])
  for lo, hi in ((5.0, 10.0), (10.0, 20.01)):
    line(f"set {lo:g}-{min(hi, 20):g} deg off",
         [r for r in rows if lo <= abs(_set_off(r)[1]) < hi])
  line("all", rows)


#: `--reach`: the robot this far out of the station's face, m, along lines
#: this far off its axis, deg (to its left), facing the station and turned
#: this far off it, deg -- each a decode of the head's camera and of the
#: colour imager.
REACH_M = (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
REACH_DEG = (0.0, 15.0, 30.0, 50.0, 65.0)
REACH_TURNS_DEG = (-4.0, 4.0)


def reach() -> list[dict]:
  """How far its cameras read the station's two tags (#572): at each place
  of `REACH_M` by `REACH_DEG`, facing the station `REACH_TURNS_DEG` off, held
  0.6 s, one decode of the head's camera and one of the colour imager -- the
  tags each read -- and, off the head's, each tag placed as `see_station`
  places it and the pair fitted (`charge.fit`), against where they truly
  are. The belief is the truth here: what is measured is the look."""
  from pluggybot.activity import station as st
  from pluggybot.humanoid import charge
  from pluggybot.humanoid.body import TAG_CAMERA
  from pluggybot.humanoid.places import NAV_CAMERA
  from pluggybot.perception.tags import STATION_TAG_IDS, TagDetector
  model, data, body, _ = world()
  s, m = body._station, body.mission
  cams = {name: TagDetector(model, body.handle.el(cam))
          for name, cam in (("head", NAV_CAMERA), ("colour", TAG_CAMERA))}
  truth = {t: s.to_world(0.0, y) for t, (_, y, _) in st.tag_layout().items()}
  rows = []
  try:
    for dist in REACH_M:
      for off in REACH_DEG:
        for turn in REACH_TURNS_DEG:
          a = math.radians(off)
          x, y = s.to_world(-dist * math.cos(a), dist * math.sin(a))
          cx, cy = s.to_world(0.0, 0.0)
          body.start_at(x, y, math.atan2(cy - y, cx - x) + math.radians(turn))
          body.run(body.hold_routine(0.6))
          r = {"m": dist, "offDeg": off, "turnDeg": turn}
          for name, det in cams.items():
            r[name] = sorted(t for t in det.detect(data) if t in STATION_TAG_IDS)
          dets = cams["head"].detect(data)
          ids = [t for t in STATION_TAG_IDS if t in dets]
          if ids:
            _, placed = m._placed(dets, ids)
            r["tagM"] = max(round(math.hypot(p[0] - truth[t][0], p[1] - truth[t][1]), 3)
                            for t, (p, _) in placed.items())
            fit = charge.fit({t: p for t, (p, _) in placed.items()})
            if fit is not None:
              r["fitM"] = round(math.hypot(fit.x - s.x, fit.y - s.y), 3)
              r["fitDeg"] = round(math.degrees(math.remainder(fit.yaw - s.yaw, 2 * math.pi)), 1)
          rows.append(r)
  finally:
    for det in cams.values():
      det.close()
    body.close()
  print(f"{'out, m':>6s} {'off':>4s}  {'tags read: head, colour':24s}"
        f"{'head: worst tag':>16s} {'the pair fitted':>16s}")
  for dist in REACH_M:
    for off in REACH_DEG:
      rs = [r for r in rows if r["m"] == dist and r["offDeg"] == off]
      read = "  ".join(f"{len(r['head'])},{len(r['colour'])}" for r in rs)
      tag = ", ".join(f"{r['tagM']:.3f}" for r in rs if "tagM" in r) or "-"
      fit = ", ".join(f"{r['fitM']:.3f} m {r['fitDeg']:+.1f}" for r in rs if "fitM" in r) or "-"
      print(f"{dist:6.2f} {off:4.0f}  {read:24s}{tag:>16s} {fit:>32s}")
  return rows


def hold(seconds: float) -> dict:
  """Plugged in at the seat, held `seconds`: the pack's gain, W, net of its
  draw standing, and the plug held -- and how far the balancer's pull crept
  the robot in toward the station meanwhile (#703: the sim's truth, read to
  grade, m in toward it and to its left, deg turned left, and how high a sole
  lifted, mm), and how far its belief was from its body at the end."""
  model, data, body, station = world(at_seat=True)
  why = body.run(body.dock_routine())
  if why != "docked":
    return {"dock": why}
  pack = body.pack(800.0, 1.0)
  draws, held = [], []
  soles = [model.geom(body.handle.el(f"{s}_sole")).id for s in ("left", "right")]
  lifted = [0.0]
  floor = [float(data.geom_xpos[g][2]) for g in soles]      # ...each sole's own

  def sample():
    draws.append(pack.power_draw(data))
    held.append(body.charging())
    lifted[0] = max(lifted[0], *(float(data.geom_xpos[g][2]) - z for g, z in zip(soles, floor)))
  body.step_hooks.append(sample)
  frame = body._station

  def stance():
    x, y, yaw = body._true_stance()
    c, s = math.cos(frame.yaw), math.sin(frame.yaw)
    return ((x - frame.x) * c + (y - frame.y) * s, -(x - frame.x) * s + (y - frame.y) * c,
            math.remainder(yaw - frame.yaw, 2 * math.pi))
  a0, l0, t0_ = stance()
  t0 = float(data.time)
  body.run(body.dock_hold_routine(seconds))
  dt = float(data.time) - t0
  a1, l1, t1_ = stance()
  (bx, by, bh), (tx, ty, th) = body.pose, body.true_pose()
  out = {"dock": why, "seconds": round(dt, 1), "chargerW": round(pack.charge_w, 1),
         "drawW": round(float(np.mean(draws)), 1),
         "netW": round(pack.charge_w - float(np.mean(draws)), 1),
         "heldShare": round(float(np.mean(held)), 4), "falls": body.falls,
         "creptInM": round(a1 - a0, 4), "creptLeftM": round(l1 - l0, 4),
         "turnedDeg": round(math.degrees(math.remainder(t1_ - t0_, 2 * math.pi)), 2), "soleLiftedMm": round(lifted[0] * 1000, 1),
         "beliefOffM": round(math.hypot(bx - tx, by - ty), 4),
         "beliefOffDeg": round(math.degrees(abs(math.remainder(bh - th, 2 * math.pi))), 2),
         "matched": body.match_counts}
  print(json.dumps(out))
  return out


def shove(body, model, data) -> None:
  """Shoved backward off its feet, away from the station: 300 N for 0.3 s."""
  away = -np.array([math.cos(body._station.yaw), math.sin(body._station.yaw), 0.0])
  for _ in range(int(0.3 / model.opt.timestep)):
    data.xfrc_applied[body.root, :3] = away * 300.0
    body.run(body.hold_routine(model.opt.timestep))
  data.xfrc_applied[body.root] = 0.0


def fall() -> dict:
  """Plugged in at the seat, then shoved backward off its feet: whether the
  plug let go at the rope's stop, whether the balancer brought it home, and
  the robot up again."""
  model, data, body, station = world(at_seat=True)
  why = body.run(body.dock_routine())
  if why != "docked":
    return {"dock": why}
  breaks0 = station.breaks
  shove(body, model, data)
  t0 = float(data.time)
  home_at = None
  while float(data.time) - t0 < 30.0:
    body.run(body.hold_routine(0.25))
    if home_at is None and station.flags["parked"]:
      home_at = round(float(data.time) - t0, 1)
  out = {"dock": why, "falls": body.falls, "broke": station.breaks > breaks0,
         "plugHomeS": home_at, "stillPlugged": body.charging(),
         "up": body.mission.legs != "getup"}
  print(json.dumps(out))
  return out


#: The lost scene's camera from a start of its own or a belief set wrong
#: its own way: over the robot wherever it walks, this far off, m, and this
#: far down, deg -- near plumb, or a 2.4 m wall beside the robot hides it.
FOLLOW_DIST, FOLLOW_ELEVATION_DEG = 7.0, -75.0
#: ...and its filmstrip's tile this often, s: a walk and a search from
#: further off run 100-250 s.
FOLLOW_EVERY_S = 8.0


#: `--anatomy`'s scene, #596's: the pair on the tests' pack (`--pack demo`),
#: the first robot started under its reserve so that it goes to charge at
#: once, the second too full to charge within the scene; for this long, s.
ANATOMY_BATTERY, ANATOMY_S = (0.22, 0.9), 150.0


def anatomy(seconds: float = ANATOMY_S) -> list[dict]:
  """#596's scene, the first robot's plug-in taken apart, a row an event
  (mm and deg): the sim's truth beside what the robot believes, never fed
  to it, and no sensor read, so the flight is the one unwatched.
    look     the station it fitted, less the truth, both from its feet
    squeeze  the plug against the hand as its jaws begin to shut: off their
             middle along the fingers (+ to the palm), and how far behind
             the plug's face the hand is (45 meant); and since the try's
             look, how its feet truly moved and turned (`feet`) and how its
             belief moved its stance (`belief`), each in the look's frame
    gripped  the jack in the shut jaws, the same two
    push, pushed, let go   the hand and the plug against the port: across
             it (+ to the robot's left), up, out of its face
    plug_in  how the plug-in ended, and its tries."""
  from pluggybot.humanoid import charge
  from pluggybot.humanoid.world import station_pose
  from pluggybot.pair import run_demo_pair
  rows = []

  def mm(v):
    return [round(float(x) * 1000, 1) for x in v]

  def frame_of(frame, p):
    x, y, yaw = frame
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = p[0] - x, p[1] - y
    return np.array([c * dx + s * dy, -s * dx + c * dy, p[2] if len(p) > 2 else 0.0])

  def moved(a, b):
    """`b` from `a`, in `a`'s frame: mm, mm, deg."""
    v = frame_of(a, b)
    return mm(v[:2]) + [round(math.degrees(math.remainder(b[2] - a[2], 2 * math.pi)), 2)]

  def install(body):
    m, d = body._m, body._d
    pre = body.handle.prefix
    grip_site = m.site(f"{pre}{charge.SIDE}_grip").id
    port = m.site(f"{pre}charge_port").id
    plug, jack = m.body("station_plug").id, m.geom("station_jack").id
    face = m.site("station_plug_face").id
    at = {"look": None, "pushed": False}

    def say(kind, **kw):
      rows.append({"t": round(float(d.time), 2), "kind": kind, **kw})
      print(json.dumps(rows[-1]), flush=True)

    def in_hand(point):
      """`point` (on the plug's axis) from the grip site: off the jaws'
      middle along the fingers, + to the palm, and the grip site's way
      behind the plug's face."""
      r = d.site_xmat[grip_site].reshape(3, 3)
      a = r.T @ d.xmat[plug].reshape(3, 3)[:, 0]
      o = r.T @ (point - d.site_xpos[grip_site])
      z = np.array([0.0, 0.0, 1.0]) - a[2] * a
      perp = o - (o @ a) * a
      behind = r.T @ (d.site_xpos[face] - d.site_xpos[grip_site])
      return {"palm": round(float(perp @ (z / np.linalg.norm(z))) * 1000, 1),
              "behind": round(float(behind @ a) * 1000, 1)}

    def at_port(what):
      n = d.site_xmat[port].reshape(3, 3)[:, 2]
      left = np.cross((0.0, 0.0, 1.0), n)
      left = left / np.linalg.norm(left)
      v = what - d.site_xpos[port]
      return mm([v @ left, v @ np.cross(n, left), v @ n])

    look = charge.look

    def looked(b):
      seen = look(b)
      if b is body and seen is not None:
        ts = body._true_stance()
        at["look"] = (tuple(body.stance), ts)
        sx, sy, syaw = station_pose()
        e = frame_of(body.stance, (seen.x, seen.y)) - frame_of(ts, (sx, sy))
        say("look", station=mm(e[:2]) + [round(math.degrees(math.remainder(
          (seen.yaw - body.stance[2]) - (syaw - ts[2]), 2 * math.pi)), 2)])
      return seen
    charge.look = looked
    grip, pull, plug_in = body.grip_routine, body.pull_routine, charge.plug_in_routine

    def gripping(side, closed, force=None):
      squeeze = closed and force == charge.GRIP_MIN_N and not body.charging()
      if squeeze:
        since = {} if at["look"] is None else {
          "feet": moved(at["look"][1], body._true_stance()),
          "belief": moved(at["look"][0], tuple(body.stance))}
        say("squeeze", plug=in_hand(d.xpos[plug]), **since)
      if at["pushed"] and not closed:
        at["pushed"] = False
        say("let go", plug=at_port(d.site_xpos[face]))
      r = yield from grip(side, closed, force)
      if squeeze:
        say("gripped", jack=in_hand(d.geom_xpos[jack]))
      return r

    def pushing(side, way, force, *a, **kw):
      if force != charge.PUSH_N:
        return (yield from pull(side, way, force, *a, **kw))
      say("push", hand=at_port(d.site_xpos[grip_site]), plug=at_port(d.site_xpos[face]))
      r = yield from pull(side, way, force, *a, **kw)
      say("pushed", hand=at_port(d.site_xpos[grip_site]), plug=at_port(d.site_xpos[face]),
          why=r["why"])
      at["pushed"] = True
      return r

    def plugging(b, station, trace):
      r = yield from plug_in(b, station, trace)
      if b is body:
        say("plug_in", result=r, tries=sum(1 for t in trace if "try" in t))
      return r
    body.grip_routine, body.pull_routine = gripping, pushing
    charge.plug_in_routine = plugging

  def ready(lives):
    for life, frac in zip(lives, ANATOMY_BATTERY):
      life.battery.energy_wh = life.battery.capacity_wh * frac
    install(lives[0].body)

  run_demo_pair(world="home_humanoid", max_sim_time=seconds, realtime=False, pack="demo",
                errands=("none", "none"), near_field=True, on_ready=ready)
  return rows


def _follows(lost) -> bool:
  """Whether the lost scene's camera follows the robot: from anywhere but
  its own start and belief (`LOST_SCENE_OFF`), whose fixed view beside the
  station the robot never leaves."""
  return LOST_FROM[lost[0]] is not None or tuple(lost[1]) != LOST_SCENE_OFF


def strip(scene: str = "plug", out: str = "station_spike.png",
          lost=("station", LOST_SCENE_OFF)) -> None:
  """The scene headless, a tile every 1.5 s from beside the station -- or,
  `fall`, every 0.5 s from the viewer's wider camera, from just before the
  shove (its walk in is `plug`'s) until it is up and the plug home -- or,
  `lost`, every
  4 s from further back: the loop's charge path from `lost`'s start (2 m
  out), its belief set `lost`'s offset wrong (`LOST_SCENE_OFF`); given a
  start or an offset of its own, every 8 s from over the robot
  (`_follows`)."""
  from PIL import Image, ImageDraw
  follow = scene == "lost" and _follows(lost)
  if scene == "lost":
    life, body, station = _life()
    model, data = life.model, life.data
    lost_start(body, lost[1], lost[0])
  else:
    model, data, body, station = world()
  r = mujoco.Renderer(model, TILE_H, TILE_W)
  tiles, due = [], [0.0]
  s = body._station
  every, (lx0, ly0, lz0), dist = ((4.0, *VIEW_CAM["lost"]) if scene == "lost"
                                  else (0.5, *VIEW_CAM["fall"]) if scene == "fall"
                                  else (1.5, (-0.25, 0.0, 0.85), 1.4))
  if follow:
    every = FOLLOW_EVERY_S
  # ...the fall's tiles begin once it is plugged in
  filming = [scene != "fall"]

  def hook():
    if not filming[0] or data.time < due[0]:
      return
    due[0] = float(data.time) + every
    cam = mujoco.MjvCamera()
    if follow:
      cam.lookat[:] = (*data.xpos[body.root][:2], 0.5)
      cam.distance, cam.azimuth, cam.elevation = FOLLOW_DIST, 90.0, FOLLOW_ELEVATION_DEG
    else:
      lx, ly = s.to_world(lx0, ly0)
      cam.lookat[:] = (lx, ly, lz0)
      cam.distance, cam.azimuth, cam.elevation = dist, side(s), -12.0
    light = (model.vis.headlight.ambient.copy(), model.vis.headlight.diffuse.copy())
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.5, 0.6
    r.update_scene(data, cam)
    img = Image.fromarray(r.render())
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = light
    f = station.flags
    caption = f"{data.time:.1f} s  plugged in: {bool(f['mated'])}  parked: {f['parked']}"
    if scene == "fall" and body.mission.legs == "getup":
      caption += "  getting up"
    if follow:
      m, deg = _off(body.pose, body.true_pose())
      caption = (f"{data.time:.1f} s  belief {m:.2f} m {deg:+.0f} deg off  "
                 f"plugged in: {bool(f['mated'])}")
    draw = ImageDraw.Draw(img)
    draw.rectangle(draw.textbbox((6, 6), caption), fill=(0, 0, 0))
    draw.text((6, 6), caption, fill=(255, 255, 255))
    tiles.append(img)

  body.step_hooks.append(hook)
  if scene == "lost":
    why = "docked" if life.go_charge() else life.charge_failure
  else:
    why = body.run(body.dock_routine())
  if scene == "fall" and why == "docked":
    filming[0], due[0] = True, float(data.time)
  body.run(body.dock_hold_routine(2.0))
  if scene == "plug" and why == "docked":
    body.run(body.undock_routine())
    body.run(body.hold_routine(3.0))
  elif scene == "fall" and why == "docked":
    shove(body, model, data)
    t0 = float(data.time)
    # ...until it is up and the plug home (`fall`'s 20 s at most), and 2 s on
    while float(data.time) - t0 < 20.0 and not (
        float(data.time) - t0 > 2.0 and body.mission.legs != "getup"
        and station.flags["parked"]):
      body.run(body.hold_routine(0.25))
    body.run(body.hold_routine(2.0))
  if not tiles:
    raise SystemExit(f"{why}: nothing to draw")
  r.close()
  body.close()
  w, h = tiles[0].size
  img = Image.new("RGB", (w * min(ROW, len(tiles)), h * ((len(tiles) + ROW - 1) // ROW)))
  for k, t in enumerate(tiles):
    img.paste(t, (w * (k % ROW), h * (k // ROW)))
  img.save(out)
  print(f"{why}; wrote {out} ({len(tiles)} tiles)")


#: What each viewer scene shows, said in the terminal as it starts.
SCENES = {
  "lost": "the `lost` scene: a humanoid 2 m out whose belief is 0.7 m wrong walks to "
          "where it believes the standoff is, sees no station, steps in by its LIDAR, "
          "finds the station's tags, puts its belief right off them, and walks in again "
          "and plugs itself in.",
  "plug": "the `plug` scene: the humanoid walks in from its standoff, fits the station "
          "off its tags, plugs itself in, charges 3 s and unplugs.",
  "fall": "the `fall` scene: the humanoid plugs itself in as in `plug`, then is shoved "
          "over backward; the plug breaks away, its balancer takes it home, and the "
          "robot gets up.",
}


class _closing:
  """`body` closed as its scene ends, its window closing too: its cameras'
  contexts left to the interpreter's exit raised EGL errors there."""

  def __init__(self, body) -> None:
    self.body = body

  def __enter__(self):
    return self.body

  def __exit__(self, *exc) -> bool:
    self.body.close()
    return False


def view(scene: str, lost=("station", LOST_SCENE_OFF)) -> None:
  """A scene in the viewer at real time, again and again until the window
  closes, each from the standoff: `plug` docks, charges and unplugs; `fall`
  docks and is shoved over plugged in; `lost` is the loop's own charge path
  from `lost`'s start (2 m out), its belief set `lost`'s offset wrong
  (`LOST_SCENE_OFF`) -- given a start or an offset of its own, the camera
  over the robot (`_follows`). (From the seat itself, `fall()`'s start,
  the plug-in took four tries and 73 s: SimNotes.)"""
  import time
  import mujoco.viewer
  follow = scene == "lost" and _follows(lost)
  print((SCENES[scene] if not follow else
         f"the `lost` scene from the {lost[0]}, its belief set {lost[1]} wrong: the loop's "
         "charge path, and how it ends.") + " Close the window to quit.")
  while True:
    life = None
    if scene == "lost":
      life, body, station = _life()
      model, data = life.model, life.data
      lost_start(body, lost[1], lost[0])
    else:
      model, data, body, station = world()
    with mujoco.viewer.launch_passive(model, data) as v, _closing(body):
      if follow:
        v.cam.type, v.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, body.root
        v.cam.distance, v.cam.azimuth = FOLLOW_DIST, 90.0
        v.cam.elevation = FOLLOW_ELEVATION_DEG
      else:
        (lx, ly, lz), v.cam.distance = VIEW_CAM[scene]
        v.cam.lookat[:] = (*body._station.to_world(lx, ly), lz)
        v.cam.azimuth, v.cam.elevation = side(body._station), VIEW_ELEVATION_DEG
      wall = time.perf_counter() - float(data.time)

      def pace():
        if not v.is_running():
          raise SystemExit
        if int(round(data.time / model.opt.timestep)) % SYNC_EVERY == 0:
          v.sync()
          ahead = float(data.time) - (time.perf_counter() - wall)
          if ahead > 0:
            time.sleep(ahead)

      body.step_hooks.append(pace)
      t0 = float(data.time)
      if life is not None:
        why = "docked" if life.go_charge() else life.charge_failure
        for e in body.belief_events:
          print(f"  -> {e['why']}" + (f": found {e['found']} in {e['seconds']} s"
                                       if e["why"] == "searched" else ""))
      else:
        why = body.run(body.dock_routine())
      tries = sum(1 for t in body._charge_trace if "try" in t)
      print(f"  -> {why} in {float(data.time) - t0:.1f} s, {tries} "
            f"{'try' if tries == 1 else 'tries'}")
      if why != "docked":
        body.run(body.hold_routine(3.0))
      elif scene == "fall":
        breaks = station.breaks
        shove(body, model, data)
        body.run(body.hold_routine(20.0))
        print(f"  -> falls {body.falls}; broke away {station.breaks > breaks}; plug home "
              f"{bool(station.flags['parked'])}; up {body.mission.legs != 'getup'}")
      else:
        body.run(body.dock_hold_routine(3.0))
        body.run(body.undock_routine())
        print("  -> " + next((t["undock"] for t in reversed(body._charge_trace)
                              if "undock" in t), "not plugged in"))
        body.run(body.hold_routine(3.0))


def main(argv=None) -> int:
  from pluggybot.batch import watched
  from pluggybot.humanoid.mission import BAND_SOURCES
  watched()
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--approach", action="store_true")
  from pluggybot.home import world as home
  ap.add_argument("--station", default=None, choices=sorted(home.STATION_WALLS),
                  help="--approach and --seats at this station (#560; the house's by default)")
  ap.add_argument("--n", type=int, default=12)
  ap.add_argument("--parallel", type=int, default=3)
  ap.add_argument("--hold", action="store_true")
  ap.add_argument("--seconds", type=float, default=60.0)
  ap.add_argument("--fall", action="store_true")
  ap.add_argument("--walk-in", action="store_true")
  ap.add_argument("--explore", default=None,
                  help="--walk-in's explores before it walks out, s, comma-separated "
                       "(120,240); --lost's one, after its belief is set wrong (none)")
  ap.add_argument("--seats", action="store_true")
  ap.add_argument("--lost", action="store_true")
  ap.add_argument("--far", action="store_true",
                  help="--lost from its belief 1-5 m and 5-20 deg wrong, from --from")
  ap.add_argument("--from", dest="places", default="near,house,street",
                  help="--far's starts: places of LOST_FROM or the groups near, house, "
                       "street, comma-separated")
  ap.add_argument("--lost-table", default=None, metavar="JSON",
                  help="--far's table again, from the rows its --out wrote")
  ap.add_argument("--reach", action="store_true",
                  help="how far its cameras read the station's tags, and the head's fit")
  ap.add_argument("--lost-from", default="station", choices=tuple(LOST_FROM),
                  help="the lost scene's start (--view lost, --strip lost)")
  ap.add_argument("--lost-off", default=None, metavar="X,Y,DEG",
                  help="the lost scene's belief set wrong, m along the station's +x, m "
                       "across it, deg (0.7,0,0)")
  ap.add_argument("--view", nargs="?", const="plug", choices=("plug", "fall", "lost"))
  ap.add_argument("--strip", nargs="?", const="plug", choices=("plug", "fall", "lost"),
                  help="the scene's filmstrip, station_spike.png (fall: station_spike_fall.png, "
                       "lost: station_spike_lost.png)")
  ap.add_argument("--anatomy", action="store_true",
                  help="#596's scene, the first robot's plug-in taken apart: the look, the "
                       "plug in the hand, the feet and the belief since the look, the port")
  ap.add_argument("--out", default=None)
  ap.add_argument("--noise", default=None, metavar="KEY",
                  help="every trial and scene draws KEY's noise, not its own (#560: a row's "
                       "`noise`, a draw flown again; `robot` the robot's own)")
  ap.add_argument("--views", action="store_true",
                  help="what each trial's start gives the LIDAR's and the depth camera's bands "
                       "to see, turned round, and the camera's pictures (#816's stage 2)")
  ap.add_argument("--band", default=None, choices=BAND_SOURCES,
                  help="where every trial's scan comes from: the LIDAR's band (the default, "
                       "as served) or the depth camera's (#816's stage 2; a row's `band`)")
  ap.add_argument("--levers", default=None, metavar="LIST",
                  help="what every trial switches on beside its band, a comma list of "
                       "placed, sweep, tilt and reach=M (`humanoid.mission.Levers`; #816's "
                       "stage 2; a row's `levers`)")
  ap.add_argument("--tilt", type=float, default=0.0, metavar="DEG",
                  help="--views: the depth stream tilted up this much (`DepthCamera.tilt`)")
  ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
  ap.add_argument("--one-walk-in", default=None, help=argparse.SUPPRESS)
  ap.add_argument("--one-seat", default=None, help=argparse.SUPPRESS)
  ap.add_argument("--one-lost", default=None, help=argparse.SUPPRESS)
  args = ap.parse_args(argv)
  if args.station:
    os.environ[STATION_ENV] = args.station
  if args.noise:
    os.environ[NOISE_ENV] = args.noise
  if args.band:
    os.environ[BAND_ENV] = args.band
  if args.levers:
    os.environ[LEVERS_ENV] = args.levers
  levers()                              # ...an unknown lever refused before anything flies
  if args.one:
    print(json.dumps(trial(tuple(json.loads(args.one)))))
    return 0
  if args.one_walk_in:
    print(json.dumps(walk_in(*json.loads(args.one_walk_in))))
    return 0
  if args.one_seat:
    print(json.dumps(seat_trial(tuple(json.loads(args.one_seat)))))
    return 0
  if args.one_lost:
    t = json.loads(args.one_lost)
    print(json.dumps(lost_trial(tuple(t["off"]), t["from"], t["explore"])))
    return 0
  lost = (args.lost_from, LOST_SCENE_OFF if args.lost_off is None
          else tuple(float(v) for v in args.lost_off.split(",")))
  if args.view:
    view(args.view, lost)
    return 0
  if args.lost_table:
    lost_table(json.loads(Path(args.lost_table).read_text()))
    return 0
  if args.lost and args.far:
    places = [p for name in args.places.split(",") for p in LOST_GROUPS.get(name, (name,))]
    unknown = [p for p in places if p not in LOST_FROM]
    if unknown:
      ap.error(f"--from: no such place {', '.join(unknown)} (of {', '.join(LOST_FROM)})")
    rows = far_losts(places, args.n, args.parallel, float(args.explore or 0.0))
  else:
    rows = (approach(args.n, args.parallel) if args.approach else
            anatomy() if args.anatomy else
            reach() if args.reach else
            views(str(Path(args.out).with_suffix(".png")) if args.out
                  else "station_spike_views.png", tilt_deg=args.tilt) if args.views else
            seats(args.parallel) if args.seats else
            losts(args.n, args.parallel) if args.lost else
            walk_ins(tuple(float(e) for e in (args.explore or "120,240").split(",")),
                     args.parallel)
            if args.walk_in else
            [hold(args.seconds)] if args.hold else [fall()] if args.fall else None)
  if rows is None:
    strip(args.strip or "plug", {"lost": "station_spike_lost.png",
                                 "fall": "station_spike_fall.png"}.get(args.strip,
                                                                       "station_spike.png"),
          lost)
    return 0
  if args.out:
    Path(args.out).write_text(json.dumps(rows, indent=1))
  return 0


if __name__ == "__main__":
  sys.exit(main())
