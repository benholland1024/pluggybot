"""A served hour, shortened (#837 lane C, round 3's instrument): one robot of the
served pair flies a chain through all three buildings -- an explore from
nothing, walks to development routes' own ends, a charge in the middle --
the other standing at its start, about 15 minutes of sim; and `--score`
reads, against the truth, where the robot believed it was over the whole
chain, how true its map is, and what moved its belief.

It is not the comparison (`stack_routes.py`): no stamped route is flown, and
nothing here is a held-out route's. Its legs (`LEGS`) are `stack_routes`'s
development ends, each walked from where the last leg left the robot. A walk
leg's budget is the longer of the one planned from the last walk's goal and
the one from where the robot truly stands as the leg begins: the truth is the
instrument's clock, never the belief under test.
Per flight (`--arm`, `--k`, `--held`: the cameras' planted corner, by the
ankles' torques or the lowest as before; the noise keyed `long/K`, never the
arm or the corner):

  OUT/long.ARM.HELD.K.trace.jsonl.gz  (`.HEAD` before `.trace` for a head not the LIDAR's)
                                 the stack_routes trace (the truth beside the
                                 belief every 0.1 s; touch, fall, front stop,
                                 plan, dock events), plus a `leg` and a
                                 `legEnd` row each leg (result "budget" where
                                 the flight's bound closed it), a `belief` row each
                                 belief event (a fix, a relocation, a walls
                                 turn...) with the truth at it, and `counts`
                                 (the matcher's or the walls' verdicts)
  OUT/long.ARM.HELD.K.maps.npz        the robot's map as each leg ended
                                 (`grid_<i>`, log-odds) and the grid its planner
                                 plans on (`plan_<i>`), and under cameras its
                                 wall cells' walk stamps at the end

`--score DIR` (the truth built once a world, `DIR/truth.npz`: what stands on
the floor, robots away, and the doorways off the wall slabs,
`depth_spike.doorways`) prints per flight and leg: the belief's error
(median, p90, worst), the map's wall cells against the true obstacles (how
far each lies from the nearest; the share within 5 and 10 cm; a copy
beside a true one, 15-60 cm off; a phantom past 60 cm), the doorways it has
seen and those its walls shut (raw, and as the planner grows them), and every
belief event with the error before and after it (one that moved the belief
AWAY from the truth is a wrong take).

    MUJOCO_GL=osmesa uv run python scripts/long_flight.py --arm lidar cameras --k 0 1 2 --jobs 6 --out DIR
    uv run python scripts/long_flight.py --score DIR
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import stack_routes as sr  # noqa: E402

#: The chain, for robot 1 from its start: an explore from nothing (e_start_1's
#: budget), then development routes' ends (`stack_routes.ROUTES`), a charge
#: at the station nearest the shop (the mall's: c_mall's) in the middle, and
#: home. Each leg: (kind, the route whose end it walks to, or None).
LEGS = (
  ("explore", "e_start_1"),
  ("walk", "d_garden"),          # out to the garden, (7.0, 1.0)
  ("walk", "s_store"),           # the facility's store, (25.0, -3.0)
  ("walk", "p_lab_from_store"),  # the facility's lab, (24.8, 2.2)
  ("walk", "d_shop"),            # the mall's shop, (21.5, -21.5)
  ("charge", "c_mall"),          # the station nearest, held, then the day's unplug
  ("walk", "s_park"),            # the park, (0.0, -15.0)
  ("walk", "home"),              # robot 1's start
)
#: A charge leg holds the plug this long before the day's unplug, sim s.
CHARGE_HOLD_S = 120.0
#: A walk leg's budget: stack_routes' rule (`BUDGET_S` + `BUDGET_S_M` a metre)
#: on the straight line (`_chain` says from where) times this, the way over
#: the floor being longer than the line.
WAY_OVER_LINE = 1.6
#: A charge leg's budget, sim s: the dock's trip, its hold and the unplug.
CHARGE_BUDGET_S = 300.0 + CHARGE_HOLD_S
#: The truth: a cell whose top stands this high is a true obstacle, m.
TRUE_TOP_M = 0.05
#: A wall cell this far from every true obstacle and within `COPY_M` of one is
#: a copy laid beside it; past `COPY_M`, a phantom, m.
OFF_M, COPY_M = 0.15, 0.60


def _end_of(name: str) -> tuple[float, float]:
  if name == "home":
    return sr.STARTS[1][:2]
  return tuple(sr.ROUTES[name].end)


def _budget(prev: tuple[float, float], end: tuple[float, float]) -> float:
  return sr.BUDGET_S + sr.BUDGET_S_M * WAY_OVER_LINE * math.dist(prev, end)


def _planned(legs: tuple) -> list[float]:
  """Each leg's budget as planned, a walk's from the last walk's goal (the
  start for the first)."""
  out, prev = [], sr.STARTS[1][:2]
  for kind, name in legs:
    if kind == "walk":
      out.append(_budget(prev, _end_of(name)))
      prev = _end_of(name)
    else:
      out.append(sr.ROUTES[name].budget_s if kind == "explore" else CHARGE_BUDGET_S)
  return out


def _chain(me, rec, maps: dict, legs: tuple, given: list):
  """The legs, one after the other, whatever each ended in. A walk's budget
  is the longer of its planned one and the one from where the robot truly
  stands as it begins (the instrument's own clock, never the belief under
  test): planned alone, a walk after the explore was timed off the start,
  and from the robot alone, the park's walk from the mall's station cut two
  of judge2's arrivals. Each leg's goes into `given` as it begins, the
  flight's bound their sum; a leg the bound closes still writes its end,
  result "budget" (`_leg_end`)."""
  planned = _planned(legs)
  for i, (kind, name) in enumerate(legs):
    t0 = float(me.data.time)
    budget = planned[i]
    if kind == "walk":
      end = _end_of(name)
      tx, ty, _ = me.body.true_pose()
      budget = max(budget, _budget((tx, ty), end))
    given.append(budget)
    rec.trace.write(e="leg", i=i, kind=kind, name=name, t=rec.now(), budgetS=round(budget, 1))
    words, result = "", "budget"
    try:
      if kind == "explore":
        result = yield from me.explore_routine(budget=budget, mark_done=False)
      elif kind == "walk":
        result = yield from me.body.go_to_routine(*end, timeout=budget)
        drive = me.body.last_drive
        words = "" if drive is None or not drive.get("why") else me.body.gave_up(drive)
      else:
        result = yield from me.go_charge_routine()
        if me.body.charging():
          # ...plugged in, the station fixes the belief as the served day's
          # charge does first (`HubLifecycle.charge_routine`)
          me.body.anchor_at_dock()
          yield from me.body.hold_routine(CHARGE_HOLD_S)
          yield from me.unplug_routine("leaving, for the instrument")
          result = "unplugged" if not me.body.charging() else "still plugged in"
        else:
          words = me.charge_failure
    except BaseException as e:
      if not isinstance(e, GeneratorExit):
        result = f"raised {type(e).__name__}"
      raise
    finally:
      _leg_end(me, rec, maps, i, t0, result, words)
  return "chained"


def _leg_end(me, rec, maps: dict, i: int, t0: float, result, words: str) -> None:
  """A leg's end, its map (`grid_<i>`) and the grid the planner plans on
  (`plan_<i>`: the depth camera's low layer burned in), and the verdicts."""
  tx, ty, _ = me.body.true_pose()
  rec.trace.write(e="legEnd", i=i, t=rec.now(), simS=round(float(me.data.time) - t0, 2),
                  result=result if isinstance(result, (bool, str, type(None))) else str(result),
                  words=words, trueAt=[round(tx, 3), round(ty, 3)])
  maps[f"grid_{i}"] = me.body.grid.grid.astype(np.float32).copy()
  maps[f"plan_{i}"] = np.asarray(me.body.mission._planning_grid(), dtype=np.float32).copy()
  rec.trace.write(e="counts", i=i, counts=dict(me.body.match_counts))


class Events:
  """Every belief event into the trace as it is raised, read each physics
  step as the loop drains them: `Navigator.belief_events` keeps only the
  last `BELIEF_EVENTS_KEPT`, so a leg's end read the rest gone."""

  def __init__(self, me, rec):
    self.me, self.rec, self.seen = me, rec, 0

  def __call__(self) -> None:
    events = self.me.body.belief_events
    if events and events[-1]["seq"] > self.seen:
      self.seen = _events(self.me, self.rec, self.seen)


def _events(me, rec, seen: int) -> int:
  """Every belief event since the last read, with the truth it carries."""
  events = me.body.belief_events
  for r in events:
    if r["seq"] > seen:
      rec.trace.write(e="belief", **{k: v for k, v in r.items() if k != "seq"}, seq=r["seq"])
  return max([seen] + [r["seq"] for r in events])


def flight_name(arm: str, held: str, k: int, head: str = "lidar") -> str:
  """A flight's files' stem: one of another head than the LIDAR's (#837) named so, never over its."""
  return f"long.{arm}.{held}.{k}{'' if head == 'lidar' else '.' + head}"


def fly(arm: str, k: int, out: pathlib.Path, legs: tuple = LEGS, held: str = "torques",
        head: str = "lidar") -> pathlib.Path:
  """One flight: the trace and its maps (the module's doc); `legs` the
  first of `LEGS` (all of them, but to try the instrument); `held` the
  planted sole's corner the cameras' odometry holds: `torques`, nearest its
  centre of pressure, or `lowest`, as before (`odometry.ANKLES`); `head` the
  head both robots wear (`--head`, #837)."""
  from pluggybot import tick
  from pluggybot.humanoid.odometry import StanceOdometry
  StanceOdometry.held_by_torques = held == "torques"
  noise = f"long/{k}"
  name = flight_name(arm, held, k, head)
  path = out / f"{name}.trace.jsonl.gz"
  trace = sr.Trace(path)
  start = sr.STARTS[1]
  # ...the head's budgets are as planned (the run's `max_sim_time`); each
  # leg's own, given as it begins, rides its `leg` row (`_chain`)
  legs_s = _planned(legs)
  budget = float(sum(legs_s))
  trace.write(head={"route": "long", "kind": "chain", "robot": 1, "arm": arm, "held": held, "k": k, "noise": noise,
                    "commit": sr.commit(), "world": sr.WORLD, "start": start, "end": None, "tolM": 0.5,
                    "budgetS": budget, "legs": [list(x) for x in legs], "legBudgetsS": [round(b, 1) for b in legs_s],
                    "chargeHoldS": CHARGE_HOLD_S, "standS": sr.STAND_S, "sampleS": sr.SAMPLE_S,
                    "samples": ["t", "tx", "ty", "tth", "bx", "by", "bth", "falls", "charging"],
                    **({} if head == "lidar" else {"head": head})})
  maps: dict = {}
  wall0 = time.time()
  try:
    me, other = sr.build(arm, noise, head)
    me.body.start_at(start[0], start[1], math.radians(start[2]))
    for life, at in ((me, (start[0], start[1], math.radians(start[2]))), (other, sr.life_start(other))):
      life.begin(at, max_sim_time=sr.STAND_S + budget + 2 * sr.BOUND_PAST_S).close()
    tick.run_many([(me.body.stepper, me.body.hold_routine(sr.STAND_S)),
                   (other.body.stepper, other.body.hold_routine(sr.STAND_S))], name="stand:long")
    rec = sr.Recorder(me, trace)
    me.body.step_hooks.append(rec)
    me.body.step_hooks.append(Events(me, rec))
    sr._watch_plans(me.body.mission, rec)
    sr._watch_dock(me.body, rec)
    t0 = float(me.data.time)
    given: list = []
    routine = sr._until(_chain(me, rec, maps, legs, given),
                        lambda: float(me.data.time) - t0 >= sum(given) + sr.BOUND_PAST_S)
    w0 = time.time()
    result, _ = tick.run_many([(me.body.stepper, routine), (other.body.stepper, tick.result(None))],
                              name="long", waits=[None, lambda: other.body.hold_routine(1.0)])
    rec.sample()
    mi = me.body.mission
    if getattr(mi, "wall_walk", None) is not None:
      maps["wall_walk"] = mi.wall_walk.astype(np.float32)
      maps["walked_m"] = np.float64(mi.walked_m)
    g = me.body.grid
    maps.update(res=np.float64(g.resolution), x_min=np.float64(g.x_min), y_min=np.float64(g.y_min))
    trace.write(end={"result": result if isinstance(result, (bool, str, type(None))) else str(result),
                     "simS": round(float(me.data.time) - t0, 3), "wallS": round(time.time() - w0, 2),
                     "buildS": round(time.time() - wall0, 2), "charging": bool(me.body.charging()),
                     "givenS": round(sum(given), 1)})
  except Exception as e:                          # a flight's crash is its end
    import traceback
    trace.write(end={"crashed": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
  finally:
    trace.close()
    if maps:
      np.savez_compressed(out / f"{name}.maps.npz", **maps)
  return path


def _job(args) -> None:
  arm, k, out, n, held, *head = args
  path = fly(arm, k, pathlib.Path(out), LEGS[:n], held, *head)
  end = None
  with gzip.open(path, "rt") as f:
    for line in f:
      o = json.loads(line)
      if "end" in o:
        end = o["end"]
  print(json.dumps({"arm": arm, "held": held, "k": k, **({} if end is None else {k_: end.get(k_) for k_ in
                                                                     ("result", "simS", "wallS", "crashed")})}),
        flush=True)


# ---- the score ---------------------------------------------------------------


def truth(out: pathlib.Path) -> dict:
  """What stands on the floor over the world's map, the robots away, and its
  doorways: built once and kept (`truth.npz`)."""
  path = out / "truth.npz"
  if path.exists():
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
  from depth_spike import doorways
  lives = sr.build("lidar", "long/truth")
  me = lives[0]
  g = me.body.grid
  rows, cols = g.grid.shape
  x0, y0 = g.x_min + 0.5 * g.resolution, g.y_min + 0.5 * g.resolution
  top = sr.floor_truth(me.model, me.data, [life.body.handle.prefix for life in lives],
                       x0, y0, x0 + (cols - 1) * g.resolution, y0 + (rows - 1) * g.resolution)
  doors = doorways(me.model, me.data)
  t = {"top": top.astype(np.float32), "boxes": _boxes(me, lives, top.shape, x0, y0, g.resolution),
       "x0": np.float64(x0), "y0": np.float64(y0),
       "cell": np.float64(g.resolution),
       "doors": np.array([[d["axis"], d["c"], d["lo"], d["hi"]] for d in doors], dtype=np.float64)}
  np.savez_compressed(path, **t)
  return t


def _boxes(me, lives, shape, x0: float, y0: float, res: float) -> np.ndarray:
  """Every cell a box geom's footprint overlaps, the box standing in the
  camera's band (`TRUE_TOP_M` to 1.35 m): the ray cast down a cell's middle
  steps over a 4 cm wall between two middles, so the walls are laid off
  their own slabs too. The robots and what is floor are left out."""
  import mujoco
  from pluggybot.perception.lidar import robot_geoms
  m, d = me.model, me.data
  mine = set()
  for life in lives:
    mine |= set(robot_geoms(m, life.root))
  out = np.zeros(shape, bool)
  ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
  for gi in range(m.ngeom):
    if gi in mine or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_BOX:
      continue
    name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").lower()
    if any(h in name for h in sr.FLOOR_HINTS):
      continue
    R, size, pos = d.geom_xmat[gi].reshape(3, 3), m.geom_size[gi], d.geom_xpos[gi]
    zr = float(np.abs(R[2]) @ size)
    if pos[2] + zr < TRUE_TOP_M or pos[2] - zr > 1.35:
      continue
    ext = np.abs(R[:2]) @ size                     # its footprint's half box
    i0, i1 = int((pos[0] - ext[0] - x0) / res) - 1, int((pos[0] + ext[0] - x0) / res) + 2
    j0, j1 = int((pos[1] - ext[1] - y0) / res) - 1, int((pos[1] + ext[1] - y0) / res) + 2
    i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, shape[1]), min(j1, shape[0])
    if i0 >= i1 or j0 >= j1:
      continue
    cx, cy = x0 + xs[j0:j1, i0:i1] * res - pos[0], y0 + ys[j0:j1, i0:i1] * res - pos[1]
    # ...each cell's middle in the box's own frame, within its half sizes
    # grown by half a cell's diagonal (a cell the slab overlaps)
    u, v = R[0, 0] * cx + R[1, 0] * cy, R[0, 1] * cx + R[1, 1] * cy
    grow = 0.5 * res * math.sqrt(2.0)
    out[j0:j1, i0:i1] |= (np.abs(u) <= size[0] + grow) & (np.abs(v) <= size[1] + grow)
  return out


def _map_row(grid: np.ndarray, t: dict, res: float, xm: float, ym: float,
             plan: np.ndarray | None = None) -> dict:
  """A map's wall cells against the true obstacles, and the doorways: shut
  as the planner grows them off `plan`, the grid it plans on (the map
  itself where a trace kept none)."""
  from scipy import ndimage
  from pluggybot.mapping.frontier import OCC_THRESH
  from pluggybot.navigator import Navigator
  top, cell = t["top"], float(t["cell"])
  assert abs(cell - res) < 1e-9 and top.shape == grid.shape, "the truth is laid on the map's own cells"
  occ = grid > OCC_THRESH
  true = (top >= TRUE_TOP_M) | t["boxes"]
  far = ndimage.distance_transform_edt(~true) * cell   # each cell to the nearest true obstacle, m
  d = far[occ]
  row = {"wallCells": int(occ.sum())}
  if len(d):
    row.update(within5=round(float(np.mean(d <= 0.05 + 1e-9)), 3), within10=round(float(np.mean(d <= 0.10 + 1e-9)), 3),
               p50=round(float(np.median(d)), 3), p90=round(float(np.percentile(d, 90)), 3),
               copies=int(np.sum((d > OFF_M) & (d <= COPY_M))), phantoms=int(np.sum(d > COPY_M)))
  # ...the doorways: seen (any cell of its gap known), shut raw (every gap cell
  # a wall) and shut as the planner grows the walls (every gap cell inside one)
  solid = occ if plan is None else plan > OCC_THRESH
  grown = ndimage.binary_dilation(solid, structure=_disc(Navigator.INFLATION_CELLS))
  seen = shut = shut_grown = 0
  for axis, c, lo, hi in t["doors"]:
    n = max(2, int(round((hi - lo) / res)))
    along = np.linspace(lo + 0.5 * res, hi - 0.5 * res, n)
    xs, ys = (along, np.full(n, c)) if int(axis) == 0 else (np.full(n, c), along)
    ix = np.clip(((xs - xm) / res).astype(int), 0, grid.shape[1] - 1)
    iy = np.clip(((ys - ym) / res).astype(int), 0, grid.shape[0] - 1)
    known = np.abs(grid[iy, ix]) > 1e-6
    if known.mean() < 0.5:
      continue
    seen += 1
    shut += bool(occ[iy, ix].all())
    shut_grown += bool(grown[iy, ix].all())
  row.update(doorsSeen=seen, doorsShut=shut, doorsShutGrown=shut_grown)
  return row


def _disc(r: int) -> np.ndarray:
  y, x = np.ogrid[-r:r + 1, -r:r + 1]
  return x * x + y * y <= r * r


def score(out: pathlib.Path) -> None:
  t = truth(out)
  print(f"truth: {t['top'].shape} cells of {float(t['cell']):.2f} m, {len(t['doors'])} doorways")
  for path in sorted(out.glob("long.*.trace.jsonl.gz")):
    head, end, S, ev = None, None, [], []
    with gzip.open(path, "rt") as f:
      for line in f:
        o = json.loads(line)
        if "s" in o:
          S.append(o["s"])
        elif "e" in o:
          ev.append(o)
        elif "head" in o:
          head = o["head"]
        elif "end" in o:
          end = o["end"]
    name = path.name[:-len(".trace.jsonl.gz")]
    print(f"\n== {name} at {(head or {}).get('commit')}: {end}")
    if not S:                                    # ...crashed before its first sample
      print("  no samples")
      continue
    S = np.array(S, dtype=float)
    err = np.hypot(S[:, 4] - S[:, 1], S[:, 5] - S[:, 2])
    hd = np.abs(np.degrees(np.remainder(S[:, 6] - S[:, 3] + math.pi, 2 * math.pi) - math.pi))
    legs = [e for e in ev if e["e"] == "leg"]
    ends = {e["i"]: e for e in ev if e["e"] == "legEnd"}
    z = np.load(path.with_name(name + ".maps.npz")) if path.with_name(name + ".maps.npz").exists() else None
    for n, lg in enumerate(legs):
      a = lg["t"]
      b = ends[lg["i"]]["t"] if lg["i"] in ends else S[-1, 0]
      inn = (S[:, 0] >= a) & (S[:, 0] <= b)
      e_ = ends.get(lg["i"], {})
      line = (f"  leg {lg['i']} {lg['kind']:7s} {lg['name']:16s} {e_.get('simS', float('nan')):6.1f} s "
              f"{str(e_.get('result'))[:14]:14s} ")
      if inn.any():
        line += (f"belief off: median {np.median(err[inn]):.2f} m, p90 {np.percentile(err[inn], 90):.2f}, "
                 f"worst {err[inn].max():.2f}; heading worst {hd[inn].max():.1f} deg")
      else:                                      # ...ended inside one sample's interval
        line += "belief off: no sample in the leg"
      if z is not None and f"grid_{lg['i']}" in z.files:
        plan = z[f"plan_{lg['i']}"] if f"plan_{lg['i']}" in z.files else None
        m = _map_row(z[f"grid_{lg['i']}"], t, float(z["res"]), float(z["x_min"]), float(z["y_min"]), plan)
        line += (f" | map: {m['wallCells']} wall cells, within 5/10 cm {m.get('within5')}/{m.get('within10')},"
                 f" p90 {m.get('p90')} m, copies {m.get('copies')}, phantoms {m.get('phantoms')};"
                 f" doorways seen {m['doorsSeen']}, shut {m['doorsShut']} (grown {m['doorsShutGrown']})")
      if e_.get("words"):
        line += f" [{e_['words'][:80]}]"
      print(line)
    print(f"  whole chain: belief off median {np.median(err):.2f} m, p90 {np.percentile(err, 90):.2f}, worst "
          f"{err.max():.2f} at {S[int(err.argmax()), 0]:.0f} s; heading worst {hd.max():.1f} deg; "
          f"front stops {sum(e['e'] == 'front' for e in ev)}, falls {sum(e['e'] == 'fall' for e in ev)}, "
          f"touches {sum(e['e'] == 'touch' and not e.get('designed') for e in ev)}")
    wrong, kinds = 0, {}
    for e in ev:
      if e["e"] != "belief" or "truth" not in e:
        continue
      tr, af = e["truth"], e["after"]
      bf = e.get("before", af)
      off0 = math.hypot(bf["x"] - tr["x"], bf["y"] - tr["y"])
      off1 = math.hypot(af["x"] - tr["x"], af["y"] - tr["y"])
      kinds[e["why"]] = kinds.get(e["why"], 0) + 1
      away = off1 > off0 + 0.02
      wrong += away
      if e["why"] != "walls" or away:
        print(f"    {e['why']:10s} at {e['t']:7.1f}: belief off {off0:.2f} -> {off1:.2f} m"
              + ("  WRONG TAKE" if away else ""))
    counts = [e for e in ev if e["e"] == "counts"]
    print(f"  belief events {kinds}; moved away from the truth (wrong takes): {wrong};"
          f" verdicts at the end {counts[-1]['counts'] if counts else {}}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--arm", nargs="+", default=["lidar"], choices=sr.ARMS, help="the arms")
  ap.add_argument("--k", nargs="+", type=int, default=[0], help="the draws: each its own noise")
  ap.add_argument("--held", nargs="+", default=["torques"], choices=("torques", "lowest"),
                  help="the planted sole's corner the cameras' odometry holds: nearest its centre of pressure, "
                       "or its lowest as before")
  ap.add_argument("--jobs", type=int, default=1, help="flights at once, each its own process")
  ap.add_argument("--out", default=None, help="DIR: a trace and its maps a flight")
  ap.add_argument("--legs", type=int, default=len(LEGS), help="fly only the first N legs (to try it)")
  ap.add_argument("--score", metavar="DIR", help="score DIR's flights against the truth")
  ap.add_argument("--head", default="lidar", choices=("lidar", "cameras"),
                  help="both robots wear this head (#837): with no LIDAR, a cameras arm")
  args = ap.parse_args()
  if args.score:
    score(pathlib.Path(args.score).expanduser())
    return
  from pluggybot.batch import watched
  watched()
  if args.out is None:
    ap.error("--out DIR")
  out = pathlib.Path(args.out).expanduser()
  out.mkdir(parents=True, exist_ok=True)
  jobs = [(a, k, str(out), args.legs, h, *(() if args.head == "lidar" else (args.head,)))
          for k in args.k for a in args.arm for h in args.held]
  if args.jobs <= 1:
    for j in jobs:
      _job(j)
    return
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
    for _ in pool.imap_unordered(_job, jobs):
      pass


if __name__ == "__main__":
  main()
