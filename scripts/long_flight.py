"""A served hour, shortened (#837 lane C, round 3's instrument): one robot of the
served pair flies a chain through all three buildings -- an explore from
nothing, walks to development routes' own ends, a charge in the middle --
the other standing at its start, about 15 minutes of sim; and `--score`
reads, against the truth, where the robot believed it was over the whole
chain, how true its map is, and what moved its belief.

It is not the comparison (`stack_routes.py`): no stamped route is flown, and
nothing here is a held-out route's. Its legs (`LEGS`) are `stack_routes`'s
development ends, each walked from where the last leg left the robot.
Per flight (`--arm`, `--k`; the noise keyed `long/K`, never the arm):

  OUT/long.ARM.K.trace.jsonl.gz  (`long.ARM.VARIANT.K` but `--variant moved`)
                                 the stack_routes trace (the truth beside the
                                 belief every 0.1 s; touch, fall, front stop,
                                 plan, dock events), plus a `leg` and a
                                 `legEnd` row each leg, a `belief` row each
                                 belief event (a fix, a relocation, a walls
                                 turn...) with the truth at it, and `counts`
                                 (the matcher's or the walls' verdicts)
  OUT/long.ARM.K.maps.npz        the robot's map as each leg ended
                                 (`grid_<i>`, log-odds), and under cameras its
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
#: on the straight line from the last leg's end times this, the way over the
#: floor being longer than the line.
WAY_OVER_LINE = 1.6
#: A charge leg's budget, sim s: the dock's trip, its hold and the unplug.
CHARGE_BUDGET_S = 300.0 + CHARGE_HOLD_S
#: The truth: a cell whose top stands this high is a true obstacle, m.
TRUE_TOP_M = 0.05
#: A wall cell this far from every true obstacle and within `COPY_M` of one is
#: a copy laid beside it; past `COPY_M`, a phantom, m.
OFF_M, COPY_M = 0.15, 0.60
#: What the map holds at a goal is read this far round it, m.
GOAL_R_M = 3.0
#: A leg's way walked is read off the truth this often, s (every 0.1 s
#: sample adds the body's sway to it).
WAY_EVERY_S = 2.0


def _end_of(name: str) -> tuple[float, float]:
  if name == "home":
    return sr.STARTS[1][:2]
  return tuple(sr.ROUTES[name].end)


def _budget(prev: tuple[float, float], end: tuple[float, float]) -> float:
  return sr.BUDGET_S + sr.BUDGET_S_M * WAY_OVER_LINE * math.dist(prev, end)


def _chain(me, rec, maps: dict, legs: tuple):
  """The legs, one after the other, whatever each ended in."""
  prev = sr.STARTS[1][:2]
  seen = 0
  for i, (kind, name) in enumerate(legs):
    t0 = float(me.data.time)
    rec.trace.write(e="leg", i=i, kind=kind, name=name, t=rec.now())
    words = ""
    if kind == "explore":
      result = yield from me.explore_routine(budget=sr.ROUTES[name].budget_s, mark_done=False)
    elif kind == "walk":
      end = _end_of(name)
      result = yield from me.body.go_to_routine(*end, timeout=_budget(prev, end))
      drive = me.body.last_drive
      words = "" if drive is None or not drive.get("why") else me.body.gave_up(drive)
      prev = end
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
    tx, ty, _ = me.body.true_pose()
    rec.trace.write(e="legEnd", i=i, t=rec.now(), simS=round(float(me.data.time) - t0, 2),
                    result=result if isinstance(result, (bool, str, type(None))) else str(result),
                    words=words, trueAt=[round(tx, 3), round(ty, 3)])
    maps[f"grid_{i}"] = me.body.grid.grid.astype(np.float32).copy()
    seen = _events(me, rec, seen)
    rec.trace.write(e="counts", i=i, counts=dict(me.body.match_counts))
  return "chained"


def _events(me, rec, seen: int) -> int:
  """Every belief event since the last read, with the truth it carries (its
  `t` the sim's, `tRel` the trace's)."""
  events = me.body.belief_events
  for r in events:
    if r["seq"] > seen:
      rec.trace.write(e="belief", **{k: v for k, v in r.items() if k != "seq"}, seq=r["seq"],
                      tRel=round(r["t"] - rec.t0, 3))
  return max([seen] + [r["seq"] for r in events])


class _Pins:
  """Every pin the walls seen again make of the place (`walls.WallPlace.
  pins`, cameras only), each a `pin` row: the belief before and after it,
  the truth as the step it came in ended, the matched wall's stamp, the
  place's doubt across it before the pin, and the gap: how far the wall seen
  lay from the map's (the robot against its own map, no truth in it)."""

  def __init__(self, me, rec, place) -> None:
    self.me, self.rec, self.place, self.seen = me, rec, place, place.seq

  def __call__(self) -> None:
    if self.place.seq <= self.seen:
      return
    new = [p for p in self.place.pins if p[0] > self.seen]
    bx, by, _ = self.me.body.pose
    tx, ty, _ = self.me.body.true_pose()
    for n, (seq, t, axis, shift, x, y, stamp, sd, gap) in enumerate(new):
      after = (new[n + 1][4], new[n + 1][5]) if n + 1 < len(new) else (bx, by)
      self.rec.trace.write(e="pin", t=self.rec.now(), seq=seq, axis=axis, shift=round(shift, 4),
                           before=[round(x, 4), round(y, 4)], after=[round(after[0], 4), round(after[1], 4)],
                           truth=[round(tx, 4), round(ty, 4)], stampM=round(stamp, 3), doubtM=round(sd, 3),
                           gapM=round(gap, 4))
    self.seen = self.place.seq


#: What a camera robot's walls do to its place (`--variant`): `off`, nothing
#: (the heading alone, the map dropped at a fix); `pins`, a wall seen again
#: pins it; `moved`, as served -- pins, and a fix the walls agree with moves
#: the map. Its name goes in the flight's (`long.ARM.VARIANT.K`) where not
#: `moved`.
VARIANTS = ("off", "pins", "moved")


def fly(arm: str, k: int, out: pathlib.Path, legs: tuple = LEGS, variant: str = "moved") -> pathlib.Path:
  """One flight: the trace and its maps (the module's doc); `legs` the
  first of `LEGS` (all of them, but to try the instrument)."""
  from pluggybot import tick
  noise = f"long/{k}"
  label = arm if variant == "moved" else f"{arm}.{variant}"
  path = out / f"long.{label}.{k}.trace.jsonl.gz"
  trace = sr.Trace(path)
  start = sr.STARTS[1]
  legs_s = []
  prev = start[:2]
  for kind, name in legs:
    if kind == "walk":
      legs_s.append(_budget(prev, _end_of(name)))
      prev = _end_of(name)
    else:
      legs_s.append(sr.ROUTES[name].budget_s if kind == "explore" else CHARGE_BUDGET_S)
  budget = float(sum(legs_s))
  trace.write(head={"route": "long", "kind": "chain", "robot": 1, "arm": arm, "k": k, "noise": noise,
                    "variant": variant,
                    "commit": sr.commit(), "world": sr.WORLD, "start": start, "end": None, "tolM": 0.5,
                    "budgetS": budget, "legs": [list(x) for x in legs], "legBudgetsS": [round(b, 1) for b in legs_s],
                    "chargeHoldS": CHARGE_HOLD_S, "standS": sr.STAND_S, "sampleS": sr.SAMPLE_S,
                    "samples": ["t", "tx", "ty", "tth", "bx", "by", "bth", "falls", "charging"]})
  maps: dict = {}
  wall0 = time.time()
  try:
    me, other = sr.build(arm, noise)
    for life in (me, other):
      life.body.mission.pin_walls = variant != "off"
      life.body.move_map_at_fix = variant == "moved"
    me.body.start_at(start[0], start[1], math.radians(start[2]))
    for life, at in ((me, (start[0], start[1], math.radians(start[2]))), (other, sr.life_start(other))):
      life.begin(at, max_sim_time=sr.STAND_S + budget + 2 * sr.BOUND_PAST_S).close()
    tick.run_many([(me.body.stepper, me.body.hold_routine(sr.STAND_S)),
                   (other.body.stepper, other.body.hold_routine(sr.STAND_S))], name="stand:long")
    rec = sr.Recorder(me, trace)
    me.body.step_hooks.append(rec)
    place = getattr(getattr(me.body.mission, "walls", None), "place", None)
    if place is not None:
      me.body.step_hooks.append(_Pins(me, rec, place))
    sr._watch_plans(me.body.mission, rec)
    sr._watch_dock(me.body, rec)
    t0 = float(me.data.time)
    routine = sr._until(_chain(me, rec, maps, legs), lambda: float(me.data.time) - t0 >= budget + sr.BOUND_PAST_S)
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
                     "buildS": round(time.time() - wall0, 2), "charging": bool(me.body.charging())})
  except Exception as e:                          # a flight's crash is its end
    import traceback
    trace.write(end={"crashed": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
  finally:
    trace.close()
    if maps:
      np.savez_compressed(out / f"long.{label}.{k}.maps.npz", **maps)
  return path


def _job(args) -> None:
  arm, k, out, n, variant = args
  path = fly(arm, k, pathlib.Path(out), LEGS[:n], variant)
  end = None
  with gzip.open(path, "rt") as f:
    for line in f:
      o = json.loads(line)
      if "end" in o:
        end = o["end"]
  print(json.dumps({"arm": arm, "variant": variant, "k": k, **({} if end is None else {k_: end.get(k_) for k_ in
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


def _map_row(grid: np.ndarray, t: dict, res: float, xm: float, ym: float) -> dict:
  """A map's wall cells against the true obstacles, and the doorways."""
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
  grown = ndimage.binary_dilation(occ, structure=_disc(Navigator.INFLATION_CELLS))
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


def _at_goal(grid: np.ndarray, t: dict, res: float, xm: float, ym: float,
             goal: tuple[float, float]) -> dict:
  """What the map holds within `GOAL_R_M` of a goal as the robot got there:
  its wall cells against the truth (the share within 10 cm, the copies and
  phantoms past `OFF_M`), and the true obstacles there it holds (a wall cell
  of its own within 10 cm: a wall never in view is never held, so this is
  read between arms, never as a share of what was seeable)."""
  from scipy import ndimage
  from pluggybot.mapping.frontier import OCC_THRESH
  occ = grid > OCC_THRESH
  true = (t["top"] >= TRUE_TOP_M) | t["boxes"]
  ys, xs = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
  near = np.hypot(xm + (xs + 0.5) * res - goal[0], ym + (ys + 0.5) * res - goal[1]) <= GOAL_R_M
  to_true = ndimage.distance_transform_edt(~true) * res
  to_mine = ndimage.distance_transform_edt(~occ) * res
  d = to_true[occ & near]
  held = to_mine[true & near] <= 0.10 + 1e-9
  return {"walls": int(len(d)), "within10": round(float(np.mean(d <= 0.10 + 1e-9)), 2) if len(d) else None,
          "off": int(np.sum(d > OFF_M)), "trueCells": int(held.size),
          "held": round(float(held.mean()), 2) if held.size else None}


def _disc(r: int) -> np.ndarray:
  y, x = np.ogrid[-r:r + 1, -r:r + 1]
  return x * x + y * y <= r * r


def score(out: pathlib.Path) -> None:
  t = truth(out)
  print(f"truth: {t['top'].shape} cells of {float(t['cell']):.2f} m, {len(t['doors'])} doorways")
  table: list[dict] = []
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
    print(f"\n== {name} at {head['commit']}: {end}")
    S = np.array(S, dtype=float)
    err = np.hypot(S[:, 4] - S[:, 1], S[:, 5] - S[:, 2])
    hd = np.abs(np.degrees(np.remainder(S[:, 6] - S[:, 3] + math.pi, 2 * math.pi) - math.pi))
    legs = [e for e in ev if e["e"] == "leg"]
    ends = {e["i"]: e for e in ev if e["e"] == "legEnd"}
    z = np.load(path.with_name(name + ".maps.npz")) if path.with_name(name + ".maps.npz").exists() else None
    beliefs = [e for e in ev if e["e"] == "belief" and "truth" in e]
    every = max(1, int(round(WAY_EVERY_S / float(head.get("sampleS", 0.1)))))
    for n, lg in enumerate(legs):
      a = lg["t"]
      b = ends[lg["i"]]["t"] if lg["i"] in ends else S[-1, 0]
      inn = (S[:, 0] >= a) & (S[:, 0] <= b)
      e_ = ends.get(lg["i"], {})
      if not inn.any():
        print(f"  leg {lg['i']} {lg['kind']:7s} {lg['name']:16s} no samples")
        continue
      idx = np.flatnonzero(inn)
      way = np.r_[idx[::every], idx[-1]]
      walked = float(np.sum(np.hypot(np.diff(S[way, 1]), np.diff(S[way, 2]))))
      e0, e1 = float(err[idx[0]]), float(err[idx[-1]])
      line = (f"  leg {lg['i']} {lg['kind']:7s} {lg['name']:16s} {e_.get('simS', float('nan')):6.1f} s "
              f"{str(e_.get('result'))[:14]:14s} belief off {e0:.2f} -> {e1:.2f} m at its end "
              f"({e1 - e0:+.2f} over {walked:.1f} m walked), worst {err[inn].max():.2f}; heading at its end "
              f"{hd[idx[-1]]:.1f} deg, worst {hd[inn].max():.1f}")
      if z is not None and f"grid_{lg['i']}" in z.files:
        g, res, xm, ym = z[f"grid_{lg['i']}"], float(z["res"]), float(z["x_min"]), float(z["y_min"])
        m = _map_row(g, t, res, xm, ym)
        line += (f" | map: {m['wallCells']} wall cells, within 5/10 cm {m.get('within5')}/{m.get('within10')},"
                 f" p90 {m.get('p90')} m, laid twice (15-60 cm off) {m.get('copies')}, phantoms {m.get('phantoms')};"
                 f" doorways seen {m['doorsSeen']}, shut {m['doorsShut']} (grown {m['doorsShutGrown']})")
        if lg["kind"] == "walk":
          gx, gy = _end_of(lg["name"])
          line += f" | the truth {math.hypot(S[idx[-1], 1] - gx, S[idx[-1], 2] - gy):.2f} m from the goal"
          q = _at_goal(g, t, res, xm, ym, _end_of(lg["name"]))
          line += (f" | at the goal ({GOAL_R_M:.0f} m round): {q['walls']} wall cells, within 10 cm {q['within10']},"
                   f" past 15 cm {q['off']}; true obstacles held {q['held']} of {q['trueCells']} cells")
      if e_.get("words"):
        line += f" [{e_['words'][:80]}]"
      print(line)
      table.append({"arm": head["arm"] + ("" if head.get("variant", "moved") == "moved" else "." + head["variant"]),
                    "k": head["k"], "leg": lg["i"], "name": lg["name"],
                    "e0": e0, "e1": e1, "walked": walked})
      pins = [e for e in ev if e["e"] == "pin" and a <= e["t"] <= b]
      if pins:
        moved = [_across(e) for e in pins]
        gaps = np.abs([e["gapM"] for e in pins if "gapM" in e])
        own = (f"; the walls seen off its own map's (the gap) median {np.median(gaps):.3f} m, p90 "
               f"{np.percentile(gaps, 90):.3f}" if len(gaps) else "")
        print(f"      pins {len(pins)}: across the wall, off the truth {sum(m[0] for m in moved):.2f} -> "
              f"{sum(m[1] for m in moved):.2f} m summed; moved away from the truth {sum(m[1] > m[0] + 0.005 for m in moved)}"
              + own)
      for e in beliefs:
        if a <= _rel(e, head) <= b and (e["why"] != "walls" or "pinM" in e):
          tr, af = e["truth"], e["after"]
          bf = e.get("before", af)
          print(f"      {e['why'] if 'pinM' not in e else 'pin'} at {_rel(e, head):.1f} s: belief off {math.hypot(bf['x'] - tr['x'], bf['y'] - tr['y']):.2f}"
                f" -> {math.hypot(af['x'] - tr['x'], af['y'] - tr['y']):.2f} m")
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
      if away:
        print(f"    WRONG TAKE: {e['why']} at {_rel(e, head):.1f} s: belief off {off0:.2f} -> {off1:.2f} m")
    counts = [e for e in ev if e["e"] == "counts"]
    last = counts[-1]["counts"] if counts else {}
    pins = [_across(e) for e in ev if e["e"] == "pin"]
    if pins or "walls_pinned" in last:
      print(f"  pins {len(pins)} (moved away from the truth across their wall: "
            f"{sum(m[1] > m[0] + 0.005 for m in pins)}; by 2 cm or more: {sum(m[1] > m[0] + 0.02 for m in pins)});"
            f" frames ambiguous {last.get('walls_ambiguous', 0)}, fresh {last.get('walls_fresh', 0)},"
            f" new {last.get('walls_new', 0)}")
    print(f"  belief events {kinds}; moved away from the truth (wrong takes): {wrong};"
          f" verdicts at the end {last}")
  _growth(table)


def _rel(e: dict, head: dict) -> float:
  """A belief event's time on the trace's clock (`tRel`; before it was
  written, the sim's less the stand)."""
  return e["tRel"] if "tRel" in e else e["t"] - float(head.get("standS", 0.0))


def _across(e: dict) -> tuple[float, float]:
  """A pin's error across its wall (along the move it made), before and
  after it, m."""
  bx, by = e["before"]
  ax, ay = e["after"]
  tx, ty = e["truth"]
  mx, my = ax - bx, ay - by
  n = math.hypot(mx, my)
  if n < 1e-12:
    return 0.0, 0.0
  return abs(((bx - tx) * mx + (by - ty) * my) / n), abs(((ax - tx) * mx + (ay - ty) * my) / n)


def _growth(table: list[dict]) -> None:
  """Each leg's belief error at its end, per arm and draw, and how much it
  grew over the leg a 10 m walked: where along the chain it grows fastest."""
  if not table:
    return
  print("\n== the belief's error at each leg's end (m; its growth over the leg in brackets, m a 10 m walked)")
  arms = list(dict.fromkeys(r["arm"] for r in table))
  for i in sorted({r["leg"] for r in table}):
    rows = [r for r in table if r["leg"] == i]
    cells = []
    for arm in arms:
      mine = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["k"])
      cells.append(f"{arm}: " + " ".join(
        f"{r['e1']:.2f}({10 * (r['e1'] - r['e0']) / r['walked']:+.2f})" if r["walked"] > 0.5 else f"{r['e1']:.2f}(-)"
        for r in mine))
    print(f"  leg {i} {rows[0]['name']:16s} " + " | ".join(cells))


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--arm", nargs="+", default=["lidar"], choices=sr.ARMS, help="the arms")
  ap.add_argument("--k", nargs="+", type=int, default=[0], help="the draws: each its own noise")
  ap.add_argument("--jobs", type=int, default=1, help="flights at once, each its own process")
  ap.add_argument("--out", default=None, help="DIR: a trace and its maps a flight")
  ap.add_argument("--legs", type=int, default=len(LEGS), help="fly only the first N legs (to try it)")
  ap.add_argument("--variant", nargs="+", default=["moved"], choices=VARIANTS,
                  help="what a camera robot's walls do to its place (VARIANTS); LIDAR flies `moved` alone")
  ap.add_argument("--score", metavar="DIR", help="score DIR's flights against the truth")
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
  jobs = [(a, k, str(out), args.legs, v) for k in args.k for a in args.arm
          for v in (args.variant if a != "lidar" else ["moved"])]
  if args.jobs <= 1:
    for j in jobs:
      _job(j)
    return
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
    for _ in pool.imap_unordered(_job, jobs):
      pass


if __name__ == "__main__":
  main()
