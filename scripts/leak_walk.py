"""Does the other robot's body, laid into a camera robot's map, cost a later
walk? (#837 lane B, B51; B50's "Before a deploy", item 5.)

Two robots of the served pair (`stack_routes.build`, as `pair_scenes.py`
builds them) at a place the pair set's development scenes use (`PLACES`: the
hall's door to the living room, the hall, the bedroom's door, beside the
house's station; `wall_back`, its back to a wall, whose cells a rule that
forgets a found robot's ground may reach). Robot 2 stands at the place; robot 1 walks toward it and
stops short, looking at it (`LOOK_S`; `VIEWS`: near, at the depth camera's
range, or robot 2 knocked over first); robot 1 walks away, back the way it
came, so it faces away; only then robot 2 walks off out of the way; and once
robot 2 has gone, robot 1 walks THROUGH the place to a goal beyond it (at
the station: charges there). So whatever robot 1's map laid of robot 2's
body is still there when the last walk is planned, unless something cleared
it, and nothing looked at the place empty before that plan.

The trace (`NAME.ARM.DRIFT.K.trace.jsonl.gz`) is the pair instrument's
(`pair_scenes.PairRecorder`: samples, touches, falls, front stops, `leak`
rows) plus, judge-side: the leak cells robot 1 laid inside robot 2's true
body (`LeakRecorder`, as the pair instrument counts them), how many of
them its map still holds as wall when the last walk is planned (`mark`
`plan`) and when its body first comes within `REACH_M` of the place
(`mark` `reached`), the walls its map holds within `PLACE_M` of the place
then, and the last walk's first plan (`plan`: its waypoints, how near it
passes the place, its length). The end row has every phase's result and
the last walk's seconds and metres. Real walls near the place (`SCEN_M`)
are watched in robot 1's map: solid, lost, laid again, crossed by a plan.
⚠ The fallen view's leak count takes in a door's jambs (the judge's 0.75 m
round a lying robot), so it stays out of any bar.

Arms: `cameras` and `lidar` as `stack_routes`; `cameras+oracle` is the
cameras with NOTHING OF THE OTHER ROBOT LAID IN THE MAP: the points of each
robot's frame that the simulator says met the other robot's geoms are left
out of its map's fold (`HumanoidMission._fold_map`) -- the truth steering,
so a REFERENCE only, never a stack (its planner's layer and its drive are
the cameras' own). The camera arms wear the camera head, the LIDAR arm the
LIDAR's (`--head` overrides).

    MUJOCO_GL=osmesa uv run python scripts/leak_walk.py --place door_hall --view far --arm cameras --drift 0 --k 0 --out DIR
    ... --place all --arm cameras cameras+oracle lidar --drift 0 d --k 0 1 2 --jobs 30 --out DIR
    uv run python scripts/leak_walk.py --score DIR
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pair_scenes as ps  # noqa: E402
import stack_routes as sr  # noqa: E402

#: THE PLACES, in the first house (the pair set's development half), every
#: point the truth's (x, y[, deg]): `p` where robot 2 stands (and faces);
#: robot 1 starts at `a`, walks to `w` short of `p`, then away to `v`; robot 2
#: then walks to `q`, out of the way; then robot 1 walks to `g` through `p`
#: (`charge`: charges at the station beside `p` instead).
PLACES = {
  "door_hall": dict(p=(-2.0, -0.5, 0.0), a=(1.5, -0.5, 180.0), w=(-0.2, -0.5), v=(2.0, -0.4), q=(-3.5, 3.0),
                    g=(-3.5, -2.0), what="robot 2 in the hall's door to the living room; robot 1 comes from the "
                    "living room, goes back, and walks through the door into the hall"),
  "hall": dict(p=(-3.75, 1.0, 90.0), a=(-3.75, 4.5, -90.0), w=(-3.75, 2.8), v=(-3.6, 5.0), q=(0.0, -0.5),
               g=(-3.75, -2.3), what="robot 2 in the middle of the hall; robot 1 comes down the hall, goes back, "
               "and walks the hall's length past where it stood"),
  "door_bedroom": dict(p=(1.5, 2.5, -90.0), a=(1.5, -1.0, 90.0), w=(1.5, 0.7), v=(1.5, -1.1), q=(3.5, 4.5),
                       g=(0.8, 4.3), what="robot 2 in the bedroom's door; robot 1 comes from the living room, goes "
                       "back, and walks through the door into the bedroom"),
  "wall_back": dict(p=(-1.78, 1.8, 0.0), a=(1.5, 1.8, 180.0), w=(0.02, 1.8), v=(1.8, 1.8), q=(-3.5, 3.0),
                    g=(-3.5, 1.8), what="robot 2 with its back to the living room's west wall (its middle 0.20 m "
                    "off the wall's face, inside `peers.FOUND_CLEAR_M`); robot 1 comes, goes back, and walks to the "
                    "hall behind that wall, by the door 2.3 m along it"),
  "station_house": dict(p=None, a=(0.3, -0.9, 0.0), w=(2.3, -1.0), v=(0.0, 0.5), q=(3.5, 4.5), g=None, charge=True,
                        what="robot 2 stands 0.7 m beside the house station's seat; robot 1 comes, goes back, and "
                        "charges there once robot 2 has gone"),
}
#: How robot 1 sees robot 2 (`--view`): `near` stops at `w` (1.8 m short; the camera finds it there);
#: `far` stops `FAR_M` short of it on the way from `a`, at the depth camera's range, where a body shows
#: its legs alone; `fallen`, robot 2 knocked over at the place as the scene begins (`pair_scenes._knock`),
#: gets up by itself, and robot 1 stops at `w`.
VIEWS = ("near", "far", "fallen")
FAR_M = 2.9
#: Robot 2 beside the station's seat, m along its wall (`pair_scenes._beside`, the pair set's spot).
BESIDE_M = 0.7
#: Robot 1 looks at robot 2 this long where it stopped short.
LOOK_S = 2.0
#: Each walk's patience, s; robot 1 waits at most this for robot 2 to go; the charge's bound.
WALK_S, WAIT_S, CHARGE_S = 60.0, 90.0, 240.0
#: The last walk's patience, s.
LAST_S = 120.0
#: Robot 1 has come to the place when its footprint is this near robot 2's spot, by the truth.
REACH_M = 0.5
#: The walls its map holds this near the place (as its sensors put it) are read at each mark.
PLACE_M = 0.35
#: A plan goes THROUGH the place when one of its legs passes this near it.
THROUGH_M = 0.35
#: Real walls are watched this near the place: the cells of robot 1's map whose column holds scenery by the
#: truth (`PairRecorder.walled`), solid, LOST (solid once, not now: a rule forgot or a ray cleared it) and
#: whether a plan crosses one (`scen` rows, each mark, the plan's `throughLost` / `throughScen`).
SCEN_M = 0.6
ARMS = ("cameras", "cameras+oracle", "lidar")


def head_of(arm: str, head: str | None) -> str:
  return head or ("lidar" if arm == "lidar" else "cameras")


def noise_of(place: str, view: str, k: int) -> str:
  """The flight's noise key: the place, the view and the draw, never the arm nor the drift."""
  return f"leak/{place}/{view}/{k}"


def oracle(life, other) -> None:
  """`cameras+oracle`: the points of `life`'s frames that met `other`'s geoms
  (the simulator's split, judge-side) are left out of its map's fold -- a
  reference, never a stack: the frame is searched, laid in the planner's
  layer and read by the drive as the cameras' own."""
  from pluggybot.perception.lidar import robot_geoms
  mi = life.body.mission
  theirs = np.array(sorted(robot_geoms(life.model, other.root)))
  found, fold = mi._found_peers, mi._fold_map
  held = {"t": None, "own": None}

  def found_peers(frame, t, quiet=False):
    out = found(frame, t, quiet)
    if quiet or not len(frame.points):
      return out
    cam = mi.head.cam if mi.head is not None else mi.depth
    valid = np.flatnonzero(~np.isnan(frame.z.ravel()))
    if len(valid) != len(frame.points):
      held["t"] = None
      return out
    own = np.isin(np.asarray(cam._geomid).ravel()[valid], theirs)
    if out is not frame:
      a, b = frame.points.tolist(), out.points.tolist()
      keep, j = np.zeros(len(a), bool), 0
      for i, row in enumerate(a):
        if j < len(b) and row == b[j]:
          keep[i], j = True, j + 1
      own = own[keep]
    held["t"], held["own"] = float(t), own
    return out

  def fold_map(points):
    if held["t"] is not None and abs(held["t"] - float(mi._frame_t)) < 1e-9 and len(held["own"]) == len(points):
      points = points[~held["own"]]
    return fold(points)

  mi._found_peers, mi._fold_map = found_peers, fold_map


class LeakRecorder(ps.PairRecorder):
  """The pair instrument's recorder, and the cells of robot 1's leak kept
  (flat index -> when laid) so a mark can ask how many its map still holds."""

  def __init__(self, lives, trace, spot):
    super().__init__(lives, trace)
    self.spot = spot
    self.kept: dict = {}
    self.kept_grid = None
    self.phase = 1
    self.reached = None
    self.scen_grid, self.scen, self.ever, self.scen_last = None, None, None, None

  def _scen(self):
    """Robot 1's cells within `SCEN_M` of the place, as its sensors put it, whose column holds scenery."""
    life = self.lives[0]
    g = life.body.mission.grid
    if self.scen_grid is not g.grid:
      cx, cy = g.world_to_cell(*life.body.as_seen(*self.spot))
      r = int(math.ceil(SCEN_M / g.resolution)) + 1
      rows, cols = g.grid.shape
      cells = [y * cols + x for y in range(max(0, cy - r), min(rows, cy + r + 1))
               for x in range(max(0, cx - r), min(cols, cx + r + 1))
               if math.hypot(x - cx, y - cy) * g.resolution <= SCEN_M
               and self.walled(*life.body.from_seen(*g.cell_to_world(x, y)), g.resolution / 2)]
      self.scen_grid, self.scen = g.grid, np.array(cells, dtype=np.int64)
      self.ever = np.zeros(len(cells), bool)
    return g

  def scen_now(self) -> tuple[int, int, np.ndarray]:
    """(solid, lost, the lost cells' flat indices) of the real walls near the place."""
    from pluggybot.mapping.frontier import OCC_THRESH
    g = self._scen()
    solid = g.grid.flat[self.scen] > OCC_THRESH
    self.ever |= solid
    lost = self.ever & ~solid
    return int(solid.sum()), int(lost.sum()), self.scen[lost]

  def plan_crossing(self, plan) -> tuple[int, int]:
    """How many cells a plan (believed points) crosses among the real walls near the place: lost ones, any."""
    g = self._scen()
    _, _, lost = self.scen_now()
    cols = g.grid.shape[1]
    cells = set()
    for (x0, y0), (x1, y1) in zip(plan[:-1], plan[1:]):
      n = max(1, int(math.dist((x0, y0), (x1, y1)) / (g.resolution / 2)))
      for i in range(n + 1):
        cx, cy = g.world_to_cell(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n)
        cells.add(cy * cols + cx)
    return len(cells & set(lost.tolist())), len(cells & set(self.scen.tolist()))

  def peer_state(self) -> dict:
    mi = self.lives[0].body.mission
    tracks = getattr(mi, "peer_tracks", None)
    return {"forgot": getattr(mi, "peer_forgot", None),
            "taught": None if tracks is None else any(tr.at is not None for tr in tracks.values())}

  def leak(self) -> None:
    """`PairRecorder.leak`, and robot 1's cells kept (flat index -> when laid)."""
    from pluggybot.mapping.frontier import OCC_THRESH
    for i, life in enumerate(self.lives):
      other, mi = self.lives[1 - i], life.body.mission
      n = int(getattr(mi, "peer_ambiguities", 0))
      if n > self.ambig_seen[i]:
        self.trace.write(e="ambig", t=self.now(), i=i, n=n - self.ambig_seen[i])
        self.ambig_seen[i] = n
      g = mi.grid
      if i == 0 and self.kept_grid is not g.grid:
        self.kept, self.kept_grid = {}, g.grid
      cx, cy = g.world_to_cell(*life.body.as_seen(*other.body.footprint_centre()))
      r = int(math.ceil(self.LEAK_BOX_M / g.resolution))
      rows, cols = g.grid.shape
      y0, y1, x0, x1 = max(0, cy - r), min(rows, cy + r + 1), max(0, cx - r), min(cols, cx + r + 1)
      if y0 >= y1 or x0 >= x1:
        self.leak_prev[i] = None
        continue
      solid = g.grid[y0:y1, x0:x1] > OCC_THRESH
      prev, self.leak_prev[i] = self.leak_prev[i], (y0, x0, solid, g.grid)
      if prev is None:
        continue
      py0, px0, pm, was_grid = prev
      if was_grid is not g.grid:
        pm = np.zeros_like(pm)
      was = solid.copy()
      oy0, oy1 = max(y0, py0), min(y1, py0 + pm.shape[0])
      ox0, ox1 = max(x0, px0), min(x1, px0 + pm.shape[1])
      if oy0 < oy1 and ox0 < ox1:
        was[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = pm[oy0 - py0:oy1 - py0, ox0 - px0:ox1 - px0]
      yy, xx = np.mgrid[y0:y1, x0:x1]
      reach = self.LEAK_DOWN_M if other.down() else self.LEAK_R_M
      fresh = solid & ~was & (np.hypot(xx - cx, yy - cy) * g.resolution <= reach)
      new = int(fresh.sum())
      if new:
        ys, xs = np.nonzero(fresh)
        walls = sum(self.walled(*life.body.from_seen(*g.cell_to_world(int(x + x0), int(y + y0))),
                                g.resolution / 2) for y, x in zip(ys, xs))
        self.trace.write(e="leak", t=self.now(), i=i, n=new, w=int(walls))
        if i == 0:
          for y, x in zip(ys, xs):
            self.kept[int((y + y0) * cols + x + x0)] = self.now()

  def held(self) -> int:
    from pluggybot.mapping.frontier import OCC_THRESH
    g = self.lives[0].body.mission.grid
    if self.kept_grid is not g.grid:
      return 0
    return int(sum(1 for fl in self.kept if g.grid.flat[fl] > OCC_THRESH))

  def walls_at_place(self) -> int:
    from pluggybot.mapping.frontier import OCC_THRESH
    life = self.lives[0]
    g = life.body.mission.grid
    cx, cy = g.world_to_cell(*life.body.as_seen(*self.spot))
    r = int(math.ceil(PLACE_M / g.resolution)) + 1
    rows, cols = g.grid.shape
    y0, y1, x0, x1 = max(0, cy - r), min(rows, cy + r + 1), max(0, cx - r), min(cols, cx + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = np.hypot(xx - cx, yy - cy) * g.resolution <= PLACE_M
    return int(((g.grid[y0:y1, x0:x1] > OCC_THRESH) & near).sum())

  def mark(self, what: str) -> None:
    solid, lost, _ = self.scen_now()
    self.trace.write(e="mark", t=self.now(), what=what, held=self.held(), laid=len(self.kept),
                     walls=self.walls_at_place(), scenSolid=solid, scenLost=lost, **self.peer_state())

  def sample(self) -> None:
    super().sample()
    now = self.scen_now()[:2]
    if now != self.scen_last:
      self.scen_last = now
      self.trace.write(e="scen", t=self.now(), solid=now[0], lost=now[1])
    if self.phase == 3 and self.reached is None:
      fx, fy = self.lives[0].body.footprint_centre()
      if math.hypot(fx - self.spot[0], fy - self.spot[1]) <= REACH_M:
        self.reached = self.now()
        self.mark("reached")


def _through(plan, spot) -> float | None:
  """The least distance from `spot` to a plan's legs (believed frame)."""
  if not plan:
    return None
  best = math.inf
  for (x0, y0), (x1, y1) in zip(plan[:-1], plan[1:]):
    dx, dy = x1 - x0, y1 - y0
    u = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((spot[0] - x0) * dx + (spot[1] - y0) * dy) / (dx * dx + dy * dy)))
    best = min(best, math.hypot(x0 + u * dx - spot[0], y0 + u * dy - spot[1]))
  if len(plan) == 1:
    best = math.hypot(plan[0][0] - spot[0], plan[0][1] - spot[1])
  return best


def trace_path(out: pathlib.Path, place: str, view: str, arm: str, dr: str, k: int) -> pathlib.Path:
  return out / f"{place}.{view}.{arm.replace('+', '_')}.{dr}.{k}.trace.jsonl.gz"


def fly(place: str, arm: str, k: int, out: pathlib.Path, dr: str = "0", head: str | None = None,
        view: str = "near") -> pathlib.Path:
  """One flight, one trace (the module's doc)."""
  from pluggybot import tick
  pl = PLACES[place]
  out = pathlib.Path(out)
  hd = head_of(arm, head)
  base_arm = arm.replace("+oracle", "")
  noise = noise_of(place, view, k)
  path = trace_path(out, place, view, arm, dr, k)
  off = ps.DRIFTS[dr]
  trace = sr.Trace(path)
  wall0 = time.time()
  res: dict = {}
  try:
    lives = sr.build(base_arm, noise, hd)
    a, b = lives
    a_at = pl["a"]
    if pl.get("charge"):
      b.body.start_at(*a_at[:2], math.radians(a_at[2]))
      sx, sy = ps._beside(b, BESIDE_M)
      p = (round(sx, 3), round(sy, 3), 180.0)
    else:
      p = pl["p"]
    spot = (p[0], p[1])
    w = pl["w"]
    if view == "far":
      dx, dy = a_at[0] - p[0], a_at[1] - p[1]
      n = math.hypot(dx, dy)
      w = (round(p[0] + FAR_M * dx / n, 3), round(p[1] + FAR_M * dy / n, 3))
    trace.write(head={"place": place, "view": view, "arm": arm, "k": k, "noise": noise, "commit": sr.commit(), "world": sr.WORLD,
                      "drift": dr, "driftM": off, "head": hd, "a": a_at, "p": p, "w": w, "v": pl["v"],
                      "q": pl["q"], "g": pl["g"], "charge": bool(pl.get("charge")), "standS": ps.STAND_S,
                      "lookS": LOOK_S, "reachM": REACH_M, "placeM": PLACE_M, "throughM": THROUGH_M,
                      "samples": ["t", "apart"] + [f"{w}{c}" for w in "ab" for c in
                                                   ("tx", "ty", "tth", "bx", "by", "bth", "falls", "charging")]})
    for life, at in ((a, a_at), (b, p)):
      life.body.start_at(at[0], at[1], math.radians(at[2]))
    for life, at in ((a, a_at), (b, p)):
      life.begin((at[0], at[1], math.radians(at[2])), max_sim_time=ps.STAND_S + 3 * WALK_S + WAIT_S + CHARGE_S
                 + LAST_S + 120.0).close()
    if arm.endswith("+oracle"):
      oracle(a, b)
      oracle(b, a)
    tick.run_many([(a.body.stepper, a.body.hold_routine(ps.STAND_S)),
                   (b.body.stepper, b.body.hold_routine(ps.STAND_S))], name=f"stand:{place}")
    if any(off):
      ps.drift(b, *off)
    rec = LeakRecorder(lives, trace, spot)
    a.body.step_hooks.append(rec)
    if view == "fallen":
      ps._knock(b)
      res["knockT"] = rec.now()
    ps.watch_reads(lives, rec)
    plans: list = []
    mi = a.body.mission
    plan_to = mi._plan_to

    def recorded_plan(wx, wy):
      got = plan_to(wx, wy)
      if rec.phase == 3 and len(plans) < 1:
        sx, sy = a.body.as_seen(*spot)
        legs = [] if got is None else [(round(x, 3), round(y, 3)) for x, y in got]
        here = a.body.pose
        plan = [(round(here[0], 3), round(here[1], 3))] + legs
        length = sum(math.dist(u, v) for u, v in zip(plan[:-1], plan[1:]))
        thr = _through(plan, (sx, sy))
        lost, scen = rec.plan_crossing(plan)
        plans.append({"t": rec.now(), "none": got is None, "n": len(legs), "lengthM": round(length, 2),
                      "nearM": None if thr is None else round(thr, 3), "throughLost": lost, "throughScen": scen})
        trace.write(e="plan", t=rec.now(), none=got is None, n=len(legs), lengthM=round(length, 2),
                    nearM=None if thr is None else round(thr, 3), throughLost=lost, throughScen=scen, legs=legs[:60])
      return got
    mi._plan_to = recorded_plan
    flags: dict = {}

    def walk(life, goal, key, timeout):
      t0 = float(life.data.time)
      ok = yield from life.body.go_to_routine(*goal, timeout=timeout)
      tx, ty, _ = life.body.true_pose()
      res[key] = {"result": ok if isinstance(ok, (bool, str, type(None))) else str(ok),
                  "t": round(float(life.data.time) - rec.t0, 2), "walkS": round(float(life.data.time) - t0, 2),
                  "endM": round(math.hypot(tx - goal[0], ty - goal[1]), 3)}
      return ok

    def hold_until(life, cond, bound):
      t0 = float(life.data.time)
      while not cond() and float(life.data.time) - t0 < bound:
        yield from life.body.hold_routine(0.2)

    def r1():
      yield from walk(a, w, "a1", WALK_S)
      yield from a.body.hold_routine(LOOK_S)
      rec.mark("looked")
      yield from walk(a, pl["v"], "a2", WALK_S)
      rec.mark("away")
      flags["away"] = True
      yield from hold_until(a, lambda: flags.get("gone"), WAIT_S)
      rec.phase = 3
      rec.mark("plan")
      t0 = float(a.data.time)
      if pl.get("charge"):
        r = yield from a.go_charge_routine()
        res["a3"] = {"result": str(r), "t": round(float(a.data.time) - rec.t0, 2),
                     "walkS": round(float(a.data.time) - t0, 2), "docked": bool(a.body.charging()),
                     "words": a.charge_failure}
      else:
        yield from walk(a, pl["g"], "a3", LAST_S)
      rec.mark("end")

    def r2():
      yield from hold_until(b, lambda: flags.get("away") or flags.get("a_done"), WALK_S * 2 + LOOK_S + 30.0)
      yield from walk(b, (pl["q"][0] + off[0], pl["q"][1] + off[1]), "b", WALK_S)
      flags["gone"] = True
      while True:
        yield from b.body.hold_routine(0.5)

    def a_run():
      try:
        return (yield from r1())
      finally:
        flags["a_done"] = True
    w0 = time.time()
    ra, rb = tick.run_many([(a.body.stepper, a_run()), (b.body.stepper, sr._until(r2(), lambda: flags.get("a_done")))],
                           name=f"leak:{place}", waits=[lambda: a.body.hold_routine(1.0),
                                                        lambda: b.body.hold_routine(1.0)])
    rec.sample()
    end = {**res, "aRun": str(ra), "bRun": str(rb), "simS": round(float(a.data.time) - rec.t0, 3),
           "wallS": round(time.time() - w0, 2), "buildS": round(w0 - wall0, 2), "plans": plans,
           "reached": rec.reached, "laid": len(rec.kept), "spot": list(spot), **rec.peer_state(),
           "charging": [bool(a.body.charging()), bool(b.body.charging())],
           "words": {"a": a.body.gave_up(a.body.last_drive) if a.body.last_drive and a.body.last_drive.get("why")
                     else ""}}
    trace.write(end=end)
  except Exception as e:                          # a flight's crash is its end
    import traceback
    trace.write(end={"crashed": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
  finally:
    trace.close()
  return path


def read_trace(path: pathlib.Path):
  return ps.read_trace(path)


def score_trace(path: pathlib.Path) -> dict:
  head, samples, events, end = read_trace(path)
  row = {"place": head["place"], "view": head.get("view", "near"), "arm": head["arm"], "drift": head["drift"],
         "k": head["k"]}
  if end is None or "crashed" in end:
    row["crashed"] = None if end is None else end.get("crashed")
    return row
  marks = {e["what"]: e for e in events if e["e"] == "mark"}
  a3 = end.get("a3") or {}
  row.update(laid=end.get("laid"), heldPlan=(marks.get("plan") or {}).get("held"),
             wallsPlan=(marks.get("plan") or {}).get("walls"), heldReached=(marks.get("reached") or {}).get("held"),
             wallsReached=(marks.get("reached") or {}).get("walls"), reachedT=end.get("reached"),
             leakCells=[sum(e["n"] for e in events if e["e"] == "leak" and e["i"] == i) for i in (0, 1)],
             result=a3.get("result"), walkS=a3.get("walkS"), endM=a3.get("endM"), docked=a3.get("docked"),
             a1=(end.get("a1") or {}).get("result"), a2=(end.get("a2") or {}).get("result"),
             b=(end.get("b") or {}).get("result"))
  pl = end.get("plans") or []
  row["planNone"] = pl[0]["none"] if pl else None
  row["planNearM"] = pl[0]["nearM"] if pl else None
  row["planLengthM"] = pl[0]["lengthM"] if pl else None
  row["through"] = None if not pl or pl[0]["nearM"] is None else pl[0]["nearM"] <= THROUGH_M
  row["throughLost"] = pl[0].get("throughLost") if pl else None
  row["throughScen"] = pl[0].get("throughScen") if pl else None
  mp_, mr = marks.get("plan") or {}, marks.get("reached") or {}
  row.update(scenSolidPlan=mp_.get("scenSolid"), scenLostPlan=mp_.get("scenLost"), scenLostReached=mr.get("scenLost"),
             taughtPlan=mp_.get("taught"), forgotPlan=mp_.get("forgot"), forgot=end.get("forgot"))
  # ...when real walls near the place were first lost, and when none was lost again after that
  sc = [e for e in events if e["e"] == "scen"]
  lostT = next((e["t"] for e in sc if e["lost"] > 0), None)
  row["scenLostT"] = lostT
  row["scenBackT"] = None if lostT is None else next((e["t"] for e in sc if e["t"] > lostT and e["lost"] == 0), None)
  row["scenLostMax"] = max((e["lost"] for e in sc), default=0)
  touches, last = 0, -1e9
  for e in events:
    if e["e"] == "touch":
      if e["t"] - last >= ps.TOUCH_GAP_S:
        touches += 1
      last = e["t"]
  row["touches"] = touches
  falls = [sum(1 for e in events if e["e"] == "fall" and e["i"] == i) for i in (0, 1)]
  knocked = 1 if row["view"] == "fallen" else 0  # the knock is a fall of robot 2's, counted apart
  row["falls"] = [falls[0], max(0, falls[1] - knocked)]
  # ...robot 1's true path over the last walk: from the plan mark to its end, off the samples
  t_plan = (marks.get("plan") or {}).get("t")
  if t_plan is not None and samples:
    pts = [(s[2], s[3]) for s in samples if s[0] >= t_plan]
    row["pathM"] = round(sum(math.dist(u, v) for u, v in zip(pts[:-1], pts[1:])), 2)
  if head.get("charge"):
    row["ok"] = bool(a3.get("docked"))
  else:
    row["ok"] = a3.get("endM") is not None and a3["endM"] <= ps.TOL_M
  return row


def _job(args):
  return str(fly(*args))


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--place", nargs="+", default=["all"])
  ap.add_argument("--arm", nargs="+", default=["cameras"], choices=ARMS)
  ap.add_argument("--drift", nargs="+", default=["0"], choices=list(ps.DRIFTS))
  ap.add_argument("--k", nargs="+", type=int, default=[0])
  ap.add_argument("--view", nargs="+", default=["near"], choices=VIEWS)
  ap.add_argument("--head", default=None, choices=("lidar", "cameras"))
  ap.add_argument("--jobs", type=int, default=1)
  ap.add_argument("--out", default="leak_walk_out")
  ap.add_argument("--score", default=None)
  args = ap.parse_args()
  if args.score:
    rows = [score_trace(p) for p in sorted(pathlib.Path(args.score).glob("*.trace.jsonl.gz"))]
    for r in rows:
      print(json.dumps(r))
    return
  places = list(PLACES) if args.place == ["all"] else args.place
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  jobs = [(p, arm, k, str(out), dr, args.head, view) for p in places for view in args.view for arm in args.arm
          for dr in args.drift for k in args.k]
  if args.jobs <= 1:
    for j in jobs:
      print(_job(j), flush=True)
    return
  from pluggybot.batch import watched
  watched()
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
    for p in pool.imap_unordered(_job, jobs):
      print(p, flush=True)


if __name__ == "__main__":
  main()
