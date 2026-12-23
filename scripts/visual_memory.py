"""#817 stage 1: navigation from remembered views, scored offline on the site's
eye page's pictures (docs/SimNotes.md, "Remembered views, scored").

Each robot's first walks through the served house are a memory, a view
every `NODE_M` walked (`MEMORIES`); the queries are the other walks of the
same house, the other robot's and the robot's own later trip, a view every
`QUERY_M` walked, each with the frames a navigation model reads before it
(`CONTEXT` of them at `FRAME_HZ`). Every pose is a TRUE pose from #816
round 2's dense flight logs (`humanoid_drift_spike.py --dense`), and every
camera is drawn as if the robot stood there, as #816 drew its frames.

The steps, in order (DIR is `--out`):
  --views --dense A.npz,B.npz  the memories, queries and frames, and the eye's
                               requests (views_nav.json, views_wide.json)
  --truth                      right views, goals, target; the true ways
  --fair --eye EYE             each picture's things, each query's fairness
  --score PRED                 the models' predictions (PRED/MODEL.npz)
  --reference --dense ...      today's matcher and planner at the queries
  --robot-set, --moved-set, --lens-sets   the smaller sets, then their
  --check-set, --reference-set            pictures and the matcher on them
  --compare PRED --against PRED  a set beside the headline, query by query
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

#: Each memory: a flight's phases, in the order it walked them, and the
#: walks its queries come from (the other walks of the same house, at other
#: moments): the plan's two, one each robot's.
ALL = ("explore", "out1", "back1", "out2", "back2")
MEMORIES = {"A": (("luca", ("explore", "out1", "back1")), (("luca", ("out2", "back2")), ("rowan", ALL))),
            "B": (("rowan", ("explore", "out1", "back1")), (("rowan", ("out2", "back2")), ("luca", ALL)))}
#: A remembered view every NODE_M walked, and a query every QUERY_M, m.
NODE_M, QUERY_M = 0.5, 0.5
#: The frames a model reads before a query: CONTEXT of them, FRAME_HZ apart
#: (ViNT's and GNM's five; NoMaD reads the last three), as their training
#: data were sampled (visualnav-transformer's process_bags.py, 4 Hz).
FRAME_HZ, CONTEXT = 4.0, 5
#: The Raspberry Pi Camera 3 Wide's vertical field, deg (102 x 67 on its
#: 16:9 sensor; the navigation camera's standard lens is 66 x 41).
WIDE_FOVY = 67.0
#: A pose this near a doorway's middle is passing through it, m.
DOORWAY_M = 0.5
#: The types of place a score is tabled by, from the house's zones; any
#: zone not named is outdoors.
PLACE_TYPES = {"room": {"living", "bedroom", "kitchen", "workshop", "room_west", "room_east"},
               "hall": {"hall"}, "building 2": {"lobby", "store", "study_room", "lab"}}

# ---- the truth (the plan, posted before any model ran) -------------------

#: A right remembered view stands within RIGHT_M of the query and faces
#: within RIGHT_DEG of it.
RIGHT_M, RIGHT_DEG = 1.0, 45.0
#: Near where the robot is: WINDOW views each side of the right one nearest
#: the query (ViNT's deployment searches 4 each side).
WINDOW = 4
#: Distance: the GOALS views from the right one nearest the query on, along
#: the memory's walk (0 to 4 m at NODE_M); a query keeps MIN_GOALS fair ones.
GOALS, MIN_GOALS = 9, 5
#: Direction: the target is TARGET_AHEAD views on (1 m), the truth's way to
#: it is read LOOK_M out along the shortest way pulled taut, and a step is
#: right within STEP_DEG of it. A target nearer than LOOK_M along the way
#: has none: where a walk turned on the spot, 1 m along it ended 0.14 m from
#: the robot, and a way to it pointed anywhere.
TARGET_AHEAD, LOOK_M, STEP_DEG = 2, 0.5, 30.0
#: The floor's grid: CELL_M cells, in the way where anything stands higher
#: than BLOCK_Z_M (a curb is walked over, a couch is not), widened by the
#: robot's half-width (0.54 m across the shoulders), and searched SNAP_M at
#: most for a free cell where a pose stands in the widening.
CELL_M, BLOCK_Z_M, HALF_WIDTH_M, SNAP_M = 0.05, 0.25, 0.27, 0.4
#: The true way's heading is read only from a pose within SNAP_HEADING_M of
#: its free cell's middle (a cell's own rounding is 3.5 cm at most, 5.5 deg
#: of heading at LOOK_M): from a pose snapped out of the widening, a look
#: LOOK_M on points elsewhere than from where the robot stood.
SNAP_HEADING_M = 0.05
#: The grid covers every pose drawn and MARGIN_M round them, m; the cast
#: starts CAST_Z_M up, over every wall (MuJoCo's house has no ceilings).
MARGIN_M, CAST_Z_M = 3.0, 3.0
#: A thing a person could know the place by: these kinds of the eye's labels
#: (`depth_path.kind_of`). Walls, floors, fences, the sky and robots look
#: the same everywhere; a framed picture tells one wall from another.
THING_KINDS = frozenset({"furniture", "frame", "door", "step", "station", "tag", "sign", "prop", "plant"})
#: A thing counts in a picture on THING_FRAC of its pixels or more.
THING_FRAC = 0.01


def wrap_deg(a: float) -> float:
  return (a + 180.0) % 360.0 - 180.0


def right_views(memory_poses: np.ndarray, pose) -> np.ndarray:
  """Which remembered views are right ones for a query at `pose`."""
  x, y, th = pose
  d = np.hypot(memory_poses[:, 0] - x, memory_poses[:, 1] - y)
  dh = np.degrees(np.abs((memory_poses[:, 2] - th + math.pi) % (2 * math.pi) - math.pi))
  return (d <= RIGHT_M) & (dh <= RIGHT_DEG)


def targets_of(memory_poses: np.ndarray, pose) -> dict | None:
  """A query's right views, the nearest of them (`n`), the window round it,
  the goals from it on and the target -- or None with no right view."""
  right = right_views(memory_poses, pose)
  if not right.any():
    return None
  d = np.hypot(memory_poses[:, 0] - pose[0], memory_poses[:, 1] - pose[1])
  n = int(np.argmin(np.where(right, d, np.inf)))
  last = len(memory_poses) - 1
  goals = list(range(n, min(n + GOALS, last + 1)))
  target = n + TARGET_AHEAD if n + TARGET_AHEAD <= last else None
  return {"right": [int(i) for i in np.where(right)[0]], "n": n,
          "window": [max(0, n - WINDOW), min(last, n + WINDOW)], "goals": goals, "target": target}


def floor_grid(m, d, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
  """What stands on the floor over [x0, x1] x [y0, y1]: each cell's top
  surface, m, by one ray straight down from `CAST_Z_M` (the robot away), and
  the cells in the way (`BLOCK_Z_M`) widened by `HALF_WIDTH_M`. Arrays
  index [iy, ix]; cell (0, 0)'s middle is (x0, y0)."""
  import mujoco
  from scipy import ndimage
  nx, ny = int(round((x1 - x0) / CELL_M)) + 1, int(round((y1 - y0) / CELL_M)) + 1
  xs, ys = x0 + CELL_M * np.arange(nx), y0 + CELL_M * np.arange(ny)
  gx, gy = np.meshgrid(xs, ys)
  # one ray a cell (`mj_multiRay` casts from a single point)
  down, groups, geomid = np.array([0.0, 0.0, -1.0]), np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), np.zeros(1, np.int32)
  dist = np.array([mujoco.mj_ray(m, d, np.array([px, py, CAST_Z_M]), down, groups, 1, -1, geomid)
                   for px, py in zip(gx.ravel(), gy.ravel())])
  top = np.where(dist >= 0, CAST_Z_M - dist, 0.0).reshape(ny, nx)
  r = int(math.ceil(HALF_WIDTH_M / CELL_M))
  yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
  disk = (xx * xx + yy * yy) * CELL_M * CELL_M <= HALF_WIDTH_M * HALF_WIDTH_M
  blocked = ndimage.binary_dilation(top > BLOCK_Z_M, structure=disk)
  return top, blocked


class Ways:
  """The shortest ways over the floor's free cells (8-connected), from one
  pose at a time: their lengths to any cell, and the way itself."""

  def __init__(self, blocked: np.ndarray, x0: float, y0: float):
    from scipy import sparse
    self.blocked, self.x0, self.y0 = blocked, x0, y0
    ny, nx = blocked.shape
    free = ~blocked
    ids = np.arange(nx * ny).reshape(ny, nx)
    rows, cols, wts = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
      # each free cell and its neighbour (dx, dy) on, where both are free
      a = free[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
      b = free[max(0, dy):ny + min(0, dy), max(0, dx):nx + min(0, dx)]
      ia = ids[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
      ib = ids[max(0, dy):ny + min(0, dy), max(0, dx):nx + min(0, dx)]
      ok = a & b
      rows.append(ia[ok])
      cols.append(ib[ok])
      wts.append(np.full(int(ok.sum()), CELL_M * math.hypot(dx, dy)))
    r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
    self.graph = sparse.csr_matrix((np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                   shape=(nx * ny, nx * ny))
    self.shape = (ny, nx)

  def cell(self, x: float, y: float) -> int | None:
    """The free cell at (x, y), or the nearest within `SNAP_M` (a pose the
    robot stood at, inside the widening), as a flat index; None if none."""
    ny, nx = self.shape
    ix, iy = int(round((x - self.x0) / CELL_M)), int(round((y - self.y0) / CELL_M))
    r = int(math.ceil(SNAP_M / CELL_M))
    best = None
    for jy in range(max(0, iy - r), min(ny, iy + r + 1)):
      for jx in range(max(0, ix - r), min(nx, ix + r + 1)):
        if self.blocked[jy, jx]:
          continue
        dd = (jx - ix) ** 2 + (jy - iy) ** 2
        if dd * CELL_M * CELL_M <= SNAP_M * SNAP_M and (best is None or dd < best[0]):
          best = (dd, jy * nx + jx)
    return None if best is None else best[1]

  def xy(self, i: int) -> tuple[float, float]:
    ny, nx = self.shape
    return self.x0 + CELL_M * (i % nx), self.y0 + CELL_M * (i // nx)

  def from_(self, x: float, y: float, limit_m: float = 15.0):
    """Lengths of the shortest ways from (x, y) to every cell (inf where
    none within `limit_m`), and the predecessor of each on its way."""
    from scipy.sparse import csgraph
    src = self.cell(x, y)
    if src is None:
      return None, None, None
    dist, pred = csgraph.dijkstra(self.graph, indices=src, return_predecessors=True, limit=limit_m)
    return src, dist, pred

  def way(self, src: int, pred: np.ndarray, dst: int) -> list[int]:
    """The cells from `src` to `dst` along the shortest way, both ends in."""
    out = [dst]
    while out[-1] != src:
      p = int(pred[out[-1]])
      if p < 0:
        return []
      out.append(p)
    return out[::-1]

  def clear(self, a, b) -> bool:
    """Whether the straight line from `a` to `b` crosses free cells only."""
    n = int(math.ceil(math.dist(a, b) / (CELL_M / 4))) + 2
    ix = np.round((np.linspace(a[0], b[0], n) - self.x0) / CELL_M).astype(int)
    iy = np.round((np.linspace(a[1], b[1], n) - self.y0) / CELL_M).astype(int)
    return not self.blocked[iy, ix].any()

  def taut(self, cells: list[int]) -> np.ndarray:
    """The way through `cells` pulled taut, its corners as (x, y): from each
    corner a straight line to the farthest later cell it clears. The cells
    move in 8 directions, and of the equal-length staircases the search
    returns one may run straight first: read off them, a heading LOOK_M out
    was up to 30 deg off the straight line to a target in plain view."""
    pts = np.array([self.xy(c) for c in cells])
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
      j = len(pts) - 1
      while j > i + 1 and not self.clear(pts[i], pts[j]):
        j -= 1
      out.append(pts[j])
      i = j
    return np.array(out)

  def length(self, src: int, pred: np.ndarray, dst: int) -> float:
    """The length of the shortest way from `src` to `dst`, pulled taut, m."""
    cells = self.way(src, pred, dst)
    if len(cells) < 2:
      return 0.0
    return float(np.hypot(*np.diff(self.taut(cells), axis=0).T).sum())

  def heading_out(self, src: int, pred: np.ndarray, dst: int, look_m: float = LOOK_M) -> float | None:
    """The world heading, rad, from `src` to the point `look_m` along the
    shortest way to `dst` pulled taut; None where `dst` is nearer than that."""
    cells = self.way(src, pred, dst)
    if len(cells) < 2:
      return None
    pts = self.taut(cells)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    if s[-1] < look_m:
      return None
    k = int(np.searchsorted(s, look_m))
    p = pts[k - 1] + (look_m - s[k - 1]) / (s[k] - s[k - 1]) * (pts[k] - pts[k - 1])
    return math.atan2(p[1] - pts[0, 1], p[0] - pts[0, 0])


def way_truth(ways: Ways, pose, goals_xy, target_xy) -> tuple[list[float | None], float | None]:
  """From `pose`: the true length of the shortest way to each goal, pulled
  taut (None where there is none), and the world heading, rad, of the way to
  the target (`Ways.heading_out`: None where there is none, where the target
  is nearer than `LOOK_M` along it, or where the pose stands further than
  `SNAP_HEADING_M` from its free cell)."""
  src, dist, pred = ways.from_(pose[0], pose[1])
  goal_m = []
  for gx, gy in goals_xy:
    c = None if src is None else ways.cell(gx, gy)
    goal_m.append(None if c is None or not np.isfinite(dist[c]) else ways.length(src, pred, c))
  heading = None
  if src is not None and target_xy is not None and math.dist(ways.xy(src), pose[:2]) <= SNAP_HEADING_M:
    c = ways.cell(target_xy[0], target_xy[1])
    if c is not None and np.isfinite(dist[c]):
      heading = ways.heading_out(src, pred, c)
  return goal_m, heading


def thing_of(e: dict) -> str | None:
  """The thing a label is part of, or None if its kind is not one
  (`THING_KINDS`): a framed picture is its wall's picture group (every
  picture's meshes have the same names, so a mesh's name would make every
  picture in the house one thing), and anything else is its body's, so a
  couch's meshes count together."""
  from depth_path import kind_of
  kind = kind_of(e)
  if kind not in THING_KINDS:
    return None
  if kind != "frame":
    return e["top"]
  parts = (e.get("chain") or "").split("/")
  group = parts[parts.index("pictures") + 1] if "pictures" in parts[:-1] else "picture"
  return f"{e['top']}/{group}"


def things_in(label: np.ndarray, thing_by_id: list[str | None]) -> dict[str, float]:
  """The things a picture shows on `THING_FRAC` of its pixels or more, each
  with its share of them (`label`: the eye's per-pixel label ids)."""
  counts = np.bincount(label.ravel(), minlength=len(thing_by_id))
  share: dict[str, float] = {}
  for i in np.nonzero(counts)[0]:
    t = thing_by_id[i] if i < len(thing_by_id) else None
    if t is not None:
      share[t] = share.get(t, 0.0) + counts[i] / label.size
  return {t: s for t, s in share.items() if s >= THING_FRAC}


def shared(a: dict[str, float], b: dict[str, float]) -> list[str]:
  return sorted(set(a) & set(b))


def fair_of(q_things: dict, tg: dict | None, view_things: list[dict]) -> dict:
  """A query's fairness for each score (the plan's rule): recognition needs
  a right view, and the right view nearest it sharing a thing with it;
  direction, its target sharing one and a way to it; distance, recognition's
  and `MIN_GOALS` goals that share a thing with it and have a way (only
  those are scored). `view_things`: each remembered view's things, by index.
  `distanceFirstDraft` is the plan's first draft's distance rule, a goal
  needing only a thing of its own, counted beside."""
  if tg is None:
    return {"recognition": False, "direction": False, "distance": False, "distanceFirstDraft": False,
            "why": "no right view", "goals": [], "shared": []}
  rec = shared(q_things, view_things[tg["n"]])
  t = tg["target"]
  dir_ok = t is not None and tg["targetBearingDeg"] is not None and bool(shared(q_things, view_things[t]))
  reached = [(g, m) for g, m in zip(tg["goals"], tg["goalM"]) if m is not None]
  goals = [g for g, _ in reached if shared(q_things, view_things[g])]
  first = [g for g, _ in reached if view_things[g]]
  return {"recognition": bool(rec), "direction": dir_ok, "distance": bool(rec) and len(goals) >= MIN_GOALS,
          "distanceFirstDraft": bool(rec) and len(first) >= MIN_GOALS,
          "why": None if rec else "no thing shared", "goals": goals, "shared": rec}


def zone_of(x: float, y: float) -> str:
  from pluggybot.home import world as home
  for z in home.ZONES:
    (x0, y0), (x1, y1) = z["min"], z["max"]
    if x0 <= x <= x1 and y0 <= y <= y1:
      return z["name"]
  return "?"


def doorway_middles(doorways: list[dict]) -> np.ndarray:
  """Each doorway's middle (x, y) from `depth_spike.doorways`' records."""
  out = []
  for w in doorways:
    mid = (w["lo"] + w["hi"]) / 2
    out.append((mid, w["c"]) if w["axis"] == 0 else (w["c"], mid))
  return np.array(out, dtype=float).reshape(-1, 2)


def place_type(x: float, y: float, middles: np.ndarray) -> str:
  """A pose's type of place: a doorway's within `DOORWAY_M` of its middle,
  else its zone's (`PLACE_TYPES`), else outdoors."""
  if len(middles) and float(np.min(np.hypot(middles[:, 0] - x, middles[:, 1] - y))) <= DOORWAY_M:
    return "doorway"
  zone = zone_of(x, y)
  return next((k for k, v in PLACE_TYPES.items() if zone in v), "outdoors")


def marks(walked: np.ndarray, idx: np.ndarray, every: float, first: float = 0.0) -> list[int]:
  """The ticks of `idx` (in time order) where the distance walked along them
  first reaches `first`, `first + every`, ...: one sample per `every` m."""
  if not len(idx):
    return []
  s = walked[idx] - walked[idx[0]]
  want = np.arange(first, s[-1] + 1e-9, every)
  return [int(idx[min(np.searchsorted(s, w), len(idx) - 1)]) for w in want]


def walked_of(rows: np.ndarray, cols: list[str]) -> np.ndarray:
  x, y = rows[:, cols.index("x")], rows[:, cols.index("y")]
  return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def at_time(t: np.ndarray, when: float) -> int:
  """The tick nearest `when` (the log's own clock, s)."""
  i = int(np.searchsorted(t, when))
  if i <= 0:
    return 0
  if i >= len(t):
    return len(t) - 1
  return i if t[i] - when < when - t[i - 1] else i - 1


def views(dense: list[pathlib.Path], out: pathlib.Path) -> None:
  from depth_frames import cam_in_pelvis, place
  from depth_spike import AWAY_M, _floor_under, _stand, _world
  from depth_spike import doorways as world_doorways
  from pluggybot.mind import look

  m, d = _world()
  local = cam_in_pelvis(m, d, [0.0])["nav"][0.0]
  _stand(m, d, AWAY_M, AWAY_M, 0.0)
  doors = world_doorways(m, d)
  middles = doorway_middles(doors)
  logs = {}
  for f in dense:
    z = np.load(f, allow_pickle=True)
    logs[pathlib.Path(f).stem.replace("_dense", "")] = (z["rows"], list(z["columns"]), z["phase"])

  frames: dict[str, dict] = {}

  def frame(flight: str, i: int) -> str:
    rows, cols, _ = logs[flight]
    name = f"{flight}_t{int(round(rows[i, cols.index('t')] * 100)):06d}"
    if name not in frames:
      x, y, th = (float(rows[i, cols.index(k)]) for k in ("x", "y", "th"))
      fz, _ = _floor_under(m, d, x, y)
      frames[name] = {"flight": flight, "t": float(rows[i, cols.index("t")]), "pose": [x, y, th],
                      "floorZ": fz, "camera": place(local, x, y, th, fz)}
    return name

  def entry(flight: str, i: int, phase: str, walked: float) -> dict:
    rows, cols, _ = logs[flight]
    x, y, th = (float(rows[i, cols.index(k)]) for k in ("x", "y", "th"))
    return {"frame": frame(flight, i), "flight": flight, "phase": phase, "t": float(rows[i, cols.index("t")]),
            "pose": [x, y, th], "walked": walked, "zone": zone_of(x, y), "place": place_type(x, y, middles)}

  memories, queries = {}, []
  for key, ((flight, phases), walks) in MEMORIES.items():
    # the memory: one walk, its phases end to end
    rows, cols, ph = logs[flight]
    w = walked_of(rows, cols)
    memory, along = [], 0.0
    for phase in phases:
      idx = np.where(ph == phase)[0]
      for i in marks(w, idx, NODE_M):
        memory.append(entry(flight, i, phase, along + float(w[i] - w[idx[0]])))
      along += float(w[idx[-1]] - w[idx[0]]) if len(idx) else 0.0
    for k, e in enumerate(memory):
      e["name"] = f"{key}{k:04d}"
    memories[key] = memory
    # its queries, each with the frames before it
    for qflight, qphases in walks:
      rows, cols, ph = logs[qflight]
      t = rows[:, cols.index("t")]
      w = walked_of(rows, cols)
      for phase in qphases:
        idx = np.where(ph == phase)[0]
        for k, i in enumerate(marks(w, idx, QUERY_M, first=QUERY_M)):
          q = entry(qflight, i, phase, float(w[i] - w[idx[0]]))
          q["name"] = f"{key}_q_{qflight}_{phase}_{k:03d}"
          q["memory"] = key
          q["context"] = [frame(qflight, at_time(t, t[i] - j / FRAME_HZ)) for j in range(CONTEXT, 0, -1)]
          queries.append(q)

  out.mkdir(parents=True, exist_ok=True)
  index = {"memories": memories, "queries": queries, "frames": frames, "doorways": doors,
           "constants": {"MEMORIES": MEMORIES, "NODE_M": NODE_M, "QUERY_M": QUERY_M,
                         "FRAME_HZ": FRAME_HZ, "CONTEXT": CONTEXT, "WIDE_FOVY": WIDE_FOVY,
                         "DOORWAY_M": DOORWAY_M, "PLACE_TYPES": {k: sorted(v) for k, v in PLACE_TYPES.items()},
                         "WIDTH": look.WIDTH, "HEIGHT": look.HEIGHT},
           "dense": [str(f) for f in dense]}
  (out / "index.json").write_text(json.dumps(index))
  for setname, fovy in (("nav", None), ("wide", WIDE_FOVY)):
    req = []
    for name, f in frames.items():
      cam = {k: f["camera"][k] for k in ("pos", "forward", "up", "fovy")}
      if fovy is not None:
        cam["fovy"] = fovy
      req.append({"name": name, "camera": cam | {"width": look.WIDTH, "height": look.HEIGHT}})
    (out / f"views_{setname}.json").write_text(json.dumps(req))
  for key, memory in memories.items():
    types = {}
    for q in queries:
      if q["memory"] == key:
        types[q["place"]] = types.get(q["place"], 0) + 1
    print(f"memory {key}: {len(memory)} views, {sum(types.values())} queries {types}")
  print(f"{len(frames)} frames to draw ({len(doors)} doorways) -> {out}")


def truth(out: pathlib.Path) -> None:
  """Each query's right views, window, goals and target (`targets_of`), the
  true length of the shortest way to each goal and the true heading of the
  way to the target (`Ways`), into DIR/truth.json; the floor's grid into
  DIR/floor.npz."""
  from depth_spike import AWAY_M, _stand, _world
  index = json.loads((out / "index.json").read_text())
  m, d = _world()
  _stand(m, d, AWAY_M, AWAY_M, 0.0)
  poses = np.array([f["pose"] for f in index["frames"].values()])
  x0, y0 = math.floor(poses[:, 0].min() - MARGIN_M), math.floor(poses[:, 1].min() - MARGIN_M)
  x1, y1 = math.ceil(poses[:, 0].max() + MARGIN_M), math.ceil(poses[:, 1].max() + MARGIN_M)
  top, blocked = floor_grid(m, d, x0, y0, x1, y1)
  np.savez_compressed(out / "floor.npz", top=top, blocked=blocked, origin=np.array([x0, y0]), cell=CELL_M)
  ways = Ways(blocked, x0, y0)
  mem = {k: np.array([e["pose"] for e in v]) for k, v in index["memories"].items()}
  rows, unreachable = {}, 0
  for q in index["queries"]:
    P = mem[q["memory"]]
    tg = targets_of(P, q["pose"])
    if tg is None:
      rows[q["name"]] = None
      continue
    goal_m, heading = way_truth(ways, q["pose"], [P[g, :2] for g in tg["goals"]],
                                None if tg["target"] is None else P[tg["target"], :2])
    if heading is None:
      unreachable += 1
    tg["goalM"] = goal_m
    tg["targetBearingDeg"] = None if heading is None else wrap_deg(math.degrees(heading - q["pose"][2]))
    rows[q["name"]] = tg
  (out / "truth.json").write_text(json.dumps({"queries": rows, "constants": {
    "RIGHT_M": RIGHT_M, "RIGHT_DEG": RIGHT_DEG, "WINDOW": WINDOW, "GOALS": GOALS, "MIN_GOALS": MIN_GOALS,
    "TARGET_AHEAD": TARGET_AHEAD, "LOOK_M": LOOK_M, "STEP_DEG": STEP_DEG, "CELL_M": CELL_M,
    "BLOCK_Z_M": BLOCK_Z_M, "HALF_WIDTH_M": HALF_WIDTH_M, "SNAP_M": SNAP_M,
    "SNAP_HEADING_M": SNAP_HEADING_M}}))
  n_right = sum(r is not None for r in rows.values())
  print(f"{len(rows)} queries: {n_right} with a right view, {unreachable} of them with no way to a target read; "
        f"grid {blocked.shape[1]} x {blocked.shape[0]} cells, {blocked.mean():.2f} in the way -> {out}")


def drawn_by(eye: pathlib.Path) -> dict[str, list[str | None]]:
  """Each drawn frame's label ids as things (`thing_of`), off the label
  table of the eye run that drew it last (a run appends what it meets)."""
  out = {}
  for views_file in sorted((eye / "runs").glob("views_*.json")):
    stamp = views_file.stem[len("views_"):]
    table = json.loads((eye / "runs" / f"labels_{stamp}.json").read_text())
    by_id: list[str | None] = [None] * (max(e["id"] for e in table) + 1)
    for e in table:
      by_id[e["id"]] = thing_of(e)
    for name in json.loads(views_file.read_text()):
      out[name] = by_id
  return out


def load_label(eye: pathlib.Path, name: str, width: int, height: int) -> np.ndarray:
  import gzip
  raw = gzip.decompress((eye / "label" / f"{name}.u16.gz").read_bytes())
  return np.frombuffer(raw, dtype=np.uint16).reshape(height, width)


def fair(out: pathlib.Path, eye: pathlib.Path, sheet: pathlib.Path | None) -> None:
  """Each query's fairness for each score (`fair_of`) into DIR/fair.json,
  the counts by memory and type of place, and a contact sheet."""
  index = json.loads((out / "index.json").read_text())
  rows = json.loads((out / "truth.json").read_text())["queries"]
  W, H = index["constants"]["WIDTH"], index["constants"]["HEIGHT"]
  by = drawn_by(eye)
  memo: dict[str, dict] = {}

  def things(name: str) -> dict:
    if name not in memo:
      memo[name] = things_in(load_label(eye, name, W, H), by[name])
    return memo[name]

  view_things = {k: [things(e["frame"]) for e in v] for k, v in index["memories"].items()}
  result = {}
  for q in index["queries"]:
    f = fair_of(things(q["frame"]), rows[q["name"]], view_things[q["memory"]])
    result[q["name"]] = f | {"memory": q["memory"], "place": q["place"], "things": things(q["frame"])}
  (out / "fair.json").write_text(json.dumps({"queries": result, "memoryThings": view_things, "constants": {
    "THING_KINDS": sorted(THING_KINDS), "THING_FRAC": THING_FRAC, "MIN_GOALS": MIN_GOALS}}))
  lines = ["| memory | type of place | queries | with a right view | fair: recognition | direction | of them turning "
           "| distance | (first draft's rule) |", "|---|---|---|---|---|---|---|---|---|"]
  for key in list(index["memories"]) + ["both"]:
    for place in ["room", "hall", "doorway", "outdoors", "building 2", "all"]:
      qs = [r for r in result.values() if key in (r["memory"], "both") and place in (r["place"], "all")]
      if not qs:
        continue
      right = sum(r["why"] != "no right view" for r in qs)
      turning = sum(r["direction"] and abs(rows[n]["targetBearingDeg"]) > STEP_DEG for n, r in result.items()
                    if r in qs)
      lines.append(f"| {key} | {place} | {len(qs)} | {right} | {sum(r['recognition'] for r in qs)} | "
                   f"{sum(r['direction'] for r in qs)} | {turning} | {sum(r['distance'] for r in qs)} | "
                   f"{sum(r['distanceFirstDraft'] for r in qs)} |")
  (out / "fair_counts.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  if sheet is not None:
    contact_sheet(index, result, eye, sheet)


def contact_sheet(index: dict, result: dict, eye: pathlib.Path, path: pathlib.Path, per: int = 8) -> None:
  """Queries beside their right remembered view, drawn at random by a fixed
  seed: `per` fair ones from each memory, and per // 2 set aside of each
  reason (with no right view, beside the nearest remembered view)."""
  from PIL import Image, ImageDraw, ImageFont
  rng = np.random.default_rng(817)
  picks = []
  for key, memory in index["memories"].items():
    qs = [q for q in index["queries"] if q["memory"] == key]
    poses = np.array([e["pose"] for e in memory])
    for want, n in ((None, per), ("no thing shared", per // 2), ("no right view", per // 2)):
      pool = [q for q in qs if (result[q["name"]]["recognition"] if want is None else result[q["name"]]["why"] == want)]
      for q in rng.choice(len(pool), size=min(n, len(pool)), replace=False) if pool else []:
        q = pool[int(q)]
        r = result[q["name"]]
        d = np.hypot(poses[:, 0] - q["pose"][0], poses[:, 1] - q["pose"][1])
        right = [i for i in range(len(memory)) if right_views(poses[i:i + 1], q["pose"])[0]]
        v = min(right, key=lambda i: d[i]) if right else int(np.argmin(d))
        caption = (f"{q['name']} ({q['place']}) | {memory[v]['name']} {d[v]:.1f} m: "
                   + ("fair: " + ", ".join(r["shared"][:2]) if want is None else f"set aside, {want}"))
        picks.append((q["frame"], memory[v]["frame"], caption))
  tw, th, cap, cols = 320, 240, 18, 2
  rows_n = math.ceil(len(picks) / cols)
  img = Image.new("RGB", (cols * (2 * tw + 12), rows_n * (th + cap + 8)), "white")
  draw = ImageDraw.Draw(img)
  font = ImageFont.load_default(size=13)
  for k, (qf, vf, caption) in enumerate(picks):
    x0, y0 = (k % cols) * (2 * tw + 12), (k // cols) * (th + cap + 8)
    for j, f in enumerate((qf, vf)):
      img.paste(Image.open(eye / "png" / f"{f}.png").convert("RGB").resize((tw, th)), (x0 + j * tw, y0 + cap))
    draw.text((x0 + 2, y0 + 2), caption, fill="black", font=font)
  path.parent.mkdir(parents=True, exist_ok=True)
  img.save(path)
  print(f"contact sheet: {len(picks)} pairs -> {path}")


# ---- today's matcher and planner at the same places (the plan's) ---------

#: The matcher's map: each memory's walks, a LIDAR scan every MAP_EVERY_S at
#: the true pose (#816 laid every row of its flights), as the robot lays its
#: own -- its best case.
MAP_EVERY_S = 0.1


def lidar_at(m, d, drop: str | None = None):
  """A LIDAR band cast with the robot stood at a pose (`depth_spike.path`'s
  `band_at`): (x, y, yaw, floor z, noise seed) -> its `Scan`; `drop`: the
  other robot's root, its returns split out of the room's as the served
  pair's are (`HumanoidBody.know_peer`)."""
  from depth_spike import _stand
  from pluggybot.humanoid import model as hm
  from pluggybot.perception.lidar import Lidar
  from pluggybot.robot import FIRST

  def band_at(x, y, yaw, floor_z, seed):
    _stand(m, d, x, y, yaw, floor_z)
    lidar = Lidar(m, site_name=FIRST.el("lidar"), robot_body=FIRST.root, seed=seed)
    if drop is not None:
      lidar.exclude_robot(drop)
    return lidar.band(d, np.eye(3), hm.stand_height(), joints={"waist_yaw": 0.0})
  return band_at


def lay_map(scans: dict):
  """An occupancy grid laid from `scans` (pose, count, angles, ranges,
  origin, free_from), as `depth_path.load_map` lays #816's."""
  from pluggybot.home.world import GRID_BOUNDS
  from pluggybot.mapping.occupancy_grid import GRAZE_M, OccupancyGrid
  from pluggybot.navigator import GRID_M
  from pluggybot.perception.lidar import MAX_RANGE
  gx0, gy0, gx1, gy1 = GRID_BOUNDS
  grid = OccupancyGrid(x_min=gx0, y_min=gy0, x_max=gx1, y_max=gy1, resolution=GRID_M)
  ends = np.cumsum(scans["count"])
  for i, end in enumerate(ends):
    sl = slice(end - scans["count"][i], end)
    grid.update(tuple(scans["pose"][i]), scans["angles"][sl], scans["ranges"][sl], MAX_RANGE,
                origin=tuple(scans["origin"][i]), free_from=scans["free_from"][sl], graze_m=GRAZE_M)
  return grid


def loose_trials(grid, truth: tuple[float, float, float], scan) -> list[dict]:
  """#816's loose trial (`depth_path.place_loose`), each start's end pose
  kept for the planner: 8 starts 40 cm and 5 deg off, brought in within
  15 cm and 3 deg."""
  from depth_path import BROUGHT_DEG, BROUGHT_M, LOOSE_START_DEG, LOOSE_START_M, start_offsets
  from pluggybot.mapping.scan_match import MIN_INLIERS, ScanMatcher
  from pluggybot.perception.lidar import MAX_RANGE
  x, y, th = truth
  angles, ranges = np.asarray(scan.angles, dtype=float), np.asarray(scan.ranges, dtype=float)
  out = []
  for dx, dy, dth in start_offsets(th, LOOSE_START_M, LOOSE_START_DEG):
    mt = ScanMatcher(grid, origin=tuple(scan.origin), max_range=MAX_RANGE)
    start = (x + dx, y + dy, th + dth)
    mt.refresh(start[0], start[1])
    pts = mt.points(angles, ranges, tuple(scan.origin))
    end, accepted = start, False
    if mt.field is not None and len(pts) >= MIN_INLIERS:
      found = mt._search(start, pts)
      fit = mt._fit(start if found is None else found, pts)
      end = tuple(float(v) for v in fit[0])
      accepted = mt._judge(start, pts, fit, found=True)[1] == "found"
    off_m = math.hypot(end[0] - x, end[1] - y)
    off_deg = abs(wrap_deg(math.degrees(end[2] - th)))
    out.append({"end": list(end), "offM": off_m, "offDeg": off_deg, "accepted": bool(accepted),
                "broughtIn": bool(off_m <= BROUGHT_M and off_deg <= BROUGHT_DEG)})
  return out


class Planner:
  """The served humanoid's planner over a map (`Navigator._plan_optimistic`,
  `walks_m`): `optimistic`'s lattice, unknown floor at `UNKNOWN_COST`."""

  def __init__(self, grid):
    from pluggybot.humanoid.mission import HumanoidMission
    from pluggybot.mapping import optimistic
    self.grid, self.b = grid, optimistic.BLOCK
    cost = optimistic.map_costs(grid.grid, HumanoidMission.INFLATION_CELLS, HumanoidMission.UNKNOWN_COST)
    self.lattice = optimistic.coarsen(cost, self.b)
    self.graph = optimistic.lattice_for(self.lattice.shape, grid.resolution * self.b)

  def cell(self, x: float, y: float) -> tuple[int, int]:
    cx, cy = self.grid.world_to_cell(x, y)
    return cx // self.b, cy // self.b

  def walks(self, start: tuple[float, float], goals: list[tuple[float, float]]) -> list[float | None]:
    """The walk to each goal as the planner prices it, m (`walks_m`: the
    cheapest to a lattice cell within one of the goal's own), None if none."""
    from pluggybot.mapping import optimistic
    from pluggybot.mapping.astar import nearest_traversable
    rows, cols = self.lattice.shape
    here = nearest_traversable(np.isfinite(self.lattice), self.cell(*start), radius=optimistic.ESCAPE_CELLS)
    if here is None:
      return [None] * len(goals)
    self.graph.weigh(self.lattice)
    dist, _ = self.graph.search(here[1] * cols + here[0])
    field = dist.reshape(rows, cols)
    out = []
    for gx, gy in (self.cell(*g) for g in goals):
      near = field[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2]
      out.append(float(near.min()) if near.size and np.isfinite(near.min()) else None)
    return out

  def step_world_deg(self, start: tuple[float, float], goal: tuple[float, float]) -> float | None:
    """The world bearing, deg, of the point `LOOK_M` along its route to
    `goal` (or its end, if nearer), from `start`."""
    from pluggybot.mapping import optimistic
    cells, _ = optimistic.route(self.graph, self.lattice, self.cell(*start), self.cell(*goal))
    if not cells:
      return None
    g, side = self.grid, self.grid.resolution * self.b
    pts = np.array([start] + [(g.x_min + (cx + 0.5) * side, g.y_min + (cy + 0.5) * side) for cx, cy in cells])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))])
    if s[-1] <= 1e-9:
      return None
    k = int(min(np.searchsorted(s, LOOK_M), len(pts) - 1))
    return math.degrees(math.atan2(pts[k, 1] - start[1], pts[k, 0] - start[0]))


def read_logs(dense: list[pathlib.Path]) -> dict:
  """Each flight's dense log by its name: (rows, columns, phase)."""
  logs = {}
  for f in dense:
    z = np.load(f, allow_pickle=True)
    logs[pathlib.Path(f).stem.replace("_dense", "")] = (z["rows"], list(z["columns"]), z["phase"])
  return logs


def memory_map(m, d, band_at, logs: dict, key: str, every_s: float = MAP_EVERY_S):
  """Memory `key`'s map, a band every `every_s` along its walks at the true
  pose, and the planner over it; and how many scans laid it."""
  import zlib

  from depth_spike import AWAY_M, _floor_under, _stand
  (flight, phases), _ = MEMORIES[key]
  data, cols, ph = logs[flight]
  t = data[:, cols.index("t")]
  scans = {"pose": [], "count": [], "angles": [], "ranges": [], "origin": [], "free_from": []}
  for phase in phases:
    idx = np.where(ph == phase)[0]
    if not len(idx):
      continue
    for when in np.arange(t[idx[0]], t[idx[-1]], every_s):
      i = at_time(t, when)
      x, y, th = (float(data[i, cols.index(k)]) for k in ("x", "y", "th"))
      _stand(m, d, AWAY_M, AWAY_M, 0.0)
      fz, _ = _floor_under(m, d, x, y)
      sc = band_at(x, y, th, fz, zlib.crc32(f"map/{key}/{i}".encode()))
      scans["pose"].append([x, y, th])
      scans["count"].append(len(sc.angles))
      scans["origin"].append(list(sc.origin))
      for k in ("angles", "ranges", "free_from"):
        scans[k].append(np.asarray(getattr(sc, k), dtype=float))
  for k in ("angles", "ranges", "free_from"):
    scans[k] = np.concatenate(scans[k])
  grid = lay_map(scans)
  return grid, Planner(grid), len(scans["pose"])


def trials(m, d, band_at, grid, planner, q: dict, tg: dict, mem_xy: list) -> dict:
  """One query's trials (the plan's): its band at its pose, #816's loose
  and strict trials, and the planner from every loose trial's end -- its
  walks to the query's goals and its step toward the target."""
  import zlib

  from depth_path import place
  from depth_spike import AWAY_M, _floor_under, _stand
  x, y, th = q["pose"]
  _stand(m, d, AWAY_M, AWAY_M, 0.0)
  fz, _ = _floor_under(m, d, x, y)
  sc = band_at(x, y, th, fz, zlib.crc32(f"query/{q['name']}".encode()))
  loose = loose_trials(grid, (x, y, th), sc)
  strict = place(grid, (x, y, th), sc.angles, sc.ranges, sc.origin)
  for tr in loose:
    ex, ey, eth = tr["end"]
    tr["walks"] = planner.walks((ex, ey), [mem_xy[g] for g in tg["goals"]])
    if tg["target"] is not None:
      w = planner.step_world_deg((ex, ey), mem_xy[tg["target"]])
      tr["stepDeg"] = None if w is None else wrap_deg(w - math.degrees(eth))
  return {"loose": loose, "strict": [{"placed": s["placed"], "accepted": s["accepted"]} for s in strict]}


def reference(out: pathlib.Path, dense: list[pathlib.Path], only: int = 0) -> None:
  """Today's matcher and planner at every fair query (the plan's): each
  memory's map from its walks' scans at true poses, and each query's
  `trials`, into DIR/reference.json (`only`: the first so many queries of
  each memory, a check)."""
  from depth_spike import _world
  index = json.loads((out / "index.json").read_text())
  rows = json.loads((out / "truth.json").read_text())["queries"]
  fair = json.loads((out / "fair.json").read_text())["queries"]
  m, d = _world()
  band_at = lidar_at(m, d)
  logs = read_logs(dense)
  result = {}
  for key in MEMORIES:
    t0 = time.time()
    grid, planner, n = memory_map(m, d, band_at, logs, key, MAP_EVERY_S if not only else 1.0)
    mem_xy = [tuple(e["pose"][:2]) for e in index["memories"][key]]
    print(f"memory {key}: map from {n} scans in {time.time() - t0:.0f} s", flush=True)
    done = 0
    for q in index["queries"]:
      f, tg = fair.get(q["name"]), rows.get(q["name"])
      if q["memory"] != key or tg is None or not (f["recognition"] or f["direction"] or f["distance"]):
        continue
      if only and done >= only:
        break
      done += 1
      result[q["name"]] = trials(m, d, band_at, grid, planner, q, tg, mem_xy)
    print(f"memory {key}: {sum(1 for n in result if n.startswith(key + '_'))} queries in "
          f"{time.time() - t0:.0f} s", flush=True)
  (out / "reference.json").write_text(json.dumps({"queries": result, "constants": {"MAP_EVERY_S": MAP_EVERY_S}}))


def reference_figures(ref: dict, rows: dict, fair: dict, place: str = "all") -> dict:
  """The matcher's and planner's figures over `ref`'s queries (each trial
  one sample): trials brought in and placed over those fair for
  recognition, the planner's median rank correlation over those fair for
  distance, and its steps right over those fair for direction."""
  inn, served, rhos, steps, turns = [], [], [], [], []
  for name, r in ref.items():
    f, tg = fair[name], rows[name]
    if place not in ("all", f["place"]):
      continue
    if f["recognition"]:
      inn += [t["broughtIn"] for t in r["loose"]]
      served += [s["placed"] for s in r["strict"]]
    goal_m = dict(zip(tg["goals"], tg["goalM"]))
    for tr in r["loose"]:
      walk = dict(zip(tg["goals"], tr["walks"]))
      if f["distance"]:
        kept = [g for g in f["goals"] if walk[g] is not None]
        if len(kept) >= MIN_GOALS:
          rhos.append(rank_correlation([walk[g] for g in kept], [goal_m[g] for g in kept]))
      if f["direction"] and tr.get("stepDeg") is not None:
        ok = abs(wrap_deg(tr["stepDeg"] - tg["targetBearingDeg"])) <= STEP_DEG
        steps.append(ok)
        if abs(tg["targetBearingDeg"]) > STEP_DEG:
          turns.append(ok)
  mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
  return {"broughtIn": mean(inn), "trials": len(inn), "placed": mean(served),
          "rhoMedian": float(np.median(rhos)) if rhos else None, "distanceN": len(rhos),
          "step": mean(steps), "directionN": len(steps), "turning": mean(turns), "turningN": len(turns)}


def score_reference(out: pathlib.Path) -> dict:
  """The matcher's and planner's figures (`reference_figures`) over the fair
  queries, and by type of place, into DIR/reference_scores.json."""
  rows = json.loads((out / "truth.json").read_text())["queries"]
  fair = json.loads((out / "fair.json").read_text())["queries"]
  ref = json.loads((out / "reference.json").read_text())["queries"]
  res = {place: reference_figures(ref, rows, fair, place) for place in ("all",) + PLACES}
  (out / "reference_scores.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res["all"], indent=1))
  return res


# ---- the two smaller sets (the plan's) ------------------------------------

#: The other robot in sight: it stands AHEAD_M ahead of the query, in the
#: middle of its view, or as near that as free floor allows within
#: AHEAD_RANGE_M, facing the query, standing, in the second robot's livery
#: (OTHER); on up to ROBOT_SET of the queries fair for recognition against
#: ROBOT_MEMORY, taken evenly along the walks from those with room for it.
AHEAD_M, AHEAD_RANGE_M, ROBOT_SET, ROBOT_MEMORY, OTHER = 2.0, (1.5, 3.0), 100, "A", "r2_"
#: Something moved: MOVED_BODIES each moved MOVE_M and turned up to TURN_DEG
#: by MOVE_SEED (a draw that meets anything standing, a body moved already,
#: or a robot at a pose the set draws is drawn again, MOVE_TRIES at most),
#: and the storeroom counter's cupboard door swung OPEN_RAD on DOOR_JOINT;
#: on every query whose right view nearest it shows one of MOVED_THINGS.
MOVED_BODIES = ("furniture_couch", "furniture_bed", "furniture_counter", "furniture_table",
                "plant_0", "plant_1", "plant_2", "plant_3")
MOVED_THINGS = frozenset(MOVED_BODIES) | {"door", "door_door"}
MOVE_M, TURN_DEG, MOVE_SEED, MOVE_TRIES = (0.3, 0.6), 30.0, 817, 500
DOOR_JOINT, OPEN_RAD = "door_hinge", math.pi / 2
#: A geom stands in a moved body's way when it reaches IN_WAY_M above the
#: moved body's bottom (a rug does not).
IN_WAY_M = 0.03


def ahead_spot(top: np.ndarray, blocked: np.ndarray, origin, pose) -> float | None:
  """How far ahead of `pose` the other robot stands, m: `AHEAD_M`, or the
  nearest to it within `AHEAD_RANGE_M`, a cell at a time, where the floor's
  grid has room for it (`blocked`, which is grown by its half-width) and
  nothing stands taller than `BLOCK_Z_M` between (`top`); None if nowhere.
  Arrays index [iy, ix], cell (0, 0)'s middle at `origin`."""
  x, y, th = pose
  ny, nx = blocked.shape
  c, s = math.cos(th), math.sin(th)

  def cell(r: float):
    ix = int(round((x + r * c - origin[0]) / CELL_M))
    iy = int(round((y + r * s - origin[1]) / CELL_M))
    return (iy, ix) if 0 <= ix < nx and 0 <= iy < ny else None

  lo, hi = AHEAD_RANGE_M
  for r in sorted(np.arange(lo, hi + 1e-9, CELL_M), key=lambda r: (abs(r - AHEAD_M), r)):
    at = cell(r)
    if at is None or blocked[at]:
      continue
    way = [cell(u) for u in np.arange(0.0, r, CELL_M / 2)]
    if all(w is not None and top[w] <= BLOCK_Z_M for w in way):
      return float(r)
  return None


def evenly(n: int, k: int) -> list[int]:
  """`k` of `range(n)` evenly spaced, both ends in; all of them if n <= k."""
  if n <= k:
    return list(range(n))
  return [int(i) for i in np.linspace(0, n - 1, k).round()]


def hull(points: np.ndarray) -> np.ndarray:
  """The convex hull of points in the plane, anticlockwise (Andrew's
  monotone chain)."""
  pts = sorted({(float(p[0]), float(p[1])) for p in points})
  if len(pts) <= 2:
    return np.array(pts)

  def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  lower, upper = [], []
  for p in pts:
    while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
      lower.pop()
    lower.append(p)
  for p in reversed(pts):
    while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
      upper.pop()
    upper.append(p)
  return np.array(lower[:-1] + upper[:-1])


def polygons_meet(a: np.ndarray, b: np.ndarray) -> bool:
  """Do two convex polygons overlap (more than touch)? The separating axis
  test: they do unless some edge's normal separates them."""
  for poly in (a, b):
    for i in range(len(poly)):
      e = poly[(i + 1) % len(poly)] - poly[i]
      n = np.array([-e[1], e[0]])
      pa, pb = a @ n, b @ n
      if pa.max() <= pb.min() + 1e-12 or pb.max() <= pa.min() + 1e-12:
        return False
  return True


def distance_to(poly: np.ndarray, p) -> float:
  """How far a point is from a convex polygon (anticlockwise), m; 0 inside."""
  p = np.asarray(p, dtype=float)
  inside, best = True, math.inf
  for i in range(len(poly)):
    a, b = poly[i], poly[(i + 1) % len(poly)]
    e = b - a
    if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0:
      inside = False
    t = float(np.clip(np.dot(p - a, e) / max(float(np.dot(e, e)), 1e-18), 0.0, 1.0))
    best = min(best, float(np.hypot(*(p - (a + t * e)))))
  return 0.0 if inside else best


def geom_extent(m, g: int, pos: np.ndarray, mat: np.ndarray) -> tuple[np.ndarray, float, float]:
  """A geom's footprint (its bounding box's corners, laid flat and hulled)
  and its height range, at world pose (`pos`, `mat`)."""
  c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
  signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
  corners = pos + (c + signs * h) @ mat.T
  return hull(corners[:, :2]), float(corners[:, 2].min()), float(corners[:, 2].max())


def quat_mat(q) -> np.ndarray:
  import mujoco
  mat = np.zeros(9)
  mujoco.mju_quat2Mat(mat, np.asarray(q, dtype=float))
  return mat.reshape(3, 3)


def yaw_quat(a: float) -> np.ndarray:
  return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def quat_mul(a, b) -> np.ndarray:
  import mujoco
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, np.asarray(a, dtype=float), np.asarray(b, dtype=float))
  return out


def pair_world():
  """The served house with both robots, each far away (`depth_spike.AWAY_M`)."""
  import mujoco
  from depth_spike import AWAY_M
  from pluggybot.humanoid.world import home_spec
  m = home_spec(first_at=(0.0, 0.0), second_at=(AWAY_M + 5.0, AWAY_M)).compile()
  d = mujoco.MjData(m)
  stand_as(m, d, "", AWAY_M, AWAY_M, 0.0)
  stand_as(m, d, OTHER, AWAY_M + 5.0, AWAY_M, 0.0)
  return m, d


def stand_as(m, d, prefix: str, x: float, y: float, yaw: float, floor_z: float = 0.0) -> None:
  """`depth_spike._stand` for the robot of `prefix`: upright at (x, y),
  facing `yaw`, standing, its arms hanging."""
  import mujoco
  from pluggybot.humanoid import model as hm
  adr = m.jnt_qposadr[m.joint(f"{prefix}{hm.ROBOT_ROOT}_root").id]
  d.qpos[adr:adr + 3] = [x, y, hm.stand_height() + floor_z]
  d.qpos[adr + 3:adr + 7] = yaw_quat(yaw)
  stand = hm.stand_qpos()
  for name in hm.qpos_order():
    d.qpos[m.jnt_qposadr[m.joint(prefix + name).id]] = stand.get(name, 0.0)
  d.qvel[:] = 0.0
  mujoco.mj_forward(m, d)


def floor_for_other(m, d, x: float, y: float) -> float:
  """The floor's height at (x, y) for the other robot to stand on, read
  with it away (`depth_spike._floor_under`): where the last query's stood,
  the ray read its head, 1.48 m up, as the floor."""
  from depth_spike import AWAY_M, _floor_under
  stand_as(m, d, OTHER, AWAY_M + 5.0, AWAY_M, 0.0)
  return _floor_under(m, d, x, y)[0]


def robot_bodies(m, prefix: str) -> list[int]:
  """The bodies of the robot of `prefix`: its root's subtree."""
  from pluggybot.humanoid import model as hm
  root = m.body(f"{prefix}{hm.ROBOT_ROOT}").id
  out = []
  for b in range(m.nbody):
    a = b
    while a not in (0, root):
      a = int(m.body_parentid[a])
    if a == root:
      out.append(b)
  return out


def poses_of(m, d, bodies) -> dict:
  """Each body's world pose, as the eye page is handed one to place it
  (those with geoms: the eye's scene has no other)."""
  return {m.body(b).name: {"pos": [float(v) for v in d.xpos[b]], "quat": [float(v) for v in d.xquat[b]]}
          for b in bodies if m.body_geomnum[b] > 0}


def subset(out: pathlib.Path, name: str, chosen: list[dict], place_of, extra: dict) -> None:
  """A smaller set: its queries' own index, truth and fairness (the
  headline's, the memories as they were) into OUT/set_NAME/; its pictures'
  folder OUT/eye_NAME/, the memories' pictures linked in from the headline's
  (`eye_nav`); and the eye's requests, OUT/views_NAME.json: each query's
  frames drawn again under names of the set's own, each with the bodies
  `place_of(query)` puts where it says. `extra` goes into set.json."""
  import os
  index = json.loads((out / "index.json").read_text())
  rows = json.loads((out / "truth.json").read_text())["queries"]
  fair = json.loads((out / "fair.json").read_text())
  nav = {v["name"]: v for v in json.loads((out / "views_nav.json").read_text())}
  dest, eye = out / f"set_{name}", out / f"eye_{name}"
  dest.mkdir(parents=True, exist_ok=True)
  (eye / "png").mkdir(parents=True, exist_ok=True)
  keys = sorted({q["memory"] for q in chosen})
  memories = {k: index["memories"][k] for k in keys}
  for k in keys:
    for e in memories[k]:
      link = eye / "png" / f"{e['frame']}.png"
      if not link.exists():
        os.link(out / "eye_nav" / "png" / f"{e['frame']}.png", link)
  queries, frames, requests = [], {}, []
  for q in chosen:
    place = place_of(q)
    tag = place.get("tag", name[0].upper())
    renamed = {f: f"{tag}_{f}" for f in q["context"] + [q["frame"]]}
    queries.append(q | {"frame": renamed[q["frame"]], "context": [renamed[f] for f in q["context"]],
                        "drawnAs": q["frame"]})
    for f, new in renamed.items():
      if new not in frames:
        frames[new] = index["frames"][f] | {"drawnAs": f}
        requests.append({"name": new, "camera": nav[f]["camera"], "place": place["bodies"]})
  for k in keys:
    for e in memories[k]:
      frames[e["frame"]] = index["frames"][e["frame"]]
  names = [q["name"] for q in chosen]
  (dest / "index.json").write_text(json.dumps({"memories": memories, "queries": queries, "frames": frames,
                                               "constants": index["constants"], "set": name}))
  (dest / "truth.json").write_text(json.dumps({"queries": {n: rows[n] for n in names}}))
  (dest / "fair.json").write_text(json.dumps({"queries": {n: fair["queries"][n] for n in names},
                                              "memoryThings": {k: fair["memoryThings"][k] for k in keys},
                                              "constants": fair["constants"]}))
  (dest / "set.json").write_text(json.dumps(extra))
  (out / f"views_{name}.json").write_text(json.dumps(requests))
  print(f"set {name}: {len(chosen)} queries ({sum(fair['queries'][n]['recognition'] for n in names)} fair "
        f"for recognition), {len(requests)} pictures to draw -> {dest}, {out / f'views_{name}.json'}")


def lens_sets(out: pathlib.Path, key: str = ROBOT_MEMORY) -> None:
  """The lit and wide sets (the plan's): memory `key` and its queries as
  the headline has them, every picture drawn again lit or through the wide
  lens into OUT/eye_lit_KEY and OUT/eye_wide_KEY, under the same names; their
  index, truth and fairness into OUT/set_lit/ and OUT/set_wide/."""
  index = json.loads((out / "index.json").read_text())
  rows = json.loads((out / "truth.json").read_text())["queries"]
  fair = json.loads((out / "fair.json").read_text())
  queries = [q for q in index["queries"] if q["memory"] == key]
  names = [q["name"] for q in queries]
  used = {e["frame"] for e in index["memories"][key]} | {f for q in queries for f in q["context"] + [q["frame"]]}
  for name in ("lit", "wide"):
    dest = out / f"set_{name}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "index.json").write_text(json.dumps({
      "memories": {key: index["memories"][key]}, "queries": queries,
      "frames": {f: index["frames"][f] for f in sorted(used)}, "constants": index["constants"], "set": name}))
    (dest / "truth.json").write_text(json.dumps({"queries": {n: rows[n] for n in names}}))
    (dest / "fair.json").write_text(json.dumps({"queries": {n: fair["queries"][n] for n in names},
                                                "memoryThings": {key: fair["memoryThings"][key]},
                                                "constants": fair["constants"]}))
    (dest / "set.json").write_text(json.dumps({"eye": f"eye_{name}_{key}", "memory": key}))
  print(f"lit and wide sets: memory {key}, {len(queries)} queries, {len(used)} pictures each")


def robot_set(out: pathlib.Path) -> None:
  """The other robot in sight (the plan's): which queries, where the other
  robot stands for each (`ahead_spot`), and every link of it posed standing
  there in MuJoCo's pair world (`subset`)."""
  index = json.loads((out / "index.json").read_text())
  fair = json.loads((out / "fair.json").read_text())["queries"]
  floor = np.load(out / "floor.npz")
  top, blocked, origin = floor["top"], floor["blocked"], floor["origin"]
  pool = [q for q in index["queries"] if q["memory"] == ROBOT_MEMORY and fair[q["name"]]["recognition"]]
  roomy = []
  for q in pool:
    r = ahead_spot(top, blocked, origin, q["pose"])
    if r is not None:
      roomy.append((q, r))
  chosen = [roomy[i] for i in evenly(len(roomy), ROBOT_SET)]
  m, d = pair_world()
  bodies = robot_bodies(m, OTHER)
  spots = {}
  for q, r in chosen:
    x, y, th = q["pose"]
    px, py = x + r * math.cos(th), y + r * math.sin(th)
    fz = floor_for_other(m, d, px, py)
    stand_as(m, d, OTHER, px, py, th + math.pi, fz)
    spots[q["name"]] = {"aheadM": r, "pose": [px, py, wrap_deg(math.degrees(th) + 180.0)], "floorZ": fz,
                        "bodies": poses_of(m, d, bodies)}
  tags = {q["name"]: f"R{k:03d}" for k, (q, _) in enumerate(chosen)}
  subset(out, "robot", [q for q, _ in chosen],
         lambda q: {"tag": tags[q["name"]], "bodies": spots[q["name"]]["bodies"]},
         {"pool": len(pool), "roomy": len(roomy), "spots": spots, "constants": {
           "AHEAD_M": AHEAD_M, "AHEAD_RANGE_M": AHEAD_RANGE_M, "ROBOT_SET": ROBOT_SET,
           "ROBOT_MEMORY": ROBOT_MEMORY, "OTHER": OTHER}})
  ahead = [r for _, r in chosen]
  print(f"robot set: {len(pool)} fair queries against {ROBOT_MEMORY}, {len(roomy)} with room ahead, "
        f"{len(chosen)} taken; the robot {np.median(ahead):.2f} m ahead (median), "
        f"{sum(abs(a - AHEAD_M) < 1e-6 for a in ahead)} at {AHEAD_M} m")


def move_furniture(m, d, avoid: np.ndarray, names=MOVED_BODIES, skip=()) -> list[dict]:
  """Move the bodies `names` by `MOVE_SEED` (the model's poses are written;
  `changed_world` puts them in the world): each draw is kept if its
  footprint meets no geom drawn standing in its way (`IN_WAY_M`), but those
  of the bodies `skip` (the robots, away), no geom of another moved body,
  and no robot at a pose of `avoid` (x, y rows, each a disc of
  `HALF_WIDTH_M`). A body is checked by its own geoms, so one with a child
  body (moved with it, unchecked) or with no geom is refused. Returns each
  body's move."""
  import mujoco
  rng = np.random.default_rng(MOVE_SEED)
  robots = set(skip)
  moving = {m.body(n).id for n in names}
  for b in moving:
    kids = [m.body(c).name for c in range(m.nbody) if c != b and int(m.body_parentid[c]) == b]
    if kids or not m.body_geomnum[b]:
      raise ValueError(f"{m.body(b).name}: a moved body is checked by its own geoms "
                       f"({int(m.body_geomnum[b])}), and it has child bodies {kids}")
  own = lambda b: range(int(m.body_geomadr[b]), int(m.body_geomadr[b] + m.body_geomnum[b]))  # noqa: E731
  mujoco.mj_forward(m, d)
  # everything that may stand in the way, as it stands (a body not yet
  # moved where it is; one moved, where it went)
  others = {}
  for g in range(m.ngeom):
    b = int(m.geom_bodyid[g])
    if b in robots or b in moving or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
      continue
    if m.geom_group[g] > 2 or m.geom_rgba[g][3] == 0:
      continue
    others[g] = geom_extent(m, g, d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))
  placed = {b: [geom_extent(m, g, d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)) for g in own(b)]
            for b in moving}
  moves = []
  for name in names:
    b = m.body(name).id
    pos0, quat0 = m.body_pos[b].copy(), m.body_quat[b].copy()
    kept, why = None, {}
    for k in range(MOVE_TRIES):
      dist, angle = rng.uniform(*MOVE_M), rng.uniform(-math.pi, math.pi)
      turn = rng.uniform(-TURN_DEG, TURN_DEG)
      pos = pos0 + [dist * math.cos(angle), dist * math.sin(angle), 0.0]
      quat = quat_mul(yaw_quat(math.radians(turn)), quat0)
      mat = quat_mat(quat)
      ext = [geom_extent(m, g, pos + mat @ m.geom_pos[g], mat @ quat_mat(m.geom_quat[g])) for g in own(b)]
      lo = min(e[1] for e in ext)
      hits = [m.geom(g).name or m.body(int(m.geom_bodyid[g])).name for g, (poly, zlo, zhi) in others.items()
              if zhi > lo + IN_WAY_M and any(zlo < e[2] and polygons_meet(poly, e[0]) for e in ext)]
      hits += [m.body(o).name for o, exts in placed.items() if o != b
               and any(zhi > lo + IN_WAY_M and zlo < e[2] and polygons_meet(poly, e[0])
                       for poly, zlo, zhi in exts for e in ext)]
      robot = any(distance_to(e[0], p) <= HALF_WIDTH_M for e in ext for p in avoid)
      if not hits and not robot:
        kept = {"body": name, "tries": k + 1, "moveM": float(dist), "towardDeg": math.degrees(angle),
                "turnDeg": float(turn), "pos": [float(v) for v in pos], "quat": [float(v) for v in quat],
                "was": {"pos": [float(v) for v in pos0], "quat": [float(v) for v in quat0]}}
        m.body_pos[b], m.body_quat[b] = pos, quat
        placed[b] = ext
        break
      for h in hits or ["a robot's pose"]:
        why[h] = why.get(h, 0) + 1
    if kept is None:
      raise RuntimeError(f"{name}: no move clear in {MOVE_TRIES} draws ({why})")
    kept["metBefore"] = why
    moves.append(kept)
  return moves


def moved_set(out: pathlib.Path) -> None:
  """Something moved (the plan's): the queries whose right view nearest
  them shows a moved thing, the furniture moved clear of every pose the set
  draws (`move_furniture`), the cupboard's door swung open, and every body
  that moved posed for the eye page (`subset`)."""
  import mujoco
  index = json.loads((out / "index.json").read_text())
  rows = json.loads((out / "truth.json").read_text())["queries"]
  fair = json.loads((out / "fair.json").read_text())
  chosen = [q for q in index["queries"] if rows[q["name"]] is not None
            and MOVED_THINGS & set(fair["memoryThings"][q["memory"]][rows[q["name"]]["n"]])]
  avoid = np.array([index["frames"][f]["pose"][:2] for q in chosen for f in q["context"] + [q["frame"]]])
  m, d = pair_world()
  before = {b: (d.xpos[b].copy(), d.xquat[b].copy()) for b in range(m.nbody)}
  robots = set(robot_bodies(m, "")) | set(robot_bodies(m, OTHER))
  moves = move_furniture(m, d, avoid, skip=robots)
  changed_world(m, d, moves)
  moved = [b for b in range(1, m.nbody) if b not in robots and
           (np.abs(d.xpos[b] - before[b][0]).max() > 1e-9 or np.abs(d.xquat[b] - before[b][1]).max() > 1e-9)]
  bodies = poses_of(m, d, moved)
  subset(out, "moved", chosen, lambda q: {"tag": "M", "bodies": bodies},
         {"moves": moves, "door": {"joint": DOOR_JOINT, "openRad": OPEN_RAD}, "bodies": bodies,
          "constants": {"MOVED_BODIES": MOVED_BODIES, "MOVED_THINGS": sorted(MOVED_THINGS), "MOVE_M": MOVE_M,
                        "TURN_DEG": TURN_DEG, "MOVE_SEED": MOVE_SEED, "IN_WAY_M": IN_WAY_M}})
  for mv in moves:
    print(f"  {mv['body']}: {mv['moveM']:.2f} m toward {mv['towardDeg']:.0f} deg, turned {mv['turnDeg']:.0f} deg "
          f"(draw {mv['tries']}; met before: {mv['metBefore']})")
  print(f"moved set: {len(chosen)} queries; bodies posed for the eye: {sorted(bodies)}")
  mujoco.mj_resetData(m, d)


def changed_world(m, d, moves: list[dict]) -> None:
  """The world with the furniture moved as `moves` says and the cupboard's
  door open (the robots where they stood)."""
  import mujoco
  for mv in moves:
    b = m.body(mv["body"]).id
    m.body_pos[b], m.body_quat[b] = mv["pos"], mv["quat"]
  keep = d.qpos.copy()
  mujoco.mj_resetData(m, d)  # a static body's pose is read as the data is reset
  d.qpos[:] = keep
  d.qpos[m.jnt_qposadr[m.joint(DOOR_JOINT).id]] = OPEN_RAD
  mujoco.mj_forward(m, d)


def unchanged_world(m, d, moves: list[dict]) -> None:
  """The world as it was before `changed_world`."""
  import mujoco
  for mv in moves:
    b = m.body(mv["body"]).id
    m.body_pos[b], m.body_quat[b] = mv["was"]["pos"], mv["was"]["quat"]
  keep = d.qpos.copy()
  mujoco.mj_resetData(m, d)
  d.qpos[:] = keep
  d.qpos[m.jnt_qposadr[m.joint(DOOR_JOINT).id]] = 0.0
  mujoco.mj_forward(m, d)


def tops_drawn(eye: pathlib.Path) -> dict[str, list[str | None]]:
  """Each drawn frame's label ids as the top-level body each is part of
  (`drawn_by`'s table, the bodies' own names)."""
  out = {}
  for views_file in sorted((eye / "runs").glob("views_*.json")):
    stamp = views_file.stem[len("views_"):]
    table = json.loads((eye / "runs" / f"labels_{stamp}.json").read_text())
    by_id: list[str | None] = [None] * (max(e["id"] for e in table) + 1)
    for e in table:
      by_id[e["id"]] = e["top"]
    for name in json.loads(views_file.read_text()):
      out[name] = by_id
  return out


def share_of(label: np.ndarray, tops: list[str | None], keep) -> float:
  """The share of a picture's pixels whose body's top `keep` says yes to."""
  counts = np.bincount(label.ravel(), minlength=len(tops))
  return float(sum(c for i, c in enumerate(counts) if c and i < len(tops) and tops[i] and keep(tops[i]))
               / label.size)


def check_set(out: pathlib.Path, name: str, sheet: pathlib.Path | None) -> None:
  """A smaller set's pictures checked before any model reads them: for the
  other robot, the share of each query's picture it covers; for something
  moved, each moved thing's share before and after. A contact sheet of
  queries beside their headline pictures; DIR/set_NAME/check.json."""
  index = json.loads((out / f"set_{name}" / "index.json").read_text())
  W, H = index["constants"]["WIDTH"], index["constants"]["HEIGHT"]
  eye = out / f"eye_{name}"
  tops, base = tops_drawn(eye), tops_drawn(out / "eye_nav")
  rows = {}
  for q in index["queries"]:
    new, old = q["frame"], q["drawnAs"]
    lab, lab0 = load_label(eye, new, W, H), load_label(out / "eye_nav", old, W, H)
    if name == "robot":
      rows[q["name"]] = {"robot": share_of(lab, tops[new], lambda t: t.startswith(OTHER)),
                         "context": [share_of(load_label(eye, f, W, H), tops[f], lambda t: t.startswith(OTHER))
                                     for f in q["context"]]}
    else:
      rows[q["name"]] = {t: [share_of(lab0, base[old], lambda b, t=t: b == t),
                             share_of(lab, tops[new], lambda b, t=t: b == t)] for t in sorted(MOVED_THINGS)}
  (out / f"set_{name}" / "check.json").write_text(json.dumps(rows))
  if name == "robot":
    s = np.array([r["robot"] for r in rows.values()])
    print(f"robot set: the other robot covers a median {100 * np.median(s):.1f} % of the query's picture "
          f"(least {100 * s.min():.1f} %, {int((s >= THING_FRAC).sum())} of {len(s)} at {100 * THING_FRAC:.0f} % "
          f"or more); in the frames before it, a median {100 * np.median([c for r in rows.values() for c in r['context']]):.1f} %")
  else:
    for t in sorted(MOVED_THINGS):
      seen = [r[t] for r in rows.values() if max(r[t]) > 0]
      if seen:
        print(f"moved set, {t}: in {len(seen)} query pictures, a median {100 * np.median([a for a, _ in seen]):.1f} % "
              f"before and {100 * np.median([b for _, b in seen]):.1f} % after")
  if sheet is not None:
    from PIL import Image, ImageDraw, ImageFont
    picks = [index["queries"][i] for i in evenly(len(index["queries"]), 16)]
    tw, th, cap = 320, 240, 18
    img = Image.new("RGB", (2 * (2 * tw + 12), 8 * (th + cap + 8)), "white")
    draw, font = ImageDraw.Draw(img), ImageFont.load_default(size=13)
    for k, q in enumerate(picks):
      x0, y0 = (k % 2) * (2 * tw + 12), (k // 2) * (th + cap + 8)
      for j, (e, f) in enumerate(((out / "eye_nav", q["drawnAs"]), (eye, q["frame"]))):
        img.paste(Image.open(e / "png" / f"{f}.png").convert("RGB").resize((tw, th)), (x0 + j * tw, y0 + cap))
      r = rows[q["name"]]
      note = (f"robot {100 * r['robot']:.0f} %" if name == "robot" else
              ", ".join(f"{t} {100 * a:.0f}->{100 * b:.0f} %" for t, (a, b) in r.items() if max(a, b) > 0.005))
      draw.text((x0 + 2, y0 + 2), f"{q['name']}: headline | {name}: {note}", fill="black", font=font)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    img.save(sheet)
    print(f"contact sheet: {len(picks)} pairs -> {sheet}")


def reference_set(out: pathlib.Path, name: str, dense: list[pathlib.Path]) -> None:
  """Today's matcher and planner on a smaller set (the plan's): each
  memory's map laid in the world as it was, then each query's `trials`
  before the change and after it, the same noise each time -- for the other
  robot, its returns split out as the served pair's are (`after`) and kept
  in the room's (`afterKept`) -- into OUT/set_NAME/reference.json."""
  from pluggybot.humanoid import model as hm
  dest = out / f"set_{name}"
  index = json.loads((dest / "index.json").read_text())
  rows = json.loads((dest / "truth.json").read_text())["queries"]
  extra = json.loads((dest / "set.json").read_text())
  m, d = pair_world()
  other = f"{OTHER}{hm.ROBOT_ROOT}"
  band_at, band_kept = lidar_at(m, d, drop=other), lidar_at(m, d)
  logs = read_logs(dense)
  result = {}
  for key in index["memories"]:
    t0 = time.time()
    if name == "moved":
      unchanged_world(m, d, extra["moves"])
    grid, planner, n = memory_map(m, d, band_at, logs, key)
    mem_xy = [tuple(e["pose"][:2]) for e in index["memories"][key]]
    print(f"set {name}, memory {key}: map from {n} scans in {time.time() - t0:.0f} s", flush=True)
    qs = [q for q in index["queries"] if q["memory"] == key]
    for q in qs:
      result[q["name"]] = {"before": trials(m, d, band_at, grid, planner, q, rows[q["name"]], mem_xy)}
    if name == "moved":
      changed_world(m, d, extra["moves"])
    for q in qs:
      tg = rows[q["name"]]
      if name == "robot":
        s = extra["spots"][q["name"]]
        stand_as(m, d, OTHER, s["pose"][0], s["pose"][1], math.radians(s["pose"][2]), s["floorZ"])
        result[q["name"]]["afterKept"] = trials(m, d, band_kept, grid, planner, q, tg, mem_xy)
      result[q["name"]]["after"] = trials(m, d, band_at, grid, planner, q, tg, mem_xy)
    print(f"set {name}, memory {key}: {len(qs)} queries in {time.time() - t0:.0f} s", flush=True)
  (dest / "reference.json").write_text(json.dumps({"queries": result}))
  fair = json.loads((dest / "fair.json").read_text())["queries"]
  res = {which: reference_figures({n: r[which] for n, r in result.items() if which in r}, rows, fair)
         for which in ("before", "after", "afterKept") if any(which in r for r in result.values())}
  (dest / "reference_scores.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


# ---- the scores (the plan's) ----------------------------------------------

#: Which of a model's predicted waypoints its deployment code steers toward
#: (navigate.py's --waypoint 2; OmniVLA's waypoint_select = 4).
STEERS_BY = {"gnm": 2, "vint": 2, "nomad": 2, "strnet": 2, "omnivla_edge": 4, "omnivla": 4}
PLACES = ("room", "hall", "doorway", "outdoors", "building 2")


def rank_correlation(a, b) -> float:
  """Spearman's rho of two sequences (ties share their mean rank); 0 when
  either is constant, which says nothing about order."""
  from scipy.stats import rankdata
  ra, rb = rankdata(a), rankdata(b)
  if ra.std() == 0 or rb.std() == 0:
    return 0.0
  return float(np.corrcoef(ra, rb)[0, 1])


def pick_right(d: np.ndarray, tg: dict, near: bool) -> bool:
  """Is the model's pick (its smallest distance; near: within the window
  round the right view nearest the query) a right view?"""
  lo, hi = tg["window"] if near else (0, len(d) - 1)
  return lo + int(np.argmin(d[lo:hi + 1])) in tg["right"]


def step_bearing_deg(ways: np.ndarray, k: int) -> float:
  """The bearing, deg (left positive), of waypoint `k` of the first sample
  (x forward, y left, as the models' frames are)."""
  x, y = float(ways[0, k, 0]), float(ways[0, k, 1])
  return math.degrees(math.atan2(y, x))


def score_one(d: np.ndarray | None, ways: np.ndarray | None, tg: dict, f: dict, k: int | None,
              line_deg: float | None = None) -> dict:
  """One query's scores (None where it does not count): recognition near and
  anywhere, its distance's rank correlation over the fair goals, and its
  step's error and rightness; `f` its fairness (`fair_of`). Beside the bars,
  chosen after their results: where the path ends (its last waypoint, of the
  first sample) against `line_deg`, the straight line to the target's pose
  (a path that eases into a turn steers by a waypoint that shows a part of
  it)."""
  out: dict = {}
  if d is not None:
    out["near"], out["anywhere"] = pick_right(d, tg, True), pick_right(d, tg, False)
    goal_m = dict(zip(tg["goals"], tg["goalM"]))
    reached = [g for g in tg["goals"] if goal_m[g] is not None]
    if len(reached) >= MIN_GOALS:  # beside: every goal with a way to it
      out["rho"] = rank_correlation([d[g] for g in reached], [goal_m[g] for g in reached])
    if f["distance"]:  # the bars': the goals that share a thing with the query
      out["rhoFair"] = rank_correlation([d[g] for g in f["goals"]], [goal_m[g] for g in f["goals"]])
  if ways is not None and k is not None and tg["targetBearingDeg"] is not None:
    err = abs(wrap_deg(step_bearing_deg(ways, k) - tg["targetBearingDeg"]))
    out["stepErrDeg"], out["step"] = err, err <= STEP_DEG
    out["turning"] = abs(tg["targetBearingDeg"]) > STEP_DEG
    if line_deg is not None:
      end = abs(wrap_deg(step_bearing_deg(ways, ways.shape[1] - 1) - line_deg))
      out["endErrDeg"], out["end"] = end, end <= STEP_DEG
  return out


def target_lines(index: dict, rows: dict) -> dict[str, float]:
  """Each query's straight line to its target's remembered pose, deg off its
  heading (left positive)."""
  mem = {k: np.array([e["pose"] for e in v]) for k, v in index["memories"].items()}
  out = {}
  for q in index["queries"]:
    tg = rows.get(q["name"])
    if tg is not None and tg.get("target") is not None:
      px, py = mem[q["memory"]][tg["target"]][:2]
      x, y, th = q["pose"]
      out[q["name"]] = wrap_deg(math.degrees(math.atan2(py - y, px - x) - th))
  return out


def summarise(rows: list[dict]) -> dict:
  """A set of queries' scores: shares right, the median rho, counts."""
  def share(key, keep=lambda r: True):
    v = [r[key] for r in rows if key in r and keep(r)]
    return (float(np.mean(v)) if v else None), len(v)
  near, n_near = share("near")
  anywhere, _ = share("anywhere")
  step, n_step = share("step")
  turn, n_turn = share("step", lambda r: r.get("turning"))
  end, _ = share("end")
  end_turn, _ = share("end", lambda r: r.get("turning"))
  rhos = [r["rho"] for r in rows if "rho" in r]
  return {"near": near, "anywhere": anywhere, "recognitionN": n_near,
          "rhoMedian": float(np.median(rhos)) if rhos else None, "distanceN": len(rhos),
          "step": step, "directionN": n_step, "turning": turn, "turningN": n_turn,
          "end": end, "endTurning": end_turn}


def score(out: pathlib.Path, preds: pathlib.Path, models: list[str]) -> dict:
  """Every model's scores over the fair queries (the bars' set) and over
  every query with a right view (beside), by type of place, into
  PREDS/scores.json and PREDS/scores.md."""
  rows = json.loads((out / "truth.json").read_text())["queries"]
  fair = json.loads((out / "fair.json").read_text())["queries"]
  to_target = target_lines(json.loads((out / "index.json").read_text()), rows)
  result = {}
  for model in models:
    z = np.load(preds / f"{model}.npz")
    have = {n[3:] for n in z.files if n.startswith("d__")} | {n[3:] for n in z.files if n.startswith("w__")}
    per_fair, per_all = [], []
    for name in sorted(have):
      tg, f = rows.get(name), fair.get(name)
      if tg is None or f is None:
        continue
      d = z[f"d__{name}"] if f"d__{name}" in z.files else None
      w = z[f"w__{name}"] if f"w__{name}" in z.files else None
      s = score_one(d, w, tg, f, STEERS_BY.get(model), to_target.get(name)) | {"place": f["place"], "name": name}
      per_all.append(s)
      fs = {"place": f["place"], "name": name}
      if f["recognition"] and "near" in s:
        fs["near"], fs["anywhere"] = s["near"], s["anywhere"]
      if "rhoFair" in s:
        fs["rho"] = s["rhoFair"]
      if f["direction"] and "step" in s:
        fs["step"], fs["turning"], fs["stepErrDeg"] = s["step"], s["turning"], s["stepErrDeg"]
        if "end" in s:
          fs["end"], fs["endErrDeg"] = s["end"], s["endErrDeg"]
      per_fair.append(fs)
    result[model] = {
      "fair": {p: summarise([r for r in per_fair if p in ("all", r["place"])]) for p in ("all",) + PLACES},
      "every": {p: summarise([r for r in per_all if p in ("all", r["place"])]) for p in ("all",) + PLACES},
      "queries": per_fair}
  (preds / "scores.json").write_text(json.dumps(result))
  pct = lambda v: "" if v is None else f"{100 * v:.0f} %"  # noqa: E731
  num = lambda v: "" if v is None else f"{v:.2f}"  # noqa: E731
  lines = ["| model | set | recognition near | anywhere | distance: median rho | direction | at turns "
           "| beside: path's end | at turns |", "|---|---|---|---|---|---|---|---|---|"]
  for model, r in result.items():
    for which in ("fair", "every"):
      a = r[which]["all"]
      lines.append(f"| {model} | {which} | {pct(a['near'])} ({a['recognitionN']}) | {pct(a['anywhere'])} | "
                   f"{num(a['rhoMedian'])} ({a['distanceN']}) | {pct(a['step'])} ({a['directionN']}) | "
                   f"{pct(a['turning'])} ({a['turningN']}) | {pct(a['end'])} | {pct(a['endTurning'])} |")
  lines += ["", "By type of place, over the fair queries: recognition near (queries) / median rho (queries) / "
            "direction (queries)", "", "| model | " + " | ".join(PLACES) + " |", "|---|" + "---|" * len(PLACES)]
  for model, r in result.items():
    cells = []
    for p in PLACES:
      a = r["fair"][p]
      cells.append(f"{pct(a['near'])} ({a['recognitionN']}) / {num(a['rhoMedian'])} ({a['distanceN']}) / "
                   f"{pct(a['step'])} ({a['directionN']})")
    lines.append(f"| {model} | " + " | ".join(cells) + " |")
  (preds / "scores.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  return result


def paired(base: list[dict], changed: list[dict], key: str) -> dict:
  """One score on the same queries before and after a change: each side's
  share right, and how many went right to wrong (`lost`) and back
  (`gained`); `base`, `changed`: `score`'s fair rows."""
  was = {r["name"]: r[key] for r in base if key in r}
  now = {r["name"]: r[key] for r in changed if key in r}
  both = sorted(set(was) & set(now))
  if not both:
    return {"n": 0}
  return {"n": len(both), "before": float(np.mean([was[n] for n in both])),
          "after": float(np.mean([now[n] for n in both])),
          "lost": sum(was[n] and not now[n] for n in both), "gained": sum(now[n] and not was[n] for n in both)}


def compare(preds: pathlib.Path, against: pathlib.Path) -> dict:
  """A smaller set's scores beside the headline's on the same queries, into
  PREDS/compare.json and PREDS/compare.md: recognition (near, anywhere) and
  direction paired query by query (`paired`), distance as each side's
  median rho over the queries fair for it on both."""
  base, changed = (json.loads((p / "scores.json").read_text()) for p in (against, preds))
  out, lines = {}, ["| model | near: before → after (lost, gained) | anywhere | median rho | direction "
                    "| beside: path's end |", "|---|---|---|---|---|---|"]
  for model in [m for m in changed if m in base]:
    b, c = base[model]["queries"], changed[model]["queries"]
    r = {k: paired(b, c, k) for k in ("near", "anywhere", "step", "end")}
    was = {q["name"]: q["rho"] for q in b if "rho" in q}
    now = {q["name"]: q["rho"] for q in c if "rho" in q}
    both = sorted(set(was) & set(now))
    r["rho"] = {"n": len(both), "before": float(np.median([was[n] for n in both])) if both else None,
                "after": float(np.median([now[n] for n in both])) if both else None}
    out[model] = r

    def cell(p):
      if not p["n"]:
        return ""
      return f"{100 * p['before']:.0f} → {100 * p['after']:.0f} % ({p['lost']}, {p['gained']}; {p['n']})"
    rho = r["rho"]
    rho_cell = f"{rho['before']:.2f} → {rho['after']:.2f} ({rho['n']})" if rho["n"] else ""
    lines.append(f"| {model} | {cell(r['near'])} | {cell(r['anywhere'])} | {rho_cell} | {cell(r['step'])} "
                 f"| {cell(r['end'])} |")
  (preds / "compare.json").write_text(json.dumps(out, indent=1))
  (preds / "compare.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  return out


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--views", action="store_true")
  ap.add_argument("--truth", action="store_true")
  ap.add_argument("--fair", action="store_true")
  ap.add_argument("--dense", help="the flights' dense logs, comma-separated")
  ap.add_argument("--out", type=pathlib.Path)
  ap.add_argument("--eye", type=pathlib.Path, help="the eye's pictures of the queries and the memories")
  ap.add_argument("--sheet", type=pathlib.Path, help="where --fair draws its contact sheet")
  ap.add_argument("--score", type=pathlib.Path, help="the models' predictions (MODEL.npz), scored into it")
  ap.add_argument("--models", default="gnm,vint,nomad,strnet,omnivla_edge,omnivla,megaloc,eigenplaces")
  ap.add_argument("--reference", action="store_true", help="today's matcher and planner at the fair queries")
  ap.add_argument("--only", type=int, default=0, help="--reference on the first so many queries a memory (a check)")
  ap.add_argument("--robot-set", action="store_true", help="the other robot in sight: OUT/set_robot, views_robot.json")
  ap.add_argument("--lens-sets", action="store_true", help="lit and wide: OUT/set_lit, OUT/set_wide")
  ap.add_argument("--check-set", choices=["robot", "moved"], help="a smaller set's pictures, before any model")
  ap.add_argument("--moved-set", action="store_true", help="something moved: OUT/set_moved, views_moved.json")
  ap.add_argument("--reference-set", choices=["robot", "moved"], help="today's matcher on a smaller set")
  ap.add_argument("--compare", type=pathlib.Path, help="a smaller set's scored predictions, beside --against's")
  ap.add_argument("--against", type=pathlib.Path, help="the headline's scored predictions, for --compare")
  a = ap.parse_args()
  if a.compare:
    compare(a.compare, a.against)
    return 0
  if a.score:
    score(a.out, a.score, [m for m in a.models.split(",") if (a.score / f"{m}.npz").exists()])
    return 0
  if a.reference:
    reference(a.out, [pathlib.Path(p) for p in a.dense.split(",")], a.only)
    score_reference(a.out)
    return 0
  if a.robot_set:
    robot_set(a.out)
    return 0
  if a.lens_sets:
    lens_sets(a.out)
    return 0
  if a.check_set:
    check_set(a.out, a.check_set, a.sheet)
    return 0
  if a.moved_set:
    moved_set(a.out)
    return 0
  if a.reference_set:
    reference_set(a.out, a.reference_set, [pathlib.Path(p) for p in a.dense.split(",")])
    return 0
  if a.views:
    views([pathlib.Path(p) for p in a.dense.split(",")], a.out)
    return 0
  if a.truth:
    truth(a.out)
    return 0
  if a.fair:
    fair(a.out, a.eye, a.sheet)
    return 0
  ap.print_help()
  return 1


if __name__ == "__main__":
  sys.exit(main())
