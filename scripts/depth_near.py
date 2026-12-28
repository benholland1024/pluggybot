"""#816 round 2, Part A: the colour camera's near field, read from the three.js
batch's pictures and the models' predictions (`depth_path.py`'s ROOT), with
no pod.

`--d435 ROOT`: the D435's simulated frame at every pose and facing, as the
robot standing there takes it (MuJoCo's casts with its noise, shadow and
range gate): ROOT/d435/<pose>.npz, the reference the near field is held to.

`--phantoms ROOT --flight F`: where each model's invented surfaces come from.
An invented surface is a bearing the camera's true depth shows nothing on
within 3 m and the model shows one; it is traced back to the pixels the
model's reading stands on, and those pixels' TRUE depth says what is there:
open floor, a rug, the street, something seen through a doorway, a far wall
pulled near, or nothing (the sky). Written to ROOT/near/phantoms_F.json.

`--rules ROOT --flight F`: every candidate rule (`RULES`) scored on F's
poses. The rule is FIXED on Luca's poses alone and scored once on Rowan's.

`--score ROOT --flight F --rule NAME`: the near field under one rule: bar 1
and the third bar (invented surfaces within 3 m) over the fair colour views,
the views the fairness rule set apart, and the practical measure -- the
walking corridor in the views that face ahead -- beside the D435, the LIDAR
and the camera's true depth.

THE CORRIDOR (the plan Ben approved, 2026-12-21): the robot's width straight
ahead out to `CORRIDOR_M` from its middle, from `LOW_Z`[0] to `LOW_Z`[1] over
the floor -- the heights the D435's layer counts (`HumanoidMission._fold_low`).
Read in `STRIPS` strips across its width, each strip's nearest by the band's
robust rule; the view's reading is the nearest strip. SEEN IN TIME: when the
true depth reads the corridor within `CORRIDOR_M`, the model reads it no more
than `SEEN_SLACK_M` further. NOTHING INVENTED: when the true depth reads
nothing in it within `EMPTY_M`, the model reads nothing within `CORRIDOR_M`.
"""

import argparse
import json
import math
import pathlib
import sys
import zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import depth_path as dp  # noqa: E402
import depth_score as ds  # noqa: E402
from depth_spike import from_mm  # noqa: E402

W, H = dp.W, dp.H
#: The walking corridor: half the robot's width with its hands hanging
#: (`HumanoidMission.FRONT_HALF_M`), out to 1 m from its middle, between a
#: foot's clearance and just under the LIDAR (`mission.LOW_MIN_Z`,
#: `LOW_MAX_Z`); pinned to those in `tests/test_depth_near.py`.
CORRIDOR_HALF_M, CORRIDOR_M, EMPTY_M = 0.27, 1.0, 1.1
LOW_Z = (0.08, 1.35)
SEEN_SLACK_M = 0.10
STRIPS = 10
#: The third bar (the plan): invented surfaces on at most this share of the
#: bearings the true depth shows nothing on within 3 m (or the D435's rate).
PHANTOM_BAR = 0.02
#: The near field's distance bins for the breakdown, m.
NEAR_BINS_M = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))

#: The candidate rules against invented surfaces. `lo`: the band's lower
#: edge over the floor, m (the batch's 0.15); `span_m`: the height the points
#: a reading stands on must span, unless their middle stands `span_above` or
#: higher (a table's top is flat); `up_deg`: points whose surface faces
#: within this of straight up are left out; `own_floor`: heights from a floor
#: plane fitted to the model's own points, never the robot's model of itself.
RULES = {
  "none": {},
  "lo20": {"lo": 0.20},
  "lo25": {"lo": 0.25},
  "lo30": {"lo": 0.30},
  "span05": {"span_m": 0.05, "span_above": 0.5},
  "span10": {"span_m": 0.10, "span_above": 0.5},
  "span20": {"span_m": 0.20, "span_above": 0.5},
  "up30": {"up_deg": 30.0},
  "up45": {"up_deg": 45.0},
  "up60": {"up_deg": 60.0},
  "own": {"own_floor": True},
  "own_up45": {"own_floor": True, "up_deg": 45.0},
  "own_span10": {"own_floor": True, "span_m": 0.10, "span_above": 0.5},
  "up45_span10": {"up_deg": 45.0, "span_m": 0.10, "span_above": 0.5},
  "edge05": {"edge": 0.05},
  "edge10": {"edge": 0.10},
  "edge05_up45": {"edge": 0.05, "up_deg": 45.0},
  "edge05_span10": {"edge": 0.05, "span_m": 0.10, "span_above": 0.5},
  "edge05_own_up45": {"edge": 0.05, "own_floor": True, "up_deg": 45.0},
}
DEFAULT_RULE = {"lo": ds.BAND_M[0], "span_m": 0.0, "span_above": None, "up_deg": None, "own_floor": False,
                "edge": None}
#: The normals' step, px: a central difference this far each way; and the
#: edge rule's: a pixel whose depth parts from a neighbour's this far away by
#: more than `edge` of its own is left out (a model blends the near and the
#: far across an edge: a door's jamb and the room beyond).
NORMAL_STEP, EDGE_STEP = 3, 2
#: The own-floor plane: its inlier tolerance, m, the height off the robot's
#: own floor a candidate may stand, m, and the fewest inliers (a share).
OWN_TOL_M, OWN_NEAR_M, OWN_MIN_SHARE, OWN_ITERS = 0.03, 0.30, 0.15, 200


def rule_of(name_or_json: str) -> dict:
  r = dict(DEFAULT_RULE)
  r.update(RULES[name_or_json] if name_or_json in RULES else json.loads(name_or_json))
  return r


# ---- the robust nearest, kept with what it stands on -----------------------

def nearest(r: np.ndarray, group: np.ndarray, n: int) -> tuple[np.ndarray, list]:
  """Per group the robust nearest of `r` (`depth_score.band`'s rule: the 2nd
  percentile, the median within 10 cm of it, `MIN_POINTS` behind it), NaN
  none; and the indices (into `r`) of the points each stands on."""
  out = np.full(n, np.nan)
  win: list = [None] * n
  if not len(r):
    return out, win
  order = np.lexsort((r, group))
  g, rs = group[order], r[order]
  starts = np.searchsorted(g, np.arange(n), side="left")
  ends = np.searchsorted(g, np.arange(n), side="right")
  for k in np.flatnonzero(ends - starts >= ds.MIN_POINTS):
    rr = rs[starts[k]:ends[k]]
    ref = np.percentile(rr, ds.NEAR_PCT) if len(rr) >= 20 else rr[0]
    m = rr <= ref + ds.NEAR_WINDOW_M
    if m.sum() >= ds.MIN_POINTS:
      out[k] = float(np.median(rr[m]))
      win[k] = order[starts[k]:ends[k]][m]
  return out, win


def normals_of(P: np.ndarray, s: int = NORMAL_STEP) -> np.ndarray:
  """Each pixel's surface normal off a grid of world points (central
  differences `s` px each way), NaN where a neighbour is missing."""
  N = np.full_like(P, np.nan)
  du = P[s:-s, 2 * s:] - P[s:-s, :-2 * s]
  dv = P[2 * s:, s:-s] - P[:-2 * s, s:-s]
  n = np.cross(du, dv)
  with np.errstate(invalid="ignore", divide="ignore"):
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
  N[s:-s, s:-s] = n
  return N


def edge_ratio(depth: np.ndarray, s: int = EDGE_STEP) -> np.ndarray:
  """Each pixel's largest relative depth step to its four neighbours `s` px
  away (NaN where a neighbour is missing counts as an edge)."""
  out = np.zeros_like(depth)
  for dy, dx in ((s, 0), (-s, 0), (0, s), (0, -s)):
    nb = np.full_like(depth, np.nan)
    ys = slice(max(dy, 0), depth.shape[0] + min(dy, 0))
    yd = slice(max(-dy, 0), depth.shape[0] + min(-dy, 0))
    xs = slice(max(dx, 0), depth.shape[1] + min(dx, 0))
    xd = slice(max(-dx, 0), depth.shape[1] + min(-dx, 0))
    nb[yd, xd] = depth[ys, xs]
    with np.errstate(invalid="ignore", divide="ignore"):
      r = np.abs(nb - depth) / depth
    out = np.fmax(out, np.where(np.isfinite(r), r, np.inf))
  return out


def own_floor(P: np.ndarray, zf: np.ndarray, floor_z: float, rng: np.random.Generator):
  """A floor plane z = a x + b y + c fitted (RANSAC) to the model's own
  points in the picture's lower part where the floor would be, standing
  within `OWN_NEAR_M` of the robot's floor; None if too few agree."""
  rows = slice(int(H * (1 - ds.FLOOR_ROWS)), H)
  p = P[rows][np.isfinite(zf[rows])]
  p = p[np.all(np.isfinite(p), axis=1)]
  p = p[np.abs(p[:, 2] - floor_z) < OWN_NEAR_M]
  if len(p) < 500:
    return None
  p = p[rng.choice(len(p), size=min(len(p), 20000), replace=False)]
  A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
  best, best_n = None, 0
  for _ in range(OWN_ITERS):
    i = rng.choice(len(p), size=3, replace=False)
    try:
      sol = np.linalg.solve(A[i], p[i, 2])
    except np.linalg.LinAlgError:
      continue
    n = int((np.abs(A @ sol - p[:, 2]) < OWN_TOL_M).sum())
    if n > best_n:
      best, best_n = sol, n
  if best is None or best_n < OWN_MIN_SHARE * len(p):
    return None
  inl = np.abs(A @ best - p[:, 2]) < OWN_TOL_M
  sol, *_ = np.linalg.lstsq(A[inl], p[inl, 2], rcond=None)
  return sol


def heights(p: np.ndarray, floor_z: float, plane) -> np.ndarray:
  if plane is None:
    return p[:, 2] - floor_z
  return p[:, 2] - (plane[0] * p[:, 0] + plane[1] * p[:, 1] + plane[2])


def keep_mask(p, z, r, rule, normals_flat, lo=None, hi=None, edge_flat=None):
  """Which points the band (or the corridor) may read under `rule`."""
  lo = rule["lo"] if lo is None else lo
  hi = ds.BAND_M[1] if hi is None else hi
  keep = (z >= lo + ds.BAND_RISE * r) & (z <= hi)
  if rule.get("up_deg") and normals_flat is not None:
    keep &= ~(np.abs(normals_flat[:, 2]) >= math.cos(math.radians(rule["up_deg"])))
  if rule.get("edge") and edge_flat is not None:
    keep &= edge_flat <= rule["edge"]
  return keep


def span_drop(band: np.ndarray, win: list, z: np.ndarray, rule: dict) -> np.ndarray:
  """A reading whose points span less than `span_m` of height is dropped,
  unless their middle stands `span_above` or higher."""
  if not rule.get("span_m"):
    return band
  out = band.copy()
  for k, w in enumerate(win):
    if w is None:
      continue
    zz = z[w]
    if zz.max() - zz.min() < rule["span_m"] and not (rule.get("span_above") is not None
                                                      and np.median(zz) >= rule["span_above"]):
      out[k] = np.nan
      win[k] = None
  return out


def band_of(P: np.ndarray, origin, yaw: float, floor_z: float, rule: dict, normals=None, plane=None,
            max_range: float = dp.MAX_RANGE_M, edges=None):
  """World points (h, w, 3) to the band under `rule`, as `depth_score.band`
  with the rule's lower edge, normals and floor; and, per bearing, the
  flattened pixel indices its reading stands on."""
  flat = P.reshape(-1, 3)
  idx = np.flatnonzero(np.all(np.isfinite(flat), axis=1))
  p = flat[idx]
  v = p[:, :2] - np.asarray(origin)[:2]
  r = np.hypot(v[:, 0], v[:, 1])
  b = ds.bins_of(np.arctan2(v[:, 1], v[:, 0]) - yaw)
  z = heights(p, floor_z, plane)
  nf = None if normals is None else normals.reshape(-1, 3)[idx]
  ef = None if edges is None else edges.reshape(-1)[idx]
  keep = keep_mask(p, z, r, rule, nf, edge_flat=ef) & (r < max_range)
  band, win = nearest(r[keep], b[keep], ds.BEARINGS)
  band = span_drop(band, win, z[keep], rule)
  kidx = idx[keep]
  return band, [None if w is None else kidx[w] for w in win]


def corridor_of(p: np.ndarray, pelvis, yaw: float, floor_z: float, rule: dict | None = None,
                normals_flat=None, plane=None, lo: float = LOW_Z[0], edge_flat=None) -> float:
  """The corridor's reading off points (n, 3): how far ahead of the robot's
  middle the nearest strip's surface lies, m (inf none, out to `EMPTY_M` +
  the window)."""
  ok = np.all(np.isfinite(p), axis=1)
  p = p[ok]
  nf = None if normals_flat is None else normals_flat[ok]
  ef = None if edge_flat is None else edge_flat[ok]
  c, s_ = math.cos(yaw), math.sin(yaw)
  dx, dy = p[:, 0] - pelvis[0], p[:, 1] - pelvis[1]
  ahead, left = c * dx + s_ * dy, -s_ * dx + c * dy
  z = heights(p, floor_z, plane)
  inside = (ahead > 0.0) & (ahead <= EMPTY_M + ds.NEAR_WINDOW_M) & (np.abs(left) <= CORRIDOR_HALF_M)
  rr = dict(DEFAULT_RULE) if rule is None else rule
  # the corridor's heights, the rule's normals; its rise is the band's, from the robot
  keep = inside & (z >= lo) & (z <= LOW_Z[1])
  if rr.get("up_deg") and nf is not None:
    keep &= ~(np.abs(nf[:, 2]) >= math.cos(math.radians(rr["up_deg"])))
  if rr.get("edge") and ef is not None:
    keep &= ef <= rr["edge"]
  strip = np.clip(((left + CORRIDOR_HALF_M) / (2 * CORRIDOR_HALF_M) * STRIPS).astype(np.int64), 0, STRIPS - 1)
  near, win = nearest(ahead[keep], strip[keep], STRIPS)
  near = span_drop(near, win, z[keep], rr)
  return float(np.nanmin(near)) if np.isfinite(near).any() else math.inf


class Geom:
  """One view's points under one model, measured once for every rule: each
  finite point's range and bearing from the band's origin and its height over
  the floor (and over the model's own floor), its normal's upward part and
  its edge ratio; and the points within the corridor's reach, with how far
  ahead each lies and its strip. `band` and `corridor` then give exactly what
  `band_of` and `corridor_of` give, without measuring the picture again."""

  def __init__(self, P: np.ndarray, origin, yaw: float, floor_z: float, pelvis, normals=None, edges=None,
               plane=None):
    flat = P.reshape(-1, 3)
    self.idx = np.flatnonzero(np.all(np.isfinite(flat), axis=1))
    p = flat[self.idx]
    v = p[:, :2] - np.asarray(origin)[:2]
    self.r = np.hypot(v[:, 0], v[:, 1])
    self.b = ds.bins_of(np.arctan2(v[:, 1], v[:, 0]) - yaw)
    self.z = heights(p, floor_z, None)
    self.zp = None if plane is None else heights(p, floor_z, plane)
    self.nz = None if normals is None else normals.reshape(-1, 3)[self.idx][:, 2]
    self.e = None if edges is None else edges.reshape(-1)[self.idx]
    c, s_ = math.cos(yaw), math.sin(yaw)
    dx, dy = p[:, 0] - pelvis[0], p[:, 1] - pelvis[1]
    ahead, left = c * dx + s_ * dy, -s_ * dx + c * dy
    self.ci = np.flatnonzero((ahead > 0.0) & (ahead <= EMPTY_M + ds.NEAR_WINDOW_M)
                             & (np.abs(left) <= CORRIDOR_HALF_M))
    self.c_ahead = ahead[self.ci]
    self.c_strip = np.clip(((left[self.ci] + CORRIDOR_HALF_M) / (2 * CORRIDOR_HALF_M) * STRIPS).astype(np.int64),
                           0, STRIPS - 1)

  def _masks(self, rule: dict, sel=None) -> np.ndarray:
    keep = np.ones(len(self.idx) if sel is None else len(sel), dtype=bool)
    if rule.get("up_deg") and self.nz is not None:
      nz = self.nz if sel is None else self.nz[sel]
      keep &= ~(np.abs(nz) >= math.cos(math.radians(rule["up_deg"])))
    if rule.get("edge") and self.e is not None:
      keep &= (self.e if sel is None else self.e[sel]) <= rule["edge"]
    return keep

  def band(self, rule: dict, max_range: float = dp.MAX_RANGE_M):
    """`band_of`'s band and the flattened pixel indices each reading stands on."""
    z = self.zp if rule.get("own_floor") and self.zp is not None else self.z
    keep = (z >= rule["lo"] + ds.BAND_RISE * self.r) & (z <= ds.BAND_M[1]) & self._masks(rule) \
        & (self.r < max_range)
    band, win = nearest(self.r[keep], self.b[keep], ds.BEARINGS)
    band = span_drop(band, win, z[keep], rule)
    kidx = self.idx[keep]
    return band, [None if w is None else kidx[w] for w in win]

  def corridor(self, rule: dict, lo: float = LOW_Z[0]) -> float:
    """`corridor_of`'s reading."""
    z = (self.zp if rule.get("own_floor") and self.zp is not None else self.z)[self.ci]
    keep = (z >= lo) & (z <= LOW_Z[1]) & self._masks(rule, self.ci)
    near, win = nearest(self.c_ahead[keep], self.c_strip[keep], STRIPS)
    near = span_drop(near, win, z[keep], rule)
    return float(np.nanmin(near)) if np.isfinite(near).any() else math.inf


# ---- the D435's frame at the batch's poses ---------------------------------

def d435(root: pathlib.Path, only: list[str] | None = None) -> None:
  """The D435's simulated frame at each pose and facing, the robot standing
  there with its waist turned (`depth_spike.path`'s stand): its axial depth,
  and its depth imager's true pose to lay it in the world."""
  from depth_spike import FACINGS, _cam, _stand, _turn_waist, _world
  from pluggybot.perception.depth import UNCULLED, DepthCamera
  from pluggybot.robot import FIRST
  meta = json.loads((root / "truth" / "poses.json").read_text())
  out = root / "d435"
  out.mkdir(exist_ok=True)
  m, d = _world()
  for p in meta["poses"]:
    if only and p["name"] not in only:
      continue
    arrays = {}
    for facing, deg in FACINGS.items():
      _stand(m, d, p["x"], p["y"], p["yaw"], p["floorZ"])
      _turn_waist(m, d, deg)
      dc = DepthCamera(m, FIRST, mount="body", seed=zlib.crc32(f"{p['name']}/{facing}".encode()), reach=UNCULLED)
      frame = dc.frame(d, joints={"waist_yaw": math.radians(deg)})
      # ...and its own true depth: the same casts with no noise, dropout or shadow
      tc = DepthCamera(m, FIRST, mount="body", seed=0, reach=UNCULLED, noise_k=0.0, dropout=0.0, baseline=0.0)
      true = tc.frame(d, joints={"waist_yaw": math.radians(deg)})
      cam = _cam(m, d, FIRST.el("depth_eye"))
      arrays[f"z_{facing}"] = frame.z.astype(np.float32)
      arrays[f"t_{facing}"] = true.z.astype(np.float32)
      for k in ("pos", "forward", "up", "right"):
        arrays[f"{k}_{facing}"] = np.asarray(cam[k], dtype=float)
      arrays["dirs"], arrays["axial"] = dc._dirs_cam, dc._axial
    np.savez_compressed(out / f"{p['name']}.npz", **arrays)
    print(p["name"], flush=True)


def d435_world(npz, facing: str, which: str = "z") -> np.ndarray:
  """A facing's D435 frame (`which` 'z') or its own true depth ('t') as
  world points (n, 3), NaN where invalid."""
  cam = {k: npz[f"{k}_{facing}"] for k in ("pos", "forward", "up", "right")}
  return ds.d435_points({"d435_z": npz[f"{which}_{facing}"], "d435_dirs": npz["dirs"], "d435_axial": npz["axial"]},
                        cam)


# ---- one view: the model's points, the truth's, and what each band stands on

class Truth:
  """A view's truth: the three.js depth as world points, each pixel's kind
  and floor sort, and whether it is seen through a doorway."""

  def __init__(self, root, p, view, camj, kinds, subs, doorways):
    name = f"{p['name']}__{view}"
    cam, K = p["views"][view], camj[view]
    self.z = from_mm(dp.load_u16(root / "eye" / "depth" / f"{name}.u16.gz"))
    self.P = ds.world_points(self.z, cam, K)
    lab = dp.load_u16(root / "eye" / "label" / f"{name}.u16.gz")
    lab = np.minimum(lab, len(kinds) - 1)
    self.kind = kinds[lab]
    self.sub = subs[lab]
    self.door = dp.doorway_mask(cam, K, self.z, doorways, p["floorZ"])


def sub_table(labels: list[dict], kinds: np.ndarray) -> np.ndarray:
  """Each label's floor sort: 0 not floor, else `FLOOR_SORTS`' index."""
  out = np.zeros(len(kinds), dtype=np.uint8)
  for e in labels:
    if dp.KINDS[kinds[e["id"]]] != "floor":
      continue
    mesh, hint = (e["mesh"] or "").lower(), e.get("hint")
    sort = ("rug" if "rug" in mesh else "street" if hint in ("street", "sidewalk")
            else "plate" if hint == "floor_plate" else "ground" if hint == "ground" or e["top"] == "world"
            else "floor")
    out[e["id"]] = FLOOR_SORTS.index(sort)
  return out


FLOOR_SORTS = ("", "floor", "rug", "street", "plate", "ground")
CAUSES = ("floor lifted", "through a doorway", "far pulled near", "above the band", "sky", "other")


def cause_of(truth: Truth, w: np.ndarray, origin, floor_z: float, lo: float) -> tuple[str, str]:
  """What the pixels an invented reading stands on truly show: its cause,
  and the floor's sort (or the far thing's kind)."""
  z = truth.z.reshape(-1)[w]
  if np.mean(~np.isfinite(z)) > 0.5:
    return "sky", ""
  P = truth.P.reshape(-1, 3)[w]
  ok = np.isfinite(z)
  hz = np.median(P[ok, 2] - floor_z)
  rt = np.median(np.hypot(P[ok, 0] - origin[0], P[ok, 1] - origin[1]))
  if np.mean(truth.door.reshape(-1)[w]) > 0.5:
    return "through a doorway", ""
  if hz < lo:
    sub = np.bincount(truth.sub.reshape(-1)[w][ok], minlength=len(FLOOR_SORTS))
    sub[0] = 0
    return "floor lifted", FLOOR_SORTS[int(sub.argmax())] if sub.any() else dp.KINDS[
      int(np.bincount(truth.kind.reshape(-1)[w][ok]).argmax())]
  if hz > ds.BAND_M[1]:
    return "above the band", ""
  if rt > ds.WITHIN_M + ds.NEAR_WINDOW_M:
    return "far pulled near", dp.KINDS[int(np.bincount(truth.kind.reshape(-1)[w][ok]).argmax())]
  return "other", ""


def model_depth(root, p, view, camj, model, mdir, var, fit):
  """A model variant's metric depth in one view, as `depth_path.model_bands`
  makes it (the same fit, the same stream); None where it has none."""
  f = pathlib.Path(mdir) / f"{p['name']}__{view}.npz"
  if not f.exists():
    return None
  pred = np.asarray(np.load(f)["depth"], dtype=np.float32).astype(float)
  if fit:
    zf = ds.floor_depth(p["views"][view], camj[view], W, H, p["floorZ"])
    pred = ds.floor_fit(pred, zf, fit, ds.fit_rng(model + var, view, p["name"]))
    if pred is None:
      return np.full((H, W), np.nan)
  return pred


def keys_of(models: dict, want: list[str] | None) -> list[tuple]:
  """(key, model, dir, variant, fit) for every model variant, or those in `want`."""
  out = []
  for model, (mdir, info) in models.items():
    for var, fit in dp.variants(info):
      key = f"{model}{'' if var == 'raw' else var}"
      if not want or key in want:
        out.append((key, model, mdir, var, fit))
  return out


def view_job(args) -> dict:
  """One pose's colour views (and the nav's facing ahead, for the corridor):
  every model variant under every rule asked -- the band against the truth
  by bin, the corridor, and each invented reading's cause."""
  root, p, camj, chk, models, want, rules, cams, trace = args
  root = pathlib.Path(root)
  tb = np.load(root / "bands" / f"{p['name']}.npz")
  origin = tb["origin"]
  meta_l = _LABELS[0]
  dz = np.load(root / "d435" / f"{p['name']}.npz") if (root / "d435" / f"{p['name']}.npz").exists() else None
  npz = np.load(root / "truth" / f"{p['name']}.npz")
  out = {"views": {}}
  for view in p["views"]:
    cam_name, facing = view.split("_")
    if cam_name not in cams:
      continue
    name = f"{p['name']}__{view}"
    truth = Truth(root, p, view, camj, meta_l["kinds"], meta_l["subs"], meta_l["doorways"])
    row = {"fair": chk[name]["fair"], "fairSized": chk[name].get("fairSized"), "mismatched": chk[name]["mismatched"],
           "facing": facing, "cam": cam_name,
           "bins": {}, "corr": {}, "corr15": {}, "phantoms": {}}
    t3 = tb[f"three_{view}"]
    seen = tb[f"seen_{view}"]
    # the references: the truth's own corridor, the D435's, the LIDAR's
    tflat = truth.P.reshape(-1, 3)
    row["corr"]["truth"] = corridor_of(tflat, p["pelvis"], p["yaw"], p["floorZ"])
    row["corr15"]["truth"] = corridor_of(tflat, p["pelvis"], p["yaw"], p["floorZ"], lo=ds.BAND_M[0])
    if cam_name == "color" and dz is not None:
      dpts = d435_world(dz, facing)
      dband, _ = ds.band(dpts, origin, p["yaw"], p["floorZ"], max_range=dp.MAX_RANGE_M)
      row["bins"]["d435"] = dp.compare_bins(dband, t3, seen)
      if f"t_{facing}" in dz.files:
        # ...and against its own true depth, from its own place: what it invents itself
        tband, tseen = ds.band(d435_world(dz, facing, "t"), origin, p["yaw"], p["floorZ"], max_range=dp.MAX_RANGE_M)
        row["bins"]["d435_own"] = dp.compare_bins(dband, tband, tseen)
      row["corr"]["d435"] = corridor_of(dpts, p["pelvis"], p["yaw"], p["floorZ"])
      row["corr15"]["d435"] = corridor_of(dpts, p["pelvis"], p["yaw"], p["floorZ"], lo=ds.BAND_M[0])
    la, lr = np.asarray(npz["lidar_angles"], dtype=float), np.asarray(npz["lidar_ranges"], dtype=float)
    lo_ = np.asarray(npz["lidar_origin"], dtype=float)
    surf = lr < 8.0 - 1e-6
    c, s_ = math.cos(p["yaw"]), math.sin(p["yaw"])
    lx = p["pelvis"][0] + c * lo_[0] - s_ * lo_[1] + lr[surf] * np.cos(la[surf] + p["yaw"])
    ly = p["pelvis"][1] + s_ * lo_[0] + c * lo_[1] + lr[surf] * np.sin(la[surf] + p["yaw"])
    lpts = np.c_[lx, ly, np.full(len(lx), p["floorZ"] + 0.5)]   # the band's surfaces, heights unknown
    row["corr"]["lidar"] = corridor_of(lpts, p["pelvis"], p["yaw"], p["floorZ"])
    for key, model, mdir, var, fit in keys_of(models, want):
      depth = model_depth(root, p, view, camj, model, mdir, var, fit)
      if depth is None:
        continue
      P = ds.world_points(depth, p["views"][view], camj[view])
      need_n = any(rule_of(rn).get("up_deg") for rn in rules)
      need_plane = any(rule_of(rn).get("own_floor") for rn in rules)
      need_e = any(rule_of(rn).get("edge") for rn in rules)
      N = normals_of(P) if need_n else None
      E = edge_ratio(depth) if need_e else None
      plane = None
      if need_plane:
        zf = ds.floor_depth(p["views"][view], camj[view], W, H, p["floorZ"])
        plane = own_floor(P, zf, p["floorZ"], ds.fit_rng("own/" + key, view, p["name"]))
      flatP = P.reshape(-1, 3)
      geo = Geom(P, origin, p["yaw"], p["floorZ"], p["pelvis"], N, E, plane)
      for rn in rules:
        rule = rule_of(rn)
        band, win = geo.band(rule)
        k = f"{key}|{rn}"
        row["bins"][k] = dp.compare_bins(band, t3, seen)
        row["corr"][k] = geo.corridor(rule)
        row["corr15"][k] = geo.corridor(rule, lo=ds.BAND_M[0])
        if trace and rn == rules[0]:
          quiet = seen & ~(np.isfinite(t3) & (t3 <= ds.WITHIN_M + ds.NEAR_WINDOW_M))
          ph = []
          for b in np.flatnonzero(quiet & np.isfinite(band) & (band <= ds.WITHIN_M)):
            w = win[b]
            cause, what = cause_of(truth, w, origin, p["floorZ"], rule["lo"])
            mz = flatP[w, 2] - p["floorZ"]
            tz = truth.P.reshape(-1, 3)[w, 2] - p["floorZ"]
            ph.append({"b": int(b), "r": round(float(band[b]), 3), "cause": cause, "what": what,
                       "row": round(float(np.median(w // W)) / H, 3), "mz": round(float(np.median(mz)), 3),
                       "tz": round(float(np.nanmedian(tz)), 3) if np.isfinite(tz).any() else None,
                       "span": round(float(mz.max() - mz.min()), 3)})
          row["phantoms"][key] = ph
    out["views"][name] = row
  return {p["name"]: out}


_LABELS: list = [None]


def _init(root: str) -> None:
  root = pathlib.Path(root)
  labels = json.loads((root / "eye" / "labels.json").read_text())
  kinds, _ = dp.kind_table(labels)
  meta = json.loads((root / "truth" / "poses.json").read_text())
  _LABELS[0] = {"kinds": kinds, "subs": sub_table(labels, kinds), "doorways": meta["doorways"]}


def run(root: pathlib.Path, flight: str, want, rules, cams=("color",), trace=False, jobs=3, only=None) -> dict:
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  chk = json.loads((root / "check.json").read_text())["views"]
  models = dp.read_models(root / "pred")
  poses = [p for p in meta["poses"] if p["flight"] == flight and (not only or p["name"] in only)]
  work = [(str(root), p, camj, chk, models, want, rules, cams, trace) for p in poses]
  rows = {}
  with Pool(jobs, initializer=_init, initargs=(str(root),), maxtasksperchild=10) as pool:
    for i, r in enumerate(pool.imap(view_job, work)):
      rows.update(r)
      if i % 10 == 0:
        print(f"{i + 1}/{len(work)} poses", flush=True)
  return rows


# ---- the tables --------------------------------------------------------------

def pooled_bin0(rows: list[list[dict]]) -> dict:
  return dp.pooled([r[0] for r in rows])


def corridor_rates(pairs: list[tuple[float, float]]) -> dict:
  """(truth, source) readings over views: seen in time where the truth reads
  the corridor within `CORRIDOR_M`, invented where it reads nothing within
  `EMPTY_M`."""
  seen_n = [s for t, s in pairs if t <= CORRIDOR_M]
  ok = sum(1 for (t, s) in pairs if t <= CORRIDOR_M and s <= t + SEEN_SLACK_M)
  empty = [(t, s) for t, s in pairs if t > EMPTY_M]
  inv = sum(1 for t, s in empty if s <= CORRIDOR_M)
  return {"seenViews": len(seen_n), "seenInTime": ok, "emptyViews": len(empty), "invented": inv}


def tables(rows: dict, cam: str = "color", pool: str = "fair", fair_key: str = "fair", chk: dict | None = None) -> dict:
  """Bar 1 and the third bar over the views of `pool` ('fair': fair and not
  mismatched; 'unfair': set apart by the fairness rule), and the corridor
  over the views facing ahead. A view is fair by `fair_key` (the plan's
  count, or `fairSized`), read off `chk` (ROOT/check.json's views) where
  given -- rows scored before the sized count was made carry the plan's
  alone."""
  named = [(n, v) for r in rows.values() for n, v in r["views"].items() if v["cam"] == cam]
  views = [v for _, v in named]

  def fair(n, v):
    return (chk[n] if chk is not None else v)[fair_key]

  if pool == "fair":
    vs = [v for n, v in named if fair(n, v) and not v["mismatched"]]
  else:
    vs = [v for n, v in named if not fair(n, v) and not v["mismatched"]]
  keys = sorted({k for v in vs for k in v["bins"]})
  summary = {}
  count = "the plan's count" if fair_key == "fair" else "the sized count"
  print(f"\n== {cam}, {pool} views by {count} ({len(vs)}): within 3 m coverage / median cm / invented share, "
        f"by distance ==")
  for key in keys:
    per_bin = [[] for _ in dp.BINS_M]
    for v in vs:
      if key in v["bins"]:
        for i, b in enumerate(v["bins"][key]):
          per_bin[i].append(b)
    s = [dp.pooled(b) for b in per_bin]
    ok1 = s[0]["coverage"] >= ds.BAR_COVERAGE and s[0]["median_m"] <= ds.BAR_ERROR_M
    summary[key] = {"bins": s, "bar1": ok1}
    print(f"{key:34s} " + " ".join(f"{x['coverage']:6.3f}/{x['median_m'] * 100:5.1f}/{x['phantom']:6.3f}"
                                   for x in s) + ("  bar1" if ok1 else ""))
  ahead = [v for v in views if v["facing"] == "ahead"]
  print(f"\n== {cam}: the corridor in the {len(ahead)} views facing ahead (from {LOW_Z[0] * 100:.0f} cm; "
        f"from 15 cm) ==")
  ck = sorted({k for v in ahead for k in v["corr"]})
  for key in ck:
    out = {}
    for tag, field in (("8", "corr"), ("15", "corr15")):
      pairs = [(v[field]["truth"], v[field][key]) for v in ahead if key in v.get(field, {})]
      out[tag] = corridor_rates(pairs)
    summary.setdefault(key, {})["corridor"] = out
    a, b = out["8"], out.get("15", {})
    print(f"{key:34s} seen {a['seenInTime']}/{a['seenViews']} invented {a['invented']}/{a['emptyViews']}"
          + (f"   | 15 cm: seen {b['seenInTime']}/{b['seenViews']} invented {b['invented']}/{b['emptyViews']}"
             if b and b.get("emptyViews") is not None else ""))
  return summary


def phantom_report(rows: dict) -> dict:
  """The invented readings' causes, by model, distance and picture row."""
  by = {}
  for r in rows.values():
    for v in r["views"].values():
      if not (v["fair"] and not v["mismatched"]):
        continue
      for key, ph in v["phantoms"].items():
        d = by.setdefault(key, {"n": 0, "cause": {}, "what": {}, "dist": {}, "row": [0] * 5, "lift": []})
        for x in ph:
          d["n"] += 1
          d["cause"][x["cause"]] = d["cause"].get(x["cause"], 0) + 1
          if x["what"]:
            w = f"{x['cause']}: {x['what']}"
            d["what"][w] = d["what"].get(w, 0) + 1
          for lo, hi in NEAR_BINS_M:
            if lo < x["r"] <= hi:
              dk = f"{lo:.0f}-{hi:.0f} m"
              d["dist"][dk] = d["dist"].get(dk, 0) + 1
          d["row"][min(4, int(x["row"] * 5))] += 1
          if x["cause"] == "floor lifted" and x["tz"] is not None:
            d["lift"].append(x["mz"] - x["tz"])
  for key, d in sorted(by.items()):
    lift = np.asarray(d["lift"])
    print(f"\n{key}: {d['n']} invented readings within 3 m")
    print("  causes: " + ", ".join(f"{k} {v} ({v / max(d['n'], 1):.0%})" for k, v in
                                   sorted(d["cause"].items(), key=lambda kv: -kv[1])))
    print("  what:   " + ", ".join(f"{k} {v}" for k, v in sorted(d["what"].items(), key=lambda kv: -kv[1])[:8]))
    print("  model's distance: " + ", ".join(f"{k} {v}" for k, v in sorted(d["dist"].items())))
    print("  picture row (top to bottom fifths): " + " ".join(str(x) for x in d["row"]))
    if len(lift):
      print(f"  floor lifted by: median {np.median(lift) * 100:.0f} cm, p10 {np.percentile(lift, 10) * 100:.0f}, "
            f"p90 {np.percentile(lift, 90) * 100:.0f}")
  return by


def main() -> int:
  from pluggybot.batch import watched
  watched()
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--d435", metavar="ROOT", type=pathlib.Path)
  ap.add_argument("--phantoms", metavar="ROOT", type=pathlib.Path)
  ap.add_argument("--rules", metavar="ROOT", type=pathlib.Path)
  ap.add_argument("--score", metavar="ROOT", type=pathlib.Path)
  ap.add_argument("--flight", default="luca")
  ap.add_argument("--rule", default="none", help="a name in RULES, or a JSON rule")
  ap.add_argument("--keys", default=None, help="comma-separated model variants (default every one)")
  ap.add_argument("--rule-list", default=None, help="comma-separated rule names for --rules (default all)")
  ap.add_argument("--only", default=None, help="comma-separated pose names")
  ap.add_argument("--jobs", type=int, default=3)
  ap.add_argument("--out", type=pathlib.Path, default=None, help="where the rows go (JSON)")
  ap.add_argument("--table", metavar="ROOT", type=pathlib.Path,
                  help="--rows' saved rows tabled again under both fairness counts (ROOT/check.json's)")
  ap.add_argument("--rows", type=pathlib.Path, default=None, help="--table's rows (a --score's JSON)")
  a = ap.parse_args()
  only = a.only.split(",") if a.only else None
  want = a.keys.split(",") if a.keys else None
  if a.d435:
    d435(a.d435, only)
  if a.phantoms:
    rows = run(a.phantoms, a.flight, want, ["none"], trace=True, jobs=a.jobs, only=only)
    (a.phantoms / "near").mkdir(exist_ok=True)
    out = a.out or a.phantoms / "near" / f"phantoms_{a.flight}.json"
    out.write_text(json.dumps(rows))
    phantom_report(rows)
    tables(rows)
  if a.rules:
    names = a.rule_list.split(",") if a.rule_list else list(RULES)
    rows = run(a.rules, a.flight, want, names, jobs=a.jobs, only=only)
    (a.rules / "near").mkdir(exist_ok=True)
    out = a.out or a.rules / "near" / f"rules_{a.flight}.json"
    out.write_text(json.dumps(rows))
    tables(rows)
  if a.table:
    rows = json.loads(a.rows.read_text())
    chk = json.loads((a.table / "check.json").read_text())["views"]
    for key in ("fairSized", "fair"):
      for cam in ("color", "nav"):
        tables(rows, cam, "fair", key, chk)
        tables(rows, cam, "unfair", key, chk)
  if a.score:
    names = a.rule_list.split(",") if a.rule_list else [a.rule]
    rows = run(a.score, a.flight, want, names, cams=("color", "nav"), jobs=a.jobs, only=only)
    (a.score / "near").mkdir(exist_ok=True)
    tag = "_".join(n if n in RULES else "custom" for n in names)
    out = a.out or a.score / "near" / f"score_{a.flight}_{tag}.json"
    out.write_text(json.dumps(rows))
    for cam in ("color", "nav"):
      tables(rows, cam, "fair")
      tables(rows, cam, "unfair")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
