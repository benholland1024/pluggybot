"""#816 stage 1's scorer: every model's depth laid into the band the map is
laid from, against the truth at the same pose (`depth_spike.py`, whose
`--score` runs this; numpy alone, so it runs on the pod beside the models).

THE BAND, AS THE LIDAR'S (`perception.lidar.Lidar.band`): per bearing round
the scan's origin (the LIDAR's place, levelled), the nearest surface
0.15-2.2 m over the floor, its floor rising 2 deg a metre out (`BAND_RISE`).
A camera's pixels are thousands a bearing where the LIDAR's returns are a
dozen, so the nearest is read robustly -- the 2nd percentile of the
bearing's ranges, then the median of those within 10 cm of it, with at least
`MIN_POINTS` behind it -- one rule for the truth and every model alike.

SCORED ON THE BEARINGS THE CAMERA SEES A SURFACE ON within 3 m (the truth's
band from the same view): the share of them the model gives a reading on,
and its error against the truth there (the median, against the issue's 10 cm
-- two of the map's 5 cm cells); beside it the LIDAR's band on the same
bearings and the D435's own (its simulated frame, the colour view's
bearings: its depth module sits beside the colour imager), and phantoms:
bearings the truth has nothing on within 3 m and the model a surface. The
floor ahead is the walker's grid (`humanoid.scan`), each 0.1 m cell's height
the median of what landed in it, against the world's own (`ideal_scan`)
beside the D435's simulated frame.

A RELATIVE MODEL IS SCALED FROM THE FLOOR, as the robot could: the camera's
height and pitch are its own model of itself, so each pixel below the
horizon has the depth the floor would have there, and the scale (and, for
an affine output, the shift) is the one most of the picture's lower part
agrees with (RANSAC). The same fit on a metric model's output is its
`+floor` variant. A frame with too little floor in it is no reading.
"""

import json
import math
import pathlib
import zlib

import numpy as np

BAND_M = (0.15, 2.2)
BAND_RISE = math.tan(math.radians(2.0))
MAX_RANGE = 8.0
BEARINGS = 360
WITHIN_M = 3.0
#: The robust nearest: the percentile a bearing's ranges are read from, the
#: window over it the median is taken in, and the fewest points a reading
#: stands on (a camera bearing at 1280 px is ~18 columns).
NEAR_PCT, NEAR_WINDOW_M, MIN_POINTS = 2.0, 0.10, 5
#: The issue's bars (Ben, 2026-12-13).
BAR_COVERAGE, BAR_ERROR_M = 0.90, 0.10
#: The floor fit: the share of the picture's rows it looks in (the lower
#: part), the farthest floor it trusts, its inlier tolerance (relative), and
#: the fewest inliers a fit stands on (a share of the candidates).
FLOOR_ROWS, FLOOR_MAX_M, FLOOR_TOL, FLOOR_MIN_SHARE = 0.45, 6.0, 0.04, 0.15
FLOOR_ITERS = 400
#: ...and the share of the candidates' spread of floor distances its
#: inliers must span (a constant fits one band of rows).
FLOOR_SPAN = 0.3
#: Each fit draws from a stream of its own, keyed by the model, view and place
#: it fits: one stream shared by a run made a row depend on what was scored
#: before it.
SEED = 816
#: The walker's grid cell, m, and the fewest points a cell's height stands on.
CELL_M, CELL_MIN = 0.1, 3


def bins_of(a: np.ndarray) -> np.ndarray:
  """Bearings, rad, to `Lidar.ray_angles`' indices (`lidar._bin`)."""
  return np.round((np.asarray(a) + math.pi) / (2 * math.pi / BEARINGS)).astype(np.int64) % BEARINGS


def rays(K: dict, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
  """Each pixel's (x right, y down) over z, the camera's own (OpenCV)."""
  u = (np.arange(w) - K["cx"]) / K["fx"]
  v = (np.arange(h) - K["cy"]) / K["fy"]
  return np.meshgrid(u, v)


def world_points(depth: np.ndarray, cam: dict, K: dict) -> np.ndarray:
  """Axial depth (m, NaN invalid) to world points (h, w, 3)."""
  h, w = depth.shape
  xu, yv = rays(K, w, h)
  r, up, f = (np.asarray(cam[k], dtype=float) for k in ("right", "up", "forward"))
  d = xu[..., None] * r + (-yv)[..., None] * up + f
  return np.asarray(cam["pos"], dtype=float) + depth[..., None] * d


def floor_depth(cam: dict, K: dict, w: int, h: int, floor_z: float) -> np.ndarray:
  """The axial depth the floor would have at each pixel (NaN above the
  horizon): the camera's own height and pitch, nothing seen."""
  xu, yv = rays(K, w, h)
  r, up, f = (np.asarray(cam[k], dtype=float) for k in ("right", "up", "forward"))
  dz = xu * r[2] + (-yv) * up[2] + f[2]          # world z of the ray per unit axial depth
  height = float(cam["pos"][2]) - floor_z
  with np.errstate(divide="ignore", invalid="ignore"):
    z = np.where(dz < -1e-6, height / -dz, np.nan)
  return z


def fit_rng(model: str, view: str, place: str) -> np.random.Generator:
  return np.random.default_rng([SEED, zlib.crc32(f"{model}/{view}/{place}".encode())])


def floor_fit(pred: np.ndarray, zf: np.ndarray, kind: str, rng: np.random.Generator):
  """The scale (and shift) that makes most of the lower picture the floor:
  `kind` 'depth' fits z = s * pred, 'affine_depth' z = a * pred + b,
  'inv_depth' 1/z = a * pred + b. Returns the metric depth, or None."""
  h, w = pred.shape
  rows = slice(int(h * (1 - FLOOR_ROWS)), h)
  p, t = pred[rows].ravel(), zf[rows].ravel()
  ok = np.isfinite(p) & np.isfinite(t) & (t < FLOOR_MAX_M) & (p > 0 if kind != "affine_depth" else True)
  p, t = p[ok], t[ok]
  if len(p) < 500:
    return None
  sel = rng.choice(len(p), size=min(len(p), 20000), replace=False)
  p, t = p[sel], t[sel]

  def apply(params, x):
    if kind == "depth":
      return params[0] * x
    if kind == "affine_depth":
      return params[0] * x + params[1]
    inv = params[0] * x + params[1]
    with np.errstate(divide="ignore"):
      return np.where(inv > 1e-6, 1.0 / inv, np.nan)

  def solve(pp, tt):
    if kind == "depth":
      return (float(np.dot(pp, tt) / max(np.dot(pp, pp), 1e-12)),)
    y = tt if kind == "affine_depth" else 1.0 / tt
    A = np.stack([pp, np.ones_like(pp)], axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return tuple(float(v) for v in sol)

  need = 1 if kind == "depth" else 2
  # ...a fit that is the floor spans the floor's distances: a constant depth
  # fits a band of rows, never the picture's lower part from near to far
  t_span = np.percentile(t, 95) - np.percentile(t, 5)
  best, best_n = None, 0
  for _ in range(FLOOR_ITERS):
    i = rng.choice(len(p), size=need, replace=False)
    try:
      params = solve(p[i], t[i])
    except np.linalg.LinAlgError:
      continue
    if params[0] <= 0:
      continue
    z = apply(params, p)
    inl = np.abs(z - t) < FLOOR_TOL * t
    n = int(inl.sum())
    if n > best_n and n >= 50:
      tt = t[inl]
      if np.percentile(tt, 95) - np.percentile(tt, 5) < FLOOR_SPAN * t_span:
        continue
      best, best_n = params, n
  if best is None or best_n < FLOOR_MIN_SHARE * len(p):
    return None
  z = apply(best, p)
  inl = np.abs(z - t) < FLOOR_TOL * t
  best = solve(p[inl], t[inl])
  out = apply(best, pred)
  return np.where(np.isfinite(out) & (out > 0), out, np.nan)


def band(points: np.ndarray, origin: np.ndarray, yaw: float, floor_z: float,
         max_range: float = MAX_RANGE):
  """Points (n, 3), world, to the band: per bearing (robot frame) the
  robust nearest surface's range from `origin` short of `max_range`, NaN
  where none; and which bearings any point was seen on."""
  p = points.reshape(-1, 3)
  p = p[np.all(np.isfinite(p), axis=1)]
  v = p[:, :2] - origin[:2]
  r = np.hypot(v[:, 0], v[:, 1])
  a = np.arctan2(v[:, 1], v[:, 0]) - yaw
  seen = np.zeros(BEARINGS, dtype=bool)
  seen[bins_of(a)] = True
  z = p[:, 2] - floor_z
  keep = (z >= BAND_M[0] + BAND_RISE * r) & (z <= BAND_M[1]) & (r < max_range)
  b, r = bins_of(a[keep]), r[keep]
  out = np.full(BEARINGS, np.nan)
  if not len(b):
    return out, seen
  order = np.lexsort((r, b))
  b, r = b[order], r[order]
  starts = np.searchsorted(b, np.arange(BEARINGS), side="left")
  ends = np.searchsorted(b, np.arange(BEARINGS), side="right")
  for k in np.flatnonzero(ends - starts >= MIN_POINTS):
    rr = r[starts[k]:ends[k]]
    ref = np.percentile(rr, NEAR_PCT) if len(rr) >= 20 else rr[0]
    win = rr[rr <= ref + NEAR_WINDOW_M]
    if len(win) >= MIN_POINTS:
      out[k] = float(np.median(win))
  return out, seen


def lidar_band(npz) -> np.ndarray:
  """The LIDAR's band as the robot laid it (`Lidar.band`, its noise), per
  bearing: a surface's range, NaN where free or absent."""
  out = np.full(BEARINGS, np.nan)
  rng = np.asarray(npz["lidar_ranges"])
  a = np.asarray(npz["lidar_angles"])
  surf = rng < MAX_RANGE - 1e-6
  out[bins_of(a[surf])] = rng[surf]
  return out


def compare(model: np.ndarray, truth: np.ndarray, seen: np.ndarray) -> dict:
  """A band against the truth's (both NaN where no reading)."""
  view = np.isfinite(truth) & (truth <= WITHIN_M)
  have = view & np.isfinite(model)
  err = np.abs(model[have] - truth[have])
  quiet = seen & ~(np.isfinite(truth) & (truth <= WITHIN_M + NEAR_WINDOW_M))
  phantom = quiet & np.isfinite(model) & (model <= WITHIN_M)
  return {"n": int(view.sum()), "have": int(have.sum()), "err": err.tolist(),
          "phantom": int(phantom.sum()), "quiet": int(quiet.sum())}


def grid_heights(points: np.ndarray, offsets: np.ndarray, px: float, py: float,
                 yaw: float) -> np.ndarray:
  """Each walker-grid cell's height (`scan_offsets`' order, x fastest, in
  the pelvis's heading frame): the median z of the points in it."""
  p = points.reshape(-1, 3)
  p = p[np.all(np.isfinite(p), axis=1)]
  c, s = math.cos(yaw), math.sin(yaw)
  dx, dy = p[:, 0] - px, p[:, 1] - py
  xl, yl = c * dx + s * dy, -s * dx + c * dy
  xs, ys = np.unique(np.round(offsets[:, 0], 6)), np.unique(np.round(offsets[:, 1], 6))
  ix = np.round((xl - xs[0]) / CELL_M).astype(np.int64)
  iy = np.round((yl - ys[0]) / CELL_M).astype(np.int64)
  ok = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
  cell, z = iy[ok] * len(xs) + ix[ok], p[ok, 2]
  out = np.full(len(xs) * len(ys), np.nan)
  if not len(cell):
    return out
  order = np.argsort(cell, kind="stable")
  cell, z = cell[order], z[order]
  uniq, first, count = np.unique(cell, return_index=True, return_counts=True)
  for u, f, n in zip(uniq, first, count):
    if n >= CELL_MIN:
      out[u] = float(np.median(z[f:f + n]))
  return out


def d435_points(npz, cam: dict) -> np.ndarray:
  """The D435's simulated frame (its noise, shadow, range gate) laid in the
  world through its imager's true pose."""
  z = np.asarray(npz["d435_z"], dtype=float).ravel()
  dirs = np.asarray(npz["d435_dirs"], dtype=float)
  axial = np.asarray(npz["d435_axial"], dtype=float)
  r, up, f = (np.asarray(cam[k], dtype=float) for k in ("right", "up", "forward"))
  world = dirs[:, 0:1] * r + dirs[:, 1:2] * up - dirs[:, 2:3] * f
  return np.asarray(cam["pos"], dtype=float) + world * (z / axial)[:, None]


def summarize(rows: list[dict]) -> dict:
  """Pooled over places: the share with a reading, the error's median and
  90th percentile, the shares within one and two cells, phantoms."""
  n = sum(r["n"] for r in rows)
  have = sum(r["have"] for r in rows)
  err = np.concatenate([np.asarray(r["err"]) for r in rows]) if rows else np.zeros(0)
  quiet = sum(r["quiet"] for r in rows)
  return {"places": len(rows), "bearings": n,
          "coverage": have / n if n else float("nan"),
          "median_m": float(np.median(err)) if len(err) else float("nan"),
          "p90_m": float(np.percentile(err, 90)) if len(err) else float("nan"),
          "within_5cm": float(np.mean(err <= 0.05)) if len(err) else float("nan"),
          "within_10cm": float(np.mean(err <= 0.10)) if len(err) else float("nan"),
          "phantom": sum(r["phantom"] for r in rows) / quiet if quiet else float("nan")}


def passes(s: dict) -> bool:
  return s["coverage"] >= BAR_COVERAGE and s["median_m"] <= BAR_ERROR_M


def score(root: pathlib.Path, pred_root: pathlib.Path | None = None, out_name: str = "scores.json") -> dict:
  """Every model in `pred_root` (default root/pred) scored against the truth
  in root/truth: root/scores.json, and the tables printed."""
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  pred_root = pred_root or root / "pred"
  places = meta["places"]
  truth_band, lidar, seen_view, floor, d435_band = {}, {}, {}, {}, {}
  for p in places:
    npz = np.load(root / "truth" / f"{p['name']}.npz")
    yaw, fz = p["yaw"], p["floorZ"]
    px, py = p["pelvis"][:2]
    ox, oy = np.asarray(npz["lidar_origin"], dtype=float)
    origin = np.array([px + math.cos(yaw) * ox - math.sin(yaw) * oy,
                       py + math.sin(yaw) * ox + math.cos(yaw) * oy])
    p["_origin"] = origin
    lidar[p["name"]] = lidar_band(npz)
    for view in ("color", "nav"):
      pts = world_points(np.asarray(npz[f"truth_{view}"], dtype=float), p["views"][view], camj[view])
      tb, seen = band(pts, origin, yaw, fz)
      truth_band[p["name"], view], seen_view[p["name"], view] = tb, seen
    # the floor ahead, off the colour view: the world's, and the D435's
    offs = np.asarray(npz["scan_offsets"], dtype=float)
    pz = float(p["pelvis"][2])
    truth_h = pz - np.asarray(npz["ideal_scan"], dtype=float)
    grid = (offs, px, py, yaw)
    d435_pts = d435_points(npz, p["d435"])
    d435_h = grid_heights(d435_pts, *grid)
    floor[p["name"]] = {"grid": grid, "truth": truth_h, "d435": d435_h}
    d435_band[p["name"]], _ = band(d435_pts, origin, yaw, fz)

  models = sorted(d.name for d in pred_root.iterdir() if d.is_dir()) if pred_root.exists() else []
  results = {"lidar": {}, "truth": {}, "models": {}}
  # the LIDAR on the camera's bearings
  for view in ("color", "nav"):
    results["lidar"][view] = {p["name"]: compare(lidar[p["name"]], truth_band[p["name"], view],
                                                 seen_view[p["name"], view]) for p in places}
  # the D435's own band, a reference beside the LIDAR: its depth module sits by
  # the colour imager, so it is scored on the colour view's bearings alone
  results["d435_band"] = {"color": {p["name"]: compare(d435_band[p["name"]], truth_band[p["name"], "color"],
                                                       seen_view[p["name"], "color"]) for p in places}}
  # the D435's floor
  results["d435_floor"] = {}
  for p in places:
    f = floor[p["name"]]
    ok = np.isfinite(f["d435"]) & np.isfinite(f["truth"])
    results["d435_floor"][p["name"]] = {"cells": int(ok.sum()),
                                        "err": np.abs(f["d435"][ok] - f["truth"][ok]).tolist()}
  for model in models:
    mdir = pred_root / model
    info = json.loads((mdir / "kind.json").read_text()) if (mdir / "kind.json").exists() else {}
    kind = info.get("kind", "metric")           # metric | rel_depth | inv_depth | affine_depth | stereo
    variants = {"metric": ["raw", "floor"], "stereo": ["raw"]}.get(kind, ["floor"])
    for view in ("color", "nav"):
      for var in variants:
        key = f"{model}{'' if var == 'raw' else '+floor'}"
        rows, frows = {}, {}
        for p in places:
          f = mdir / f"{p['name']}__{view}.npz"
          if not f.exists():
            continue
          z = np.load(f)
          pred = np.asarray(z["depth"], dtype=np.float32).astype(float)
          cam, K = p["views"][view], camj[view]
          if var == "floor":
            zf = floor_depth(cam, K, pred.shape[1], pred.shape[0], p["floorZ"])
            fit_kind = {"metric": "depth", "rel_depth": "depth", "inv_depth": "inv_depth",
                        "affine_depth": "affine_depth"}[kind]
            pred = floor_fit(pred, zf, fit_kind, fit_rng(model, view, p["name"]))
            if pred is None:
              pred = np.full(zf.shape, np.nan)
          pts = world_points(pred, cam, K)
          mb, _ = band(pts, p["_origin"], p["yaw"], p["floorZ"])
          rows[p["name"]] = compare(mb, truth_band[p["name"], view], seen_view[p["name"], view])
          if view == "color":
            fl = floor[p["name"]]
            h = grid_heights(pts, *fl["grid"])
            ok = np.isfinite(h) & np.isfinite(fl["truth"])
            frows[p["name"]] = {"cells": int(ok.sum()), "err": np.abs(h[ok] - fl["truth"][ok]).tolist()}
        if rows:
          results["models"].setdefault(key, {})[view] = rows
          if frows:
            results["models"][key]["floor_color"] = frows
  (root / out_name).write_text(json.dumps(results))
  print_tables(results, places)
  return results


CASES = ("all_lit", "plain_wall", "wall_inside", "fence", "furniture", "drift", "stairs", "dark")


#: Places whose eye render is not MuJoCo's geometry, left out of every pool and
#: shown on their own: the workshop's table and the lab's bench are solid boxes
#: to the floor in MuJoCo (what the LIDAR and the truth see) and tables on legs,
#: open beneath, in the eye page's dressing -- a face no camera sees.
MISMATCHED = frozenset({"workshop_table", "lab_bench"})


def case_rows(rows: dict, places: list[dict], case: str) -> list[dict]:
  places = [p for p in places if p["name"] in rows and p["name"] not in MISMATCHED]
  if case == "all_lit":
    return [rows[p["name"]] for p in places if not p["dark"]]
  return [rows[p["name"]] for p in places if p["case"] == case]


def print_tables(results: dict, places: list[dict]) -> None:
  for view in ("color", "nav"):
    print(f"\n== the band, {view} view: coverage / median error (m) / phantoms, pooled ==")
    print(f"{'model':34s} " + " ".join(f"{c:>21s}" for c in CASES) + "  bars")
    entries = [("LIDAR (as served)", results["lidar"][view])]
    if view in results["d435_band"]:
      entries.append(("D435 depth (simulated)", results["d435_band"][view]))
    entries += [(k, v[view]) for k, v in sorted(results["models"].items()) if view in v]
    for name, rows in entries:
      cells, ok = [], True
      for c in CASES:
        s = summarize(case_rows(rows, places, c))
        if c in ("all_lit", "plain_wall"):
          ok = ok and passes(s)
        cells.append(f"{s['coverage']:5.2f}/{s['median_m']:5.3f}/{s['phantom']:4.2f}")
      print(f"{name:34s} " + " ".join(f"{x:>21s}" for x in cells) + ("  PASS" if ok else "  fail"))
  print("\n== the floor ahead (walker's grid, colour view): cells seen / median height error (m) ==")
  d = results["d435_floor"]
  def fsum(rows):
    err = np.concatenate([np.asarray(r["err"]) for r in rows]) if rows else np.zeros(0)
    return f"{sum(r['cells'] for r in rows):5d}/{(np.median(err) if len(err) else float('nan')):6.3f}"
  lit = [p for p in places if not p["dark"]]
  print(f"{'D435 (simulated)':34s} {fsum([d[p['name']] for p in lit])}")
  for k, v in sorted(results["models"].items()):
    if "floor_color" in v:
      print(f"{k:34s} {fsum([v['floor_color'][p['name']] for p in lit if p['name'] in v['floor_color']])}")


if __name__ == "__main__":
  import argparse
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("root", type=pathlib.Path, help="holds truth/ (depth_spike.py --poses) and camera.json")
  ap.add_argument("pred", type=pathlib.Path, nargs="?",
                  help="one directory a model: kind.json and <place>__<view>.npz (default ROOT/pred)")
  ap.add_argument("--out", default="scores.json", help="written into ROOT (default scores.json)")
  a = ap.parse_args()
  score(a.root, a.pred, a.out)
