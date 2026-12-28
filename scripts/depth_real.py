"""#816 round 2, Part C: real photographs with measured depth, scored as the
three.js batch's pictures are (`depth_path.py`, `depth_near.py`). The data
are never committed: each dataset is used as its licence allows, kept under
the data root, read with care (untrusted files: numbers only, never code).

LILocBench (University of Bonn, CC BY-NC-SA: research only). A wheeled robot
with three D455 cameras about 0.66 m up, facing ahead, left and right, two 2D
LiDARs and its wheels' odometry; true poses from ceiling tags.

`--liloc-select DATA --out OUT`: the test poses on its static drive, one every
`POSE_EVERY_M` of travel, and for each the frames of the `WALK_M` before it,
one every `STEP_M` (Part B's walk, on real frames): OUT/select.json, and the
archive members to fetch (OUT/members.txt).

`--liloc-truth DATA --out OUT`: each selected frame's colour picture made
pinhole (its lens's slight distortion taken out, the same focal length kept)
and its depth laid into that picture from the depth imager's own place
(OUT/frames/<frame>__<camera>.{png,u16.gz}), the depth in whole mm; each
camera placed at the true pose of its stamp plus the cameras' lag.

The stamps run late against the true poses: the LiDARs' by about 0.1 s. Each
lag is chosen by a rule fixed before any was tried, the lag at which a map
laid at the true poses is sharpest (fewest cells occupied: a wall laid from
the wrong place is laid twice). `--liloc-clock DATA --out OUT`: the LiDARs'
lag from the mapping drive's map (OUT/clock.json), the test poses' own fit
and bar 2 read beside it, never to choose. `--liloc-cam-clock DATA --out
OUT`: the same rule on every selected frame's measured-depth band
(OUT/cam_clock.json; needs a first `--liloc-truth`). It could not decide
(two equal lows, a rise between them): the frames are straight walks down
corridors, and a mistimed picture moves along the walls beside it.
`--liloc-cam-lag DATA --out OUT`: the rule written next, before it ran --
each frame's bands fitted from the truth on the map, the heading's offset
against the turn rate (`liloc_cam_fit`).

`--liloc-map DATA --out OUT [--drive D]`: the map the matcher is scored
against, laid from the drive's two LiDARs at its true poses at the LiDARs'
lag, as the robot lays its own (`depth_path.load_map`):
OUT/map_scans_<drive>.npz.

`--liloc-bands DATA --out OUT`: each test pose's truth in the batch's form
(OUT/truth/<pose>.npz): each camera's band from its measured depth, and the
two LiDARs' scans nearest the front picture. `--liloc-place --out OUT`:
bar 2's trials and the loose placing measure on the mapping drive's map,
for the LiDARs, the LiDARs on the cameras' bearings alone, and the cameras'
measured depth joined (the true depth a model is held to).

DIODE (MIT): single views from a tripod laser scanner's sweeps.

`--diode DATA --out OUT`: each indoor view's floor, height and tilt measured
in its own laser depth, the views that show floor in their lower part kept:
OUT/diode.json.

The fairness count (Ben's rule: a scored view holds something whose size can
be judged) is a segmentation model's (round 2's runners/seg_fair.py: ADE20K's
classes mapped to the batch's agreed kinds, 1 % of the picture). `--flat
ROOT`: the largest flat surface in each view's measured depth, and the count
again with only the counted pixels off that surface (a proposed refinement:
the labeller calls a plain wall near a side camera a door): ROOT/real/flat.json.
`--sheets ROOT`: Part C's contact sheets, ROOT/real/sheets/. `--liloc-legs
DATA --out OUT`: the wheels' reckoning of every walk frame, laid from the
pose as the legs' is in the sim (OUT/legs.json).

`--score-c ROOT --bands PULL`: every single-picture model variant against the
measured depth (PULL/bands/liloc/, PULL/bands/diode/): bars 1 and 3 by
distance over each count's fair views, and on LILocBench the robot placed,
strict and loose (ROOT/real/scores_c.json). `--score-liloc-b WHAT --bands
PULL --out ROOT`: Part B on LILocBench's walks, `fused` or a multi-view
method's (PULL/mbands/liloc/WHAT/): ROOT/real/scores_liloc_WHAT.json.
"""

import argparse
import gzip
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

#: The test poses and their walks (the plan): a pose every `POSE_EVERY_M` of
#: the drive, each with a frame every `STEP_M` over the `WALK_M` before it.
POSE_EVERY_M, WALK_M, STEP_M = 3.0, 2.0, 0.10
#: A frame is used only within this of the time it stands for, s (the
#: cameras run at 15 Hz).
FRAME_DT_S = 0.05
#: The ground truth's positions are smoothed over this many samples (20 Hz)
#: before the distance driven is summed: a millimetre of jitter at 20 Hz
#: adds up to centimetres a second standing still.
SMOOTH_N = 11
LILOC_CAMERAS = ("front", "left", "right")
DIODE_K = (886.81, 927.06, 512.0, 384.0)


# ---- LILocBench ---------------------------------------------------------

def yaw_of(q) -> np.ndarray:
  qx, qy, qz, qw = (np.asarray(q[..., i]) for i in range(4))
  return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def read_gt(path: pathlib.Path) -> np.ndarray:
  """t x y z qx qy qz qw rows."""
  return np.loadtxt(path, dtype=float)


def stamps(members: list[str], prefix: str) -> tuple[np.ndarray, list[str]]:
  names = sorted(m for m in members if m.startswith(prefix) and m.endswith(".png"))
  return np.array([float(m.rsplit("/", 1)[1][:-4]) for m in names]), names


def nearest(ts: np.ndarray, t: float) -> int:
  i = int(np.searchsorted(ts, t))
  if i == 0:
    return 0
  if i >= len(ts):
    return len(ts) - 1
  return i if ts[i] - t < t - ts[i - 1] else i - 1


def liloc_select(data: pathlib.Path, out: pathlib.Path, listing: pathlib.Path) -> dict:
  gt = read_gt(data / "gt" / "static_0" / "gt_poses.txt")
  members = [m[0] for m in json.loads(listing.read_text())["members"]]
  t = gt[:, 0]
  k = np.ones(SMOOTH_N) / SMOOTH_N
  xs = np.convolve(np.pad(gt[:, 1], SMOOTH_N // 2, mode="edge"), k, mode="valid")
  ys = np.convolve(np.pad(gt[:, 2], SMOOTH_N // 2, mode="edge"), k, mode="valid")
  dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
  cams = {}
  for c in LILOC_CAMERAS:
    cams[c] = {"color": stamps(members, f"camera_{c}/color/images/"),
               "depth": stamps(members, f"camera_{c}/depth/images/")}
  grid_d = np.arange(0.0, dist[-1] + 1e-9, STEP_M)
  grid_t = np.interp(grid_d, dist, t)
  frames, want = {}, set()
  for gi, (gd, gtm) in enumerate(zip(grid_d, grid_t)):
    row = {"d": round(float(gd), 3), "t": float(gtm), "cams": {}}
    for c in LILOC_CAMERAS:
      cts, cnames = cams[c]["color"]
      dts, dnames = cams[c]["depth"]
      i = nearest(cts, gtm)
      j = nearest(dts, cts[i])
      if abs(cts[i] - gtm) > FRAME_DT_S or abs(dts[j] - cts[i]) > FRAME_DT_S:
        continue
      row["cams"][c] = {"color": cnames[i], "depth": dnames[j], "tColor": float(cts[i]), "tDepth": float(dts[j])}
    if len(row["cams"]) == len(LILOC_CAMERAS):
      frames[f"liloc_s{gi:05d}"] = row
  poses = []
  for pd in np.arange(WALK_M, dist[-1] + 1e-9, POSE_EVERY_M):
    gi = int(round(pd / STEP_M))
    name = f"liloc_s{gi:05d}"
    if name not in frames:
      continue
    walk = [f"liloc_s{g:05d}" for g in range(gi - int(round(WALK_M / STEP_M)), gi + 1)]
    walk = [w for w in walk if w in frames]
    poses.append({"name": f"liloc_{len(poses):03d}", "frame": name, "d": frames[name]["d"], "walk": walk})
  used = sorted({w for p in poses for w in p["walk"]})
  for w in used:
    for c in frames[w]["cams"].values():
      want.update((c["color"], c["depth"]))
  sel = {"poses": poses, "frames": {w: frames[w] for w in used}, "driven_m": float(dist[-1]),
         "rule": {"poseEveryM": POSE_EVERY_M, "walkM": WALK_M, "stepM": STEP_M, "frameDtS": FRAME_DT_S}}
  out.mkdir(parents=True, exist_ok=True)
  (out / "select.json").write_text(json.dumps(sel))
  (out / "members.txt").write_text("\n".join(sorted(want)) + "\n")
  print(f"driven {dist[-1]:.1f} m; {len(poses)} poses, {len(used)} frames, {len(want)} members to fetch")
  return sel


def gt_at(gt: np.ndarray, t: float) -> tuple[float, float, float, float]:
  """The true pose at `t` (x, y, z, yaw), position interpolated, yaw by its
  own nearest neighbours (unwrapped)."""
  x = float(np.interp(t, gt[:, 0], gt[:, 1]))
  y = float(np.interp(t, gt[:, 0], gt[:, 2]))
  z = float(np.interp(t, gt[:, 0], gt[:, 3]))
  yaw = float(np.interp(t, gt[:, 0], np.unwrap(yaw_of(gt[:, 4:8]))))
  return x, y, z, yaw


#: A laser scan is laid into the map when the robot has moved this far or
#: turned this much since that laser's last laid scan (m, deg).
LAY_MOVE_M, LAY_TURN_DEG = 0.05, 2.0
#: The map's margin round the drive, m.
MAP_MARGIN_M = 12.0


def mini_yaml(text: str):
  """The datasets' calibration files: block mappings and block lists (of
  scalars or mappings), each value a number or a word -- read as data, with
  nothing else of YAML (no tags, anchors or flow), and refused otherwise."""
  lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]

  def scalar(s: str):
    s = s.strip()
    if s[:1] in "[{&*!|>\"'":
      raise ValueError(f"not a plain scalar: {s!r}")
    try:
      return float(s)
    except ValueError:
      return s

  def ind(i: int) -> int:
    return len(lines[i]) - len(lines[i].lstrip())

  def parse(i: int, indent: int):
    if lines[i].lstrip().startswith("- "):
      out = []
      while i < len(lines) and ind(i) == indent and lines[i].lstrip().startswith("- "):
        item = lines[i].lstrip()[2:]
        if ":" in item:
          lines[i] = " " * (indent + 2) + item
          v, i = parse(i, indent + 2)
          out.append(v)
        else:
          out.append(scalar(item))
          i += 1
      return out, i
    out = {}
    while i < len(lines) and ind(i) == indent and not lines[i].lstrip().startswith("- "):
      k, sep, v = lines[i].strip().partition(":")
      if not sep:
        raise ValueError(f"line {i}: {lines[i]!r}")
      i += 1
      if v.strip():
        out[k] = scalar(v)
      elif i < len(lines) and (ind(i) > indent or (ind(i) == indent and lines[i].lstrip().startswith("- "))):
        out[k], i = parse(i, ind(i))
      else:
        out[k] = None
    return out, i

  v, i = parse(0, ind(0))
  if i != len(lines):
    raise ValueError(f"unread from line {i}: {lines[i]!r}")
  return v


def read_yaml_list(path: pathlib.Path) -> list[dict]:
  """transformations.yaml: a list of {parent, child, translation, rotation}."""
  return mini_yaml(path.read_text())


def mount(transforms: list[dict], child: str) -> tuple[float, float, float, float]:
  """A sensor's (forward, left, up, yaw) on base_link."""
  for t in transforms:
    if t["parent"] == "base_link" and t["child"] == child:
      tr, q = t["translation"], t["rotation"]
      return (float(tr["x"]), float(tr["y"]), float(tr["z"]),
              float(yaw_of(np.array([q["x"], q["y"], q["z"], q["w"]]))))
  raise KeyError(child)


def read_scans(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
  """ranges.txt: a stamp and the ranges a row."""
  rows = np.loadtxt(path, dtype=float)
  return rows[:, 0], rows[:, 1:]


def laser_rays(spec: dict, ranges: np.ndarray, yaw: float, max_range: float):
  """One scan's rays as the grid takes them: angles on the robot's heading
  (the laser's own yaw added), ranges past `max_range` read as no return,
  rays with no reading or nearer than the laser's minimum dropped."""
  n = ranges.shape[-1]
  ang = spec["angle_min"] + spec["angle_increment"] * np.arange(n) + yaw
  ok = np.isfinite(ranges) & (ranges >= spec["range_min"])
  return ang[ok], np.minimum(ranges[ok], max_range)


#: The lasers' stamps run late against the true poses: a scan is laid at the
#: true pose of its stamp plus `clock.json`'s `lagS` (`liloc_clock`). Read at
#: the lag's zero, the LIDAR's own best fit at the test poses sat behind the
#: truth by the speed times ~0.1 s and turned back by the turn rate times
#: ~0.1 s (corr -0.93): a laser stamped at its sweep's end, and later.
CLOCK_LAGS_S = (-0.20, -0.15, -0.125, -0.10, -0.075, -0.05, 0.0)


def clock_lag(out: pathlib.Path) -> float:
  f = out / "clock.json"
  return float(json.loads(f.read_text())["lagS"]) if f.exists() else 0.0


def laser_rigs(d: pathlib.Path, tf: list[dict]) -> list[tuple]:
  """The drive's two lasers: (name, spec, (forward, left, yaw) on the base,
  stamps, ranges a row)."""
  out = []
  for laser in ("front", "rear"):
    spec = mini_yaml((d / f"laser_scan_{laser}" / "laser_specs.yaml").read_text())
    fx, fy, _, fyaw = mount(tf, f"scan_{laser}_link")
    ts, rr = read_scans(d / f"laser_scan_{laser}" / "ranges.txt")
    out.append((laser, spec, (fx, fy, fyaw), ts, rr))
  return out


def map_scans(data: pathlib.Path, drive: str, lag_s: float) -> dict:
  """Every laid scan of the drive's two lasers, each at the true pose of its
  stamp plus `lag_s` (the batch's map_scans.npz form), and the drive's
  extent (`bounds`)."""
  from pluggybot.perception.lidar import MAX_RANGE
  d = data / "liloc" / drive
  gt = read_gt(data / "liloc_meta" / "gt" / drive / "gt_poses.txt")
  yaw_u = np.unwrap(yaw_of(gt[:, 4:8]))
  scans = []
  for _, spec, (fx, fy, fyaw), ts, rr in laser_rigs(d, read_yaml_list(d / "transformations.yaml")):
    last = None
    for t, r in zip(ts + lag_s, rr):
      if t < gt[0, 0] or t > gt[-1, 0]:
        continue
      x, y = float(np.interp(t, gt[:, 0], gt[:, 1])), float(np.interp(t, gt[:, 0], gt[:, 2]))
      th = float(np.interp(t, gt[:, 0], yaw_u))
      if last is not None and math.hypot(x - last[0], y - last[1]) < LAY_MOVE_M \
          and abs(math.degrees(th - last[2])) < LAY_TURN_DEG:
        continue
      last = (x, y, th)
      a, g = laser_rays(spec, r, fyaw, MAX_RANGE)
      scans.append((t, (x, y, th), a, g, (fx, fy)))
  scans.sort(key=lambda s: s[0])   # the two lasers laid as they read, in time
  ms = {"pose": np.array([s[1] for s in scans]), "angles": np.concatenate([s[2] for s in scans]),
        "ranges": np.concatenate([s[3] for s in scans]), "count": np.array([len(s[2]) for s in scans]),
        "origin": np.array([s[4] for s in scans]), "stamp": np.array([s[0] for s in scans])}
  ms["free_from"] = np.zeros_like(ms["ranges"])
  ms["bounds"] = np.array((float(gt[:, 1].min() - MAP_MARGIN_M), float(gt[:, 2].min() - MAP_MARGIN_M),
                           float(gt[:, 1].max() + MAP_MARGIN_M), float(gt[:, 2].max() + MAP_MARGIN_M)))
  ms["lagS"] = np.array(lag_s)
  return ms


def liloc_map(data: pathlib.Path, out: pathlib.Path, drive: str = "mapping") -> dict:
  """The map's scans at `clock_lag`: OUT/map_scans_<drive>.npz."""
  ms = map_scans(data, drive, clock_lag(out))
  out.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out / f"map_scans_{drive}.npz", **ms)
  print(f"{drive}: {len(ms['count'])} scans laid (front + rear) at a lag of {float(ms['lagS']) * 1000:.0f} ms, "
        f"bounds {tuple(round(float(b), 1) for b in ms['bounds'])}")
  return ms


def pose_scan(rigs: list[tuple], gt: np.ndarray, t: float, base: tuple, lag_s: float):
  """A test pose's LIDAR scan: each laser's scan whose true time (its stamp
  plus `lag_s`) is nearest `t`, laid at the true pose of that time and
  re-expressed round the base (x, y, yaw) as (angles, ranges) from it: the
  matcher reads points, so one origin for both lasers moves only its 1 m
  cut, by the lasers' 0.3 m. Also the worst time apart, s."""
  from pluggybot.perception.lidar import MAX_RANGE
  x, y, yaw = base
  wx, wy, dts = [], [], []
  for _, spec, (fx, fy, fyaw), ts, rr in rigs:
    k = nearest(ts + lag_s, t)
    dts.append(abs(ts[k] + lag_s - t))
    lx, ly, _, lth = gt_at(gt, ts[k] + lag_s)
    a, g = laser_rays(spec, rr[k], fyaw, MAX_RANGE)
    hit = g < MAX_RANGE - 1e-6
    px, py = fx + g[hit] * np.cos(a[hit]), fy + g[hit] * np.sin(a[hit])
    wx.append(lx + math.cos(lth) * px - math.sin(lth) * py)
    wy.append(ly + math.sin(lth) * px + math.cos(lth) * py)
  ex, ey = np.concatenate(wx) - x, np.concatenate(wy) - y
  bx, by = math.cos(yaw) * ex + math.sin(yaw) * ey, -math.sin(yaw) * ex + math.cos(yaw) * ey
  return np.arctan2(by, bx), np.hypot(bx, by), max(dts)


def fit_from(grid, truth: tuple, angles, ranges) -> tuple[float, float, float]:
  """Where the matcher's own search and fit take a scan begun at the truth
  (no acceptance bar): its offset in the robot's frame (forward m, left m,
  heading deg)."""
  from pluggybot.mapping.scan_match import ScanMatcher
  from pluggybot.perception.lidar import MAX_RANGE
  x, y, th = truth
  m = ScanMatcher(grid, origin=(0.0, 0.0), max_range=MAX_RANGE)
  m.refresh(x, y)
  pts = m.points(np.asarray(angles, dtype=float), np.asarray(ranges, dtype=float), (0.0, 0.0))
  found = m._search(truth, pts)
  ex, ey, eth = m._fit(truth if found is None else found, pts)[0]
  c, s_ = math.cos(th), math.sin(th)
  return (c * (ex - x) + s_ * (ey - y), -s_ * (ex - x) + c * (ey - y),
          math.degrees((eth - th + math.pi) % (2 * math.pi) - math.pi))


def motion(gt: np.ndarray, yaw_u: np.ndarray, t: float, th: float) -> tuple[float, float]:
  """The true speed ahead (m/s) and turn rate (deg/s) at `t`."""
  k = int(np.clip(np.searchsorted(gt[:, 0], t), 2, len(gt) - 3))
  dt = gt[k + 2, 0] - gt[k - 2, 0]
  vx, vy = (gt[k + 2, 1] - gt[k - 2, 1]) / dt, (gt[k + 2, 2] - gt[k - 2, 2]) / dt
  return math.cos(th) * vx + math.sin(th) * vy, math.degrees((yaw_u[k + 2] - yaw_u[k - 2]) / dt)


def liloc_clock(data: pathlib.Path, out: pathlib.Path, lags=CLOCK_LAGS_S) -> dict:
  """The lasers' lag (OUT/clock.json), chosen by a rule fixed before any lag
  was tried: the lag at which the mapping drive's map is sharpest (fewest
  cells confidently occupied: a wall laid from the wrong place is laid
  twice). The mapping drive alone chooses; the static drive's test poses
  are read beside it, never to choose: the LIDAR's own fit from the truth
  (its offset against speed and turn rate) and bar 2's trials."""
  import depth_path as dp
  from pluggybot.mapping.frontier import OCC_THRESH
  meta = json.loads((out / "poses.json").read_text())
  frames = json.loads((out / "frames.json").read_text())
  d = data / "liloc" / "static_0"
  gt = read_gt(data / "liloc_meta" / "gt" / "static_0" / "gt_poses.txt")
  yaw_u = np.unwrap(yaw_of(gt[:, 4:8]))
  rigs = laser_rigs(d, read_yaml_list(d / "transformations.yaml"))
  rows = {}
  for lag in lags:
    grid = grid_of(map_scans(data, "mapping", lag))
    occupied = int((grid.grid > OCC_THRESH).sum())
    offs, placed, trials = [], 0, 0
    for p in meta["poses"]:
      truth = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
      t = frames[p["frame"]]["cams"]["color_ahead"]["t"]
      a, r, _ = pose_scan(rigs, gt, t, truth, lag)
      offs.append(fit_from(grid, truth, a, r) + motion(gt, yaw_u, t, truth[2]))
      res = dp.place(grid, truth, a, r, (0.0, 0.0))
      placed += sum(x["placed"] for x in res)
      trials += len(res)
    o = np.array(offs)
    tau = float(np.sum(o[:, 0] * o[:, 3]) / np.sum(o[:, 3] ** 2))
    tau_w = float(np.sum(o[:, 2] * o[:, 4]) / np.sum(o[:, 4] ** 2))
    rows[f"{lag:.3f}"] = {"lagS": lag, "occupied": occupied, "placed": placed, "trials": trials,
                          "medianAbs": {"fwdM": float(np.median(np.abs(o[:, 0]))), "leftM": float(np.median(np.abs(o[:, 1]))),
                                        "headingDeg": float(np.median(np.abs(o[:, 2])))},
                          "residualLagS": {"fromPosition": tau, "fromHeading": tau_w},
                          "corrHeadingTurn": float(np.corrcoef(o[:, 2], o[:, 4])[0, 1])}
    r_ = rows[f"{lag:.3f}"]
    print(f"lag {lag * 1000:+5.0f} ms: occupied {occupied}, placed {placed}/{trials}; LIDAR fit from the truth, "
          f"median |fwd| {r_['medianAbs']['fwdM'] * 100:.1f} cm, |left| {r_['medianAbs']['leftM'] * 100:.1f} cm, "
          f"|heading| {r_['medianAbs']['headingDeg']:.2f} deg; residual lag {tau * 1000:+.0f} / {tau_w * 1000:+.0f} ms",
          flush=True)
  best = min(rows.values(), key=lambda r: r["occupied"])
  res = {"lagS": best["lagS"], "rule": "the mapping drive's sharpest map (fewest occupied cells)", "lags": rows}
  (out / "clock.json").write_text(json.dumps(res, indent=1))
  print(f"chosen lag: {best['lagS'] * 1000:+.0f} ms")
  return res


CAM_LAGS_S = (-0.20, -0.15, -0.125, -0.10, -0.075, -0.05, 0.0, 0.05)


def cam_lag(out: pathlib.Path) -> float:
  f = out / "cam_clock.json"
  return float(json.loads(f.read_text())["lagS"]) if f.exists() else 0.0


def cam_scans(out: pathlib.Path) -> dict:
  """Every selected frame's camera bands, each from its own picture's
  measured depth and in the base frame at its own stamp (the band is the
  robot's, wherever it is laid): OUT/cam_scans.npz, made once."""
  import depth_path as dp
  import depth_score as ds
  path = out / "cam_scans.npz"
  if path.exists():
    return dict(np.load(path))
  meta = json.loads((out / "poses.json").read_text())
  frames = json.loads((out / "frames.json").read_text())
  ang = dp.bin_angles()
  stamp, angles, ranges, count = [], [], [], []
  for fi, (fname, fr) in enumerate(sorted(frames.items())):
    for view, c in sorted(fr["cams"].items()):
      cam = c["camera"]
      x, y, z, yaw = c["base"]
      zz = depth_m(out / "frames" / "depth" / f"{fname}__{view}.u16.gz", cam["width"], cam["height"])
      b, _ = ds.band(ds.world_points(zz, cam, c["K"]), np.array([x, y]), yaw, z - meta["baseOverFloorM"],
                     max_range=dp.MAX_RANGE_M)
      ok = np.isfinite(b)
      stamp.append(c.get("stamp", c["t"]))
      angles.append(ang[ok])
      ranges.append(b[ok])
      count.append(int(ok.sum()))
    if fi % 200 == 0:
      print(f"{fi + 1}/{len(frames)} frames banded", flush=True)
  cs = {"stamp": np.array(stamp), "angles": np.concatenate(angles), "ranges": np.concatenate(ranges),
        "count": np.array(count)}
  np.savez_compressed(path, **cs)
  return cs


def liloc_cam_clock(data: pathlib.Path, out: pathlib.Path, lags=CAM_LAGS_S) -> dict:
  """The cameras' lag (OUT/cam_clock.json), by the lasers' rule fixed before
  any camera lag was tried: the lag at which every selected frame's camera
  bands, laid at the true pose of each camera's stamp plus the lag, draw the
  sharpest map (fewest cells confidently occupied). Bar 2's trials are read
  after it is fixed, never to choose."""
  from pluggybot.mapping.frontier import OCC_THRESH
  cs = cam_scans(out)
  gt = read_gt(data / "liloc_meta" / "gt" / "static_0" / "gt_poses.txt")
  yaw_u = np.unwrap(yaw_of(gt[:, 4:8]))
  bounds = np.array((float(gt[:, 1].min() - MAP_MARGIN_M), float(gt[:, 2].min() - MAP_MARGIN_M),
                     float(gt[:, 1].max() + MAP_MARGIN_M), float(gt[:, 2].max() + MAP_MARGIN_M)))
  rows = {}
  for lag in lags:
    t = cs["stamp"] + lag
    pose = np.stack([np.interp(t, gt[:, 0], gt[:, 1]), np.interp(t, gt[:, 0], gt[:, 2]),
                     np.interp(t, gt[:, 0], yaw_u)], axis=1)
    ms = {"pose": pose, "angles": cs["angles"], "ranges": cs["ranges"], "count": cs["count"],
          "origin": np.zeros((len(t), 2)), "free_from": np.zeros_like(cs["ranges"]), "bounds": bounds}
    occupied = int((grid_of(ms).grid > OCC_THRESH).sum())
    rows[f"{lag:.3f}"] = {"lagS": lag, "occupied": occupied}
    print(f"camera lag {lag * 1000:+5.0f} ms: occupied {occupied}", flush=True)
  best = min(rows.values(), key=lambda r: r["occupied"])
  res = {"lagS": best["lagS"], "rule": "the camera bands' sharpest map (fewest occupied cells)", "lags": rows}
  (out / "cam_clock.json").write_text(json.dumps(res, indent=1))
  print(f"chosen camera lag: {best['lagS'] * 1000:+.0f} ms")
  return res


def liloc_cam_fit(data: pathlib.Path, out: pathlib.Path, lag: float, map_drive: str = "mapping") -> dict:
  """The cameras' lag by the lasers' own check (the rule that replaced the
  sharpness rule, which could not decide: straight driving moves a mistimed
  picture along the corridor's walls, and the map hardly changes). At every
  selected frame, each camera's measured-depth band laid at the true pose
  of its own stamp plus `lag`, the three joined round the base at the front
  camera's, fitted from that true pose on the drive's map (the matcher's
  search and fit, no acceptance bar); the heading offset regressed through
  zero on the turn rate is the residual lag (a corridor leaves the fit's
  place along it loose, its heading not); the position's read beside it.
  OUT/cam_fit_<lag ms>.json."""
  cs = cam_scans(out)
  frames = json.loads((out / "frames.json").read_text())
  gt = read_gt(data / "liloc_meta" / "gt" / "static_0" / "gt_poses.txt")
  yaw_u = np.unwrap(yaw_of(gt[:, 4:8]))
  grid = grid_of(np.load(out / f"map_scans_{map_drive}.npz"))
  ends = np.cumsum(cs["count"])
  starts = ends - cs["count"]

  def at(t):
    return (float(np.interp(t, gt[:, 0], gt[:, 1])), float(np.interp(t, gt[:, 0], gt[:, 2])),
            float(np.interp(t, gt[:, 0], yaw_u)))

  rows, k = [], 0
  for fname, fr in sorted(frames.items()):
    views = sorted(fr["cams"])
    stamps = {v: fr["cams"][v].get("stamp", fr["cams"][v]["t"]) for v in views}
    x0, y0, th0 = at(stamps["color_ahead"] + lag)
    wx, wy = [], []
    for v in views:
      sl = slice(starts[k], ends[k])
      assert abs(cs["stamp"][k] - stamps[v]) < 1e-9, "cam_scans out of step with frames.json"
      k += 1
      x, y, th = at(stamps[v] + lag)
      px, py = cs["ranges"][sl] * np.cos(cs["angles"][sl]), cs["ranges"][sl] * np.sin(cs["angles"][sl])
      wx.append(x + math.cos(th) * px - math.sin(th) * py)
      wy.append(y + math.sin(th) * px + math.cos(th) * py)
    ex, ey = np.concatenate(wx) - x0, np.concatenate(wy) - y0
    bx, by = math.cos(th0) * ex + math.sin(th0) * ey, -math.sin(th0) * ex + math.cos(th0) * ey
    fit = fit_from(grid, (x0, y0, th0), np.arctan2(by, bx), np.hypot(bx, by))
    rows.append(fit + motion(gt, yaw_u, stamps["color_ahead"] + lag, th0))
  o = np.array(rows)
  res = {"lagS": lag, "frames": len(o),
         "residualLagS": {"fromHeading": float(np.sum(o[:, 2] * o[:, 4]) / np.sum(o[:, 4] ** 2)),
                          "fromPosition": float(np.sum(o[:, 0] * o[:, 3]) / np.sum(o[:, 3] ** 2))},
         "corrHeadingTurn": float(np.corrcoef(o[:, 2], o[:, 4])[0, 1]),
         "medianAbs": {"fwdM": float(np.median(np.abs(o[:, 0]))), "leftM": float(np.median(np.abs(o[:, 1]))),
                       "headingDeg": float(np.median(np.abs(o[:, 2])))},
         "turnDegS": {"medianAbs": float(np.median(np.abs(o[:, 4]))), "over10": int((np.abs(o[:, 4]) > 10).sum())},
         "rows": o.tolist()}
  (out / f"cam_fit_{round(lag * 1000):+d}.json").write_text(json.dumps(res))
  r = res["residualLagS"]
  print(f"camera lag {lag * 1000:+.0f} ms over {len(o)} frames: residual lag {r['fromHeading'] * 1000:+.0f} ms from "
        f"heading (corr {res['corrHeadingTurn']:+.2f}), {r['fromPosition'] * 1000:+.0f} ms from position; fit from the "
        f"truth median |fwd| {res['medianAbs']['fwdM'] * 100:.1f} cm, |left| {res['medianAbs']['leftM'] * 100:.1f} cm, "
        f"|heading| {res['medianAbs']['headingDeg']:.2f} deg; turn rate median {res['turnDegS']['medianAbs']:.1f} deg/s, "
        f"{res['turnDegS']['over10']} frames over 10 deg/s", flush=True)
  return res


def liloc_cam_lag(data: pathlib.Path, out: pathlib.Path) -> dict:
  """The second rule, whole: `liloc_cam_fit` at lag 0, the lag it gives
  rounded to 25 ms, checked there (its residual within 25 ms, or the lag
  stays 0): OUT/cam_clock.json, the sharpness rule's rows kept beside."""
  first = liloc_cam_fit(data, out, 0.0)
  tau = round(first["residualLagS"]["fromHeading"] / 0.025) * 0.025
  second = liloc_cam_fit(data, out, tau) if tau != 0.0 else first
  ok = abs(second["residualLagS"]["fromHeading"]) <= 0.025
  path = out / "cam_clock.json"
  old = json.loads(path.read_text()) if path.exists() else {}
  res = {"lagS": tau if ok else 0.0, "rule": "the walk frames' heading offset against the turn rate (the sharpness "
         "rule could not decide)", "checked": ok,
         "fits": {f"{first['lagS']:.3f}": {k: v for k, v in first.items() if k != "rows"},
                  f"{second['lagS']:.3f}": {k: v for k, v in second.items() if k != "rows"}},
         "sharpness": old.get("lags", old.get("sharpness"))}
  path.write_text(json.dumps(res, indent=1))
  print(f"chosen camera lag: {res['lagS'] * 1000:+.0f} ms ({'checked' if ok else 'NOT confirmed: kept at 0'})")
  return res


#: LILocBench's cameras by the batch's view names (one camera each way).
LILOC_VIEWS = {"front": "color_ahead", "left": "color_left", "right": "color_right"}
#: The floor is found in the front camera's depth among points within this
#: of the base's height, m, and fits a plane to this, m.
FLOOR_BAND_M, FLOOR_TOL_M = 0.30, 0.02


def quat_mat(q) -> np.ndarray:
  x, y, z, w = (float(v) for v in q)
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def chain(transforms: list[dict], parent: str, child: str) -> np.ndarray:
  """The 4x4 pose of `child` in `parent` through the transforms' tree."""
  by_child = {t["child"]: t for t in transforms}
  T = np.eye(4)
  c = child
  while c != parent:
    t = by_child[c]
    M = np.eye(4)
    M[:3, :3] = quat_mat([t["rotation"][k] for k in "xyzw"])
    M[:3, 3] = [t["translation"][k] for k in "xyz"]
    T = M @ T
    c = t["parent"]
  return T


def intrinsics(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, int, int]:
  k = mini_yaml(path.read_text())
  return (np.array(k["K"], dtype=float).reshape(3, 3), np.array(k["distortion_coefficients"], dtype=float),
          int(k["width"]), int(k["height"]))


def register(depth_mm: np.ndarray, Kd: np.ndarray, T_c_d: np.ndarray, Kc: np.ndarray, w: int, h: int) -> np.ndarray:
  """The depth imager's frame laid into the (pinhole) colour picture from
  its own place: per colour pixel the nearest point's axial depth, m (NaN
  none)."""
  v, u = np.nonzero(depth_mm > 0)
  z = depth_mm[v, u].astype(float) / 1000.0
  p = np.stack([(u - Kd[0, 2]) / Kd[0, 0] * z, (v - Kd[1, 2]) / Kd[1, 1] * z, z])
  q = T_c_d[:3, :3] @ p + T_c_d[:3, 3:4]
  ok = q[2] > 0.05
  q = q[:, ok]
  uc = np.round(Kc[0, 0] * q[0] / q[2] + Kc[0, 2]).astype(np.int64)
  vc = np.round(Kc[1, 1] * q[1] / q[2] + Kc[1, 2]).astype(np.int64)
  inside = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
  flat = vc[inside] * w + uc[inside]
  out = np.full(w * h, np.inf)
  np.minimum.at(out, flat, q[2, inside])
  out[~np.isfinite(out)] = np.nan
  return out.reshape(h, w)


def cam_dict(T_w_opt: np.ndarray, K: np.ndarray, w: int, h: int) -> dict:
  """The batch's camera: its place and axes (OpenCV optical: x right, y
  down, z ahead) in the world."""
  R = T_w_opt[:3, :3]
  return {"pos": T_w_opt[:3, 3].tolist(), "forward": R[:, 2].tolist(), "up": (-R[:, 1]).tolist(),
          "right": R[:, 0].tolist(), "width": w, "height": h,
          "fovy": math.degrees(2 * math.atan(h / 2 / K[1, 1]))}


def base_T(x: float, y: float, z: float, yaw: float) -> np.ndarray:
  T = np.eye(4)
  c, s = math.cos(yaw), math.sin(yaw)
  T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
  T[:3, 3] = [x, y, z]
  return T


def floor_z_of(P: np.ndarray, z_base: float, rng: np.random.Generator) -> float | None:
  """A level floor's height in one picture's world points: the most points
  within `FLOOR_TOL_M` of one height near the base's (RANSAC on heights
  alone, the floor being level), then their median; None if too few."""
  z = P[..., 2][int(P.shape[0] * 0.5):].reshape(-1)
  z = z[np.isfinite(z) & (np.abs(z - z_base) < FLOOR_BAND_M)]
  if len(z) < 500:
    return None
  best, best_n = None, 0
  for c in rng.choice(z, size=min(200, len(z)), replace=False):
    n = int((np.abs(z - c) < FLOOR_TOL_M).sum())
    if n > best_n:
      best, best_n = c, n
  if best_n < 0.2 * len(z):
    return None
  return float(np.median(z[np.abs(z - best) < FLOOR_TOL_M]))


def liloc_truth(data: pathlib.Path, out: pathlib.Path) -> dict:
  """Every selected frame's pinhole colour picture and registered depth, and
  the poses in the batch's form (truth/poses.json's), with each pose's floor
  measured in its front camera's depth; each camera placed at the true pose
  of its stamp plus the cameras' lag (`cam_lag`), its `t` that true time."""
  import cv2
  import depth_score as ds
  sel = json.loads((out / "select.json").read_text())
  d = data / "liloc" / "static_0"
  gt = read_gt(data / "liloc_meta" / "gt" / "static_0" / "gt_poses.txt")
  tf = read_yaml_list(d / "transformations.yaml")
  cams = {}
  for c in LILOC_CAMERAS:
    Kc, dist, w, h = intrinsics(d / f"camera_{c}" / "color" / "intrinsics.yaml")
    Kd, _, _, _ = intrinsics(d / f"camera_{c}" / "depth" / "intrinsics.yaml")
    e = mini_yaml((d / f"camera_{c}" / "extrinsics_depth_to_color.yaml").read_text())
    T_c_d = np.eye(4)
    T_c_d[:3, :3] = quat_mat([e["rotation"][k] for k in "xyzw"])
    T_c_d[:3, 3] = [e["translation"][k] for k in "xyz"]
    cams[c] = {"Kc": Kc, "dist": dist, "w": w, "h": h, "Kd": Kd, "T_c_d": T_c_d,
               "T_b_opt": chain(tf, "base_link", f"camera_{c}_color_optical_frame")}
  for sub in ("png", "depth"):
    (out / "frames" / sub).mkdir(parents=True, exist_ok=True)
  frames, lag = {}, cam_lag(out)
  for fi, (fname, fr) in enumerate(sorted(sel["frames"].items())):
    frames[fname] = {"d": fr["d"], "cams": {}}
    for c, info in fr["cams"].items():
      cm = cams[c]
      x, y, z, yaw = gt_at(gt, info["tColor"] + lag)
      T_w_opt = base_T(x, y, z, yaw) @ cm["T_b_opt"]
      view = LILOC_VIEWS[c]
      name = f"{fname}__{view}"
      png = out / "frames" / "png" / f"{name}.png"
      dep = out / "frames" / "depth" / f"{name}.u16.gz"
      if not (png.exists() and dep.exists()):
        img = cv2.imread(str(d / info["color"]), cv2.IMREAD_COLOR)
        und = cv2.undistort(img, cm["Kc"], cm["dist"], None, cm["Kc"])
        cv2.imwrite(str(png), und)
        raw = cv2.imread(str(d / info["depth"]), cv2.IMREAD_UNCHANGED)
        zc = register(raw, cm["Kd"], cm["T_c_d"], cm["Kc"], cm["w"], cm["h"])
        mm = np.where(np.isfinite(zc), np.clip(np.round(zc * 1000), 1, 65534), 0).astype("<u2")
        with gzip.open(dep, "wb", compresslevel=6) as f:
          f.write(mm.tobytes())
      frames[fname]["cams"][view] = {"t": info["tColor"] + lag, "stamp": info["tColor"], "base": [x, y, z, yaw],
                                     "camera": cam_dict(T_w_opt, cm["Kc"], cm["w"], cm["h"]),
                                     "K": {"fx": cm["Kc"][0, 0], "fy": cm["Kc"][1, 1], "cx": cm["Kc"][0, 2],
                                           "cy": cm["Kc"][1, 2]}}
    if fi % 100 == 0:
      print(f"{fi + 1}/{len(sel['frames'])} frames", flush=True)
  # the floor: each pose's front camera, its depth as world points
  rng = np.random.default_rng(816)
  offs = []
  for p in sel["poses"]:
    f = frames[p["frame"]]["cams"]["color_ahead"]
    with gzip.open(out / "frames" / "depth" / f"{p['frame']}__color_ahead.u16.gz") as g:
      mm = np.frombuffer(g.read(), dtype="<u2").reshape(f["camera"]["height"], f["camera"]["width"])
    zc = np.where(mm > 0, mm / 1000.0, np.nan)
    P = ds.world_points(zc, f["camera"], f["K"])
    fz = floor_z_of(P, f["base"][2], rng)
    p["floorMeasured"] = fz
    if fz is not None:
      offs.append(f["base"][2] - fz)
  off = float(np.median(offs))
  poses = []
  for p in sel["poses"]:
    fr = frames[p["frame"]]["cams"]
    x, y, z, yaw = fr["color_ahead"]["base"]
    poses.append({"name": p["name"], "flight": "liloc", "frame": p["frame"], "walk": p["walk"],
                  "pelvis": [x, y, z], "yaw": yaw, "floorZ": z - off, "floorMeasured": p["floorMeasured"],
                  "views": {v: c["camera"] for v, c in fr.items()}, "K": {v: c["K"] for v, c in fr.items()}})
  (out / "frames.json").write_text(json.dumps(frames))
  (out / "poses.json").write_text(json.dumps({"poses": poses, "baseOverFloorM": off,
                                              "floorSpreadM": float(np.std(offs)), "floorN": len(offs)}))
  print(f"base over the floor: median {off * 100:.1f} cm, spread {np.std(offs) * 100:.1f} cm over {len(offs)} "
        f"of {len(sel['poses'])} poses")
  return {"poses": poses}


def depth_m(path: pathlib.Path, w: int, h: int) -> np.ndarray:
  """A u16.gz depth picture (whole mm, 0 none) in m, NaN where none."""
  with gzip.open(path) as g:
    mm = np.frombuffer(g.read(), dtype="<u2").reshape(h, w)
  return np.where(mm > 0, mm / 1000.0, np.nan)


def liloc_bands(data: pathlib.Path, out: pathlib.Path) -> dict:
  """Each test pose's truth in the batch's form (OUT/truth/<pose>.npz):
  each camera's band from its measured depth (three_<view>, seen_<view>)
  round the base (`origin`), and the two lasers' scans nearest the front
  picture at `clock_lag` (`pose_scan`: lidar_*, origin 0)."""
  import depth_path as dp
  import depth_score as ds
  meta = json.loads((out / "poses.json").read_text())
  frames = json.loads((out / "frames.json").read_text())
  d = data / "liloc" / "static_0"
  gt = read_gt(data / "liloc_meta" / "gt" / "static_0" / "gt_poses.txt")
  tf = read_yaml_list(d / "transformations.yaml")
  rigs, lag = laser_rigs(d, tf), clock_lag(out)
  (out / "truth").mkdir(exist_ok=True)
  rows = {}
  for p in meta["poses"]:
    fr = frames[p["frame"]]["cams"]
    x, y, yaw = p["pelvis"][0], p["pelvis"][1], p["yaw"]
    keep = {"origin": np.array([x, y])}
    for view, c in fr.items():
      cam = c["camera"]
      z = depth_m(out / "frames" / "depth" / f"{p['frame']}__{view}.u16.gz", cam["width"], cam["height"])
      b, seen = ds.band(ds.world_points(z, cam, c["K"]), keep["origin"], yaw, p["floorZ"], max_range=dp.MAX_RANGE_M)
      keep[f"three_{view}"], keep[f"seen_{view}"] = b, seen
    a, r, dt = pose_scan(rigs, gt, fr["color_ahead"]["t"], (x, y, yaw), lag)
    keep["lidar_angles"], keep["lidar_ranges"] = a, r
    keep["lidar_origin"] = np.zeros(2)
    np.savez_compressed(out / "truth" / f"{p['name']}.npz", **keep)
    near = {v: float(np.mean(np.isfinite(keep[f"three_{v}"][keep[f"seen_{v}"]]))) for v in fr}
    rows[p["name"]] = {"lidarDtS": dt, "lidarPoints": int(len(r)), "readShare": near}
  (out / "truth" / "summary.json").write_text(json.dumps(rows))
  dts = [r["lidarDtS"] for r in rows.values()]
  print(f"{len(rows)} poses, lasers at a lag of {lag * 1000:.0f} ms: within {max(dts) * 1000:.0f} ms of the front "
        f"picture; laser points "
        f"median {np.median([r['lidarPoints'] for r in rows.values()]):.0f}")
  for v in ("color_ahead", "color_left", "color_right"):
    s = [r["readShare"][v] for r in rows.values()]
    print(f"  {v}: measured depth reads a surface on {np.median(s):.2f} of its seen bearings (median)")
  return rows


def liloc_place(out: pathlib.Path, map_drive: str = "mapping") -> dict:
  """Bar 2's trials and the loose measure's at every test pose, on the map
  the mapping drive's lasers laid at its true poses: the lasers' own scan,
  the same on the joined views' bearings alone, and the three cameras'
  measured depth joined (`truth`, the true depth a model is held to)."""
  import depth_path as dp
  import depth_score as ds
  meta = json.loads((out / "poses.json").read_text())
  grid = grid_of(np.load(out / f"map_scans_{map_drive}.npz"))
  ang = dp.bin_angles()
  rows = {}
  for i, p in enumerate(meta["poses"]):
    tb = np.load(out / "truth" / f"{p['name']}.npz")
    truth = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
    seen = np.zeros(ds.BEARINGS, dtype=bool)
    for v in p["views"]:
      seen |= tb[f"seen_{v}"]
    b = dp.join([tb[f"three_{v}"] for v in p["views"]])
    ok = np.isfinite(b)
    la, lr = tb["lidar_angles"], tb["lidar_ranges"]
    on = seen[ds.bins_of(la)]
    srcs = {"lidar": (la, lr), "lidar_in_view": (la[on], lr[on]), "truth": (ang[ok], b[ok])}
    rows[p["name"]] = {s: {"strict": dp.place(grid, truth, a, r, (0.0, 0.0)),
                           "loose": dp.place_loose(grid, truth, a, r, (0.0, 0.0))} for s, (a, r) in srcs.items()}
    if i % 10 == 0:
      print(f"{i + 1}/{len(meta['poses'])} poses", flush=True)
  (out / f"place_{map_drive}.json").write_text(json.dumps(rows))
  for s in ("lidar", "lidar_in_view", "truth"):
    st = [t for r in rows.values() for t in r[s]["strict"]]
    lo = [t for r in rows.values() for t in r[s]["loose"]]
    whys = {}
    for t in st:
      whys[t["why"]] = whys.get(t["why"], 0) + 1
    print(f"{s:14s} placed {sum(t['placed'] for t in st)}/{len(st)}  {whys}")
    print(f"{'':14s} loose: brought in {sum(t['broughtIn'] for t in lo)}/{len(lo)}, moved off "
          f"{sum(t['movedOff'] for t in lo)}, accepted {sum(t['accepted'] for t in lo)}")
  return rows


# ---- DIODE --------------------------------------------------------------

#: The rule a DIODE view is kept by, fixed before any is scored: a floor
#: plane found in the picture's lower `DIODE_LOW` (at least `DIODE_AGREE` of
#: its points within `DIODE_TOL_M`, its normal within `DIODE_UP_DEG` of the
#: picture's up, the camera `DIODE_H_M` over it), and at least
#: `DIODE_BOTTOM_SHARE` of the bottom fifth of the picture on it (within
#: `DIODE_ON_M`): the views that show floor in their lower part, as the
#: robot's cameras always do. A plane that horizontal surface may be a desk
#: or a counter (seen 2026-12-21, before any model was scored on DIODE): every
#: view of one scan stands at the scanner's one place, so a view is kept only
#: where its plane is level (`DIODE_ROLL_DEG`: the scanner levels itself),
#: within the crops' tilts (`DIODE_PITCH_DEG`) and at the scan's floor
#: (`DIODE_SAME_M` of the lowest surface any such view of that scan shows).
DIODE_LOW, DIODE_AGREE, DIODE_TOL_M, DIODE_UP_DEG = 0.4, 0.15, 0.02, 45.0
DIODE_H_M, DIODE_BOTTOM_SHARE, DIODE_ON_M = (0.3, 3.0), 0.30, 0.03
DIODE_ROLL_DEG, DIODE_PITCH_DEG, DIODE_SAME_M = 5.0, 35.0, 0.05
#: DIODE's pixels are taller than wide (60 x 45 deg into 1024 x 768); its
#: pictures are made square-pixelled for the models, this many rows.
DIODE_ROWS = 735


def diode_floor(P: np.ndarray, valid: np.ndarray, rng: np.random.Generator):
  """The floor plane (unit normal pointing up, offset: n . p + c = 0) in a
  view's camera-frame points, by RANSAC on the lower part; None if not found."""
  h = P.shape[0]
  low = valid.copy()
  low[: int(h * (1 - DIODE_LOW))] = False
  p = P[low]
  if len(p) < 2000:
    return None
  p = p[rng.choice(len(p), size=min(len(p), 30000), replace=False)]
  up_img = np.array([0.0, -1.0, 0.0])
  best, best_n = None, 0
  for _ in range(400):
    i = rng.choice(len(p), 3, replace=False)
    n = np.cross(p[i[1]] - p[i[0]], p[i[2]] - p[i[0]])
    nn = np.linalg.norm(n)
    if nn < 1e-9:
      continue
    n /= nn
    if n @ up_img < 0:
      n = -n
    if math.degrees(math.acos(min(1.0, n @ up_img))) > DIODE_UP_DEG:
      continue
    c = -n @ p[i[0]]
    k = int((np.abs(p @ n + c) < DIODE_TOL_M).sum())
    if k > best_n:
      best, best_n = (n, c), k
  if best is None or best_n < DIODE_AGREE * len(p):
    return None
  n, c = best
  q = p[np.abs(p @ n + c) < DIODE_TOL_M]
  ctr = q.mean(axis=0)
  n = np.linalg.eigh(np.cov((q - ctr).T))[1][:, 0]   # the least-spread direction
  if n @ up_img < 0:
    n = -n
  return n, float(-n @ ctr)


def diode(data: pathlib.Path, out: pathlib.Path) -> dict:
  """Every indoor view's floor, the camera's height and tilt over it, the
  views kept, and for each kept view its picture made square-pixelled and its
  laser depth beside it in whole mm, in a frame of its own: the floor at
  z = 0, the camera over the origin, its heading along +x."""
  import cv2
  import depth_score as ds
  fx, fy, cx, cy = DIODE_K
  rng = np.random.default_rng(816)
  for sub in ("png", "depth"):
    (out / sub).mkdir(parents=True, exist_ok=True)
  views = []
  for f in sorted(data.glob("*/*/*.png")):
    b = str(f)[:-4]
    name = f.name[:-4]
    d = np.load(b + "_depth.npy", allow_pickle=False)[..., 0].astype(float)
    m = np.load(b + "_depth_mask.npy", allow_pickle=False) > 0
    h, w = d.shape
    z = np.where(m & (d > 0), d, np.nan)
    v, u = np.mgrid[0:h, 0:w]
    P = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1)
    valid = np.isfinite(z)
    row = {"name": name, "scene": f.parts[-3], "scan": f.parts[-2], "kept": False}
    fl = diode_floor(P, valid, rng)
    if fl is None:
      row["why"] = "no floor plane in the lower part"
      views.append(row)
      continue
    n, c = fl
    height = c   # the camera (origin) stands c over the plane n . p + c = 0
    bottom = valid.copy()
    bottom[: int(h * 0.8)] = False
    on = np.abs(P[bottom] @ n + c) < DIODE_ON_M
    share = float(on.sum() / max(bottom.sum(), 1))
    fwd = np.array([0.0, 0.0, 1.0])
    pitch = math.degrees(math.asin(np.clip(-fwd @ n, -1, 1)))   # + looking down
    right = np.array([1.0, 0.0, 0.0])
    roll = math.degrees(math.asin(np.clip(right @ n, -1, 1)))
    row.update({"heightM": float(height), "pitchDeg": pitch, "rollDeg": roll, "bottomFloorShare": share})
    if not (DIODE_H_M[0] <= height <= DIODE_H_M[1]):
      row["why"] = f"camera {height:.2f} m over the plane"
    elif abs(roll) > DIODE_ROLL_DEG or abs(pitch) > DIODE_PITCH_DEG:
      row["why"] = f"plane not level (roll {roll:.0f}, pitch {pitch:.0f} deg)"
    elif share < DIODE_BOTTOM_SHARE:
      row["why"] = f"{share:.0%} of the bottom fifth on the plane"
    else:
      row["kept"] = True
    # the view's own frame: up = n, heading = the camera's forward on the floor
    x_w = fwd - (fwd @ n) * n
    x_w /= np.linalg.norm(x_w)
    y_w = np.cross(n, x_w)
    R_wc = np.stack([x_w, y_w, n])           # camera-frame vector -> world
    s = DIODE_ROWS / h
    K = {"fx": fx, "fy": fy * s, "cx": cx, "cy": (cy + 0.5) * s - 0.5}
    row["camera"] = {"pos": [0.0, 0.0, float(height)], "forward": (R_wc @ fwd).tolist(),
                     "up": (R_wc @ np.array([0.0, -1.0, 0.0])).tolist(), "right": (R_wc @ right).tolist(),
                     "width": w, "height": DIODE_ROWS}
    row["K"] = K
    row["_files"] = (str(f), b)
    views.append(row)
  # the scan's floor: the lowest surface (the camera highest over it) any kept view shows
  floor_of = {}
  for v in views:
    if v["kept"]:
      floor_of[v["scan"]] = max(floor_of.get(v["scan"], 0.0), v["heightM"])
  for row in views:
    if row["kept"] and row["heightM"] < floor_of[row["scan"]] - DIODE_SAME_M:
      row["kept"] = False
      row["why"] = f"a surface {floor_of[row['scan']] - row['heightM']:.2f} m over the scan's floor"
  for row in views:
    fpath, b = row.pop("_files", (None, None))
    if row["kept"]:
      f, name, K = pathlib.Path(fpath), row["name"], row["K"]
      d = np.load(b + "_depth.npy", allow_pickle=False)[..., 0].astype(float)
      m = np.load(b + "_depth_mask.npy", allow_pickle=False) > 0
      h, w = d.shape
      z = np.where(m & (d > 0), d, np.nan)
      img = cv2.imread(str(f), cv2.IMREAD_COLOR)
      cv2.imwrite(str(out / "png" / f"{name}.png"), cv2.resize(img, (w, DIODE_ROWS), interpolation=cv2.INTER_AREA))
      zs = cv2.resize(np.nan_to_num(z, nan=0.0).astype(np.float32), (w, DIODE_ROWS),
                      interpolation=cv2.INTER_NEAREST)
      mm = np.where(zs > 0, np.clip(np.round(zs * 1000), 1, 65534), 0).astype("<u2")
      with gzip.open(out / "depth" / f"{name}.u16.gz", "wb", compresslevel=6) as g:
        g.write(mm.tobytes())
      # the check: the resampled depth laid in the view's frame puts the floor at 0
      zz = np.where(mm > 0, mm / 1000.0, np.nan)
      Pw = ds.world_points(zz, row["camera"], K)
      fl_z = Pw[..., 2][int(DIODE_ROWS * 0.8):]
      row["floorCheckM"] = float(np.nanmedian(fl_z[np.abs(fl_z) < 0.05])) if np.isfinite(fl_z).any() else None
  res = {"views": views, "rule": {"low": DIODE_LOW, "agree": DIODE_AGREE, "tolM": DIODE_TOL_M,
                                  "upDeg": DIODE_UP_DEG, "heightM": DIODE_H_M, "bottomShare": DIODE_BOTTOM_SHARE,
                                  "onM": DIODE_ON_M, "rollDeg": DIODE_ROLL_DEG, "pitchDeg": DIODE_PITCH_DEG,
                                  "sameM": DIODE_SAME_M}}
  (out / "diode.json").write_text(json.dumps(res))
  kept = [v for v in views if v["kept"]]
  why = {}
  for v in views:
    if not v["kept"]:
      k = ("no floor plane" if v["why"].startswith("no") else "camera height" if v["why"].startswith("camera")
           else "not level" if v["why"].startswith("plane") else "over the floor" if v["why"].startswith("a ")
           else "too little floor at the bottom")
      why[k] = why.get(k, 0) + 1
  print(f"{len(kept)} of {len(views)} views kept; dropped: " + ", ".join(f"{k} {n}" for k, n in why.items()))
  if kept:
    hs = np.array([v["heightM"] for v in kept])
    ps = np.array([v["pitchDeg"] for v in kept])
    print(f"kept: camera {hs.min():.2f}-{hs.max():.2f} m over the floor (median {np.median(hs):.2f}); pitch "
          f"{ps.min():.0f} to {ps.max():.0f} deg down (median {np.median(ps):.0f})")
  return res


def grid_of(ms, bounds=None):
  """The map the matcher is scored against, laid as `depth_path.load_map`
  lays the batch's."""
  from pluggybot.mapping.occupancy_grid import GRAZE_M, OccupancyGrid
  from pluggybot.navigator import GRID_M
  from pluggybot.perception.lidar import MAX_RANGE
  ms = dict(ms)   # an npz read in a loop unpacks the whole array at every index
  gx0, gy0, gx1, gy1 = ms["bounds"] if bounds is None else bounds
  grid = OccupancyGrid(x_min=gx0, y_min=gy0, x_max=gx1, y_max=gy1, resolution=GRID_M)
  ends = np.cumsum(ms["count"])
  for i, end in enumerate(ends):
    sl = slice(end - ms["count"][i], end)
    grid.update(tuple(ms["pose"][i]), ms["angles"][sl], ms["ranges"][sl], MAX_RANGE,
                origin=tuple(ms["origin"][i]), free_from=ms["free_from"][sl], graze_m=GRAZE_M)
  return grid


def seg_counted(seg_path: pathlib.Path, table: dict, kinds=None) -> np.ndarray:
  """The pixels a photograph's fairness count stands on: the segmentation's
  classes of the agreed kinds (`table`: seg/ade_kinds.json), or of `kinds`
  alone (the sized count: `depth_path.AGREED_SIZED`, which drops pictures)."""
  from PIL import Image
  seg = np.asarray(Image.open(seg_path)).astype(np.int64) - 1
  return np.isin(seg, [i for i, k in enumerate(table["kindOfAde"]) if k and (kinds is None or k in kinds)])


def flat(root: pathlib.Path) -> dict:
  """The proposed refinement of the fairness count (`depth_path.counted_off_flat`)
  on every LILocBench pose view and DIODE kept view the segmentation has
  labelled: ROOT/real/flat.json, each view's largest flat surface's share
  and its count recounted."""
  import zlib
  import depth_path as dp
  real = root / "real"
  table = json.loads((real / "seg" / "ade_kinds.json").read_text())
  rows = {}

  def one(name, depth, K, seg):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    counted = seg_counted(seg, table) if seg.exists() else None
    if counted is None:
      rows[name] = {"flat": dp.flat_share(depth, K, rng), "counted": None, "countedOffFlat": None}
      return
    share, off = dp.counted_off_flat(depth, K, counted, rng)
    # the sized count (Ben, 2026-12-21: the headline): its kinds alone, the
    # flat-surface rule applied, off the same plane (the same stream)
    sized = seg_counted(seg, table, dp.AGREED_SIZED)
    _, off_s = dp.counted_off_flat(depth, K, sized, np.random.default_rng(zlib.crc32(name.encode())))
    rows[name] = {"flat": share, "counted": float(counted.mean()), "countedOffFlat": off,
                  "fair": bool(counted.mean() >= dp.FAIR_SHARE), "countedSized": float(sized.mean()),
                  "countedSizedOffFlat": off_s, "fairSized": bool(off_s >= dp.FAIR_SHARE)}

  meta = json.loads((real / "liloc" / "poses.json").read_text())
  frames = json.loads((real / "liloc" / "frames.json").read_text())
  for p in meta["poses"]:
    for view, c in frames[p["frame"]]["cams"].items():
      name = f"{p['frame']}__{view}"
      z = depth_m(real / "liloc" / "frames" / "depth" / f"{name}.u16.gz", c["camera"]["width"], c["camera"]["height"])
      one(name, z, c["K"], real / "seg" / "liloc" / f"{name}.png")
  for v in json.loads((real / "diode" / "diode.json").read_text())["views"]:
    if v["kept"]:
      z = depth_m(real / "diode" / "depth" / f"{v['name']}.u16.gz", v["camera"]["width"], v["camera"]["height"])
      one(v["name"], z, v["K"], real / "seg" / "diode" / f"{v['name']}.png")
  (real / "flat.json").write_text(json.dumps(rows))
  for what, pick in (("LILocBench", lambda k: k.startswith("liloc")), ("DIODE", lambda k: not k.startswith("liloc"))):
    rs = {k: r for k, r in rows.items() if pick(k) and r["counted"] is not None}
    fair = [k for k, r in rs.items() if r["counted"] >= dp.FAIR_SHARE]
    out = [k for k in fair if rs[k]["countedOffFlat"] < dp.FAIR_SHARE]
    print(f"{what}: {len(rs)} views labelled, fair {len(fair)} by the plan's count; one surface fills "
          f"{sum(1 for k in fair if rs[k]['flat'] >= dp.FLAT_SHARE)} of those; the refined count sets apart {len(out)}")
    sized = [k for k, r in rs.items() if r["countedSized"] >= dp.FAIR_SHARE]
    print(f"  the sized count: {len(sized)} fair on its kinds alone, {sum(r['fairSized'] for r in rs.values())} "
          f"with the flat-surface rule (the headline)")
  return rows


# ---- the wheels' own reckoning, and the scores ---------------------------

def liloc_legs(data: pathlib.Path, out: pathlib.Path) -> dict:
  """Where the wheels' odometry alone would place each walk frame's base,
  laid from its pose's own frame (the robot knows how it moved, not where it
  started), per camera at that camera's stamp: OUT/legs.json
  {"<frame>__<view>": [x, y, yaw]}."""
  import depth_frames as df
  frames = json.loads((out / "frames.json").read_text())
  meta = json.loads((out / "poses.json").read_text())
  odo = np.loadtxt(data / "liloc" / "static_0" / "dingo_velocity_controller" / "odom.txt", usecols=range(8))
  oyaw = np.unwrap(yaw_of(odo[:, 4:8]))

  def odom(t):
    return (float(np.interp(t, odo[:, 0], odo[:, 1])), float(np.interp(t, odo[:, 0], odo[:, 2])),
            float(np.interp(t, odo[:, 0], oyaw)))

  rows, off = {}, []
  for p in meta["poses"]:
    for view in LILOC_VIEWS.values():
      a = frames[p["frame"]]["cams"][view]
      oa = odom(a["t"])
      for fname in p["walk"]:
        c = frames[fname]["cams"][view]
        x, y, th = df.compose((a["base"][0], a["base"][1], a["base"][3]), df.relative(oa, odom(c["t"])))
        rows[f"{fname}__{view}"] = [x, y, th]
        if fname == p["walk"][0]:
          off.append(math.hypot(x - c["base"][0], y - c["base"][1]))
  (out / "legs.json").write_text(json.dumps(rows))
  print(f"the wheels' reckoning at each walk's first frame: median {np.median(off) * 100:.1f} cm off, "
        f"max {max(off) * 100:.1f} cm")
  return rows


def _pooled_tables(acc: dict, label: str) -> dict:
  import depth_near as dn
  import depth_path as dp
  import depth_score as ds
  out = {}
  print(f"\n== {label}: coverage / median cm / invented, by distance ==")
  for key in sorted(acc):
    s = [dp.pooled([r[i] for r in acc[key]]) for i in range(len(dp.BINS_M))]
    ok1 = s[0]["coverage"] >= ds.BAR_COVERAGE and s[0]["median_m"] <= ds.BAR_ERROR_M
    out[key] = {"bins": s, "views": len(acc[key]), "bar1": ok1, "third": s[0]["phantom"] <= dn.PHANTOM_BAR}
    print(f"{key:40s} {len(acc[key]):4d} " + " ".join(f"{x['coverage']:6.3f}/{x['median_m'] * 100:5.1f}/{x['phantom']:6.3f}"
                                                     for x in s) + ("  bar1" if ok1 else "")
          + ("  third" if out[key]["third"] else ""))
  return out


def _place_both(grid, truth, b: np.ndarray, seen: np.ndarray) -> dict:
  import depth_path as dp
  ang = dp.bin_angles()
  ok = np.isfinite(b) & seen
  return {"strict": dp.place(grid, truth, ang[ok], b[ok], (0.0, 0.0)),
          "loose": dp.place_loose(grid, truth, ang[ok], b[ok], (0.0, 0.0))}


def _place_table(placed: dict, label: str) -> dict:
  out = {}
  tr = placed.pop("truth", None)
  if tr is None:
    return out

  def rates(d):
    st, lo = d["strict"], d["loose"]
    return (sum(t["placed"] for t in st), len(st), sum(t["broughtIn"] for t in lo),
            sum(t["movedOff"] for t in lo), len(lo))

  t = rates(tr)
  print(f"-- {label}: the measured depth placed {t[0]}/{t[1]} strict; loose brought in {t[2]}/{t[4]}, moved off {t[3]}")
  for name in sorted(placed, key=lambda n: -rates(placed[n])[2]):
    r = rates(placed[name])
    loose_ok = (r[2] / r[4] >= 0.9 * t[2] / t[4]) if t[2] else False
    out[name] = {"strict": [r[0], r[1]], "loose": [r[2], r[4]], "movedOff": r[3], "truthLoose": [t[2], t[4]],
                 "truthMovedOff": t[3], "loosePass": bool(loose_ok and r[3] <= t[3])}
    print(f"   {name:40s} strict {r[0]:4d}/{r[1]:4d}  loose in {r[2]:4d}/{r[4]:4d} off {r[3]:4d}  "
          f"{'PASS' if out[name]['loosePass'] else 'fail'}")
  return out


def score_c(root: pathlib.Path, bands: pathlib.Path) -> dict:
  """Part C's scores from the pod's bands (BANDS/bands/liloc/<pose>.npz,
  BANDS/bands/diode/<name>.npz): every single-picture model variant against the
  cameras' and the scanner's measured depth -- bar 1 and the third bar by
  distance, over each count's fair views (the sized count with the
  flat-surface rule, the headline; the plan's beside), and on LILocBench the
  robot placed from those views joined, strict and loose, on the mapping
  drive's map beside the measured depth's own: ROOT/real/scores_c.json."""
  import depth_path as dp
  import depth_score as ds
  real = root / "real"
  L = real / "liloc"
  flat_rows = json.loads((real / "flat.json").read_text())
  meta = json.loads((L / "poses.json").read_text())
  grid = grid_of(np.load(L / "map_scans_mapping.npz"))
  summary = {}
  for fk in ("fairSized", "fair"):
    count = "the sized count with the flat-surface rule" if fk == "fairSized" else "the plan's count"
    acc, placed = {}, {}
    for p in meta["poses"]:
      tb = np.load(L / "truth" / f"{p['name']}.npz")
      mb = np.load(bands / "bands" / "liloc" / f"{p['name']}.npz")
      fair = [v for v in p["views"] if flat_rows.get(f"{p['frame']}__{v}", {}).get(fk)]
      for k in mb.files:
        key, view = k.split("|")
        if view in fair:
          acc.setdefault(key, []).append(dp.compare_bins(mb[k].astype(float), tb[f"three_{view}"], tb[f"seen_{view}"]))
      if not fair:
        continue
      seen = np.zeros(ds.BEARINGS, dtype=bool)
      for v in fair:
        seen |= tb[f"seen_{v}"]
      truth = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
      for key in {k.split("|")[0] for k in mb.files} | {"truth"}:
        if key == "truth":
          b = dp.join([tb[f"three_{v}"] for v in fair])
        elif all(f"{key}|{v}" in mb.files for v in fair):
          b = dp.join([mb[f"{key}|{v}"].astype(float) for v in fair])
        else:
          continue
        r = _place_both(grid, truth, b, seen)
        d = placed.setdefault(key, {"strict": [], "loose": []})
        d["strict"] += r["strict"]
        d["loose"] += r["loose"]
    summary.setdefault(fk, {})["liloc"] = _pooled_tables(acc, f"LILocBench, fair views by {count}")
    summary[fk]["liloc_place"] = _place_table(placed, f"LILocBench placing, {count}")
    acc = {}
    for v in json.loads((real / "diode" / "diode.json").read_text())["views"]:
      if not v["kept"] or not flat_rows.get(v["name"], {}).get(fk):
        continue
      z = depth_m(real / "diode" / "depth" / f"{v['name']}.u16.gz", v["camera"]["width"], v["camera"]["height"])
      tband, tseen = ds.band(ds.world_points(z, v["camera"], v["K"]), np.zeros(2), 0.0, 0.0, max_range=dp.MAX_RANGE_M)
      mb = np.load(bands / "bands" / "diode" / f"{v['name']}.npz")
      for k in mb.files:
        acc.setdefault(k.split("|")[0], []).append(dp.compare_bins(mb[k].astype(float), tband, tseen))
    summary[fk]["diode"] = _pooled_tables(acc, f"DIODE, fair views by {count}")
  (real / "scores_c.json").write_text(json.dumps(summary))
  return summary


def placed_bands(bands_p: dict, fair: list[str]) -> dict:
  """The bands placed at one pose, by name, from its fair views: a band laid from
  the three cameras' frames together (`...|all3`), and a method's that reads each
  camera's frames apart (Video Depth Anything: `...|ahead`, `...|left`, `...|right`)
  as those bands joined (`...|each3`), each fair view's from its own camera."""
  import depth_path as dp
  out, names = {}, {n for n, _ in bands_p}
  for name in {n for n in names if n.endswith("|all3")}:
    if all((name, v) in bands_p for v in fair):
      out[name] = dp.join([bands_p[name, v] for v in fair])
  for stem in {n.rsplit("|", 1)[0] for n in names if n.endswith("|ahead")}:
    own = {v: f"{stem}|{v.removeprefix('color_')}" for v in fair}
    if all((own[v], v) in bands_p for v in fair):
      out[f"{stem}|each3"] = dp.join([bands_p[own[v], v] for v in fair])
  return out


def score_liloc_b(root: pathlib.Path, bands: pathlib.Path, what: str) -> dict:
  """Part B on LILocBench's real frames: `fused` (each walk frame's single-
  picture band, BANDS/bands/liloc/<frame>.npz, carried to the pose by its true base
  or the wheels' reckoning: each camera's own frames, and the three cameras'
  together) or a multi-view method's (BANDS/mbands/liloc/<what>/<pose>.npz),
  scored as `score_c` scores a single picture: ROOT/real/scores_liloc_<what>.json."""
  import depth_frames as df
  import depth_path as dp
  import depth_score as ds
  real = root / "real"
  L = real / "liloc"
  flat_rows = json.loads((real / "flat.json").read_text())
  meta = json.loads((L / "poses.json").read_text())
  frames = json.loads((L / "frames.json").read_text())
  legs = json.loads((L / "legs.json").read_text())
  grid = grid_of(np.load(L / "map_scans_mapping.npz"))
  per_pose = {}
  for p in meta["poses"]:
    to = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
    bands_p = {}
    if what == "fused":
      fb = {f: np.load(bands / "bands" / "liloc" / f"{f}.npz") for f in p["walk"]}
      # the two models laid on every walking frame (`depth_frames.FUSED_KEYS`): a band the smoke laid
      # for another model on a frame or two is no walk
      have = {k.split("|")[0] for z in fb.values() for k in z.files}
      for key in [k for k in df.FUSED_KEYS if k in have]:
        for src in df.SOURCES:
          moved = {}
          for view in LILOC_VIEWS.values():
            moved[view] = []
            for f in p["walk"]:
              if f"{key}|{view}" not in fb[f].files:
                continue
              base = frames[f]["cams"][view]["base"]
              frm = (base[0], base[1], base[3]) if src == "true" else tuple(legs[f"{f}__{view}"])
              moved[view].append(df.rebin(fb[f][f"{key}|{view}"], frm, to))
          for cam_name, view in LILOC_VIEWS.items():
            bands_p[f"{key}|{src}|{cam_name}", view] = dp.join(moved[view])
          joined = dp.join([b for v in moved.values() for b in v])
          for view in LILOC_VIEWS.values():
            bands_p[f"{key}|{src}|all3", view] = joined
    else:
      with np.load(bands / "mbands" / "liloc" / what / f"{p['name']}.npz") as z:
        for k in z.files:
          parts = k.split("|")
          if len(parts) == 4:
            bands_p[f"{parts[0]}|{parts[1]}|{parts[2]}", parts[3]] = z[k].astype(float)
    per_pose[p["name"]] = bands_p
  summary = {}
  for fk in ("fairSized", "fair"):
    count = "the sized count with the flat-surface rule" if fk == "fairSized" else "the plan's count"
    acc, placed = {}, {}
    for p in meta["poses"]:
      tb = np.load(L / "truth" / f"{p['name']}.npz")
      fair = [v for v in p["views"] if flat_rows.get(f"{p['frame']}__{v}", {}).get(fk)]
      for (name, view), b in per_pose[p["name"]].items():
        if view in fair:
          acc.setdefault(name, []).append(dp.compare_bins(b, tb[f"three_{view}"], tb[f"seen_{view}"]))
      if not fair:
        continue
      seen = np.zeros(ds.BEARINGS, dtype=bool)
      for v in fair:
        seen |= tb[f"seen_{v}"]
      truth = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
      todo = {"truth": dp.join([tb[f"three_{v}"] for v in fair]), **placed_bands(per_pose[p["name"]], fair)}
      for name, b in todo.items():
        r = _place_both(grid, truth, b, seen)
        d = placed.setdefault(name, {"strict": [], "loose": []})
        d["strict"] += r["strict"]
        d["loose"] += r["loose"]
    summary.setdefault(fk, {})["bins"] = _pooled_tables(acc, f"LILocBench, {what}, fair views by {count}")
    summary[fk]["place"] = _place_table(placed, f"LILocBench placing, {what}, {count}")
  (real / f"scores_liloc_{what}.json").write_text(json.dumps(summary))
  return summary


# ---- the contact sheets ------------------------------------------------

def seg_lit(img_path: pathlib.Path, seg_path: pathlib.Path, table: dict):
  """A photograph with the pixels its fairness count stands on lit by kind
  (`depth_path.KIND_RGB`), off the segmentation's classes (`table`:
  seg/ade_kinds.json, the labeller's own mapping)."""
  from PIL import Image
  import depth_path as dp
  img = np.asarray(Image.open(img_path).convert("RGB")).astype(float)
  seg = np.asarray(Image.open(seg_path)).astype(np.int64) - 1
  for k in table["kinds"]:
    m = np.isin(seg, [i for i, kk in enumerate(table["kindOfAde"]) if kk == k])
    img[m] = img[m] * 0.35 + np.array(dp.KIND_RGB[k]) * 0.65
  return Image.fromarray(img.astype(np.uint8))


def _seg_caption(r: dict) -> str:
  parts = sorted(((v, k) for k, v in r["share"].items() if v >= 0.001), reverse=True)
  return " ".join(f"{k[:5]} {v * 100:.1f}" for v, k in parts[:2]) or "none"


def sheets(root: pathlib.Path) -> None:
  """Part C's contact sheets with the fairness counts (ROOT/real/sheets):
  DIODE's kept views with what the count stands on lit, and a sample of the
  views the keep rule set apart with why; LILocBench's every pose view
  (left, ahead, right a pose), the unfair ones larger, and the fair ones
  nearest the threshold lit. A view is fair when the segmentation's agreed
  kinds cover `depth_path.FAIR_SHARE` of it."""
  from PIL import Image
  import depth_path as dp
  real = root / "real"
  out = real / "sheets"
  out.mkdir(exist_ok=True)
  table = json.loads((real / "seg" / "ade_kinds.json").read_text())
  lit_note = "lit: orange furniture, magenta frame, cyan door, green step, violet fence"
  # DIODE
  dio = json.loads((real / "diode" / "diode.json").read_text())
  fair = json.loads((real / "seg" / "diode" / "fair.json").read_text())
  kept = [v for v in dio["views"] if v["kept"]]
  items = []
  for v in kept:
    r = fair[v["name"]]
    img = seg_lit(real / "diode" / "png" / f"{v['name']}.png", real / "seg" / "diode" / f"{v['name']}.png", table)
    items.append((img, f"scan {v['scan'][-3:]}: {v['heightM']:.2f} m up, {v['pitchDeg']:.0f}° down\n"
                       f"{r['agreed'] * 100:.1f}%: {_seg_caption(r)}", dp.GREEN if r["fair"] else dp.RED))
  n_fair = sum(fair[v["name"]]["fair"] for v in kept)
  dp.sheet(items, out / "diode_kept.png", 6, 320, f"DIODE indoors: the {len(kept)} views kept (floor in the lower "
           f"part, level, at the scan's floor); fair {n_fair}; {lit_note}", aspect=735 / 1024)
  dropped = [v for v in dio["views"] if not v["kept"]]
  items = []
  for v in dropped[:: max(1, len(dropped) // 36)][:36]:
    raw = root / "data" / "diode" / "val" / "indoors" / v["scene"] / v["scan"] / f"{v['name']}.png"
    items.append((Image.open(raw).convert("RGB"), f"{v['name']}\n{v['why']}", dp.GREY))
  dp.sheet(items, out / "diode_set_apart.png", 6, 320, f"DIODE indoors: {len(items)} of the {len(dropped)} views the "
           f"keep rule set apart, with why (fixed before any model was scored)", aspect=768 / 1024)
  # LILocBench
  meta = json.loads((real / "liloc" / "poses.json").read_text())
  fair = json.loads((real / "seg" / "liloc" / "fair.json").read_text())
  flat_rows = json.loads((real / "flat.json").read_text()) if (real / "flat.json").exists() else {}
  flat_of = {k: r["flat"] for k, r in flat_rows.items()}
  names = []
  items = []

  def flat_out(n):
    r = flat_rows.get(n)
    return r is not None and r["countedOffFlat"] is not None and r["countedOffFlat"] < dp.FAIR_SHARE

  for p in meta["poses"]:
    for view in ("color_left", "color_ahead", "color_right"):
      name = f"{p['frame']}__{view}"
      if name not in fair:
        continue
      names.append(name)
      r = fair[name]
      img = Image.open(real / "liloc" / "frames" / "png" / f"{name}.png").convert("RGB")
      border = dp.RED if not r["fair"] else (dp.ORANGE if flat_out(name) else dp.GREEN)
      items.append((img, f"{p['name'][-3:]} {view[6]} {r['agreed'] * 100:.1f}% flat {flat_of.get(name, 0) * 100:.0f}"
                         f"\n{_seg_caption(r)}", border))
  n_fair = sum(fair[n]["fair"] for n in names)
  n_flat = sum(fair[n]["fair"] and flat_out(n) for n in names)
  dp.sheet(items, out / "liloc_all.png", 12, 200, f"LILocBench static drive: {len(names)} views ({len(meta['poses'])} "
           f"poses x left, ahead, right); fair by the plan's count {n_fair} (green + orange), unfair red; orange "
           f"{n_flat} = set apart by the proposed refinement (a surface filling the view takes its pixels back)",
           aspect=0.75)
  near = sorted((n for n in names if fair[n]["fair"] and flat_of.get(n, 0) >= dp.FLAT_SHARE - 0.10),
                key=lambda n: -flat_of[n])
  items = [(seg_lit(real / "liloc" / "frames" / "png" / f"{n}.png", real / "seg" / "liloc" / f"{n}.png", table),
            f"{n} flat {flat_of[n] * 100:.1f}%\n{fair[n]['agreed'] * 100:.1f}% -> "
            f"{flat_rows[n]['countedOffFlat'] * 100:.1f}% off it: {_seg_caption(fair[n])}",
            dp.ORANGE if flat_out(n) else dp.GREEN) for n in near]
  if items:
    dp.sheet(items, out / "liloc_flat.png", 6, 320, f"LILocBench: views fair by the plan's count whose largest flat "
             f"surface holds {dp.FLAT_SHARE - 0.10:.0%} or more of the measured pixels, most first; from "
             f"{dp.FLAT_SHARE:.0%} only counted pixels off it count (orange: then under "
             f"{dp.FAIR_SHARE:.0%}, set apart); {lit_note}", aspect=0.75)
  unfair = [n for n in names if not fair[n]["fair"]]
  items = [(seg_lit(real / "liloc" / "frames" / "png" / f"{n}.png", real / "seg" / "liloc" / f"{n}.png", table),
            f"{n} {fair[n]['agreed'] * 100:.2f}%\ntop: " + ", ".join(t[0] for t in fair[n]["top"][:3]), dp.RED)
           for n in unfair]
  if items:
    dp.sheet(items, out / "liloc_unfair.png", 6, 320, f"LILocBench: the {len(items)} unfair views (under "
             f"{dp.FAIR_SHARE * 100:.0f} % on the agreed kinds), set apart; {lit_note}", aspect=0.75)
  margin = sorted((n for n in names if fair[n]["fair"]), key=lambda n: fair[n]["agreed"])[:24]
  items = [(seg_lit(real / "liloc" / "frames" / "png" / f"{n}.png", real / "seg" / "liloc" / f"{n}.png", table),
            f"{n} {fair[n]['agreed'] * 100:.2f}%\n{_seg_caption(fair[n])}", dp.GREEN) for n in margin]
  if items:
    dp.sheet(items, out / "liloc_margin.png", 6, 320, f"LILocBench: the {len(items)} fair views nearest the threshold, "
             f"what the count stands on {lit_note}", aspect=0.75)


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--liloc-select", metavar="DATA", type=pathlib.Path)
  ap.add_argument("--listing", type=pathlib.Path, help="the static drive's member list (liloc_list.py's JSON)")
  ap.add_argument("--liloc-map", metavar="DATA", type=pathlib.Path)
  ap.add_argument("--drive", default="mapping")
  ap.add_argument("--liloc-truth", metavar="DATA", type=pathlib.Path)
  ap.add_argument("--liloc-clock", metavar="DATA", type=pathlib.Path, help="the lasers' lag: OUT/clock.json")
  ap.add_argument("--liloc-cam-clock", metavar="DATA", type=pathlib.Path,
                  help="the cameras' lag: OUT/cam_clock.json (needs a first --liloc-truth)")
  ap.add_argument("--liloc-cam-lag", metavar="DATA", type=pathlib.Path,
                  help="the cameras' lag by the walk frames' heading against the turn rate: OUT/cam_clock.json")
  ap.add_argument("--liloc-bands", metavar="DATA", type=pathlib.Path)
  ap.add_argument("--liloc-place", action="store_true", help="bar 2 and the loose measure on OUT's truth")
  ap.add_argument("--diode", metavar="DATA", type=pathlib.Path, help="DIODE's val/indoors")
  ap.add_argument("--flat", metavar="ROOT", type=pathlib.Path, help="the flat-surface measure on C's views")
  ap.add_argument("--sheets", metavar="ROOT", type=pathlib.Path, help="Part C's contact sheets (ROOT: round 2's)")
  ap.add_argument("--liloc-legs", metavar="DATA", type=pathlib.Path,
                  help="the wheels' reckoning of every walk frame: OUT/legs.json")
  ap.add_argument("--score-c", metavar="ROOT", type=pathlib.Path, help="Part C's scores from --bands (ROOT: round 2's)")
  ap.add_argument("--score-liloc-b", metavar="WHAT", help="Part B on LILocBench: 'fused' or a multi-view method")
  ap.add_argument("--bands", type=pathlib.Path, help="the pull's root, holding the pod's bands/<set>/ and mbands/<set>/<method>/")
  ap.add_argument("--out", type=pathlib.Path)
  a = ap.parse_args()
  if a.liloc_legs:
    liloc_legs(a.liloc_legs, a.out)
  if a.score_c:
    score_c(a.score_c, a.bands)
  if a.score_liloc_b:
    score_liloc_b(a.out, a.bands, a.score_liloc_b)
  if a.liloc_select:
    liloc_select(a.liloc_select, a.out, a.listing)
  if a.liloc_clock:
    liloc_clock(a.liloc_clock, a.out)
  if a.liloc_map:
    liloc_map(a.liloc_map, a.out, a.drive)
  if a.liloc_cam_clock:
    liloc_cam_clock(a.liloc_cam_clock, a.out)
  if a.liloc_cam_lag:
    liloc_cam_lag(a.liloc_cam_lag, a.out)
  if a.liloc_truth:
    liloc_truth(a.liloc_truth, a.out)
  if a.liloc_bands:
    liloc_bands(a.liloc_bands, a.out)
  if a.liloc_place:
    liloc_place(a.out, a.drive)
  if a.diode:
    diode(a.diode, a.out)
  if a.flat:
    flat(a.flat)
  if a.sheets:
    sheets(a.sheets)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
