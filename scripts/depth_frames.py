"""#816 round 2, Part B: the frames a camera takes as the robot walks to each of
the three.js batch's poses (`depth_path.py`'s ROOT), placed from the flights'
dense logs (`humanoid_drift_spike.py --dense`, flown again identical).

`--views ROOT --dense A.npz,B.npz --out DIR`: for each pose, a frame every
`STEP_M` of the robot's walk over the last `WALK_M` before it, the waist
straight as the walker holds it, from both ordinary cameras; then the robot's
look round at the pose, the batch's three facings with `LOOK_EXTRA_DEG`
between them; and the head-turned set, the navigation camera turned
`HEAD_DEG` each way at every walking frame, as a neck or side cameras would
allow. Each frame is drawn as if the robot stood there, as the batch drew its
poses (the walk's bob and sway left out). Frames on one walk are shared by
the poses along it: a frame belongs to the walk's own grid, one every
`STEP_M` of the distance walked. Writes DIR/views.json (the eye's requests)
and DIR/index.json: each pose's frames, oldest first, each with its camera
as drawn (the truth) and as the legs' own reckoning would place it (legs and
IMU alone, no LIDAR, laid from the pose: the robot knows how it moved, not
where it started).

`--check ROOT --out DIR`: the fairness count on every walking frame, by both
counts (`depth_path.AGREED`, `AGREED_SIZED`), as the batch's views are
counted. `--flat ROOT --out DIR`: the flat-surface measure on the batch's
views and the walking frames (informational in the sim). `--sheets ROOT
--out DIR`: the contact sheets (DIR/sheets/).

`--truth-corridors ROOT --out DIR`: the true depth's corridor in every view
facing ahead, the batch's and every forward walking frame's
(DIR/corridor_truth.json). `--walking-corridor --out DIR`: the corridor
measure over the forward walking frames, from the pod's single-picture bands
(DIR/bands/): DIR/walking_corridor.json.

`--score-b WHAT --root ROOT --out DIR`: Part B at the batch's poses: `fused`
(each walking frame's single-picture band carried to the pose by its true
camera or the legs' reckoning, `rebin`, and joined with the pose's facings)
or a multi-view method's (DIR/mbands/WHAT/, laid by the pod's
`mbands_r2.py`): bars 1 and 3 over each count's fair views, bar 2 against
the true depth's own rate on the same bearings, the error by the frames
joined and the corridor at the poses (DIR/scores_WHAT.json, tables_WHAT.json).
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

from pluggybot.mapping.scan_match import INLIER_M

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

#: The walk before each pose that the frames are taken from, m, and the
#: distance walked between two frames, m (the plan Ben approved).
WALK_M, STEP_M = 2.0, 0.10
#: A walking frame this near the pose is the pose's own view, m.
OWN_M = 0.05
#: The look round's extra facings between the batch's (waist deg; left +).
LOOK_EXTRA_DEG = (20.0, 40.0, -20.0, -40.0)
#: The head-turned set: the navigation camera turned this far each way, deg.
HEAD_DEG = 60.0
CAMERAS = {"nav": "nav_eye", "color": "color_eye"}


def facing_name(deg: float) -> str:
  return {0.0: "ahead", 60.0: "left", -60.0: "right"}.get(deg, f"{'l' if deg > 0 else 'r'}{abs(deg):.0f}")


def head_name(deg: float) -> str:
  return f"h{'l' if deg > 0 else 'r'}{abs(deg):.0f}"


def cam_in_pelvis(m, d, degs) -> dict:
  """Each camera's pose in the pelvis's frame (the robot standing at the
  origin facing +x on a floor at 0), at each waist angle: what `_stand`
  then `_cam` give anywhere, turned and moved."""
  from depth_spike import _cam, _stand, _turn_waist
  out = {}
  for cam, site in CAMERAS.items():
    out[cam] = {}
    for deg in degs:
      _stand(m, d, 0.0, 0.0, 0.0, 0.0)
      _turn_waist(m, d, deg)
      c = _cam(m, d, site)
      out[cam][deg] = {k: np.asarray(c[k], dtype=float) for k in ("pos", "forward", "up", "right")} | {"fovy": c["fovy"]}
  return out


def place(local: dict, x: float, y: float, th: float, floor_z: float) -> dict:
  """A camera's world pose from its pose in the pelvis's frame."""
  c, s_ = math.cos(th), math.sin(th)
  R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
  out = {k: (R @ local[k]).tolist() for k in ("forward", "up", "right")}
  out["pos"] = (R @ local["pos"] + np.array([x, y, floor_z])).tolist()
  out["fovy"] = local["fovy"]
  return out


def compose(a, b):
  """Pose a then b (x, y, th)."""
  c, s_ = math.cos(a[2]), math.sin(a[2])
  return (a[0] + c * b[0] - s_ * b[1], a[1] + s_ * b[0] + c * b[1], a[2] + b[2])


def relative(a, b):
  """b seen from a: inverse(a) then b."""
  c, s_ = math.cos(a[2]), math.sin(a[2])
  dx, dy = b[0] - a[0], b[1] - a[1]
  return (c * dx + s_ * dy, -s_ * dx + c * dy, (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi)


def walked(rows: np.ndarray) -> np.ndarray:
  """The distance walked by each tick, m (the truth's path)."""
  return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rows[:, 1]), np.diff(rows[:, 2])))])


def views(root: pathlib.Path, dense: list[pathlib.Path], out: pathlib.Path) -> None:
  from depth_spike import AWAY_M, HEIGHT, WIDTH, _floor_under, _stand, _world
  meta = json.loads((root / "truth" / "poses.json").read_text())
  m, d = _world()
  degs = sorted({0.0, 60.0, -60.0, HEAD_DEG, -HEAD_DEG, *LOOK_EXTRA_DEG})
  local = cam_in_pelvis(m, d, degs)
  logs = {}
  for f in dense:
    z = np.load(f)
    logs[f.stem.removesuffix("_dense")] = {"rows": z["rows"], "phase": z["phase"], "s": walked(z["rows"])}
  frames, index, floor_cache = {}, [], {}

  def floor_at(x, y):
    key = (round(x, 3), round(y, 3))
    if key not in floor_cache:
      _stand(m, d, AWAY_M, AWAY_M, 0.0)
      floor_cache[key] = _floor_under(m, d, x, y)[0]
    return floor_cache[key]

  worst = 0.0
  for p in meta["poses"]:
    log = logs[p["flight"]]
    rows, s = log["rows"], log["s"]
    i_p = int(np.argmin(np.abs(rows[:, 0] - p["t"])))
    S = s[i_p]
    truth_p = (p["x"], p["y"], p["yaw"])
    odo_p = tuple(rows[i_p, 4:7])
    # the batch's own views, rebuilt from the pelvis: the check that `place` is `_stand`
    for facing, deg in (("ahead", 0.0), ("left", 60.0), ("right", -60.0)):
      for cam in CAMERAS:
        got = place(local[cam][deg], p["x"], p["y"], p["yaw"], p["floorZ"])
        want = p["views"][f"{cam}_{facing}"]
        worst = max(worst, float(np.max(np.abs(np.asarray(got["pos"]) - want["pos"]))),
                    float(np.max(np.abs(np.asarray(got["forward"]) - want["forward"]))))
    walk = []
    for k in range(int(math.ceil((S - WALK_M) / STEP_M)), int(math.floor((S - OWN_M) / STEP_M)) + 1):
      if k < 0:
        continue
      i = int(np.searchsorted(s, k * STEP_M))
      if i >= i_p:
        continue
      fname = f"{p['flight']}_s{k:05d}"
      x, y, th = (float(v) for v in rows[i, 1:4])
      fz = floor_at(x, y)
      legs = compose(truth_p, relative(odo_p, tuple(rows[i, 4:7])))
      if fname not in frames:
        frames[fname] = {"t": float(rows[i, 0]), "pelvis": [x, y, th, fz]}
      walk.append({"name": fname, "t": round(float(rows[i, 0]), 2), "true": [x, y, th, fz],
                   "legs": [legs[0], legs[1], legs[2], fz], "phase": str(log["phase"][i])})
    index.append({"pose": p["name"], "flight": p["flight"], "walkedM": round(float(S), 3),
                  "truth": [p["x"], p["y"], p["yaw"], p["floorZ"]], "walk": walk,
                  "legsOffAtStartM": round(math.hypot(walk[0]["legs"][0] - walk[0]["true"][0],
                                                      walk[0]["legs"][1] - walk[0]["true"][1]), 4) if walk else None})
  # the eye's requests: every walking frame from both cameras and the turned
  # navigation camera; every pose's look round between the batch's facings
  reqs = []

  def req(name, cam_pose):
    reqs.append({"name": name, "camera": {"pos": cam_pose["pos"], "forward": cam_pose["forward"],
                                          "up": cam_pose["up"], "fovy": cam_pose["fovy"],
                                          "width": WIDTH, "height": HEIGHT}})

  for fname, fr in sorted(frames.items()):
    x, y, th, fz = fr["pelvis"]
    for cam in CAMERAS:
      req(f"{fname}__{cam}_ahead", place(local[cam][0.0], x, y, th, fz))
    for deg in (HEAD_DEG, -HEAD_DEG):
      req(f"{fname}__nav_{head_name(deg)}", place(local["nav"][deg], x, y, th, fz))
  for p in meta["poses"]:
    for deg in LOOK_EXTRA_DEG:
      for cam in CAMERAS:
        req(f"{p['name']}__{cam}_{facing_name(deg)}", place(local[cam][deg], p["x"], p["y"], p["yaw"], p["floorZ"]))
  out.mkdir(parents=True, exist_ok=True)
  (out / "views.json").write_text(json.dumps(reqs))
  cam_table = {cam: {str(deg): {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in loc.items()}
                     for deg, loc in t.items()} for cam, t in local.items()}
  (out / "index.json").write_text(json.dumps({"walkM": WALK_M, "stepM": STEP_M, "lookExtraDeg": LOOK_EXTRA_DEG,
                                              "headDeg": HEAD_DEG, "camInPelvis": cam_table, "poses": index}))
  n_walk = sum(1 for r in reqs if r["name"].endswith(("nav_ahead", "color_ahead")) and "_s" in r["name"])
  n_head = sum(1 for r in reqs if "_h" in r["name"].split("__")[1])
  n_look = len(reqs) - n_walk - n_head
  short = sum(1 for e in index if len(e["walk"]) < int(WALK_M / STEP_M) - 1)
  legs = [e["legsOffAtStartM"] for e in index if e["legsOffAtStartM"] is not None]
  print(f"{len(frames)} walking frames over {len(index)} poses ({short} with less than {WALK_M:.0f} m walked "
        f"before them); requests: {n_walk} walking (both cameras), {n_head} head-turned, {n_look} look-round; "
        f"{len(reqs)} in all")
  print(f"the batch's views rebuilt from the pelvis: worst difference {worst:.2e}")
  print(f"the legs' reckoning {WALK_M:.0f} m back: median {np.median(legs) * 100:.1f} cm off, "
        f"p90 {np.percentile(legs, 90) * 100:.1f} cm, max {max(legs) * 100:.1f} cm")


def _right(cam: dict) -> list[float]:
  """A request's camera's right (forward x up): the eye is handed none."""
  return np.cross(np.asarray(cam["forward"], dtype=float), np.asarray(cam["up"], dtype=float)).tolist()


def counted_of(eye: pathlib.Path, name: str, cam: dict, K: dict, kinds: np.ndarray, doorways: list, floor_z: float):
  """A drawn view's depth (m), the pixels its fairness count stands on as
  `depth_path.check_pose` counts a pose's view (the agreed kinds and the
  doorways seen through), each agreed kind's share, and the pixels the sized
  count stands on (`depth_path.AGREED_SIZED`)."""
  import depth_path as dp
  cam = dict(cam, right=_right(cam)) if "right" not in cam else cam
  zt = dp.from_mm(dp.load_u16(eye / "depth" / f"{name}.u16.gz"))
  lab = dp.load_u16(eye / "label" / f"{name}.u16.gz")
  kind = kinds[np.minimum(lab, len(kinds) - 1)]
  kind[lab >= len(kinds)] = dp.KINDS.index("other")
  door = dp.doorway_counted(cam, K, zt, doorways, floor_z)
  share = {k: float(np.mean(kind == dp.KINDS.index(k))) for k in dp.AGREED if k != "doorway"}
  share["doorway"] = float(door.mean())
  counted, sized = dp.counted_masks(kind, door)
  return zt, counted, share, sized


def check_frame(args) -> dict:
  """One walking frame's fairness count (`counted_of`)."""
  import depth_path as dp
  frames, name, cam, K, kinds, doorways, floor_z = args
  _, counted, share, sized = counted_of(pathlib.Path(frames) / "eye", name, cam, K, kinds, doorways, floor_z)
  c, cs = float(counted.mean()), float(sized.mean())
  return {name: {"share": share, "counted": c, "fair": bool(c >= dp.FAIR_SHARE),
                 "countedSized": cs, "fairSized": bool(cs >= dp.FAIR_SHARE)}}


def check(root: pathlib.Path, frames: pathlib.Path, jobs: int = 2) -> dict:
  """The batch's fairness count on every forward walking frame drawn with
  its labels (the corridor's extra views; the plan scores the corridor on
  the poses' own views): FRAMES/check_fwd.json, resumable. MuJoCo drew none
  of these frames, so the batch's mismatch check has nothing to compare."""
  from multiprocessing import Pool
  import depth_path as dp
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  labels = json.loads((frames / "eye" / "labels.json").read_text())
  if labels != json.loads((root / "eye" / "labels.json").read_text()):
    raise SystemExit("the frames' label table is not the batch's: the kinds would not carry over")
  kinds, _ = dp.kind_table(labels)
  floor = {p["name"]: p["floorZ"] for p in meta["poses"]}
  frame_floor = {}
  for e in json.loads((frames / "index.json").read_text())["poses"]:
    for f in e["walk"]:
      frame_floor[f["name"]] = floor[e["pose"]]
  out_path = frames / "check_fwd.json"
  rows = json.loads(out_path.read_text()) if out_path.exists() else {}
  work = []
  for v in json.loads((frames / "views.json").read_text()):
    frame, view = v["name"].split("__")
    if view not in ("nav_ahead", "color_ahead") or "fairSized" in rows.get(v["name"], {}):
      continue
    if (frames / "eye" / "label" / f"{v['name']}.u16.gz").exists():
      work.append((str(frames), v["name"], v["camera"], camj[view], kinds, meta["doorways"], frame_floor[frame]))
  with Pool(jobs, maxtasksperchild=50) as pool:
    for i, r in enumerate(pool.imap_unordered(check_frame, work, chunksize=8)):
      rows.update(r)
      if i % 500 == 0:
        print(f"{i + 1}/{len(work)} frames", flush=True)
  out_path.write_text(json.dumps(rows))
  for cam in ("nav", "color"):
    vs = [r for n, r in rows.items() if n.endswith(f"{cam}_ahead")]
    print(f"{cam}: {len(vs)} walking frames counted, fair {sum(r['fair'] for r in vs)} by the plan's count, "
          f"{sum(r.get('fairSized', False) for r in vs)} by the sized count")
  return rows


def flat_view(args) -> tuple[str, float]:
  import zlib
  import depth_path as dp
  name, path, K = args
  z = dp.from_mm(dp.load_u16(pathlib.Path(path)))
  return name, dp.flat_share(z, K, np.random.default_rng(zlib.crc32(name.encode())))


def recount_view(args) -> tuple[str, float]:
  """A view's count once a surface filling it takes its own pixels back
  (`depth_path.counted_off_flat`)."""
  import zlib
  import depth_path as dp
  eye, name, cam, K, kinds, doorways, floor_z = args
  zt, counted, _, _ = counted_of(pathlib.Path(eye), name, cam, K, kinds, doorways, floor_z)
  return name, dp.counted_off_flat(zt, K, counted, np.random.default_rng(zlib.crc32(name.encode())))[1]


def flat(root: pathlib.Path, frames: pathlib.Path, jobs: int = 2) -> dict:
  """The proposed refinement of the fairness count (`depth_path.counted_off_flat`)
  on the batch's own views and every walking frame drawn with its depth, to
  show what it would change in the sim: each view's largest flat surface's
  share (FRAMES/flat.json) and, where that fills a fair view, its count
  recounted (FRAMES/flat_recount.json)."""
  from multiprocessing import Pool
  import depth_path as dp
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  kinds, _ = dp.kind_table(json.loads((root / "eye" / "labels.json").read_text()))
  chk = json.loads((root / "check.json").read_text())["views"]
  fwd = json.loads((frames / "check_fwd.json").read_text()) if (frames / "check_fwd.json").exists() else {}
  views = {v["name"]: v["camera"] for v in json.loads((frames / "views.json").read_text())}
  poses = {p["name"]: p for p in meta["poses"]}
  floor = {}
  for e in json.loads((frames / "index.json").read_text())["poses"]:
    for f in e["walk"]:
      floor[f["name"]] = poses[e["pose"]]["floorZ"]

  def view_of(f):
    return f.name.split("__")[1][: -len(".u16.gz")]

  path = frames / "flat.json"
  rows = json.loads(path.read_text()) if path.exists() else {}
  work = [(f.name[: -len(".u16.gz")], str(f), camj[view_of(f)])
          for d in (root / "eye" / "depth", frames / "eye" / "depth") for f in sorted(d.glob("*.u16.gz"))
          if f.name[: -len(".u16.gz")] not in rows]
  with Pool(jobs, maxtasksperchild=200) as pool:
    rows.update(pool.imap_unordered(flat_view, work, chunksize=16))
  path.write_text(json.dumps(rows))
  work = []
  for n, r in chk.items():
    if r["fair"] and rows.get(n, 0.0) >= dp.FLAT_SHARE:
      p = poses[r["pose"]]
      work.append((str(root / "eye"), n, p["views"][r["view"]], camj[r["view"]], kinds, meta["doorways"], p["floorZ"]))
  for n, r in fwd.items():
    if r["fair"] and rows.get(n, 0.0) >= dp.FLAT_SHARE:
      frame, view = n.split("__")
      work.append((str(frames / "eye"), n, views[n], camj[view], kinds, meta["doorways"], floor[frame]))
  with Pool(jobs, maxtasksperchild=50) as pool:
    recount = dict(pool.imap_unordered(recount_view, work, chunksize=4))
  (frames / "flat_recount.json").write_text(json.dumps(recount))
  for what, counts in (("the batch's views", chk), ("walking frames", fwd)):
    filled = [n for n, r in counts.items() if r["fair"] and rows.get(n, 0.0) >= dp.FLAT_SHARE]
    out = [n for n in filled if recount[n] < dp.FAIR_SHARE]
    print(f"{what}: {sum(r['fair'] for r in counts.values())} fair of {len(counts)}; one surface fills {len(filled)} "
          f"of them; the refined count sets apart {len(out)}: {out[:8]}")
  return rows


def sheets(root: pathlib.Path, frames: pathlib.Path, out: pathlib.Path) -> None:
  """Part B's contact sheets: whole walks (every other frame, both
  cameras) for poses spread over both flights, the look round and the
  head-turned frames of the same poses where drawn, and the walking frames
  unfair by the corrected count; each frame's border its fairness
  (`border_of`)."""
  from PIL import Image
  import depth_path as dp
  idx = json.loads((frames / "index.json").read_text())
  chk = json.loads((frames / "check_fwd.json").read_text()) if (frames / "check_fwd.json").exists() else {}
  out.mkdir(parents=True, exist_ok=True)

  def tile(name, tw):
    png = frames / "eye" / "png" / f"{name}.png"
    if not png.exists():
      return None
    img = Image.open(png).convert("RGB").resize((tw, tw * 9 // 16))
    r = chk.get(name)
    return img, border_of(r), ("" if r is None else f"{r['countedSized'] * 100:.1f}%")

  def border_of(r):
    """Green fair by the corrected count, orange fair by the plan's count
    alone, red unfair by both, grey not counted (drawn without labels)."""
    if r is None:
      return dp.GREY
    return dp.GREEN if r["fairSized"] else (dp.ORANGE if r["fair"] else dp.RED)

  def drawn(e):
    return all((frames / "eye" / "png" / f"{f['name']}__{cam}_ahead.png").exists() for f in e["walk"] for cam in CAMERAS)

  # whole walks, spread over each flight's poses whose every frame is drawn
  full = [e for e in idx["poses"] if len(e["walk"]) >= int(WALK_M / STEP_M) and drawn(e)]
  picked = []
  for flight in ("luca", "rowan"):
    fl = [e for e in full if e["flight"] == flight]
    picked += [fl[int(k * (len(fl) - 1) / 3)] for k in range(4)] if len(fl) >= 4 else fl
  items = []
  for e in picked:
    for cam in CAMERAS:
      for f in e["walk"][::2]:
        t = tile(f"{f['name']}__{cam}_ahead", 200)
        if t is not None:
          items.append((t[0], f"{f['name'][-6:]} {cam[0]} {t[2]}\n{e['pose']}", t[1]))
  dp.sheet(items, out / "walks.png", 11, 200, "Part B: whole walks, every other frame (10 cm apart, so 20 cm here), "
           "oldest first, each pose's nav then colour camera, the share counted by the corrected count; green fair "
           "by it, orange fair by the plan's count alone, red unfair, grey not counted")
  items = []
  for e in picked:
    pose = e["pose"]
    for cam in CAMERAS:
      for deg in (60.0, 40.0, 20.0, 0.0, -20.0, -40.0, -60.0):
        fname = facing_name(deg)
        root_png = root / "eye" / "png" / f"{pose}__{cam}_{fname}.png"
        png = root_png if fname in ("ahead", "left", "right") else frames / "eye" / "png" / f"{pose}__{cam}_{fname}.png"
        if png.exists():
          items.append((Image.open(png).convert("RGB").resize((200, 112)), f"{pose} {cam} {fname}",
                        dp.GREEN if png == root_png else dp.GREY))
  if items:
    dp.sheet(items, out / "look.png", 7, 200, "Part B: the look round at each pose, waist left to right; green the "
             "batch's own views (scored), grey the frames between (model inputs only)")
  items = []
  for e in picked:
    for f in e["walk"][::4]:
      for h in ("hl60", "hr60"):
        t = tile(f"{f['name']}__nav_{h}", 200)
        if t is not None:
          items.append((t[0], f"{f['name'][-6:]} {h}\n{e['pose']}", dp.GREY))
  if items:
    dp.sheet(items, out / "head.png", 10, 200, "Part B: the head-turned set, the nav camera 60 deg left then right "
             "at every fourth walking frame (model inputs only)")
  recount_path = frames / "flat_recount.json"
  if recount_path.exists():
    recount = json.loads(recount_path.read_text())
    flats = json.loads((frames / "flat.json").read_text())
    batch = json.loads((root / "check.json").read_text())["views"]
    counted = {**{n: r["counted"] for n, r in batch.items()}, **{n: r["counted"] for n, r in chk.items()}}
    items = []
    for n in sorted(recount, key=lambda n: (recount[n] >= dp.FAIR_SHARE, n)):
      png = (root if n in batch else frames) / "eye" / "png" / f"{n}.png"
      items.append((Image.open(png).convert("RGB").resize((320, 180)),
                    f"{n} surface {flats[n] * 100:.0f}%\ncounted {counted[n] * 100:.1f}% -> {recount[n] * 100:.1f}%",
                    dp.ORANGE if recount[n] < dp.FAIR_SHARE else dp.GREEN))
    out_n = sum(v < dp.FAIR_SHARE for v in recount.values())
    dp.sheet(items, out / "flat.png", 6, 320, f"The sim: fair views one flat surface fills (at least "
             f"{dp.FLAT_SHARE * 100:.0f} % of the measured pixels), {len(items)}; orange the {out_n} the refined count "
             "would set apart (under 1 % counted off that surface), green kept")
  unfair = sorted((n for n, r in chk.items() if not r["fairSized"]), key=lambda n: chk[n]["countedSized"])
  items = []
  for n in unfair[:: max(1, len(unfair) // 48)][:48]:
    t = tile(n, 320)
    items.append((t[0], f"{n} {chk[n]['countedSized'] * 100:.2f}% (plan's {chk[n]['counted'] * 100:.2f}%)",
                  border_of(chk[n])))
  if items:
    dp.sheet(items, out / "unfair_walking.png", 6, 320, f"Part B: walking frames unfair by the corrected count, "
             f"{len(items)} of {len(unfair)} (under {dp.FAIR_SHARE * 100:.0f} % of the picture on furniture, doors, "
             "doorways, steps and the fence), set apart; orange those the plan's count kept")


# ---- Part B's scores, from the bands the pod laid ---------------------------

#: A band carried to another pose cuts each reading's bearing into this many
#: arcs, so a near surface seen from further back still covers every bearing
#: it spans from nearer (a 1-degree bearing 3 m off spans 3 from 1 m).
ARC_SAMPLES = 8
#: The single-picture models whose frames are laid together (the plan: the
#: batch's best, both scaled from the floor), every variant the pod laid.
FUSED_KEYS = ("da3mono+floor", "da3mono+floor_affine", "m3dl", "m3dl+floor")
#: The pose sources: the frames placed where they were drawn, or where the
#: legs' own reckoning (laid from the pose) would place them.
SOURCES = ("true", "legs")


def rebin(band: np.ndarray, frm, to) -> np.ndarray:
  """A band laid at pose `frm` (x, y, heading) seen from pose `to`: per bearing
  of `to`, the nearest reading that lands on it (NaN none)."""
  import depth_score as ds
  out = np.full(ds.BEARINGS, np.nan)
  k = np.flatnonzero(np.isfinite(band))
  if not len(k):
    return out
  step = 2 * math.pi / ds.BEARINGS
  sub = (np.arange(ARC_SAMPLES) + 0.5) / ARC_SAMPLES - 0.5
  a = (k[:, None] + sub[None, :]) * step - math.pi + frm[2]
  r = np.repeat(np.asarray(band, dtype=float)[k][:, None], ARC_SAMPLES, axis=1)
  x = frm[0] + r * np.cos(a) - to[0]
  y = frm[1] + r * np.sin(a) - to[1]
  near = np.full(ds.BEARINGS, np.inf)
  np.minimum.at(near, ds.bins_of(np.arctan2(y, x).ravel() - to[2]), np.hypot(x, y).ravel())
  hit = np.isfinite(near)
  out[hit] = near[hit]
  return out


def corridor_job(args) -> dict:
  """One drawn view's true corridor readings, from 8 cm and from 15 cm
  (`depth_near.corridor_of`)."""
  import depth_near as dn
  import depth_path as dp
  import depth_score as ds
  name, path, cam, K, pelvis, yaw, floor_z = args
  P = ds.world_points(dp.from_mm(dp.load_u16(pathlib.Path(path))), cam, K).reshape(-1, 3)
  return {name: [dn.corridor_of(P, pelvis, yaw, floor_z), dn.corridor_of(P, pelvis, yaw, floor_z, lo=ds.BAND_M[0])]}


def truth_corridors(root: pathlib.Path, frames: pathlib.Path, jobs: int = 2) -> dict:
  """The true depth's corridor in every view facing ahead: the batch's poses'
  and every forward walking frame's (FRAMES/corridor_truth.json, resumable)."""
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  camj = json.loads((root / "camera.json").read_text())
  reqs = {r["name"]: r["camera"] for r in json.loads((frames / "views.json").read_text())}
  path = frames / "corridor_truth.json"
  rows = json.loads(path.read_text()) if path.exists() else {}
  work = []
  for p in meta["poses"]:
    for view in ("nav_ahead", "color_ahead"):
      n = f"{p['name']}__{view}"
      if n not in rows:
        work.append((n, str(root / "eye" / "depth" / f"{n}.u16.gz"), p["views"][view], camj[view], p["pelvis"][:2],
                     p["yaw"], p["floorZ"]))
  seen = set()
  for e in json.loads((frames / "index.json").read_text())["poses"]:
    for w in e["walk"]:
      if w["name"] in seen:
        continue
      seen.add(w["name"])
      x, y, th, fz = w["true"]
      for view in ("nav_ahead", "color_ahead"):
        n = f"{w['name']}__{view}"
        if n not in rows:
          cam = dict(reqs[n], right=_right(reqs[n]))
          work.append((n, str(frames / "eye" / "depth" / f"{n}.u16.gz"), cam, camj[view], [x, y], th, fz))
  with Pool(jobs, maxtasksperchild=200) as pool:
    for i, r in enumerate(pool.imap_unordered(corridor_job, work, chunksize=16)):
      rows.update(r)
      if i % 1000 == 0:
        print(f"{i + 1}/{len(work)} corridors", flush=True)
  path.write_text(json.dumps(rows))
  return rows


def walking_corridor(frames: pathlib.Path, bands: pathlib.Path) -> dict:
  """The corridor measure over every forward walking frame (Ben's addition to
  the plan's views; all of them, as Part A takes every view facing ahead):
  seen in time and invented, per camera and model variant, from 8 cm and
  from 15 cm (FRAMES/walking_corridor.json)."""
  import depth_near as dn
  truth = json.loads((frames / "corridor_truth.json").read_text())
  pairs: dict = {}
  for f in sorted(bands.glob("*_s*.npz")):
    with np.load(f) as z:
      for k in z.files:
        if not k.endswith("|corr"):
          continue
        key, view, _ = k.split("|")
        n = f"{f.stem}__{view}"
        if n not in truth:
          continue
        cam = view.split("_")[0]
        for tag, suffix, i in (("8", "|corr", 0), ("15", "|corr15", 1)):
          pairs.setdefault((cam, key, tag), []).append((truth[n][i], float(z[f"{key}|{view}{suffix}"])))
  out = {}
  for cam in ("nav", "color"):
    print(f"\n== {cam}: the corridor over the forward walking frames (from 8 cm; from 15 cm) ==")
    for key in sorted({k for c, k, _ in pairs if c == cam}):
      a = dn.corridor_rates(pairs[cam, key, "8"])
      b = dn.corridor_rates(pairs[cam, key, "15"])
      out[f"{cam}|{key}"] = {"8": a, "15": b}
      print(f"{key:24s} seen {a['seenInTime']}/{a['seenViews']} invented {a['invented']}/{a['emptyViews']}   | 15 cm: "
            f"seen {b['seenInTime']}/{b['seenViews']} invented {b['invented']}/{b['emptyViews']}")
  (frames / "walking_corridor.json").write_text(json.dumps(out))
  return out


def score_bands(root: pathlib.Path, p: dict, chk: dict, bands: dict, places: set) -> dict:
  """One pose's bands, {(name, view): band}, against its truth: each view's
  bins (`depth_path.compare_bins`), and for each (name, camera) in `places`
  the robot placed from the eligible facings joined, by both counts, on the
  bearings those facings' true depth sees -- the true depth's own joined
  band placed beside them (name "truth")."""
  import depth_path as dp
  import depth_score as ds
  tb = np.load(root / "bands" / f"{p['name']}.npz")
  out = {"bins": {}, "place": {}, "loose": {}}
  for (name, view), b in bands.items():
    out["bins"][f"{name}|{view}"] = dp.compare_bins(b, tb[f"three_{view}"], tb[f"seen_{view}"])
  grid = dp._GRID[0]
  ang = dp.bin_angles()
  truth_pose = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
  off = tuple(dp.origin_offset(p, tb["origin"]))
  for cam in {c for _, c in places}:
    for fk in ("fair", "fairSized"):
      views = [f"{cam}_{f}" for f in dp.eligible(chk, p["name"], cam, fk)]
      if not views:
        continue
      seen = np.zeros(ds.BEARINGS, dtype=bool)
      for v in views:
        seen |= tb[f"seen_{v}"]
      todo = {"truth": dp.join([tb[f"three_{v}"] for v in views])}
      for name, c in places:
        if c == cam and all((name, v) in bands for v in views):
          todo[name] = dp.join([bands[name, v] for v in views])
      for name, b in todo.items():
        ok = np.isfinite(b) & seen
        out["place"][f"{name}|{cam}|{fk}"] = dp.place(grid, truth_pose, ang[ok], b[ok], off)
        out["loose"][f"{name}|{cam}|{fk}"] = dp.place_loose(grid, truth_pose, ang[ok], b[ok], off)
  return out


def fused_pose(args) -> dict:
  """One pose's fused bands (`FUSED_KEYS`, both sources), each camera's:
  `walk` (the last 2 m of walking and the look round), `head` (navigation:
  the turned head's frames too) and `n<N>` (the last N-1 walking frames and
  the pose's own view, facing ahead), scored (`score_bands`)."""
  import depth_path as dp
  root, frames, bands_dir, e, p, chk = args
  root, bands_dir = pathlib.Path(root), pathlib.Path(bands_dir)
  own = np.load(root / "model_bands" / f"{p['name']}.npz")
  look = np.load(bands_dir / f"{p['name']}.npz")
  walk = [(w, np.load(bands_dir / f"{w['name']}.npz")) for w in e["walk"]]
  to = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
  bands, places = {}, set()
  for cam in ("nav", "color"):
    for key in FUSED_KEYS:
      if f"{key}|{cam}_ahead" not in own.files:
        continue
      facings = [own[f"{key}|{cam}_{f}"] for f in ("left", "ahead", "right")]
      extra = [look[f"{key}|{cam}_{f}"] for f in ("l20", "l40", "r20", "r40") if f"{key}|{cam}_{f}" in look.files]
      for src in SOURCES:
        def moved(view):
          return [rebin(z[f"{key}|{view}"], tuple(w[src][:3]), to) for w, z in walk if f"{key}|{view}" in z.files]
        fwd = moved(f"{cam}_ahead")
        sets = {"walk": fwd + facings + extra}
        if cam == "nav":
          sets["head"] = fwd + moved("nav_hl60") + moved("nav_hr60") + facings + extra
        for n in SWEEP_N:
          if n == 1 or len(fwd) >= n - 1:
            sets[f"n{n}"] = (fwd[len(fwd) - (n - 1):] if n > 1 else []) + [facings[1]]
        for sname, bs in sets.items():
          b = dp.join(bs)
          name = f"{key}|{src}|{sname}"
          for f in (("ahead",) if sname.startswith("n") else ("left", "ahead", "right")):
            bands[name, f"{cam}_{f}"] = b
          if not sname.startswith("n"):
            places.add((name, cam))
  return {p["name"]: score_bands(root, p, chk, bands, places)}


#: The error against the frames joined (the plan: 1, 2, 5, 10 and 20).
SWEEP_N = (1, 2, 5, 10, 20)


def truth_band_frame(args) -> tuple[str, dict]:
  """One forward walking frame's true bands, laid as the pod laid a model's
  (the request's camera and the camera's lens, the frame's true pelvis and
  heading as the band's origin, its floor)."""
  import depth_path as dp
  import depth_score as ds
  frames, name, views_ = args
  out = {}
  for view, cam, K, (x, y, th, fz) in views_:
    zt = dp.from_mm(dp.load_u16(pathlib.Path(frames) / "eye" / "depth" / f"{name}__{view}.u16.gz"))
    band, _ = ds.band(ds.world_points(zt, cam, K), np.asarray([x, y], dtype=float), th, fz, max_range=dp.MAX_RANGE_M)
    out[f"truth|{view}"] = band.astype(np.float32)
  return name, out


def truth_bands(root: pathlib.Path, frames: pathlib.Path, jobs: int = 2) -> None:
  """Every forward walking frame's true band (FRAMES/truth_bands/<frame>.npz:
  'truth|<cam>_ahead'), which `--score-b truth` joins: what carrying frames
  to the pose and joining them costs with no model's error in them.
  Resumable."""
  from multiprocessing import Pool
  camj = json.loads((root / "camera.json").read_text())
  reqs = {r["name"]: r["camera"] for r in json.loads((frames / "views.json").read_text())}
  out = frames / "truth_bands"
  out.mkdir(exist_ok=True)
  work, seen = [], set()
  for e in json.loads((frames / "index.json").read_text())["poses"]:
    for w in e["walk"]:
      if w["name"] in seen or (out / f"{w['name']}.npz").exists():
        continue
      seen.add(w["name"])
      vs = []
      for view in ("nav_ahead", "color_ahead"):
        if (frames / "eye" / "depth" / f"{w['name']}__{view}.u16.gz").exists():
          cam = reqs[f"{w['name']}__{view}"]
          vs.append((view, cam if "right" in cam else dict(cam, right=_right(cam)), camj[view.split("_")[0]],
                     tuple(w["true"])))
      work.append((str(frames), w["name"], vs))
  with Pool(jobs, maxtasksperchild=200) as pool:
    for i, (name, bands) in enumerate(pool.imap_unordered(truth_band_frame, work, chunksize=8)):
      tmp = out / f"{name}.tmp.npz"
      np.savez_compressed(tmp, **bands)
      tmp.rename(out / f"{name}.npz")
      if i % 500 == 0:
        print(f"{i + 1}/{len(work)} frames", flush=True)


def truth_fused_pose(args) -> dict:
  """The control: the walking frames' TRUE bands (`truth_bands`) carried to
  the pose and joined with its own true facings, as `fused_pose` joins a
  model's (without the look round, drawn with no depth), scored
  (`score_bands`)."""
  import depth_path as dp
  root, frames, _bands, e, p, chk = args
  root, frames = pathlib.Path(root), pathlib.Path(frames)
  tb = np.load(root / "bands" / f"{p['name']}.npz")
  walk = [(w, np.load(frames / "truth_bands" / f"{w['name']}.npz")) for w in e["walk"]]
  to = (p["pelvis"][0], p["pelvis"][1], p["yaw"])
  bands, places = {}, set()
  for cam in ("nav", "color"):
    facings = [tb[f"three_{cam}_{f}"] for f in ("left", "ahead", "right")]
    for src in SOURCES:
      fwd = [rebin(z[f"truth|{cam}_ahead"], tuple(w[src][:3]), to) for w, z in walk if f"truth|{cam}_ahead" in z.files]
      sets = {"walk": fwd + facings}
      for n in SWEEP_N:
        if n == 1 or len(fwd) >= n - 1:
          sets[f"n{n}"] = (fwd[len(fwd) - (n - 1):] if n > 1 else []) + [facings[1]]
      for sname, bs in sets.items():
        b = dp.join(bs)
        name = f"truth|{src}|{sname}"
        for f in (("ahead",) if sname.startswith("n") else ("left", "ahead", "right")):
          bands[name, f"{cam}_{f}"] = b
        if not sname.startswith("n"):
          places.add((name, cam))
  return {p["name"]: score_bands(root, p, chk, bands, places)}


def multi_pose(args) -> dict:
  """One pose's multi-view bands (the pod's mbands_r2.py: '<variant>|<source>|
  <seq>|<view>'), scored (`score_bands`), with the corridor's readings at the
  views facing ahead."""
  root, path, p, chk = args
  root = pathlib.Path(root)
  bands, places, corr = {}, set(), {}
  with np.load(path) as z:
    for k in z.files:
      parts = k.split("|")
      if len(parts) == 5:
        corr[k] = float(z[k])
        continue
      var, src, seq, view = parts
      name = f"{var}|{src}|{seq}"
      bands[name, view] = np.asarray(z[k], dtype=float)
      if not seq.startswith("n"):
        places.add((name, view.split("_")[0]))
  out = score_bands(root, p, chk, bands, places)
  out["corr"] = corr
  return {p["name"]: out}


def _init_grid(root: str) -> None:
  import depth_path as dp
  dp._init_grid(root)


def score_b(root: pathlib.Path, frames: pathlib.Path, what: str, jobs: int = 2) -> dict:
  """Part B's scores at the batch's poses: `fused` (the single-picture bands
  of FRAMES/bands laid together), `truth` (the frames' true bands so laid,
  the control: `truth_bands`) or a multi-view method's (FRAMES/mbands/
  <what>): FRAMES/scores_<what>.json, and the tables (`tables_b`)."""
  from multiprocessing import Pool
  meta = json.loads((root / "truth" / "poses.json").read_text())
  chk = json.loads((root / "check.json").read_text())["views"]
  poses = {p["name"]: p for p in meta["poses"]}
  if what in ("fused", "truth"):
    index = json.loads((frames / "index.json").read_text())
    work = [(str(root), str(frames), str(frames / "bands"), e, poses[e["pose"]], chk) for e in index["poses"]]
    fn = fused_pose if what == "fused" else truth_fused_pose
  else:
    files = sorted((frames / "mbands" / what).glob("*.npz"))
    work = [(str(root), str(f), poses[f.stem], chk) for f in files if f.stem in poses]
    fn = multi_pose
  rows = {}
  with Pool(jobs, initializer=_init_grid, initargs=(str(root),), maxtasksperchild=20) as pool:
    for i, r in enumerate(pool.imap_unordered(fn, work)):
      rows.update(r)
      if i % 20 == 0:
        print(f"{i + 1}/{len(work)} poses", flush=True)
  (frames / f"scores_{what}.json").write_text(json.dumps(rows))
  tables_b(rows, chk, what, root, frames)
  return rows


#: The matcher's own tolerance (`scan_match`'s `INLIER_M`): it takes a fit with
#: half a scan's readings this near a mapped wall, and a place its search found
#: with three in four (`FOUND_SHARE`). The share a source has by distance is what
#: predicted placing best in the batch.
WITHIN_M = INLIER_M


def within_share(bins_list: list[list[dict]], tol_m: float = WITHIN_M) -> list[float]:
  """Of the readings a source GAVE in each distance bin (`depth_path.BINS_M`),
  pooled over views, the share within `tol_m` of the truth: a share of its
  readings, never of the truth's bearings (a reading not given is bar 1's
  coverage, not a miss here)."""
  out = []
  for i in range(len(bins_list[0]) if bins_list else 0):
    err = np.concatenate([np.asarray(b[i]["err"], dtype=float) for b in bins_list])
    out.append(float(np.mean(err <= tol_m)) if len(err) else float("nan"))
  return out


def tables_b(rows: dict, chk: dict, what: str, root: pathlib.Path, frames: pathlib.Path) -> dict:
  """Bar 1 and the third bar (within 3 m, the fair views of each count), bar 2
  (placed, against the true depth's own rate on the same bearings), the
  sweep's error by the frames joined, and the corridor at the poses: one
  table each, by name ('<model or variant>|<source>|<set>')."""
  import depth_near as dn
  import depth_path as dp
  import depth_score as ds
  summary = {}
  ctruth = json.loads((frames / "corridor_truth.json").read_text()) if (frames / "corridor_truth.json").exists() else {}
  for fk in ("fairSized", "fair"):
    count = "the sized count" if fk == "fairSized" else "the plan's count"
    for cam in ("nav", "color"):
      acc: dict = {}
      every: dict = {}
      for pose, r in rows.items():
        for k, bins in r["bins"].items():
          name_v = k.rsplit("|", 1)
          name, view = name_v[0], name_v[1]
          if not view.startswith(cam):
            continue
          c = chk[f"{pose}__{view}"]
          if not c[fk] or c["mismatched"]:
            continue
          acc.setdefault(name, []).append(bins[0])
          every.setdefault(name, []).append(bins)
      print(f"\n== {what}, {cam}, fair views by {count}: within 3 m coverage / median cm / invented ==")
      for name in sorted(acc):
        s = dp.pooled(acc[name])
        ok1 = s["coverage"] >= ds.BAR_COVERAGE and s["median_m"] <= ds.BAR_ERROR_M
        ok3 = s["phantom"] <= dn.PHANTOM_BAR
        w = within_share(every[name])
        summary.setdefault(fk, {}).setdefault(cam, {})[name] = {"bin0": s, "views": len(acc[name]), "bar1": ok1,
                                                                 "third": ok3, "within10": w}
        print(f"{name:40s} {len(acc[name]):4d} views {s['coverage']:6.3f} / {s['median_m'] * 100:5.1f} / "
              f"{s['phantom']:6.3f}  {'bar1' if ok1 else '    '} {'third' if ok3 else '     '}  within 10 cm "
              + " / ".join(f"{x:.2f}" for x in w))
      placed: dict = {}
      for pose, r in rows.items():
        for k, trials in r["place"].items():
          name, c, f = k.rsplit("|", 2)
          if c == cam and f == fk:
            placed.setdefault(name, []).extend(trials)
      if placed:
        tr = placed.pop("truth", [])
        tr_rate = sum(t["placed"] for t in tr) / len(tr) if tr else float("nan")
        print(f"-- placing ({cam}, {count}): the true depth {sum(t['placed'] for t in tr)}/{len(tr)} = {tr_rate:.3f}")
        for name in sorted(placed, key=lambda n: -sum(t["placed"] for t in placed[n])):
          ts = placed[name]
          rate = sum(t["placed"] for t in ts) / len(ts)
          rel = rate / tr_rate if tr_rate else float("nan")
          summary[fk][cam].setdefault(name, {})["place"] = {"placed": sum(t["placed"] for t in ts), "trials": len(ts),
                                                            "ofTruth": rel}
          print(f"   {name:40s} {sum(t['placed'] for t in ts):5d}/{len(ts):5d} {rate:.3f}  ({rel:.2f} of the true "
                f"depth's)  {'PASS' if rel >= 0.9 else 'fail'}")
      lo: dict = {}
      for pose, r in rows.items():
        for k, trials in r.get("loose", {}).items():
          name, c, f = k.rsplit("|", 2)
          if c == cam and f == fk:
            lo.setdefault(name, []).extend(trials)
      if lo:
        tr = lo.pop("truth", [])
        own = dp.loose_summary(tr, tr)
        print(f"-- loose ({cam}, {count}): the true depth brought in {own['broughtIn']}/{own['trials']}, moved off "
              f"{own['movedOff']}")
        for name in sorted(lo, key=lambda n: -sum(x["broughtIn"] for x in lo[n]) / len(lo[n])):
          s = dp.loose_summary(lo[name], tr)
          summary.setdefault(fk, {}).setdefault(cam, {}).setdefault(name, {})["loose"] = s
          print(f"   {name:40s} {s['broughtIn']:5d}/{s['trials']:5d}  off {s['movedOff']:4d}  taken {s['accepted']:5d}"
                f"  {'PASS' if s['pass'] else 'fail'}")
  if ctruth:
    for cam in ("nav", "color"):
      pairs: dict = {}
      for pose, r in rows.items():
        for k, v in r.get("corr", {}).items():
          var, src, seq, view, field = k.split("|")
          if not view.startswith(cam) or f"{pose}__{view}" not in ctruth:
            continue
          i = 0 if field == "corr" else 1
          pairs.setdefault((f"{var}|{src}|{seq}", field), []).append((ctruth[f"{pose}__{view}"][i], v))
      if pairs:
        print(f"\n== {what}, {cam}: the corridor at the poses facing ahead (from 8 cm; from 15 cm) ==")
        for name in sorted({n for n, _ in pairs}):
          a = dn.corridor_rates(pairs[name, "corr"])
          b = dn.corridor_rates(pairs.get((name, "corr15"), []))
          summary.setdefault("corridor", {})[f"{cam}|{name}"] = {"8": a, "15": b}
          print(f"{name:40s} seen {a['seenInTime']}/{a['seenViews']} invented {a['invented']}/{a['emptyViews']}"
                f"   | 15 cm: seen {b['seenInTime']}/{b['seenViews']} invented {b['invented']}/{b['emptyViews']}")
  (frames / f"tables_{what}.json").write_text(json.dumps(summary))
  return summary


def main() -> int:
  from pluggybot.batch import watched
  watched()
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--views", metavar="ROOT", type=pathlib.Path)
  ap.add_argument("--dense", help="comma-separated dense logs, one a flight (<flight>_dense.npz)")
  ap.add_argument("--check", metavar="ROOT", type=pathlib.Path, help="the fairness count on OUT's walking frames")
  ap.add_argument("--flat", metavar="ROOT", type=pathlib.Path, help="the flat-surface measure on the batch's and OUT's views")
  ap.add_argument("--sheets", metavar="ROOT", type=pathlib.Path, help="Part B's contact sheets from OUT's frames")
  ap.add_argument("--truth-corridors", metavar="ROOT", type=pathlib.Path,
                  help="the true depth's corridor in every view facing ahead (OUT/corridor_truth.json)")
  ap.add_argument("--walking-corridor", action="store_true",
                  help="the corridor measure over OUT's forward walking frames, from OUT/bands")
  ap.add_argument("--truth-bands", metavar="ROOT", type=pathlib.Path,
                  help="every forward walking frame's true band (OUT/truth_bands/), for --score-b truth")
  ap.add_argument("--score-b", metavar="WHAT",
                  help="'fused', 'truth' (the control) or a multi-view method's name (OUT/mbands/WHAT)")
  ap.add_argument("--root", type=pathlib.Path, help="the batch's ROOT, for --score-b")
  ap.add_argument("--jobs", type=int, default=2)
  ap.add_argument("--out", type=pathlib.Path, required=True)
  a = ap.parse_args()
  if a.truth_corridors:
    truth_corridors(a.truth_corridors, a.out, a.jobs)
  if a.truth_bands:
    truth_bands(a.truth_bands, a.out, a.jobs)
  if a.walking_corridor:
    walking_corridor(a.out, a.out / "bands")
  if a.score_b:
    score_b(a.root, a.out, a.score_b, a.jobs)
  if a.views:
    views(a.views, [pathlib.Path(f) for f in a.dense.split(",")], a.out)
  if a.check:
    check(a.check, a.out, a.jobs)
  if a.flat:
    flat(a.flat, a.out, a.jobs)
  if a.sheets:
    sheets(a.sheets, a.out, a.out / "sheets")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
