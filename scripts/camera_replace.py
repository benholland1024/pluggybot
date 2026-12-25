"""#837, lane C: re-placing the robot by remembered views, offline, and the method whole (visual
odometry between re-placings). OpenCV, run as `uv run --with opencv-python-headless python
scripts/camera_replace.py ...`; the rules that need none are pinned in tests/test_camera_placing.py.

  replace --memory DIR[:PHASES] [--memory ...] --queries DIR[:PHASES] [...] [--global] --out RES.json
  combine --vo RES.npz --walk PREFIX --frames DIR [--phases a,b] [--split] --memory DIR[:PHASES] [...]
          [--memory-poses true|est:VO.npz|legs:VO.npz] [--every-m 1.0] [--no-replace] [--carry fused|legs]
          --out OUT.json
  bar --walk PREFIX --frames DIR [--phases a,b] [--split] --out OUT.json   today's stack (the scan matcher's
          belief as flown) on the same frames

The memory: a view every `NODE_M` walked or `NODE_DEG` turned along a walk (camera_draw.py's
frames, in the phases named), each its left picture's ORB corners with the pair's own depth
(matched into the right picture along the row) and the view's pose -- TRUE, or with
`--memory-poses est:` where the robot believed it stood as it walked (its own VO, camera_vo.py).
A query: a left picture's ORB corners. Its candidates are the remembered views within `LOCAL_M` and
`LOCAL_DEG` of where the robot believes it is, or (`--global`) a shortlist of the views whose
strongest corners match it best. Each candidate: ORB matched (ratio test), PnP RANSAC of the
view's 3D points into the query's picture, refined. The verdict (`decide`): the best candidate's
inliers, their spread, the pose upright where the robot's legs and IMU say its camera is, and no
rival view somewhere else explaining the picture nearly as well. The truth judges and feeds nothing.

`replace` reads a query every `QUERY_M` walked, its belief the truth moved by `BELIEF_M` and
`BELIEF_DEG` (a drifted belief, drawn per query). `combine` carries the belief as the robot would:
from the truth at a segment's first frame, by the fused increments (camera_vo.fuse: VO where
accepted, the gyro's heading pulled toward VO's, the legs where refused), and re-placed by a local
query every `--every-m` the belief walked, the belief reset where it is accepted. `--carry legs`
carries it by the legs and the IMU alone (no VO: the only pictures are the re-placings' queries);
a VO run on every n-th frame (`camera_vo.py run --every n`) is read at its own frames. Each run
counts the pictures it read, a query being one left picture and a VO step the left picture (the
right too at a keyframe).
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from camera_vo import (Stereo, add_noise, cam_R, cells, cv2, fuse, fuse_routes, intrinsics, lens_image,  # noqa: E402
                       planar_from_cam, rot_deg, waist_at, wrap, yaw_of)

#: Every number re-placing decides by (frozen on the walk "luca", loop-1225). The last six judge.
R = dict(NODE_M=0.5, NODE_DEG=20.0, QUERY_M=1.0, LOCAL_M=2.5, LOCAL_DEG=60.0, BELIEF_M=0.5, BELIEF_DEG=5.0,
         orb_n=1500, orb_fast=5, ratio=0.8, ransac_px=2.0, min_inliers=20, min_cells=3,
         rival_share=0.8, rival_m=0.75, rival_deg=10.0, short_n=300, short_k=8,
         max_dz_m=0.05, max_tilt_deg=4.0,
         right_m=0.25, right_deg=2.0, wrong_m=0.5, wrong_deg=5.0)
#: The head's body's height standing (humanoid.model.stand_height 0.7324 + the waist's 0.06), m:
#: what the legs say of the camera's height, with the mount's.
LINK_STANDING_Z = 0.7924
#: The stream's picture (pair.json's stream px).
W, H = 728, 544


def walked_marks(poses, every_m, every_deg=None, first=0.0):
  """The indices of `poses` (x, y, heading) one every `every_m` walked along them, or `every_deg`
  turned, from the first at `first` walked."""
  out, last, along, prev = [], None, 0.0, None
  for k, (x, y, h) in enumerate(poses):
    if prev is not None:
      along += math.hypot(x - prev[0], y - prev[1])
    prev = (x, y)
    if last is None:
      if along >= first:
        out.append(k)
        last = (along, h)
      continue
    if along - last[0] >= every_m or (every_deg and abs(math.degrees(wrap(h - last[1]))) >= every_deg):
      out.append(k)
      last = (along, h)
  return out


def lamp_set(fr):
  """The lit eye's lamps lit for a frame (camera_draw.py's `lamps`), or None where it was drawn unlit."""
  lamps = fr.get("lamps")
  return frozenset(lamps["L"]) if lamps else None


def frame_index(frames, ticks):
  """Each of a VO run's frames (its `ticks`; `--every n` keeps every n-th) as its index in the drawn
  `frames` (frames.json's)."""
  at = {int(f["tick"]): i for i, f in enumerate(frames)}
  return [at[int(x)] for x in ticks]


def legs_track(odo, waist):
  """The legs' and the IMU's reckoning of the pelvis (x, y, heading) carried to the head's body: the
  waist's encoder turns it (the head's body stands on the pelvis's vertical, measured under 2 mm)."""
  out = np.array(odo, float).copy()
  out[:, 2] = out[:, 2] + np.asarray(waist, float)
  return out


def spread(x, nd=3):
  x = np.asarray(x, float)
  if not len(x):
    return None
  return {"median": round(float(np.median(x)), nd), "p95": round(float(np.percentile(x, 95)), nd),
          "max": round(float(x.max()), nd), "n": int(len(x))}


def pictures(t, truth, kf, vo, queries, walk_mps=0.1):
  """The pictures a run read over frames `t` (s) with the head's true track `truth` (x, y, ...):
  with `vo`, the left picture at every frame and the right at each keyframe `kf`; one left picture
  for each of `queries` (frame indices). Per metre walked, and per second while walking (a frame
  whose step from the one before is at `walk_mps` or faster; the frames' pictures in those steps).
  `pairsIfBoth`: the pairs drawn if both cameras were drawn every time a picture was read."""
  t = np.asarray(t, float)
  step = np.hypot(np.diff(truth[:, 0]), np.diff(truth[:, 1]))
  dt = np.diff(t)
  walking = np.concatenate([[False], step >= walk_mps * np.maximum(dt, 1e-9)])
  walked = float(step.sum())
  walking_s = float(dt[walking[1:]].sum())
  n = len(t)
  left = np.zeros(n, int)
  right = np.zeros(n, int)
  if vo:
    left += 1
    right += np.asarray(kf, bool).astype(int)
  for k in queries:
    left[k] += 1
  both = (left > 0).astype(int)
  def rate(x):
    return {"total": int(x.sum()), "perM": round(float(x.sum() / walked), 2) if walked > 0 else None,
            "perWalkingS": round(float(x[walking].sum() / walking_s), 2) if walking_s > 0 else None}
  return {"walkedM": round(walked, 1), "walkingS": round(walking_s, 1), "left": rate(left), "right": rate(right),
          "read": rate(left + right), "pairsIfBoth": rate(both)}


def bar_errors(belief, truth):
  """Today's stack against the truth (both the pelvis's (x, y, heading)): position (m) and heading
  (deg) error per frame."""
  ep = np.hypot(belief[:, 0] - truth[:, 0], belief[:, 1] - truth[:, 1])
  eh = np.abs(np.degrees([wrap(a - b) for a, b in zip(belief[:, 2], truth[:, 2])]))
  return ep, eh


class View:
  """One left picture's ORB corners (strongest first) and, with `stereo`, their depth from the pair."""

  def __init__(self, frames_dir, meta, k, lens, rng, stereo=True):
    pair = meta["pair"]
    fr = meta["frames"][k]
    self.k, self.t, self.phase, self.tick = k, fr["t"], fr["phase"], fr["tick"]
    self.lamps = lamp_set(fr)
    self.walk = pathlib.Path(frames_dir).name
    self.mount = pair["mount"]
    pos, fwd, up = fr["cams"]["L"]
    self.R, self.p = cam_R(fwd, up), np.asarray(pos)
    L = add_noise(lens_image(frames_dir / "L" / f"{k:06d}.png", lens, meta), rng, pair)
    orb = cv2.ORB_create(R["orb_n"], fastThreshold=R["orb_fast"], edgeThreshold=19, patchSize=19)
    kps, des = orb.detectAndCompute(L, None)
    if kps:
      order = np.argsort([-kp.response for kp in kps])        # strongest first (the shortlist reads the head)
      kps = [kps[i] for i in order]
      des = des[order]
    self.uv = np.array([kp.pt for kp in kps], np.float32).reshape(-1, 2)
    self.des = des if des is not None else np.zeros((0, 32), np.uint8)
    self.X = None
    if stereo:
      Rimg = add_noise(lens_image(frames_dir / "R" / f"{k:06d}.png", lens, meta), rng, pair)
      f, fy = intrinsics(lens, meta)
      st = Stereo(f, pair["mount"]["baseline_m"], W / 2 - 0.5, H / 2 - 0.5, fy)
      self.K = st.K
      _, X, ok = st.match(L, Rimg, self.uv.copy(), mask=True)
      self.uv3, self.des3, self.X = self.uv[ok], self.des[ok], X
      resp = np.array([kp.response for kp in kps]) if kps else np.zeros(0)
      self.des_short = self.des[np.argsort(-resp)[:R["short_n"]]] if len(resp) else self.des
    self.planar = (self.p[0], self.p[1], yaw_of(self.R))
    #: where the view was laid against where it was (`laid_at_estimate`): the head's true (x, y),
    #: its laid (x, y) and the heading laid minus true; the truth's own (no move) when laid true
    self.lay = (np.zeros(2), np.zeros(2), 0.0)


def in_memory(pose, lay):
  """A true head pose (x, y, heading) where a memory laid by `lay` (a View's) puts it: a re-placing
  against that view is right IN ITS MEMORY when it lands there, wherever the world has it."""
  (tx, ty), (ex, ey), dh = lay
  c, s = math.cos(dh), math.sin(dh)
  dx, dy = pose[0] - tx, pose[1] - ty
  return np.array([ex + c * dx - s * dy, ey + s * dx + c * dy, wrap(pose[2] + dh)])


def try_view(q, v, K, bf):
  """The query's pose from one remembered view: (inliers, cells, world R, world p) or None."""
  if len(v.des3) < 6 or len(q.des) < 6:
    return None
  m = bf.knnMatch(v.des3, q.des, k=2)
  good = [a for a, *b in m if b and a.distance < R["ratio"] * b[0].distance]
  if len(good) < 6:
    return None
  X = v.X[[g.queryIdx for g in good]]
  uv = q.uv[[g.trainIdx for g in good]]
  ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=300, reprojectionError=R["ransac_px"],
                                           confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
  if not ok or inl is None or len(inl) < 6:
    return None
  inl = inl[:, 0]
  rvec, tvec = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rvec, tvec)
  Rqv, _ = cv2.Rodrigues(rvec)                       # query <- view
  Rw = v.R @ Rqv.T
  pw = v.p - Rw @ tvec[:, 0]
  return len(inl), cells(uv[inl], W, H), Rw, pw


def upright(Rw, pw, mount):
  """What the robot knows of its own camera without any picture: its height over the floor (its
  legs: standing, the head's body `LINK_STANDING_Z` up, plus the mount's) and its tilt (the IMU: the
  mount's pitch, level across). How far a found pose (world <- camera) is off each: (m, deg)."""
  z0 = LINK_STANDING_Z + mount["z_m"]
  fwd = Rw[:, 2]
  pitch = math.degrees(math.asin(max(-1.0, min(1.0, -fwd[2]))))
  roll = math.degrees(math.asin(max(-1.0, min(1.0, Rw[2, 0]))))       # the image's x axis off level
  return abs(pw[2] - z0), max(abs(pitch - mount["pitch_down_deg"]), abs(roll))


def decide(tries):
  """The best of `tries` ((view, try_view's answer) each), and the verdict: `ok` only with enough
  inliers spread over the picture, the pose upright where the robot knows its camera is, and no
  rival -- another candidate with nearly as many inliers whose pose is somewhere else."""
  tries = [t for t in tries if t[1] is not None]
  if not tries:
    return None, "none"
  tries.sort(key=lambda t: -t[1][0])
  best = tries[0]
  n, c, Rw, pw = best[1]
  if n < R["min_inliers"]:
    return best, "few"
  if c < R["min_cells"]:
    return best, "spread"
  dz, dtilt = upright(Rw, pw, best[0].mount)
  if dz > R["max_dz_m"] or dtilt > R["max_tilt_deg"]:
    return best, "upright"
  for other in tries[1:]:
    n2, _, R2, p2 = other[1]
    if n2 < R["rival_share"] * n:
      break
    if np.linalg.norm(p2 - pw) > R["rival_m"] or rot_deg(R2.T @ Rw) > R["rival_deg"]:
      return best, "rival"
  return best, "ok"


def judged(posErr, headErr):
  """A found pose against the truth: right, loose, or WRONG (a wrong place accepted)."""
  if posErr <= R["right_m"] and headErr <= R["right_deg"]:
    return "right"
  return "wrong" if posErr > R["wrong_m"] or headErr > R["wrong_deg"] else "loose"


def spec(arg):
  path, _, phases = arg.partition(":")
  return pathlib.Path(path), (set(phases.split(",")) if phases else None)


def camera_poses(meta):
  return [(fr["cams"]["L"][0][0], fr["cams"]["L"][0][1], yaw_of(cam_R(fr["cams"]["L"][1], fr["cams"]["L"][2])))
          for fr in meta["frames"]]


def load_memory(specs, lens, rng):
  """The remembered views of every `FRAMES_DIR[:PHASES]` in `specs`: one every NODE_M walked or
  NODE_DEG turned along each, in the phases named."""
  memory = []
  for arg in specs:
    mdir, mph = spec(arg)
    mmeta = json.loads((mdir / "frames.json").read_text())
    keep = [k for k in walked_marks(camera_poses(mmeta), R["NODE_M"], R["NODE_DEG"])
            if mph is None or mmeta["frames"][k]["phase"] in mph]
    memory += [View(mdir, mmeta, k, lens, rng) for k in keep]
  return memory


def replace(a):
  rng = np.random.default_rng(a.seed)
  t0 = time.time()
  memory = load_memory(a.memory, a.lens, rng)
  print(f"memory: {len(memory)} views from {', '.join(a.memory)} in {time.time() - t0:.0f} s; "
        f"{np.median([len(v.des3) for v in memory]):.0f} corners with depth a view (median)", flush=True)
  bf = cv2.BFMatcher(cv2.NORM_HAMMING)
  K = memory[0].K
  rows = []
  for qarg in a.queries:
    qdir, qph = spec(qarg)
    qmeta = json.loads((qdir / "frames.json").read_text())
    qk = [k for k in walked_marks(camera_poses(qmeta), R["QUERY_M"], first=R["QUERY_M"])
          if qph is None or qmeta["frames"][k]["phase"] in qph]
    for k in qk:
      ts = time.time()
      q = View(qdir, qmeta, k, a.lens, rng, stereo=False)
      tx, ty, th = q.planar
      ang = rng.uniform(0, 2 * math.pi)
      bx, by = tx + R["BELIEF_M"] * math.cos(ang), ty + R["BELIEF_M"] * math.sin(ang)
      bh = th + math.radians(R["BELIEF_DEG"]) * rng.choice([-1, 1])
      # the remembered views a right answer could come from (judging only)
      near = [v for v in memory if math.hypot(v.planar[0] - tx, v.planar[1] - ty) <= 1.0
              and abs(math.degrees(wrap(v.planar[2] - th))) <= 45.0]
      if a.glob:
        # a shortlist first: each view's strongest corners against the query's, ratio-test matches counted
        qd = q.des[:R["short_n"]]
        score = []
        for v in memory:
          vd = v.des_short
          if len(vd) < 2 or len(qd) < 2:
            score.append(0)
            continue
          mm = bf.knnMatch(vd, qd, k=2)
          score.append(sum(1 for x in mm if len(x) == 2 and x[0].distance < R["ratio"] * x[1].distance))
        order = np.argsort(score)[::-1][:R["short_k"]]
        cand = [memory[i] for i in order]
      else:
        cand = [v for v in memory if math.hypot(v.planar[0] - bx, v.planar[1] - by) <= R["LOCAL_M"]
                and abs(math.degrees(wrap(v.planar[2] - bh))) <= R["LOCAL_DEG"]]
      tries = [(v, try_view(q, v, K, bf)) for v in cand]
      best, why = decide(tries)
      row = {"walk": qdir.name, "k": k, "t": q.t, "phase": q.phase, "corners": int(len(q.des)),
             "candidates": len(cand), "rightViews": len(near), "verdict": why, "ms": round((time.time() - ts) * 1000)}
      if best is not None:
        n, c, Rw, pw = best[1]
        row.update(inliers=int(n), cells=int(c), view=int(best[0].k), viewWalk=best[0].walk,
                   posErrM=round(float(math.hypot(pw[0] - q.p[0], pw[1] - q.p[1])), 3),
                   headErrDeg=round(float(abs(math.degrees(wrap(yaw_of(Rw) - th)))), 2),
                   heightErrM=round(float(pw[2] - q.p[2]), 3))
        row["class"] = judged(row["posErrM"], row["headErrDeg"])
        if q.lamps is not None and best[0].lamps is not None:
          row["lampsMatch"] = q.lamps == best[0].lamps
      rows.append(row)
    print(f"{qdir.name}: {sum(1 for r in rows if r['walk'] == qdir.name)} queries", flush=True)
  out = {"R": R, "lens": a.lens, "global": a.glob, "memory": {"specs": a.memory, "views": len(memory)}, "rows": rows}
  pathlib.Path(a.out).write_text(json.dumps(out))
  acc = [r for r in rows if r["verdict"] == "ok"]
  print(f"{len(rows)} queries: accepted {len(acc)} -- right {sum(r.get('class') == 'right' for r in acc)}, "
        f"loose {sum(r.get('class') == 'loose' for r in acc)}, WRONG {sum(r.get('class') == 'wrong' for r in acc)}; "
        f"queries with a right view near {sum(r['rightViews'] > 0 for r in rows)}")


def increments(traj):
  """Each step's motion in the frame of the pose it started from: (ahead, left, turn)."""
  out = np.zeros((len(traj), 3))
  for k in range(1, len(traj)):
    c, s = math.cos(traj[k - 1, 2]), math.sin(traj[k - 1, 2])
    dx, dy = traj[k, 0] - traj[k - 1, 0], traj[k, 1] - traj[k - 1, 1]
    out[k] = (c * dx + s * dy, -s * dx + c * dy, wrap(traj[k, 2] - traj[k - 1, 2]))
  return out


def route_of(phase):
  """A routes walk's route: its look round (`look:R`) and its walk (`R`) are one segment."""
  phase = str(phase)
  return phase[5:] if phase.startswith("look:") else phase


def segments(phase, want=None, split=False):
  """Runs of consecutive frames in the phases `want` (all where None); with `split`, a new run at
  each new route (`route_of`)."""
  segs, cur = [], []
  for k in range(len(phase)):
    if want is not None and phase[k] not in want:
      continue
    if cur and (k != cur[-1] + 1 or (split and route_of(phase[k]) != route_of(phase[cur[-1]]))):
      segs.append(cur)
      cur = []
    cur.append(k)
  if cur:
    segs.append(cur)
  return segs


def belief_camera(b, M, o):
  """The left camera's planar pose (x, y, yaw of its x axis, as a View's `planar`) for a believed
  head pose `b` (x, y, heading): a View's yaw is its camera's x axis, -90 deg from the head's for
  this mount (camera_vo.cam_R: x right, y down, z ahead); `M`, `o` the mount (head <- camera)."""
  c, s = math.cos(b[2]), math.sin(b[2])
  return (b[0] + c * o[0] - s * o[1], b[1] + s * o[0] + c * o[1], wrap(b[2] + math.atan2(M[1, 0], M[0, 0])))


def memory_estimate(vo, legs, gyro_yaw, acc, t, phase, by="est", waist=None):
  """Where the robot believed it stood as it walked a memory: `legs` the legs' and the IMU's reckoning
  carried to the head (`legs_track`); `est` the fused estimate, fused afresh on each route of a routes
  walk (one with a look round named `look:R`: `camera_vo.fuse_routes`), whose warps set the legs' heading
  and not VO's (C69's review)."""
  if by == "legs":
    return legs_track(legs, waist)
  if any(str(p).startswith("look:") for p in phase):
    return fuse_routes(vo, legs, gyro_yaw, acc, t, segments(phase, split=True), waist=waist)
  return fuse(vo, legs, gyro_yaw, acc, t, waist=waist)


def laid_at_estimate(memory, vo_res, walk_prefix, by="est"):
  """Each view moved to where the robot believed it stood as it walked the memory (`by` "est": its
  own fused estimate in the plane, `vo_res` camera_vo.py's on the memory's walk, run on every frame;
  "legs": the legs' and the IMU's reckoning alone; its height and tilt the truth's, which its legs
  and IMU know to a centimetre and a degree)."""
  mr = np.load(vo_res, allow_pickle=True)
  md = np.load(f"{walk_prefix}_dense.npz")
  mdr, mdc = md["rows"], list(md["columns"])
  mtk = mr["ticks"]
  mlegs = np.stack([mdr[mtk, mdc.index(c)] for c in ("odoX", "odoY", "odoTh")], 1)
  mvo = planar_from_cam(mr["est_R"], mr["est_t"], mr["M"], mr["o"])
  mtruth = planar_from_cam(mr["true_R"], mr["true_t"], mr["M"], mr["o"])
  mf = memory_estimate(mvo, mlegs, mdr[mtk, mdc.index("odoTh")], mr["acc"], mr["t"], mr["phase"], by,
                       waist_at(walk_prefix, mtk))
  at = {int(x): i for i, x in enumerate(mtk)}
  for v in memory:
    j = at[int(v.tick)]                  # a VO run on every frame: each view's frame is one of its own
    ex, ey, eh = mf[j]
    tx, ty, th = mtruth[j]
    # the true camera pose turned about the vertical by the heading error, moved by the position error
    dh = wrap(eh - th)
    c, s = math.cos(dh), math.sin(dh)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    v.R = Rz @ v.R
    v.p = np.array([ex, ey, 0.0]) + Rz @ (v.p - np.array([tx, ty, 0.0]))
    v.p[2] = mr["true_t"][j][2]
    v.planar = (v.p[0], v.p[1], yaw_of(v.R))
    v.lay = (np.array([tx, ty]), np.array([ex, ey]), dh)


def combine(a):
  rng = np.random.default_rng(a.seed)
  r = np.load(a.vo, allow_pickle=True)
  d = np.load(f"{a.walk}_dense.npz")
  drows, dcols = d["rows"], list(d["columns"])
  tk, t = r["ticks"], r["t"]
  legs = np.stack([drows[tk, dcols.index(c)] for c in ("odoX", "odoY", "odoTh")], 1)
  vo = planar_from_cam(r["est_R"], r["est_t"], r["M"], r["o"])
  truth = planar_from_cam(r["true_R"], r["true_t"], r["M"], r["o"])
  phase = r["phase"]
  segs = segments(phase, set(a.phases.split(",")) if a.phases else None, a.split)
  waist = waist_at(a.walk, tk)
  if a.carry == "legs":
    carried = legs_track(legs, waist)
  elif a.split:                        # a routes walk: the robot put at each route's start (camera_vo.fuse_routes)
    carried = fuse_routes(vo, legs, drows[tk, dcols.index("odoTh")], r["acc"], t, segs, waist=waist)
  else:
    carried = fuse(vo, legs, drows[tk, dcols.index("odoTh")], r["acc"], t, waist=waist)
  inc = increments(carried)
  t0 = time.time()
  memory = load_memory(a.memory, a.lens, rng)
  laid = "true"
  by, _, mres = a.memory_poses.partition(":")
  if by in ("est", "legs"):
    assert len(a.memory) == 1 and a.memory_walk, "a memory laid at the robot's own estimate: one walk, --memory-walk"
    laid = a.memory_poses
    laid_at_estimate(memory, mres, a.memory_walk, by)
  print(f"memory {len(memory)} views ({laid}) in {time.time() - t0:.0f} s", flush=True)
  bf = cv2.BFMatcher(cv2.NORM_HAMMING)
  K = memory[0].K
  qdir = pathlib.Path(a.frames)
  qmeta = json.loads((qdir / "frames.json").read_text())
  fidx = frame_index(qmeta["frames"], tk)
  qlamps = [lamp_set(qmeta["frames"][i]) for i in fidx]
  out_segs, attempts, rows_k, rows_b, rows_seg = [], [], [], [], []
  for si, seg in enumerate(segs):
    b = truth[seg[0]].copy()
    errs_p, errs_h, walked, since = [], [], 0.0, 0.0
    for k in seg:
      if k != seg[0]:
        ah, lf, dh = inc[k]
        c, s = math.cos(b[2]), math.sin(b[2])
        b = np.array([b[0] + c * ah - s * lf, b[1] + s * ah + c * lf, wrap(b[2] + dh)])
        walked += math.hypot(truth[k, 0] - truth[k - 1, 0], truth[k, 1] - truth[k - 1, 1])
        since += math.hypot(ah, lf)
      if not a.no_replace and since >= a.every_m:
        since = 0.0
        q = View(qdir, qmeta, fidx[k], a.lens, rng, stereo=False)
        bc = belief_camera(b, r["M"], r["o"])
        cand = [v for v in memory if math.hypot(v.planar[0] - bc[0], v.planar[1] - bc[1]) <= R["LOCAL_M"]
                and abs(math.degrees(wrap(v.planar[2] - bc[2]))) <= R["LOCAL_DEG"]]
        tries = [(v, try_view(q, v, K, bf)) for v in cand]
        best, why = decide(tries)
        row = {"k": int(k), "phase": str(phase[k]), "candidates": len(cand), "verdict": why,
               "beliefErrM": round(float(math.hypot(b[0] - truth[k, 0], b[1] - truth[k, 1])), 3),
               "beliefErrDeg": round(float(abs(math.degrees(wrap(b[2] - truth[k, 2])))), 2)}
        if best is not None and why == "ok":
          n, _, Rw, pw = best[1]
          new = planar_from_cam(np.array([Rw]), np.array([pw]), r["M"], r["o"])[0]
          row.update(inliers=int(n), errM=round(float(math.hypot(new[0] - truth[k, 0], new[1] - truth[k, 1])), 3),
                     errDeg=round(float(abs(math.degrees(wrap(new[2] - truth[k, 2])))), 2))
          row["class"] = judged(row["errM"], row["errDeg"])
          mem = in_memory(truth[k], best[0].lay)
          row.update(memErrM=round(float(math.hypot(new[0] - mem[0], new[1] - mem[1])), 3),
                     memErrDeg=round(float(abs(math.degrees(wrap(new[2] - mem[2])))), 2),
                     layOffM=round(float(np.linalg.norm(best[0].lay[1] - best[0].lay[0])), 3),
                     layOffDeg=round(float(abs(math.degrees(best[0].lay[2]))), 2))
          row["memClass"] = judged(row["memErrM"], row["memErrDeg"])
          b = new
        if best is not None and qlamps[k] is not None and best[0].lamps is not None:
          row["lampsMatch"] = qlamps[k] == best[0].lamps
        attempts.append(row)
      rows_k.append(k)
      rows_b.append(b.copy())
      rows_seg.append(si)
      errs_p.append(math.hypot(b[0] - truth[k, 0], b[1] - truth[k, 1]))
      errs_h.append(abs(math.degrees(wrap(b[2] - truth[k, 2]))))
    ep, eh = np.array(errs_p), np.array(errs_h)
    out_segs.append({"phase": route_of(phase[seg[0]]), "frames": len(seg), "walkedM": round(walked, 1),
                     "posErrM": {"median": round(float(np.median(ep)), 3), "p95": round(float(np.percentile(ep, 95)), 3),
                                 "max": round(float(ep.max()), 3), "end": round(float(ep[-1]), 3)},
                     "headErrDeg": {"median": round(float(np.median(eh)), 2), "p95": round(float(np.percentile(eh, 95)), 2),
                                    "max": round(float(eh.max()), 2), "end": round(float(eh[-1]), 2)}})
    print(json.dumps(out_segs[-1]), flush=True)
  acc = [x for x in attempts if x["verdict"] == "ok"]
  summary = {"attempts": len(attempts), "accepted": len(acc), "right": sum(x.get("class") == "right" for x in acc),
             "loose": sum(x.get("class") == "loose" for x in acc), "wrong": sum(x.get("class") == "wrong" for x in acc),
             "verdicts": {w: sum(x["verdict"] == w for x in attempts) for w in sorted({x["verdict"] for x in attempts})}}
  summary["inMemory"] = {c: sum(x.get("memClass") == c for x in acc) for c in ("right", "loose", "wrong")}
  summary["beliefErrBefore"] = {"m": spread([x["beliefErrM"] for x in attempts]),
                                "deg": spread([x["beliefErrDeg"] for x in attempts], 2)}
  # the pictures read, segment by segment (a segment's first frame starts at the truth)
  kf = r["kf"]
  counts = []
  ks = {x["k"] for x in attempts}
  for seg in segs:
    s = np.asarray(seg)
    counts.append(pictures(t[s], truth[s], kf[s], a.carry == "fused", [i for i, k in enumerate(seg) if k in ks]))
  def total(key):
    n = sum(c[key]["total"] for c in counts)
    return {"total": n, "perM": round(n / walked_all, 2) if walked_all > 0 else None,
            "perWalkingS": round(sum(c[key]["perWalkingS"] * c["walkingS"] for c in counts if c[key]["perWalkingS"])
                                 / walking_all, 2) if walking_all > 0 else None}
  walked_all = sum(c["walkedM"] for c in counts)
  walking_all = sum(c["walkingS"] for c in counts)
  summary["pictures"] = {"walkedM": round(walked_all, 1), "walkingS": round(walking_all, 1),
                         **{key: total(key) for key in ("left", "right", "read", "pairsIfBoth")},
                         "memoryViews": len(memory), "carry": a.carry, "voEvery": int(round(float(np.median(np.diff(tk))) / 10))}
  if any("lampsMatch" in x for x in attempts):
    summary["byLamps"] = {nm: {"attempts": len(xs), "accepted": sum(x["verdict"] == "ok" for x in xs),
                               "right": sum(x.get("class") == "right" for x in xs if x["verdict"] == "ok"),
                               "wrong": sum(x.get("class") == "wrong" for x in xs if x["verdict"] == "ok")}
                          for nm, xs in (("same", [x for x in attempts if x.get("lampsMatch") is True]),
                                         ("other", [x for x in attempts if x.get("lampsMatch") is False]))}
  print(json.dumps(summary))
  pathlib.Path(a.out).write_text(json.dumps({"args": vars(a), "R": R, "laid": laid, "segments": out_segs,
                                             "attempts": attempts, "summary": summary}))
  # the rows every number above is counted from: each frame's belief and truth (head, plane)
  rk = np.array(rows_k, int)
  np.savez_compressed(pathlib.Path(a.out).with_suffix(".npz"), k=rk, belief=np.array(rows_b).reshape(-1, 3),
                      truth=truth[rk], seg=np.array(rows_seg, int), t=t[rk])


def bar(a):
  """Today's stack on the same frames: the belief the robot flew by (the scan matcher on) against the
  truth, segment by segment as `combine` reads them (`--phases`, `--split`), and the whole walk."""
  meta = json.loads((pathlib.Path(a.frames) / "frames.json").read_text())
  fr = meta["frames"]
  tk = np.array([f["tick"] for f in fr])
  phase = [f["phase"] or "" for f in fr]
  d = np.load(f"{a.walk}_dense.npz")
  dr, dc = d["rows"], list(d["columns"])
  belief = np.stack([dr[tk, dc.index(c)] for c in ("beliefX", "beliefY", "beliefTh")], 1)
  truth = np.stack([dr[tk, dc.index(c)] for c in ("x", "y", "th")], 1)
  ep, eh = bar_errors(belief, truth)
  def read(s, name):
    s = np.asarray(s)
    walked = float(np.sum(np.hypot(np.diff(truth[s, 0]), np.diff(truth[s, 1]))))
    return {"phase": name, "frames": int(len(s)), "walkedM": round(walked, 1),
            "posErrM": {**spread(ep[s]), "end": round(float(ep[s][-1]), 3)},
            "headErrDeg": {**spread(eh[s], 2), "end": round(float(eh[s][-1]), 2)}}
  segs = segments(phase, set(a.phases.split(",")) if a.phases else None, a.split)
  out = {"walk": a.walk, "frames": a.frames, "what": "the flown belief (beliefX, beliefY, beliefTh: the scan matcher on) "
         "against the truth (x, y, th), the pelvis's, at the drawn frames' ticks",
         "segments": [read(s, route_of(phase[s[0]])) for s in segs], "whole": read(range(len(fr)), "whole")}
  print(json.dumps(out, indent=1))
  pathlib.Path(a.out).write_text(json.dumps(out, indent=1))


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  p = sub.add_parser("replace")
  p.add_argument("--memory", action="append", required=True, help="FRAMES_DIR[:PHASES], once or more")
  p.add_argument("--queries", action="append", required=True, help="FRAMES_DIR[:PHASES], once or more")
  p.add_argument("--lens", default="f2.8")
  p.add_argument("--global", dest="glob", action="store_true")
  p.add_argument("--set", action="append", default=[], help="R key=value")
  p.add_argument("--seed", type=int, default=7)
  p.add_argument("--out", required=True)
  p = sub.add_parser("combine")
  p.add_argument("--vo", required=True, help="camera_vo.py run's RES.npz on the walk's frames")
  p.add_argument("--walk", required=True, help="the walk's PREFIX (camera_walks.py)")
  p.add_argument("--frames", required=True)
  p.add_argument("--phases", default=None)
  p.add_argument("--split", action="store_true", help="a segment per route (a routes walk: its look round and its walk)")
  p.add_argument("--memory", action="append", required=True)
  p.add_argument("--memory-poses", default="true",
                 help="true, est:VO.npz (the fused estimate; camera_vo.py run on every frame of the memory's walk) "
                      "or legs:VO.npz (the legs' and the IMU's reckoning)")
  p.add_argument("--memory-walk", default=None, help="est:, legs: the memory's walk PREFIX")
  p.add_argument("--lens", default="f2.8")
  p.add_argument("--every-m", type=float, default=1.0)
  p.add_argument("--no-replace", action="store_true")
  p.add_argument("--carry", choices=("fused", "legs"), default="fused",
                 help="the belief between re-placings: VO with the gyro and legs (fused), or the legs and IMU alone")
  p.add_argument("--set", action="append", default=[], help="R key=value")
  p.add_argument("--seed", type=int, default=5)
  p.add_argument("--out", required=True)
  p = sub.add_parser("bar")
  p.add_argument("--walk", required=True)
  p.add_argument("--frames", required=True)
  p.add_argument("--phases", default=None)
  p.add_argument("--split", action="store_true")
  p.add_argument("--out", required=True)
  a = ap.parse_args(argv)
  if a.cmd == "bar":
    bar(a)
    return 0
  if cv2 is None:
    ap.error("OpenCV: uv run --with opencv-python-headless python scripts/camera_replace.py ...")
  for kv in a.set:
    k, v = kv.split("=")
    R[k] = type(R[k])(v)
  replace(a) if a.cmd == "replace" else combine(a)
  return 0


if __name__ == "__main__":
  sys.exit(main())
