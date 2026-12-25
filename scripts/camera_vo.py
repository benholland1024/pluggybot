"""#837, lane C: stereo visual odometry on the provisional pair's pictures, offline, with the
legs and the IMU, against the truth (which judges and feeds nothing). OpenCV, run as
`uv run --with opencv-python-headless python scripts/camera_vo.py ...` (not a dependency of the
project; the rules below that need none are pinned in tests/test_camera_placing.py).

  run FRAMES_DIR WALK_PREFIX --lens f2.8|f3.6|f2.1 --out RES.npz   the VO, every frame (`run`)
  eval RES.npz WALK_PREFIX [--routes] [--json OUT]                  its numbers against the legs and IMU
  texture FRAMES_DIR --lens L --out OUT.npz                         what of each picture a method can use
  lamps LIT_FRAMES_DIR [--vo RES.npz] [--json OUT]                  the lit eye's lamp sets and VO at a change
  still RES.npz WALK_PREFIX [--s 1.0]                               VO's movement standing still and walking
  gyro HEAD.npz [--gap 10]                                          the IMU's rotation over a frame against the truth

FRAMES_DIR is camera_draw.py's (frames.json, L/ and R/ pictures), WALK_PREFIX camera_walks.py's
(NAME_head.npz, NAME_dense.npz). The method (keyframe stereo VO, classic):
- a keyframe: Shi-Tomasi corners in the left picture, matched into the right by pyramidal
  Lucas-Kanade along the row (the pair is rectified as drawn), kept where the match comes back
  (forward-backward) and lies on its row; depth z = f B / d;
- each frame: the keyframe's points tracked from the previous frame (LK, forward-backward), the
  pose by PnP RANSAC seeded with the gyro's rotation, refined on the inliers;
- the verdict: enough inliers, a share of those tracked, spread over the picture, and the
  rotation since the keyframe within `gyro_deg` of the gyro's integrated over the same ticks;
- refused, the step is the gyro's rotation and the legs' translation; a new keyframe when the
  tracked points thin, the view moved on, or a step was refused.
Every number it decides by is in `P` (frozen on the walk "luca", loop-1225) and saved with the result.
Read: eval's `vo+gyro` is the method (`fuse`: the gyro's heading pulled toward VO's on accepted
steps, VO's step where accepted, the legs' where refused).
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

try:
  import cv2
  cv2.setNumThreads(1)
except ImportError:  # the rules the tests pin need none; every subcommand does
  cv2 = None

# ---- vo
P = dict(
  max_corners=1000, quality=0.001, min_dist=7,    # keyframe corners (FROZEN 12-25 on luca: "v4")
  lk_win=21, lk_levels=4, fb_px=0.7,              # tracking
  stereo_dy_px=0.8, min_disp_px=0.7, z_min=0.3, z_max=20.0,
  ransac_px=1.5, ransac_iters=200,
  min_inliers=20, min_ratio=0.5, min_cells=3,      # verdict: count, share, spread (cells of a 4x3 grid)
  gyro_deg=0.3,                                    # verdict: rotation off the gyro's, since the keyframe
  kf_min_tracked=60, kf_max_turn_deg=20.0, kf_max_move_m=1.0,
  kf_refusals=1,                                   # refusals running before a new keyframe
  noise=True,
)


def lens_image(png, lens, meta):
  g = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
  W, H = 728, 544
  if lens == "f3.6":
    oy, ox = (g.shape[0] - H) // 2, (g.shape[1] - W) // 2
    return g[oy:oy + H, ox:ox + W]
  if lens == "f2.8":
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
  return g                                         # drawn at the stream's size (f2.1)


def focal_px(lens, pair):
  return pair["lenses"][lens]["focal_mm"] / (pair["part"]["pixel_um"] * 2 / 1000.0)


def intrinsics(lens, meta):
  """(fx, fy) of the 728x544 picture `lens_image` makes, as drawn: a calibrated pair's own (the
  lens's nominal focal length over the binned pixel is 0.05 % off the drawn 522 px; the 2.8 mm
  picture, resized from the render, is 0.08 % wider than tall in pixels)."""
  W, H = 728, 544
  if meta.get("renderFpx"):
    f = meta["renderFpx"]
    if lens == "f3.6":
      return f, f
    if lens == "f2.8":
      return f * W / meta["W"], f * H / meta["H"]
  assert meta["W"] == W and meta["H"] == H, "a picture drawn at another size"
  f = (H / 2) / math.tan(math.radians(meta["fovy"]) / 2)
  return f, f


def add_noise(g, rng, pair):
  nz = pair["stream"]["noise"]
  fw, rd = nz["full_well_e"], nz["read_e"]
  s = g.astype(np.float32)
  e = s / 255.0 * fw
  sigma = np.sqrt(e + rd * rd) * 255.0 / fw
  return np.clip(np.rint(s + rng.standard_normal(g.shape).astype(np.float32) * sigma), 0, 255).astype(np.uint8)


def cam_R(fwd, up):
  f = np.asarray(fwd, float)
  u = np.asarray(up, float)
  r = np.cross(f, u)
  r /= np.linalg.norm(r)
  d = -u / np.linalg.norm(u)
  return np.stack([r, d, f / np.linalg.norm(f)], axis=1)      # world <- camera (x right, y down, z ahead)


def quat_mat(w, x, y, z):
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_deg(R):
  return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def yaw_of(R):
  return math.atan2(R[1, 0], R[0, 0])


#: the head log's rows are the odometry's ticks, 10 ms apart; a get-up skips them (the odometry waits while the
#: legs are the get-up's), and the gyro over such a gap is not in the log
HEAD_DT_S = 0.01


def even_rows(t, dt=HEAD_DT_S, tol=1e-3):
  """Refuse a head log whose rows are not `dt` apart: a gap (a get-up) would be integrated as one tick."""
  gaps = np.where(np.abs(np.diff(np.asarray(t, float)) - dt) > tol)[0]
  if len(gaps):
    i = int(gaps[0])
    raise ValueError(f"the head log's rows {i} and {i + 1} are {t[i + 1] - t[i]:.3f} s apart, not {dt} s "
                     f"({len(gaps)} such gaps): a get-up's gap, whose gyro was never logged; not read")


def refused_step(R_prev, t_prev, Ap, ahead, left, waist, M, o):
  """A refused step's pose (world <- left camera): turned by the gyro (`Ap`, camera frame), its head moved
  by the legs' step (`ahead`, `left`, in the pelvis's heading; the head is on the pelvis's vertical) laid
  along the pelvis's heading (the head's less the waist's angle), and the camera put back on its lever arm
  (`o`, head frame) -- turned on the spot, the camera swings round the head (C69's review)."""
  R_link = R_prev @ M.T
  head = t_prev - R_link @ o
  yaw = yaw_of(R_link) - waist
  c, s = math.cos(yaw), math.sin(yaw)
  head = head + np.array([c * ahead - s * left, s * ahead + c * left, 0.0])
  Rk = R_prev @ Ap
  return Rk, head + (Rk @ M.T) @ o


def gyro_chain(rates, dt):
  """Cumulative rotations G[i] = exp(w_1 dt) ... exp(w_i dt), G[0] = I."""
  w = rates * dt
  th = np.linalg.norm(w, axis=1)
  k = w / np.maximum(th, 1e-15)[:, None]
  Kx = np.zeros((len(w), 3, 3))
  Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
  Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
  E = np.eye(3) + np.sin(th)[:, None, None] * Kx + (1 - np.cos(th))[:, None, None] * Kx @ Kx
  G = np.zeros_like(E)
  G[0] = np.eye(3)
  for i in range(1, len(E)):
    G[i] = G[i - 1] @ E[i]
  return G


def wrap(a):
  return math.remainder(a, 2 * math.pi)


def triangulate(pts, d, fx, fy, B, cx, cy):
  """The left camera's 3D points (x right, y down, z ahead) of pixels `pts` (u, v) whose match in
  the right picture lies `d` px to the left on the same row: z = fx B / d."""
  z = fx * B / np.maximum(d, 1e-6)
  return np.stack([(pts[:, 0] - cx) * z / fx, (pts[:, 1] - cy) * z / fy, z], axis=1)


def verdict(inliers, tracked, spread, gyro_off_deg):
  """A step's candidate accepted (""), or the first reason it is refused: too few inliers, too small
  a share of the points tracked, too few cells of the picture, or its rotation since the keyframe
  off the gyro's by more than `gyro_deg`."""
  if inliers < P["min_inliers"]:
    return "few"
  if inliers < P["min_ratio"] * tracked:
    return "share"
  if spread < P["min_cells"]:
    return "spread"
  if gyro_off_deg > P["gyro_deg"]:
    return "gyro"
  return ""


class Stereo:
  def __init__(self, f, B, cx, cy, fy=None):
    self.f, self.B, self.cx, self.cy = f, B, cx, cy
    self.fy = f if fy is None else fy
    self.K = np.array([[f, 0, cx], [0, self.fy, cy], [0, 0, 1.0]])
    self.lk = dict(winSize=(P["lk_win"], P["lk_win"]), maxLevel=P["lk_levels"],
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

  def corners(self, L, mask=None):
    p = cv2.goodFeaturesToTrack(L, P["max_corners"], P["quality"], P["min_dist"], mask=mask, blockSize=7)
    return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2).astype(np.float32)

  def match(self, L, R, pts, mask=False):
    """3D points (left camera frame) of the corners `pts` that match on their row (and, with
    `mask`, which of `pts` they are)."""
    if len(pts) == 0:
      return (pts, np.zeros((0, 3)), np.zeros(0, bool)) if mask else (pts, np.zeros((0, 3)))
    guess = pts.copy()
    guess[:, 0] -= self.f * self.B / 3.0                 # a surface 3 m off
    pr, st, _ = cv2.calcOpticalFlowPyrLK(L, R, pts, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(R, L, pr, pts.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
    d = pts[:, 0] - pr[:, 0]
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pts, axis=1) < P["fb_px"]) \
         & (np.abs(pr[:, 1] - pts[:, 1]) < P["stereo_dy_px"]) & (d > P["min_disp_px"])
    X = triangulate(pts, d, self.f, self.fy, self.B, self.cx, self.cy)
    ok &= (X[:, 2] > P["z_min"]) & (X[:, 2] < P["z_max"])
    pts, X = pts[ok], X[ok]
    return (pts, X, ok) if mask else (pts, X)

  def track(self, A, B, pts):
    if len(pts) == 0:
      return pts, np.zeros(0, bool)
    pb_, st, _ = cv2.calcOpticalFlowPyrLK(A, B, pts, None, **self.lk)
    pa, st2, _ = cv2.calcOpticalFlowPyrLK(B, A, pb_, None, **self.lk)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pa - pts, axis=1) < P["fb_px"])
    return pb_, ok


def cells(pts, W, H, nx=4, ny=3):
  if len(pts) == 0:
    return 0
  cx = np.clip((pts[:, 0] / W * nx).astype(int), 0, nx - 1)
  cy = np.clip((pts[:, 1] / H * ny).astype(int), 0, ny - 1)
  return len(set(zip(cx.tolist(), cy.tolist())))


def run(frames_dir, walk_prefix, lens, every=1, limit=0, seed=0):
  frames_dir = pathlib.Path(frames_dir)
  meta = json.loads((frames_dir / "frames.json").read_text())
  pair = meta["pair"]
  fr = meta["frames"][::every]
  if limit:
    fr = fr[:limit]
  head = np.load(f"{walk_prefix}_head.npz")
  hrows, hcols = head["rows"], list(head["columns"])
  even_rows(hrows[:, hcols.index("t")])
  dense = np.load(f"{walk_prefix}_dense.npz")
  drows, dcols = dense["rows"], list(dense["columns"])
  f, fy = intrinsics(lens, meta)
  W, H = (728, 544)
  st = Stereo(f, pair["mount"]["baseline_m"], W / 2 - 0.5, H / 2 - 0.5, fy)
  # the mount: link <- left camera (rotation M, offset o), from the first frame's truth
  i0 = fr[0]["tick"]
  hr = hrows[i0]
  R_link0 = quat_mat(*hr[hcols.index("hqw"):hcols.index("hqw") + 4])
  p_link0 = hr[hcols.index("hx"):hcols.index("hx") + 3]
  pos, fwd, up = fr[0]["cams"]["L"]
  M = R_link0.T @ cam_R(fwd, up)
  o = R_link0.T @ (np.asarray(pos) - p_link0)
  rng = np.random.default_rng(seed)

  def load(k, side):
    g = lens_image(frames_dir / side / f"{fr[k]['k']:06d}.png", lens, meta)
    return add_noise(g, rng, pair) if P["noise"] else g

  # the gyro's readings integrated, tick by tick (100 Hz samples of the part's own readings): the
  # pelvis's rotation since the first tick. The attitude filter's orientation is no use here: its
  # tilt is pulled by the accelerometer and moved 0.5 deg in 0.1 s walking (tools/gyro_check.py)
  G = gyro_chain(hrows[:, hcols.index("gx"):hcols.index("gx") + 3], HEAD_DT_S)

  def imu_R(i):                                     # the pelvis's rotation since the first tick, by the gyro
    return G[i]

  def waist(i):
    return hrows[i, hcols.index("waist")]

  def link_from_imu(i):                              # link <- pelvis about z by the waist's angle (its encoder)
    a = waist(i)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])

  # the estimate: world <- left camera, started at the truth
  n = len(fr)
  est_R = np.zeros((n, 3, 3))
  est_t = np.zeros((n, 3))
  true_R = np.zeros((n, 3, 3))
  true_t = np.zeros((n, 3))
  acc = np.zeros(n, bool)
  why = np.zeros(n, "U12")
  n_in = np.zeros(n, int)
  n_tr = np.zeros(n, int)
  n_corners = np.zeros(n, int)
  n_stereo = np.zeros(n, int)
  kf_flag = np.zeros(n, bool)
  gyro_off = np.full(n, np.nan)
  step_ms = np.zeros(n)
  cand_rot = np.full(n, np.nan)
  cand_t = np.full(n, np.nan)
  for k in range(n):
    pos, fwd, up = fr[k]["cams"]["L"]
    true_R[k], true_t[k] = cam_R(fwd, up), np.asarray(pos)
  est_R[0], est_t[0] = true_R[0], true_t[0]

  def new_kf(k, L, R):
    pts = st.corners(L)
    n_corners[k] = len(pts)
    p, X = st.match(L, R, pts)
    n_stereo[k] = len(p)
    kf_flag[k] = True
    return {"k": k, "R": est_R[k].copy(), "t": est_t[k].copy(), "X": X, "pts": p, "alive": np.ones(len(p), bool),
            "tick": fr[k]["tick"]}

  L_prev = load(0, "L")
  R0 = load(0, "R")
  kf = new_kf(0, L_prev, R0)
  acc[0] = True
  why[0] = "start"
  refused_run = 0
  for k in range(1, n):
    t0 = time.perf_counter()
    L = load(k, "L")
    tick, ptick = fr[k]["tick"], fr[k - 1]["tick"]
    # the gyro's rotation of the camera since the keyframe and since the last frame
    A = M.T @ link_from_imu(kf["tick"]) @ imu_R(kf["tick"]).T @ imu_R(tick) @ link_from_imu(tick).T @ M
    Ap = M.T @ link_from_imu(ptick) @ imu_R(ptick).T @ imu_R(tick) @ link_from_imu(tick).T @ M
    pts, ok = st.track(L_prev, L, kf["pts"])
    kf["alive"] &= ok
    kf["pts"] = pts
    idx = np.where(kf["alive"])[0]
    n_tr[k] = len(idx)
    accepted, reason, Rk, tk = False, "", None, None
    if len(idx) >= 6:
      X = kf["X"][idx]
      uv = pts[idx]
      # seed: the gyro's rotation, the last translation
      R_seed = A.T                                     # camera_k <- keyframe camera
      prev_rel_t = est_R[k - 1].T @ (kf["t"] - est_t[k - 1])
      rvec0, _ = cv2.Rodrigues(R_seed)
      ok_p, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, st.K, None, rvec=rvec0.copy(), tvec=prev_rel_t.reshape(3, 1).copy(),
                                                 useExtrinsicGuess=True, iterationsCount=P["ransac_iters"],
                                                 reprojectionError=P["ransac_px"], confidence=0.999,
                                                 flags=cv2.SOLVEPNP_ITERATIVE)
      if ok_p and inl is not None and len(inl) >= 6:
        inl = inl[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(X[inl], uv[inl], st.K, None, rvec, tvec)
        Rck, _ = cv2.Rodrigues(rvec)                  # camera_k <- keyframe
        n_in[k] = len(inl)
        off = rot_deg(Rck @ A)                         # against the gyro's
        gyro_off[k] = off
        # judging only: the candidate against the truth, since the keyframe
        kk = kf["k"]
        R_true = true_R[k].T @ true_R[kk]
        t_true = true_R[k].T @ (true_t[kk] - true_t[k])
        cand_rot[k] = rot_deg(Rck @ R_true.T)
        cand_t[k] = float(np.linalg.norm(tvec[:, 0] - t_true))
        reason = verdict(len(inl), len(idx), cells(uv[inl], W, H), off)
        if not reason:
          accepted = True
          Rk = kf["R"] @ Rck.T
          tk = kf["t"] - Rk @ tvec[:, 0]
        # drop the outliers from the keyframe's set
        keep = np.zeros(len(idx), bool)
        keep[inl] = True
        kf["alive"][idx[~keep]] = False
      else:
        reason = "pnp"
    else:
      reason = "lost"
    if not accepted:
      # the legs' and the gyro's step: rotation by the gyro since the last frame, translation by the legs
      i, j = ptick, tick
      ox, oy, oth = (drows[:, dcols.index(c)] for c in ("odoX", "odoY", "odoTh"))
      dxw, dyw = ox[j] - ox[i], oy[j] - oy[i]
      c, s = math.cos(oth[i]), math.sin(oth[i])
      ahead, left = c * dxw + s * dyw, -s * dxw + c * dyw     # the legs' step in their own heading
      Rk, tk = refused_step(est_R[k - 1], est_t[k - 1], Ap, ahead, left, waist(i), M, o)
    est_R[k], est_t[k] = Rk, tk
    acc[k], why[k] = accepted, reason
    # a new keyframe?
    alive = int(kf["alive"].sum())
    moved = np.linalg.norm(est_t[k] - kf["t"])
    turned = rot_deg(kf["R"].T @ est_R[k])
    R_img = None
    refused_run = 0 if accepted else refused_run + 1
    if refused_run >= P["kf_refusals"] or alive < P["kf_min_tracked"] or turned > P["kf_max_turn_deg"] \
       or moved > P["kf_max_move_m"]:
      refused_run = 0
      R_img = load(k, "R")
      kf = new_kf(k, L, R_img)
    L_prev = L
    step_ms[k] = (time.perf_counter() - t0) * 1000
  return dict(est_R=est_R, est_t=est_t, true_R=true_R, true_t=true_t, acc=acc, why=why, n_in=n_in, n_tr=n_tr,
              n_corners=n_corners, n_stereo=n_stereo, kf=kf_flag, gyro_off=gyro_off, step_ms=step_ms,
              cand_rot=cand_rot, cand_t=cand_t,
              ticks=np.array([x["tick"] for x in fr]), t=np.array([x["t"] for x in fr]),
              phase=np.array([x["phase"] or "" for x in fr]), M=M, o=o, f=f, P=json.dumps(P))

# ---- eval
def planar_from_cam(est_R, est_t, M, o):
  """The head's (x, y, heading) from the left camera's world pose."""
  out = np.zeros((len(est_R), 3))
  for k in range(len(est_R)):
    R_link = est_R[k] @ M.T
    p = est_t[k] - R_link @ o
    out[k] = (p[0], p[1], yaw_of(R_link))
  return out


def waist_at(walk_prefix, ticks):
  """The waist's encoder (rad) at `ticks`, off the walk's head log."""
  h = np.load(f"{walk_prefix}_head.npz")
  return h["rows"][ticks, list(h["columns"]).index("waist")]


def windows(est, true, t, window, step=5.0, min_walk=2.0):
  """Per window: heading error (deg a minute), position error per metre walked."""
  hd, pm, idx = [], [], []
  starts = np.arange(t[0], t[-1] - window, step)
  for s in starts:
    i = int(np.searchsorted(t, s))
    j = int(np.searchsorted(t, s + window))
    if j >= len(t):
      break
    dh = wrap((est[j, 2] - est[i, 2]) - (true[j, 2] - true[i, 2]))
    hd.append(abs(math.degrees(dh)) / (window / 60.0))
    walked = float(np.sum(np.hypot(np.diff(true[i:j + 1, 0]), np.diff(true[i:j + 1, 1]))))
    def local(a):
      c, s_ = math.cos(a[i, 2]), math.sin(a[i, 2])
      dx, dy = a[j, 0] - a[i, 0], a[j, 1] - a[i, 1]
      return np.array([c * dx + s_ * dy, -s_ * dx + c * dy])
    if walked >= min_walk:
      pm.append(float(np.linalg.norm(local(est) - local(true))) / walked)
    idx.append(i)
  return np.array(hd), np.array(pm)


def from_start(est, true):
  e_h = np.abs(np.degrees([wrap(a - b) for a, b in zip(est[:, 2], true[:, 2])]))
  e_p = np.hypot(est[:, 0] - true[:, 0], est[:, 1] - true[:, 1])
  walked = float(np.sum(np.hypot(np.diff(true[:, 0]), np.diff(true[:, 1]))))
  return {"endHeadingDeg": round(float(e_h[-1]), 2), "worstHeadingDeg": round(float(e_h.max()), 2),
          "endPosM": round(float(e_p[-1]), 3), "worstPosM": round(float(e_p.max()), 3), "walkedM": round(walked, 1)}


def fuse(vo, legs, gyro_yaw, acc, t, wn=0.05, waist=None):
  """Heading: the gyro's, pulled toward vo's by a second-order complementary filter (natural
  frequency `wn` rad/s, damping 1; its integral term learns the gyro's offset), vo's correction
  applied only on accepted steps. Position: vo's step where accepted, the legs' step (laid along the
  fused heading) where refused. `vo` is the head's; `legs` and `gyro_yaw` are the pelvis's, carried to
  the head by `waist` (its encoder, rad, per frame): left out, a refused step was laid off the pelvis's
  heading by the waist's angle and the heading never turned with the waist."""
  if waist is not None:
    w = np.asarray(waist, float)
    legs = np.column_stack([legs[:, 0], legs[:, 1], legs[:, 2] + w])
    gyro_yaw = np.asarray(gyro_yaw, float) + w
  n = len(t)
  out = np.zeros((n, 3))
  out[0] = vo[0]
  h, bias = vo[0, 2], 0.0
  kp, ki = 2 * wn, wn * wn
  for k in range(1, n):
    dt = t[k] - t[k - 1]
    h = h + wrap(gyro_yaw[k] - gyro_yaw[k - 1]) - bias * dt
    if acc[k]:
      e = wrap(vo[k, 2] - h)
      h += kp * e * dt
      bias -= ki * e * dt
    if acc[k]:
      c0, s0 = math.cos(vo[k - 1, 2]), math.sin(vo[k - 1, 2])
      dx, dy = vo[k, 0] - vo[k - 1, 0], vo[k, 1] - vo[k - 1, 1]
    else:
      c0, s0 = math.cos(legs[k - 1, 2]), math.sin(legs[k - 1, 2])
      dx, dy = legs[k, 0] - legs[k - 1, 0], legs[k, 1] - legs[k - 1, 1]
    ahead, left = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
    c1, s1 = math.cos(out[k - 1, 2]), math.sin(out[k - 1, 2])
    out[k] = (out[k - 1, 0] + c1 * ahead - s1 * left, out[k - 1, 1] + s1 * ahead + c1 * left, h)
  return out


def fuse_routes(vo, legs, gyro_yaw, acc, t, segs, waist=None):
  """`fuse` afresh on each of `segs` (index runs): a routes walk puts the robot at each route's start
  (a warp), where the legs' and the IMU's heading is set to the truth and VO's is not; carried across
  the warp, the filter pulled the heading back toward VO's for the next ~30 s (hb walks: end headings
  of 43 and 122 deg, median over routes, where afresh they were under 1 deg)."""
  w = None if waist is None else np.asarray(waist, float)
  out = fuse(vo, legs, gyro_yaw, acc, t, waist=w)
  for s in segs:
    s = np.asarray(s)
    out[s] = fuse(vo[s], legs[s], gyro_yaw[s], acc[s], t[s], waist=None if w is None else w[s])
  return out


def evaluate(res_path, walk, window=60.0, phases=None):
  r = np.load(res_path, allow_pickle=True)
  d = np.load(f"{walk}_dense.npz")
  drows, dcols = d["rows"], list(d["columns"])
  ticks, t = r["ticks"], r["t"]
  def col(name):
    return drows[ticks, dcols.index(name)]
  legs = np.stack([col("odoX"), col("odoY"), col("odoTh")], axis=1)
  legs_true = np.stack([col("x"), col("y"), col("th")], axis=1)
  vo = planar_from_cam(r["est_R"], r["est_t"], r["M"], r["o"])
  vo_true = planar_from_cam(r["true_R"], r["true_t"], r["M"], r["o"])
  fused = fuse(vo, legs, col("odoTh"), r["acc"], t, waist=waist_at(walk, ticks))
  sel = np.ones(len(t), bool)
  out = {"frames": int(len(t)), "accepted": round(float(r["acc"].mean()), 4),
         "why": {w: int((r["why"] == w).sum()) for w in sorted(set(r["why"].tolist())) if w},
         "stepMsMedian": round(float(np.median(r["step_ms"][1:])), 1),
         "stepMsP95": round(float(np.percentile(r["step_ms"][1:], 95)), 1)}
  for name, est, tru in (("legs+imu", legs, legs_true), ("vo", vo, vo_true), ("vo+gyro", fused, vo_true)):
    hd, pm = windows(est[sel], tru[sel], t[sel], window)
    out[name] = {"headingDegPerMin": {"median": round(float(np.median(hd)), 2), "p95": round(float(np.percentile(hd, 95)), 2)},
                 "posPerM": {"median": round(float(np.median(pm)), 4) if len(pm) else None,
                             "p95": round(float(np.percentile(pm, 95)), 4) if len(pm) else None, "windows": int(len(pm))},
                 "fromStart": from_start(est[sel], tru[sel])}
  # the verdict: each step's candidate against the truth since its keyframe
  cr, ct, acc = r["cand_rot"], r["cand_t"], r["acc"]
  has = ~np.isnan(cr)
  bad = has & ((cr > 0.5) | (ct > 0.05))
  out["verdict"] = {"candidates": int(has.sum()), "acceptedBad": int((acc & bad).sum()),
                    "acceptedGood": int((acc & has & ~bad).sum()), "refusedGood": int((~acc & has & ~bad).sum()),
                    "refusedBad": int((~acc & bad).sum()), "noCandidate": int((~has).sum() - 1),
                    "bad": "rotation off the truth's since the keyframe > 0.5 deg or translation > 5 cm"}
  return out


def reanchor(est, true, i):
  """`est` moved rigidly in the plane so that its pose at frame `i` is the truth's there."""
  dh = wrap(true[i, 2] - est[i, 2])
  c, s_ = math.cos(dh), math.sin(dh)
  out = np.empty_like(est)
  dx, dy = est[:, 0] - est[i, 0], est[:, 1] - est[i, 1]
  out[:, 0] = true[i, 0] + c * dx - s_ * dy
  out[:, 1] = true[i, 1] + s_ * dx + c * dy
  out[:, 2] = est[:, 2] + dh
  return out


def route_segments(phase):
  """A routes walk's segments: each route's look round and walk (phases `look:R` and `R`), as one
  run of frames; the robot was put at the route's start (a warp) just before its first frame."""
  segs, cur, name = [], [], None
  for k, ph in enumerate(phase):
    r = ph[5:] if ph.startswith("look:") else ph
    if cur and r != name:
      segs.append((name, cur))
      cur = []
    name = r
    cur.append(k)
  if cur:
    segs.append((name, cur))
  return segs


def evaluate_routes(res_path, walk):
  """Per route of a routes walk: each estimate re-anchored to the truth at the route's first frame
  (after the warp), the fusion begun afresh there (`fuse_routes`), its error at the route's end and
  its worst, and the end error per metre walked."""
  r = np.load(res_path, allow_pickle=True)
  d = np.load(f"{walk}_dense.npz")
  drows, dcols = d["rows"], list(d["columns"])
  ticks, t = r["ticks"], r["t"]
  def col(name):
    return drows[ticks, dcols.index(name)]
  legs = np.stack([col("odoX"), col("odoY"), col("odoTh")], axis=1)
  legs_true = np.stack([col("x"), col("y"), col("th")], axis=1)
  vo = planar_from_cam(r["est_R"], r["est_t"], r["M"], r["o"])
  vo_true = planar_from_cam(r["true_R"], r["true_t"], r["M"], r["o"])
  segs = route_segments([str(p) for p in r["phase"]])
  fused = fuse_routes(vo, legs, col("odoTh"), r["acc"], t, [seg for _, seg in segs], waist=waist_at(walk, ticks))
  out = {"routes": []}
  for name, seg in segs:
    a, b = seg[0] + 1, seg[-1] + 1               # from the first frame after the warp's own
    row = {"route": name, "frames": len(seg), "accepted": round(float(r["acc"][a:b].mean()), 3)}
    for nm, est, tru in (("legs+imu", legs, legs_true), ("vo", vo, vo_true), ("vo+gyro", fused, vo_true)):
      e = reanchor(est[a:b], tru[a:b], 0)
      fs = from_start(e, tru[a:b])
      fs["endPosPerM"] = round(fs["endPosM"] / fs["walkedM"], 4) if fs["walkedM"] >= 1.0 else None
      row[nm] = fs
    out["routes"].append(row)
  return out

# ---- texture
CELL = 16
BLANK_CORNERS = 15


def calibrate(pair, rng, grey=128, n=4):
  vals = []
  for _ in range(n):
    flat = np.full((544, 728), grey, np.uint8)
    g = add_noise(flat, rng, pair).astype(np.float32) / 255.0
    vals.append(cv2.cornerMinEigenVal(g, 7, 3).ravel())
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
  v = np.concatenate(vals)
  return 10 * float(np.percentile(v, 99.9)), 5 * float(gx.std())


def cell_share(mask):
  H, W = mask.shape
  m = mask[: H // CELL * CELL, : W // CELL * CELL].reshape(H // CELL, CELL, W // CELL, CELL)
  return float(m.any(axis=(1, 3)).mean())

# ---- lamps
def changes(frames):
  """Per frame: True where the lit set (as a set, either camera: they are equal) differs from the
  frame before's; the first frame False."""
  sets = [frozenset(f["lamps"]["L"]) for f in frames]
  return np.array([False] + [sets[k] != sets[k - 1] for k in range(1, len(sets))])


def still_windows(r, walk, S=1.0):
  """Over windows of `S` s (every half window): how far VO's estimate and the legs' reckoning move
  while the head truly moves under 1 cm, and VO's against the truth's while it walks over 10 cm."""
  vo = planar_from_cam(r["est_R"], r["est_t"], r["M"], r["o"])
  tr = planar_from_cam(r["true_R"], r["true_t"], r["M"], r["o"])
  d = np.load(f"{walk}_dense.npz")
  dr, dc = d["rows"], list(d["columns"])
  tk = r["ticks"]
  legs = np.stack([dr[tk, dc.index("odoX")], dr[tk, dc.index("odoY")]], 1)
  n = int(round(S / 0.1))
  still, moving = [], []
  for i in range(0, len(tr) - n, max(1, n // 2)):
    j = i + n
    dt = np.hypot(*(tr[j, :2] - tr[i, :2]))
    dv = np.hypot(*(vo[j, :2] - vo[i, :2]))
    dl = np.hypot(*(legs[j] - legs[i]))
    (still if dt < 0.01 else moving).append((dt, dv, dl))
  still, moving = np.array(still), np.array(moving)
  w = moving[moving[:, 0] > 0.1]
  def cm(x):
    return round(float(x) * 100, 2)
  return {"windowS": S, "still": {"windows": len(still), "voMovedCm": {"median": cm(np.median(still[:, 1])),
          "p95": cm(np.percentile(still[:, 1], 95)), "p99": cm(np.percentile(still[:, 1], 99)), "max": cm(still[:, 1].max())},
          "legsMovedCmMedian": cm(np.median(still[:, 2]))},
          "walking": {"windows": len(w), "voOverTruth": {"median": round(float(np.median(w[:, 1] / w[:, 0])), 3),
                      "p5": round(float(np.percentile(w[:, 1] / w[:, 0], 5)), 3)}, "voUnder3Cm": int((w[:, 1] < 0.03).sum())}}


def gyro_check(rows, cols, gap=10):
  """The head's rotation over `gap` ticks: the attitude filter's, and the raw gyro integrated tick by
  tick (each carried to the head by the waist's encoder), each against the truth's (deg)."""
  hq, aq, g, wa = cols.index("hqw"), cols.index("aqw"), cols.index("gx"), cols.index("waist")
  def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
  even_rows(rows[:, cols.index("t")])
  G = gyro_chain(rows[:, g:g + 3], HEAD_DT_S)
  out = {"attitude3d": [], "gyro3d": [], "attitudeYaw": [], "gyroYaw": []}
  for i in range(0, len(rows) - gap, gap):
    j = i + gap
    Rt = quat_mat(*rows[i, hq:hq + 4]).T @ quat_mat(*rows[j, hq:hq + 4])
    Ra = Rz(rows[i, wa]).T @ quat_mat(*rows[i, aq:aq + 4]).T @ quat_mat(*rows[j, aq:aq + 4]) @ Rz(rows[j, wa])
    Rg = Rz(rows[i, wa]).T @ G[i].T @ G[j] @ Rz(rows[j, wa])
    out["attitude3d"].append(rot_deg(Rt.T @ Ra))
    out["gyro3d"].append(rot_deg(Rt.T @ Rg))
    yt = yaw_of(Rt)
    out["attitudeYaw"].append(abs(math.degrees(wrap(yaw_of(Ra) - yt))))
    out["gyroYaw"].append(abs(math.degrees(wrap(yaw_of(Rg) - yt))))
  return {k: {"median": round(float(np.median(v)), 3), "p95": round(float(np.percentile(v, 95)), 3),
              "max": round(float(np.max(v)), 3), "overS": gap * 0.01} for k, v in out.items()}


def texture(frames_dir, lens, every=10):
  d = pathlib.Path(frames_dir)
  meta = json.loads((d / "frames.json").read_text())
  pair = meta["pair"]
  rng = np.random.default_rng(11)
  tau, gtau = calibrate(pair, rng)
  f, fy = intrinsics(lens, meta)
  st = Stereo(f, pair["mount"]["baseline_m"], 728 / 2 - 0.5, 544 / 2 - 0.5, fy)
  ks = list(range(0, len(meta["frames"]), every))
  cols = {k: [] for k in ("k", "corners", "cornerShare", "xgradShare", "stereoPts")}
  for k in ks:
    L = add_noise(lens_image(d / "L" / f"{k:06d}.png", lens, meta), rng, pair)
    R = add_noise(lens_image(d / "R" / f"{k:06d}.png", lens, meta), rng, pair)
    g = L.astype(np.float32) / 255.0
    pts = st.corners(L)
    p3, _ = st.match(L, R, pts)
    cols["k"].append(k)
    cols["corners"].append(len(pts))
    cols["stereoPts"].append(len(p3))
    cols["cornerShare"].append(cell_share(cv2.cornerMinEigenVal(g, 7, 3) > tau))
    cols["xgradShare"].append(cell_share(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) > gtau))
  out = {k: np.array(v) for k, v in cols.items()}
  out["phase"] = np.array([meta["frames"][k]["phase"] or "" for k in ks])
  out["blank"] = out["stereoPts"] < BLANK_CORNERS
  out["tau"], out["gtau"] = np.float64(tau), np.float64(gtau)
  return out


def lamps(frames_dir, vo_res=None):
  d = pathlib.Path(frames_dir)
  fr = json.loads((d / "frames.json").read_text())["frames"]
  assert all(f["lamps"]["L"] == f["lamps"]["R"] for f in fr), "the pair lit by different lamp sets"
  ch = changes(fr)
  t = np.array([f["t"] for f in fr])
  pos = np.array([f["cams"]["L"][0][:2] for f in fr])
  walked = float(np.sum(np.hypot(*np.diff(pos, axis=0).T)))
  grey = np.array([cv2.imread(str(d / "L" / f"{f['k']:06d}.png"), cv2.IMREAD_GRAYSCALE).mean() for f in fr])
  dg = np.abs(np.diff(grey, prepend=grey[0]))
  rest = ~ch.copy()
  rest[0] = False
  def stats(x):
    return {"median": round(float(np.median(x)), 2), "p95": round(float(np.percentile(x, 95)), 2),
            "max": round(float(x.max()), 2)} if len(x) else None
  out = {"frames": len(fr), "minutes": round(float((t[-1] - t[0]) / 60), 2), "walkedM": round(walked, 1),
         "changes": int(ch.sum()), "perMinute": round(float(ch.sum() / ((t[-1] - t[0]) / 60)), 2),
         "perMetre": round(float(ch.sum() / walked), 3),
         "meanGreyJump": {"atChange": stats(dg[ch]), "otherwise": stats(dg[rest])}}
  if vo_res is not None:
    r = np.load(vo_res, allow_pickle=True)
    assert len(r["acc"]) == len(fr)
    acc, why, cr, ct = r["acc"], r["why"], r["cand_rot"], r["cand_t"]
    bad = ~np.isnan(cr) & ((cr > 0.5) | (ct > 0.05))
    def side(m):
      return {"steps": int(m.sum()), "accepted": round(float(acc[m].mean()), 3) if m.any() else None,
              "acceptedBad": int((acc & bad & m).sum()),
              "badCandidates": round(float(bad[m].mean()), 3) if m.any() else None,
              "why": {w: int(((why == w) & m).sum()) for w in sorted(set(why[m].tolist())) if w}}
    out["vo"] = {"intoChange": side(ch), "otherSteps": side(rest),
                 "bad": "candidate rotation off the truth's since the keyframe > 0.5 deg or translation > 5 cm"}
  return out


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  p = sub.add_parser("run")
  p.add_argument("frames")
  p.add_argument("walk")
  p.add_argument("--lens", default="f2.8")
  p.add_argument("--every", type=int, default=1)
  p.add_argument("--limit", type=int, default=0)
  p.add_argument("--set", action="append", default=[], help="P key=value")
  p.add_argument("--seed", type=int, default=0, help="the part's noise's draws")
  p.add_argument("--out", required=True)
  p = sub.add_parser("eval")
  p.add_argument("res")
  p.add_argument("walk")
  p.add_argument("--window", type=float, default=60.0)
  p.add_argument("--routes", action="store_true", help="a routes walk: each route re-anchored at its start")
  p.add_argument("--json", default=None)
  p = sub.add_parser("texture")
  p.add_argument("frames")
  p.add_argument("--lens", default="f2.8")
  p.add_argument("--every", type=int, default=10)
  p.add_argument("--out", required=True)
  p = sub.add_parser("lamps")
  p.add_argument("frames")
  p.add_argument("--vo", default=None)
  p.add_argument("--json", default=None)
  p = sub.add_parser("still")
  p.add_argument("res")
  p.add_argument("walk")
  p.add_argument("--s", type=float, default=1.0)
  p.add_argument("--json", default=None)
  p = sub.add_parser("gyro")
  p.add_argument("head")
  p.add_argument("--gap", type=int, default=10)
  p.add_argument("--json", default=None)
  a = ap.parse_args(argv)
  if cv2 is None and a.cmd in ("run", "texture", "lamps"):
    ap.error("OpenCV: uv run --with opencv-python-headless python scripts/camera_vo.py ...")
  def emit(out, path):
    print(json.dumps(out, indent=1))
    if path:
      pathlib.Path(path).write_text(json.dumps(out, indent=1))
  if a.cmd == "run":
    for kv in a.set:
      k, v = kv.split("=")
      P[k] = type(P[k])(v) if not isinstance(P[k], bool) else v in ("1", "true", "True")
    t = time.time()
    r = run(a.frames, a.walk, a.lens, a.every, a.limit, a.seed)
    np.savez_compressed(a.out, **r)
    print(f"{a.out}: {len(r['t'])} frames, accepted {r['acc'].mean():.3f}, step {np.median(r['step_ms']):.1f} ms median, "
          f"{time.time() - t:.0f} s")
  elif a.cmd == "eval":
    emit(evaluate_routes(a.res, a.walk) if a.routes else evaluate(a.res, a.walk, a.window), a.json)
  elif a.cmd == "texture":
    out = texture(a.frames, a.lens, a.every)
    np.savez_compressed(a.out, **out)
    print(f"{pathlib.Path(a.frames).name} {a.lens}: {len(out['k'])} frames; corners median {np.median(out['corners']):.0f}, "
          f"with depth {np.median(out['stereoPts']):.0f}; corner share {np.median(out['cornerShare']):.3f}, "
          f"x-gradient share {np.median(out['xgradShare']):.3f}; blank {int(out['blank'].sum())} ({out['blank'].mean():.3f})")
  elif a.cmd == "lamps":
    emit(lamps(a.frames, a.vo), a.json)
  elif a.cmd == "still":
    emit(still_windows(np.load(a.res, allow_pickle=True), a.walk, a.s), a.json)
  elif a.cmd == "gyro":
    z = np.load(a.head)
    emit(gyro_check(z["rows"], list(z["columns"]), a.gap), a.json)
  return 0


if __name__ == "__main__":
  sys.exit(main())
