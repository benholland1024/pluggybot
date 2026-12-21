"""Depth from the cameras alone, scored offline (#816, stage 1).

`--poses ROOT`: the places, each camera's pose as mounted on a humanoid
standing there (the D435's colour imager, a second view 50 mm to its right
for the stereo models, the navigation camera), the truth at that pose --
MuJoCo's depth with the robot out of the way, the head LIDAR's band, the
D435's own simulated frame and the walker's grid off the world -- into
ROOT/truth/ (poses.json and an npz a place), and the pictures' pinholes into
ROOT/camera.json for the models' runners. The pictures the models read are
the site's eye page's, rendered from poses.json (rooftop's `/experiments/
pluggyworld/eye`); MuJoCo's own colour render is kept beside them as a
cross-check that sets no bar.

`--score ROOT`: every model's depth (ROOT/pred/<model>/<place>__<view>.npz,
its kind in kind.json) laid into the band the robot's map is laid from and
scored per place against the truth, beside the LIDAR's band and the D435's
own (`depth_score.py`; the issue's bars: a reading on 90 % of the bearings
in view, a median band error of 10 cm or less within 3 m, the plain wall on
its own).
"""

import argparse
import json
import math
import pathlib
import sys
import zlib

import numpy as np

#: The picture every camera is rendered at: the D435's colour stream at
#: 720p (69 x 42 deg at fovy 42) and the Camera Module 3 in 16:9 (67 x 41).
WIDTH, HEIGHT = 1280, 720
#: The stereo pair's baseline, m: the D435's imagers' (the eye draws no
#: infrared dots, so this pair is two plain cameras).
BASELINE_M = 0.050
#: How far the robot is put out of every camera's way for the truth render.
AWAY_M = 400.0

# name, case, x, y, heading deg, floor z, dark (the eye's lights off and a
# headlight at the camera). The plain wall's places are set by their camera's
# distance to the wall's face (`--poses` measures it with a ray).
PLACES = [
  # the plain wall, straight on: the bedroom's outside wall from the garden
  # (the site hangs pictures only on a face that looks into a room, so this
  # one is paint, a skirting and grass), and room_east's east wall inside
  # (a picture over it in the navigation camera's view, a rug before it)
  ("wall_0.5", "plain_wall", 8.5, 4.3, 180.0, 0.0, False, 0.5),
  ("wall_1.0", "plain_wall", 8.5, 4.3, 180.0, 0.0, False, 1.0),
  ("wall_2.0", "plain_wall", 8.5, 4.3, 180.0, 0.0, False, 2.0),
  ("wall_3.0", "plain_wall", 8.5, 4.3, 180.0, 0.0, False, 3.0),
  ("wall_in_1.0", "wall_inside", 3.0, -4.0, 0.0, 0.0, False, 1.0),
  ("wall_in_3.0", "wall_inside", 3.0, -4.0, 0.0, 0.0, False, 3.0),
  # the fence beside the street: 3 m each side on the street, 0.75 m on the
  # sidewalk, and faced from 2 m
  ("fence_side_3m", "fence", 13.0, -2.0, 90.0, 0.0, False, None),
  ("fence_side_0.75m", "fence", 10.75, -2.5, 90.0, 0.0, False, None),
  ("fence_facing_2m", "fence", 12.1, -2.0, 180.0, 0.0, False, None),
  ("fence_oblique", "fence", 13.0, -2.0, 135.0, 0.0, False, None),
  # rooms with furniture
  ("living_couch", "furniture", 0.6, 0.8, 0.0, 0.0, False, None),
  ("kitchen_counter", "furniture", -8.5, 3.0, 90.0, 0.0, False, None),
  ("workshop_table", "furniture", -8.5, 0.6, -90.0, 0.0, False, None),
  ("bedroom_bed", "furniture", 2.2, 4.4, 165.0, 0.0, False, None),
  ("dining_tables", "furniture", 21.9, -9.6, -90.0, 0.0, False, None),
  ("shop_gondola", "furniture", 20.6, -22.2, 0.0, 0.0, False, None),
  ("study_table", "furniture", 17.5, -0.7, -90.0, 0.0, False, None),
  ("lab_bench", "furniture", 25.2, 1.5, 0.0, 0.0, False, None),
  # where the drift flights walk (#572: the house, the street, the storeroom)
  ("drift_start", "drift", 1.5, 0.5, 180.0, 0.0, False, None),
  ("drift_hall", "drift", -3.5, 1.5, -90.0, 0.0, False, None),
  ("drift_garden_gate", "drift", 7.5, 3.1, 0.0, 0.0, False, None),
  ("drift_street", "drift", 13.0, 3.1, 0.0, 0.0, False, None),
  ("drift_lobby", "drift", 20.5, 1.5, -90.0, 0.0, False, None),
  ("drift_storeroom", "drift", 25.0, -3.0, 0.0, 0.0, False, None),
  ("drift_station", "drift", 3.5, -0.2, -90.0, 0.0, False, None),
  # the stairs: down the flight from the landing, and up it from its foot
  ("stairs_down", "stairs", -4.45, -5.2, 90.0, 0.9, False, None),
  ("stairs_up", "stairs", -4.45, -1.2, -90.0, 0.0, False, None),
  # dark rooms, the headlight on (the same poses, the eye's lights off)
  ("dark_wall_1.0", "dark", 3.0, -4.0, 0.0, 0.0, True, 1.0),
  ("dark_hall", "dark", -3.5, 1.5, -90.0, 0.0, True, None),
  ("dark_living_couch", "dark", 0.6, 0.8, 0.0, 0.0, True, None),
]


def _world():
  import mujoco
  from pluggybot.humanoid.world import home_spec
  spec = home_spec(first_at=(0.0, 0.0))
  spec.visual.global_.offwidth = WIDTH
  spec.visual.global_.offheight = HEIGHT
  m = spec.compile()
  d = mujoco.MjData(m)
  return m, d


def _stand(m, d, x, y, yaw, floor_z=0.0):
  """`HumanoidBody.start_at` on a bare model: upright at (x, y), facing
  `yaw`, standing, its arms hanging -- `floor_z` up (the landing)."""
  import mujoco
  from pluggybot.humanoid import model as hm
  adr = m.jnt_qposadr[m.joint(f"{hm.ROBOT_ROOT}_root").id]
  d.qpos[adr:adr + 3] = [x, y, hm.stand_height() + floor_z]
  d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
  stand = hm.stand_qpos()
  for name in hm.qpos_order():
    d.qpos[m.jnt_qposadr[m.joint(name).id]] = stand.get(name, 0.0)
  d.qvel[:] = 0.0
  mujoco.mj_forward(m, d)


def _cam(m, d, name):
  """A camera's world pose and its axes (MuJoCo's: x right, y up, looking
  along -z), as the eye is handed it (`mind.look.camera_pose`)."""
  i = m.camera(name).id
  pos = np.array(d.cam_xpos[i], dtype=float)
  mat = np.array(d.cam_xmat[i], dtype=float).reshape(3, 3)
  return {"pos": pos.tolist(), "forward": (-mat[:, 2]).tolist(), "up": mat[:, 1].tolist(),
          "right": mat[:, 0].tolist(), "fovy": float(m.cam_fovy[i]),
          "width": WIDTH, "height": HEIGHT}


def _face(m, d, x, y, yaw, z=1.0):
  """How far the first surface is from (x, y) along the heading `yaw`, m,
  1 m up, by a ray over the world's geoms (the robot already away)."""
  import mujoco
  geomid = np.zeros(1, dtype=np.int32)
  return float(mujoco.mj_ray(m, d, np.array([x, y, z]),
                             np.array([math.cos(yaw), math.sin(yaw), 0.0]),
                             np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), 1, -1, geomid))


def _free_cam(m, cam):
  """A free camera at a camera pose (no roll, as none of the robot's
  cameras standing has), the model's fovy set to the camera's."""
  import mujoco
  fwd = np.asarray(cam["forward"])
  free = mujoco.MjvCamera()
  free.type = mujoco.mjtCamera.mjCAMERA_FREE
  free.lookat[:] = np.asarray(cam["pos"]) + fwd
  free.distance = 1.0
  free.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
  free.elevation = math.degrees(math.asin(max(-1.0, min(1.0, fwd[2]))))
  m.vis.global_.fovy = cam["fovy"]
  return free


def _render_depth(renderer, m, d, cam, depth=True):
  """MuJoCo's picture from a camera pose: its depth (axial, m) or colour."""
  free = _free_cam(m, cam)
  if depth:
    renderer.enable_depth_rendering()
  else:
    renderer.disable_depth_rendering()
  renderer.update_scene(d, camera=free)
  return renderer.render().copy()


def _render_seg(renderer, m, d, cam) -> np.ndarray:
  """MuJoCo's picture of which body each pixel sees: its id + 1, 0 none."""
  import mujoco
  free = _free_cam(m, cam)
  renderer.disable_depth_rendering()
  renderer.enable_segmentation_rendering()
  try:
    renderer.update_scene(d, camera=free)
    seg = renderer.render().copy()
  finally:
    renderer.disable_segmentation_rendering()
  out = np.zeros(seg.shape[:2], dtype=np.uint16)
  geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
  out[geom] = m.geom_bodyid[seg[..., 0][geom]] + 1
  return out


def camera_json(meta: dict) -> dict:
  """The pictures' pinholes, for the models' runners and the scorer: square
  pixels, no distortion, cx and cy in OpenCV's pixel-centre convention, the
  right view the colour view moved `baselineM` along its +x (a rectified
  pair)."""
  views = meta["places"][0]["views"]

  def pinhole(view: str) -> dict:
    fovy = views[view]["fovy"]
    f = (HEIGHT / 2) / math.tan(math.radians(fovy) / 2)
    return {"fx": f, "fy": f, "cx": (WIDTH - 1) / 2, "cy": (HEIGHT - 1) / 2, "fovyDeg": fovy,
            "fovxDeg": math.degrees(2 * math.atan((WIDTH / 2) / f))}
  return {"width": WIDTH, "height": HEIGHT, "baselineM": BASELINE_M,
          "note": "pinhole, square pixels, no distortion; cx, cy in OpenCV pixel-centre convention; "
                  "right = color + baselineM along the camera's +x (a rectified pair); depth outputs "
                  "are AXIAL (z), metres",
          **{v: pinhole(v) for v in ("color", "right", "nav")},
          "views": [f"{p['name']}__{v}" for p in meta["places"] for v in ("color", "right", "nav")],
          "places": [{"name": p["name"], "case": p["case"], "dark": p["dark"]} for p in meta["places"]]}


def poses(root: pathlib.Path, only: list[str] | None = None) -> None:
  import mujoco
  from pluggybot.humanoid import model as hm
  from pluggybot.humanoid.scan import ideal_scan, scan_offsets
  from pluggybot.perception.depth import UNCULLED, DepthCamera
  from pluggybot.perception.lidar import Lidar
  from pluggybot.robot import FIRST

  out = root / "truth"
  out.mkdir(parents=True, exist_ok=True)
  m, d = _world()
  root = m.body(hm.ROBOT_ROOT).id
  renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
  # the colour imager ahead of the pelvis, standing
  _stand(m, d, 0.0, 0.0, 0.0)
  cam_ahead = float(d.cam_xpos[m.camera("color_eye").id][0] - d.xpos[root][0])
  rows = []
  for (name, case, x, y, hdg, floor_z, dark, wall_d) in PLACES:
    if only and name not in only:
      continue
    yaw = math.radians(hdg)
    if wall_d is not None:
      # (x, y) is a point before the wall: the robot is stood so that its
      # colour imager is `wall_d` from the wall's face along its heading
      _stand(m, d, AWAY_M, AWAY_M, 0.0)
      ahead = _face(m, d, x, y, yaw) - wall_d - cam_ahead
      x, y = x + ahead * math.cos(yaw), y + ahead * math.sin(yaw)
    _stand(m, d, x, y, yaw, floor_z)
    color, nav = _cam(m, d, "color_eye"), _cam(m, d, "nav_eye")
    right = dict(color)
    right["pos"] = (np.asarray(color["pos"]) + BASELINE_M * np.asarray(color["right"])).tolist()
    # the head LIDAR's band as the robot lays it (its IMU level, standing)
    lidar = Lidar(m, site_name=FIRST.el("lidar"), robot_body=FIRST.root,
                  seed=zlib.crc32(name.encode()))
    scan = lidar.band(d, np.eye(3), hm.stand_height(), joints={"waist_yaw": 0.0})
    # the D435's own frame (its noise, shadow and range gate), and the
    # pose of its depth imager, to lay it in the world
    dc = DepthCamera(m, FIRST, mount="body", seed=zlib.crc32(name.encode()), reach=UNCULLED)
    frame = dc.frame(d, joints={"waist_yaw": 0.0})
    dcam = _cam(m, d, "depth_eye")
    # the walker's grid, off the world (training's own cast)
    ideal = ideal_scan(m, d, root)
    pelvis = np.array(d.xpos[root], dtype=float)
    # ...and the robot out of every camera's way for the truth
    _stand(m, d, AWAY_M, AWAY_M, 0.0)
    views = {"color": color, "right": right, "nav": nav}
    arrays = {}
    for v, cam in views.items():
      arrays[f"truth_{v}"] = _render_depth(renderer, m, d, cam).astype(np.float32)
      arrays[f"mj_{v}"] = _render_depth(renderer, m, d, cam, depth=False)
    np.savez_compressed(
      out / f"{name}.npz", **arrays,
      lidar_angles=scan.angles, lidar_ranges=scan.ranges,
      lidar_origin=np.asarray(scan.origin), d435_z=frame.z,
      d435_dirs=dc._dirs_cam, d435_axial=dc._axial,
      ideal_scan=ideal, scan_offsets=scan_offsets(), pelvis=pelvis)
    rows.append({"name": name, "case": case, "x": x, "y": y, "headingDeg": hdg,
                 "floorZ": floor_z, "dark": dark, "wallM": wall_d, "yaw": yaw,
                 "pelvis": pelvis.tolist(), "views": views, "d435": dcam})
    print(f"{name:20s} {case:11s} x={x:7.3f} y={y:7.2f} hdg={hdg:6.1f} "
          f"color z={color['pos'][2]:.3f} nav z={nav['pos'][2]:.3f}", flush=True)
  meta = {"width": WIDTH, "height": HEIGHT, "baselineM": BASELINE_M,
          "camAheadM": cam_ahead, "places": rows}
  (out / "poses.json").write_text(json.dumps(meta, indent=1))
  (root / "camera.json").write_text(json.dumps(camera_json(meta), indent=1))
  print(f"wrote {len(rows)} places to {out}, and {root / 'camera.json'}")


# ---- the three.js batch (#816): poses along the robot's own paths ----------

#: The waist's turn for each facing, deg: ahead, and 60 deg each way (both
#: ordinary cameras ride the waist, `waist_yaw`'s range +-1.05 rad).
FACINGS = {"ahead": 0.0, "left": 60.0, "right": -60.0}
#: The two ordinary cameras: the navigation camera (the Camera Module 3,
#: the one `look` sees through) and the D435's colour imager.
CAMERAS = {"nav": "nav_eye", "color": "color_eye"}
#: A flight's pose is kept where the robot has moved this far, m, or
#: turned this far, deg, since the last pose kept (stage 2's Luca flight:
#: 118 of its 150 rows).
KEEP_MOVED_M, KEEP_TURNED_DEG = 0.5, 20.0
#: Depth is kept as whole millimetres (uint16; 0 no surface, 65535 at or
#: past 65.5 m, MuJoCo's empty sky among them -- both read as no surface):
#: a hundredth of the bars' 10 cm, and a fifth of the bytes.
DEPTH_SCALE = 1000.0


def _wrap_deg(a: float) -> float:
  return (a + 180.0) % 360.0 - 180.0


def keep_poses(rows: list[dict], moved_m: float = KEEP_MOVED_M,
               turned_deg: float = KEEP_TURNED_DEG) -> list[dict]:
  """A flight's rows (`humanoid_drift_spike.py --out`, `true`: x, y and
  heading deg every 5 s) thinned to the poses where the robot has moved
  `moved_m` or turned `turned_deg` since the last one kept, the first
  always kept."""
  kept = []
  for r in rows:
    x, y, h = (float(v) for v in r["true"])
    if kept:
      k = kept[-1]
      if (math.hypot(x - k["x"], y - k["y"]) < moved_m
          and abs(_wrap_deg(h - k["headingDeg"])) < turned_deg):
        continue
    kept.append({"t": float(r["t"]), "phase": r.get("phase"), "zone": r.get("zone"),
                 "x": x, "y": y, "headingDeg": h})
  return kept


def to_mm(depth: np.ndarray) -> np.ndarray:
  """Axial metres (0 or NaN or inf: no surface) to whole millimetres."""
  z = np.nan_to_num(np.asarray(depth, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
  z = np.clip(np.rint(z * DEPTH_SCALE), 0, 65535)
  return z.astype(np.uint16)


def from_mm(mm: np.ndarray) -> np.ndarray:
  """Whole millimetres back to metres, NaN where there was no surface
  within 65.5 m."""
  mm = np.asarray(mm)
  z = mm.astype(float) / DEPTH_SCALE
  z[(mm == 0) | (mm == 65535)] = np.nan
  return z


#: The floor's height is read by a ray down from this high, m: over the
#: landing (0.9 m) and under a doorway's lintel.
FLOOR_RAY_Z = 1.5


def _floor_under(m, d, x: float, y: float) -> tuple[float, str]:
  """The height of whatever lies under (x, y), m, and its geom's name, by a
  ray straight down from `FLOOR_RAY_Z` over the world's geoms that a foot
  can stand on (the robot already away)."""
  import mujoco
  geomid = np.zeros(1, dtype=np.int32)
  start = np.array([x, y, FLOOR_RAY_Z])
  while True:
    dist = mujoco.mj_ray(m, d, start, np.array([0.0, 0.0, -1.0]),
                         np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), 1, -1, geomid)
    if dist < 0:
      return 0.0, ""
    g = int(geomid[0])
    z = float(start[2] - dist)
    if m.geom_contype[g] or m.geom_conaffinity[g]:
      return z, m.geom(g).name
    start = np.array([x, y, z - 1e-4])  # a geom nothing stands on: look on under it


#: A doorway is a gap this wide, m, between a wall's (or a fence's) slab and
#: the next slab it meets along its line: the house's are 1.0-1.5 m.
DOOR_GAP_M = (0.6, 2.0)


def doorways(m, d) -> list[dict]:
  """The world's doorways, off its wall and fence slabs (axis-aligned boxes):
  from each slab's end, the gap to the next slab along its line -- one in
  line, or the face of one across it -- where that is `DOOR_GAP_M` wide and
  nothing touches the end. Each: the axis the wall runs along (0 x, 1 y),
  its line (`c`, the other coordinate), the gap (`lo`..`hi` along it), and
  the slab's top, m."""
  import mujoco
  slabs = []
  for g in range(m.ngeom):
    name = m.body(m.geom_bodyid[g]).name
    if not name.startswith(("wall", "fence")) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
      continue
    pos = d.geom_xpos[g]
    ext = np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
    axis = 1 if ext[0] < ext[1] else 0
    slabs.append({"name": name, "axis": axis, "c": float(pos[1 - axis]), "t": float(ext[1 - axis]),
                  "lo": float(pos[axis] - ext[axis]), "hi": float(pos[axis] + ext[axis]),
                  "top": float(pos[2] + ext[2])})
  out = {}
  for a in slabs:
    for e, sign in ((a["hi"], 1.0), (a["lo"], -1.0)):
      best = None
      for b in slabs:
        if b is a:
          continue
        if b["axis"] == a["axis"] and abs(b["c"] - a["c"]) < 0.05:
          if b["lo"] - 0.02 <= e <= b["hi"] + 0.02:
            gap, other = 0.0, b["name"]               # touching: no doorway
          else:
            gap, other = ((b["lo"] if sign > 0 else b["hi"]) - e) * sign, b["name"]
        elif b["axis"] != a["axis"] and b["lo"] - 0.05 <= a["c"] <= b["hi"] + 0.05:
          gap, other = ((b["c"] - sign * b["t"]) - e) * sign, b["name"]
        else:
          continue
        if gap > -0.02 and (best is None or gap < best[0]):
          best = (gap, other)
      if best and DOOR_GAP_M[0] <= best[0] <= DOOR_GAP_M[1]:
        lo, hi = (e, e + best[0]) if sign > 0 else (e - best[0], e)
        key = (a["axis"], round(a["c"], 2), round(lo, 2), round(hi, 2))
        out.setdefault(key, {"axis": a["axis"], "c": a["c"], "lo": lo, "hi": hi, "top": a["top"],
                             "between": [a["name"], best[1]]})
  return sorted(out.values(), key=lambda r: (r["axis"], r["c"], r["lo"]))


def _turn_waist(m, d, deg: float) -> None:
  import mujoco
  d.qpos[m.jnt_qposadr[m.joint("waist_yaw").id]] = math.radians(deg)
  mujoco.mj_forward(m, d)


def _view_names() -> list[str]:
  return [f"{c}_{f}" for c in CAMERAS for f in FACINGS]


def path_camera_json(meta: dict) -> dict:
  """The pinholes of the batch's views, for the runners and the scorer: one
  entry a view name (`nav_ahead`, ...), each its camera's (`camera_json`'s
  form), and every picture `<pose>__<view>`."""
  p0 = meta["poses"][0]["views"]

  def pinhole(fovy: float) -> dict:
    f = (HEIGHT / 2) / math.tan(math.radians(fovy) / 2)
    return {"fx": f, "fy": f, "cx": (WIDTH - 1) / 2, "cy": (HEIGHT - 1) / 2, "fovyDeg": fovy,
            "fovxDeg": math.degrees(2 * math.atan((WIDTH / 2) / f))}
  out = {"width": WIDTH, "height": HEIGHT,
         "note": "pinhole, square pixels, no distortion; cx, cy in OpenCV pixel-centre convention; "
                 "depth outputs are AXIAL (z), metres"}
  for v in _view_names():
    out[v] = pinhole(p0[v]["fovy"])
  for c in CAMERAS:
    out[c] = pinhole(p0[f"{c}_ahead"]["fovy"])
  out["views"] = [f"{p['name']}__{v}" for p in meta["poses"] for v in _view_names()]
  return out


def path(root: pathlib.Path, flights: list[pathlib.Path], only: list[str] | None = None) -> None:
  """The batch's truth: each flight's kept poses (`keep_poses`), both
  ordinary cameras as mounted on a humanoid standing at each with its waist
  at each of `FACINGS`, MuJoCo's depth from each with the robot out of the
  way (whole mm), and the LIDAR's band at the pose (its waist ahead) as the
  reference -- into ROOT/truth/<pose>.npz and ROOT/truth/poses.json; every
  flight row's band at its true pose, on noise of its own, for the map
  (ROOT/truth/map_scans.npz); the eye's requests (ROOT/views.json) and the
  pinholes (ROOT/camera.json)."""
  import mujoco
  from pluggybot.humanoid import model as hm
  from pluggybot.perception.lidar import Lidar
  from pluggybot.robot import FIRST

  out = root / "truth"
  out.mkdir(parents=True, exist_ok=True)
  m, d = _world()
  renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
  mujoco.mj_forward(m, d)
  meta = {"width": WIDTH, "height": HEIGHT, "facings": FACINGS, "cameras": CAMERAS,
          "keep": {"movedM": KEEP_MOVED_M, "turnedDeg": KEEP_TURNED_DEG}, "depthScale": DEPTH_SCALE,
          "bodies": [m.body(i).name for i in range(m.nbody)], "doorways": doorways(m, d),
          "flights": [], "poses": []}
  # a scan's bearings are those it read or found free, a different count
  # each: kept end to end, `count` each row's
  map_rows = {"pose": [], "floor": [], "count": [], "angles": [], "ranges": [], "free_from": [],
              "origin": [], "flight": [], "t": []}

  def band_at(x, y, yaw, floor_z, seed):
    _stand(m, d, x, y, yaw, floor_z)
    lidar = Lidar(m, site_name=FIRST.el("lidar"), robot_body=FIRST.root, seed=seed)
    return lidar.band(d, np.eye(3), hm.stand_height(), joints={"waist_yaw": 0.0})

  for fpath in flights:
    run = json.loads(fpath.read_text())
    flight = fpath.stem
    kept = keep_poses(run["rows"])
    meta["flights"].append({"name": flight, "file": str(fpath), "seed": run.get("seed"),
                            "start": run.get("start"), "rows": len(run["rows"]), "kept": len(kept),
                            "walks": run.get("walks"), "docked": run.get("docked")})
    # every row's band at its true pose, for the map the matcher is scored on
    for r in run["rows"]:
      x, y, h = (float(v) for v in r["true"])
      _stand(m, d, AWAY_M, AWAY_M, 0.0)
      fz, _ = _floor_under(m, d, x, y)
      scan = band_at(x, y, math.radians(h), fz, zlib.crc32(f"map/{flight}/{r['t']}".encode()))
      map_rows["pose"].append([x, y, math.radians(h)])
      map_rows["floor"].append(fz)
      map_rows["count"].append(len(scan.angles))
      map_rows["angles"].append(np.asarray(scan.angles, dtype=float))
      map_rows["ranges"].append(np.asarray(scan.ranges, dtype=float))
      map_rows["free_from"].append(np.asarray(scan.free_from, dtype=float))
      map_rows["origin"].append(list(scan.origin))
      map_rows["flight"].append(flight)
      map_rows["t"].append(float(r["t"]))
    for k, p in enumerate(kept):
      name = f"{flight}_{k:03d}"
      if only and name not in only:
        continue
      x, y, hdg = p["x"], p["y"], p["headingDeg"]
      yaw = math.radians(hdg)
      _stand(m, d, AWAY_M, AWAY_M, 0.0)
      floor_z, floor_geom = _floor_under(m, d, x, y)
      views = {}
      for facing, deg in FACINGS.items():
        _stand(m, d, x, y, yaw, floor_z)
        _turn_waist(m, d, deg)
        for cam, site in CAMERAS.items():
          views[f"{cam}_{facing}"] = _cam(m, d, site)
      # the LIDAR's band, the waist ahead, as the robot lays it
      scan = band_at(x, y, yaw, floor_z, zlib.crc32(name.encode()))
      pelvis = np.array(d.xpos[m.body(hm.ROBOT_ROOT).id], dtype=float)
      # ...and the robot out of every camera's way for the truth
      _stand(m, d, AWAY_M, AWAY_M, 0.0)
      arrays = {}
      for v, cam in views.items():
        arrays[f"mj_{v}"] = to_mm(_render_depth(renderer, m, d, cam))
        arrays[f"seg_{v}"] = _render_seg(renderer, m, d, cam)
      np.savez_compressed(out / f"{name}.npz", **arrays, lidar_angles=scan.angles,
                          lidar_ranges=scan.ranges, lidar_origin=np.asarray(scan.origin),
                          lidar_free_from=scan.free_from, pelvis=pelvis)
      meta["poses"].append({"name": name, "flight": flight, "t": p["t"], "phase": p["phase"],
                            "zone": p["zone"], "x": x, "y": y, "headingDeg": hdg, "yaw": yaw,
                            "floorZ": floor_z, "floorGeom": floor_geom, "pelvis": pelvis.tolist(),
                            "views": views})
      print(f"{name} t={p['t']:6.1f} {str(p['zone']):12s} x={x:7.2f} y={y:7.2f} hdg={hdg:6.1f} "
            f"floor={floor_z:.3f} {floor_geom}", flush=True)
  (out / "poses.json").write_text(json.dumps(meta, indent=1))
  np.savez_compressed(out / "map_scans.npz", pose=np.array(map_rows["pose"]), floor=np.array(map_rows["floor"]),
                      count=np.array(map_rows["count"]), angles=np.concatenate(map_rows["angles"]),
                      ranges=np.concatenate(map_rows["ranges"]),
                      free_from=np.concatenate(map_rows["free_from"]), origin=np.array(map_rows["origin"]),
                      flight=np.array(map_rows["flight"]), t=np.array(map_rows["t"]))
  views_json = [{"name": f"{p['name']}__{v}", "camera": {k: cam[k] for k in ("pos", "forward", "up", "fovy",
                                                                              "width", "height")}}
                for p in meta["poses"] for v, cam in p["views"].items()]
  (root / "views.json").write_text(json.dumps(views_json))
  (root / "camera.json").write_text(json.dumps(path_camera_json(meta), indent=1))
  print(f"wrote {len(meta['poses'])} poses ({len(views_json)} views) and {len(map_rows['pose'])} map scans "
        f"to {out}")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--poses", metavar="ROOT", help="the places, the camera poses and the truth: ROOT/truth/, ROOT/camera.json")
  ap.add_argument("--only", help="comma-separated place names")
  ap.add_argument("--score", metavar="ROOT", help="score every model's depth in ROOT/pred")
  ap.add_argument("--path", metavar="ROOT",
                  help="the three.js batch's truth from --flights: ROOT/truth/, ROOT/views.json, ROOT/camera.json")
  ap.add_argument("--flights", help="comma-separated flight records (humanoid_drift_spike.py --out)")
  a = ap.parse_args()
  if a.path:
    path(pathlib.Path(a.path), [pathlib.Path(f) for f in a.flights.split(",")],
         a.only.split(",") if a.only else None)
  if a.poses:
    poses(pathlib.Path(a.poses), a.only.split(",") if a.only else None)
  if a.score:
    from depth_score import score  # noqa: E402 (the scorer beside this script)
    score(pathlib.Path(a.score))
  return 0


if __name__ == "__main__":
  sys.exit(main())
