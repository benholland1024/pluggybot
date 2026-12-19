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


def _render_depth(renderer, m, d, cam, depth=True):
  """MuJoCo's picture from a camera pose: its depth (axial, m) or colour.
  A free camera has no roll, as none of the robot's cameras standing has."""
  import mujoco
  fwd = np.asarray(cam["forward"])
  free = mujoco.MjvCamera()
  free.type = mujoco.mjtCamera.mjCAMERA_FREE
  free.lookat[:] = np.asarray(cam["pos"]) + fwd
  free.distance = 1.0
  free.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
  free.elevation = math.degrees(math.asin(max(-1.0, min(1.0, fwd[2]))))
  m.vis.global_.fovy = cam["fovy"]
  if depth:
    renderer.enable_depth_rendering()
  else:
    renderer.disable_depth_rendering()
  renderer.update_scene(d, camera=free)
  return renderer.render().copy()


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


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--poses", metavar="ROOT", help="the places, the camera poses and the truth: ROOT/truth/, ROOT/camera.json")
  ap.add_argument("--only", help="comma-separated place names")
  ap.add_argument("--score", metavar="ROOT", help="score every model's depth in ROOT/pred")
  a = ap.parse_args()
  if a.poses:
    poses(pathlib.Path(a.poses), a.only.split(",") if a.only else None)
  if a.score:
    from depth_score import score  # noqa: E402 (the scorer beside this script)
    score(pathlib.Path(a.score))
  return 0


if __name__ == "__main__":
  sys.exit(main())
