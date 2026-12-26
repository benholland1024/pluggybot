"""The camera head (#837, PROVISIONAL): a body built with two colour cameras
where the LIDAR was (`model.HumanoidSpec.head`), beside the LIDAR head, which
stays the body to the byte. On bare models: no house is compiled."""
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import parts as hp
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import SelfModel
from pluggybot.perception import eye_frames
from pluggybot.robot import FIRST

MODEL = Path(__file__).resolve().parents[1] / "models/humanoid.xml"
CAMERAS = hm.spec_for("cameras")


def _compiled(spec):
  m = mujoco.MjModel.from_xml_string(hm.body_xml(spec))
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  mujoco.mj_forward(m, d)
  return m, d


@pytest.fixture(scope="module")
def heads():
  return {h: _compiled(hm.spec_for(h)) for h in hm.HEADS}


def _named(m, kind) -> set[str]:
  n = {mujoco.mjtObj.mjOBJ_BODY: m.nbody, mujoco.mjtObj.mjOBJ_GEOM: m.ngeom,
       mujoco.mjtObj.mjOBJ_SITE: m.nsite, mujoco.mjtObj.mjOBJ_CAMERA: m.ncam}[kind]
  return {mujoco.mj_id2name(m, kind, i) for i in range(n)}


def test_the_body_is_the_lidar_heads_to_the_byte():
  assert hm.CHOSEN.head == "lidar" and hm.spec_for("lidar") is hm.CHOSEN
  assert MODEL.read_text().endswith(hm.body_xml(hm.CHOSEN))
  with pytest.raises(ValueError):
    hm.spec_for("dome")


def test_the_camera_head_has_no_lidar_and_its_pair_where_the_part_puts_it(heads):
  m, d = heads["cameras"]
  lm, ld = heads["lidar"]
  assert (hm.head_of(m), hm.head_of(lm)) == ("cameras", "lidar")
  assert "lidar" not in _named(m, mujoco.mjtObj.mjOBJ_SITE)
  assert not {"lidar_mount", "nav_cam_body"} & _named(m, mujoco.mjtObj.mjOBJ_BODY)
  assert {"nav_eye", "eye_right", "depth_eye", "color_eye"} <= _named(m, mujoco.mjtObj.mjOBJ_CAMERA)
  root = m.body(hm.ROBOT_ROOT).id
  R0, o0 = d.xmat[root].reshape(3, 3), d.xpos[root]
  left, right = (R0.T @ (d.cam_xpos[m.camera(c).id] - o0) for c in ("nav_eye", "eye_right"))
  # the left camera is the navigation camera, 70 mm from the right
  assert left[1] - right[1] == pytest.approx(hm.EYES_APART) and left[1] > 0
  # 1.41 m up standing, pitched 17 deg down, the 3.6 mm lens's 55 deg tall
  feet = min(d.geom_xpos[m.geom(f"{s}_sole").id][2] for s in hm.SIDES)
  assert d.cam_xpos[m.camera("nav_eye").id][2] - feet == pytest.approx(1.41, abs=0.01)
  ahead = -d.cam_xmat[m.camera("nav_eye").id].reshape(3, 3)[:, 2]
  assert math.degrees(math.asin(-ahead[2])) == pytest.approx(CAMERAS.eyes_pitch_deg, abs=0.5)
  assert m.cam_fovy[m.camera("nav_eye").id] == pytest.approx(55.07, abs=0.01)

  def top(mm, dd, geom):                    # an upright cylinder's top
    g = mm.geom(geom).id
    return dd.geom_xpos[g][2] + mm.geom_size[g][1]
  # ...under a crown to the LIDAR head's top, its cap's
  assert top(m, d, "head_crown") == pytest.approx(top(lm, ld, "head_cap"), abs=1e-6)


def test_the_camera_heads_mass_is_its_parts(heads):
  kg = {h: float(mm.body_subtreemass[mm.body(hm.ROBOT_ROOT).id]) for h, (mm, _) in heads.items()}
  lid, cam = hm.structure(hm.CHOSEN), hm.structure(CAMERAS)
  gone = sum(lid[n][0].kg * lid[n][1] for n in hm.CAMERA_HEAD_LESS) + hp.LIDAR.kg + hp.CAMERA_KG \
    + hp.ELECTRONICS["meanwell_ddr_30l_12 (the LIDAR's)"]
  come = sum(cam[n][0].kg * cam[n][1] for n in ("head_crown", "eyes_visor")) + 2 * hp.CAMERA_HEAD["eye_kg"]
  # (each mass is written to 6 figures)
  assert kg["lidar"] - kg["cameras"] == pytest.approx(gone - come, abs=1e-5)
  assert set(lid) - set(cam) == set(hm.CAMERA_HEAD_LESS)


def test_the_camera_heads_draw_leaves_the_lidar_out_and_adds_the_pair():
  assert hp.electronics_w() == sum(hp.ELECTRONICS_W.values())
  assert hp.electronics_kg() == hp.ELECTRONICS_KG
  assert hp.electronics_w("cameras") == pytest.approx(
    sum(hp.ELECTRONICS_W.values()) - hp.ELECTRONICS_W["lidar"] + hp.CAMERA_HEAD["eyes_w"])
  assert hp.electronics_kg("cameras") == pytest.approx(
    hp.ELECTRONICS_KG - hp.ELECTRONICS["meanwell_ddr_30l_12 (the LIDAR's)"])


def test_a_head_with_no_lidar_flies_on_its_cameras_with_no_judge(heads):
  m, d = _compiled(CAMERAS)
  for kw in ({}, {"sensors": "lidar"}, {"sensors": "cameras", "judge": True},
             {"sensors": "cameras", "net": True}):
    with pytest.raises(ValueError, match="no LIDAR"):
      body_for(m, d, **kw)
  body = body_for(m, d, sensors="cameras")
  assert body.mission.head_kind == "cameras"
  # ...its pack draws what its parts do, and its tag look reads the whole picture
  assert body.mission.reach.head_kind == "cameras"
  assert body.pack(1.0, 1.0).draw_w == pytest.approx(hp.electronics_w("cameras"))
  tags = body.mission._place_detector()
  assert (tags.width, tags.height) == (1456, 1088) <= (m.vis.global_.offwidth, m.vis.global_.offheight)
  body.close()


def test_an_arm_is_kept_off_the_head_it_wears(heads):
  m, _ = heads["cameras"]
  name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)  # noqa: E731
  pairs = {frozenset((name(a), name(b))) for a, b in zip(m.pair_geom1, m.pair_geom2)}
  for s in hm.SIDES:
    for g in hm.ARM_GEOMS:
      assert {frozenset((f"{s}_{g}", h)) for h in hm.CAMERA_HEAD_GEOMS} <= pairs
  sm = SelfModel(CAMERAS)
  assert sm.upper == ("torso",) + hm.CAMERA_HEAD_GEOMS
  assert rc.own_model("cameras").spec.head == "cameras" and rc.own_model("lidar").spec.head == "lidar"
  hanging = np.zeros(len(hm.ARM))
  assert rc.in_trunk("left", hanging, head="cameras") is None


def test_a_refused_way_names_the_part_of_the_head_it_wears(monkeypatch):
  """A way out refused for the robot's own trunk names the trunk's part off
  the worn head's model (`_own_kept`'s `own`): under the camera head the
  forearm nearest the torso says the torso, though the LIDAR head's parts
  put one of its head's there."""
  own = rc.own_model("cameras")
  n = len(own.upper)
  i = hm.ARM_GEOMS.index("forearm") * n            # (forearm, torso), as `own_rooms` lays them
  assert rc.UPPER_GEOMS[i % len(rc.UPPER_GEOMS)] != "torso", "the premise: the LIDAR head names another"
  good = np.full(len(hm.ARM_GEOMS) * n, 0.2)
  bad = good.copy()
  bad[i] = -0.01
  q0, q1 = np.zeros(len(hm.ARM)), np.ones(len(hm.ARM))
  # ...the arm clear where it is, its pre-grasp itself in the trunk
  monkeypatch.setattr(rc, "own_rooms", lambda sm, side, q, ways: good if q is q0 and not len(ways) else bad)
  r = object.__new__(rc.Reach)
  r.head_kind, r.own = "cameras", {s: None for s in hm.SIDES}
  assert r._own_kept(None, "left", q0, q1, [q1], True)[0] is None   # ...refused
  assert r.own["left"] == {"part": "torso", "m": -0.01}


def test_a_pair_of_camera_heads_flies_on_their_cameras():
  """`build_pair(head=)`: both robots wear the head and, named no senses,
  fly on their cameras (a head with no LIDAR refuses the LIDAR's)."""
  from pluggybot.pair import build_pair
  lives = build_pair(head="cameras")
  assert [(life.body.mission.head_kind, life.body.mission.sensors) for life in lives] == [("cameras", "cameras")] * 2
  for life in lives:
    life.body.close()


def test_the_camera_heads_pair_is_its_models_cameras(heads):
  m, d = heads["cameras"]
  ex = eye_frames.FrameExchange(m, d, "http://unused", "humanoid", "bench",
                                pair=dict(eye_frames.PAIR, width=4, height=3))
  ex.join(FIRST)
  L, R = ex.cameras()
  assert L["pos"] == pytest.approx(d.cam_xpos[m.camera("nav_eye").id].tolist())
  assert R["pos"] == pytest.approx(d.cam_xpos[m.camera("eye_right").id].tolist())
  assert L["fovy"] == pytest.approx(float(m.cam_fovy[m.camera("nav_eye").id]))
  assert L["hide"] == ["eyes_body"] and (L["width"], L["height"]) == (4, 3)
  assert L["forward"][2] == pytest.approx(-math.sin(math.radians(CAMERAS.eyes_pitch_deg)), abs=1e-3)
  with pytest.raises(ValueError, match="lens"):
    eye_frames.exchange_for(m, d, eye_frames.EyeSpec("http://unused", "humanoid", fovy_deg=60.0))


def test_the_camera_heads_scene_is_a_world_named_its_own(tmp_path):
  """`telemetry.scene --head cameras`: the house with the robot wearing the
  camera head, named after it -- the eye draws it, never the LIDAR head's
  world by its name -- and the LIDAR head's name is the world's own."""
  import json
  from pluggybot.telemetry import scene as sc
  assert sc.head_model_name("home_humanoid") == "home_humanoid"
  out = tmp_path / "scene.json"
  sc.main(["--world", "home_humanoid", "--head", "cameras", "-o", str(out), "--textures", str(tmp_path / "tex")])
  s = json.loads(out.read_text())
  names = {g["name"] for b in s["bodies"] for g in b["geoms"]}
  assert s["model"] == "home_humanoid_cameras"
  assert {"head_crown", "eyes_visor"} <= names and not {"head_dome", "head_cap", "lidar"} & names

