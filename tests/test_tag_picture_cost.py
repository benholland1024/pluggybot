"""A tag camera's picture for less time, byte for byte the picture it was
(SimNotes, "A tag camera draws only what stands in its picture"): what stands
outside it is not drawn, and its gray is made a few rows at a time. Each
against the picture of the whole world and the whole picture's arithmetic, on
the drawing backend the suite runs on."""

import mujoco
import numpy as np
import pytest

from pluggybot.humanoid.world import home_spec
from pluggybot.perception import tags
from pluggybot.robot import FIRST, SECOND
from test_cull import PLACES, _past, _place  # noqa: I001 -- tests/ is on sys.path


def _whole(eye, data) -> np.ndarray:
  """The picture as it was drawn: every geom of the world given to MuJoCo."""
  eye.renderer.update_scene(data, camera=eye.camera_name)
  return eye.renderer.render()


def test_a_picture_in_the_house_is_the_whole_worlds_byte_for_byte():
  """Both cameras of a robot, all over the house, the other robot in front of
  it or beside it, its own arms up in the picture; and the model's groups, by
  which a geom is left out, stand as they stood."""
  model = home_spec(second_at=(2.5, 0.5)).compile()
  data, groups = mujoco.MjData(model), model.geom_group.copy()
  eyes = [tags.TagDetector(model, FIRST.el(camera)) for camera in ("nav_eye", "color_eye")]
  rng, unseen = np.random.default_rng(109), []
  try:
    for i, (x, y, yaw) in enumerate(PLACES[::2]):
      _place(model, data, FIRST, x, y, yaw)
      off = yaw + rng.uniform(-0.6, 0.6)
      _place(model, data, SECOND, x + 1.5 * np.cos(off), y + 1.5 * np.sin(off), off + 2.0)
      if i % 2:
        for side in ("left", "right"):
          data.qpos[model.joint(FIRST.el(f"{side}_shoulder_pitch")).qposadr[0]] = -1.2
      mujoco.mj_kinematics(model, data)
      mujoco.mj_camlight(model, data)
      for eye in eyes:
        was, drawn = _whole(eye, data), eye.renderer.scene.ngeom
        assert np.array_equal(eye.frame(data), was), (i, eye.camera_name)
        assert np.ptp(was) > 50, "a picture of nothing"
        unseen.append(len(eye.unseen(data)))
        assert eye.renderer.scene.ngeom < drawn
        assert np.array_equal(model.geom_group, groups)
    assert np.mean(unseen) > 0.6 * model.ngeom, unseen
  finally:
    for eye in eyes:
      eye.close()


#: The shapes, a size each, m; each plain and see-through.
SHAPES = {"box": "0.10 0.14 0.05", "sphere": "0.10", "capsule": "0.04 0.14", "cylinder": "0.05 0.14",
          "ellipsoid": "0.05 0.10 0.16"}


@pytest.fixture
def shapes():
  """An eye 1 m up looking along +x, shapes of every kind to move about it,
  and three boxes of the world's: `aside`, out of the picture, a mirror; then
  `plain`, and `mirror`, its front in `plain`'s plane and half over it."""
  bodies = "".join(
    f'<body name="{k}{i}" mocap="true"><geom name="{k}{i}" type="{k}" size="{v}" '
    f'rgba="{0.2 + 0.15 * n} {0.9 - 0.15 * n} {0.3 + 0.5 * i} {1 - 0.6 * i}"/></body>'
    for n, (k, v) in enumerate(SHAPES.items()) for i in (0, 1))
  spec = mujoco.MjSpec.from_string(f'''<mujoco>
    <visual><global offwidth="320" offheight="180"/></visual>
    <asset><material name="mirror" rgba="0.2 0.3 0.9 1" reflectance="0.5"/></asset>
    <worldbody><light pos="0 -1 3"/><light pos="1 2 2" dir="1 -1 -1"/>
      <camera name="eye" pos="0 0 1" xyaxes="0 -1 0 0 0 1" fovy="41"/>
      <geom name="aside" type="box" size="0.1 0.1 0.1" pos="-2 0 1" material="mirror"/>
      <geom name="plain" type="box" size="0.1 0.2 0.2" pos="3 0.1 1" rgba="0.9 0.5 0.1 1"/>
      <geom name="mirror" type="box" size="0.1 0.2 0.2" pos="3 -0.1 1" material="mirror"/>
      {bodies}</worldbody></mujoco>''')
  mesh = spec.add_mesh(name="wedge")
  mesh.uservert = [v for end in ((0.1, 0.0), (0.0, 0.3)) for x in (-end[0], end[0]) for y in (-0.1, 0.1)
                   for v in (x, y, end[1])]
  wedge = spec.worldbody.add_body(name="wedge0", mocap=True)
  wedge.add_geom(name="wedge0", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="wedge", rgba=[0.7, 0.2, 0.7, 1])
  model = spec.compile()
  data = mujoco.MjData(model)
  data.mocap_pos[:] = [-3.0, 0.0, 1.0]                # behind the eye
  mujoco.mj_forward(model, data)
  eye = tags.TagDetector(model, "eye", width=320, height=180)
  yield model, data, eye
  eye.close()


def _see_through(eye) -> list[int]:
  """The see-through geoms in the order the last picture drew them."""
  scene = eye.renderer.scene
  n = sum(bool(scene.geoms[i].transparent) for i in range(scene.ngeom))
  return [int(scene.geoms[i].objid) for i in scene.geomorder[:n]]


def test_shapes_about_a_pictures_edges_are_drawn_as_they_were(shapes):
  """Every kind moved, turned and resized about the four sides, half in, a
  hair in or out: the same picture, and each left out somewhere and seen
  somewhere. ⚠ See-through ones by the order they are drawn in alone: with
  one in the picture the GTX's EGL draws one scene twice and a few pixels
  come out a count or two apart, whatever is left out."""
  model, data, eye = shapes
  rng = np.random.default_rng(109)
  turn = data.cam_xmat[eye._cam].reshape(3, 3)
  sides, at = eye._sides_cam @ turn.T, data.cam_xpos[eye._cam].copy()
  names = [model.body(int(b)).name for b in np.flatnonzero(model.body_mocapid >= 0)]
  geoms = np.array([model.geom(n).id for n in names])
  sizes, rgba = model.geom_size[geoms].copy(), model.geom_rgba.copy()
  out, seen, sorted_n = np.zeros(len(names), int), np.zeros(len(names), int), 0
  for _ in range(60):
    for k, (name, g) in enumerate(zip(names, geoms)):
      n = sides[rng.integers(4)]
      way = np.array([1.0, *rng.uniform((-0.66, -0.37), (0.66, 0.37))])      # somewhere in the picture...
      way -= (way @ n) * n                                                   # ...laid in that side
      if name != "wedge0":
        model.geom_size[g] = sizes[k] * rng.uniform(0.3, 1.0)
      data.mocap_pos[model.body(name).mocapid[0]] = (
        at + rng.uniform(0.6, 2.5) * way / np.linalg.norm(way) + rng.uniform(-0.25, 0.05) * n)
      quat = rng.normal(size=4)
      data.mocap_quat[model.body(name).mocapid[0]] = quat / np.linalg.norm(quat)
    mujoco.mj_kinematics(model, data)
    left = eye.unseen(data)
    _whole(eye, data)
    order = [g for g in _see_through(eye) if g not in left]
    eye.frame(data)
    assert _see_through(eye) == order
    sorted_n += len(order) > 2
    model.geom_rgba[:, 3] = 1.0
    was = _whole(eye, data)
    assert np.array_equal(eye.frame(data), was)
    model.geom_rgba[:] = rgba
    left = np.isin(geoms, left)
    out, seen = out + left, seen + ~left
  assert min(out) >= 8 and min(seen) >= 8 and sorted_n >= 10, (out, seen, sorted_n)


def test_a_shape_past_any_one_side_is_not_drawn(shapes):
  """The saving, which no picture shows: with a side's plane lost or turned
  round every picture is still right."""
  model, data, eye = shapes
  turn, scene = data.cam_xmat[eye._cam].reshape(3, 3), eye.renderer.scene
  plain, box = model.geom("plain").id, model.geom("box0").id
  y = np.tan(np.radians(model.cam_fovy[eye._cam]) / 2)
  x = y * eye.width / eye.height
  for side, edge in (("left", (-x, 0, -1)), ("right", (x, 0, -1)), ("top", (0, y, -1)), ("bottom", (0, -y, -1))):
    data.mocap_pos[model.body("box0").mocapid[0]] = data.cam_xpos[eye._cam] + turn @ _past(np.array(edge))
    mujoco.mj_kinematics(model, data)
    eye.frame(data)
    drawn = {int(scene.geoms[i].objid) for i in range(scene.ngeom)}
    assert plain in drawn and box not in drawn, f"drawn, though it stands past the {side}"


def test_a_reflective_shape_is_drawn_wherever_it_stands(shapes):
  """MuJoCo takes the first reflective plane or box it is given for its one
  mirror and draws that before the rest: with `aside` left out, `mirror` was
  it, and what stands in one plane with it came out over it."""
  model, data, eye = shapes
  aside = model.geom("aside").id
  was = _whole(eye, data)
  assert aside in eye._cull.outside(data, data.cam_xpos[eye._cam], eye._sides_cam
                                    @ data.cam_xmat[eye._cam].reshape(3, 3).T)
  assert np.array_equal(eye.frame(data), was)
  model.geom_group[aside] = 3
  assert not np.array_equal(_whole(eye, data), was), "the premise: it matters that it is drawn"


def test_a_draw_that_fails_leaves_every_shape_in_its_group(shapes, monkeypatch):
  model, data, eye = shapes
  groups = model.geom_group.copy()

  def fails(*args, **kwargs):
    assert not np.array_equal(model.geom_group, groups), "nothing was left out"
    raise RuntimeError("no picture")
  monkeypatch.setattr(eye.renderer, "update_scene", fails)
  with pytest.raises(RuntimeError, match="no picture"):
    eye.frame(data)
  assert np.array_equal(model.geom_group, groups)


def test_a_pictures_gray_is_the_whole_pictures_arithmetic():
  """Each pixel's count, for every gray there is and 200,000 colours, whatever
  rows are left over and however the picture lies in memory."""
  rng = np.random.default_rng(109)
  even = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(1, 256, 3)
  for rgb in (even, rng.integers(0, 256, (500, 400, 3), dtype=np.uint8),
              rng.integers(0, 256, (37, 50, 3), dtype=np.uint8)[::-1]):
    was = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)
    gray = tags.gray_of(rgb)
    assert gray.dtype == np.uint8 and gray.flags.c_contiguous and np.array_equal(gray, was)
  assert not np.array_equal(tags.gray_of(even)[0], np.arange(256)), "the premise: a count a rounding short"
