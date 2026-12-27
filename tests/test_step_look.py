"""With no LIDAR a step and a bow look first with the D435 (#837, lane B):
what stands at the head's height is what the camera saw there, and a step's
walk goes only over a way a frame taken where it stands saw. Each rule pinned
as cheaply as it fails for the right reason: the served house compiled and
counted, made-up pictures, a direct call, a body on a bare floor with one wall
where the claim is about a step. docs/SimNotes.md, "The switch", has the
table; `humanoid/body.py`'s `STEP_SEEN_HALF_M` the rule."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import STEP_FACE_RAD, STEP_OWN_M, STEP_WALL_M, _Room, unseen_along
from pluggybot.humanoid.mission import KNEE_Z, LOW_MIN_Z
from pluggybot.perception.depth import MAX_Z, MIN_Z, NOISE_K, DepthPicture
from pluggybot.perception.lidar import OVER_Z, robot_geoms
from pluggybot.procedure.steps import BOW_UNSEEN, STEP_KEPT_OFF, _bow_said
from pluggybot.telemetry.protocol import ROBOT_ROOT

#: A wall across the way, its face 1.45 m ahead of the start.
WALL = '<geom name="wall" type="box" pos="1.5 0 0.6" size="0.05 1.5 0.6"/>'
#: The D435 as the standing robot carries it, in its level frame (measured,
#: `HumanoidMission._camera_look`): 8 cm ahead of the pelvis, 1.26 m up,
#: 40 deg down, 120 x 70 at 63 px.
EYE, PITCH, FOCAL, SIZE = np.array([0.082, 0.0, 1.257]), math.radians(40.0), 63.14, (70, 120)


def _body(scenery: str = WALL, **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="switch", sensors="cameras", **kw)


def _turn(pitch: float = PITCH) -> np.ndarray:
  """The camera's axes in the level frame (MuJoCo's: x right, y up, looking
  along -z), facing ahead and `pitch` down."""
  z = np.array([-math.cos(pitch), 0.0, math.sin(pitch)])
  x = np.array([0.0, -1.0, 0.0])
  return np.column_stack([x, np.cross(z, x), z])


def _picture(wall_x: float | None = None, drop=None) -> DepthPicture:
  """A made-up D435 picture over a bare floor -- and a wall across the way
  `wall_x` m ahead of the pelvis, where given: each pixel the axial depth of
  what its ray meets first, NaN out of the part's range or where `drop` (a
  mask over the picture) says no reading came back."""
  rows, cols = SIZE
  turn = _turn()
  v, u = np.meshgrid(np.arange(rows) - rows / 2 + 0.5, np.arange(cols) - cols / 2 + 0.5,
                     indexing="ij")
  d = np.stack([u / FOCAL, -v / FOCAL, -np.ones_like(u)], axis=-1) @ turn.T
  with np.errstate(divide="ignore", invalid="ignore"):
    t = np.where(d[..., 2] < 0.0, EYE[2] / -d[..., 2], np.inf)
    if wall_x is not None:
      tw = np.where(d[..., 0] > 0.0, (wall_x - EYE[0]) / d[..., 0], np.inf)
      t = np.minimum(t, tw)
  z = np.where((t >= MIN_Z) & (t <= MAX_Z), t, np.nan)
  if drop is not None:
    z = np.where(drop, np.nan, z)
  pts = EYE + d[~np.isnan(z)] * z[~np.isnan(z)][:, None]
  return DepthPicture(z=z, points=pts, eye=EYE, turn=turn, focal=FOCAL, near=MIN_Z, reach=MAX_Z,
                      noise_k=NOISE_K)


def _way(deg: float) -> tuple[float, float]:
  return math.cos(math.radians(deg)), math.sin(math.radians(deg))


def test_what_stands_at_head_height_above_every_camera_stands_over_what_they_see():
  """THE HOUSE'S WORD THE STEP STANDS ON (`STEP_SEEN_HALF_M`): of everything
  fixed in the served house that reaches the head's height, only what lies
  over a footprint the D435 sees in a band a step keeps off (its knees' or its
  head's) may stand wholly above the camera -- today the four shelves' top
  boards, flush over their lowest. An overhang between the camera and the
  head's top with nothing under it is seen by no camera of today's build: a
  world change that hangs one must trip this, never a head."""
  from pluggybot.humanoid.world import home_spec
  m = home_spec(second_at=(2.5, 0.5)).compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  robots = robot_geoms(m, "pluggybot") | robot_geoms(m, "r2_pluggybot")
  cam_z = float(d.cam_xpos[m.camera("depth_eye").id][2])
  box = {}
  for g in range(m.ngeom):
    rot = d.geom_xmat[g].reshape(3, 3)
    c = d.geom_xpos[g] + rot @ m.geom_aabb[g, :3]
    h = np.abs(rot) @ m.geom_aabb[g, 3:]
    box[g] = (c - h, c + h)
  head_top = max(float(box[g][1][2]) for g in robot_geoms(m, "pluggybot"))
  assert 1.24 < cam_z < 1.28 and 1.45 < head_top < 1.50
  fixed = {g: b for g, b in box.items() if g not in robots
           and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and m.body_weldid[m.geom_bodyid[g]] == 0}

  def name(g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)

  def under(g):
    lo, hi = fixed[g]
    for o, (lo2, hi2) in fixed.items():
      in_band = (lo2[2] <= KNEE_Z and hi2[2] >= LOW_MIN_Z) or (lo2[2] <= cam_z and hi2[2] >= OVER_Z)
      if o != g and in_band and (lo2[:2] - 0.02 <= lo[:2]).all() and (hi2[:2] + 0.02 >= hi[:2]).all():
        return o
    return None
  above = [g for g, (lo, hi) in fixed.items() if hi[2] >= OVER_Z and cam_z < lo[2] < head_top]
  assert sorted(name(g) for g in above) == ["kitchen_shelf_board_3", "loading_rack_board_3",
                                            "shop_gondola_board_3", "shop_shelf_board_3"]
  assert [name(g) for g in above if under(g) is None] == []


def test_a_way_is_seen_only_where_a_ray_met_it_or_passed_it():
  """SEEN EMPTY IS NOT UNSEEN (`unseen_along`): over a bare floor the camera's
  rays pass every cell of a way straight ahead to meet the floor beyond, so
  it is seen; the same picture never saw a way to the side (outside its 87
  deg), nor one behind; a picture whose pixels read nothing saw nothing, and
  one whose upper rows read nothing (an open room past the part's 3 m) still
  sees a way ahead by its floor -- a foot seen is a wall seen."""
  origin, reach = (0.0, 0.0), 0.4 + 0.05 + STEP_WALL_M
  floor = _picture()
  assert unseen_along(floor, origin, *_way(0.0), reach) is None
  assert unseen_along(floor, origin, *_way(10.0), reach) is None
  for deg in (90.0, -90.0, 180.0):
    assert unseen_along(floor, origin, *_way(deg), reach) == pytest.approx(STEP_OWN_M, abs=0.03)
  blind = _picture(drop=np.ones(SIZE, dtype=bool))
  assert unseen_along(blind, origin, *_way(0.0), reach) is not None
  # ...no reading in the upper rows: what is far is out of the part's range
  upper = np.zeros(SIZE, dtype=bool)
  upper[:SIZE[0] // 3] = True
  assert np.isnan(floor.z[:SIZE[0] // 3]).mean() < 1.0
  assert unseen_along(_picture(drop=upper), origin, *_way(0.0), reach) is None
  # ...and the rows that pass the way's cells dark, the rest of the floor read:
  # a way only seen where the picture saw it
  lower = np.zeros(SIZE, dtype=bool)
  lower[SIZE[0] // 3:] = True
  assert unseen_along(_picture(drop=lower), origin, *_way(0.0), reach) is not None


def test_a_way_ends_at_what_the_step_keeps_off():
  """Behind a wall across the way nothing is seen, and nothing need be: the
  step's walk stops short of the wall it saw (`_Room`), so a way out past it
  is seen up to it -- and a way the wall's picture does not reach, no nearer
  than it was asked, is not."""
  origin = (0.0, 0.0)
  walled = _picture(wall_x=0.9)
  assert unseen_along(walled, origin, *_way(0.0), 1.6) is None
  assert unseen_along(walled, origin, *_way(90.0), 0.6) is not None


def test_with_no_lidar_the_heads_height_is_what_its_d435_remembers():
  """What a step keeps `STEP_WALL_M` off and a bow is judged against, with no
  LIDAR: its arms' memory's voxels at `OVER_Z` and up, laid from its head --
  never what it saw lower, which its knees' rule keeps (`_camera_over`)."""
  b = _body(scenery="")
  mi = b.mission
  pts = np.array([[0.6, 0.0, 1.10], [0.6, 0.2, 0.90], [0.5, -0.1, 1.20], [0.7, 0.0, 0.30]])
  mi.swing.forget()
  mi.swing.fold(pts, float(b._d.time), mi.pose, mi.odo.corrected)
  mi._camera_over(1.5)
  t, a, r, origin = mi.over_returns
  assert t == 1.5 and len(a) == 2 and origin == pytest.approx(mi.head_origin())
  laid = np.stack([origin[0] + np.cos(a) * r, origin[1] + np.sin(a) * r], axis=1)
  assert sorted(map(tuple, np.round(laid, 2))) == [(0.5, -0.1), (0.6, 0.0)]


@pytest.fixture(scope="module")
def walled():
  return _body()


def test_a_step_with_no_lidar_looks_first_goes_where_it_saw_and_keeps_off_the_wall(walled):
  """A step ahead looks where it stands and goes; one into the wall stops
  short of what its D435 saw at its head's height, said as the camera's;
  one sideways or back, past what its camera faces, is refused before it
  turns or its legs move, `unseen` said -- where its memory holds none of
  that floor (`seen_before`, `tests/test_step_floor.py`)."""
  b = walled
  b.start_at(0.0, 0.0, 0.0)
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "stepped" and b.mission.look_picture is not None
  assert b.mission.look_t >= float(b._d.time) - rep["seconds"]
  b.mission.seen_floor.forget()
  # ...and one 15 deg off, past `STEP_VIEW_RAD`: inside the camera's 43.5 deg,
  # but its near edge no look sees, so it moved before it was refused
  for way in ((0.0, 0.2), (-0.1, 0.0), (0.3, 0.3 * math.tan(math.radians(15.0)))):
    t0, q0 = float(b._d.time), b._d.qpos.copy()
    rep = b.run(b.step_routine(*way, 0.0))
    assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"}
    assert float(b._d.time) == t0 and np.array_equal(b._d.qpos, q0)
  assert STEP_KEPT_OFF["unseen"].format(**rep["keptOff"]).startswith("your step did not go")
  b.start_at(0.6, 0.0, 0.0)
  b.run(b.hold_routine(0.5))
  rep = b.run(b.step_routine(0.8, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "head"
  assert 1.45 - b.true_pose()[0] > 0.2
  assert STEP_KEPT_OFF["head"].format(**rep["keptOff"]).startswith("your step stopped short")


def _lean(b, deg: float) -> tuple:
  """Its pelvis leant back `deg` about its own level axis where it stands,
  truly and as its IMU reads it, no physics step between -- how the walking
  policy held at zero command stands, 2.2-3.5 deg back (C87). Returns what
  to put back (`_unlean`)."""
  m, d, att = b._m, b._d, b.mission.stand.trunk.attitude
  adr = m.jnt_qposadr[m.joint(f"{ROBOT_ROOT}_root").id]
  was = d.qpos[adr + 3:adr + 7].copy(), att.q
  w, x, y, z = was[0]
  yaw, back = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), -math.radians(deg)
  q = np.zeros(4)
  mujoco.mju_mulQuat(q, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]),
                     np.array([math.cos(back / 2), 0.0, math.sin(back / 2), 0.0]))
  d.qpos[adr + 3:adr + 7] = q
  mujoco.mj_forward(m, d)
  att.q = tuple(float(v) for v in q)
  return was


def _unlean(b, was: tuple) -> None:
  m, d = b._m, b._d
  adr = m.jnt_qposadr[m.joint(f"{ROBOT_ROOT}_root").id]
  d.qpos[adr + 3:adr + 7] = was[0]
  mujoco.mj_forward(m, d)
  b.mission.stand.trunk.attitude.q = was[1]


def _forget(mi) -> None:
  mi.knee.forget()
  mi.swing.forget()
  mi.seen_floor.forget()


def _held(mi) -> tuple[int, int, int]:
  return len(mi.knee.pts), len(mi.swing.pts), len(mi.seen_floor.keys)


def test_a_look_on_the_walker_leaning_back_is_kept_by_the_steps_memories(walled):
  """Every step's look is taken on the walking policy (`to_walk_routine`),
  which held at zero command leans the trunk back 2.2-3.5 deg for as long as
  it stands (C87): such a look is kept where the map would take a reading
  (`maps`, `MAP_TIP_RAD`), not only within `LEVEL_TILT` -- the knees', arms'
  and floor memories hold its points where they are."""
  b = walled
  b.start_at(0.6, 0.0, 0.0)
  mi = b.mission
  b.run(mi.to_walk_routine())
  _lean(b, 3.0)
  assert mi.legs == "walk" and not mi.level() and mi.maps(), "premise: 3 deg back on the walker"
  _forget(mi)
  mi._camera_look()
  assert mi.look_folded
  # ...the wall's face 1.45 m out where the belief has it, at the knees, the
  # arms and on the floor; the floor short of it seen free
  t, c = float(b._d.time), mi.odo.corrected
  face = lambda p: (np.abs(p[:, 0] - 1.45) < 0.03) & (np.abs(p[:, 1]) < 0.3)  # noqa: E731
  assert face(mi.knee.pts).sum() > 10 and face(mi.swing.pts).sum() > 10
  assert face(mi.seen_floor.met_points(t, c)).any()
  assert mi.seen_floor.counts(np.array([[1.0, 0.0], [1.2, 0.0]]), t, c).all()


def test_a_look_on_the_walker_tipped_past_the_maps_bound_is_not_kept(walled):
  """...but not past it: tipped 13 deg its memories keep none of the look."""
  b = walled
  b.start_at(0.6, 0.0, 0.0)
  mi = b.mission
  b.run(mi.to_walk_routine())
  _lean(b, 13.0)
  assert mi.legs == "walk" and not mi.maps(), "premise: past MAP_TIP_RAD on the walker"
  _forget(mi)
  mi._camera_look()
  assert not mi.look_folded and _held(mi) == (0, 0, 0)


def test_a_look_on_the_standing_policy_keeps_level_tilt(walled):
  """A look on the standing policy (a bow's: `gaze_routine` hands the legs
  to it first) is kept within `LEVEL_TILT` alone: leaning 3 deg, which the
  map would take, its memories keep none of it; within 2 deg, all."""
  b = walled
  b.start_at(0.6, 0.0, 0.0)
  mi = b.mission
  _lean(b, 3.0)
  assert mi.legs == "stand" and mi.maps() and not mi.level(), "premise: 3 deg back, standing"
  _forget(mi)
  mi._camera_look()
  assert not mi.look_folded and _held(mi) == (0, 0, 0)
  _lean(b, 1.0)
  mi._camera_look()
  assert mi.look_folded and min(_held(mi)) > 0


def test_a_look_during_a_get_up_is_never_kept(walled):
  """Getting up no leg counts how the body moves (`_fell`): a look then is
  kept by none of its memories, level or not."""
  b = walled
  b.start_at(0.6, 0.0, 0.0)
  mi = b.mission
  mi.legs = "getup"
  try:
    for deg in (1.0, 3.0):
      _lean(b, deg)
      _forget(mi)
      mi._camera_look()
      assert not mi.look_folded and _held(mi) == (0, 0, 0), deg
  finally:
    b.start_at(0.0, 0.0, 0.0)


#: A thing 9 cm high and 2 cm deep across the way, its face 0.57 m ahead of a
#: pelvis at x 0.6, short of the wall: on a mocap body, so it can be taken away.
LOW_BOX = ('<body name="lowbox" mocap="true" pos="1.18 0 0.045">'
           '<geom name="lowbox" type="box" size="0.01 0.15 0.045"/></body>')


@pytest.fixture(scope="module")
def boxed():
  return _body(WALL + LOW_BOX)


def _at_box(p) -> np.ndarray:
  return (np.abs(p[:, 0] - 1.17) < 0.03) & (np.abs(p[:, 1]) < 0.15)


def _box_remembered(b, there: bool = True) -> None:
  """On the walker at x 0.6, level: one look remembers the low box in its
  knees' and arms' memories; then the box left where it is, or taken away."""
  m, d, mi = b._m, b._d, b.mission
  mocap = m.body("lowbox").mocapid[0]
  d.mocap_pos[mocap] = (1.18, 0.0, 0.045)
  b.start_at(0.6, 0.0, 0.0)
  b.run(mi.to_walk_routine())
  _lean(b, 0.0)
  _forget(mi)
  mi._camera_look()
  assert mi.look_folded and _at_box(mi.knee.pts).any() and _at_box(mi.swing.pts).any(), "premise"
  if not there:
    d.mocap_pos[mocap] = (1.18, 0.0, -1.0)
    mujoco.mj_forward(m, d)


def _leaning_look_past_the_box(b) -> None:
  """...then a look on the walker leaning 3 deg back: the box under its
  picture's bottom edge, the floor past it seen."""
  mi = b.mission
  _lean(b, 3.0)
  assert mi.legs == "walk" and not mi.level() and mi.maps(), "premise: 3 deg back on the walker"
  mi._camera_look()
  pp = mi.look_picture.points
  ahead = np.abs(pp[:, 1]) < 0.1
  assert mi.look_folded and not (ahead & (pp[:, 0] < 0.62) & (pp[:, 2] > 0.04)).any(), "premise: the box unseen"
  assert (ahead & (pp[:, 0] > 0.65)).sum() > 10, "premise: the floor past it seen"


def test_a_leaning_look_replaces_nothing_its_knees_remember(boxed):
  """A look kept only by the map's bound (`maps`, not `level`) ADDS what it
  sees to its knees' memory and replaces nothing there: leaning back, its
  picture's bottom edge lifts past `KNEE_FULL_M`, and a thing 9 cm high 0.57
  m ahead, remembered from a level look, goes unseen while the floor past it
  is seen -- replaced, it left what keeps a step's walk off (`_Room`), and
  nearer in no look sees it again (main's ruling on C88's review)."""
  b, mi = boxed, boxed.mission
  _box_remembered(b)
  _leaning_look_past_the_box(b)
  assert _at_box(mi.knee.pts).any()
  room = _Room(mi, 1.0, 0.0, mi.look_t, float(b._d.time))
  assert room.now("low") < 0.65, "kept off the box, not the wall 0.85 m out"


def test_a_leaning_look_replaces_nothing_its_arms_remember(boxed):
  """...nor in its arms' memory: the box's voxels stay."""
  b, mi = boxed, boxed.mission
  _box_remembered(b)
  _leaning_look_past_the_box(b)
  assert _at_box(mi.swing.pts).any()


def test_a_level_look_replaces_what_it_saw_past(boxed):
  """...while a level look folds as before: what it sees past afresh
  replaces what was kept there -- the box taken away, a level look over the
  floor where it stood leaves it in neither memory."""
  b, mi = boxed, boxed.mission
  _box_remembered(b, there=False)
  try:
    mi._camera_look()
    assert mi.level() and mi.look_folded
    assert not _at_box(mi.knee.pts).any() and not _at_box(mi.swing.pts).any()
  finally:
    b._d.mocap_pos[b._m.body("lowbox").mocapid[0]] = (1.18, 0.0, 0.045)
    mujoco.mj_forward(b._m, b._d)


def _looks_leaning(b, monkeypatch, deg: float) -> list:
  """Every look of `b`'s taken leant back `deg`, truly and as its IMU reads
  it (`_lean`), and put back after: the walk's own physics untouched. Returns
  what each look's legs were and whether it was kept."""
  mi, looks = b.mission, []
  look = mi._camera_look

  def leaning():
    was = _lean(b, deg)
    try:
      look()
      looks.append((mi.legs, mi.look_folded))
    finally:
      _unlean(b, was)
  monkeypatch.setattr(mi, "_camera_look", leaning)
  return looks


def test_a_steps_look_leaning_back_on_the_walker_walks(walled, monkeypatch):
  """A step's look taken on the walker leaning 3 deg back is kept, and the
  step walks where it saw -- refused for it 29-32 times a batch while only a
  level look was kept (C87)."""
  b = walled
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  looks = _looks_leaning(b, monkeypatch, 3.0)
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert looks[0] == ("walk", True)
  assert rep["why"] == "stepped", rep


def test_a_look_its_memories_did_not_keep_sees_no_way_for_a_step(walled, monkeypatch):
  """A step's walk stops only on what its knees' and arms' memories hold
  (`_Room`), so a look they did not keep -- on the walker, tipped past
  `MAP_TIP_RAD` -- sees no way for it: the step stops before walking on, said
  as what is true where it stands ("unseenWalk"), never "did not go"."""
  b = walled
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  looks = _looks_leaning(b, monkeypatch, 13.0)
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert looks and all(lk == ("walk", False) for lk in looks)
  assert mi.look_picture is not None and not mi.look_folded
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk"
  assert STEP_KEPT_OFF["unseenWalk"].format(**rep["keptOff"]).startswith("your step stopped before walking on")



def test_what_a_hand_holds_is_no_point_of_a_steps_look(walled, monkeypatch):
  """The look's picture holds no return within a held grip's reach
  (`_held_drop`, perception's rule): its points ended the corridor's check
  short of what lies past them."""
  b = walled
  b.start_at(0.6, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  # ...its points are levelled from the pelvis: the wall's face 0.85 m ahead
  at = np.array([0.85, 0.0, 0.6])
  near = lambda: np.linalg.norm(mi.look_picture.points - at, axis=1) < 0.3  # noqa: E731
  mi._camera_look()
  assert near().any(), "premise: the look sees the wall there"
  monkeypatch.setattr(mi, "_held_drop", lambda radius=None: (at[None, :], 0.3))
  mi._camera_look()
  assert not near().any()


def test_a_bow_with_no_lidar_looks_first_and_reads_what_its_d435_saw(walled, monkeypatch):
  """A look's bow at the wall goes no deeper than leaves its head clear of
  what its D435 saw there, said as the camera's; with no look of its own
  where it stands, the room in front of its head is unseen -- and a look
  whose pixels read nothing holds the bow where it stands, said."""
  b = walled
  b.start_at(1.05, 0.0, 0.0)
  b.run(b.hold_routine(0.5))
  held = b.run(b.gaze_routine(0.45))
  assert held is not None and held.get("by") == "camera" and 0.0 <= held["bow"] < 0.45
  assert _bow_said(held).startswith("your depth camera saw")
  b.run(b.gaze_routine(0.0))
  mi = b.mission
  mi.look_picture = None
  assert b._unseen(1.0, 0.0, 0.3) == {"by": "unseen", "m": 0.0}

  def blind():
    mi.look_picture, mi.look_t = _picture(drop=np.ones(SIZE, dtype=bool)), float(b._d.time)
  monkeypatch.setattr(mi, "_camera_look", blind)
  held = b.run(b.gaze_routine(0.45))
  assert held is not None and held["unseen"] and held["bow"] < held["asked"]
  assert _bow_said(held) == BOW_UNSEEN


def test_with_no_lidar_a_step_to_the_seat_faces_its_way_first(monkeypatch):
  """The dock's step to the seat walks in the station's heading after its
  turn; with no LIDAR it aims at the middle of the seat's window (a way back
  past the seat is one no look sees), and a way more than `STEP_FACE_RAD`
  off that heading (the garden's, 41 deg, never seen: `STEP_OWN_M`) -- or
  behind it, overshot -- is a turn to face it, a walk straight along what
  its D435 looks at, and a turn back; with only the turn left, the turn
  alone. Under the LIDAR, and the net, as asked."""
  from pluggybot.humanoid.charge import SEAT_IN_M, SEAT_TOL_M
  b = _body(scenery="")
  mi = b.mission
  calls = []

  def step(ahead, left=0.0, turn=0.0):
    calls.append((round(ahead, 4), round(left, 4), round(turn, 4)))
    return {"why": "stepped"}
    yield
  monkeypatch.setattr(b, "step_routine", step)

  def seat(*way, placed=False):
    calls.clear()
    b.run(b._seat_step_routine(*way, placed))
    return list(calls)
  aim = 0.5 * (SEAT_TOL_M - SEAT_IN_M)
  a, l_, t = 0.333, -0.289, 0.24
  for a, l_ in ((0.333, -0.289), (-0.032, -0.099)):
    bearing = math.atan2(l_, a - aim)
    assert seat(a, l_, t) == [(round(math.hypot(a - aim, l_), 4), 0.0, round(t + bearing, 4)),
                              (0.0, 0.0, round(-bearing, 4))]
  assert seat(0.02, -0.05, t, placed=True) == [(0.0, 0.0, t)]
  near = 0.9 * STEP_FACE_RAD
  assert seat(aim + 0.3 * math.cos(near), 0.3 * math.sin(near), t) == [
    (round(0.3 * math.cos(near), 4), round(0.3 * math.sin(near), 4), t)]
  # ...and back to the station's heading whatever stopped the walk but a fall
  outcomes = []

  def stopped(ahead, left=0.0, turn=0.0):
    calls.append((round(ahead, 4), round(left, 4), round(turn, 4)))
    return outcomes.pop(0) if outcomes else {"why": "stepped"}
    yield
  monkeypatch.setattr(b, "step_routine", stopped)
  bearing = math.atan2(l_, a - aim)
  outcomes[:] = [{"why": "blocked", "turn": t + bearing - 0.1}]
  assert seat(a, l_, t)[1] == (0.0, 0.0, round(0.1 - bearing, 4))
  outcomes[:] = [{"why": "fell", "turn": 0.3}]
  assert len(seat(a, l_, t)) == 1
  monkeypatch.setattr(b, "step_routine", step)
  mi.net = True
  assert seat(a, l_, t) == [(a, l_, t)]
  mi.net, mi.sensors = False, "lidar"
  assert seat(a, l_, t) == [(a, l_, t)]
  assert seat(0.02, -0.05, t, placed=True) == [(0.02, -0.05, t)]
