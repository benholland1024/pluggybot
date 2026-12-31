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
from pluggybot.humanoid.body import _Room, STEP_FACE_RAD, STEP_OWN_M, STEP_WALL_M, unseen_along
from pluggybot.humanoid.mission import KNEE_Z, LOW_MIN_Z, OVER_SEEN_Z, HumanoidMission
from pluggybot.perception.depth import MAX_Z, MIN_Z, NOISE_K, DepthPicture
from pluggybot.perception.lidar import OVER_Z, robot_geoms
from pluggybot.procedure.steps import BOW_UNSEEN, STEP_KEPT_OFF, _bow_said

#: A wall across the way, its face 1.45 m ahead of the start.
WALL = '<geom name="wall" type="box" pos="1.5 0 0.6" size="0.05 1.5 0.6"/>'
#: A shelf as the house's four stand: boards 2 cm thick at the same heights,
#: flush, their front edge 1.0 m ahead of the start.
SHELF = "".join(f'<geom name="board_{i}" type="box" pos="1.2 0 {z}" size="0.2 1.5 0.01"/>'
                for i, z in enumerate((0.15, 0.55, 0.95, 1.35)))
#: WHAT THE SERVED HOUSE HOLDS EITHER SIDE OF `OVER_SEEN_Z`, by its geoms'
#: names: each one's top, m over the floor, and whether a step keeps its head
#: off it as going on up -- the highest board of each shelf the camera sees,
#: and what a head goes over: fences, counters, chairs, a station's boss and
#: the plug in its cup.
TOPS = {"kitchen_shelf_board_2": (0.96, True), "loading_rack_board_2": (0.96, True),
        "shop_gondola_board_2": (0.96, True), "shop_shelf_board_2": (0.96, True),
        "station_boss": (0.92, False), "station_jack": (0.912, False),
        "fence_loop_west_geom": (0.90, False), "shop_checkout_geom": (0.90, False),
        "kitchen_worktop_geom": (0.90, False), "expo_counter_geom": (0.90, False),
        "dining_table_0_chair_0_geom": (0.90, False)}
#: The D435 as the standing robot carries it, in its level frame (measured,
#: `HumanoidMission._camera_look`): 8 cm ahead of the pelvis, 1.26 m up,
#: 40 deg down, 120 x 70 at 63 px.
EYE, PITCH, FOCAL, SIZE = np.array([0.082, 0.0, 1.257]), math.radians(40.0), 63.14, (70, 120)


def _body(scenery: str = WALL, **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, **{"noise": "switch", "sensors": "cameras", **kw})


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
  world change that hangs one must trip this, never a head. ⚠ And over
  something it sees that REACHES `OVER_SEEN_Z`, where what it sees counts as
  going on up to its head (`_camera_over`): kept off at its knees alone, the
  head bowed into a top board, and the robot fell. The tops that number stands
  between are the house's own (`TOPS`)."""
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

  def under(g, band):
    lo, hi = fixed[g]
    for o, (lo2, hi2) in fixed.items():
      if (o != g and band(float(lo2[2]), float(hi2[2])) and (lo2[:2] - 0.02 <= lo[:2]).all()
          and (hi2[:2] + 0.02 >= hi[:2]).all()):
        return o
    return None
  above = [g for g, (lo, hi) in fixed.items() if hi[2] >= OVER_Z and cam_z < lo[2] < head_top]
  assert sorted(name(g) for g in above) == ["kitchen_shelf_board_3", "loading_rack_board_3",
                                            "shop_gondola_board_3", "shop_shelf_board_3"]
  assert [name(g) for g in above if under(g, lambda lo, hi: (lo <= KNEE_Z and hi >= LOW_MIN_Z)
                                           or (lo <= cam_z and hi >= OVER_Z)) is None] == []
  assert [name(g) for g in above if under(g, lambda lo, hi: lo <= cam_z and hi >= OVER_SEEN_Z) is None] == []
  assert {n: round(float(box[m.geom(n).id][1][2]), 3) for n in TOPS} == {n: top for n, (top, _) in TOPS.items()}


def test_a_shelfs_highest_seen_board_counts_as_going_on_up_and_what_a_head_goes_over_does_not():
  """`OVER_SEEN_Z` LIES BETWEEN TWO HEIGHTS OF THE HOUSE (`TOPS`): folded into
  its arms' memory as its D435 reads it, a shelf's highest board it sees is
  something at its head's height (`_camera_over`), its whole front edge, and a
  fence's top, a counter's, a chair's, a station's boss and its plug are not --
  read true, and by a camera 2 % long or short (the data sheet's; short, a top
  reads up to 7 mm high)."""
  mi = _body(scenery="").mission
  for name, (top, counted) in TOPS.items():
    # ...a board is 2 cm thick: its front edge's foot too
    for z in (top, top - 0.02) if counted else (top,):
      for share in (0.0, 0.02, -0.02):
        read = z - share * (EYE[2] - z)
        mi.swing.forget()
        mi.swing.fold(np.array([[0.5, y, read] for y in (-0.1, -0.05, 0.0, 0.05, 0.1)]), 1.5, mi.pose,
                      mi.odo.corrected)
        mi._camera_over(1.5)
        assert len(mi.over_returns[1]) == (5 if counted else 0), (name, z, share, round(read, 4))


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
  LIDAR: its arms' memory's voxels at `OVER_SEEN_Z` and up, laid from its head
  -- never what it saw lower, which its knees' rule keeps (`_camera_over`)."""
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


def _met(b) -> list:
  """The scenery's geoms the robot's body meets as it is stepped, by name,
  each step (a hook of the body's)."""
  own, met = robot_geoms(b._m, "pluggybot"), []

  def hook():
    for g1, g2 in b._d.contact.geom:
      a, o = (int(g1), int(g2)) if int(g1) in own else (int(g2), int(g1))
      if a in own and o not in own and b._m.geom_type[o] != mujoco.mjtGeom.mjGEOM_PLANE:
        met.append(b._m.geom(o).name)
  b.step_hooks.append(hook)
  return met


def test_with_no_lidar_a_step_and_a_bow_at_a_shelf_keep_the_head_off_its_top_board():
  """THE FALL (#837: looks at a shelf in the robots' own programs, and 12 of
  12 starts in front of the shop's): a shelf's top board, 1.34-1.36 m up, is
  in none of the D435's pictures; the highest it sees, 0.94-0.96, stands under
  it. A step ahead from 0.35 m off the shelf's edge stops for that, its head
  0.3 m short, and a look's bow there goes no deeper than leaves the head
  clear: no board is met. And a flight's row says so (`Body.head_kept`), with
  what the LIDAR's number would have said: nothing there for the step, the
  whole bow for the look -- one look taken for the bow and its record both."""
  b = _body(scenery=SHELF)
  met, mi = _met(b), b.mission
  b.start_at(0.65, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  rep = b.run(b.step_routine(0.07, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "head", rep
  assert STEP_KEPT_OFF["head"].format(**rep["keptOff"]).startswith(
    f"your step stopped short of something your depth camera saw {OVER_SEEN_Z:g} m or more over the floor. ")
  looks, look = [], mi._camera_look
  mi._camera_look = lambda: (looks.append(float(b._d.time)), look())
  try:
    held = b.run(b.gaze_routine(0.45))
  finally:
    mi._camera_look = look
  assert held["by"] == "camera" and held["bow"] < 0.45 and len(looks) == 1
  assert _bow_said(held).startswith("what your depth camera saw ")
  assert met == []
  step, bow = b.head_kept
  assert step == {"t": step["t"], "act": "stopped", "m": step["m"], "without": None}
  assert step["m"] == pytest.approx(rep["keptOff"]["m"], abs=0.05)
  assert bow == {"t": pytest.approx(looks[0], abs=0.01), "act": "bow", "m": held["m"], "bow": held["bow"],
                 "without": 0.45}
  assert b.head_kept is not mi.head_kept, "a copy"


def test_a_robot_on_its_lidar_reads_none_of_what_the_camera_counts(monkeypatch):
  """THE LIDAR'S ROBOT IS AS IT WAS: at the same shelf its step and its bow
  stop for what its LIDAR reads at `OVER_Z` and up, the top board; what its
  D435 saw from `OVER_SEEN_Z` up is never asked, and its row holds no such
  field."""
  def asked(*a, **kw):
    raise AssertionError("the LIDAR's robot asked what its depth camera saw")
  for name in ("_camera_over", "_camera_look", "tall_seen"):
    monkeypatch.setattr(HumanoidMission, name, asked)
  b = _body(scenery=SHELF, sensors="lidar")
  met = _met(b)
  b.start_at(0.65, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  rep = b.run(b.step_routine(0.07, 0.0, 0.0))
  held = b.run(b.gaze_routine(0.45))
  assert rep["keptOff"]["by"] == "wall" and "by" not in held and held["bow"] < 0.45
  assert _bow_said(held).startswith("your LIDAR reads something ")
  assert met == [] and b.head_kept == []


@pytest.fixture(scope="module")
def bare():
  return _body(scenery="")


def _seen(mi, points, t: float) -> None:
  """Made-up `points` alone in its arms' memory, each (ahead, left) of its
  head and its height, m, and what of them stands at its head's height, read
  at `t`."""
  mi.swing.forget()
  mi.swing.fold(np.array(points) + (*mi.head_origin(), 0.0), t, mi.pose, mi.odo.corrected)
  mi._camera_over(t)


def _room(b, way, points):
  """The room a step's walk `way` keeps (`_Room`) off made-up `points`."""
  mi, t = b.mission, float(b._d.time)
  mi.knee.forget()
  mi.head_kept.clear()
  _seen(mi, points, t)
  return _Room(mi, *way, t, t)


def test_a_flights_row_says_where_the_cameras_number_and_the_lidars_part_and_only_there(bare):
  """THE ROW'S RECORD (`Body.head_kept`), so a row without it is the flight
  as it was at `OVER_Z`: nothing at a wall, which both numbers stop for at
  once, nor far from anything; at a shelf's board with a wall behind it,
  "stopped", how near the board stood and how near the wall, once a walk
  however long it is asked."""
  b, ahead = bare, (1.0, 0.0)

  def across(x, z):
    return [(x, y, z) for y in (-0.02, 0.0, 0.02)]
  room = _room(b, ahead, across(0.45, 1.20))
  assert room.kept(0.05, 0.0) is None and room.kept(0.2, 0.0)["by"] == "head" and b.head_kept == []
  room = _room(b, ahead, across(0.45, 0.95) + across(0.70, 1.20))
  assert room.kept(0.05, 0.0) is None and b.head_kept == []
  for _ in range(3):
    assert room.kept(0.2, 0.0)["m"] == pytest.approx(0.45, abs=0.03)
  said, = b.head_kept
  assert (said["act"], said["m"], said["without"]) == ("stopped", pytest.approx(0.45, abs=0.03),
                                                       pytest.approx(0.70, abs=0.03))
  # ...with a wall close behind the board both stop it: read where the walk
  # began, and off a wall its first frame did not hold
  both = across(0.45, 0.95) + across(0.47, 1.20)
  room = _room(b, ahead, both)
  assert room.kept(0.0, 0.0) is None
  assert room.kept(0.01, 0.20)["by"] == "head" and b.head_kept == []
  room = _room(b, ahead, across(0.45, 0.95))
  assert room.kept(0.05, 0.0) is None
  _seen(b.mission, both, float(b._d.time) + 0.2)
  assert room.kept(0.20, 0.0)["by"] == "head" and b.head_kept == []


def test_a_walk_begun_beside_a_board_still_keeps_off_the_wall_it_leads_to(bare):
  """What reaches `OVER_Z` is judged from its own start (`_Room._head_stops`):
  a sidestep 0.22 m beside a shelf's board goes along it, and stops at the wall
  beyond as it did by the LIDAR's number -- with one start for all it saw, a
  walk went as near that wall as it had begun to the board, a hand on it at
  24 N. A stop both numbers make is no word for the row."""
  b, left = bare, (0.0, 1.0)
  board = [(0.22, y, 0.95) for y in np.arange(-0.2, 0.62, 0.02)]
  wall = [(x, 0.50, 1.20) for x in (-0.02, 0.0, 0.02)]
  room = _room(b, left, board)
  assert room.kept(0.0, 0.0) is None and room.kept(0.24, 0.0) is None, "along the board alone it goes"
  room = _room(b, left, board + wall)
  assert room.kept(0.0, 0.0) is None and room.kept(0.10, 0.0) is None
  off = room.kept(0.24, 0.0)
  assert (off["by"], off["m"]) == ("head", pytest.approx(0.50, abs=0.03)) and b.head_kept == []
  assert room.now("head") == pytest.approx(0.50, abs=0.03), "and it says how near the wall stands, not the board"
  # ...and a walk begun that near the wall itself goes along it, as ever
  room = _room(b, left, [(0.22, y, 1.20) for y in np.arange(-0.2, 0.62, 0.02)])
  assert room.kept(0.0, 0.0) is None and room.kept(0.24, 0.0) is None


def test_a_save_carries_no_word_of_which_the_lidars_number_would_have_read(bare):
  """A save carries what its D435 saw at its head's height (`over_returns`)
  and not which of it stood at `OVER_Z` and up: then every one counts as tall
  (`tall_seen`) until its next frame, so a walk judges them all from one
  start, nothing is written down, and nothing raises."""
  mi = bare.mission
  _seen(mi, [(0.45, y, 0.95) for y in (-0.02, 0.0, 0.02)], 5.0)
  assert mi.tall_seen().tolist() == [False] * 3
  seen, kept = mi.over_returns, mi.over_tall
  mi.over_returns = (4.0, *seen[1:])
  assert mi.tall_seen().tolist() == [True] * 3, "another frame's"
  mi.over_returns, mi.over_tall = seen, None
  assert mi.tall_seen().tolist() == [True] * 3, "a save's"
  mi.over_tall = kept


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


def test_a_look_its_memories_did_not_keep_lets_no_step_go(walled, monkeypatch):
  """A step's walk stops only on what its memories hold (`_Room`), so a look
  they did not keep -- taken off level -- is no look, whatever it saw: with a
  memory of the floor that holds none of its way, the step stops before
  walking on, said as what is true where it stands ("unseenWalk"), never
  "did not go"."""
  b = walled
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  monkeypatch.setattr(mi, "level", lambda: False)
  mi.seen_floor.forget()
  saw, asked = [], b._remembered
  monkeypatch.setattr(b, "_remembered", lambda ux, uy, walk, **kw: (
    saw.append(b._unseen(ux, uy, walk + STEP_WALL_M)) or asked(ux, uy, walk, **kw)))
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert mi.look_picture is not None and not mi.look_folded
  assert saw == [None], "premise: that look saw all of its way"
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
  assert _bow_said(held).startswith("what your depth camera saw ")
  assert b.head_kept == [], "a wall, which the LIDAR's number cuts it for as well"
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
