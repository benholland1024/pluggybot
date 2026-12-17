"""The depth camera's band (#816's stage 2): the D435's forward frame laid
flat by the LIDAR's rules (`DepthCamera.band`), and the switch that makes it
every reader's scan (`HumanoidMission.band_source`). Made-up frames and
direct calls: no flight."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import HumanoidBody
from pluggybot.humanoid.mission import DEPTH_PERIOD
from pluggybot.mapping.occupancy_grid import OccupancyGrid
from pluggybot.perception.depth import UNCULLED, DepthCamera, DepthFrame
from pluggybot.perception.lidar import BAND_M, BAND_RISE, MAX_RANGE, OVER_Z

#: The waist at its zero, where these bodies stand.
W0 = {"waist_yaw": 0.0}

#: A 4 x 3 m box room round the robot, which stands at the origin facing +x
#: (`test_lidar.ROOM`): walls behind it as well as ahead.
ROOM = "".join(
  f'<geom name="wall_{i}" type="box" size="{sx} {sy} 1.2" pos="{x} {y} 1.2"/>'
  for i, (sx, sy, x, y) in enumerate([(0.02, 1.5, 3.0, 0.0), (0.02, 1.5, -1.0, 0.0),
                                      (2.0, 0.02, 1.0, 1.5), (2.0, 0.02, 1.0, -1.5)]))

#: A made-up frame's eye: the D435's place levelled over the floor, standing.
EYE = np.array([0.09, 0.0, 1.26])


def _world(scenery: str = ROOM):
  model = mujoco.MjSpec.from_string(hm.body_xml(hm.CHOSEN, scenery=scenery)).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return model, data


@pytest.fixture(scope="module")
def room():
  return _world()


def _level(model, data):
  """The robot's true tilt, level from its root body, and its root's height:
  what its IMU and its legs' encoders would say (`test_lidar._truth`)."""
  rot = data.xmat[model.body("pluggybot").id].reshape(3, 3)
  yaw = math.atan2(rot[1, 0], rot[0, 0])
  c, s = math.cos(yaw), math.sin(yaw)
  unyaw = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
  return unyaw @ rot, float(data.xpos[model.body("pluggybot").id][2])


def _levelled(frame: DepthFrame, lv, h) -> DepthFrame:
  """As `HumanoidMission._levelled` lays a frame."""
  pts = frame.points @ lv.T
  pts[:, 2] += h
  return DepthFrame(z=frame.z, points=pts, self_fraction=frame.self_fraction)


class _Camera(DepthCamera):
  """The band's rule alone, round a made-up eye: `band` places the eye off
  the mount, which this one says is `EYE` (level, at the floor)."""

  def __init__(self, roots=None):
    self.noise_k = 0.0036
    self._root_ids = roots or {}

  def _mounted(self, joints):
    return EYE.copy(), None


def _frame(points, peers=None, peer_geoms=None) -> DepthFrame:
  points = np.asarray(points, dtype=float).reshape(-1, 3)
  peers = np.zeros((0, 3)) if peers is None else np.asarray(peers, dtype=float).reshape(-1, 3)
  geoms = (np.zeros(0, dtype=np.int32) if peer_geoms is None
           else np.asarray(peer_geoms, dtype=np.int32))
  return DepthFrame(z=np.zeros((1, 1)), points=points, self_fraction=0.0, peers=peers,
                    peer_geoms=geoms)


def _along(bearing_deg: float, dists, z) -> np.ndarray:
  """Points `dists` m from `EYE` along a bearing, at heights `z`."""
  a = math.radians(bearing_deg)
  d = np.asarray(dists, dtype=float)
  return np.stack([EYE[0] + d * math.cos(a), EYE[1] + d * math.sin(a),
                   np.broadcast_to(z, d.shape)], axis=1)


def _column(bearing_deg: float, dist: float, zs) -> np.ndarray:
  """A surface's points `dist` m from `EYE` along a bearing, at heights `zs`."""
  zs = np.asarray(zs, dtype=float)
  return _along(bearing_deg, np.full(zs.shape, dist), 0.0) + np.stack(
    [np.zeros_like(zs), np.zeros_like(zs), zs], axis=1)


def _at(scan, bearing_deg: float) -> int | None:
  """The scan's entry nearest a bearing, within half a degree, or None."""
  if not len(scan.angles):
    return None
  diff = np.abs((scan.angles - math.radians(bearing_deg) + math.pi) % (2 * math.pi) - math.pi)
  k = int(np.argmin(diff))
  return k if diff[k] <= math.radians(0.6) else None


def test_the_d435_band_reads_nothing_outside_its_view(room):
  """A bearing no pixel read is no reading, never free: in a room walled all
  round, the D435's band lays only the bearings its frame looks along --
  none behind it, where the LIDAR's band lays the wall."""
  model, data = room
  cam = DepthCamera(model, mount="body", reach=UNCULLED, noise_k=0.0, dropout=0.0)
  lv, h = _level(model, data)
  scan = cam.band(_levelled(cam.frame(data, W0), lv, h), lv, h, joints=W0)
  deg = np.degrees(np.abs(scan.angles))
  assert len(deg) > 100 and deg.max() < 70.0
  # ...and every bearing it lays is the room's wall, or floor seen up to it
  free = scan.ranges >= MAX_RANGE
  assert free.any() and (~free).any()
  assert np.all(np.isinf(scan.free_to[~free])) and np.all(scan.free_to[free] < 3.0)


def test_a_free_bearing_is_free_only_as_far_as_its_rays_stayed_in_the_band():
  """A bearing with nothing in the band is free only as far as a ray along it
  stayed in the band on its way to the floor it met -- never to max range,
  nor out to the floor it saw, under a table's top there -- and the map frees
  it that far alone. What a hand holds is no reading."""
  cam = _Camera()
  floor = _along(0.0, np.arange(0.5, 2.71, 0.05), 0.0)
  held = _along(-30.0, [0.35], 0.9)
  scan = cam.band(_frame(np.concatenate((floor, held))), np.eye(3), 0.0,
                  drop=(held, 0.16))
  k = _at(scan, 0.0)
  assert k is not None and scan.ranges[k] == MAX_RANGE
  # ...where the farthest floor ray, 2.7 m out, came down through the band's
  # floor (rising `BAND_RISE` a metre): 2.21 m, never 2.7
  height, lo = EYE[2], BAND_M[0]
  came_down = (height - lo) / (height / 2.7 + BAND_RISE)
  assert scan.free_to[k] == pytest.approx(came_down, abs=0.01) and came_down < 2.5
  assert _at(scan, -30.0) is None and _at(scan, 10.0) is None
  # the map: a table's top 2.5 m out along it, laid by an earlier scan, stays
  grid = OccupancyGrid(x_min=-1, y_min=-2, x_max=4, y_max=2, resolution=0.05)
  table = grid.world_to_cell(EYE[0] + 2.5, 0.0)
  grid.grid[table[1], table[0]] = 3.0
  pose = (0.0, 0.0, 0.0)
  grid.update(pose, scan.angles, scan.ranges, MAX_RANGE, origin=scan.origin,
              free_from=scan.free_from, free_to=scan.free_to)
  assert grid.grid[table[1], table[0]] == 3.0
  near = grid.world_to_cell(EYE[0] + 1.5, 0.0)
  assert grid.grid[near[1], near[0]] < 0.0
  beyond = grid.world_to_cell(EYE[0] + 3.5, 0.0)
  assert grid.grid[beyond[1], beyond[0]] == 0.0


def test_the_d435_band_lays_the_head_height_returns_from_its_frame():
  """Its returns at the head's height (`over_*`, #717) are its frame's own,
  1.05 m up and over: what a step keeps off and a look's bow is judged
  against -- a wall's, never a fence's under it."""
  cam = _Camera()
  wall = _column(0.0, 1.0, np.linspace(0.3, 1.25, 20))
  fence = _column(20.0, 0.8, np.linspace(0.2, 0.9, 15))
  scan = cam.band(_frame(np.concatenate((wall, fence))), np.eye(3), 0.0)
  assert _at(scan, 0.0) is not None and _at(scan, 20.0) is not None
  over = np.degrees(scan.over_angles)
  assert len(over) == 1 and abs(over[0]) < 0.6
  assert scan.over_ranges[0] == pytest.approx(1.0, abs=0.01)
  assert OVER_Z > 0.9


def test_the_d435_band_keeps_another_robot_out_of_the_room_and_names_it():
  """Another robot's returns are its own scan's (`peer_*`), never the room's,
  whom they came off is said by the frame's geom ids (`peer_roots`), and no
  bearing clears a wall behind it."""
  cam = _Camera(roots={"r2_pluggybot": np.array([901, 902], dtype=np.int32)})
  peer = _column(0.0, 1.0, np.linspace(0.3, 1.2, 12))
  wall = _column(0.0, 2.4, np.linspace(1.15, 1.25, 4))
  floor = _along(0.0, [0.5, 0.6, 0.7], 0.0)
  scan = cam.band(_frame(np.concatenate((wall, floor)), peers=peer,
                         peer_geoms=np.full(len(peer), 902)), np.eye(3), 0.0)
  assert len(scan.peer_angles) == 1 and abs(math.degrees(scan.peer_angles[0])) < 0.6
  assert scan.peer_ranges[0] == pytest.approx(1.0, abs=0.01)
  assert scan.peer_roots == ("r2_pluggybot",)
  k = _at(scan, 0.0)
  assert scan.ranges[k] == pytest.approx(2.4, abs=0.02)
  assert np.isinf(scan.free_from[k])


def test_the_band_switch_reaches_every_reader(room):
  """`band="d435"` (#816's stage 2) is every reader's scan, as taking the
  LIDAR away would be: the scan step lays each new depth frame, once, into
  what a scan feeds (`Navigator._lay`: the map, the sighting, the front
  stop), from the camera's place, at the frame's rate; a look's scan is the
  camera's; a step's look takes a frame of its own on its own stream; the
  LIDAR is never cast. The body and `body_for` pass it on; an unknown source
  is refused."""
  model, data = room
  body = body_for(model, data, realtime=False, grid_bounds=(-3, -3, 5, 3), band="d435")
  assert isinstance(body, HumanoidBody)
  mi = body.mission
  t = float(data.time)
  try:
    def never(*a, **kw):
      raise AssertionError("the LIDAR was cast")
    mi.lidar.band = never
    laid = []
    lay = mi._lay
    mi._lay = lambda scan: (laid.append(scan), lay(scan))[1]
    before = mi.grid.grid.copy()
    mi._scan_step()
    mi._scan_step()
    assert len(laid) == 1 and mi.scanned_t == t and mi._frame_t == t
    assert laid[0].origin[0] > 0.05 and np.degrees(np.abs(laid[0].angles)).max() < 70.0
    assert mi.over_returns[0] == t and (mi.grid.grid != before).any()
    # ...a frame's period, never the LIDAR's
    data.time = t + 0.1
    mi._scan_step()
    assert len(laid) == 1
    data.time = t + DEPTH_PERIOD
    mi._scan_step()
    assert len(laid) == 2 and mi._frame_t == t + DEPTH_PERIOD
    assert mi._scan().origin[0] > 0.05
    # ...a step's look: a frame of its own, on the look's stream
    state = mi.depth.rng.bit_generator.state
    look = mi._look_rngs[0].bit_generator.state
    mi.over_returns = None
    mi.look_scan()
    assert mi.over_returns[3][0] > 0.05
    assert mi.depth.rng.bit_generator.state == state
    assert mi._look_rngs[0].bit_generator.state != look
  finally:
    data.time = t
    body.close()
  with pytest.raises(ValueError):
    HumanoidBody(model, data, realtime=False, band="sonar")
