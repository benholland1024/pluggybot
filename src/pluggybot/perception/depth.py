"""Near-field depth camera, modelled by batched ray casts (issue #34).

The robot's third ranging sensor, after the LIDAR (one horizontal plane, on
the quadruped 0.51 m up) and the navigation camera (AprilTags): a RealSense
D435-class active stereo unit on the body, pitched at the floor ahead, so
the robot can find things ON and near the floor -- where the scan plane
never looks. The decision and the runner-up sensors are docs/Parts.md
"near-field depth camera"; the height map it feeds is
`perception/heightmap.py`, and the humanoid's planner reads its low points
(`HumanoidMission._planning_grid`).

A DEPTH IMAGE, CAST AS RAYS. Each pixel of the D435's pinhole frustum is one
`mj_multiRay` ray from the `depth_eye` camera element, so the frame is
byte-deterministic (no GPU, no MSAA -- the lesson of issue #110), carries a
geom id per pixel (which is how the robot's own body is filtered), and costs
~0.6 µs a ray: 120 x 70 is ~5 ms, the LIDAR's 360-ray scan is ~3 ms.

Honest where the part is, and the tests pin each:

  AXIAL DEPTH, NOT RANGE. A stereo unit reports z along the optical axis,
  its limits and its noise are in z, and the point is recovered from z and
  the pixel's fixed direction -- exactly what a consumer of the real unit
  does. `MIN_Z` is the datasheet's min-Z at full resolution.

  NOISE GROWS WITH z². Stereo depth error is quadratic in distance (a fixed
  sub-pixel disparity error, `NOISE_K` = 1/(f·B) x 0.08 px on the real
  optics): 0.9 mm at 0.5 m, 3.6 mm at 1 m, 14 mm at 2 m, 32 mm at `MAX_Z`.

  A NEAR OBJECT SHADOWS THE BACKGROUND ON ITS IMAGE-LEFT. Depth is computed
  in the left imager's frame, and background the right imager cannot see
  (hidden behind a nearer surface) has no disparity. The band is on the
  image-left of every near edge, f·B·(1/z_near - 1/z_far) pixels wide, and
  it is the sensor's signature: the floor right beside a dropped tool reads
  UNKNOWN, never "floor". Computed as the right-image ordering test (a
  pixel is shadowed when some pixel to its right lands at or left of it in
  the right image), one reverse cumulative minimum per row.

  NO RETURN IS NOT A READING -- the LIDAR's rule inverted. A LIDAR ray that
  hits nothing reports max range and the grid clears free space along it; a
  stereo pixel with no disparity (out of range, shadowed, textureless) is
  INVALID and says nothing. `MAX_Z` is where a pixel becomes NaN, never a
  point at 3 m. The height map inherits this: a cell nobody has measured is
  unseen, never floor.

  THE ROBOT SEES ITSELF. The lower rows are the chassis deck, the LIDAR body
  and the carriage; those pixels are dropped (`self_fraction` measures them)
  and they still shadow what stands behind them.

  THE FRAME IS IN THE ROBOT'S FRAME. Points come out relative to the axle
  midpoint, z above the floor, through the mount's NOMINAL transform (the
  chassis assumed level, as a robot without a tilt estimate assumes) -- the
  true pitch is in the ray, the nominal pitch is in the reconstruction, and
  the difference is the honest error. Where the robot IS is the map's
  business, and the map takes the believed pose (`HeightMap.update`).
  A legged body (`mount="body"`, #388) gets its points in the root body's
  own frame: its torso pitches 33° on a flight, so no level can be
  assumed, and the caller applies its attitude estimate (`humanoid/scan.py`).
  ⚠ A JOINT ON THE MOUNT'S WAY IS TURNED AS ITS DRIVER READS IT (#560's
  stage (c3): the humanoid's head rides its waist): the frame takes the
  reading (`frame(joints=)`) and refuses to be laid without it
  (`perception.mount`).
"""

from dataclasses import dataclass, field
import functools
import math

import mujoco
import numpy as np

from pluggybot.power import DEPTH_CAMERA_W
from pluggybot.perception.cull import Cull
from pluggybot.perception.lidar import (BAND_M, BAND_RISE, BEARINGS, CLEARS_TILT_RAD, MAX_RANGE,
                                        OVER_Z, Scan, bearing_bins, in_grip, robot_geoms)
from pluggybot.perception.mount import camera_mount
from pluggybot.robot import FIRST, RobotHandle

CAMERA = "depth_eye"

#: Sim resolution. The D435's depth stream is 848 x 480 at 87° x 58°; this is
#: its aspect at 1/7 (120/70 = 1.714 = tan 43.5° / tan 29°), 8400 rays, ~5 ms
#: a frame (measured, #34). A 60 x 35
#: frame is ~1.3 ms and 2.4 cm a pixel at 1 m; the height map's 2 cm cell is
#: what sets the floor at 120 wide.
WIDTH, HEIGHT = 120, 70
PERIOD = 0.1              # s between frames: 10 Hz. The part streams 30 Hz; the
                          # map integrates over motion and 10 Hz is the LIDAR's
                          # rate, so one seam ticks both.

MIN_Z = 0.28              # m, the datasheet's min-Z at 1280 x 720 (lower at lower
                          # resolutions; the conservative number, like the LIDAR's
                          # 8 m).
MAX_Z = 3.0               # m: the part ranges to 10 m, but σ is 32 mm here and the
                          # map is near-field. Also the ray cutoff, so the cost.
#: A cast that culls nothing (`reach`): MuJoCo's ray cast skips a geom whose
#: bounding sphere lies past its cutoff, and a PLANE's sphere is its anchor
#: point, so cast to `MAX_Z` a camera 2.75 m from where the floor plane is
#: anchored sees no floor (the bare floor's: a seeing walker walked on a
#: frozen map from there, #507). Unculled, a frame cost the same.
UNCULLED = mujoco.mjMAXVAL
BASELINE = 0.050          # m, the D435's imager baseline; sets the shadow width
                          # and, with the sub-pixel error, the noise
NOISE_K = 0.0036          # 1/m: σ_z = NOISE_K · z². (0.08 px sub-pixel error on
                          # the real 447 px focal length and 50 mm baseline.)
DROPOUT = 0.01            # returns lost to dark or specular surfaces; the active
                          # projector makes this small, not zero
#: A MASSLESS TILT (#816's stage 2, `humanoid.mission.Levers.tilt`, an
#: instrument's): the depth stream turned up about the camera's own level
#: axis through its optical centre, in the cast and the reconstruction alike
#: (`DepthCamera.tilt`) -- a neck's tilt with none of a neck's mass. ⚠ The
#: depth stream alone: the colour camera that reads the tags keeps its pitch.
#: Walked to its goal at this, rad/s at most (`walk_tilt`): a quarter of an
#: XL430-class servo's no-load 57 rpm; the sweep waits for it either way.
TILT_RATE = 1.5

#: One empty cloud, shared: a frame with no peer in it allocates nothing.
_NO_POINTS = np.zeros((0, 3))
_NO_GEOMS = np.zeros(0, dtype=np.int32)
#: The band's bearings (`DepthCamera.band`), the LIDAR's: a free bearing is
#: laid along its bin's middle, as the LIDAR's is.
_BEARING_ANGLES = np.linspace(-math.pi, math.pi, BEARINGS, endpoint=False)


@dataclass
class DepthFrame:
  """One frame: `z` is HEIGHT x WIDTH axial depth in metres, NaN where the
  pixel is invalid (out of range, shadowed, dropped, or a robot -- this one
  or another); `points` is the (k, 3) cloud in the robot frame -- x ahead of
  the axle midpoint, y to its left, z above the floor -- one row per valid
  pixel; `self_fraction` is the share of the frame the robot's own body
  filled.

  `peers` is the SAME cloud for the pixels that landed on ANOTHER ROBOT
  (issue #328), empty where there is none. It is kept apart for the reason
  the LIDAR keeps its peer returns apart (`Lidar.scan_split`, issue #316):
  the height map must not contain a robot that will have driven off by the
  time anything reads the map, and the thing that must not drive into it
  must. Nothing is inferred here -- these are the same casts, sorted by
  what they hit. `peer_geoms` is the geom each of those rows hit, so a
  consumer can say WHICH robot it saw (issue #365: one lying on the floor
  is not held for, `HubLifecycle._near_field_step`)."""
  z: np.ndarray
  points: np.ndarray
  self_fraction: float
  peers: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
  peer_geoms: np.ndarray = field(
    default_factory=lambda: np.zeros(0, dtype=np.int32))
  #: ...and, for the band alone (`DepthCamera.band_reach`, #816's stage 2),
  #: the room's returns past `max_z` out to that reach, as `points` are.
  far: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

  def levelled(self, level: np.ndarray, height: float) -> "DepthFrame":
    """The frame laid level: every cloud it carries -- the room's, the
    peers', the far -- turned through `level` and raised `height`. ⚠ The
    one leveller: a frame rebuilt by hand dropped the far cloud (#816's
    views probe read the band past 3 m as not there)."""
    def laid(cloud: np.ndarray) -> np.ndarray:
      if not len(cloud):
        return cloud
      out = cloud @ level.T
      out[:, 2] += height
      return out
    return DepthFrame(z=self.z, points=laid(self.points), self_fraction=self.self_fraction,
                      peers=laid(self.peers), peer_geoms=self.peer_geoms, far=laid(self.far))


@dataclass
class DepthPicture:
  """One frame of the depth camera laid in the believed world frame, the
  picture beside its points (`Body.depth_pictures`, issue #636): a cloud
  says where points are, and nothing of where the look at them stopped.

  `z` is its `DepthFrame`'s; `points` the (k, 3) cloud in the believed world
  frame, one row per valid pixel of `z` in reading order (`pixels`); `eye`
  where the camera is and `turn` its frame (camera to world, its columns the
  camera's axes); `focal` its focal length, px; `near` and `reach` the
  nearest and farthest it reads, m (its range gate), and `noise_k` its
  noise, sigma_z = noise_k * z^2, along each ray."""
  z: np.ndarray
  points: np.ndarray
  eye: np.ndarray
  turn: np.ndarray
  focal: float
  near: float
  reach: float
  noise_k: float

  def pixels(self) -> tuple[np.ndarray, np.ndarray]:
    """`points`' pixels: their rows and their columns."""
    return np.nonzero(~np.isnan(self.z))

  @functools.cached_property
  def world(self) -> np.ndarray:
    """Each pixel's point, H x W x 3, the believed world frame: NaN where it
    read nothing (built once a picture: `measure` walks twelve times)."""
    out = np.full((*self.z.shape, 3), np.nan)
    out[~np.isnan(self.z)] = self.points
    return out

  def rises(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """What a metre of axial depth does to the height along each of these
    pixels' rays, m: the part's noise is along the ray, so this is its share
    of a pixel's height."""
    height, width = self.z.shape
    u, v = (cols - width / 2 + 0.5) / self.focal, (rows - height / 2 + 0.5) / self.focal
    return self.turn[2, 0] * u - self.turn[2, 1] * v - self.turn[2, 2]

  def project(self, points: np.ndarray) -> np.ndarray:
    """Where `points` (k, 3, the believed world frame) fall in the picture:
    (k, 2), row and column, in pixels (a pixel's centre on the integer),
    as the camera's pinhole lays them (`DepthCamera.__init__`)."""
    cam = (np.asarray(points, dtype=float) - self.eye) @ self.turn
    depth = -cam[:, 2]
    height, width = self.z.shape
    return np.column_stack([-self.focal * cam[:, 1] / depth + height / 2 - 0.5,
                            self.focal * cam[:, 0] / depth + width / 2 - 0.5])


def walk_tilt(at: float, goal: float, dt: float) -> float:
  """A tilt `dt` s further toward `goal`, at `TILT_RATE` at most."""
  step = TILT_RATE * dt
  return goal if abs(goal - at) <= step else at + math.copysign(step, goal - at)


def _tilted(tilt: float) -> np.ndarray:
  """The rotation from a frame tilted up `tilt`, rad, about the camera's x
  (MuJoCo's camera looks along -z, y up) into the camera's own."""
  c, s = math.cos(tilt), math.sin(tilt)
  return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class DepthCamera:
  """D435-class depth camera over MuJoCo ray casts, from a camera element."""

  #: What it draws while it streams, W (the loop adds it to the pack's load
  #: whenever the camera is on).
  draw_w = DEPTH_CAMERA_W
  #: Its depth stream's tilt up off its mount, rad (`TILT_RATE`): 0 as built,
  #: set by its owner and read by the next frame.
  tilt = 0.0

  def __init__(self, model, handle: RobotHandle = FIRST,
               camera_name: str = CAMERA, width: int = WIDTH,
               height: int = HEIGHT, min_z: float = MIN_Z,
               max_z: float = MAX_Z, noise_k: float = NOISE_K,
               dropout: float = DROPOUT, baseline: float = BASELINE,
               seed: int = 0, mount: str = "body", reach: float | None = None,
               band_reach: float | None = None) -> None:
    self.handle = handle
    self.camera_name = handle.el(camera_name)
    self.width, self.height = width, height
    self.min_z, self.max_z = min_z, max_z
    #: How far past `max_z` the band alone reads, m (`DepthFrame.far`; None,
    #: as built: not at all) -- `humanoid.mission.Levers.reach_m`'s, an
    #: instrument's: the part ranges to 10 m, Intel's ideal range is 0.3-3.
    self.band_reach = band_reach
    #: How far the rays are cast, m: `max_z` (or `band_reach`) unless told
    #: (`UNCULLED`); the range gate is `max_z` either way.
    self.reach = max(max_z, band_reach or 0.0) if reach is None else reach
    self.noise_k, self.dropout, self.baseline = noise_k, dropout, baseline
    self.rng = np.random.default_rng(seed)
    #: ...and the stream the PEER channel draws on (issue #328, the lesson
    #: of #316's `Lidar.peer_rng`): a peer pixel is as noisy as any other,
    #: and taking its noise off the map's stream would move every reading
    #: the height map takes the moment a second robot walked into frame.
    self.peer_rng = np.random.default_rng(seed + 1)
    self._other_roots: list[str] = []
    #: A tool riding this robot's fork (issue #405): its own for the cloud.
    self._carried: str | None = None
    n = width * height
    self._geomid = np.zeros(n, dtype=np.int32)
    self._dist = np.zeros(n, dtype=np.float64)
    self.rebind(model)
    # The pinhole grid in the CAMERA frame (MuJoCo: x right, y up, looks
    # along -z), pixel centres, square pixels: fovy sets f, the aspect sets
    # the horizontal field.
    fovy = math.radians(float(model.cam_fovy[self.cam_id]))
    self.focal_px = (height / 2) / math.tan(fovy / 2)
    u = np.arange(width) - width / 2 + 0.5
    v = np.arange(height) - height / 2 + 0.5
    uu, vv = np.meshgrid(u, v)
    dirs = np.stack([uu / self.focal_px, -vv / self.focal_px,
                     -np.ones_like(uu)], axis=-1).reshape(n, 3)
    self._axial = 1.0 / np.linalg.norm(dirs, axis=1)   # cos(angle to axis)
    self._widest = float(self._axial.min())
    self._dirs_cam = dirs * self._axial[:, None]
    self._u = uu.reshape(n)
    # The NOMINAL mount: the camera's pose on the robot's root body, each
    # joint on its way as its driver reads it (`frame(joints=)`). Points
    # are reconstructed through this, never through the live pose.
    if mount != "body":
      raise ValueError(f"unknown mount {mount!r}")
    # A legged body (#388): the root body's own frame, the torso's pitch
    # left to the caller's attitude estimate -- on a flight it is 33°.
    self.mount = camera_mount(model, self.cam_id, handle.root)
    if not self.mount.joints:
      self.origin_robot, mat = self.mount.pose()
      self._dirs_robot = self._dirs_cam @ mat.T

  def rebind(self, model) -> None:
    """The camera and the geom sets, by name: built, and built again when
    what it carries or which robots it excludes changes."""
    self.model = model
    self.cam_id = model.camera(self.camera_name).id
    self._self_geoms = robot_geoms(model, self.handle.root)
    if self._carried is not None:
      self._self_geoms |= robot_geoms(model, self._carried)
    self._other_geoms: set = set()
    #: ...and each one's by its root: whom a band's returns came off (`band`,
    #: `Scan.peer_roots`, #675's rule)
    self._root_ids: dict[str, np.ndarray] = {}
    for root in self._other_roots:
      geoms = robot_geoms(model, root)
      self._other_geoms |= geoms
      self._root_ids[root] = np.fromiter(sorted(geoms), dtype=np.int32)
    self._filtered = np.fromiter(self._self_geoms | self._other_geoms,
                                 dtype=np.int32)
    #: ...and the two halves of it apart, because the frame now answers
    #: them apart (issue #328). Both stay out of `points`.
    self._mine = np.fromiter(self._self_geoms, dtype=np.int32)
    self._theirs = np.fromiter(self._other_geoms, dtype=np.int32)
    #: What a cast leaves out past what the gate can pass (`perception.cull`):
    #: never a robot it filters, which it reads past the gate too (`frame`).
    self._cull = Cull(model, keep=self._filtered)

  def carry(self, body: str | None) -> None:
    """A body riding this robot's fork is its own to the cloud, or None."""
    self._carried = body
    self.rebind(self.model)

  def exclude_robot(self, root_name: str) -> None:
    """Keep another robot's body out of the MAP's cloud, as the LIDAR keeps
    it out of the scan -- and, since issue #328, answer it on `peers`
    instead of throwing it away. One name, both halves, because a caller
    that asked for the exclusion is exactly the caller that needs the
    channel: it has a second robot in its world."""
    self._other_roots.append(root_name)
    self.rebind(self.model)

  def _mounted(self, joints: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """The camera's place and each pixel's direction in the root body's
    frame, its mount's joints at `joints` (`perception.mount.Mount.pose`)."""
    if not self.mount.joints and not self.tilt:
      return self.origin_robot, self._dirs_robot
    origin, mat = self.mount.pose(joints)
    if self.tilt:
      mat = mat @ _tilted(self.tilt)
    return origin, self._dirs_cam @ mat.T

  def frame(self, data, joints: dict | None = None) -> DepthFrame:
    """One frame, its points laid through the mount -- each joint on its
    way at `joints[name]`, rad, as the robot's own driver reads it."""
    origin, dirs = self._mounted(joints)
    n = self.width * self.height
    pos = np.array(data.cam_xpos[self.cam_id], dtype=np.float64)
    mat = np.array(data.cam_xmat[self.cam_id], dtype=np.float64).reshape(3, 3)
    if self.tilt:
      mat = mat @ _tilted(self.tilt)
    world_dirs = np.ascontiguousarray((self._dirs_cam @ mat.T).reshape(-1))
    # ...every geom left out that lies past what the range gate can pass at
    # the image's widest angle (#560): its pixel would read beyond `max_z`,
    # NaN as a pixel that met nothing is; a farther pixel shadows only
    # farther ones (`_shadow`); and noise is drawn for every pixel. ⚠ But a
    # robot it filters is read past the gate (`self_fraction`, and whether
    # the peer stream draws: `theirs.any()`), so a geom that moves is left
    # out only past the farthest of those in its view, where no ray going on
    # through it could meet one, nor shadow a pixel that did (#775): the
    # same frame as before, bit for bit (`test_cull.py`). A welded geom is
    # left out at the gate's reach alone, as since #560, which parts those
    # two from an unculled frame where a far wall hides a robot past range
    # (SimNotes, "The cull for what moves").
    seen = self._cull.farthest(data, pos, -mat[:, 2], math.acos(self._widest))
    gate = self.max_z if self.band_reach is None else max(self.max_z, self.band_reach)
    self._cull.multi_ray(data, pos, world_dirs, -1, self._geomid, self._dist, n, self.reach,
                         gate / self._widest, max(gate, seen) / self._widest)
    hit = self._dist >= 0.0
    z = np.where(hit, self._dist * self._axial, np.nan)
    robot = hit & np.isin(self._geomid, self._filtered)
    # The shadow is cast on the true geometry, with the robot's own body
    # still standing in the scene as an occluder.
    shadow = self._shadow(z)
    # ANOTHER ROBOT'S PIXELS, BEFORE THEY ARE THROWN AWAY (issue #328).
    # They leave on their own channel and the map never sees them, which is
    # the same trade `Lidar.scan_split` makes one sensor along: the map must
    # not hold a body that moves, and the reflex must see it. Skipped
    # entirely when no peer is in frame, so a single robot pays nothing.
    peers, peer_geoms = _NO_POINTS, _NO_GEOMS
    if self._theirs.size:
      theirs = hit & np.isin(self._geomid, self._theirs) & ~shadow
      if theirs.any():
        pz, peers, _ = self._cloud(np.where(theirs, z, np.nan), self.peer_rng, origin, dirs)
        # `peers`' rows, in order; a mask index copies the reused ray buffer
        peer_geoms = self._geomid[~np.isnan(pz)]
    z, points, far = self._cloud(np.where(robot | shadow, np.nan, z), self.rng, origin, dirs,
                                 far=True)
    return DepthFrame(z=z.reshape(self.height, self.width), points=points,
                      self_fraction=float(robot.mean()), peers=peers,
                      peer_geoms=peer_geoms, far=far)

  def band(self, frame: DepthFrame, level: np.ndarray, height: float,
           joints: dict | None = None, drop: tuple[np.ndarray, float] | None = None,
           band_m: tuple[float, float] = BAND_M, rise: float = BAND_RISE,
           max_range: float = MAX_RANGE) -> Scan:
    """A frame laid level -- its points through `level`, the robot's tilt
    as its IMU reads it, and set `height` over the floor, as
    `HumanoidMission._levelled` lays them -- laid flat into a 2D scan by
    `Lidar.band`'s rules (#816's stage 2; their stories are there): per
    bearing from where the camera is, levelled (`Scan.origin`), the nearest
    surface within `band_m` over the floor, its floor `rise` higher a metre
    out, read as the median of its returns within 3 sigma of that nearest
    (sigma bounded by `noise_k` times the range squared); another robot's
    apart, and whom they came off; the room's at the head's height
    (`over_*`); what a hand holds (`drop`) no reading. `level` and `height`
    are the frame's own, and `joints` the waist as it was read for it.

    ⚠ A BEARING NO PIXEL READ IS ABSENT: every bearing outside its view,
    and one whose pixels all read nothing -- no return is not a reading (the
    module docstring). ⚠ ONE WITH NOTHING IN THE BAND IS FREE ONLY AS FAR
    AS A RAY ALONG IT STAYED IN THE BAND ON ITS WAY TO WHAT IT MET UNDER IT
    (`Scan.free_to`): past where it came down through the band's floor it
    passed under whatever stands over the floor there, a table's top. Its
    range says `max_range` only so that the map takes it for no wall and
    the matcher for no point. ⚠ IT CLEARS A WALL ONLY FROM WHERE ITS
    STEEPEST RAY THAT READ ANYTHING COMES DOWN THROUGH THE BAND'S FLOOR
    (`free_from`): a pixel that read nothing saw nothing of the floor."""
    origin, _ = self._mounted(joints)
    level = np.asarray(level, dtype=float)
    eye = level @ origin
    eye[2] += height
    lo, hi = band_m
    points, peers = frame.points, frame.peers
    if len(frame.far):
      points = np.concatenate((points, frame.far))
    r, a, b, d, s = _rays(points, eye, self.noise_k)
    z = points[:, 2]
    held = in_grip(points[:, 0], points[:, 1], z, drop)
    banded = (z >= lo + rise * r) & (z <= hi) & (r < max_range) & ~held
    have, angles, ranges = _nearest(b, r, a, s, banded)
    pr, pa, pb, pd, ps = _rays(peers, eye, self.noise_k)
    pz = peers[:, 2]
    p_banded = (pz >= lo + rise * pr) & (pz <= hi) & (pr < max_range)
    p_have, peer_angles, peer_ranges = _nearest(pb, pr, pa, ps, p_banded)
    # ...the room's at the head's height (#717), and whom those of another
    # robot's in the band came off (#675)
    _, over_angles, over_ranges = _nearest(b, r, a, s, (z >= OVER_Z) & (z <= hi)
                                           & (r < max_range) & ~held)
    struck = frame.peer_geoms[p_banded]
    roots = tuple(root for root, ids in self._root_ids.items()
                  if struck.size and np.isin(struck, ids).any())
    # every ray that read something but what a hand holds, the room's and the
    # peers': where each leaves the band from the eye, down through its
    # floor, which rises to meet it, or up through its top
    rd = np.concatenate((d[~held], pd))
    rb = np.concatenate((b[~held], pb))
    rr = np.concatenate((r[~held], pr))
    quiet = np.concatenate((~banded[~held], ~p_banded))
    flat_d = np.hypot(rd[:, 0], rd[:, 1])
    falls = rise * flat_d - rd[:, 2]
    t_floor, t_top = np.full(len(rd), np.inf), np.full(len(rd), np.inf)
    down, up = falls > 1e-9, rd[:, 2] > 1e-9
    t_floor[down] = max(eye[2] - lo, 0.0) / falls[down]
    t_top[up] = max(hi - eye[2], 0.0) / rd[up, 2]
    # ...a ray that met nothing in the band vouches for it as far as it left
    # it, and no farther than what it met
    left = np.minimum(np.minimum(t_floor, t_top) * flat_d, rr)
    free_to = np.zeros(BEARINGS)
    np.maximum.at(free_to, rb[quiet], left[quiet])
    seen = np.zeros(BEARINGS, dtype=bool)
    seen[rb[quiet]] = True
    free_from = np.full(BEARINGS, np.inf)
    floor = t_floor < t_top
    if level[2, 2] >= math.cos(CLEARS_TILT_RAD):
      np.minimum.at(free_from, rb[floor], (t_floor * flat_d)[floor])
    room_at, peer_at = np.full(BEARINGS, np.inf), np.full(BEARINGS, np.inf)
    room_at[have], peer_at[p_have] = ranges, peer_ranges
    free_from[peer_at < room_at] = np.inf
    free = seen & ~have & ~p_have
    idx = np.concatenate((np.flatnonzero(have), np.flatnonzero(free)))
    order = np.argsort(idx, kind="stable")
    n_free = int(free.sum())
    return Scan(np.concatenate((angles, _BEARING_ANGLES[free]))[order],
                np.concatenate((ranges, np.full(n_free, max_range)))[order],
                peer_angles, peer_ranges, free_from[idx][order],
                (float(eye[0]), float(eye[1])), roots, over_angles, over_ranges,
                np.concatenate((np.full(len(angles), np.inf), free_to[free]))[order])

  def _cloud(self, z: np.ndarray, rng, origin: np.ndarray, dirs: np.ndarray,
             far: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Range gate, noise, dropout and the pinhole reconstruction through
    the mount (`origin`, `dirs`, `_mounted`): `(z, points, far)` -- `far`,
    with `far` asked and a `band_reach`, the pixels past `max_z` out to it,
    noised and dropped by the same draws (no draw more: `points` as without
    it, bit for bit), else empty.

    ⚠ ONE SENSOR MODEL, TWO CHANNELS. The room and the peers go through
    this same function on their own streams, because a peer return that
    was gated or noised differently would be a different instrument
    reporting on the same casts -- and the difference would be invisible
    until something decided off it.
    """
    true = z
    z = np.where((z < self.min_z) | (z > self.max_z), np.nan, z)
    noise = rng.normal(0.0, 1.0, z.size)
    z = z + noise * self.noise_k * np.square(np.nan_to_num(z))
    lost = rng.random(z.size) < self.dropout
    z = np.where(lost, np.nan, z)
    valid = ~np.isnan(z)
    depth = z[valid] / self._axial[valid]
    points = origin + dirs[valid] * depth[:, None]
    if not far or self.band_reach is None:
      return z, points, _NO_POINTS
    fz = np.where((true > self.max_z) & (true <= self.band_reach), true, np.nan)
    fz = np.where(lost, np.nan, fz + noise * self.noise_k * np.square(np.nan_to_num(fz)))
    fv = ~np.isnan(fz)
    return z, points, origin + dirs[fv] * (fz[fv] / self._axial[fv])[:, None]

  def _shadow(self, z: np.ndarray) -> np.ndarray:
    """Pixels the RIGHT imager cannot see (the module docstring). A NaN
    pixel occludes nothing and is not itself marked."""
    nan = np.isnan(z)
    d = np.where(nan, 0.0, self.focal_px * self.baseline / np.where(nan, 1.0, z))
    u_right = np.where(nan, np.inf, self._u - d).reshape(self.height, self.width)
    # the minimum over every pixel to the RIGHT of this one, exclusive
    rev = np.minimum.accumulate(u_right[:, ::-1], axis=1)[:, ::-1]
    right_min = np.full_like(u_right, np.inf)
    right_min[:, :-1] = rev[:, 1:]
    return ((right_min <= u_right) & ~nan.reshape(u_right.shape)).reshape(-1)


def _rays(points: np.ndarray, eye: np.ndarray, noise_k: float):
  """Each levelled point's ray from the camera's place levelled, `eye`
  (`DepthCamera.band`): its distance over the floor, its bearing and that
  bearing's bin, its direction, and its range's 1 sigma bound -- the part's
  is `noise_k` z^2 along the axis, and z is no more than the range."""
  v = points - eye
  r3 = np.linalg.norm(v, axis=1)
  a = np.arctan2(v[:, 1], v[:, 0])
  return (np.hypot(v[:, 0], v[:, 1]), a, bearing_bins(a),
          v / np.maximum(r3, 1e-12)[:, None], noise_k * np.square(r3))


def _nearest(b: np.ndarray, r: np.ndarray, a: np.ndarray, s: np.ndarray,
             keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Per bearing bin (`b`), the kept returns' median within 3 sigma (`s`) of
  the nearest (`Lidar.band`'s rule: the least of many noisy ranges reads a
  surface short): which bins have one, and each one's angle (the median
  point's own) and range."""
  b, r, a, s = b[keep], r[keep], a[keep], s[keep]
  order = np.lexsort((r, b))
  b, r, a, s = b[order], r[order], a[order], s[order]
  count = np.bincount(b, minlength=BEARINGS)
  have = count > 0
  first = np.cumsum(count) - count
  reach = np.full(BEARINGS, -np.inf)
  reach[have] = r[first[have]] + 3.0 * s[first[have]]
  # ...those within are the first of each bin's run, nearest first
  within = np.bincount(b[r <= reach[b]], minlength=BEARINGS)
  m0, m1 = (first + (within - 1) // 2)[have], (first + within // 2)[have]
  return have, a[m0], (r[m0] + r[m1]) / 2
