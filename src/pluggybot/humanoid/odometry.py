"""Where the walking humanoid is, from its own senses (issue #507, stage 4):
leg odometry for a biped. The heading is its IMU's (`perception.imu.
Attitude`, the gyro integrated, the tilt held to gravity), held while it
stands settled at rest (`imu.HeadingHold`, #593); the position
moves as the foot it stands on does not -- each tick, the planted sole's
place relative to the pelvis, in the pelvis's level frame, off the legs'
encoders through the robot's model of itself (`arms.SelfModel`); the pelvis
moved by what that place moved, the other way. Which foot is planted: the
lower, levelled, once it is `SWAP_M` lower than the other (a hysteresis).

Off flat ground (stage 5: a flight) its height is kept too, and the planted
foot is read off the TERRAIN the depth camera mapped (`terrain`, the
height under a sole placed there, `humanoid.scan`): a planted sole rests on
the mapped ground and a swinging one is above it, going up a flight or
down, so the planted foot is the one nearer the ground under it, by
`CLEAR_M`. The height moves only as the planted sole does, and the camera's
frames keep it honest (`scan.HeadScan`). ⚠ NEVER LAID OFF THE MAP: laid
off the ground under a landing sole, a footprint believed 6 cm up the
flight read the next tread, the height jumped a riser, and the walker it
fed stumbled. ⚠ NOT THE LOWER FOOT there: on a stair the lower is the
TRAILING one, lifting off its tread while the leading one carries the body,
and read as planted until it rose a riser past the other it lowered the
height a riser a step, and moved the pelvis back as it swung forward; going
down, the leading foot is lower long before it lands. ⚠ NOR A LOAD off the
legs' torques (`SelfModel.hand_force`'s way, at a sole): standing it read
215 N against a true 215, but walking a swinging leg's own torques read up
to 400 N and a planted one's went negative. ⚠ NOR THE IMU's velocity
against each foot's (the two hypotheses): its height drifted a metre in 8 s
on flat ground.

Nothing here reads the simulator's truth: the scan matcher corrects what slips
(`correct`, the `Navigator`'s `_set_pose`).
"""

import math
from collections import deque

import mujoco
import numpy as np

from pluggybot.humanoid import model as hm
from pluggybot.humanoid.arms import SelfModel, kept_value, value_back
from pluggybot.perception.imu import HeadingHold

#: The planted foot changes once the other sole is this much lower, m: a
#: swing foot lifts 5-10 cm walking, and both down differ by millimetres --
#: but a SHUFFLE lifts it under a centimetre: at 1 cm the first stride of a
#: short step was read as the planted foot moving, 4.3 cm of 13.6 lost, and
#: a sideways walk 21 % short (7 % at 3 mm, forward and turning unchanged;
#: #525). Swapped between two feet both down, nothing more is lost than the
#: tick it swaps on, which only `StanceOdometry.exact` counts.
SWAP_M = 0.003
#: ...or, where the ground under the soles differs by more than `STEP_M`
#: (a stair's riser, not a floor's unevenness), once the other is this much
#: nearer the ground under it, m. ⚠ NOT ON ONE FLOOR: there both soles
#: read about 0 in double support, and swapping on the map's centimetre of
#: noise read a walk 10 % short where the lower-foot rule read it 2.5 %.
CLEAR_M, STEP_M = 0.01, 0.05
#: BOTH SOLES PLANTED (#740, `PlantedRun`): the other sole's lowest corner
#: within `DOWN_M` of the planted one's, either way (`apart`), m, and STILL:
#: every reading of the window within `STILL_M` of the others, m -- a foot
#: landing or lifting moves it. ⚠ THE LOWEST CORNERS, NEVER THE MIDDLES THE
#: SWAP COMPARES ON ONE FLOOR: a lifted foot's middle reads no higher than the
#: other's where the other stands on its toes. ⚠ Two soles truly down read up
#: to 5.6 mm apart (a stance's offset in the model of itself): such a settle
#: is held until its reading settles (SimNotes, "The step's hand-back once its
#: soles are planted").
DOWN_M, STILL_M = 0.004, 0.003
#: ...and FLAT ENOUGH: neither sole's four corners spread over more than this
#: of height, m (`spread`) -- one on its toes or an edge. ⚠ THE HEIGHTS ALONE
#: MISS #740'S OWN FALL: the left foot hung 1-2 mm up at 0 N while the right
#: carried the robot on its toes, its corners 16-21 mm apart, and the corners'
#: heights read level and still. ⚠ A sole a few degrees on an edge, loaded and
#: still, is no hazard: it reads under this.
SPREAD_M = 0.015
#: A sole lies flat when its up is within this of the world's (cos of 3
#: deg): only then is its footprint the ground's (`felt`).
FLAT_COS = math.cos(math.radians(3.0))
#: A sole box's four bottom corners, in its half-extents. The planted sole
#: is followed by the one that was lowest -- the one on the ground -- since
#: its middle travels 2-3 cm a step as it rolls heel to toe: read off the
#: middle, a walk read 20 % short where the planted foot changed late.
CORNERS = np.array([[a, b, -1.0] for a in (-1.0, 1.0) for b in (-1.0, 1.0)])
#: ...but under `exact` by the corner nearest its CENTRE OF PRESSURE, where
#: its ankle's two drivers' torques place the floor's push (`_centre`): a flat
#: sole's corners lie within 0.15 mm of each other and the model of itself
#: reads them 0.8 mm off, so the lowest was another corner on 60 % of ticks,
#: and the sole turns on the floor about the loaded one -- read as the pelvis
#: moving, 0.6 % of the way across, to the right (SimNotes, "The sole turns
#: about its loaded corner").
ANKLES = ("ankle_pitch", "ankle_roll")
#: ...under the body's weight with the other sole up past `SWAP_M`; with both
#: down, the load each bears unknown, the corner nearest the line the centre
#: moves along as its load goes from the whole weight down to this share of it:
#: taken as half the weight, a fast turn in place read 3x the lowest corner's
#: error (one sole bore a tenth); 0.02-0.1 read alike.
LIGHT = 0.05


class PlantedRun:
  """Whether both soles have read PLANTED for its last `steps` readings
  (#740), a reading at a time -- the odometry's `apart` and `spread` as each
  physics step finds them (it ticks every `ODO_S`, so 0.1 s is ten of its
  readings, each read five times): every `apart` within `DOWN_M` either
  way -- below, the
  planted foot is the one lifting, before the swap moves to the other --
  and all within `STILL_M` of each other, since a foot landing or lifting
  moves it; every `spread` within `SPREAD_M`. ⚠ A WINDOW, NEVER THE RUN
  SINCE IT BEGAN: a reading drifting a few mm as both soles settle would
  start a run again late, and hold about four times as many settles. None
  (no tick yet) reads nothing up."""

  def __init__(self, steps: int):
    self.window: deque = deque(maxlen=steps)

  def read(self, apart: float | None, spread: float | None = None) -> bool:
    self.window.append((apart, spread))
    if len(self.window) < self.window.maxlen:
      return False
    known = [a for a, _ in self.window if a is not None]
    tilts = [t for _, t in self.window if t is not None]
    return ((not known or (max(known) <= DOWN_M and min(known) >= -DOWN_M
                           and max(known) - min(known) <= STILL_M))
            and (not tilts or max(tilts) <= SPREAD_M))


class StanceOdometry:
  """The pelvis's (x, y) and heading, believed, from the IMU and the
  planted foot (module docstring)."""

  #: The instrument's switch (`scripts/long_flight.py --held`): False holds a
  #: planted sole's lowest corner under `exact` too, as before (`ANKLES`).
  held_by_torques = True

  def __init__(self, self_model: SelfModel, attitude, x: float = 0.0, y: float = 0.0,
               z: float | None = None, terrain=None, felt=None, ground_at=None,
               clock=None, settled=None, exact: bool = False):
    self.sm = self_model
    #: Its step's exact arithmetic (#837, under `sensors="cameras"` only:
    #: the LIDAR's matcher hides both faults, and fixing them there changes
    #: the deployed design): the planted corner's two places each laid
    #: through its own tick's heading -- laid through the later one, a pelvis
    #: turning over a planted sole read a move of its corner's offset per
    #: radian, a quarter turn in place 0.33 m -- and the tick the planted
    #: foot changes counted off the foot it leaves -- counted as nothing,
    #: every step lost a tick's move: 3.0-3.9 % of the way at every speed
    #: and arc on the bare floor (SimNotes, "The legs' two faults").
    self.exact = exact
    #: ...and the heading the held corner was last laid through (`exact`).
    self._laid: float | None = None
    #: ...and the corner of the planted sole its centre of pressure was
    #: nearest at its last tick (`exact`, `_centre`): None with no torques read.
    self._loaded: int | None = None
    #: Each sole's ankle drivers' places in `hm.JOINT_NAMES`, their joints in
    #: the model of itself, and the body's weight, N: read at the first torques.
    self._ankles: tuple | None = None
    self.att = attitude
    self.x, self.y = float(x), float(y)
    #: The pelvis's height, m, over the floor it booted on: None until the
    #: first tick reads it off the soles (both on that floor).
    self.z = None if z is None else float(z)
    #: The ground under a sole placed at (x, y) facing `yaw`, m, as the robot
    #: mapped it (None where it has not seen it): `terrain(x, y, yaw)`; and
    #: where the planted sole is each tick, told to the map that keeps it
    #: (`felt(x, y, z, yaw)`, `scan.HeadScan.feel`).
    self.terrain, self.felt = terrain, felt
    #: The mapped ground at a point, m, or None (`ground_at(x, y)`,
    #: `scan.HeadScan.ground_at`): which of a planted sole's corners is on
    #: it (`_contact`).
    self.ground_at = ground_at
    #: Its heading's offset from the IMU's own: the IMU starts where the
    #: body boots, and a correction moves this, never the filter's tilt; so
    #: does the hold (`_turn`).
    self.offset = 0.0
    #: The sim's clock, s, and the body's word that it has settled at rest
    #: (`clock()`, `settled()`): its heading held there (`imu.HeadingHold`,
    #: #593). With no clock the heading is the IMU's alone.
    self.clock, self.settled = clock, settled
    self.hold = HeadingHold()
    #: When the heading last ticked, and what the IMU's read then.
    self._heading_at: tuple[float, float] | None = None
    #: What corrections from outside its reckoning -- a scan match, a
    #: fixture's look (`correct`) -- have moved the belief by, summed: (x, y,
    #: heading). A walk measured by the legs alone takes it off
    #: (`HumanoidBody.step_routine`).
    self.corrected = np.zeros(3)
    self.foot: int | None = None
    self.last: np.ndarray | None = None
    #: The other sole's lowest corner over the planted one's, and the larger
    #: of the soles' corners' spreads, as its last tick read them, m
    #: (`PlantedRun`); None before its first tick.
    self.apart: float | None = None
    self.spread: float | None = None
    self.soles = self.sm.soles

  @property
  def yaw(self) -> float:
    return self.att.yaw() + self.offset

  def correct(self, x: float, y: float, yaw: float) -> None:
    """A scan match's or a fixture's word: here, facing so."""
    turn = math.remainder(yaw - self.yaw, 2 * math.pi)
    self.corrected += (float(x) - self.x, float(y) - self.y, turn)
    self.x, self.y = float(x), float(y)
    self.offset += turn
    if self._laid is not None:
      # ...a word on the heading turns the frame the held corner was laid
      # in, never the body: laid through the old heading, a correction read
      # as a move
      self._laid += turn

  def _soles(self, q: np.ndarray, gravity_b: np.ndarray) -> np.ndarray:
    """Each sole's bottom middle relative to the pelvis, in the pelvis's
    level frame (x along its heading, z up), m; and, kept for `step`, its
    four bottom corners so, and whether it lies flat."""
    sm = self.sm
    sm.pose(q, gravity_b)
    d = sm.d
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, d.qpos[3:7])
    r = rot.reshape(3, 3)
    yaw = math.atan2(r[1, 0], r[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    level = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    out, corners, flat = [], [], []
    for g in self.soles:
      mat, size = d.geom_xmat[g].reshape(3, 3), sm.m.geom_size[g]
      bottom = d.geom_xpos[g] - mat[:, 2] * size[2]
      out.append(level @ (bottom - d.qpos[0:3]))
      pts = d.geom_xpos[g] + (CORNERS * size) @ mat.T
      corners.append((pts - d.qpos[0:3]) @ level.T)
      flat.append(float(mat[2, 2]) > FLAT_COS)
    self.corners, self.flat = np.array(corners), np.array(flat)
    self.low = self.corners[:, :, 2].min(axis=1)
    return np.array(out)

  def _ground(self, soles: np.ndarray) -> np.ndarray | None:
    """The mapped ground under each sole, m, or None where either is not
    known: each sole put in the world through the belief."""
    if self.terrain is None or self.z is None:
      return None
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    out = []
    for sole in soles:
      g = self.terrain(self.x + c * sole[0] - s * sole[1],
                       self.y + s * sole[0] + c * sole[1], self.yaw)
      if g is None:
        return None
      out.append(g)
    return np.array(out)

  def step(self, q: np.ndarray, gravity_b: np.ndarray, tau: np.ndarray | None = None) -> None:
    """One tick: the joints as their drivers report them (`hm.JOINT_NAMES`
    order) and gravity in the trunk's frame (the IMU's filter); and the
    torques the drivers report, the same order, N*m (`exact`: `_centre`)."""
    self._turn()
    soles = self._soles(q, gravity_b)
    if self.z is None:
      self.z = -float(self.low.min())
    ground = self._ground(soles)
    if ground is not None and abs(ground[0] - ground[1]) > STEP_M:
      # Each sole's clearance over the ground under it, its lowest corner's.
      clear = self.z + self.low - ground
      near = int(np.argmin(clear))
      swap = self.foot is None or (near != self.foot
                                   and clear[self.foot] - clear[near] > CLEAR_M)
      lows = clear
    else:
      near = int(np.argmin(soles[:, 2]))
      swap = self.foot is None or (near != self.foot
                                   and soles[self.foot, 2] - soles[near, 2] > SWAP_M)
      lows = self.low
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    if self.exact:
      self._exact_step(swap, near, c, s)
    elif swap:
      self.foot, self.last = near, self.corners[near].copy()
    else:
      # The planted foot's corner on the ground moved back relative to the
      # pelvis: the pelvis moved on.
      k = self._contact(self.last)
      moved = self.corners[self.foot, k] - self.last[k]
      self.last = self.corners[self.foot].copy()
      self.x -= c * moved[0] - s * moved[1]
      self.y -= s * moved[0] + c * moved[1]
      self.z -= moved[2]
    #: ...and the other sole's lowest corner over the planted one's, m: over
    #: the ground mapped under each where it differs by a riser; and the larger
    #: of the soles' corners' spreads of height, m, its tilt (`PlantedRun`)
    self.apart = float(lows[1 - self.foot] - lows[self.foot])
    self.spread = float(np.ptp(self.corners[:, :, 2], axis=1).max())
    if self.exact:
      self._loaded = self._centre(tau)
    if self.felt is not None and self.flat[self.foot]:
      sole = soles[self.foot]
      self.felt(self.x + c * sole[0] - s * sole[1], self.y + s * sole[0] + c * sole[1],
                self.z + self.low[self.foot], self.yaw)

  def _exact_step(self, swap: bool, near: int, c: float, s: float) -> None:
    """`step`'s move under `exact`: the held corner's place now, laid through
    the heading now, less its place at the last tick, laid through that
    tick's -- the foot it held then giving the move even on the tick it is
    left (it was planted the tick before) -- and then the foot changed."""
    if self.foot is not None and self.last is not None and self._laid is not None:
      k = self._contact(self.last)
      now, was = self.corners[self.foot, k], self.last[k]
      c0, s0 = math.cos(self._laid), math.sin(self._laid)
      self.x -= (c * now[0] - s * now[1]) - (c0 * was[0] - s0 * was[1])
      self.y -= (s * now[0] + c * now[1]) - (s0 * was[0] + c0 * was[1])
      if not swap:
        # ...the height as before: on a flight the foot left is the one
        # lifting off its tread
        self.z -= now[2] - was[2]
    if swap:
      self.foot = near
    self.last = self.corners[self.foot].copy()
    self._laid = math.atan2(s, c)

  def _centre(self, tau: np.ndarray | None) -> int | None:
    """The planted sole's corner nearest its centre of pressure, as this tick
    posed the model of itself: the point on the floor whose push straight up
    balances each ankle axis's torque, a.((p - o) x F) = -tau -- under the
    body's weight with the other sole up past `SWAP_M`; with both down, nearest
    the line it lies on for any load from the weight down to `LIGHT` of it.
    None with no torques."""
    if tau is None or not self.held_by_torques:
      return None
    m, d, f = self.sm.m, self.sm.d, self.foot
    if self._ankles is None:
      self._ankles = ([np.array([hm.JOINT_NAMES.index(f"{s}_{j}") for j in ANKLES]) for s in hm.SIDES],
                      [np.array([m.joint(f"{s}_{j}").id for j in ANKLES]) for s in hm.SIDES],
                      float(m.body_subtreemass[self.sm.root] * -m.opt.gravity[2]))
    at_q, at_j, weight = self._ankles
    ax, o = d.xaxis[at_j[f]], d.xanchor[at_j[f]]
    a = np.column_stack((-ax[:, 1], ax[:, 0]))
    # ...the centre lies at under + push / load: `under` where no torque puts
    # it, `push` the floor's moment about the ankle, N*m
    under = np.linalg.solve(a, ax[:, 0] * o[:, 1] - ax[:, 1] * o[:, 0])
    push = np.linalg.solve(a, -np.asarray(tau, dtype=float)[at_q[f]])
    near = under + push / weight
    way = push / (weight * LIGHT) - push / weight if self.apart <= SWAP_M else np.zeros(2)
    g = self.soles[f]
    pts = (d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, :2]
    run = float(way @ way)
    t = np.clip((pts - near) @ way / run, 0.0, 1.0) if run > 0.0 else np.zeros(4)
    return int(np.argmin(np.hypot(*(pts - near - t[:, None] * way).T)))

  def _contact(self, corners: np.ndarray) -> int:
    """Which of a planted sole's corners is on the ground: its lowest --
    unless the ground mapped under them differs by a riser, a sole tipped
    over a tread's edge, and then the one nearest the ground under it --
    and under `exact` the one nearest its centre of pressure (`_centre`). ⚠
    Stepping down off the landing, the planted sole tipped over its edge,
    its toe 10 cm below the landing its heel was on, and followed by the
    lowest corner, the height rose 9 cm as the body stepped down 10."""
    k = int(np.argmin(corners[:, 2]))
    if self.exact and self._loaded is not None:
      k = self._loaded
    if self.ground_at is None or self.z is None:
      return k
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    g = np.array([np.nan if (h := self.ground_at(self.x + c * p[0] - s * p[1],
                                                 self.y + s * p[0] + c * p[1])) is None else h
                  for p in corners])
    known = ~np.isnan(g)
    if known.sum() < 2 or np.ptp(g[known]) <= STEP_M:
      return k
    return int(np.argmin(np.where(known, np.abs(self.z + corners[:, 2] - g), np.inf)))

  def _turn(self) -> None:
    """The heading's tick: what the IMU turned since the last one, less the
    offset learned -- or, settled at rest, nothing (`imu.HeadingHold`) --
    moved into `offset`, the filter untouched."""
    if self.clock is None:
      return
    t, yaw = float(self.clock()), self.att.yaw()
    if self._heading_at is not None and t > self._heading_at[0]:
      dyaw = math.remainder(yaw - self._heading_at[1], 2 * math.pi)
      held = self.settled is not None and self.settled()
      self.offset += self.hold.turn(dyaw, t - self._heading_at[0], held) - dyaw
    self._heading_at = (t, yaw)

  def kept_state(self) -> dict:
    """Its reckoning for a restart (#345; served since #559): the pelvis it
    believes, the planted foot it counts from (`foot`, `last`), its
    heading's hold, and what corrections have moved it by (#717)."""
    return {"x": self.x, "y": self.y, "z": self.z, "offset": self.offset,
            "foot": self.foot, "last": kept_value(self.last),
            "hold": self.hold.kept_state(),
            "headingAt": None if self._heading_at is None else list(self._heading_at),
            # ...and what corrections have moved it by: what its knees' memory
            # is carried by the legs alone off (#717, `KneeMemory`)
            "corrected": [float(v) for v in self.corrected]} | (
              # ...and under `exact` the heading its held corner was laid through,
              # and the corner its centre of pressure was nearest
              {"laid": self._laid, "loaded": self._loaded} if self.exact else {})

  def restore_kept(self, state: dict) -> None:
    self.x, self.y, self.offset = state["x"], state["y"], state["offset"]
    self.z = state.get("z")
    self.foot, self.last = state.get("foot"), value_back(state.get("last"))
    # ...a save from before the hold (#593) learned nothing, and ticks anew
    if "hold" in state:
      self.hold.restore_kept(state["hold"])
    at = state.get("headingAt")
    self._heading_at = None if at is None else (float(at[0]), float(at[1]))
    # ...a save from before #717 kept no knees' memory either
    self.corrected = np.array(state.get("corrected", (0.0, 0.0, 0.0)), dtype=float)
    if self.exact:
      # ...a save without it (another arithmetic's) counts its next tick anew
      laid, loaded = state.get("laid"), state.get("loaded")
      self._laid = None if laid is None else float(laid)
      self._loaded = None if loaded is None else int(loaded)

