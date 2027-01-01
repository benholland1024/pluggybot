"""Where the walking humanoid is, from its own senses (issue #507, stage 4):
leg odometry for a biped. The heading is its IMU's (`perception.imu.
Attitude`, the gyro integrated, the tilt held to gravity), held while it
stands settled at rest (`imu.HeadingHold`, #593); the position
moves as the foot it stands on does not -- each tick, the planted sole's
place relative to the pelvis, in the pelvis's level frame, off the legs'
encoders through the robot's model of itself (`arms.SelfModel`); the pelvis
moved by what that place moved, the other way -- and under `exact`, once it stands
on both, the middle between the two soles does not (`BOTH_TICKS`). Which foot is
planted: the lower, levelled, once it is `SWAP_M` lower than the other (a
hysteresis).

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
legs' torques, tick by tick (`SelfModel.hand_force`'s way, at a sole):
standing it read 215 N against a true 215, but walking a swinging leg's own
torques read up to 400 N and a planted one's went negative -- under `exact`
the belief's foot in a step's walk and a sideways walk changes by load, held
`HEAVIER_TICKS`, the height's rule off there (a step's own count keeps it,
`HeightCount`). ⚠ NOR THE IMU's velocity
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
#: Under `exact`, while the walker is asked a sideways part or walks a step's
#: walk (`sideways`), the planted foot changes by LOAD alone, never by height: once the other sole
#: bears this share of the body's weight more than the held one, each sole's
#: push solved from its leg's six drivers' torques (`_bearing`), for this many
#: ticks running. ⚠ A sidestep's soles land on an edge: with both truly down
#: the model of itself read the landing one's middle 8 mm up, so the height's
#: `SWAP_M` held a foot already lifting and swinging -- a sidestep read 14 %
#: short (SimNotes, "A sidestep's planted foot"). ⚠ A swinging leg's own
#: torques read up to 500 N on one tick (50-70 N at the median): at 1 tick
#: the course's worst read 10.5 cm off; at 3, under 1 cm. A share of 0.1 and
#: of 0.2 read alike there.
HEAVIER, HEAVIER_TICKS = 0.2, 3
#: ...and a tick its load is not read (`_bearing`) keeps the held foot and the
#: count, this many ticks running; past them the height's rule decides again,
#: so a driver that stops replying never freezes the foot. ⚠ Not the height's
#: at once: it swapped straight back to the lifting foot, and the count began
#: again.
UNREAD_TICKS = 3
#: A leg whose Jacobian at its sole (its six dofs against the sole's wrench;
#: m and rad) has its smallest singular value under this is near straight:
#: its push along itself is what its torques cannot tell -- no reading
#: (`_bearing`, `UNREAD_TICKS`). The value goes about 0.14 times the knee's
#: bend, rad (0 straight), so this is a knee within about 0.12 rad of
#: straight. Half the smallest the bare-floor course saw: 0.0343 over 68,115
#: ticks of its steps' walks, 0.0518 standing (C85's `leg_sigma.py`).
LEG_SIGMA = 0.017
#: Under `exact`, once both soles have read planted this many ticks running (half
#: a second; `PlantedRun`) and lie flat, the count holds the MIDDLE between the
#: two, and no longer one corner of one (SimNotes, "Standing on both soles, the
#: middle between them"): the floor gives under a standing robot, its soles turn
#: and slide, and the held corner's own way over it read as the pelvis moving,
#: 4.1 cm a stand and 9.8 at most over 21 recorded ones, the middle's 1.5 and
#: 4.7. ⚠ Not a shorter time: at a fifth of it the rule acts in turns on the
#: spot too. Every tick it does not act on is counted as it was. On the walking
#: legs it acts as on the standing ones: on a walk's first 0.2 s, until a sole
#: lifts, and wherever both have then been down this long (17 and 90 of a
#: recorded day's 395 s, standing still).
BOTH_TICKS = 50
#: Each leg's joints' places in `hm.JOINT_NAMES` (`_bearing`).
LEG_Q = tuple(np.array([hm.JOINT_NAMES.index(f"{s}_{j}") for j in hm.LEG]) for s in hm.SIDES)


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


class HeightCount:
  """Under `exact`, a STEP's own count (`HumanoidBody._by_legs`): the stance
  reckoned on the belief's own ticks and drivers' replies, its planted foot
  told by HEIGHT alone (`SWAP_M`, `CLEAR_M`), never by load (`HEAVIER`), with
  its own held corners and the corner its centre of pressure was nearest;
  `ahead` what its moves have summed past the belief's, m, world frame (a
  correction moves neither). A step stops and reports by it, as the LIDAR
  robot's step does: the jobs' references and the robots' words
  (`body.STEP_DY_SHORT_M`) were made on that step, and a truthful step is
  #838's question for both bodies (SimNotes, "A step stops by the height's
  count")."""

  def __init__(self):
    self.foot: int | None = None
    self.last: np.ndarray | None = None
    self.loaded: int | None = None
    self.ahead = np.zeros(2)

  def kept_state(self) -> dict:
    return {"foot": self.foot, "last": kept_value(self.last), "loaded": self.loaded,
            "ahead": [float(v) for v in self.ahead]}

  def restore_kept(self, state: dict | None) -> None:
    """...a save without it (from before the count) counts afresh."""
    state = state or {}
    foot, loaded = state.get("foot"), state.get("loaded")
    self.foot = None if foot is None else int(foot)
    self.last = value_back(state.get("last"))
    self.loaded = None if loaded is None else int(loaded)
    self.ahead = np.array(state.get("ahead", (0.0, 0.0)), dtype=float)


class StanceOdometry:
  """The pelvis's (x, y) and heading, believed, from the IMU and the
  planted foot (module docstring)."""

  #: The instrument's switch (`scripts/long_flight.py --held`): False holds a
  #: planted sole's lowest corner under `exact` too, as before (`ANKLES`).
  held_by_torques = True
  #: ...and its other one: False holds a corner of one sole as it stands on both
  #: too, as before (`BOTH_TICKS`).
  held_by_middle = True

  def __init__(self, self_model: SelfModel, attitude, x: float = 0.0, y: float = 0.0,
               z: float | None = None, terrain=None, felt=None, ground_at=None,
               clock=None, settled=None, exact: bool = False, torque_top=None):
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
    #: ...and whether the walker walks a sideways ask or a step's walk
    #: (`HumanoidMission.step_walk`), its last strides in, the mission's word
    #: each step (`HumanoidMission._before_step`; `exact`: `HEAVIER`)
    self.sideways = False
    #: ...the ticks running the other sole has borne `HEAVIER` more than the
    #: held one; the ticks running its load has not been read (`UNREAD_TICKS`);
    #: and every tick a sideways walk's load could not be read (a reply at
    #: its range's end, or none), counted for an instrument
    self._heavier = 0
    self._unread_run = 0
    self.unread = 0
    #: Each driver's torque reply's range, N*m (`hm.JOINT_NAMES` order), or
    #: None: a reply at its end is no reading (`_bearing`).
    self.torque_top = None if torque_top is None else np.asarray(torque_top, dtype=float)
    #: Each leg's joints' dofs and its sole's body in the model of itself:
    #: read at the first load (`_bearing`).
    self._legs: list | None = None
    #: ...and both soles' corners as its last tick read them (`exact`: a change
    #: by load counts off the foot it takes)
    self._both: np.ndarray | None = None
    #: ...and a step's own count, by height (`exact` only)
    self.count = HeightCount()
    #: Whether both soles had read planted for `BOTH_TICKS` at its last tick
    #: (`exact`: the next one holds the middle between them), and the readings
    self.on_both = False
    self._both_run = PlantedRun(BOTH_TICKS)
    #: ...and how far the middle's count parted from the corner's in each such
    #: stand so far, summed, m, and in the one it is in (`by_middle_m`)
    self.parted_m, self._parting = 0.0, np.zeros(2)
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
    #: do the hold (`_turn`) and a drift taken back (`take_back`), which are no
    #: corrections: neither is in `corrected`.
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
    #: (`HumanoidBody.step_routine`), and the near memories forget by it: ⚠
    #: what its gyro ran on by, taken back as it stands, is never in it
    #: (`take_back` moves `offset` alone).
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

  @property
  def by_middle_m(self) -> float:
    """How far its count by the middle between its soles parted from the one by
    a corner, stand by stand, summed, m (`BOTH_TICKS`): 0.0 where it never held
    the middle."""
    return self.parted_m + float(np.hypot(*self._parting))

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

  def take_back(self, turn: float) -> None:
    """Its heading turned back, `turn` rad, by what its gyro ran on by while
    it stood (`HumanoidMission._walls_turn`): as the heading hold's share, no
    correction from outside (`corrected`), and the held corner's frame not
    told (`_laid`) -- the pelvis the drift swung round that corner swings
    back with it."""
    self.offset += turn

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
    held = self.foot
    if held is None:
      # ...a boot, or up from a fall: what its soles read before is no stand
      self._both_run.window.clear()
    near, swap, lows = self._by_height(soles, ground, held)
    height = near, swap
    taken = False
    if self.exact and self.sideways and self.foot is not None:
      # ...a sideways walk's by its load (`HEAVIER`), or the height's where
      # the load is not read
      by_load = self._by_load(tau)
      if by_load is not None:
        near, swap = by_load
        taken = swap
    else:
      self._heavier = self._unread_run = 0
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    if self.exact:
      count = self.count
      # ...a step's count by height (`HeightCount`), its move taken before the
      # belief's lays its own heading: where both hold one foot and the
      # belief's was not changed by load, nor held by the middle, the two moves
      # are one, summed as none
      moved = None
      if count.foot != held or taken or (self.on_both and not swap):
        moved = (0.0, 0.0)
        if count.foot is not None and count.last is not None and self._laid is not None:
          k = self._contact(count.last, count.loaded)
          moved = self._laid_move(self.corners[count.foot, k], count.last[k], c, s)
      x0, y0 = self.x, self.y
      self._exact_step(swap, near, c, s, taken)
      if moved is not None:
        count.ahead += (-moved[0] - (self.x - x0), -moved[1] - (self.y - y0))
      cnear, cswap = height if count.foot == held else self._by_height(soles, ground, count.foot)[:2]
      if cswap:
        count.foot = cnear
      count.last = self.corners[count.foot].copy()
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
      f = self.count.foot
      apart = float(lows[1 - f] - lows[f])
      self.count.loaded = self._loaded if f == self.foot else self._centre_at(tau, f, apart)
      # ...but both soles read planted (`PlantedRun`: a step's hand-back) by
      # the step's count's foot, as its stop and report are
      self.apart = apart
      if self.held_by_middle:
        on_both = self._both_run.read(self.apart, self.spread) and bool(self.flat.all())
        if self.on_both and not on_both:
          self.parted_m, self._parting = self.by_middle_m, np.zeros(2)
        self.on_both = on_both
    if self.felt is not None and self.flat[self.foot]:
      sole = soles[self.foot]
      self.felt(self.x + c * sole[0] - s * sole[1], self.y + s * sole[0] + c * sole[1],
                self.z + self.low[self.foot], self.yaw)

  def _exact_step(self, swap: bool, near: int, c: float, s: float, taken: bool = False) -> None:
    """`step`'s move under `exact`: the held corner's place now, laid through
    the heading now, less its place at the last tick, laid through that
    tick's -- the foot it held then giving the move even on the tick it is
    left (it was planted the tick before) -- and then the foot changed. But a
    change by load (`taken`, `HEAVIER`) counts its tick off the foot it takes,
    its lowest corner: that one has borne the weight `HEAVIER_TICKS` ticks,
    and the one it leaves may be lifting. Standing on both (`BOTH_TICKS`), the
    foot kept, the move is that of the middle between them; what it holds goes
    on beside it, and where a walk begins the corner counts again."""
    if self.foot is not None and self.last is not None and self._laid is not None:
      if taken and self._both is not None:
        k = int(np.argmin(self._both[near][:, 2]))
        now, was = self.corners[near, k], self._both[near][k]
      else:
        k = self._contact(self.last, self._loaded)
        now, was = self.corners[self.foot, k], self.last[k]
      dx, dy = self._laid_move(now, was, c, s)
      if self.on_both and not swap:
        mx, my = self._laid_move(self.corners.mean(axis=(0, 1)), self._both.mean(axis=(0, 1)), c, s)
        self._parting += (dx - mx, dy - my)
        dx, dy = mx, my
      self.x -= dx
      self.y -= dy
      if not swap:
        # ...the height as before: on a flight the foot left is the one
        # lifting off its tread
        self.z -= now[2] - was[2]
    if swap:
      self.foot = near
    self.last = self.corners[self.foot].copy()
    self._both = self.corners.copy()
    self._laid = math.atan2(s, c)

  def _laid_move(self, now: np.ndarray, was: np.ndarray, c: float, s: float) -> tuple[float, float]:
    """A held corner's move, world frame, m (`exact`): its place now laid
    through the heading now (`c`, `s`), less its place at the last tick laid
    through that tick's (`_laid`); the pelvis moved the other way."""
    c0, s0 = math.cos(self._laid), math.sin(self._laid)
    return ((c * now[0] - s * now[1]) - (c0 * was[0] - s0 * was[1]),
            (s * now[0] + c * now[1]) - (s0 * was[0] + c0 * was[1]))

  def _by_height(self, soles: np.ndarray, ground: np.ndarray | None,
                 foot: int | None) -> tuple[int, bool, np.ndarray]:
    """The planted foot by height, holding `foot`, as `step`'s (near, swap),
    and each sole's lowest corner the decision read, m: the other once it is
    `SWAP_M` lower -- or, where the ground mapped under the soles differs by a
    riser, `CLEAR_M` nearer the ground under it."""
    if ground is not None and abs(ground[0] - ground[1]) > STEP_M:
      # Each sole's clearance over the ground under it, its lowest corner's.
      clear = self.z + self.low - ground
      near = int(np.argmin(clear))
      return near, foot is None or (near != foot and clear[foot] - clear[near] > CLEAR_M), clear
    near = int(np.argmin(soles[:, 2]))
    return near, foot is None or (near != foot and soles[foot, 2] - soles[near, 2] > SWAP_M), self.low

  def _centre(self, tau: np.ndarray | None) -> int | None:
    """The planted sole's corner nearest its centre of pressure (`_centre_at`),
    the belief's planted foot's."""
    return self._centre_at(tau, self.foot, self.apart)

  def _centre_at(self, tau: np.ndarray | None, f: int, apart: float) -> int | None:
    """Sole `f`'s corner nearest its centre of pressure, as this tick posed
    the model of itself, the other sole `apart` m above it: the point on the
    floor whose push straight up balances each ankle axis's torque,
    a.((p - o) x F) = -tau -- under the body's weight with the other sole up
    past `SWAP_M`; with both down, nearest the line it lies on for any load
    from the weight down to `LIGHT` of it. None with no torques."""
    if tau is None or not self.held_by_torques:
      return None
    m, d = self.sm.m, self.sm.d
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
    way = push / (weight * LIGHT) - push / weight if apart <= SWAP_M else np.zeros(2)
    g = self.soles[f]
    pts = (d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, :2]
    run = float(way @ way)
    t = np.clip((pts - near) @ way / run, 0.0, 1.0) if run > 0.0 else np.zeros(4)
    return int(np.argmin(np.hypot(*(pts - near - t[:, None] * way).T)))

  def _by_load(self, tau: np.ndarray | None) -> tuple[int, bool] | None:
    """A sideways walk's planted foot (`HEAVIER`), as `step`'s (near, swap):
    the other once it has borne `HEAVIER` of the weight more than the held
    one `HEAVIER_TICKS` ticks running, else the held one -- held too, its
    count kept, where the load is not read this tick (`_bearing`; counted,
    `unread`), up to `UNREAD_TICKS` running; past them None."""
    push = self._bearing(tau)
    if push is None:
      self.unread += 1
      self._unread_run += 1
      if self._unread_run <= UNREAD_TICKS:
        return self.foot, False
      self._heavier = 0
      return None
    self._unread_run = 0
    held, other = self.foot, 1 - self.foot
    weight = float(self.sm.m.body_subtreemass[self.sm.root] * -self.sm.m.opt.gravity[2])
    self._heavier = self._heavier + 1 if push[other] - push[held] > HEAVIER * weight else 0
    if self._heavier < HEAVIER_TICKS:
      return held, False
    self._heavier = 0
    return other, True

  def _bearing(self, tau: np.ndarray | None) -> np.ndarray | None:
    """Each sole's push up from the floor, N, as this tick posed the model of
    itself: the wrench at its bottom middle that, with holding its leg still
    against its weight (`SelfModel._held`), its six drivers' torques balance,
    tau = held - J^T w. None with no torques, or one of a leg's at its reply's
    range (`torque_top`) or not a number, or a leg near straight
    (`LEG_SIGMA`): no reading."""
    if tau is None:
      return None
    tau = np.asarray(tau, dtype=float)
    for at_q in LEG_Q:
      t = tau[at_q]
      if not np.all(np.isfinite(t)) or (self.torque_top is not None
                                        and np.any(np.abs(t) >= self.torque_top[at_q])):
        return None
    sm = self.sm
    m, d = sm.m, sm.d
    if self._legs is None:
      self._legs = [(np.array([m.jnt_dofadr[m.joint(f"{s}_{j}").id] for j in hm.LEG]),
                     int(m.geom_bodyid[self.soles[i]])) for i, s in enumerate(hm.SIDES)]
    held = sm._held()
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    out = []
    for at_q, (at_v, body), g in zip(LEG_Q, self._legs, self.soles):
      p = d.geom_xpos[g] - d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][2]
      mujoco.mj_jac(m, d, jacp, jacr, p, body)
      jt = np.vstack((jacp, jacr))[:, at_v].T
      w, _, _, sv = np.linalg.lstsq(jt, held[at_v] - tau[at_q], rcond=None)
      if sv[-1] < LEG_SIGMA:
        return None
      out.append(float(w[2]))
    return np.array(out)

  def _contact(self, corners: np.ndarray, loaded: int | None = None) -> int:
    """Which of a planted sole's corners is on the ground: its lowest --
    unless the ground mapped under them differs by a riser, a sole tipped
    over a tread's edge, and then the one nearest the ground under it, put
    in the world through the belief (`HeightCount` reads it so too) --
    and under `exact` the one nearest its centre of pressure (`loaded`,
    `_centre`). ⚠
    Stepping down off the landing, the planted sole tipped over its edge,
    its toe 10 cm below the landing its heel was on, and followed by the
    lowest corner, the height rose 9 cm as the body stepped down 10."""
    k = int(np.argmin(corners[:, 2]))
    if self.exact and loaded is not None:
      k = loaded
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
              {"laid": self._laid, "loaded": self._loaded,
               # ...and a sideways walk's word and its count (`HEAVIER`)
               "sideways": bool(self.sideways), "heavier": self._heavier,
               "unreadRun": self._unread_run,
               "both": kept_value(self._both),
               # ...and whether it stands on both, and the readings that say so
               "onBoth": self.on_both, "bothRun": [list(r) for r in self._both_run.window],
               # ...and a step's own count (`HeightCount`)
               "count": self.count.kept_state()} if self.exact else {})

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
      self.sideways = bool(state.get("sideways", False))
      self._heavier = int(state.get("heavier", 0))
      self._unread_run = int(state.get("unreadRun", 0))
      self._both = value_back(state.get("both"))
      # ...a save from before it: no reading yet, its first half second a corner's
      self.on_both = bool(state.get("onBoth", False))
      self._both_run.window.clear()
      self._both_run.window.extend(tuple(r) for r in state.get("bothRun", ()))
      self.count.restore_kept(state.get("count"))

