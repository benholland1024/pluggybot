"""Getting about: the half of a robot's navigation no body owns (issue #387).

A robot's map of the floor, the LIDAR that builds it, the scan matcher that
keeps it true (issue #386), the planner, the drive to a goal round the
other robots and the words for why a drive gave up. The humanoid
(`humanoid/mission.py`, `HumanoidMission`) is a `Navigator` and supplies
what only a body can say:

  pose, _set_pose   where it believes it is, and a correction to that
  _nav_routine      one physics step at a forward speed and a yaw rate --
                    the body's own command, yielded (the tick contract)
  level, true_pose  the IMU's gate on the map, and the sim's own check
  _scan, maps       its scan, and whether one taken now is the map's
  _look_step, _contact_step   its own senses either side of the scan
  run               the blocking twin of `yield from`

...and its own MEASURED sizes as class attributes (the planner's
inflation, the disc round another robot, the front stop, the corridor the
peer channel watches). The defaults are the rover's, measured on it
(#376 deleted it; `rover-final`); a body overrides them with its own.
"""

import collections
import math
import time

import numpy as np
from scipy import ndimage

from pluggybot.behavior.navigation import (
  BACKOFF_TIME, FRONT_STOP_RANGE, W_SPIN, drive_toward, path_to_waypoints,
)
from pluggybot.body import SEAT_HELD_M, KeepClear, nearest_by_seat, plugged_among
from pluggybot.control import square_up_routine, wrap_angle
from pluggybot.mapping import optimistic
from pluggybot.mapping.astar import HALO_CELLS, astar, nearest_traversable
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH, traversable_mask
from pluggybot.mapping.occupancy_grid import GRAZE_M, OccupancyGrid
from pluggybot.mapping.scan_match import ACCEPTED, REFUSED, ScanMatcher
from pluggybot.perception.lidar import LIDAR_ORIGIN, LIDAR_PERIOD, Lidar, Scan, robot_geoms
from pluggybot.robot import FIRST, RobotHandle
from pluggybot.tick import MissionAborted, Routine

#: WHICH SENSES FEED THE ROBOT (#837; docs/SimNotes.md, "The switch: a
#: robot with no LIDAR feeding it"): "lidar", today's stack and the default
#: everywhere, or "cameras", where no LIDAR reading reaches anything the
#: robot believes or does. One definition, set through `body.body_for`.
SENSORS = ("lidar", "cameras")


class SensorAbsent(RuntimeError):
  """A reading asked of a sensor that feeds nothing in this robot: never an
  `AttributeError`, so neither `getattr(x, name, default)` nor `hasattr`
  can turn a reader somebody forgot into a quiet default."""


class NoSensor:
  """Where a part that feeds nothing would be (`Navigator.lidar` under
  "cameras"): every attribute asked of it raises `SensorAbsent`."""

  def __init__(self, part: str, why: str) -> None:
    object.__setattr__(self, "_said", f"no {part} feeds this robot ({why})")

  def __getattr__(self, name: str):
    if name.startswith("__"):
      # ...Python's own protocols (copy, pickle) ask as they always do
      raise AttributeError(name)
    raise SensorAbsent(f"{object.__getattribute__(self, '_said')}: `{name}` read")

  def __setattr__(self, name: str, value) -> None:
    raise SensorAbsent(f"{object.__getattribute__(self, '_said')}: `{name}` set")


def gave_up(rec: dict, peer: str = "the other robot") -> str:
  """Why a drive gave up (`Navigator.last_drive`), as the clause every
  failure line that follows one ends with (issue #350). `peer` names the
  robot a `peer` cause was about -- the lifecycle knows names, the mission
  only poses."""
  why = rec["why"]
  kept = rec.get("standIn")
  if kept:
    # ...the map's doing, never "no route" (#700; SimNotes, "Where a walk
    # ends by a wall"): "nearer than" only inside the keep-off `drive_to`'s
    # text states (`keepM`) -- its lattice keeps a goal off up to a cell more
    near = ("nearer than a walk keeps" if round(kept["solidM"], 2) < round(kept["keepM"], 2)
            else "about as near as a walk keeps")
    kept = (f"the goal is {kept['solidM']:.2f} m from something the map holds solid, "
            f"{near}, and the robot stood {kept['standM']:.2f} m from it")
  if why == "no_route":
    cause = kept or "no route over the floor mapped so far"
  elif why == "stalled":
    cause = f"stalled, no progress for {STAGNATION_S:.0f} s"
  elif why == DRIVE_STOPPED:
    cause = "stopped by the robot's own interrupt"
  elif why == "peer":
    far, lies = rec.get("peerM"), rec.get("peerDown")
    # ...and one resting is never fallen (#387, #415; a humanoid rests
    # standing, #559), and a dead one is neither (#455)
    how = ("lying dead" if rec.get("peerDead") else "lying" if lies
           else "standing at rest" if rec.get("peerRests") else "")
    if far is None:
      cause = f"{peer} in the way"
    elif rec.get("peerAt") == "goal":
      cause = f"{peer} {how or 'standing'} {far:.1f} m from where it was going"
    else:
      cause = f"{peer}{' ' + how if how else ''} in the way, {far:.1f} m off"
  else:
    cause = "out of time" + (f": {kept}" if kept else "")
  return (f"the drive gave up {rec['shortM']:.1f} m short after "
          f"{rec['seconds']:.0f} s ({cause})")


def on_the_goal(nav, b: KeepClear, wx: float, wy: float) -> float | None:
  """How far off (wx, wy) the robot `b` is, if its disc in `nav`'s plans
  puts the goal out of reach (`Navigator.peer_on_the_goal`); else None.
  One test for the bay a wait holds out for and the robot it asks off it
  (`Navigator.ask_off`)."""
  d = math.hypot(b.x - wx, b.y - wy)
  return d if d < nav._cells(b) * nav.grid.resolution - CLOSE_ENOUGH_M else None


def off_cell(px, py, ex, ey, side):
  """How far (px, py) is from the nearest point of the map cell whose low
  corner is (ex, ey), `side` m a side: scalars or arrays alike (#700)."""
  return np.hypot(px - np.clip(px, ex, ex + side), py - np.clip(py, ey, ey + side))


def _way_m(start, way) -> float:
  """How long a way is, m: from `start` through its points."""
  pts = [start, *way]
  return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def footprint_middle(model, data, gids) -> tuple[float, float]:
  """The middle of the floor the geoms `gids` cover: their bounding
  circles, boxed. A humanoid lying straight has it at its pelvis, 3 cm
  from the middle of its own outline (#580)."""
  xy = data.geom_xpos[gids, :2]
  r = model.geom_rbound[gids][:, None]
  lo, hi = (xy - r).min(axis=0), (xy + r).max(axis=0)
  return float(lo[0] + hi[0]) / 2.0, float(lo[1] + hi[1]) / 2.0


#: A map cell's side, m: what a body's sizes in cells are counted in.
GRID_M = 0.05
#: How far round another robot's believed centre A* keeps this robot's
#: centre (issue #167): the map's own inflation (traversable_mask, 7 cells =
#: 0.35 m, the armed robot's swing) plus the other robot's half-diagonal
#: (0.15 m bare, 0.27 m armed) -- two armed robots passing at 0.62 m.
OTHER_ROBOT_CELLS = 12
#: ...and round a robot LYING ON THE FLOOR (issue #365), whose disc is taken
#: round the middle of its body (`footprint_centre`), not round anything it
#: reports. From there it reaches further than a standing robot does from
#: its own centre: MEASURED 0.32-0.33 m on its side, its front or its back
#: (its geoms' bounding circles; the mast lies along the floor), against a
#: standing robot's 0.27 m armed -- plus the same 0.35 m swing, 0.68 m.
DOWN_ROBOT_CELLS = 14
#: A stagnated drive with another robot this close to us or to the goal is
#: a robot in the way, and the drive WAITS this long before looking again --
#: unless it is lying down, which it will not stop doing for being waited
#: for (issue #365).
OTHER_NEAR_M = 1.2
OTHER_WAIT_S = 2.0
#: A ROBOT LYING DOWN TO REST IS ASKED TO MAKE WAY (issue #415; Ben's
#: decision, 2026-09-30). Resting by reflex is not down (#365), so a drive
#: waited on it or gave up at its disc, and it never moved: nothing told it
#: it was in the way, and #405's fixture day left the other robot stranded
#: at 7 % at the same doorway four times out of four. A drive whose way such
#: a robot cuts asks it to step off the way (`Body.ask_way`, the pair's
#: channel) and waits for it while it does -- this long at most from its
#: first yes, s, before it gives up as it did: 3x the slowest MEASURED
#: (`scripts/make_way_spike.py`, six doorways of the house), where the
#: stand-up and the walk aside took 6.7-8.9 s.
MAKE_WAY_WAIT_S = 30.0
#: A ROBOT FURTHER OFF THAN THIS IS PLANNED PAST WHEN ONLY ITS DISC CUTS
#: THE WAY (issue #455), m, and met by a later plan. A walk's plan took a
#: robot walking the hall, the one way into the workshop, as a wall, and
#: gave up at once 25 m from it: three in a row, at 10, 20 and 25 m, and
#: the other robot had moved on long before this one could get there. A
#: drive plans again every 2 s and walks at most 0.8 m between
#: (`navigation.V_MAX`), the other robot as far again: from here one coming
#: nearer is planned round, waited for or asked 1.4 m off at the least,
#: past a fallen humanoid's disc (1.20 m).
PAST_M = 3.0
#: WITH NO LIDAR A WAY ROUND A ROBOT RESTING ACROSS THE WAY, THROUGH FLOOR NOT
#: YET SEEN, IS NOT TAKEN BEFORE IT IS ASKED (#837, `_round_unseen`), m: the
#: way round this much longer than the way past it. Skirting one standing
#: robot's disc (0.65 m) in open floor adds (pi - 2) x 0.65 = 0.74 m at most,
#: about 1.0 m with the lattice's staircase: that is walked unasked. A way
#: round through another room adds metres. The LIDAR's map sees the way round
#: shut and asks; the D435's leaves the unseen floor open, and the walk went
#: round unasked (SimNotes, "The other robot by camera").
ROUND_M = 1.5
#: How often a drive looks at which other robots are lying down (issue
#: #365). A fall or a stand-up moves that robot's disc, and the plan is
#: made again at once rather than at the next 2 s replan: the depth camera
#: does not hold for a robot on the floor, so nothing else covers that
#: window. MEASURED without it, a robot knocked flat 0.5 m ahead just after
#: a replan was met by the LIDAR's 0.25 m stop, the driver's axle 0.18 m
#: from its body; with it the replan comes 0.04-0.1 s after the fall.
DOWN_CHECK_S = 0.1
#: How long a robot the LIDAR saw stays seen, s, of this robot's own scans
#: (`Navigator.seen_at`, `HubLifecycle.keep_clear`, #675): a standing or
#: walking robot seen is kept clear of at its body, out of sight at its
#: reported pose, often half a metre apart at the counter -- so a frame or
#: a few that miss it must not move its disc that far. MEASURED over the
#: issue's flights: within 4 m the band missed the other robot only behind
#: a wall or a door's frame, but for one single scan; in the storeroom's
#: open floor, never within 2 m (10,364 scans). Longer, a robot gone behind
#: a wall is still placed at its body: at most a second of its walk, 0.4 m.
SEEN_HOLD_S = 1.0
#: How close to the goal a stagnated drive counts as having arrived after
#: all -- the tolerance the bay approach then measures its way out of.
CLOSE_ENOUGH_M = 0.15
#: A drive with no progress toward its goal for this long has stagnated.
STAGNATION_S = 10.0
#: ...and its FIRST TURN to face its route is no stagnation (#406), for
#: `STAGNATION_S` at most: a body carrying a tool turns at most `W_CARRY`,
#: and walking from a whiteboard to the rack behind it, a half-turn took 9 s
#: of those 10 -- a stow after a drawing gave up "stalled" as it finished
#: turning. Aimed means within this; a body that never turns stalls 20 s
#: after it set out, never at its patience.
AIMED_RAD = math.radians(45.0)
#: A waypoint this near is reached and the next one steered for, m: a route
#: along a wall turns this far short of it (a body's front stop is bounded
#: by it, its `FRONT_STOP_RANGE`). It is a walk's last waypoint's, and each
#: of a step aside's; one before a walk's last is passed sooner, at its
#: body's `Navigator.WAYPOINT_PASSED_M` (#835), which only widens that bound.
WAYPOINT_REACHED_M = 0.08
#: WHY A DRIVE GAVE UP (issue #350), `Navigator.last_drive["why"]`, one of
#: four: the planner could not route to the goal over the floor mapped so
#: far (no plan at all, or only to a stand-in the robot then stood at --
#: where the map's keep-off round something solid took in the goal, the
#: record's `standIn` says so, and of a `timeout` there too, #700); no
#: progress for `STAGNATION_S` toward a goal the plan did reach; another
#: robot in the way or on the goal when it stopped; the time budget ran
#: out. The robot reads the cause back: "stopped 9.1 m short", with none,
#: was read as the pack running short, and both robots declined the lab.
DRIVE_GAVE_UP = ("no_route", "stalled", "peer", "timeout")
#: ...and the one way a drive ends that is not giving up (issue #381): its
#: caller's `stop` said so -- the robot's own hazard row, mid-walk. An abort,
#: never an error, and never said as one.
DRIVE_STOPPED = "interrupted"
#: How often a drive asks its `stop`, sim s: a walk is a safe point at every
#: step, and this is the latency of an interrupt against the cost of asking.
STOP_EVERY_S = 1.0
#: A stand-in plan's end this close means the drive reached all the floor
#: it could plan over -- a stagnation there is "no route", not a stall.
STAND_IN_REACHED_M = 0.5
#: THE MAP STILL GROWING IS PROGRESS (issue #381, a walk into the unknown):
#: this many more cells known -- free or wall, 1 m^2 at 5 cm -- since the
#: last progress restarts the stagnation clock, however the route's length
#: moved. Read every `MAP_LOOK_S`. MEASURED (`scripts/unknown_spike.py` at `quadruped-final`):
#: walking into new floor the map grows 800-1 850 cells a second; standing
#: still 20 s after arriving, by -5 to +195 -- this is 4x the worst.
MAP_GROWTH_CELLS = 400
MAP_LOOK_S = 1.0
#: ANOTHER ROBOT'S BODY IN THE WAY (issue #328), off the near-field depth
#: camera's peer channel (`DepthFrame.peers`): a peer point nearer than
#: this, inside the corridor this robot is about to drive through, holds
#: the drive still until it clears.
#:
#: The numbers are MEASURED, not chosen, on the rover (a body overrides
#: them): the corridor is the ROBOT, its widest parts then the tyres at
#: 0.150 m either side of centre and the fork prongs at 0.143, so 0.20 left
#: 50 mm and no more. The range is what the
#: camera can actually deliver: a peer's nearest point sits at about
#: (centre gap - 0.12) in this frame, so 0.60 m fires at a ~0.72 m gap
#: where the frame carries 300-600 points of it -- and it has to fire up
#: there, because below a ~0.4 m gap the peer's near face falls inside
#: `depth.MIN_Z` (0.28 m) and the camera stops seeing the thing it is
#: about to hit. The LIDAR's 0.25 m front stop is the floor under all of
#: this and is unchanged; it sees the mast alone (issue #316).
PEER_STOP_AHEAD_M = 0.60
PEER_STOP_HALF_M = 0.20
#: How long a sighting stays worth acting on: three frames at
#: `depth.PERIOD`. A hold that outlived the sighting would be a robot
#: standing still because something USED to be there, which is the mistake
#: the map makes and the reason the peer channel exists at all.
PEER_HOLD_S = 0.3
#: ⚠ AND THE HOLD IS AGAINST THE TRAVEL LEFT, NOT AGAINST THE CAMERA
#: (issue #328). A robot with 0.1 m still to drive cannot reach a peer
#: 0.5 m ahead, and holding for one is how a robot parked BESIDE the
#: charge bay stopped the other robot charging at all: measured, a peer
#: 0.50-0.56 m from the charge standoff took the approach from 96 s and a
#: dock to 201 s and none, because arriving at the standoff turns the
#: robot to face the rack and sweeps a body it will never travel into
#: through the corridor. So the drive holds only for a peer nearer than
#: what is left of the drive plus this: the robot's front face, which
#: rides 0.20 m ahead of the axle the points are measured from, and
#: 0.10 m of clearance behind it.
PEER_CLEARANCE_M = 0.30
#: A drive's LAST leg -- its final waypoint and the goal itself -- is a
#: terminal approach (`drive_toward(slow_radius=)`, navigation.py's rule),
#: tapering over this many metres. The path waypoints before it keep the
#: sweeping law. MEASURED (issue #277): a stow begun 13 cm from the bay's
#: standoff -- a procedure that fetches a tool, tries it where it stands
#: and stows it -- handed the plain law a goal closer than its overshoot
#: and orbited it, 690 deg of turning in 16 s; whether the stagnation cut
#: then landed inside `drive_to`'s 15 cm "close enough" was a coin the map
#: tossed, and the built-tool rail beside bay E turned it over.
ARRIVAL_SLOW_RADIUS = 0.25
FACING_TOLERANCE = math.radians(0.5)
#: How many of the belief's events a body keeps for the lifecycle to drain
#: (`Navigator.belief_events`): drained every physics step, so a few.
BELIEF_EVENTS_KEPT = 16
#: ⚠ A MAP THAT HAS REFUSED EVERY SCAN FOR THIS LONG IS SAID TO THE ROBOT,
#: sim s (issue #697; `Refusals`, the `refusing` belief event; the story is
#: Observatory.md's period). MEASURED (#690's lobby falls, the heading
#: right): standing 30 s after a get-up, a run lasted the whole 30 s in one
#: flight of 118.
REFUSED_TELL_S = 60.0
#: ⚠ ...AND ITS END (`matching`) ONLY ONCE THE MAP HAS TAKEN EVERY SCAN FOR
#: THIS LONG, sim s: on one fit among refusals the two lines alternate. A
#: right relocation's fits held 730 of 730 scans (the served body's own).
MATCHED_TELL_S = 5.0


class Refusals:
  """The run of scans the robot's map has refused (issue #697), and whether
  the robot was told of it. A run is every scan matched and refused
  (`scan_match.REFUSED`) since its first; any other scan breaks it -- one
  taken, one laid in unmatched, or one not matched at all, the robot not
  mapping (getting up, tipped past the gate) -- and only scans TAKEN
  (`scan_match.ACCEPTED`, a relocation's among them) for MATCHED_TELL_S
  running end what was told."""

  def __init__(self) -> None:
    #: Sim time of the run's first refusal, or None; whether the robot was
    #: told; and, told, the first scan of the run since taken, or None.
    self.since: float | None = None
    self.told = False
    self.fits_since: float | None = None

  def seen(self, t: float, why: str | None) -> str | None:
    """A scan at sim time `t` and its verdict (None: not matched), and the
    belief event it raises: `refusing` as a run first reaches
    REFUSED_TELL_S, `matching` once scans taken after it have run
    MATCHED_TELL_S, or None."""
    if why in REFUSED:
      self.since = t if self.since is None else self.since
      self.fits_since = None
      if not self.told and t - self.since >= REFUSED_TELL_S:
        self.told = True
        return "refusing"
      return None
    self.since = None
    if not self.told or why not in ACCEPTED:
      self.fits_since = None
      return None
    self.fits_since = t if self.fits_since is None else self.fits_since
    if t - self.fits_since >= MATCHED_TELL_S:
      self.told, self.fits_since = False, None
      return "matching"
    return None

  def forget(self) -> None:
    """The map that refused is gone (a true death, a stand-up, a station's
    fix that moves the belief): nothing of it to say."""
    self.since, self.told, self.fits_since = None, False, None

  def kept_state(self) -> dict:
    return {"since": self.since, "told": self.told, "fitsSince": self.fits_since}

  def restore_kept(self, state: dict | None) -> None:
    """...a save from before #697 had no run, and one whose map did not come
    back none of it: afresh."""
    state = state or {}
    since, fits = state.get("since"), state.get("fitsSince")
    self.since = None if since is None else float(since)
    self.told = bool(state.get("told", False))
    self.fits_since = None if fits is None else float(fits)


def wire_pose(p) -> dict:
  """A pose as the wire carries one (issue #476): metres and degrees,
  wrapped -- a death row's `at.pose`, a `drift` row's."""
  x, y, th = (float(v) for v in p)
  return {"x": round(x, 3), "y": round(y, 3),
          "yawDeg": round(math.degrees(math.atan2(math.sin(th), math.cos(th))), 1)}


class Navigator:
  """The map, the planner and the drive, over a body that says how it moves
  and where it believes it is (the module docstring). Not a body itself:
  `humanoid.mission.HumanoidMission` is, wrapped as a `Body`
  (`humanoid.body.HumanoidBody`)."""

  VIEW_PERIOD = 0.02       # s of sim time between viewer syncs
  #: The LIDAR's place on the body, from the pose point (x ahead, y left).
  LIDAR_ORIGIN = LIDAR_ORIGIN
  #: The front stop: a scan return this near, dead ahead, backs the body off.
  FRONT_STOP_RANGE = FRONT_STOP_RANGE
  #: ...at this speed, m/s, for `BACKOFF_TIME`.
  BACKOFF_V = 0.15
  #: A waypoint before a walk's last is passed this near, m, and the next one
  #: steered for (the last is reached at `WAYPOINT_REACHED_M`): no nearer than
  #: the body's turning radius, inside which the plain law overshoots a
  #: waypoint and swings the heading (#835). This is the rover's, which
  #: turned on the spot.
  WAYPOINT_PASSED_M = WAYPOINT_REACHED_M
  #: The map's obstacles grow by this many cells before the planner treats
  #: the body as a point (`traversable_mask`): its outermost geometry.
  INFLATION_CELLS = 7
  OTHER_ROBOT_CELLS = OTHER_ROBOT_CELLS
  DOWN_ROBOT_CELLS = DOWN_ROBOT_CELLS
  PEER_STOP_AHEAD_M = PEER_STOP_AHEAD_M
  PEER_STOP_HALF_M = PEER_STOP_HALF_M
  PEER_CLEARANCE_M = PEER_CLEARANCE_M
  FACING_TOLERANCE = FACING_TOLERANCE
  #: How long, s, this body has stood still inside a walk's own first
  #: command, waiting on something no drive is about -- the humanoid's
  #: hand-over, an arm's way home kept off another robot (#678,
  #: `HumanoidMission._arms_wait_routine`), held through the other robot's
  #: blocking run (#690, `HumanoidStepper.held`) -- which a drive counts
  #: against neither its patience nor its stagnation clock, as a stop's
  #: question; 0 for a body that never waits.
  held_s = 0.0
  #: How a drive's progress is read (`STAGNATION_S`): in a straight line to
  #: the goal, the rover's, or ALONG THE ROUTE it plans (issue #387): from
  #: the bedroom's corner the only way to the hall door walks 2.5 m round
  #: the divider first, away from the goal, and read in a straight line
  #: every such drive "stalled" at 10 s -- MEASURED, 21 in a row.
  PROGRESS_ALONG_ROUTE = False
  #: ...and a replan whose route is this much longer than the best seen is
  #: a NEW route, whose progress is read from where it starts, m.
  NEW_ROUTE_M = 0.5
  #: PLANS THROUGH FLOOR IT HAS NOT SEEN (issue #381, `mapping/optimistic.py`),
  #: at `UNKNOWN_COST` a metre, or -- the rover's -- through mapped floor only,
  #: aiming at a stand-in for anything off it.
  OPTIMISTIC = False
  UNKNOWN_COST = optimistic.UNKNOWN_COST
  #: ...and counts the map still growing as progress (`MAP_GROWTH_CELLS`).
  PROGRESS_MAP_GROWTH = False
  #: How far its cameras measure the floor it maps, m, with no LIDAR
  #: (`in_sight`): none here; the humanoid's D435 layer's reach.
  CAMERA_SIGHT_M = 0.0
  #: Which stack feeds it (`SENSORS`, #837), set by `__init__`; a navigator
  #: built round it (a test's `object.__new__`) senses with the LIDAR.
  sensors = "lidar"

  def __init__(self, model, data, handle: RobotHandle = FIRST,
               grid_bounds: tuple[float, float, float, float] = (-3, -3, 7, 7),
               viewer=None, realtime: bool = True, match: bool = True,
               lidar_seed: int | None = None, sensors: str = "lidar") -> None:
    if sensors not in SENSORS:
      raise ValueError(f"sensors {sensors!r}: one of {SENSORS}")
    #: Which senses feed it (`SENSORS`): under "cameras" no LIDAR exists to
    #: read (`NoSensor`), no matcher, and `_scan_step` takes no scan.
    self.sensors = sensors
    self.model, self.data = model, data
    #: WHICH ROBOT (issue #167): every element resolves through it.
    self.handle = handle
    self.viewer = viewer
    self.realtime = realtime
    self._next_sync = 0.0
    self._wall0 = time.time()
    # Callbacks run on EVERY physics step, whatever phase is driving. The
    # battery hooks in here: energy must drain in lockstep with the physics,
    # not per phase, or a long terminal creep is free.
    self.step_hooks: list = []
    #: ...and after every one of them, whenever one was hung (#749): where
    #: the world is saved (`continuation.Keeper`)
    self.last_hooks: list = []
    # ...its noise its robot's own unless the body is keyed (`senses.Noise`)
    self.lidar = (Lidar(model, site_name=handle.el("lidar"),
                        robot_body=handle.root, seed=lidar_seed)
                  if sensors == "lidar" else NoSensor("LIDAR", f"sensors={sensors!r}"))
    self._next_scan = 0.0
    # Bounds are per-WORLD (issue #6), from the generator's meta: a grid
    # sized for one room silently truncates every scan beyond its edge.
    gx0, gy0, gx1, gy1 = grid_bounds
    self.grid = OccupancyGrid(x_min=gx0, y_min=gy0, x_max=gx1, y_max=gy1,
                              resolution=GRID_M)
    #: Each scan aligned against the map before it is fused (issue #386);
    #: None flies on odometry alone, as every day did before it.
    self.matcher = (ScanMatcher(self.grid, origin=self.LIDAR_ORIGIN,
                                max_range=self.lidar.max_range)
                    if match and sensors == "lidar" else None)
    #: WHAT MOVED THE BELIEF OUTSIDE A MATCH, OR LOST IT (issue #476): the
    #: newest `belief_event` records, for the lifecycle to drain.
    self.belief_events: collections.deque = collections.deque(maxlen=BELIEF_EVENTS_KEPT)
    self._belief_seq = 0
    #: ...and the run of scans its map has refused, said at a minute (#697)
    self.refusals = Refusals()
    self.backoff_until = 0.0
    #: How the last `drive_to` ended (issue #350): `why` ("" arrived, else
    #: one of `DRIVE_GAVE_UP`), the goal, the seconds it took, how far short
    #: it stopped, and for a peer which body -- beside the robot (`here`)
    #: or at the goal, how far, where, and whether it lies down; for a
    #: `no_route` or a `timeout` at its stand-in by something the map holds,
    #: what kept it off (`standIn`, `_stood_off`, #700); for one whose way a
    #: doubting plan found, how far it leaned on old walls (`oldWall`,
    #: `_lean_on`). `gave_up` is its sentence.
    self.last_drive: dict | None = None
    #: Where the last plan aimed INSTEAD of the goal -- the nearest cell of
    #: this robot's own component, when the goal was off it -- or None.
    self._stand_in: tuple[float, float] | None = None
    #: ...and, where that was the map's doing, the low corner of the cell it
    #: held solid that kept the goal off (`_solid_by`, #700), or None.
    self._kept_by: tuple[float, float] | None = None
    self._floor = None                        # `_plan_to`'s floor, unmasked
    #: The marks' layer (`_plan_costs`): the marks it was worked out from,
    #: what they add to a cell's cost, the lattice cells they add to, and
    #: the marks' flat indices; None while there are none.
    self._marks_layer: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    #: The peer stop (issue #328): the last sighting in the corridor ahead
    #: -- how far off it was and when -- and how many times a drive has
    #: actually HELD for one. Episodes, not frames, and counted where the
    #: hold happens rather than where the sighting does: a robot that sees
    #: the other one while parked has not changed what it was doing, and
    #: "how often did this change anything" is the number that says
    #: whether any of it helps.
    self.peer_seen_m: float | None = None
    self.peer_seen_t = 0.0
    self.peer_holds = 0
    #: The newest scan's returns off another robot (issue #670): (when,
    #: bearings, ranges) -- what a step's own front stop reads, its way's
    #: own corridor; only a scan taken since its walk began, so nothing a
    #: restart drops is ever read.
    self.peer_returns: tuple[float, np.ndarray, np.ndarray] | None = None
    #: ...and its returns off the room at the head's height (#717,
    #: `Scan.over_*`), and where the sensor was (`Scan.origin`): what a step
    #: keeps off and a look's bow is judged against.
    self.over_returns: tuple[float, np.ndarray, np.ndarray, tuple | None] | None = None
    #: WHO THE LIDAR SAW (#675): when its newest scan was taken, sim s, and
    #: by each other robot's root the newest that returned points off it
    #: (`Scan.peer_roots`) -- what `seen_at` answers.
    self.scanned_t: float | None = None
    self.seen_t: dict[str, float] = {}
    self.step_count = 0
    #: THE STEP'S BOOKKEEPING AFTER ITS HOOKS (#749, `_after_step`): a
    #: routine that books its steps arms its own token as it yields one
    #: (`_booked_routine`), and from that step's hooks until it is booked the
    #: step is owed it -- what a save taken inside the hooks keeps, and a
    #: restore books (`book_owed`)
    self._booking: object | None = None
    self._owed = False
    self.collision_steps = 0
    #: This robot's geoms, root and subtree: what another robot's sensors
    #: attribute to it (issue #365).
    self.body_gids = np.array(sorted(robot_geoms(model, handle.root)),
                              dtype=np.int32)
    #: THE OTHER ROBOTS (issue #167): callables returning each one's believed
    #: (x, y), read at plan time so A* routes round a footprint the lidar
    #: may not have marked yet. What a robot may know of another over the
    #: network is its reported pose -- odometry is a work order's kind of
    #: fact, not a sensor's (TaskPattern.md §2) -- and that is what is read.
    #: A callable may answer a `KeepClear` instead: a robot lying still --
    #: fallen, resting or dead -- or one this robot's LIDAR sees, avoided
    #: round its body (issues #365, #455, #675, `HubLifecycle.keep_clear`).
    #: `_bodies` reads both.
    self.others: list = []
    #: ...and how one RESTING across this robot's way is asked to make way
    #: (issue #415, `Body.ask_way`): `(root, route) -> bool`, or None.
    self.ask_way = None

  def forget_map(self) -> None:
    """Everything this robot mapped, gone (issue #419: a true death): the
    grid back to unknown and the matcher with nothing to match against."""
    self.grid.grid[...] = 0.0
    self.refusals.forget()
    if self.matcher is not None:
      self.matcher.forget()

  # ---- what the body says --------------------------------------------------

  @property
  def pose(self) -> tuple[float, float, float]:
    """Where the body BELIEVES it is: (x, y, heading)."""
    raise NotImplementedError

  def _set_pose(self, x: float, y: float, theta: float) -> None:
    """Move the belief to a pose from outside the body's own reckoning (a
    scan match)."""
    raise NotImplementedError

  def true_pose(self) -> tuple[float, float, float]:
    """Where it IS, in `pose`'s terms, off the world."""
    raise NotImplementedError

  def level(self) -> bool:
    """Level enough for a scan to be a map of the room (issue #339)."""
    raise NotImplementedError

  def _planning_grid(self) -> np.ndarray:
    """The map the planner plans over, as log-odds: the LIDAR's grid here.
    A body that senses below its scan plane adds what it saw there (the
    humanoid's depth camera, `HumanoidMission._planning_grid`)."""
    return self.grid.grid

  def run(self, routine, name: str = ""):
    raise NotImplementedError

  # ---- the seam (issue #58) ------------------------------------------------

  def _on_step(self) -> None:
    self._owed, self._booking = self._booking is not None, None
    for hook in self.step_hooks:
      hook()
    for hook in self.last_hooks:
      hook()
    if self.viewer is not None:
      self._sync()

  def _sync(self) -> None:
    """Viewer tick, called from every physics step (decimated + paced)."""
    if self.data.time < self._next_sync:
      return
    self._next_sync = self.data.time + self.VIEW_PERIOD
    if not self.viewer.is_running():
      raise MissionAborted("viewer closed")
    self.viewer.sync()
    if self.realtime:
      ahead = self.data.time - (time.time() - self._wall0)
      if ahead > 0:
        time.sleep(min(ahead, 0.05))

  def footprint_centre(self) -> tuple[float, float]:
    """The middle of the floor this robot's body covers, off the TRUE
    geometry (`footprint_middle`). ⚠ Read to ACT, unlike `true_pose`, and
    only for a robot lying on the floor (issue #365) -- fallen, resting or
    dead, or stepping aside for the one that reads it (#455): what another
    robot keeps clear of, because a real one would see a robot-shaped lump
    there, and the one thing about a fallen robot its own odometry cannot
    say, nor two maps that disagree."""
    return footprint_middle(self.model, self.data, self.body_gids)

  def as_seen(self, wx: float, wy: float) -> tuple[float, float]:
    """A TRUE world point where this robot's own sensors would put it:
    seen from where it truly stands, placed through where it BELIEVES it
    stands -- what the map does with every scan. Its own drift then cancels
    out of anything it plans round (issue #365: the pair's drifts ran
    0.24-0.55 m, against 0.37 m of floor between a detour and a robot lying
    down). Reads `true_pose` to act, as a ray cast does: the geometry is
    the sensor's, the placement is the belief's."""
    tx, ty, tth = self.true_pose()
    bx, by, bth = self.pose
    dx, dy = wx - tx, wy - ty
    c, s = math.cos(bth - tth), math.sin(bth - tth)
    return bx + c * dx - s * dy, by + s * dx + c * dy

  def from_seen(self, wx: float, wy: float) -> tuple[float, float]:
    """`as_seen` undone (issue #455): a point in this robot's map back to
    the true world point -- where a way it planned runs in the world."""
    tx, ty, tth = self.true_pose()
    bx, by, bth = self.pose
    dx, dy = wx - bx, wy - by
    c, s = math.cos(tth - bth), math.sin(tth - bth)
    return tx + c * dx - s * dy, ty + s * dx + c * dy

  def truth_error(self) -> list[float]:
    """The belief minus the TRUE axle pose, (dx mm, dy mm, dyaw deg): what
    dead reckoning has drifted by, for a drift row or a search's record
    (issue #264)."""
    ax, ay, yaw = self.true_pose()
    bx, by, bth = self.pose
    dyaw = (bth - yaw + math.pi) % (2 * math.pi) - math.pi
    return [round(1000 * (bx - ax), 1), round(1000 * (by - ay), 1),
            round(math.degrees(dyaw), 2)]

  def _drive(self, seconds: float, v: float, w: float) -> None:
    return self.run(self._drive_routine(seconds, v, w))

  def _drive_routine(self, seconds: float, v: float, w: float) -> Routine:
    for _ in range(round(seconds / self.model.opt.timestep)):
      yield from self._nav_routine(v, w)

  def _nav_routine(self, v: float, w: float) -> Routine:
    """`_nav_step` as a routine: the step is the yield, the bookkeeping runs
    when the driver resumes -- after the step, as before."""
    yield from self._booked_routine((v, w))

  def _booked_routine(self, command) -> Routine:
    """One physics step of `command`, booked after its hooks (`_after_step`)
    when the driver resumes: every routine that books its steps steps them
    here (#749; Webserver.md). From the step's hooks until it is booked, the
    step is owed (`_owed`), and still owed where a stop or a close comes in
    at the yield (had the world gone on, this would have booked it; the
    wrappers that would have closed it say so, `forgo_owed`). ⚠ What comes
    in at a command not yet stepped takes back its own token alone: a stale
    one's close or collection never disarms another's."""
    mine = object()
    self._booking = mine
    try:
      yield command
    except BaseException:
      if self._booking is mine:
        self._booking = None
      raise
    self._after_step()

  def _after_step(self) -> None:
    self._owed = False
    self.step_count += 1
    self._look_step()
    self._scan_step()
    self._contact_step()

  def book_owed(self) -> bool:
    """The bookkeeping the step the world last stepped was owed after its
    hooks (`_booked_routine`), done now, once: what a restore does on the
    step it steps again, where the save was taken inside the hooks (#749;
    `continuation.restore`). True where it was owed."""
    if not self._owed:
      return False
    self._after_step()
    return True

  def _look_step(self) -> None:
    """What the body looks for through every manoeuvre, before the scan:
    nothing here; the rover watches for its rack's tag."""

  def _scan_step(self) -> None:
    """The LIDAR, at its own rate: the map (while it `maps`, matched) and
    the front stop's reflex."""
    # Scan on a TIME cadence at the part's real rate. The camera scanner ran
    # every 20 physics steps (50 Hz) because a depth render is free in sim; a
    # spinning mirror is not, and pretending otherwise would let the mapper
    # rely on data the hardware cannot deliver.
    if self.sensors != "lidar":
      # ...and with no LIDAR, none: the cameras' own slot is the body's
      # (`HumanoidMission._look_step`)
      return
    if self.data.time >= self._next_scan:
      self._next_scan = self.data.time + LIDAR_PERIOD
      # ⚠ ONE SCAN, TWO CONSUMERS WITH OPPOSITE NEEDS (issue #316). The MAP
      # must not contain another robot -- painted in and inflated, a robot
      # driving past walls in the robot it passed (issue #167) -- and the
      # REFLEX must, because the other robot is the only thing in the world
      # that moves. Excluding it from the scan silenced both, and the 0.25 m
      # stop that holds this robot off a wall, a doorpost and a bed was
      # blind to its pair: 9 `stuck` deaths in the seven days that found it.
      scan = self._scan()
      angles, ranges, peer_angles, peer_ranges, free_from, origin = scan[:6]
      self._sighted(scan, float(self.data.time))
      origin = self.LIDAR_ORIGIN if origin is None else origin
      if self.maps():
        m = self._match(angles, ranges, origin)
        if m is None or self.matcher.fuses(m):
          self.grid.update(self.pose, angles, ranges, self.lidar.max_range,
                           origin=origin, free_from=free_from, graze_m=GRAZE_M)
          if m is not None:
            self.matcher.fused(self.pose)
      elif self.matcher is not None:
        self.matcher.fuse_next()
        self._refused(None)
      if self.data.time >= self.backoff_until:
        all_angles = np.concatenate((angles, peer_angles))
        all_ranges = np.concatenate((ranges, peer_ranges))
        if self._front_blocked(all_angles, all_ranges):
          self.backoff_until = self.data.time + BACKOFF_TIME

  def _sighted(self, scan: Scan, t: float) -> None:
    """What a scan saw of the other robots, kept: its returns off them, for
    the front stop's and a step's (`peer_returns`, #316, #670), and whom
    they came off, by root (`seen_t`, #675) -- every scan's, and a look's
    (`HumanoidMission.look_round`, #678); and the room's at the head's
    height (`over_returns`, #717)."""
    self.peer_returns = (t, scan.peer_angles, scan.peer_ranges)
    if scan.over_angles is not None:
      self.over_returns = (t, scan.over_angles, scan.over_ranges, scan.origin)
    self.scanned_t = t
    for root in scan.peer_roots:
      self.seen_t[root] = t

  def _scan(self) -> Scan:
    """One scan, the map's and the other robots' apart (`Lidar.scan_split`):
    the LIDAR's level ring here. A body may lay its LIDAR's points flat
    instead (`HumanoidMission._scan`)."""
    return Scan(*self.lidar.scan_split(self.data))

  def maps(self) -> bool:
    """Whether a scan taken now goes into the map, matched: level (issue
    #339) here. A body that levels its scan through its IMU says its own
    (`HumanoidMission.maps`)."""
    return self.level()

  def _front_blocked(self, angles, ranges) -> bool:
    """The front stop's test, over one scan's bearings and ranges (the room
    and the other robots): a return inside `FRONT_STOP_RANGE` within 0.35
    rad of dead ahead."""
    front = ranges[np.abs(angles) < 0.35]
    # front can be EMPTY: those bearings may all be self-occluded (the
    # arm crosses the scan plane at some lift heights). No reading is not
    # a clear path -- hold course rather than inventing one.
    return bool(front.size and front.min() < self.FRONT_STOP_RANGE)

  def _contact_step(self) -> None:
    """The body's contacts, after the scan: nothing here; the rover
    counts its chassis's collisions."""

  def _match(self, angles, ranges, origin=None):
    """Align the scan with the map it is about to go into (issue #386) and
    move the belief to where the walls put it: the pose the map is laid
    through, the planner plans from and the other robot is told. The match,
    or None with no matcher."""
    if self.matcher is None:
      return None
    before = self.pose
    m = self.matcher.match(before, angles, ranges, origin)
    if m.accepted:
      self._set_pose(*m.pose)
      # ...and a wide search's jump is said (issue #476): onto a copy, it
      # is how a belief put right was lost again
      if m.why == "relocated":
        self.belief_event("relocated", before=before, inliers=m.inliers)
    self._refused(m.why)
    return m

  def _refused(self, why: str | None) -> None:
    """A scan's verdict (None: not matched) on the run of refusals, and
    the belief event it raises said (`Refusals`, issue #697)."""
    t = float(self.data.time)
    said = self.refusals.seen(t, why)
    if said == "refusing":
      self.belief_event(said, seconds=round(t - self.refusals.since, 1), verdict=why)
    elif said is not None:
      self.belief_event(said, verdict=why)

  def belief_event(self, why: str, before=None, **fields) -> dict:
    """A record of what just moved the belief, or lost it (issue #476), on
    `belief_events`: when, `why`, the belief `before` and `after`, the
    caller's `fields` and the TRUE pose -- the sim's own check, read back by
    nothing that decides."""
    self._belief_seq += 1
    rec = {"seq": self._belief_seq, "t": round(float(self.data.time), 3), "why": why,
           "before": wire_pose(self.pose if before is None else before),
           "after": wire_pose(self.pose), "truth": wire_pose(self.true_pose()), **fields}
    self.belief_events.append(rec)
    return rec

  def _spin(self) -> None:
    return self.run(self._spin_routine())

  def _spin_routine(self) -> Routine:
    """A 360 look-around: seeds the map (and tag sightings, via _nav_step)."""
    remaining = 2 * math.pi
    while remaining > 0:
      yield from self._nav_routine(0.0, W_SPIN)
      remaining -= W_SPIN * self.model.opt.timestep

  # ---- planning and driving ------------------------------------------------

  #: A plan asked for again this soon, for the same goal from within this of
  #: where the last was made, is that plan (s, m). MEASURED: at a stand-in
  #: (a goal off the plannable floor, the drive aimed at the nearest cell it
  #: could reach) the waypoints run out where the robot stands and the drive
  #: replanned EVERY STEP until its stagnation cut -- 4 190 plans in 90 s of
  #: a quadruped pair, 15 ms each; the map it planned over had not moved.
  #: The humanoid's drive did so too wherever its waypoints ran out short of
  #: the goal (#558, #559): 3 115 plans in 100 s of a pair, 23 ms each. ⚠ A
  #: plan the drive drops because the world moved -- another robot fell, lay
  #: down or got up, or a stop or a hold stood it still -- is made afresh
  #: (`drive_to_routine` drops the held one), never answered by the last.
  REPLAN_HOLD_S, REPLAN_MOVED_M = 0.5, 0.05
  _plan_memo = None
  #: The most old-wall cells a doubting plan's way of this drive crossed
  #: (`_lean_on`), or None where none found one.
  _old_way: int | None = None
  #: A drive's doubting plans running without coming nearer
  #: (`_plan_optimistic`): the count resets on a plan that finds a way with
  #: every wall as law, and where the belief stands `DOUBT_NEARER_M` nearer
  #: the goal, straight, than where the count last began (`_doubt_from`); the
  #: `DOUBT_RUN_MAX`th is refused, and the drive ends `no_route` with
  #: `doubtRun` in its record (`_doubt_bound`). Measured (#837, lane B, 84
  #: development walks): the longest run in a walk that arrived was 2, and
  #: s_park's 40 in a row led into a real wall one gap between its old copies
  #: at a time; counted by plans alone, a walk coming nearer through ground it
  #: doubts would have ended 10 s in (the review).
  DOUBT_RUN_MAX, DOUBT_NEARER_M = 5, 0.5
  _doubt_run = 0
  _doubt_from: float | None = None
  _doubt_bound: int | None = None
  #: A SECOND PLAN (`_second_way`) is taken over today's where it is cheaper by
  #: this, in the planner's own cost: a metre of mapped floor is 1, so it is
  #: 15 m of that, 7.5 m of floor never seen (`UNKNOWN_COST`), and 3.75 m of it
  #: while a mark stands (`optimistic.UNKNOWN_MARKED_COST`). Measured
  #: (#837; SimNotes, "The door its own map shuts"): over the 784 plans of a
  #: chain's half hour it saved 28.7 at the door its map had shut and 11.1 at
  #: most anywhere else, that one through a gap in a real wall, there for one
  #: plan.
  SECOND_SAVES = 15.0
  #: Does a way another robot's disc alone cuts end the plan there, so that its
  #: drive asks that robot aside (#415) before a second or a doubting plan goes
  #: round it? ⚠ True only while a drive with no LIDAR makes its own plan, until
  #: it has had a no (`drive_to_routine`): a step aside's plan and a find's
  #: first go round at once, for nobody asks for them.
  _ask_first = False
  #: The robot this one is stepping aside for, by its root, or None (#415; set by
  #: a body that makes way, `HumanoidWay`). A drive with no LIDAR whose way
  #: another robot's disc alone cuts lets that step end before it plans round
  #: anybody (`drive_to_routine`).
  making_way: str | None = None
  #: WHAT THE SECOND PLAN DID, for a flight's row (`Body.second_ways`, #837):
  #: [sim s, act] each time what a drive's plans go by turns to "second" (that
  #: plan taken) or "asked" (`_ask_first`), the first `SECOND_WAYS_KEPT`, and
  #: how many came after. Read by nothing that decides, and in no save.
  SECOND_WAYS_KEPT = 40
  second_ways: tuple = ()
  second_ways_more = 0
  #: ...and HOW MANY PLANS IT MADE OR HELD BACK ("second" or "asked"), whoever
  #: asked for them (`_plan_round`): a drive's, and those no drive notes above, a
  #: step aside's, a find's first and the way past another robot
  #: (`_route_past`); up to two for one ask, a robot further off than `PAST_M`
  #: planned past after it. ⚠ A row with neither this nor `second_ways` is one
  #: the second plan touched no plan of. A record like them: no robot reads it,
  #: no save and no wire has it.
  second_plans = 0
  #: WHERE A WALL MAY GO ON (`_end_tolls`, #837), for a flight's row too: how
  #: many plans that found a way had a tolled cell on their lattice, and how
  #: many of those ways crossed one: ways that PAID, never plans the toll
  #: turned. Read by nothing that decides.
  toll_plans: tuple[int, int] = (0, 0)
  _way_by: str | None = None           # what the last plan made goes by, "" neither

  def _plan_to(self, wx: float, wy: float) -> list[tuple[float, float]] | None:
    """A plan to the goal round every other robot -- or, where only the
    discs of robots further off than `PAST_M` cut the way, round the near
    ones alone: the far ones are met by a later plan (issue #455).
    `_plan_round` is one plan, and one asked for again within
    `REPLAN_HOLD_S` and `REPLAN_MOVED_M` is the last."""
    t = float(self.data.time)
    x, y, _ = self.pose
    memo = self._plan_memo
    if (memo is not None and memo[0] == (wx, wy) and t - memo[1] < self.REPLAN_HOLD_S
        and math.hypot(x - memo[2][0], y - memo[2][1]) < self.REPLAN_MOVED_M):
      self._stand_in, self._kept_by = memo[4], memo[5]
      return None if memo[3] is None else list(memo[3])
    planned = self._plan_near(wx, wy)
    self._plan_memo = ((wx, wy), t, (x, y), None if planned is None else list(planned),
                       self._stand_in, self._kept_by)
    return planned

  def _plan_near(self, wx: float, wy: float) -> list[tuple[float, float]] | None:
    """`_plan_to`'s plan, made."""
    planned = self._plan_round(wx, wy)
    if planned is None and self.others:
      px, py, _ = self.pose
      bodies = self._bodies()
      near = [b for b in bodies if math.hypot(b.x - px, b.y - py) <= PAST_M]
      if len(near) < len(bodies):
        # ...what the first try went by still said ("asked" there: no plan was
        # made round a far one), whatever this one goes by
        by = self._way_by
        planned = self._plan_round(wx, wy, near)
        self._way_by = self._way_by or by
    return planned

  def _plan_round(self, wx: float, wy: float,
                  bodies: list[KeepClear] | None = None) -> list[tuple[float, float]] | None:
    """A* to the goal, or to its stand-in (below), round `bodies` -- every
    other robot, unless it is told which. The floor before they are masked
    out is kept (`_floor`) for `_route_cut_by_others`. `OPTIMISTIC` plans
    through the unknown too (`_plan_optimistic`)."""
    if self.OPTIMISTIC:
      planned = self._plan_optimistic(wx, wy, bodies)
      self.second_plans += bool(self._way_by)
      return planned
    self._floor = traversable_mask(self._planning_grid(), self.INFLATION_CELLS)
    trav = self._floor.copy()
    self._mask_others(trav, bodies)
    self._stand_in = self._kept_by = None
    rows, cols = trav.shape
    # The halo escape, shared with `navigation.plan` since issue #92 -- this
    # inline version is where the idea was born, and exploration's planner
    # not having it is what let a sealed-in robot declare the house mapped.
    start = self._escape_from(
      trav, self._floor, self.grid.world_to_cell(self.pose[0], self.pose[1]),
      self._escape_cells(bodies), HALO_CELLS)
    if start is None:
      return None
    goal = self.grid.world_to_cell(wx, wy)
    goal = (min(max(goal[0], 0), cols - 1), min(max(goal[1], 0), rows - 1))
    if not trav[goal[1], goal[0]]:
      # The goal sits in unknown or inflated space. Plan to the nearest
      # cell OF THIS ROBOT'S OWN COMPONENT instead -- the 4-connected
      # component its start cell is in, `astar`'s own neighbourhood:
      # driving there grows the map toward the goal, and the next replan
      # gets closer. (A blind greedy advance was tried first and measured
      # awful: it rammed the floor-box's reflex zone forever, ignoring the
      # very map it was building.)
      # ⚠ OWN COMPONENT, not the nearest free cell anywhere (issue #298):
      # the bedroom seen through its doorway leaves one-cell islands of
      # free space near whiteboard_b, the island nearest the board's use
      # pose was one cell nearer than the reachable wedge beside it,
      # `astar` answered None and the drive gave up in 0 s -- the board
      # paid nobody in 30 deployed hours, and never did in a single-robot
      # flight. ⚠ A TRAVERSABLE goal in another component still plans
      # None, deliberately: that is a frontier behind the other robot, and
      # explore's strike logic counts on the drive stepping nothing
      # (`test_explore_does_not_spin_when_the_other_robot_blocks_...`).
      labels, _ = ndimage.label(trav)
      ys, xs = np.nonzero(labels == labels[start[1], start[0]])
      if len(xs) == 0:
        return None
      d2 = (xs - goal[0]) ** 2 + (ys - goal[1]) ** 2
      k = int(np.argmin(d2))
      goal = (int(xs[k]), int(ys[k]))
      self._stand_in = self.grid.cell_to_world(*goal)
    path = astar(trav, start, goal)
    return None if path is None else path_to_waypoints(self.grid, path)

  def _plan_optimistic(self, wx: float, wy: float,
                       bodies: list[KeepClear] | None = None) -> list[tuple[float, float]] | None:
    """`_plan_round` through the floor it has not seen as well as the floor
    it has (issue #381): the lattice route of `mapping/optimistic.py`, the
    other robots' discs taken out of it as they are out of A*'s, the
    stand-in for a goal inside a wall's inflation, and no plan at all for
    a goal the walls it has seen shut it off from -- unless a second plan
    (`_second_way`, which may also be the cheaper of the two) or, failing
    that, a doubting one (`_doubted_costs`) finds one; neither goes round
    another robot its drive has yet to ask aside (`_ask_first`). `_floor` is
    the map's floor before the discs, as `_plan_round` keeps it, or the second
    plan's where neither it nor today's finds a way. The cells its body marks
    (`_marked`) are priced as a doubting plan prices an old wall, and floor
    never seen is dearer while one is, for today's plan and the second alike
    (`_marks_price`)."""
    planning = self._planning_grid()
    cost, dear = self._plan_costs(planning)
    self._floor = np.isfinite(cost)
    self._stand_in = self._kept_by = None
    self._way_by = ""
    tolls = self._end_tolls(planning)     # ...the same for every plan of the three
    law, cells, stand_in = self._lattice_route(cost, self._floor, wx, wy, bodies,
                                               dear=dear, tolls=tolls)
    ask = cells is None and self._ask_first and bool(self.others)
    if ask and self._route_cut_by_others(wx, wy):
      self._way_by = "asked"            # another robot's disc alone cuts it: it is asked first
      return None
    second = self._second_way(planning, law, cells, wx, wy, bodies, tolls)
    if cells is None and second is None:
      if ask and self._route_cut_by_others(wx, wy):
        self._way_by = "asked"          # ...or cuts the second plan's (`_floor`)
        return None
      # ...and once more, where the walls shut it off, doubting those its
      # body says a stale belief laid (`_doubted_costs`): ONE such plan, and
      # no more than `DOUBT_RUN_MAX` in a row
      doubted = self._doubted_costs(planning)
      if doubted is None:
        return None
      _, cells, stand_in = self._lattice_route(doubted, np.isfinite(doubted), wx, wy, bodies,
                                               tolls=tolls)
      if cells is None:
        return None
      near = math.hypot(wx - self.pose[0], wy - self.pose[1])
      if not self._doubt_run or near <= self._doubt_from - self.DOUBT_NEARER_M:
        self._doubt_run, self._doubt_from = 0, near
      self._doubt_run += 1
      if self._doubt_run >= self.DOUBT_RUN_MAX:
        self._doubt_bound = self._doubt_run
        return None
      self._lean_on(cells, law)
    elif cells is not None:
      self._doubt_run, self._doubt_from, self._doubt_bound = 0, None, None
    if second is not None:
      (cells, stand_in), self._way_by = second, "second"
    self._mark_tolls(tolls, cells)
    b = optimistic.BLOCK
    g, side = self.grid, self.grid.resolution * b
    pts = [(g.x_min + (cx + 0.5) * side, g.y_min + (cy + 0.5) * side)
           for cx, cy in cells]
    if stand_in:
      self._stand_in = pts[-1]
      self._kept_by = self._solid_by(planning, wx, wy, b)
    # every other cell, 0.2 m apart as A*'s every third, and always the end
    out = pts[2::2]
    if not out or out[-1] != pts[-1]:
      out.append(pts[-1])
    return out

  def _note_second(self, by: str) -> None:
    """A drive's plans go by something else now (`_way_by`): kept in
    `second_ways` where that is the second plan's doing."""
    if by and len(self.second_ways) < self.SECOND_WAYS_KEPT:
      self.second_ways += ([round(float(self.data.time), 3), by],)
    elif by:
      self.second_ways_more += 1

  def _lattice_route(self, cost: np.ndarray, floor: np.ndarray, wx: float, wy: float,
                     bodies: list[KeepClear] | None, *, dear: np.ndarray | None = None,
                     tolls: np.ndarray | None = None):
    """`_plan_optimistic`'s route over one map of costs, `floor` its cells
    a body passes before the discs, `dear` the lattice cells its search's
    bound leaves out (`optimistic.dearest_of`), `tolls` what a wall's unseen
    end costs more (`_end_tolls`): (the lattice, its cells from the start,
    whether the last is a stand-in), the cells None where there is none.
    ⚠ Both by name alone: a lattice each, of one shape, and by position a
    call could take one for the other."""
    masked = floor.copy()
    self._mask_others(masked, bodies)
    cost[~masked] = np.inf
    b = optimistic.BLOCK
    lattice, dearest = optimistic.coarsen(cost, b), None
    if dear is not None or tolls is not None:
      dearest = optimistic.dearest_of(lattice, dear)   # ...before the tolls are laid on
    if tolls is not None:
      lattice += tolls
    graph = optimistic.lattice_for(lattice.shape, self.grid.resolution * b)
    sx, sy = self.grid.world_to_cell(self.pose[0], self.pose[1])
    gx, gy = self.grid.world_to_cell(wx, wy)
    start, reach = (sx // b, sy // b), self._escape_cells(bodies)
    if reach:
      over = np.isfinite(optimistic.coarsen(np.where(floor, 1.0, np.inf), b))
      start = self._escape_from(np.isfinite(lattice), over, start,
                                -(-reach // b), optimistic.ESCAPE_CELLS)
      if start is None:
        return lattice, None, False
    cells, stand_in = optimistic.route(graph, lattice, start, (gx // b, gy // b),
                                       dearest=dearest)
    return lattice, cells, stand_in

  def _plan_costs(self, planning: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """What a metre through each cell of `planning` costs as its plain plan
    prices it -- `optimistic.map_costs`, and where its body marks cells
    (`_marked`, none a wall in `planning`) `optimistic.doubted_costs` over
    them, floor never seen ANYWHERE at `optimistic.UNKNOWN_MARKED_COST` --
    and the lattice cells a mark or its keep-off makes dear, None where
    none. The plan, the walks' estimates (`walks_m`) and a find's
    (`address_floor`, `_search_map`) all price through it; what a wall's
    unseen end costs (`_end_tolls`) a plan alone pays, on its lattice. The
    marks' layer (`optimistic.doubt_layer`) is worked out again only when the
    marks differ from those it was worked out from (`_layer_of`)."""
    unknown, layer = self._marks_price()
    cost = optimistic.map_costs(planning, self.INFLATION_CELLS, unknown)
    if layer is None:
      return cost, None
    cost += layer[1]
    return cost, layer[2]

  def _marks_price(self) -> tuple[float, tuple | None]:
    """What its body's marks (`_marked`) do to a plan's prices: (what a metre
    of floor never seen costs, the marks' layer (`_layer_of`)), `UNKNOWN_COST`
    and None where it marks nothing. ⚠ THE ONE PLACE both the plan and the
    second plan beside it (`_plan_costs`, `_second_costs`) read it: a second
    plan that priced either less looked cheaper than every way round a mark
    or round floor never seen, and was taken (SimNotes, "A price on floor
    never seen while a mark stands")."""
    marked = self._marked()
    if marked is None:
      self._marks_layer = None
      return self.UNKNOWN_COST, None
    self._marks_layer = self._layer_of(marked, self._marks_layer)
    return optimistic.UNKNOWN_MARKED_COST, self._marks_layer

  def _layer_of(self, marked: np.ndarray, layer: tuple | None) -> tuple:
    """The marks' layer for `marked` (`_marks_layer`): `layer` itself where
    it was worked out from these marks; where only some of its marks ended
    (a hit or floor seen: a frame's few), worked out again round those
    alone, in place; afresh where there is a new one (a fix) or none."""
    n, b = self.INFLATION_CELLS, optimistic.BLOCK
    if layer is not None and layer[0].shape == marked.shape:
      at = layer[3]                             # ...its marks' flat indices: read at them alone
      held = marked.ravel()[at]
      gone = at[~held]
      if np.count_nonzero(marked) == at.size - gone.size:   # ...and no new one
        if not gone.size:
          return layer
        rows, cols = marked.shape
        ys, xs = np.divmod(gone, cols)
        # ...every cell an ended mark's keep-off reached, out to whole lattice
        # cells, and round it every mark that may keep one of them off still
        y0, x0 = max(ys.min() - n, 0) // b * b, max(xs.min() - n, 0) // b * b
        y1 = min(-(-(ys.max() + n + 1) // b) * b, rows)
        x1 = min(-(-(xs.max() + n + 1) // b) * b, cols)
        ry, rx = max(y0 - n, 0), max(x0 - n, 0)
        part = optimistic.doubt_layer(marked[ry:min(y1 + n, rows), rx:min(x1 + n, cols)], n)
        _, add, dear, _ = layer
        add[y0:y1, x0:x1] = part[y0 - ry:y1 - ry, x0 - rx:x1 - rx]
        dear[y0 // b:-(-y1 // b), x0 // b:-(-x1 // b)] = optimistic.coarsen(add[y0:y1, x0:x1], b) > 0
        return marked, add, dear, at[held]
    add = optimistic.doubt_layer(marked, n)
    return marked, add, optimistic.coarsen(add, b) > 0, np.flatnonzero(marked)

  def _second_way(self, planning: np.ndarray, law: np.ndarray,
                  cells: list[tuple[int, int]] | None, wx: float, wy: float,
                  bodies: list[KeepClear] | None, tolls: np.ndarray | None = None,
                  ) -> tuple[list[tuple[int, int]], bool] | None:
    """The plan beside today's, `cells` over the lattice `law` (#837), over
    its body's second costs (`_second_costs`): (its cells, whether the last is
    a stand-in) where today's finds no way or this one is cheaper by
    `SECOND_SAVES`, else None and today's stands. Never made where today's
    costs under `SECOND_SAVES` over the straight line to the goal: no way
    could then save that. It keeps nothing from plan to plan: a lone cell that
    is a real wall is hit again as the robot nears it, and shuts the way (none
    is made while its map takes no hits, `HumanoidMission._second_costs`).
    Where neither finds a way `_floor` becomes its own: what another robot in
    a door only this plan opens cuts (`_route_cut_by_others`). ⚠ Its costs are
    weighed against today's, so its body prices them alike (`_marks_price`)."""
    side = self.grid.resolution * optimistic.BLOCK
    most = math.inf if cells is None else optimistic.way_cost(law, cells, side) - self.SECOND_SAVES
    if most < math.hypot(wx - self.pose[0], wy - self.pose[1]):
      return None
    costs = self._second_costs(planning)
    if costs is None:
      return None
    cost, dear = costs
    floor = np.isfinite(cost)
    lattice, way, stand_in = self._lattice_route(cost, floor, wx, wy, bodies,
                                                 dear=dear, tolls=tolls)
    if way is None:
      if cells is None:
        self._floor = floor
      return None
    return None if optimistic.way_cost(lattice, way, side) > most else (way, stand_in)

  def _end_tolls(self, planning: np.ndarray) -> np.ndarray | None:
    """What a plan pays more to pass where a wall seen may go on past its
    seen end (`optimistic.end_tolls`), a lattice cell; None where there is no
    such place, and for a body that pays none -- the LIDAR, never."""
    return None

  def _mark_tolls(self, tolls: np.ndarray | None, cells: list[tuple[int, int]]) -> None:
    """A plan with a tolled cell on its lattice, counted for a flight's row
    (`toll_plans`), and whether its way crosses one."""
    if tolls is None:
      return
    at = np.asarray(cells)
    laid, crossed = self.toll_plans
    self.toll_plans = (laid + 1, crossed + bool(tolls[at[:, 1], at[:, 0]].any()))

  def _second_costs(self, planning: np.ndarray) -> tuple[np.ndarray, np.ndarray | None] | None:
    """The costs `_second_way` plans over (`optimistic.second_costs`), and
    the lattice cells its search's bound leaves out, None for none, as
    `_plan_costs` answers; None for a body that makes no second plan -- the
    LIDAR's map, matched scan by scan, never."""
    return None

  def _doubted_costs(self, planning: np.ndarray) -> np.ndarray | None:
    """The costs a plan the walls shut off is made over once more, its
    body's walls it doubts as evidence and not law
    (`optimistic.doubted_costs`); None where it doubts none -- the LIDAR's
    map, matched scan by scan, never."""
    return None

  def _marked(self) -> np.ndarray | None:
    """The cells its map holds no wall in that its plans price as a
    doubting plan prices an old wall (`optimistic.doubted_costs`), or None
    -- the LIDAR's map, never."""
    return None

  def _lean_on(self, cells: list[tuple[int, int]], law: np.ndarray) -> None:
    """A doubting plan's way, counted for the walk's record (`oldWall`):
    its 10 cm lattice cells only old walls closed (`law` holds them shut),
    the most of any such way the drive took."""
    shut = sum(1 for cx, cy in cells if not np.isfinite(law[cy, cx]))
    self._old_way = max(self._old_way or 0, shut)

  def seen_floor_lattice(self, mask_others: bool = False) -> np.ndarray:
    """The planner's lattice (`mapping/optimistic.py`) over floor this robot
    has SEEN only -- each cell's cost, inf where no body passes and where
    nothing was seen -- with `mask_others`, the other robots' discs out of
    it too: where it may choose to stand (issues #404, #415), never a spot
    in the unknown, which is a walk into a wall it has not met."""
    planning = self._planning_grid()
    cost = optimistic.map_costs(planning, self.INFLATION_CELLS, self.UNKNOWN_COST)
    cost[planning >= FREE_THRESH] = np.inf
    if mask_others:
      floor = np.isfinite(cost)
      self._mask_others(floor)
      cost[~floor] = np.inf
    return optimistic.coarsen(cost, optimistic.BLOCK)

  def walk_field(self, lattice: np.ndarray, xy: tuple[float, float],
                 limit: float = np.inf, over: np.ndarray | None = None,
                 way: bool = False):
    """How far a walk from (x, y) is to every cell of `lattice`, m, over its
    costs -- the planner's own Dijkstra, from the cell nearest (x, y) a
    body could stand on; inf where none reaches within `limit`, and
    everywhere where there is no such cell. `over`, the same floor with no
    robot's disc taken out, starts a walk from where THIS robot stands out
    of a disc it stands in (`_escape_from`). With `way`, (that, each
    cell's predecessor on its walk -- flat lattice indices, negative at the
    start and where none reaches -- for `ways_m`)."""
    g, b = self.grid, optimistic.BLOCK
    rows, cols = lattice.shape
    cx, cy = g.world_to_cell(xy[0], xy[1])
    reach = self._escape_cells() if over is not None else 0
    src = self._escape_from(np.isfinite(lattice),
                            None if over is None else np.isfinite(over),
                            (cx // b, cy // b), -(-reach // b), optimistic.ESCAPE_CELLS)
    if src is None:
      field, pred = np.full(lattice.shape, np.inf), np.full(lattice.size, -9999)
    else:
      graph = optimistic.lattice_for(lattice.shape, g.resolution * b)
      graph.weigh(lattice)
      dist, pred = graph.search(src[1] * cols + src[0], limit=limit)
      field = dist.reshape(lattice.shape)
    return (field, pred) if way else field

  def ways_m(self, walk: tuple[np.ndarray, np.ndarray], cells: list[tuple[int, int]],
             planning: np.ndarray) -> list[float]:
    """How far the way `walk` (`walk_field`'s with `way`) found to each of
    the lattice `cells` ((ix, iy)) is, m: its steps back to the start each
    priced over `planning`'s `optimistic.map_costs` alone, floor never seen
    at `UNKNOWN_COST` -- what the cells its body marks add, on them and to
    that floor, left out -- as `Lattice.weigh` prices a step, and summed
    from the start as the search sums them; inf where none reaches. The
    marks choose a walk's way, never its length."""
    field, pred = walk
    b = optimistic.BLOCK
    plain = optimistic.coarsen(
      optimistic.map_costs(planning, self.INFLATION_CELLS, self.UNKNOWN_COST), b).ravel()
    cols = field.shape[1]
    cell_m = optimistic.lattice_for(field.shape, self.grid.resolution * b).cell_m
    out = []
    for ix, iy in cells:
      at = iy * cols + ix
      if not math.isfinite(field.flat[at]):
        out.append(math.inf)
        continue
      steps = []
      while pred[at] >= 0:
        steps.append((int(pred[at]), at))
        at = int(pred[at])
      total = 0.0
      for a, c in reversed(steps):
        (ay, ax), (cy, cx) = divmod(a, cols), divmod(c, cols)
        total += (plain[a] + plain[c]) * (0.5 * cell_m * math.hypot(cx - ax, cy - ay))
      out.append(float(total))
    return out

  def walks_m(self, goals: dict) -> dict:
    """How dear a walk to each of `goals` ({name: (x, y)}) is from where it
    believes it is, over its own map, as the planner prices it
    (`_plan_costs`): a price that RANKS, metres of floor where it marks
    nothing -- a metre of floor it has not seen counts `UNKNOWN_COST` (2),
    or `optimistic.UNKNOWN_MARKED_COST` (4) while any cell is marked, a
    cell its body marks an old wall's price, a lattice cell the dearest of
    its map cells: the walk it would take -- the other robots' discs left
    in, for they move, and what each wall's unseen end costs a plan that
    passes it (`_end_tolls`) left out; inf where no walk reaches one. Each
    goal's walk is the cheapest to a lattice cell within one of its own: a
    map laid a little askew puts a goal off the wall's face in the wall's
    inflation."""
    return self._walks(goals, False)

  def _walks(self, goals: dict, metres: bool) -> dict:
    """`walks_m`'s prices, or with `metres` `walk_m`'s lengths: each the
    way to the cell of its nine the price picks (`ways_m`; with no mark
    the price itself)."""
    if not goals:
      return {}
    b = optimistic.BLOCK
    planning = self._planning_grid()
    cost, dear = self._plan_costs(planning)
    metres = metres and dear is not None
    x, y, _ = self.pose
    walk = self.walk_field(optimistic.coarsen(cost, b), (x, y), way=metres)
    field = walk[0] if metres else walk

    def one(gx: float, gy: float) -> float:
      cx, cy = self.grid.world_to_cell(gx, gy)
      lx, ly = cx // b, cy // b
      if lx + 2 <= 0 or ly + 2 <= 0:
        return math.inf                   # ...past the low edges: no cell of its own
      x0, y0 = max(lx - 1, 0), max(ly - 1, 0)
      near = field[y0:ly + 2, x0:lx + 2]
      if not near.size:
        return math.inf
      if not metres:
        return float(near.min())
      iy, ix = divmod(int(np.argmin(near)), near.shape[1])
      return self.ways_m(walk, [(x0 + ix, y0 + iy)], planning)[0]
    return {n: one(*xy) for n, xy in goals.items()}

  def walk_m(self, wx: float, wy: float) -> float:
    """How far a walk to (wx, wy) is from where it believes it is, m: the
    way `walks_m` prices, its length with what the cells its body marks
    add left out (`ways_m`); the straight line where no walk reaches it."""
    walk = self._walks({0: (wx, wy)}, True)[0]
    return walk if math.isfinite(walk) else math.hypot(wx - self.pose[0], wy - self.pose[1])

  def nearest_by_walk(self, goals: dict) -> str | None:
    """Which of `goals` ({name: (x, y)}) is the cheapest walk from where it
    believes it is (`walks_m`, a price that ranks); where no walk reaches
    any, the nearest as the crow flies. None for no goals."""
    if not goals:
      return None
    x, y, _ = self.pose
    walks = self.walks_m(goals)
    return min(goals, key=lambda n: (walks[n], math.hypot(goals[n][0] - x, goals[n][1] - y)))

  def in_sight(self, wx: float, wy: float) -> bool:
    """Can one drive plan to (wx, wy): is it within the LIDAR's reach and
    on the map, its cell seen (free or not)? Beyond either, `_plan_to`
    aims at a stand-in, and the procedure verb goes by the house's route
    instead (issue #353, `steps._drive_to`). With no LIDAR its reach is
    the cameras' (`CAMERA_SIGHT_M`), and seen is what they measured: the
    floor in the map, an obstacle in the planner's (`_planning_at`)."""
    reach = self.lidar.max_range if self.sensors == "lidar" else self.CAMERA_SIGHT_M
    if math.hypot(wx - self.pose[0], wy - self.pose[1]) > reach:
      return False
    seen = self._planning_at(wx, wy) if self.sensors != "lidar" else self._grid_at(wx, wy)
    return seen is not None and bool(seen < FREE_THRESH or seen > OCC_THRESH)

  def _grid_at(self, x: float, y: float) -> float | None:
    """The map's log-odds at the cell (x, y) lies in; None off the grid."""
    cx, cy = self.grid.world_to_cell(x, y)
    rows, cols = self.grid.grid.shape
    if not (0 <= cx < cols and 0 <= cy < rows):
      return None
    return float(self.grid.grid[cy, cx])

  def _planning_at(self, x: float, y: float) -> float | None:
    """`_planning_grid` at the cell (x, y) lies in: the map's here; None
    off the grid."""
    return self._grid_at(x, y)

  def _route_cut_by_others(self, wx: float, wy: float) -> bool:
    """Would `_plan_to` have found a plan on the floor it last planned
    over, with no other robot masked out (issue #350)? Its own tests --
    a start cell, and the goal off the floor (a stand-in, which the start's
    component always offers) or in the start's component -- by labelling,
    never a second A*: a plan across the home loop is ~1.3 s of Python, on
    the physics thread, and this is asked of every drive that planned
    nothing beside another robot. `test_failure_words` holds it to a real
    plan."""
    trav, b, escape = self._floor, 1, HALO_CELLS
    if self.OPTIMISTIC:
      # ...on the planner's own lattice (`_plan_optimistic`), whose
      # components are its 4-connected ones
      b, escape, trav = optimistic.BLOCK, optimistic.ESCAPE_CELLS, self._lattice_floor()
    rows, cols = trav.shape
    sx, sy = self.grid.world_to_cell(self.pose[0], self.pose[1])
    start = nearest_traversable(trav, (sx // b, sy // b), radius=escape)
    if start is None:
      return False
    gx, gy = self.grid.world_to_cell(wx, wy)
    gx, gy = min(max(gx // b, 0), cols - 1), min(max(gy // b, 0), rows - 1)
    if not trav[gy, gx]:
      return True
    labels, _ = ndimage.label(trav)
    return bool(labels[gy, gx] == labels[start[1], start[0]])

  def drive_to(self, wx: float, wy: float, timeout: float = 90.0) -> bool:
    return self.run(self.drive_to_routine(wx, wy, timeout))

  def drive_to_routine(self, wx: float, wy: float, timeout: float = 90.0,
                       stop=None, beyond=()) -> Routine:
    """A*-navigate to a world point, arriving within 8 cm. Plans through
    known space only, targeting the reachable cell nearest the goal until
    the goal itself becomes reachable -- or, `OPTIMISTIC`, through the
    unknown as well. Gives up on stagnation (no progress toward the goal
    for `STAGNATION_S`). Why it gave up is `last_drive`.

    `timeout` is the walk's patience. `stop`, a callable, is asked every
    `STOP_EVERY_S` (issue #381): True ends the drive where it stands, as
    `DRIVE_STOPPED`. ⚠ It reads and never waits: the robot's own interrupt
    only says one is due, and its verb asks (#692). `beyond`, points, is
    where the way goes on past the goal without a plan -- a press's walk in
    (issue #455) -- and a robot asked off the way is asked off them too."""
    waypoints: list[tuple[float, float]] = []
    next_replan = 0.0
    holding = False                    # is this drive standing for a peer
    waiting = False                    # ...or waiting on one it stagnated by
    downs, next_downs = (), 0.0        # who lies down, `DOWN_CHECK_S`
    self._stand_in = self._kept_by = self._old_way = self._doubt_bound = self._doubt_from = None
    self._doubt_run = 0
    t0 = self.data.time
    best_dist = math.hypot(wx - self.pose[0], wy - self.pose[1])
    last_improve = t0
    next_stop = t0 + STOP_EVERY_S
    known = self._known_cells() if self.PROGRESS_MAP_GROWTH else 0
    next_look = t0 + MAP_LOOK_S
    # the robots asked to make way that said yes, and when first (#415)
    self._made_way = made_way = {}
    # ...and when a robot on the goal may next be asked (#439): the ask
    # plans a way past it, and a drive at its stand-in replans every step
    next_goal_ask = t0
    # ...and, with no LIDAR, when one a way round goes round may next be,
    # and who said no to it (`ROUND_M`)
    next_round_ask, refused_round = t0, set()
    # ...and when one whose disc alone cut the way would not make it, or could
    # not be asked: from then this drive's plans go round it (`_ask_first`)
    no_at = None
    went_by = ""                       # what its last plan went by (`_way_by`)
    aimed = False                      # has it faced its route yet (`AIMED_RAD`)
    held = self.held_s
    while True:
      if self.held_s != held:
        # ...its legs' hand-over stood it waiting (#678): neither its patience
        # nor its stagnation clock ran, and the world moved meanwhile
        took, held = self.held_s - held, self.held_s
        t0, last_improve = t0 + took, last_improve + took
        waypoints, self._plan_memo = [], None
      if self.data.time - t0 >= timeout:
        break
      dist = math.hypot(wx - self.pose[0], wy - self.pose[1])
      if dist < 0.08 and not waypoints:
        return self._drove(wx, wy, t0, "")
      if stop is not None and self.data.time >= next_stop:
        if stop():
          return self._drove(wx, wy, t0, DRIVE_STOPPED)
        next_stop = self.data.time + STOP_EVERY_S
      left = self._left(dist, waypoints, wx, wy)
      if self.PROGRESS_MAP_GROWTH and self.data.time >= next_look:
        next_look = self.data.time + MAP_LOOK_S
        now_known = self._known_cells()
        if now_known >= known + MAP_GROWTH_CELLS:
          known, last_improve = now_known, self.data.time
      if left < best_dist - 0.02:
        best_dist, last_improve = left, self.data.time
        waiting = False
      elif self.data.time - last_improve > STAGNATION_S:
        if self._other_in_the_way(wx, wy):
          # ANOTHER ROBOT IS WHERE THIS ONE NEEDS TO BE (issue #167). A
          # blocked route is a wait, not a failure: stand still, let it
          # move, look again -- bounded by `timeout`, which is the whole
          # of this robot's patience. Giving up here was measured: two
          # robots sent for the same bay, and the first to arrive reported
          # "no route" after 16 s with the other crossing its path. One
          # lying down to rest is asked to move first (#415): it would not
          # move for being waited on.
          self._ask_way(wx, wy, made_way, near=True, beyond=beyond)
          yield from self._drive_routine(OTHER_WAIT_S, 0.0, 0.0)
          last_improve = self.data.time
          waypoints = []
          waiting = True
          continue
        # stagnated: close enough, or fail -- and say which failure
        # ⚠ A BODY ON THE GOAL IS THE OTHER ROBOT'S, standing or LYING:
        # one lying down is never waited for (#365), and its disc turns
        # the goal into a stand-in that read as "no route" (#350 review)
        return self._drove(wx, wy, t0, (
          "" if dist < CLOSE_ENOUGH_M
          else "peer" if holding or self.peer_on_the_goal(wx, wy) is not None
          else "no_route" if self._at_stand_in() else "stalled"))
      peer_m = self.peer_sighting()
      if peer_m is not None and peer_m < dist + self.PEER_CLEARANCE_M:
        # ⚠ A ROBOT IS HELD FOR, NOT BACKED AWAY FROM (issue #328), and the
        # branch sits above the backoff for that reason. The wall reflex
        # reverses because a wall will still be there in a second and
        # reversing is what buys the room to plan round it; the other robot
        # is the one obstacle in this world that MOVES, so standing still
        # costs a second and solves it -- and the reverse is blind behind,
        # which is a poor thing to do near the only other thing that drives.
        # ⚠ ...AND ONLY FOR A BODY THIS DRIVE COULD REACH (`PEER_CLEARANCE_M`):
        # holding for one it stops short of is what took a charge from 96 s
        # to never.
        # Bounded by `timeout` like every other wait here, and the drive
        # stagnates honestly if the other robot never moves.
        if not holding:
          self.peer_holds += 1
          holding = True
        yield from self._nav_routine(0.0, 0.0)
        waypoints, self._plan_memo = [], None
        continue
      holding = False
      if self.data.time < self.backoff_until:
        if self.making_way is not None and self.sensors != "lidar":
          # ⚠ its step aside backs off by itself (`way._aside_blocked`): a
          # command of the walk's own would end it, as below
          yield from self._nav_routine(0.0, 0.0)
        else:
          yield from self._backoff_routine()
        waypoints = []
        continue
      if self.others and self.data.time >= next_downs:
        next_downs = self.data.time + DOWN_CHECK_S
        now_down = tuple((b.down, b.resting, b.dead, b.seen) for b in self._bodies())
        if now_down != downs:          # one fell, lay down, got up or died,
          # or came into sight or left it (#675) -- its disc moved: plan
          # round it now, never the plan held, and look again for one to ask
          downs, waypoints, self._plan_memo = now_down, [], None
          next_round_ask = self.data.time
      if self.data.time >= next_replan or not waypoints:
        next_replan = self.data.time + 2.0
        self._way_by = None
        self._ask_first = self.sensors != "lidar" and no_at is None
        try:
          planned = self._plan_to(wx, wy)
        finally:
          self._ask_first = False       # ⚠ this plan's alone, one that raised too: nothing yields between
        if self._way_by not in (None, went_by):   # None: the held plan, none made
          went_by = self._way_by
          self._note_second(went_by)
        if planned is None:
          # no known space at all -- unless it is the other robot's disc
          # that cut the route, which a plan without it tells apart
          cut = (dist >= CLOSE_ENOUGH_M and bool(self.others)
                 and self._route_cut_by_others(wx, wy))
          if cut and no_at != self.data.time and self._ask_way(wx, wy, made_way, beyond=beyond):
            # ...and one RESTING across the way is stepping off it (#415):
            # a wait, as for a robot that will move, until the plan finds
            # the way open or `MAKE_WAY_WAIT_S` has passed
            yield from self._drive_routine(OTHER_WAIT_S, 0.0, 0.0)
            last_improve = self.data.time
            waiting = True
            continue
          if cut and no_at is None and self.sensors != "lidar":
            if self.making_way is not None:
              # ⚠ ...but one making way itself, for the robot that cuts its way,
              # finishes that first (`ASIDE_BUDGET_S` at most), its own walk
              # waiting: planned round that robot, its first command ended the
              # step it had said yes to, and the two stood face to face in the
              # doorway until both walks ran out (7 starts of 11)
              yield from self._drive_routine(OTHER_WAIT_S, 0.0, 0.0)
              last_improve = self.data.time
              waiting = True
              continue
            # ...it will not, or cannot be asked: with no LIDAR, planned again
            # at once, round it, and nobody asked twice in one instant
            no_at, self._plan_memo, next_replan = self.data.time, None, 0.0
            next_round_ask = no_at + OTHER_WAIT_S
            continue
          return self._drove(wx, wy, t0, (
            "" if dist < CLOSE_ENOUGH_M else "peer" if cut else "no_route"))
        if (self._stand_in is not None and CLOSE_ENOUGH_M <= dist <= PAST_M
            and self.data.time >= next_goal_ask
            and self.peer_on_the_goal(wx, wy) is not None):
          # ⚠ ...AND A GOAL ONE LIES ON IS A WAY IT CUTS (issue #439): the
          # plan ends at a stand-in beside its disc, and only a stagnation
          # asked -- which never came. Its waypoints spent there, the drive
          # steered at the goal, planned from the disc's far side, and every
          # new route was progress: MEASURED, a press's walk circled a robot
          # lying by its standoff for all of its 85 s, asked late or never,
          # in 7 of 11 placements with the walker's map 2.9 m off and 1 of 14
          # with both maps true. Within `PAST_M` of the goal, as a disc that
          # cuts the way is: from further off it is walked toward, and asked
          # by the plan that gets there, never kept waiting on across a house.
          # ⚠ ...AND ONCE EVERY `OTHER_WAIT_S` AT MOST: an ask plans a way past
          # it (~29 ms), and a drive spent at its stand-in replans every step
          # -- MEASURED, a robot that said no was asked 4 729 times in one
          # 85 s walk, 139 s of planning on the pair's one physics thread
          next_goal_ask = self.data.time + OTHER_WAIT_S
          if self._ask_way(wx, wy, made_way, beyond=beyond):
            yield from self._drive_routine(OTHER_WAIT_S, 0.0, 0.0)
            last_improve = self.data.time
            waiting = True
            continue
        if (self.sensors != "lidar" and self.others and dist >= CLOSE_ENOUGH_M
            and self.data.time >= next_round_ask):
          # ...and with no LIDAR, a way round one resting across it through
          # floor not yet seen is asked before it is walked (`ROUND_M`), once
          # every `OTHER_WAIT_S` at most; a no lets the way round be walked.
          # ⚠ Looked for that seldom too, asked or not (but at once where a
          # robot's state changes, above): each look plans the way past every
          # robot resting near, and a walk at its stand-in replans every step
          # (100 looks in 10 s; #439's 139 s of planning)
          next_round_ask = self.data.time + OTHER_WAIT_S
          root = self._round_unseen(planned, wx, wy, refused_round, made_way)
          if root is not None:
            if self._ask_way(wx, wy, made_way, beyond=beyond, only=root):
              yield from self._drive_routine(OTHER_WAIT_S, 0.0, 0.0)
              last_improve = self.data.time
              waiting = True
              continue
            refused_round.add(root)
        waypoints = planned
        if self.PROGRESS_ALONG_ROUTE:
          route = self._left(dist, waypoints, wx, wy)
          if route > best_dist + self.NEW_ROUTE_M:
            best_dist, last_improve = route, self.data.time
      while waypoints:
        near = self.WAYPOINT_PASSED_M if len(waypoints) > 1 else WAYPOINT_REACHED_M
        if math.hypot(waypoints[0][0] - self.pose[0], waypoints[0][1] - self.pose[1]) >= near:
          break
        waypoints.pop(0)
      if not aimed and self.data.time - t0 <= STAGNATION_S:
        tx, ty = waypoints[0] if waypoints else (wx, wy)
        aimed = abs(wrap_angle(math.atan2(ty - self.pose[1], tx - self.pose[0])
                               - self.pose[2])) <= AIMED_RAD
        last_improve = self.data.time
      # The last waypoint is the goal's cell and the goal is 8 cm at most
      # beyond it: both are the final approach, and get the law that
      # cannot orbit (ARRIVAL_SLOW_RADIUS); every waypoint before them is
      # swept through.
      if len(waypoints) > 1:
        v, w = drive_toward(self.pose, waypoints[0])
      else:
        v, w = drive_toward(self.pose, waypoints[0] if waypoints else (wx, wy),
                            slow_radius=ARRIVAL_SLOW_RADIUS)
      yield from self._nav_routine(v, w)
    return self._drove(wx, wy, t0, (
      "peer" if waiting or holding or self.peer_on_the_goal(wx, wy) is not None
      else "timeout"))

  def _backoff_routine(self) -> Routine:
    """One step of the reflex's retreat, after the front stop
    (`backoff_until`): straight back."""
    yield from self._nav_routine(-self.BACKOFF_V, 0.0)

  def _known_cells(self) -> int:
    """How much of the map is known -- free or wall -- in cells: what
    `PROGRESS_MAP_GROWTH` watches grow."""
    g = self.grid.grid
    return int(np.count_nonzero(g < FREE_THRESH) + np.count_nonzero(g > OCC_THRESH))

  def _left(self, dist: float, waypoints, wx: float, wy: float) -> float:
    """How far a drive has still to go: `dist`, the straight line, or --
    `PROGRESS_ALONG_ROUTE` -- along its waypoints to the goal."""
    if not self.PROGRESS_ALONG_ROUTE or not waypoints:
      return dist
    x, y = self.pose[0], self.pose[1]
    total = 0.0
    for px, py in (*waypoints, (wx, wy)):
      total += math.hypot(px - x, py - y)
      x, y = px, py
    return total

  def _drove(self, wx: float, wy: float, t0: float, why: str) -> bool:
    """Record how a drive ended in `last_drive` (issue #350) and answer it:
    True for `why == ""`, arrived."""
    px, py, _ = self.pose
    rec = {"why": why, "goal": (float(wx), float(wy)),
           "seconds": round(float(self.data.time - t0), 1),
           "shortM": round(math.hypot(wx - px, wy - py), 3)}
    bodies = self._bodies() if why == "peer" else []
    if bodies:
      # the ONE body the cause is about: the nearest to the goal where its
      # disc covers the goal and it is nearer than the nearest to the robot
      # -- where it was, and whether it lies down (#365: never waited for,
      # "lying" in the words) or rests (#415). A body nearer the goal than
      # the robot but nowhere ON it is in the way: one resting in a doorway
      # 3.5 m short of the goal read "standing 3.5 m from where it was going".
      here = min(bodies, key=lambda b: math.hypot(b.x - px, b.y - py))
      there = min(bodies, key=lambda b: math.hypot(b.x - wx, b.y - wy))
      d_here = math.hypot(here.x - px, here.y - py)
      d_there = math.hypot(there.x - wx, there.y - wy)
      at_goal = d_there < min(d_here, self._cells(there) * self.grid.resolution)
      b = there if at_goal else here
      rec.update(peerAt="goal" if at_goal else "here",
                 peerM=round(d_there if at_goal else d_here, 3),
                 peerXY=(round(float(b.x), 3), round(float(b.y), 3)),
                 peerDown=bool(b.down), **({"peerRests": True} if b.resting else {}),
                 **({"peerDead": True} if b.dead else {}))
    asked = getattr(self, "_made_way", None)
    if asked:
      rec["askedWay"] = sorted(asked)
    if why in ("no_route", "timeout") and self._kept_by is not None and self._at_stand_in():
      rec["standIn"] = self._stood_off(wx, wy)
    if self._old_way is not None:
      rec["oldWall"] = self._old_way
    if why == "no_route" and self._doubt_bound is not None:
      rec["doubtRun"] = self._doubt_bound
    self.last_drive = rec
    return not why

  def _at_stand_in(self) -> bool:
    """Did the last plan aim at a stand-in for the goal, and is the robot
    at its end -- every metre of floor it could plan over, driven?"""
    return (self._stand_in is not None
            and math.hypot(self._stand_in[0] - self.pose[0],
                           self._stand_in[1] - self.pose[1]) < STAND_IN_REACHED_M)

  def _solid_by(self, planning: np.ndarray, wx: float,
                 wy: float, b: int) -> tuple[float, float] | None:
    """Where a plan's stand-in for (wx, wy) is its map's doing (issue
    #700): of the cells `planning` -- the grid the plan was made on -- holds
    solid whose keep-off takes in the goal's cell of the plan (`b` map cells
    a side, the lattice's; read as the plan reads it, `world_to_cell`, and
    never clamped onto the grid, so a goal far past an edge is judged where
    it is), as `map_costs` grows a wall (taxicab `INFLATION_CELLS`), the low
    corner of the one nearest the goal, m; None where none does (another
    robot's disc, a goal past the grid's edge beyond the keep-off of
    anything on it)."""
    g, r = self.grid, self.INFLATION_CELLS
    cx, cy = g.world_to_cell(wx, wy)
    x0, y0 = cx // b * b, cy // b * b
    lo_x, lo_y = max(x0 - r, 0), max(y0 - r, 0)
    ys, xs = np.nonzero(planning[lo_y:max(y0 + b + r, 0), lo_x:max(x0 + b + r, 0)]
                        > OCC_THRESH)
    xs, ys = xs + lo_x, ys + lo_y
    taxicab = (np.maximum(0, np.maximum(x0 - xs, xs - (x0 + b - 1)))
               + np.maximum(0, np.maximum(y0 - ys, ys - (y0 + b - 1))))
    xs, ys = xs[taxicab <= r], ys[taxicab <= r]
    if not len(xs):
      return None
    ex, ey = g.x_min + xs * g.resolution, g.y_min + ys * g.resolution
    k = int(np.argmin(off_cell(wx, wy, ex, ey, g.resolution)))
    return float(ex[k]), float(ey[k])

  def _stood_off(self, wx: float, wy: float) -> dict:
    """A walk at its stand-in by what its map holds solid (`_kept_by`), as
    its record says it (`standIn`, #700): how far the goal (`solidM`) and
    the robot (`standM`) are from that cell's nearest point, m, and the
    keep-off `drive_to`'s text states (`keepM`)."""
    (ex, ey), c = self._kept_by, self.grid.resolution
    px, py, _ = self.pose
    return {"solidM": round(float(off_cell(wx, wy, ex, ey, c)), 3),
            "standM": round(float(off_cell(px, py, ex, ey, c)), 3),
            "keepM": round(self.INFLATION_CELLS * c, 3)}

  def face(self, heading: float) -> bool:
    return self.run(self.face_routine(heading))

  def face_routine(self, heading: float) -> Routine:
    """Turn in place to `heading`, in its map. False if the budget ran out first
    (issue #108) -- a robot that cannot turn must not be a robot that never
    gets back to the arbitration loop."""
    _, squared = yield from square_up_routine(
      lambda: wrap_angle(heading - self.pose[2]),
      lambda w: self._nav_routine(0.0, w),
      lambda: self._drive_routine(0.5, 0.0, 0.0),
      lambda: float(self.data.time), tol=self.FACING_TOLERANCE, tries=1,
      done_within=float("inf"), gain=2.5, limit=1.0)
    return squared

  # ---- the other robots ----------------------------------------------------

  def _cells(self, b: KeepClear) -> int:
    """The planner's disc round another robot, in cells: wider for one lying
    down (issue #365)."""
    return self.DOWN_ROBOT_CELLS if b.down else self.OTHER_ROBOT_CELLS

  def _bodies(self) -> list[KeepClear]:
    """Every other robot as a `KeepClear`: what `others` answers, a robot
    standing where the callable says no more than `(x, y)`."""
    return [KeepClear(*where()) for where in self.others]

  def seen_at(self, root: str) -> float | None:
    """`Body.seen_at`: when this robot's LIDAR last returned points off the
    robot `root` (its scans' split, `Scan.peer_roots`), sim s -- or None
    where none has, or its scans since have missed it for longer than
    `SEEN_HOLD_S`."""
    t = self.seen_t.get(root)
    if t is None or self.scanned_t is None or self.scanned_t - t > SEEN_HOLD_S:
      return None
    return t

  def _other_in_the_way(self, wx: float, wy: float) -> bool:
    """Is another robot within reach of this one, or of its goal, that
    waiting could move? Not one lying down (issue #365), nor a dead one
    (#455): it stays where it is until the world stands it up, and a drive
    that waited on it stood beside it for its whole timeout -- it plans
    round the body instead, or ends as any drive with nowhere to go does."""
    px, py, _ = self.pose
    for b in self._bodies():
      if not (b.down or b.dead) and (math.hypot(b.x - px, b.y - py) < OTHER_NEAR_M
                                     or math.hypot(b.x - wx, b.y - wy) < OTHER_NEAR_M):
        return True
    return False

  def _ask_way(self, wx: float, wy: float, made_way: dict,
               near: bool = False, beyond=(), on_goal: bool = False,
               only: str | None = None) -> bool:
    """Ask every robot lying down to REST across this drive's way to (wx,
    wy) to step off it (issue #415, `MAKE_WAY_WAIT_S`): one whose disc is
    what cuts the way -- a plan without it finds one (`_route_past`), which
    is the way it is asked off, and on past the goal through `beyond` --
    and, `near`, only one within `OTHER_NEAR_M` of this robot or the goal
    (a stagnated drive's test), or, `on_goal`, only one ON the goal by
    `peer_on_the_goal`'s arithmetic (a bay wait's, `ask_off`). `made_way`
    is this drive's: who said yes, and when first. True while one is
    making way -- it said yes, `MAKE_WAY_WAIT_S` ago at most -- and the
    drive waits for it. A robot fallen over is never asked (#365): it gets
    up by itself or not at all; nor a dead one (#455), until the world
    stands it up. `only`, a root: that robot alone (`_round_unseen`'s)."""
    if self.ask_way is None:
      return False
    now = float(self.data.time)
    px, py, _ = self.pose
    for b in self._bodies():
      if (b.down or b.dead or not b.root or (only is not None and b.root != only)
          or now - made_way.get(b.root, now) > MAKE_WAY_WAIT_S):
        continue
      if not b.resting and b.root not in made_way:
        continue
      if near and not (math.hypot(b.x - px, b.y - py) < OTHER_NEAR_M
                       or math.hypot(b.x - wx, b.y - wy) < OTHER_NEAR_M):
        continue
      if on_goal and on_the_goal(self, b, wx, wy) is None:
        continue
      route = self._route_past(b.root, wx, wy)
      if route is None:
        continue
      way = [(round(float(px), 3), round(float(py), 3))] + [
        (round(float(x), 3), round(float(y), 3)) for x, y in (*route, *beyond)]
      if self.ask_way(b.root, way):
        made_way.setdefault(b.root, now)
    return any(now - t <= MAKE_WAY_WAIT_S for t in made_way.values())

  def ask_off(self, wx: float, wy: float, asked: dict, beyond=()) -> bool:
    """`Body.ask_off`: a robot resting ON a bay this robot waits for, asked
    off the way there (`_ask_way`, `on_goal`) -- never one only near it,
    which is charging on the dock beside the standoff, or passing."""
    return self._ask_way(wx, wy, asked, beyond=beyond, on_goal=True)

  def _route_past(self, root: str, wx: float, wy: float) -> list | None:
    """The plan this robot would walk to (wx, wy) were the robot `root` not
    there -- every other one still kept clear of -- or None: the way that
    robot is asked off (issue #415). The planner's own, unremembered: what
    a plan keeps between plans (its floor, its stand-in) is put back. ⚠
    NEVER THE HELD PLAN (`_plan_to`'s memo, #559): asked just after a plan
    to the same goal from the same spot, it answered that plan -- made WITH
    the robot in the way -- and nobody was ever asked to make way."""
    others = self.others
    kept = (self._stand_in, self._kept_by, self._floor, self._old_way, self._doubt_run, self._doubt_from,
            self._doubt_bound)
    self.others = [where for where in others if KeepClear(*where()).root != root]
    try:
      return Navigator._plan_near(self, wx, wy)
    finally:
      self.others = others
      (self._stand_in, self._kept_by, self._floor, self._old_way, self._doubt_run, self._doubt_from,
       self._doubt_bound) = kept

  def _round_unseen(self, planned: list, wx: float, wy: float, refused=(),
                    made_way=()) -> str | None:
    """With no LIDAR (#837), the robot resting within `PAST_M` of this one
    that `planned` goes round through floor this robot's map has not
    measured, the way past it (`_route_past`) shorter by `ROUND_M` -- or
    None. Asked before that way is walked (`ROUND_M`); `refused`, the roots
    this drive's ask has already had a no from; `made_way`, those that said
    yes, still counted while they step aside (`_ask_way`'s)."""
    if self.sensors == "lidar":
      return None
    px, py, _ = self.pose
    near = [b for b in self._bodies()
            if (b.resting or b.root in made_way) and b.root and b.root not in refused
            and not (b.down or b.dead or b.plugged is not None)
            and math.hypot(b.x - px, b.y - py) <= PAST_M]
    if not near or not self._unseen_on(planned):
      return None
    length = _way_m((px, py), planned)
    for b in near:
      past = self._route_past(b.root, wx, wy)
      if past is not None and length - _way_m((px, py), past) >= ROUND_M:
        return b.root
    return None

  def _unseen_on(self, way: list) -> bool:
    """Does the way from here through `way` cross a cell of the planner's
    grid that is neither free nor solid by its thresholds (unmeasured)?"""
    grid = self._planning_grid()
    rows, cols = grid.shape
    res = self.grid.resolution
    pts = [(float(self.pose[0]), float(self.pose[1]))] + [(float(x), float(y)) for x, y in way]
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
      n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / res)))
      for k in range(n + 1):
        cx, cy = self.grid.world_to_cell(ax + (bx - ax) * k / n, ay + (by - ay) * k / n)
        if 0 <= cx < cols and 0 <= cy < rows and FREE_THRESH <= grid[cy, cx] <= OCC_THRESH:
          return True
    return False

  def peer_ahead(self, points) -> float | None:
    """The nearest point of ANOTHER ROBOT's body in the corridor this one
    is about to drive through, or None (issue #328).

    Points are the depth camera's peer channel, in the robot frame: x
    ahead of the axle, y to its left. The test is the robot's own
    footprint swept forward, not a cone -- a cone is what the LIDAR's front
    stop has, and it is why a peer 0.25 m across the bow put ZERO rays in
    it while its chassis was still wide enough to clip (measured, issue
    #328). Height is not tested: a robot is solid all the way up, and the
    only points here are a robot's.
    """
    if points is None or len(points) == 0:
      return None
    x, y = points[:, 0], points[:, 1]
    ahead = ((x > 0.0) & (x <= self.PEER_STOP_AHEAD_M)
             & (np.abs(y) <= self.PEER_STOP_HALF_M))
    return float(x[ahead].min()) if ahead.any() else None

  def watch_for_peers(self, points) -> float | None:
    """One depth frame's peer channel, recorded (issue #328): how far off
    the nearest body in the corridor was, and when it was seen.

    The seam only SEES. Whether a sighting is worth stopping for depends
    on how far this robot still has to drive, which is the drive's
    business and nobody else's -- the same division the front stop makes,
    where the scan arms a clock and `drive_to_routine` decides what to do
    about it.
    """
    near = self.peer_ahead(points)
    if near is not None:
      self.peer_seen_m, self.peer_seen_t = near, float(self.data.time)
    return near

  def peer_sighting(self) -> float | None:
    """The last peer sighting if it is still fresh (`PEER_HOLD_S`), else
    None -- a sighting that has aged out is where the robot USED to be."""
    if (self.peer_seen_m is None
        or self.data.time - self.peer_seen_t > PEER_HOLD_S):
      return None
    return self.peer_seen_m

  def peer_on_the_goal(self, wx: float, wy: float) -> float | None:
    """How far off the nearest robot standing ON this goal is, or None.

    ARITHMETIC, NOT A GUESS (issue #313). `_mask_others` takes a disc of
    `OTHER_ROBOT_CELLS` (0.60 m) out of the traversable mask around every
    other robot's reported pose, so when the goal is inside one the nearest
    cell A* may plan to is `radius - distance` away from it -- and a drive
    that stagnates there is only called arrived inside `CLOSE_ENOUGH_M`.
    A peer nearer the goal than the difference (0.45 m) therefore makes
    arrival IMPOSSIBLE, however many attempts are spent on it.

    That is the whole of #313: a robot parked at one bay's standoff is
    0.26 m from its neighbour's, the best reachable point is 0.35 m short,
    and three pick attempts out of three failed at "no route" -- while the
    same robot 0.56 m away leaves 0.06 m and three out of three land. It
    is not contention, contact or the planner: nothing the walk does can
    reach a goal the map has been told to keep it out of.

    The distance is to where the mask puts the robot -- so this answers the
    question the planner actually asked: its REPORTED pose standing (a
    network fact, drifting 0.24-0.55 m on the deployed pair), its body as
    this robot sees it lying still (issues #365, #455), and a fallen one
    with its own wider disc (0.55 m).
    """
    return min((d for d in (on_the_goal(self, b, wx, wy) for b in self._bodies())
                if d is not None), default=None)

  def plugged_on(self, wx: float, wy: float) -> str | None:
    """`Body.plugged_on`: off the other robots' own word, carried as their
    reported poses are (`KeepClear.plugged`), never where this robot's
    belief places their bodies (#731; SimNotes, "A station the other robot
    is plugged into")."""
    return plugged_among(self._bodies(), wx, wy)

  def peer_by_seat(self, wx: float, wy: float) -> float | None:
    """`Body.peer_by_seat`: where each other robot says it is
    (`KeepClear.said`) or where this robot's own sensors place it (its x, y:
    its body seen, #675, or at rest, #455), within `SEAT_HELD_M`."""
    return nearest_by_seat(self._bodies(), wx, wy, SEAT_HELD_M)

  def robot_at(self, ahead: float, left: float) -> bool:
    """Is the point `ahead` m ahead of this body's centre and `left` m to
    its left where another robot's body is, as `peer_on_the_goal` places
    them? What a walk that stops getting anywhere, or a press, is put down
    to (issue #455): no part on a robot tells whose body it met by touch."""
    x, y, th = self.pose
    c, s = math.cos(th), math.sin(th)
    return self.peer_on_the_goal(x + c * ahead - s * left, y + s * ahead + c * left) is not None

  def reachable(self, points) -> list[bool]:
    """Which world points this robot could plan to right now (issue #346):
    traversable after the other robots are masked out, and in the SAME
    4-connected component as its own start cell -- `_plan_to`'s own two
    tests, asked of candidates rather than of one goal."""
    floor = traversable_mask(self._planning_grid(), self.INFLATION_CELLS)
    trav = floor.copy()
    self._mask_others(trav)
    start = self._escape_from(
      trav, floor, self.grid.world_to_cell(self.pose[0], self.pose[1]),
      self._escape_cells(), HALO_CELLS)
    if start is None:
      return [False] * len(points)
    labels, _ = ndimage.label(trav)
    own = labels[start[1], start[0]]
    rows, cols = trav.shape
    out = []
    for wx, wy in points:
      cx, cy = self.grid.world_to_cell(wx, wy)
      out.append(0 <= cx < cols and 0 <= cy < rows
                 and bool(trav[cy, cx]) and labels[cy, cx] == own)
    return out

  def _mask_others(self, trav, bodies: list[KeepClear] | None = None) -> None:
    """Take every other robot's footprint -- or those of `bodies` -- out of
    the traversable mask, inflated as the map's obstacles are (issue
    #167). This is where the other robot SAYS it is now -- a network fact,
    refreshed every replan -- or, while it lies on the floor, fallen,
    resting or dead, where its body is (issues #365, #455).
    Its body is in no scan of this robot's (`Lidar.scan_split`: the map
    never sees another robot, and since issue #316 the front-stop reflex
    always does), so the mask is the only thing routing around it.
    ⚠ A goal INSIDE one of these discs cannot be reached at all --
    `peer_on_the_goal` is that arithmetic, and callers ask it before
    spending another attempt on a drive that has nowhere to arrive."""
    rows, cols = trav.shape
    for b in self._bodies() if bodies is None else bodies:
      r = self._cells(b)
      cx, cy = self.grid.world_to_cell(b.x, b.y)
      x0, x1 = max(cx - r, 0), min(cx + r + 1, cols)
      y0, y1 = max(cy - r, 0), min(cy + r + 1, rows)
      if x0 >= x1 or y0 >= y1:
        continue
      ys, xs = np.ogrid[y0:y1, x0:x1]
      trav[y0:y1, x0:x1] &= (xs - cx) ** 2 + (ys - cy) ** 2 > r * r

  def _escape_cells(self, bodies: list[KeepClear] | None = None) -> int:
    """How deep this robot's own centre lies inside the disc of another
    robot -- or of one of `bodies` -- in map cells, the deepest; else 0.
    How far a walk out of it may go (`_escape_from`).

    ⚠ ANOTHER ROBOT'S DISC IS DEEPER THAN THE HALO ESCAPE REACHES (issue
    #455): 0.70 m round a robot resting, 0.90 m round one fallen, against
    0.50 m. Before the pair collided, two lay on each other at the dock,
    each too deep in the other's disc to plan a step or a step aside: live,
    both gave up every walk in 0 s for up to 94 minutes, and flown on their
    own saved maps, word for word."""
    px, py = self.grid.world_to_cell(self.pose[0], self.pose[1])
    out = 0
    for b in self._bodies() if bodies is None else bodies:
      cx, cy = self.grid.world_to_cell(b.x, b.y)
      r, d = self._cells(b), math.hypot(px - cx, py - cy)
      if d <= r:
        out = max(out, math.ceil(r - d) + 1)
    return out

  def _escape_from(self, passes: np.ndarray, floor: np.ndarray | None, cell,
                   reach: int, halo: int):
    """Where a plan from `cell` -- where this robot stands -- begins:
    `nearest_traversable`'s halo escape over `passes`, as ever; and where
    that finds none, `reach` cells deep in another robot's disc
    (`_escape_cells`, in this grid's cells), the nearest cell that `passes`
    WALKED to over `floor`, the same floor with no disc taken out, from
    where the halo puts it (issue #455). ⚠ NEVER BY DISTANCE PAST THE HALO:
    so, a robot beside a fallen one 0.2 m from the house's 4 cm wall began
    its plan in the garden (within the halo, a wall's own inflation on its
    far side keeps it out of reach). Out of the disc by the nearest way,
    the plan keeps the whole disc after it. None where no cell does."""
    here = nearest_traversable(passes, cell, radius=halo)
    if here is not None or reach <= 0 or floor is None:
      return here
    start = nearest_traversable(floor, cell, radius=halo)
    if start is None:
      return None
    rows, cols = floor.shape
    seen, todo = {start}, collections.deque([(start, 0)])
    while todo:
      (x, y), k = todo.popleft()
      if passes[y, x]:
        return x, y
      if k >= reach + halo:
        continue
      for dx, dy in optimistic.STEPS:
        nxt = (x + dx, y + dy)
        if (0 <= nxt[0] < cols and 0 <= nxt[1] < rows and nxt not in seen
            and floor[nxt[1], nxt[0]]):
          seen.add(nxt)
          todo.append((nxt, k + 1))
    return None

  def _lattice_floor(self) -> np.ndarray:
    """The floor the last plan planned over (`_floor`), on the lattice
    (`mapping/optimistic.py`): no robot's disc taken out."""
    return np.isfinite(optimistic.coarsen(np.where(self._floor, 1.0, np.inf),
                                          optimistic.BLOCK))
