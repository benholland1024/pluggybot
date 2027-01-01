"""What the day asks of a body (issue #380).

The robot's life -- the day loop (`lifecycle.py`), its mind, its economy,
its record -- is the same whatever it lives in; the machine is not. `Body`
is everything the loop and the procedure layer (`procedure/`) may ask of
the machine, and the ONLY way they reach it: the humanoid implements it
(`humanoid/body.py`, #507), and `StubBody` below is the smallest thing that
does, for a test that needs the lifecycle's bookkeeping and no physics. (The
wheeled rover implemented it first, #380, and the quadruped after it, #387;
#376 and #559 deleted them, and `rover-final` and `quadruped-final` have
them.) `tests/test_body.py` walks the syntax tree of
every module on this side of the seam and fails on a reach that is not a
member here. `robot.RobotHandle` still resolves a robot's names in the
world; the body sits beside it (`Body.handle`), not in place of it.

What a body does, in the issue's words: it GOES to a place and faces a
bearing; it knows WHERE it is; it DOCKS to charge and undocks; it SENSES
(a map of the floor, a depth frame, its cameras, the other robots); it has
a POSTURE it can rest in; and its HANDS reach, grip, carry and pull. Under
those, the MOTOR LEVEL a procedure is built from (issue #166): an actuator
walked to a setpoint.

⚠ THE COMMAND IS THE BODY'S (the tick contract, `tick.py`). A routine
yields one command per physics step, and only the body that yields it
reads it: `stepper.apply(command)` turns it into actuator setpoints. The
humanoid's carries its velocity, the input its walking policy tracks. So code on this side of the seam never builds a command: it
composes the body's routines, and where it must hold one physics step still
it yields `STILL`.

⚠ A BODY BELIEVES; THE SIM KNOWS. `pose` is the body's own estimate (leg
odometry and the scan matcher). `true_pose`, `root_xy`, `orientation` and
`footprint_centre` read the world: the sim's own checks (a death's record,
a drift row), and the few acts a sensor could equally make (an IMU's
attitude; a robot fallen seen as a lump in a depth image).

⚠ A ROUTINE CALL IS NOTHING UNTIL IT IS DRIVEN (`tick.py`): every
`*_routine` member is a generator, composed with `yield from`.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import mujoco
import numpy as np

from pluggybot import tick
from pluggybot.perception.depth import PART, Unit
from pluggybot.robot import FIRST, RobotHandle
from pluggybot.tick import Routine


#: Torso tilt from upright that counts as knocked over (issue #107), and
#: how long it has to hold: a body tipped for a moment recovers, a robot on
#: its side does not. A body that rights itself is timed off its get-up
#: instead, for its `stuck_after_s` (#684: the humanoid's get-up budget).
TOPPLE_TILT_RAD = math.radians(60.0)
TOPPLE_HOLD_S = 2.0

#: `dock_routine`'s answer where the charger was not in sight from where
#: the robot stood: the loop then searches (`lost_routine`), and the
#: charge's failure, History and a stranded death quote it.
NOT_SEEN = "station not seen"
#: ...and where a step to the seat was refused for another robot
#: (`Body.seat_refused`): the station is held while it stays, and waited for.
#: The loop's alone, never said.
SEAT_KEPT = "kept off another robot"
#: Two seats this near, m, are one station's (`Body.plugged_on`, #731):
#: every robot puts a seat off the same commissioned station.
SAME_SEAT_M = 0.05
#: ⚠ A BODY'S WIDTH, m (#731, `Body.peer_by_seat`): the humanoid's with its
#: hands hanging, twice its 0.27 m half-width (`HumanoidMission`'s sizes).
#: Another robot whose middle stands nearer a station's seat than this,
#: where it says it is or where this robot's sensors place it, is on it.
#: MEASURED from the lobby station's standoff: a body on the seat's line hid
#: both tags to 0.2 m across it, one at 0.3 m, neither from 0.4 m; Rowan
#: plugged in said it stood 0.11-0.27 m off the seat. A robot 1.2-1.5 m off
#: is no robot on it, and a station empty but for one is a robot lost.
SEAT_HELD_M = 0.54


@dataclass(frozen=True)
class RackPose:
  """The frame a body's charge logic works round (`Body.rack`): an origin
  in the world and its outward normal, `yaw` -- the humanoid's charging
  station, +x out into the room (`humanoid.body`, off `activity.station`)."""

  x: float
  y: float
  yaw: float

  def to_world(self, lx: float, ly: float) -> tuple[float, float]:
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    return self.x + lx * c - ly * s, self.y + lx * s + ly * c

  @property
  def heading(self) -> float:
    """The heading a robot faces the frame with (into its outward normal)."""
    return math.atan2(-math.sin(self.yaw), -math.cos(self.yaw))

  def error_against(self, other: "RackPose") -> tuple[float, float]:
    """(position error in m, yaw error in rad) -- for reports and tests."""
    return (math.hypot(self.x - other.x, self.y - other.y),
            abs(math.atan2(math.sin(self.yaw - other.yaw),
                           math.cos(self.yaw - other.yaw))))


def plugged_among(bodies, x: float, y: float) -> str | None:
  """The root of one of `bodies` (`KeepClear`s) that says it is plugged in
  at the station whose seat is (x, y) (`Body.plugged_on`), or None."""
  return next((b.root for b in bodies if b.plugged is not None
               and math.dist(b.plugged, (x, y)) < SAME_SEAT_M), None)


def nearest_by_seat(bodies, x: float, y: float, width: float) -> float | None:
  """How far off the seat (x, y) the nearest of `bodies` is, where it says
  it is or where it is placed, within `width` (`Body.peer_by_seat`), or
  None. One that says its plug is in a station is at that one's seat: by
  its own port's word (`plugged_among`), never by where it says it stands.
  One dead is by no seat: it neither plugs in nor goes until the world
  stands it up, and a station is held by the seat for nothing else (#731's
  review)."""
  near = [d for b in bodies if b.plugged is None and not b.dead
          for d in (math.hypot(b.x - x, b.y - y),
                    math.inf if b.said is None else math.dist(b.said, (x, y)))
          if d < width]
  return min(near) if near else None


def kept_on_way(bodies, start, end, keep_of) -> tuple[float, float, float] | None:
  """The first of `bodies` a step walking straight from `start` to `end`
  would be kept off on the way (`HumanoidBody._kept_off`'s "keep": its
  middle carried inside `keep_of(b)` of that body's, heading nearer it),
  as (x, y, m) -- where it is placed, and how far from the way's nearest
  point -- or None. In closed form: the step heads nearer a body only short
  of `s` = (b - start) . v along the way, so it is kept off it iff `s` > 0
  and the way's point at min(`s`, its length) is inside the keep; one
  behind `start` never keeps it."""
  length = math.dist(start, end)
  if length <= 0.0:
    return None
  vx, vy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
  for b in bodies:
    s = (b.x - start[0]) * vx + (b.y - start[1]) * vy
    if s <= 0.0:
      continue
    u = min(s, length)
    m = math.hypot(b.x - start[0] - u * vx, b.y - start[1] - u * vy)
    if m < keep_of(b):
      return b.x, b.y, m
  return None


class KeepClear(NamedTuple):
  """Another robot, as one of `Body.others` answers it: where to keep clear
  of, and whether it is DOWN (issue #365: fallen) -- a disc round its
  body, and nothing to wait for. A bare `(x, y)` is a robot standing. Where
  the pair says so, also WHO it is and whether it is RESTING (issue #415):
  a robot resting can be asked to make way (`Body.ask_way`). And whether it
  is DEAD (issue #455): it lies where it died until the world stands it
  up, so it is neither waited for nor asked. And whether, standing or
  walking, it is where the asker's LIDAR SAW it (#675): at its body, never
  where it says it is. And what it SAYS of itself (#731): where it is, its
  reported pose, whatever (x, y) places it (None where it says nothing: one
  on the floor or dead), and the seat of the station whose catch holds its
  plug, by its own port's word (`Body.plugged_seat`), or None. And, for a
  camera to look for it (#837), its WORD however it lies: its believed pose,
  standing, fallen or dead (`HubLifecycle.keep_clear`), or None."""
  x: float
  y: float
  down: bool = False
  root: str = ""
  resting: bool = False
  dead: bool = False
  seen: bool = False
  said: tuple | None = None
  plugged: tuple | None = None
  word: tuple | None = None


class Body(abc.ABC):
  """What the day asks of a body. See the module docstring."""

  # ---- which robot, and the seam -------------------------------------------

  #: This robot's names in the world (`robot.RobotHandle`).
  handle: RobotHandle
  #: The command that holds this body where it is.
  STILL: Any
  #: The tilt from upright (rad) under which this body counts as level --
  #: its map gate; a lean below it has no direction worth reporting.
  level_tilt_rad: float
  #: Which senses feed it (`navigator.SENSORS`, #837): "lidar", today's, or
  #: "cameras", no LIDAR reading reaching anything it believes or does. A
  #: save of one met by the other comes back as a changed world does
  #: (`continuation.restore`).
  sensors: str
  #: Its D435's error (`perception.depth.Unit`, #837): the part as built, or
  #: what it was built with. A save met by another unit comes back as one of
  #: other senses does (`continuation.restore`).
  d435: Unit

  @property
  @abc.abstractmethod
  def model(self) -> mujoco.MjModel:
    """The world this body lives in, rebound on a recompile."""

  @property
  @abc.abstractmethod
  def data(self) -> mujoco.MjData:
    """...and its state."""

  @property
  @abc.abstractmethod
  def step_hooks(self) -> list:
    """Callables run once after every physics step, whatever is driving:
    the lifecycle's seams (power, deaths, the event map) hang here."""

  @property
  @abc.abstractmethod
  def last_hooks(self) -> list:
    """...and those run after every one of them, whenever a step hook was
    hung (#749): where the world is saved (`continuation.Keeper`), after
    every reading of the step it saves."""

  @property
  @abc.abstractmethod
  def stepper(self):
    """What steps this body's physics (`tick.run`, `tick.run_many`):
    `apply(command)` before the world steps, `after_step()` after,
    `step(command)` for one robot alone, `STILL`, `model` / `data`."""

  @abc.abstractmethod
  def run(self, routine: Routine, name: str = "") -> Any:
    """Drive a routine to completion on this body's physics, returning what
    it returned: the blocking twin of `yield from`."""

  @abc.abstractmethod
  def kept_state(self) -> tuple[dict, dict]:
    """What this body believes, for a restart (issue #345): JSON and
    arrays."""

  @abc.abstractmethod
  def restore_kept(self, state: dict, arrays: dict) -> bool:
    """Put `kept_state` back; True if its map fitted this build."""

  @abc.abstractmethod
  def book_owed(self) -> bool:
    """The bookkeeping a routine stepping this body does after a step's
    hooks -- all of it (a humanoid's `_after_step`: the walking look, the
    depth frame's fold, the scan, the contacts' step) -- done now for the
    step the world last stepped, where the save it was restored from was
    taken inside that step's hooks with it still owed (#749,
    `continuation.restore`) -- else nothing. True where it was owed."""

  @abc.abstractmethod
  def forgo_owed(self) -> None:
    """The step the world last stepped is booked by nobody: the routine
    stepping this body was closed at it, a death or a stand-up having
    landed in its hooks (`steps._until_down_routine`,
    `HubLifecycle._until_stood_up_routine`). A save from here on -- a run's
    end at that step -- owes nothing of it (#749)."""

  @abc.abstractmethod
  def close(self) -> None:
    """Release what it holds (renderers); its beliefs stay readable."""

  # ---- going places --------------------------------------------------------

  @abc.abstractmethod
  def start_at(self, x: float, y: float, yaw: float) -> None:
    """Put the body upright at a pose and tell its estimate so: a mission
    start, and a stand-up (issue #143). ⚠ A step taken here is one no other
    robot's stepper or hooks see (a stand-up lands mid-loop), so a body
    steps nothing here (issue #387)."""

  @abc.abstractmethod
  def go_to_routine(self, x: float, y: float, timeout: float = 90.0,
                    stop=None) -> Routine:
    """Go to a world point over the map, round the other robots; True on
    arrival. Why it did not arrive is `last_drive`. It walks through floor
    it has not mapped as well (issue #381). `timeout` is its
    patience;
    `stop`, a callable asked every second on the way, ends it where it
    stands when it answers True (`navigator.DRIVE_STOPPED`)."""

  #: How the last `go_to_routine` ended (issue #350): `why` ("" arrived,
  #: else the body's cause), `goal`, `seconds`, `shortM`, and for a peer
  #: `peerAt` / `peerM` / `peerXY` / `peerDown` (`peerRests` if it lay down
  #: to rest); `askedWay`, the robots asked to make way that said yes
  #: (issue #415); `standIn`, a `no_route` that stood where it could
  #: nearest a goal its map's keep-off takes in -- `solidM` / `standM`, how
  #: far the goal and the robot are from what it holds solid there, and
  #: `keepM`, the keep-off `drive_to`'s text states (#700). None before any.
  last_drive: dict | None

  @abc.abstractmethod
  def gave_up(self, record: dict, peer: str = "the other robot") -> str:
    """`last_drive` as the clause a failure line ends with (issue #350);
    `peer` names the robot a `peer` cause was about."""

  @abc.abstractmethod
  def face_routine(self, heading: float) -> Routine:
    """Turn where it stands to a heading in its map -- its belief's, as
    `pose` reads it, never a turn from where it stands (`face`'s line says
    so, #754); False if its budget ran out."""

  def verb_face_routine(self, heading: float) -> Routine:
    """...a procedure's `face`: False too where the turn was carried away from
    where it began (`humanoid.mission.FACE_CARRIED_M`), or is asked again where
    one was (`FACE_AGAIN_M`), which the loop's own turns do not ask."""
    return self.face_routine(heading)

  @abc.abstractmethod
  def hold_routine(self, seconds: float) -> Routine:
    """Stand still for `seconds`, its senses running (the map, the rack
    look, the collision count): waiting, thinking, idling."""

  @abc.abstractmethod
  def look_around_routine(self) -> Routine:
    """Look all round where it stands, to seed the map and buy sight lines."""

  #: Its map of the floor (`mapping.OccupancyGrid`): what it plans over,
  #: what exploring plans frontiers on, what a census counts off.
  grid: Any
  #: THE PLACES IT HAS FOUND (issue #419, `mapping.places.Places`): each
  #: task area's tag where it saw it in its own map, kept with the map and
  #: forgotten at a true death -- or None for a body that keeps none.
  places: Any

  @abc.abstractmethod
  def find_tag_routine(self, tag: int, near: tuple[float, float] | None,
                       patience: float, stop=None, resume: bool = False) -> Routine:
    """Find the task area `tag` marks (issue #419): where it remembers it,
    confirmed by the tag, or else searched for round `near` -- a job's
    address, in its map; None, round where it stands -- until the tag is in
    view, `patience` s run out or `stop` (asked as a walk asks it: the
    robot's own interrupt due) ends it, `why` "interrupted". `resume` goes
    on with the search its `stop` last ended, the step it cut short taken
    again, its record one find (#692). Returns its record: `found`, `why`,
    `seconds`, and `at` once found."""

  @abc.abstractmethod
  def forget_world(self, new_robot: bool = False) -> None:
    """Its map and its places cleared -- it knows where its dock is and
    nothing else: a true death (issue #419), a stand-up (#572), a fixture's
    fix that moves the belief (#476, #681). With no LIDAR the building's
    axes its walls taught go too, and at a true death (`new_robot`) what
    they taught of its own gyro (#837): a new robot's is the datasheet's."""

  @abc.abstractmethod
  def settle_place(self) -> None:
    """With no LIDAR (#837), its believed place moved by what the building's
    walls it remembers say it has gone off by since it first read them, and
    nothing stepped; nothing at all with one, whose matcher holds it. ⚠ Asked at
    the day loop's own pass alone (`HubLifecycle._day_routine`), where no
    program runs: a point one has measured would be off by what was moved."""

  @abc.abstractmethod
  def plan_frontier(self, blacklist: set) -> tuple[list | None, str]:
    """The explore's next leg (`behavior.navigation.plan`): a cell path to
    the nearest frontier it can reach over ITS map, at its inflation, and a
    status. `blacklist` is the frontiers given up on this explore."""

  @abc.abstractmethod
  def reachable(self, points) -> list[bool]:
    """Which world points it could plan to right now (issue #346)."""

  # ---- where it is ---------------------------------------------------------

  @property
  @abc.abstractmethod
  def pose(self) -> tuple[float, float, float]:
    """Where it BELIEVES it is: (x, y, heading), its own estimate."""

  @abc.abstractmethod
  def pose_xy(self) -> tuple[float, float]:
    """(x, y) of `pose`: where it SAYS it is -- what another robot may be
    told."""

  @abc.abstractmethod
  def true_pose(self) -> tuple[float, float, float]:
    """Where it IS, in `pose`'s terms, off the world: the sim's own checks,
    never an act."""

  @abc.abstractmethod
  def root_xy(self) -> tuple[float, float]:
    """Its root body's true (x, y), two floats: what distances between
    robots are measured between in the sim's own records."""

  @abc.abstractmethod
  def orientation(self):
    """Its root's attitude, (w, x, y, z) -- what an IMU reads: the tilt a
    death or a lean is judged on."""

  @abc.abstractmethod
  def footprint_centre(self) -> tuple[float, float]:
    """The middle of the floor its body covers, off the true geometry --
    read to act only for a robot lying still, fallen, resting or dead, or
    stepping aside for the one that reads it (issues #365, #455), or one
    its LIDAR sees (#675, `seen_at`)."""

  @abc.abstractmethod
  def as_seen(self, x: float, y: float) -> tuple[float, float]:
    """A true world point where its own sensors would place it: seen from
    where it stands, placed through where it believes it stands."""

  @abc.abstractmethod
  def from_seen(self, x: float, y: float) -> tuple[float, float]:
    """`as_seen` undone: a point in its own map back to the true world
    point (issue #455). How a way it plans reaches another robot, told
    relative to that robot's body as this one sees it."""

  @abc.abstractmethod
  def placed(self, root: str, word: tuple[float, float]) -> tuple[float, float] | None:
    """With no LIDAR (#837), where its own camera places the robot `root`,
    which SAYS it stands at `word` (its believed pose, over the network):
    that word carried by the offset its last sighting in the D435's depth
    taught (`perception.peers.PeerTrack`), or the word alone before any --
    never its body's truth, standing, lying, resting or dead. With the LIDAR,
    None: its sighting places it at its body (`HubLifecycle.keep_clear`)."""

  @abc.abstractmethod
  def seen_at(self, root: str) -> float | None:
    """When its LIDAR last returned points off the robot `root` -- its
    scans' split, `Lidar.exclude_robot`'s (#316) -- sim s; None where it
    never has, or its scans since have missed it for longer than
    `navigator.SEEN_HOLD_S` (#675): what keeps that robot, standing or
    walking, at its body (`HubLifecycle.keep_clear`). Standing still, a
    hand at work, it takes no scan, and its newest scans' word stands."""

  #: When its body last went anywhere -- commanded to move, getting up, or
  #: warped (a start, a stand-up) -- sim s; a hand at work is no move. How
  #: another robot knows one it saw has not moved since (#675).
  moved_at: float

  @abc.abstractmethod
  def level(self) -> bool:
    """Level enough for a reading to be a map of the room (issue #339)."""

  #: WHAT MOVED THE BELIEF OUTSIDE A MATCH, OR LOST IT (issue #476), the
  #: newest few, as `Navigator.belief_event` records them: their `truth` is
  #: the sim's own check, for the observatory alone.
  belief_events: Any
  #: Its scan matcher's verdicts by kind (`ScanMatcher.counts`), or {}.
  match_counts: dict

  @abc.abstractmethod
  def lost_routine(self, fixture: str, stop=None) -> Routine:
    """`fixture` (its charging station) is not in sight where the belief
    puts it in plain sight, or no walk to it got there (issues #476, #572):
    the robot is lost, and looks round for the fixture until it puts its
    belief right or `stop` says so. True once it has."""

  # ---- the charger's frame ------------------------------------------------

  #: What it believes about the frame its charge logic works round
  #: (`RackPose`): its charging station. (Named `rack` since the rover,
  #: whose charger was on its tool rack.)
  rack: Any
  #: ...and the COMMISSIONED pose: the station that defines its map frame
  #: (issue #42), where `anchor_at_dock` snaps its estimate.
  rack_prior: Any
  #: Has it confirmed the station by its tags?
  rack_discovered: bool

  @abc.abstractmethod
  def start_discovery(self) -> None:
    """Begin watching for the station's tags through everything it does."""

  @abc.abstractmethod
  def refresh_rack(self):
    """Adopt the station pose it has confirmed, if it has: the pose, or None."""

  #: A manoeuvre of its reach under way that no file holds (issue #405: a
  #: hand out): a restart's save waits it out (`continuation.Keeper.busy`),
  #: `HAND_OUT_S` at most where its program is over and left it out.
  working: bool

  # ---- the dock ------------------------------------------------------------

  @abc.abstractmethod
  def choose_station(self, free=None) -> str | None:
    """Which of its world's charging stations this charge goes to (#560: one
    in each building): the one its plug is in, else the nearest by a walk
    over its own map -- of those `free((x, y) standoff, (x, y) seat)` says
    are free, where it is given. `rack`, `rack_prior`, `charge_standoff`
    and `charge_seat` are that station's until the next choice. Its name,
    or None where none is free (the choice left as it was)."""

  @abc.abstractmethod
  def charge_standoff(self) -> tuple[float, float, float]:
    """Where it stands to begin docking -- (x, y, heading) off the rack it
    believes in."""

  @abc.abstractmethod
  def charge_seat(self) -> tuple[float, float]:
    """Where it stands to charge, (x, y): the far end of the walk in from
    `charge_standoff`. Another robot there holds the charge bay as much as
    one on the standoff (issue #455)."""

  @abc.abstractmethod
  def dock_routine(self) -> Routine:
    """From the charge standoff, onto the charger until its contacts
    conduct; returns the approach's answer (`NOT_SEEN` where the charger
    was not in sight). Success is `charging()`."""

  @abc.abstractmethod
  def charging(self) -> bool:
    """Its pack takes the charger's current: the ELECTRICAL criterion."""

  @abc.abstractmethod
  def plugged_seat(self) -> tuple[float, float] | None:
    """The seat of the station whose catch holds its plug, (x, y): that
    station as it was commissioned, which every robot knows -- or None, its
    plug in none. Its own port's word (#731), what another robot is told
    (`KeepClear.plugged`), never the lifecycle's `docked`."""

  #: Held on the charger: nothing it does while set is counted as travel.
  docked: bool

  @abc.abstractmethod
  def anchor_at_dock(self) -> None:
    """Snap its estimate to the COMMISSIONED dock pose (issue #42): the
    one pose it occupies to millimetres by construction."""

  @abc.abstractmethod
  def dock_hold_routine(self, seconds: float) -> Routine:
    """Stay on the charger for `seconds`, keeping contact."""

  @abc.abstractmethod
  def redock_routine(self) -> Routine:
    """Contact dropped: try once to make it again."""

  @abc.abstractmethod
  def undock_routine(self) -> Routine:
    """Leave the charger."""

  @abc.abstractmethod
  def charge_trace(self) -> str:
    """One line of what the last dock approach saw, for a failed one's log
    -- and its unplug's tries, for a failed unplug's."""

  # ---- senses --------------------------------------------------------------

  @abc.abstractmethod
  def pack(self, capacity_wh: float, charge_scale: float):
    """Its pack (`power.Pack`): the energy book is every body's, what it
    draws each step is this body's."""

  @abc.abstractmethod
  def depth_camera(self):
    """Its near-field depth camera (`perception.depth.DepthCamera`), built,
    or None where it has none (issue #34)."""

  @abc.abstractmethod
  def camera_frames(self):
    """The newest pictures its colour cameras delivered (#837,
    `perception.eye_frames.Frames`: each camera's RGB array and the sim time
    they were TAKEN at -- a consumer places them at the pose of that time,
    never of their arrival), or None: no eye draws them, or none yet."""

  @abc.abstractmethod
  def know_peer(self, root: str) -> None:
    """Another robot is in the world: its body goes to the sensors' PEER
    channel -- in the drive, never in the map (issue #316)."""

  @abc.abstractmethod
  def detect_tags(self) -> dict:
    """One tag decode from its working camera: `{id: {t, yaw, center}}`."""

  @abc.abstractmethod
  def build_cameras(self) -> None:
    """Build now the cameras it decodes tags through, which are otherwise
    built at their first look: a served process asks at boot, so that
    their renderer's memory comes inside the memory alarm's warm-up
    (#713; docs/Webserver.md, "Two samples")."""

  @abc.abstractmethod
  def spot(self, tag: int, at_height: float | None = None) -> dict | None:
    """One tag's centre in the believed world frame off one decode, or None
    where it does not decode from here (issue #264)."""

  @abc.abstractmethod
  def watch(self, tag: int | None) -> None:
    """Its head's colour camera kept reading `tag` while it goes on -- its
    hands moving, its feet stepping, standing still -- through the camera
    `spot` reads (#554's stage 2, `perception.watch.TagWatch`): a picture
    each `WATCH_HZ`th of a second, each the robot's `LATENCY_S` after it
    was taken (`sighting`). Another tag takes its place, what was read of
    the last forgotten; None stops it."""

  @abc.abstractmethod
  def sighting(self) -> dict | None:
    """The watched tag as the newest reading the robot has of it (#554):
    {tag, seen -- whether its picture shows the tag --, at -- when that
    picture was taken, sim s --, last -- where the newest picture that
    showed it put it: x, y, z, the believed world frame, range, normal,
    edge (as `spot`'s) and at -- or None}; None before a watch's first
    reading."""

  #: The camera its eye looks through (issue #275), by its name in the
  #: world: the one on the head, looking along the body's +x -- or None
  #: where it has none (the stub). The body's, not the eye's: another
  #: body's name kept in the loop took the served process down (issue
  #: #408).
  head_camera: str | None

  # ---- the others, and collisions ------------------------------------------

  #: THE OTHER ROBOTS (issue #167): callables answering each one's reported
  #: (x, y), or a `KeepClear`; set by the pair.
  others: list
  #: How this body asks another robot to MAKE WAY (issue #415): a callable
  #: `(root, route) -> bool`, True while the robot named is stepping off
  #: `route` (this body's way, a list of (x, y) from where it stands); set
  #: by the pair, None for a robot alone.
  ask_way: Any
  #: The robot this body is stepping aside for, by its root, or None.
  making_way: str | None
  #: Why it last said no to making way (issue #455): "charging" (plugged in
  #: at its station, #559), "working", "walking" (a walk of its own),
  #: "getting up", "standing", "no spot" -- or "".
  way_refused: str
  #: How many times it has stepped aside (issue #415) ...
  asides: int
  #: ...and the last time's record: for whom, from where to where, how
  #: long it took, and why it ended.
  last_aside: dict | None

  @abc.abstractmethod
  def make_way(self, route: list, by: str) -> bool:
    """Another robot (`by`, its root) asks this body to step off `route`,
    its way, which this body cuts (issue #415). Resting and free to -- not
    plugged in, not getting up, no hand out, no walk of its own under way --
    it walks aside beneath whatever it is holding, a rule in code, the mind
    not asked. True while it makes way."""

  @abc.abstractmethod
  def ask_off(self, x: float, y: float, asked: dict, beyond=()) -> bool:
    """Ask a robot resting ON (x, y) -- the charge bay this body waits
    for -- to step off the way there from where this body stands, and on
    past it through `beyond` (issue #455): a drive's ask (`ask_way`), for a
    wait that walks nowhere. `asked` is the waiter's, kept across its
    wait: who said yes, and when first. True while one is making way."""

  @abc.abstractmethod
  def peer_on_the_goal(self, x: float, y: float) -> float | None:
    """How far off the nearest robot standing ON this goal is -- near
    enough that arrival there is impossible -- or None (issue #313)."""

  @abc.abstractmethod
  def plugged_on(self, x: float, y: float) -> str | None:
    """The root of another robot that SAYS it is plugged in at the station
    whose seat is (x, y) (`KeepClear.plugged`, #731), wherever this robot's
    belief places its body -- or None."""

  @abc.abstractmethod
  def peer_by_seat(self, x: float, y: float) -> float | None:
    """How far off the seat (x, y) of a station the nearest other robot
    stands where its own report (`KeepClear.said`) or this robot's own
    sensors (a `KeepClear`'s x, y: #455, #675) put it within a body's
    width of that seat -- or None (#731): a station not in sight from its
    standoff with one there is taken, never a robot lost."""

  @abc.abstractmethod
  def seat_kept(self, sx: float, sy: float, seat) -> tuple[float, float, float] | None:
    """With no LIDAR, the other robot a step from (sx, sy) -- the station's
    standoff -- to its `seat` would be refused for, as `dock_routine`'s
    steps keep off one (`kept_on_way`, their own keep), as (x, y, m): where
    this robot places it, and how far off that way it is -- or None, and
    always None with the LIDAR (B49, #837 lane B: a robot beside the seat
    held no station the wait read and refused every step to it). Never one
    down or dead: neither waited for nor asked (`KeepClear`)."""

  #: With no LIDAR, the other robot the last `dock_routine`'s last step to
  #: the seat was refused for (`SEAT_KEPT`: all its steps taken, not lined
  #: up where that step left it), as (root, x, y, word): its root, where this
  #: robot placed it and its word (`KeepClear.word`) then -- or None.
  seat_refused: tuple | None

  @abc.abstractmethod
  def watch_for_peers(self, points) -> float | None:
    """One depth frame's peer channel, recorded for the drive (issue
    #328): the nearest body in the corridor ahead, or None."""

  #: This body's geoms: what another robot's sensors attribute to it.
  geom_ids: Any
  #: For the day's summary: drives that held for a peer ahead (issue #328),
  peer_holds: int
  #: ...and physics steps in a contact it did not mean (a charge press is
  #: meant).
  collision_steps: int

  # ---- the motor level (what a procedure is built from, issue #166) -------

  @abc.abstractmethod
  def actuator(self, name: str) -> int:
    """One of this body's actuators, by its bare name: its id."""

  @abc.abstractmethod
  def ramp_routine(self, act: int, target: float, speed: float,
                   settle: float = 0.0) -> Routine:
    """Walk one actuator's setpoint to `target` at `speed`, then settle --
    the ramping rule (CLAUDE.md), inside the primitive."""

  @abc.abstractmethod
  def setpoint(self, act: int) -> float:
    """What one of its actuators is commanded to, in its axis's units: a
    position servo's `ctrl`, or the joint angle a controller turns into
    torque (issue #405) -- never a torque."""

  # ---- hands (issue #507: the humanoid's) ----------------------------------

  @abc.abstractmethod
  def reach_routine(self, side: str, pos, rot=None, stiffness: float = 1.0,
                    patience: float = 20.0, path=None, turns=None,
                    refuse: bool = False, carry: bool = True) -> Routine:
    """A hand (`side`, "left" or "right") to a grip pose in the believed
    world frame -- `pos`, m, and `rot`, world from grip (its fingers along
    its -z, its jaws closing along its x), or None for any -- its arm's
    commands carrying `stiffness`, a share of its own gains: a compliant
    pull is a low one. The posture is the body's to choose. True once it
    holds there; False if no posture it holds puts the pose in reach, the
    hand stopped short on its way, a fall let go of it (#520), or
    `patience` ran out. With `path` (and `turns`, the grip's turn at each of
    its points, world from grip) it reaches in a posture from which the
    hand then FOLLOWS that path (`hand_follows`) -- or, where that posture
    makes no approach, in any, the grip as asked (#493: a knob gripped in a
    crouch whose lid's arc only a bow followed). The humanoid's (#507); a
    body with no such hand refuses it (`NotImplementedError`). ⚠ Its way
    out, and its way home from there, keep off another robot the body sees
    as it begins (#678): where none does, `refuse` (the verbs') moves
    nothing (`hand_why` "kept off", `hand_kept`), and the loop's own reach
    waits for a way a bounded while, then takes the one that comes least
    near it. `carry` False: the place is on the robot's own body (its port),
    which turns with it, so it is not carried through the turn its feet make
    on the way (#837)."""

  @abc.abstractmethod
  def release_routine(self, side: str, refuse: bool = False) -> Routine:
    """A hand back out along its way in, and its arm home -- its gripper
    opened first, whatever it says it holds (#669): returns "home" once its
    drivers read it there (#539), else why not -- "fell" (a fall let go of
    it), "held" (not home in the body's time: something holds it) or, where
    `refuse` (the verbs'), "kept off" (#678: every way home would meet the
    body of another robot it sees as it begins, so nothing moved, its
    gripper as it was; `hand_kept`). The loop's own waits for a way a
    bounded while, as a walk's hand-over does."""

  @abc.abstractmethod
  def grip_routine(self, side: str, closed: bool, force: float | None = None) -> Routine:
    """A hand's gripper shut -- squeezing with `force`, N a pad, or its
    sheet's most where none is given (#525) -- or opened, standing while it
    moves; shut, it returns whether it holds something (`gripped`)."""

  @abc.abstractmethod
  def gripped(self, side: str) -> bool:
    """Whether a hand holds something, by its gripper's own reading -- its
    jaws stopped short of closed, squeezing -- never by what the world
    says it touches (#493: a quadruped's `held()` once read the world)."""

  @abc.abstractmethod
  def lost_grip(self) -> None:
    """A hand verb said its grip lost what it held (`steps._verb_routine`):
    what it dropped may lie on floor it saw free, so with no LIDAR what it
    remembers of the floor is forgotten (#837; `humanoid.mission.FloorMemory`)."""

  @abc.abstractmethod
  def grip_gap(self, side: str) -> float:
    """How far apart a hand's jaws are, m, off its gripper's own encoder
    (#525): what it holds, how wide."""

  @abc.abstractmethod
  def hand_force(self, side: str) -> tuple[float, float, float]:
    """The force a hand pushes with, N, in the believed world frame, read
    off its motor currents: the humanoid's, standing, off its whole body's
    for a hand at work (#547), else its arm's -- what the robot reads, with
    the body's own motion in it while the hand goes its own way (#631)."""

  @abc.abstractmethod
  def hand_follows(self, side: str, poses, rot=None) -> bool:
    """Whether a hand's grip could FOLLOW `poses` (the believed world frame)
    in turn at the turn `rot` -- one turn, or a list of one a pose -- from
    one posture it holds, its arm moving on from each to the next -- asked
    of its model of itself (#493)."""

  @abc.abstractmethod
  def hand_reaches(self, side: str, pos, rot=None, verb: bool = False) -> bool:
    """Whether a procedure's `reach_routine` would plan a hand's grip to
    `pos` (the believed world frame) at the turn `rot`, or any -- its arm
    kept off its own trunk (#726), where the loop's own reach would take a
    plan in it that has no other -- asked of its model of itself, nothing
    moved: what a reach out of reach says of the other hand (#493). `verb`:
    from the posture the body is in alone where the other hand is out
    holding something (#719); else from any posture."""

  @abc.abstractmethod
  def step_routine(self, ahead: float, left: float = 0.0, turn: float = 0.0,
                   patience: float = 15.0, way_in: bool = False) -> Routine:
    """THE STEP (#525): its hands home -- a hand whose gripper says it
    holds something CARRIED at its side, as every walk carries one (#682,
    `carrying`) -- the body turns `turn`
    rad on the spot (left, +) and walks `ahead` m and `left` m in the frame
    it then stands in (negative backs up, or goes right; the procedure's
    bounds are `steps._STEP`'s, its line says them), and stands still
    -- as the body walks: the humanoid's least step is a stride, and a walk asked less may
    take none. Returns how it ended (`why`:
    "stepped", "too short" -- a walk its legs reckon went nowhere -- "turned short" -- a
    turn that could not get there -- "blocked" -- its walk got nowhere, and then `stuck` says what
    its legs counted in which window (`m`, m, along its way in `s` s, `underWay` where the step had
    walked before it, and `way` -- "ahead", "back", "left" or "right" -- where that walk was one
    of two, an oblique step's; #751), and `walk` that walk's own way (`ahead`, `left`), whether
    its own windows had it under way (`underWay`), and where its legs and its scans took it from
    where it set off (`dx`, `dy`, `mdx`, `mdy`, #766), or kept off another robot as a
    walk does (#670), or a wall or what stands at its knees (#717), and then `keptOff` says how
    -- "fell", "out of time"), in
    how long, and where its stance went by its own reckoning, in the stance
    frame it stood in before
    (`dx`, `dy`, m; `turn`, rad): what a place read before the step is
    turned into -- and, where its scans of the room say otherwise, by them
    (`mdx`, `mdy`, #718); `feetDown` false where its legs went back to
    standing before both its soles read down (#740). `way_in` is the
    unplug's own steps' alone (#837): with no LIDAR, a walk straight back
    with its plug in, back over its own way in to the seat, goes where no
    look sees; every other step is refused there as unseen."""

  @abc.abstractmethod
  def verb_step_routine(self, ahead: float, left: float = 0.0, turn: float = 0.0) -> Routine:
    """A procedure's `step` (`steps._step`): the body's step (`step_routine`)
    as a procedure asks it -- on the humanoid, the one walk a push a hanging
    hand reads is read in (#798's (b'), `HumanoidMission.stepping`); the
    loop's own steps call `step_routine`. Its patience is `step_routine`'s
    own default, as the verb's step always was: a procedure gives none."""

  @abc.abstractmethod
  def gaze_routine(self, down: float) -> Routine:
    """Its head's cameras turned `down` rad below their gaze standing --
    0 back to it -- as the body can: the humanoid, its head fixed on its
    trunk, bows (#493: a knob at the bottom of its colour camera's view
    from a step nearer), no deeper than leaves its head clear of what stands
    in front of it (#717). Returns once still there: None where it turned as
    asked, else how it was held -- the turn `asked` and the one taken
    (`bow`, rad), how far in front of its head that thing stands (`m`, `bow`
    then the one it leaves), and `pressed` where an arm it carried into
    something ended it."""

  @abc.abstractmethod
  def depth_cloud(self, width: int, height: int, min_z: float, frames: int = 1,
                  apart: float = 0.1) -> Routine:
    """Standing still, `frames` frames of its depth camera at `width` x
    `height` pixels and `min_z` (m, the part's nearest at that stream),
    `apart` s apart: the points it saw, (k, 3), the believed world frame,
    through its camera's pose in its model of itself (#493: the humanoid's
    D435). Its own body never in them."""

  @abc.abstractmethod
  def depth_pictures(self, width: int, height: int, min_z: float, frames: int = 1,
                     apart: float = 0.1) -> Routine:
    """`depth_cloud`, each frame's picture beside its points: a list of
    `perception.depth.DepthPicture`, the frames in the order they were
    taken, for a caller that asks where the camera stopped seeing (#636:
    a cloud alone cannot say). It looks exactly as `depth_cloud` looks:
    its points, in its order, drawing the same noise."""

  @abc.abstractmethod
  def hand_at(self, side: str) -> tuple[float, float, float]:
    """Where a hand's grip is, m, in the believed world frame: its arm's
    encoders and its IMU through its model of itself (#493), read afresh --
    each call draws on their noise, so what a procedure reads is
    `hand_sensed` (#721)."""

  @abc.abstractmethod
  def hand_sensed(self, side: str) -> tuple[float, float, float] | None:
    """`hand_at` as the hand's control loop last read it, at its last
    command: what a procedure's `read` and a move's stop condition read, at
    the encoders' own rate, drawing nothing more on their noise (#554,
    #721). None before that loop's first reading, and while a get-up has the
    legs (the loop reads nothing then)."""

  @abc.abstractmethod
  def hand_watched(self, side: str) -> tuple[float, float, float]:
    """`hand_at` for a WATCHER (#530: a person's page shows it): the same
    encoders and IMU through a model of itself of the watcher's own, its
    noise a stream of the watcher's own, so watching a flight never moves
    it -- a probe that read `hand_at` drew on the flight's stream and
    changed what the flight did (#525)."""

  @abc.abstractmethod
  def depth_watched(self, width: int, height: int) -> np.ndarray:
    """What its depth camera sees now, for a WATCHER (#530): a `height` x
    `width` frame of axial depth, m, NaN where the part returns nothing --
    on a camera and a noise stream of the watcher's own, as `hand_watched`,
    so watching never moves the flight. Its own body is never in it."""

  @abc.abstractmethod
  def move_hand_routine(self, side: str, pos, stiffness: float = 1.0,
                        speed: float = 0.06, patience: float = 20.0,
                        path=None, turns=None, verb: bool = False) -> Routine:
    """A hand that is out -- reached, and holding there or moved on --
    carried along a straight line to `pos`, the believed world frame, m, at
    `speed`, m/s, the turn it was asked to hold kept, at `stiffness` --
    through `path` first, where given: points walked in turn as one
    motion, from one posture that follows them all (`hand_follows`),
    turning to `turns`' at each (one a point of `path` and one at `pos`,
    world from grip, None keeping the one before) where they are given. The
    posture is the body's to choose (#493). Returns how it ended (`why`:
    "arrived", "held back" -- its command there, the hand held short of it
    -- "out of reach", "not out", "until" -- `stop_hand` stopped it --
    "let go" -- a `verb`'s, a grip it began with lost on its way, ended
    where the hand is (#742) -- "fell", "feet moved", "out of time"), in
    how long, how far the hand went (`moved`, m), how far short of where
    it was going it ended by its own reading (`shortM`, m: the whole way
    where no posture reached it and nothing moved; none where it ended
    "not out" or "fell") and where it ended up from
    where it began (`dx`, `dy`, `dz`, believed world frame, m). `verb`: a
    procedure's, whose posture the other hand's grip keeps (#719), and whose
    places stay where they are in the room while the body turns on its feet
    (#837), never the loop's own (a charge's) -- and a `verb`'s given `turns`
    arrives once its turn is there too, "held back" saying which held it
    (`heldBy`: "place" or "turn") and how far its turn was off (`turnRad`,
    #767)."""

  @abc.abstractmethod
  def hand_why(self, side: str) -> str:
    """Why a hand's last `reach_routine` ended short of holding there: "out
    of reach" (no posture it holds puts the pose in reach), "stopped short"
    (it stopped on its way: in, pushing on something or out of reach as the
    body truly stood; out, caught or pressing on something -- `hand_stopped`
    says which), "until" (`stop_hand` stopped it), "kept off" (#678:
    every way out, or home from there, would meet another robot's body;
    `hand_kept`), "own body" (#722: every way out would pass through its
    own trunk, so nothing moved), "swing" (#747: every posture that puts it
    there would swing an arm into what its depth camera saw, so nothing
    moved; `hand_swung`), "head" (#763: no posture keeps clear of what it
    saw, the first for its trunk -- into the posture or standing up from it;
    `hand_swung`), "fell", "out of time" -- or "" where it held (#493)."""

  @abc.abstractmethod
  def hand_stopped(self, side: str) -> dict | None:
    """What stopped a hand's last `reach_routine` on its way, where
    `hand_why` says "stopped short", by the rule that did (#743): `by`
    "pushed" (on its way in, the force it read at the hand past its line;
    `n`, N, that reading), "reach" (on its way in, out of reach from how
    the body truly stood), "caught" (on its way out, what its arm read
    would have tipped the body toward the hand) or "pressed" (on its way out
    from a hand a push stopped, what its arm read as it dragged on what it
    pushed would have tipped the body away from the hand, #821; or, a hand
    that held something, on whatever it met, #837) -- else None."""

  @abc.abstractmethod
  def hand_swung(self, side: str) -> dict | None:
    """What a hand's last `reach_routine` would have swung an arm into, where
    `hand_why` says "swing" (#747): `side` the arm, `part` its part, `m`
    how near it would have come, `at` where its depth camera saw what it
    would meet (x ahead, y left, z up, m, from where the body stood) -- or,
    where it says "head" (#763), what its first posture would have brought
    its trunk into: `part` (the torso or a part of its head), `m`, `at`,
    and `way`, "in" as it took the posture or "up" as it stood up from it --
    else None."""

  @abc.abstractmethod
  def hand_kept(self, side: str) -> dict | None:
    """How a hand's last `reach_routine` or `release_routine` was refused
    for another robot's body in its arm's way, the robot as the body's look
    as it began saw it (#678): `m` between the two middles, `x`, `y` where
    that robot stands in the stance frame, `home` (its way home, else its
    way out), `back` (a reach whose way home from there would meet it), and
    for a reach `other` (whether the other hand's way there keeps off it;
    None where that hand does not reach; "holds" where it is out holding
    something and kept the body's posture, #719; "own" where its every way
    there passes through the robot's own trunk, #722) -- else None."""

  @abc.abstractmethod
  def posture_kept_by(self, side: str) -> str | None:
    """The other hand -- "left" or "right" -- out at its work with its
    gripper reading it held something as this hand's last `reach_routine`,
    `move_hand_routine` or `pull_routine` was asked, so that the body kept
    the posture it was in (#719's option 2), else None."""

  @abc.abstractmethod
  def arm_kept(self) -> dict | None:
    """Whether a hand that is out could not come home now: every way home
    it has -- or, its gripper holding something, to the side a walk carries
    it at (#682: then `carried`) -- would meet the body of another robot the
    body sees (one look, #678) -- `hand`, and `m`, `x`, `y` as `hand_kept`
    says them -- else None, with no hand out none, and no look. A walk
    brings the arms home or to its side first, so the walk verbs refuse to
    walk then (`steps.ARM_KEPT_OFF`); the loop's own walks wait for it
    (`HumanoidMission.ARM_WAIT_S`)."""

  @abc.abstractmethod
  def carrying(self, side: str) -> bool:
    """Whether a hand is CARRIED (#682; Ben, 2026-11-12): its gripper said
    it held something as a walk began, so the walk took its arm to the
    side it carries at -- the forearm folded up, the hand at the hips,
    turned as it was against the floor -- and holds it there, its gripper
    shut, until a reach takes it out again or a withdraw home."""

  @abc.abstractmethod
  def arm_held(self, side: str) -> bool:
    """Whether an arm's way home stopped where something holds it (#693's
    live family; `humanoid.reach.HELD_S`, `STALL_S`, `TIP_BACK_S`,
    `HOME_TIP_S`): its drivers read it off its rest with its rest commanded,
    or off its command part-way there (a stall), or its trunk tipped or what
    the arm read would have tipped the body over (#818), and -- raised and
    sent home again `LIFTS` times where it could be, held again, or with
    another robot by, or its raise held too -- it was left there, pressing on
    nothing, part-way out it may be: out, until a withdraw or a walk sends it
    home again. A walk goes with it as it is held and says so
    (`steps._carried`'s `armHeld`)."""

  @property
  def lifts_kept(self) -> list[dict]:
    """Each hand a walk carried though its first lift fell short, because a
    pull had raised what it holds before (#837; `HumanoidMission._came_away`):
    `t`, `hand`, the size of the force on it at the lift's end (`pushN`), the
    lift's word (`why`) and rise (`went`). For a flight's row (`liftsKept`); no robot
    is told it. None, on a body with no lift."""
    return []

  @property
  def lifts_near(self) -> list[dict]:
    """Each walk's lift that left a posture as too far from the one its body
    was asked as it began (#837; `humanoid.reach.LIFT_NEAR`): when (`t`), the
    `hand`, the posture `held` as the lift began, whether `at` its `start` or
    on its `way`, the posture `left`, the one `took` instead or None (one
    taken later on its way is not told), how far `up` the hand went, m, and
    whether the walk `kept` it -- None and False where the lift was cut short
    (a fall, a stand-up, a run stopped). For a flight's row (`liftsNear`):
    with none, the flight is the one flown without the bound; no robot is
    told it. None, on a body with no lift."""
    return []

  @property
  def floor_share(self) -> dict | None:
    """What its depth camera reads long or short by its own floor (#837;
    `humanoid.mission.FloorShare`): the `share` kept, the `frames` that
    taught it, those it was `used` in, and the `points` at its knees' height
    it took out of what its memories read. For a flight's row (`floorShare`);
    no robot is told it. None where the body has no such rule on."""
    return None

  @property
  def low_kept(self) -> list[dict]:
    """With no LIDAR, each time a step's way was asked of its memory of the
    floor with a cell by it that counted only by one of that memory's rules
    for a low thing met again (#837; `humanoid.mission.FloorMemory`): `t`, how
    many `cells` whose low flag outlived a free word (`outlived`), and how far
    along its way the step was refused, m (None: let go) -- `without` either
    rule, and as it was, `m`; and where any counted only by a neighbour's flag
    (`beside_low`), how many `beside`, and the same `withoutBeside`, that rule
    alone left out. For a flight's row (`lowKept`): one with none is the
    flight as without them. No robot is told it."""
    return []

  @property
  def lean_walks(self) -> list[dict]:
    """With no LIDAR, each walk of a step whose every look was taken leaning
    (`humanoid.body.STEP_LEVEL_WAIT_S`), asked of its memory of the floor
    instead (#837): `t`, how far off the way it faced its walk lay, `deg`,
    and how far along its way it was refused, `m`, or None: let go -- and
    where what that look itself showed stopped it, `shown`: how it kept off
    (`by`) and how near (`m`). For a flight's row (`leanWalks`): one with
    none is the flight as when each such walk was refused. No robot is told
    it."""
    return []

  @property
  def head_kept(self) -> list[dict]:
    """With no LIDAR, each walk of a step and each look's bow that what its
    depth camera saw from `humanoid.mission.OVER_SEEN_Z` (0.93 m) up answered
    otherwise than what it saw from `OVER_Z` (1.05) would have (#837): `t`;
    `act`, "stopped" (a walk the higher number lets on) or "bow" (one it leaves
    deeper);
    `m`, how near what it kept off stood; and `without`, by the higher number,
    how near a walk's own did (None: nothing), or the bow, rad, beside the one
    taken (`bow`). For a flight's row (`headKept`): one with none is the flight
    as it was at `OVER_Z`. No robot is told it."""
    return []

  @property
  def searches_opened(self) -> list[dict]:
    """With no LIDAR, each time one of two rules of a find's search acted
    (#837; `humanoid.places`): `t`, the address it searched round (`near`), m
    on its map, and `act`: "way", a way on it went to (`at`) that a look round
    made after all at a way on had in open sight, and so would have shut; or
    "walk", its walks measured from the floor the robot can get to (`at`) and
    not from the address's own, which none of them led out of (`was`). For a
    flight's row (`searchesOpened`): one with none is the flight as without
    them -- but for a way on exactly `SEARCH_STEP_M` off its building's rectangle,
    whose mark rounding can miss. No robot is told it."""
    return []

  @abc.abstractmethod
  def stop_hand(self, side: str) -> bool:
    """A hand's move stopped now and held where it is, as its own stops
    hold it (#554: a procedure's stop condition, `steps._guarded_routine`):
    a reach's arm where it is commanded, on its way out or in; a carry's or
    a pull's hand where it is -- each move then ending as "until"
    (`hand_why`, the routine's own `why`). True where a move was under way;
    False, nothing changed, where none was."""

  @abc.abstractmethod
  def pull_routine(self, side: str, direction, limit_n: float, distance_m: float,
                   speed: float = 0.06, patience: float = 30.0, give: bool = True,
                   verb: bool = False) -> Routine:
    """THE PULL, a FORCE MOVE (#525): a hand that is out pulled -- or
    pushed -- along `direction` (the believed world frame) with at most
    `limit_n`, N, as the hand reads it, and at most `speed`, m/s; across
    that way, `give`, the hand yields to what pushes it (no faster than its
    speed allows) and its turn gives to what it holds, but about the jaws'
    own line -- or, not `give`, it holds its line and its turn: hybrid force
    and position. Until it has gone
    `distance_m` along its way, it is held fast (pushing with its whole
    force and not moving), its grip lets go, it can reach no further, its
    feet move, or `patience` runs out; then it holds where the hand is.
    Returns how it ended (`why`: "distance", "held fast", "let go", "out of
    reach", "not out", "until" -- `stop_hand` stopped it -- "fell", "feet
    moved", "out of time"), in how long,
    how far the hand went (`moved`) and along its way (`along`), where it
    ended up from where it began (believed world frame, m), the way the hand
    was going at its end (`direction`, a unit vector: what it held allowed),
    the hardest it pushed along its way (`force`, N) and its arm's joints
    its drivers read on their stop as it ended (`stops`, by name: #744, held
    fast there is its own arm's hold, never what it pulls). `verb`: as
    `move_hand_routine`'s."""

  @property
  @abc.abstractmethod
  def stance(self) -> tuple[float, float, float]:
    """Where it believes its STANCE is, (x, y, heading): the frame its
    hands' work is put in -- the humanoid's between its soles (#507), a
    body with no hand its own pose -- what a procedure's hand verbs say
    their places in (#493)."""

  @property
  @abc.abstractmethod
  def reckoned(self) -> tuple[float, float, float]:
    """Its STANCE by its legs' own reckoning, (x, y, heading): `stance` less
    every correction from outside that reckoning (a scan match, a
    station's look), which moves the belief and never the feet -- so only
    how it moves means anything: where the feet went while a verb ran
    (#746: `reach.*`, `withdraw.*`, as a `step` measures its own walk). It
    reads nothing afresh."""

  #: How many of its legs' readings have NOT read both soles planted,
  #: counted up (#803): #740's rule over each reading's last 0.1 s
  #: (`odometry.PlantedRun`, off its model of itself), a reading its get-up
  #: took the legs from among them. A verb over which it stood still stood on
  #: planted soles, and a reach's and a withdraw's feet that turned under
  #: `steps.PLANTED_TURN_RAD` went nowhere (`steps._feet_went`): a bow
  #: carries the pelvis over planted feet, and the reckoning read about 1 cm
  #: of it as the feet moving. None for a body that does not say -- the
  #: stub's, unless a test sets a count -- its feet read as reckoned.
  unplanted: int | None

  # ---- posture and rest ----------------------------------------------------

  #: Resting: the humanoid rests standing (`humanoid.way`).
  resting: bool
  #: Its posture, as the wire carries it (issue #387): `standing` or
  #: `getting_up`. Resting is never a fall. A body that rights itself is
  #: down, for the death seam, while it is `getting_up` (#684).
  posture: str
  #: Whether it gets itself up from a fall (issue #387): the humanoid's
  #: get-up policy does; a body that cannot waits for somebody.
  rights_itself: bool
  #: The falls its own fall watch has taken, counted up: what a fall IS is
  #: the body's to say (#493's grader asks) -- the humanoid's trunk 35 deg
  #: off the posture its legs hold and off upright both, by its IMU, or its
  #: pelvis sunk (`humanoid.getup`), each the moment its get-up takes over.
  falls: int
  #: How often a procedure's hand took or kept a grip half a turn round from the
  #: one asked, or was refused one that turns what it holds over (#837,
  #: `humanoid.reach.HALVES`): a record, for rows.
  half_turns: dict[str, int]
  #: Its ways out (`reach`) of a hand that held something, a record for rows
  #: (#837, `humanoid.reach.Reach._full_out`): `ways`, how many; `mostNm`, the
  #: most the arm's reading tipped the body away on one the rule did not stop,
  #: N m; `stops`, each it did: {t, hand, tipNm, roomM -- how far inside its
  #: soles the body stood, as it reads itself}. No robot is told it.
  full_outs: dict
  #: The ways home its arms went that were judged on the posture going home
  #: beside them (#837, `humanoid.reach.Reach.homes_turned`), {} where none was,
  #: a question never counted: `read`, how many; `changed`, how many went
  #: another way than judged on the body held still; and `ways`, each the body
  #: going home picked otherwise, `by` saying whose way it went: "turning", or
  #: the held body's, "held" where another robot stood in that pick, "touched"
  #: where that pick was straight and a touch had ended the hand's last move, or
  #: something had held its way home. A record, for rows (`homesTurned`).
  homes_turned: dict
  #: What its drives' second plans did, as a flight's row carries it (#837,
  #: `Navigator._second_way`), {} where nothing: `secondWays`, a [sim s, act]
  #: each time what a drive's plans go by turned to that act -- "second", the
  #: second plan taken, today's finding no way or a long one; "asked", none made
  #: round another robot whose disc alone cuts the way, which is asked aside
  #: first (one over 3 m off, once the walk is near it), whether or not one had a
  #: way -- and past the first 40 how many more (`secondWaysMore`); and
  #: `secondPlans`, how many plans were one or the other, those no drive made
  #: among them (`Navigator.second_plans`). Beside them `tollPlans`: how many
  #: plans had a wall's unseen end to pay for on their map, and how many of
  #: their ways passed one (`Navigator.toll_plans`). ⚠ Those are the ways that
  #: PAID: a flight the toll sent another way reads like one it never touched,
  #: so whether it turned one is read off the way and the seconds. A record for
  #: rows: no save carries it, no robot is told.
  second_ways: dict
  #: Every hand hanging at rest its arm drew in for a push it read, or did
  #: not (#798, `humanoid.reach.Reach._draw_in`), in the order they came: each
  #: {t, side, did -- "drawn", "refused" or "held" --, n: the push read, N}.
  #: Evidence for the log alone (`HubLifecycle._draw_in_step`).
  draw_ins: list
  #: Where a rule of its body's spared what a hand had met or holds, by kind
  #: (`humanoid.reach.Reach.hand_eased`), {} where none acted: `home`, each way
  #: home a hand caught on its way out went from where it was, never 8 cm back
  #: along its fingers first, and `elbow`, each that a hand that let go of what
  #: it pulled went elbow first, as [sim s, side]. A record, for rows
  #: (`handEased`): no robot is told it.
  hand_eased: dict
  #: Every time its posture stood still for a trunk something held down as it
  #: came up (`humanoid.reach.TRUNK_HELD_RAD`), in the order they came: each
  #: {t, s: how long, rise: how long so far in that rise, s}. Evidence for the
  #: instruments' rows alone (`attempts.trunk_waited`).
  trunk_waits: list
  #: What the faces that hold its place while it stands moved its belief by,
  #: with no LIDAR (`mapping.facehold`): {times, cm: in all, mostCm: the most
  #: a face said it was off by}, and what the walls among them turned its
  #: heading by as it stood (`HumanoidMission._walls_turn`): {turns: how often
  #: they took back what its gyro ran on by, deg: how much in all, mostDeg: the
  #: most at once, corrected: how often they turned it further than that}; {}
  #: where neither did anything. A record, for rows (`faceHeld`): no robot is
  #: told it.
  face_held: dict
  #: How far its belief trembled, m, with no LIDAR: what its folded frames' own
  #: moves came to beyond the walk they were counted as, which ages its walls
  #: (`HumanoidMission._count_walk`); 0.0 with one. A record, for rows
  #: (`swayM`): no robot is told it.
  sway_m: float
  #: How long it hung by an arm in all, s, with no LIDAR: its legs stepping on
  #: with its trunk pulled over, its belief taking none of what they counted
  #: (`HumanoidMission._hangs`); 0.0 with one. A record, for every row
  #: (`hungS`: at 0.0 the flight is the one without that rule): no robot is
  #: told it.
  hung_s: float
  #: How far its legs' count by the middle between its soles parted from the one
  #: by a corner of one of them, stand by stand, summed, m, with no LIDAR
  #: (`humanoid.odometry.BOTH_TICKS`); 0.0 where it never held the middle. A
  #: record, for rows (`middleCm`, where it did): no robot is told it. ⚠ Read it
  #: as a mark that the rule acted, not as a distance: one tick with a sole read
  #: off flat ends a stand here, and the next adds afresh.
  middle_m: float
  #: Every time the walls it remembers moved its place (`settle_place`), in the
  #: order they came: each {t, by: for each way it was moved along, {wall: which
  #: way the wall lies, at: where it is kept, [x, y], cm: how far it moved, its
  #: sign along +x or +y}}. A record, for rows (`wallsPaid`, where one did): no
  #: robot is told it.
  walls_paid: list
  #: Every move of an empty hand ended because the body stood on its toes
  #: (`humanoid.reach.TOES_ROOM_M`), in the order they came: each {t, side,
  #: move: "carry" or "pull", room: to the nearest edge of its soles the hand
  #: was out past, m, out: how far out the hand was, m}. Evidence for the
  #: instruments' rows alone (`attempts.toes_stopped`).
  toe_stops: list
  #: Every rise its body gave up under a move of an empty hand, its room to its
  #: toes run short (`humanoid.reach.RISE_ROOM_M`), in the order they came: each
  #: {t, side, move: "carry" or "pull", inward: whether the hand was on its way
  #: back in, room: read as it was given up, m, at: the posture held there}.
  #: Evidence for the instruments' rows alone (`attempts.rises_stopped`).
  rise_stops: list
  #: Every pull of a closed hand ended as it drew the body over its toes instead
  #: of moving what it held (`humanoid.reach.DRAWN_ROOM_M`), in the order they came:
  #: each {t, side, room: the body's to the nearest edge of its soles the hand was
  #: out past, m, went: how far along its way the hand read it had gone, its body's
  #: own tipping in it, m, tip: what it read tipping the body toward it, N m}.
  #: Evidence for the instruments' rows alone (`attempts.drawn_stopped`).
  drawn_stops: list
  #: Every run of ticks the solve of an arm that is out was made again in, the
  #: joints on their stops left out (`humanoid.reach.Reach._follow`), in the
  #: order they came: each {t, to: when it began and its last, s, side, phase:
  #: the hand's, n: how many solves, kept: in how many the arm was left as it
  #: was} -- and each run of ticks it would have been and was left to the solver
  #: for a hand beside its body (`BESIDE_M`), its `beside` True. Evidence for the
  #: instruments' rows alone (`attempts.solved_again`).
  solves_again: list
  #: Every posture the body ended where it had got to because its trunk carried
  #: an arm that keeps no hand at work into something
  #: (`humanoid.reach.TRUNK_PRESS_N`), in the order they came: each {t, side,
  #: way: "up" or "down", n: the push along it, N, phase: the arm's}. Evidence
  #: for the instruments' rows alone (`attempts.presses_stopped`).
  press_stops: list
  #: Every hand the body eased as its reach arrived pressing on along its
  #: fingers (`humanoid.reach.ARRIVED_EASE_N`), in the order they came: each
  #: {t, side, n: that push, N}, and -- `procedure.steps.run_verb` adds them --
  #: `verb`, the one it arrived in, and `then`, the next begun. Evidence for the
  #: instruments' rows alone (`attempts.arrivals_eased`).
  eased_arrivals: list
  #: Its reaches whose place was carried through a turn the body counted
  #: between planning them and the hand going in (#837,
  #: `humanoid.body._Place`), a record for rows: `reaches`, how many, a turn of
  #: any size; `mostDeg`, the largest turn, deg. No robot is told it.
  places_carried: dict
  #: Its procedures' moves of a hand (`move_hand_routine`, `verb`) whose places
  #: were carried so for as long as they ran (#837, `humanoid.body._Move`), {}
  #: where none was: `moves`, how many, a turn of any size; `mostDeg`, the
  #: largest turn a move ended at, deg. A record for rows (`movesCarried`). No
  #: robot is told it.
  moves_carried: dict
  #: Every turn of a procedure's `face`, in the order they came: each {t, m:
  #: the furthest its pelvis was from where the turn began, by its belief
  #: (less, with no LIDAR, what corrections moved it),
  #: rad: the most a joint of its arms grew further off its command since the
  #: turn began, held 0.3 s, ended: None, or what ended it for a hand caught --
  #: by: "caught" or "carried" (or "again": refused where one was ended, the
  #: hand and joint that one's, the rest 0), s: since the walking legs had it, m, hand,
  #: joint, rad: that joint's growth at the last step, not the held one}.
  #: Evidence for the instruments' rows alone (`attempts.face_carried`).
  face_turns: list
  #: How long a fall may last before it is the `stuck` death, s: a body that
  #: rights itself, its get-up's MEASURED budget, timed from the get-up's
  #: start; one that cannot, `TOPPLE_HOLD_S` past `TOPPLE_TILT_RAD`.
  stuck_after_s: float
  #: The trunk's pitch forward that the posture its legs hold puts it at,
  #: rad: what a topple is read past (`TOPPLE_TILT_RAD`: the lifecycle's
  #: `down`, and the death seam's for a body that cannot right itself), off
  #: it or off upright, the nearer (#724). 0 for a body that stands only
  #: upright; the humanoid's bow (`Reach.held_pitch`), whose deepest, 63
  #: deg, is past the seam's 60 (#559).
  held_pitch: float

  @abc.abstractmethod
  def stand_routine(self) -> Routine:
    """Out of it."""


def members() -> frozenset[str]:
  """Every name the interface declares: what `tests/test_body.py` lets a
  module on the loop's side of the seam read off a body."""
  return frozenset({n for n in vars(Body) if not n.startswith("_")}
                   | set(Body.__annotations__))


def body_for(model, data, handle: RobotHandle = FIRST, **kw) -> Body:
  """The body this robot IS, in this world: the one choice a lifecycle
  built without one makes (`HubLifecycle(body=None)`) -- the humanoid
  (`humanoid/body.py`, #507), found by this robot's names; a world with no
  robot of ours under them is refused. `kw` is its navigation: the map
  bounds, its policies, the viewer and pacing -- and `noise`, whose noise
  it draws (`humanoid.senses.Noise`: the robot's own unless an instrument
  keys a flight), `sensors`, which senses feed it (`navigator.SENSORS`,
  "lidar" unless named), and `judge`, a passive LIDAR beside the cameras
  (`net`, an instrument's safety net of it: `HumanoidMission.net`), and
  `eye`, what draws its colour cameras under "cameras"
  (`perception.eye_frames.EyeSpec`; none draws none), and `d435`, its
  depth camera's error (`perception.depth.Unit`, or a preset's `Units`
  naming each robot's; none, the part as built)."""
  if is_humanoid(model, handle):
    from pluggybot.humanoid.body import HumanoidBody
    return HumanoidBody(model, data, handle=handle,
                        **{k: v for k, v in kw.items()
                           if k in ("grid_bounds", "policy", "walk", "viewer", "realtime",
                                    "noise", "sensors", "judge", "net", "eye", "d435")})
  raise ValueError(f"no body under {handle.root!r} in this world: the humanoid "
                   "is the body (the rover left in #376, the quadruped in #559; "
                   "`rover-final` and `quadruped-final` have them)")


def is_humanoid(model, handle: RobotHandle = FIRST) -> bool:
  """Does this robot walk on two legs (#507)? Its left hip's pitch, by
  name."""
  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                           handle.el("left_hip_pitch")) >= 0


# ---- the stub: a body with no physics ---------------------------------------

#: The stub's world: a floor and nothing else. It compiles in a millisecond,
#: steps in microseconds, and carries no robot to be deleted with a body.
STUB_WORLD = """<mujoco model="stub">
  <worldbody><geom name="floor" type="plane" size="20 20 0.1"/></worldbody>
</mujoco>"""


class _StubStepper:
  """Steps the stub's world: no actuators, one `mj_step`, the hooks."""

  STILL = ()

  def __init__(self, body: "StubBody") -> None:
    self.body = body

  @property
  def model(self):
    return self.body.model

  @property
  def data(self):
    return self.body.data

  def apply(self, command) -> None:
    pass

  def after_step(self) -> None:
    for hook in self.body.step_hooks:
      hook()
    for hook in self.body.last_hooks:
      hook()

  def step(self, command) -> None:
    self.apply(command)
    mujoco.mj_step(self.body.model, self.body.data)
    self.after_step()


class StubBody(Body):
  """A body that does nothing physical (issue #380). Every manoeuvre
  arrives at once, as asked; every sensor answers what the test set:
  `on_charger` what `charging` says, `attitude` its IMU, `hands` and
  `grips` its hands. Time passes only where a routine waits
  (`hold_routine` and its kin step the stub's world), so the lifecycle's
  seams tick as they do on a real body. What a test that needs the
  lifecycle's BOOKKEEPING -- the mind, the economy, the record -- builds it
  on, instead of the humanoid: `HubLifecycle(*StubBody.world(),
  body=StubBody(...))`."""

  STILL = ()
  level_tilt_rad = math.radians(1.5)
  #: (a test sets the stack whose save it reads)
  sensors = "lidar"
  d435 = PART
  posture = "standing"
  rights_itself = False
  falls = 0
  #: (no hand's turn: a fresh dict each, so no stub shares one)
  half_turns = property(lambda self: {})
  #: (no arm: no way out)
  full_outs = property(lambda self: {})
  homes_turned = property(lambda self: {})
  #: (no planner: no second plan)
  second_ways = property(lambda self: {})
  #: (no legs: its feet read as reckoned -- a test sets a count)
  unplanted = None
  #: (no arm: nothing drawn in -- a tuple, so no stub shares a list)
  draw_ins = ()
  hand_eased = property(lambda self: {})
  #: (nor a trunk to hold down)
  trunk_waits = ()
  #: (nor a face to hold its place by)
  face_held = property(lambda self: {})
  #: (nor a belief that trembles)
  sway_m = 0.0
  #: (nor an arm to hang by)
  hung_s = 0.0
  #: (nor soles to stand on)
  middle_m = 0.0
  #: (nor a wall to remember)
  walls_paid = ()
  #: (nor a hand to stop)
  toe_stops = ()
  #: (nor a rise)
  rise_stops = ()
  #: (nor a pull that draws it over)
  drawn_stops = ()
  #: (nor an arm to solve again)
  solves_again = ()
  #: (nor an arm to press)
  press_stops = ()
  #: (nor a hand to ease)
  eased_arrivals = ()
  #: (nor a reach that plans)
  places_carried = property(lambda self: {"reaches": 0, "mostDeg": 0.0})
  moves_carried = property(lambda self: {})
  #: (nor carried anywhere as it turns)
  face_turns = ()
  stuck_after_s = 2.0
  held_pitch = 0.0
  head_camera = None

  @staticmethod
  def world():
    """A fresh (model, data) of `STUB_WORLD`."""
    model = mujoco.MjModel.from_xml_string(STUB_WORLD)
    return model, mujoco.MjData(model)

  def __init__(self, model=None, data=None, handle: RobotHandle = FIRST,
               pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
               rack=None, grid_bounds=(-3.0, -3.0, 7.0, 7.0),
               draw_w: float = 0.0, charge_w: float | None = None) -> None:
    from pluggybot.mapping.occupancy_grid import OccupancyGrid
    if model is None:
      model, data = self.world()
    self._model, self._data = model, data
    self.handle = handle
    self._hooks: list = []
    self._last_hooks: list = []
    self._stepper = _StubStepper(self)
    self.x, self.y, self.theta = (float(v) for v in pose)
    gx0, gy0, gx1, gy1 = grid_bounds
    self.grid = OccupancyGrid(x_min=gx0, y_min=gy0, x_max=gx1, y_max=gy1,
                              resolution=0.05)
    self.rack = self.rack_prior = rack or RackPose(0.0, 0.0, 0.0)
    self.rack_discovered = False
    self.draw_w = float(draw_w)
    #: the charger's net rate into its pack, W; None is `power.CHARGE_W`
    self.charge_w = charge_w
    #: what the test set: the charger's contact, the root's attitude
    self.on_charger = False
    self.attitude = (1.0, 0.0, 0.0, 0.0)
    #: ...and its colour cameras' newest pictures (`camera_frames`): none
    self.frames = None
    #: every place it was sent, in order
    self.went: list[tuple[float, float]] = []
    #: ...its world's stations by name, where a test gives it several (#560;
    #: else its one rack), and where another robot stands, for
    #: `peer_on_the_goal`
    self.stations: dict = {}
    self.peers_on: list[tuple[float, float]] = []
    #: the places it knows (a test sees them in, `places.see`), and the tags
    #: a find was asked for, in order
    from pluggybot.home.areas import area_ids
    from pluggybot.mapping.places import Places
    from pluggybot.perception.tags import BOARD_TAG_IDS, PLATE_TAG_IDS
    self.places = Places(ids=(*PLATE_TAG_IDS,
                              *(t for ids in BOARD_TAG_IDS.values() for t in ids),
                              *area_ids()))
    self.found: list[int] = []
    #: ...where it sent each hand, and which grips hold (#507): a hand
    #: shut where a test sent it holds, as the stub's every walk arrives.
    self.hands: dict[str, tuple] = {}
    self.grips: dict[str, bool] = {}
    #: ...and how often a verb said a grip lost what it held (#837)
    self.grips_lost = 0
    #: ...and which hands a walk carries (#682): out, their grips holding;
    #: and which arms' ways home a test says were held (#693's family)
    self.carried: set[str] = set()
    self.held_arms: set[str] = set()
    #: ...the force each was last shut with (#525), how wide what a shut
    #: hand holds is, m, and which grippers are shut (each starts so)
    self.squeezes: dict[str, float | None] = {}
    self.held_gap = 0.026
    self.shut: dict[str, bool] = {}
    #: ...and the hands a test says reach nothing (#493): a reach with one
    #: is out of reach -- or, `unturned`, nothing turned as asked -- and the
    #: turns a carried hand was asked to take, (side, verb, turn) in turn,
    #: each carry's path, (side, path, pos, turns), and each pull asked
    #: (#525), (side, direction, force, distance, give)
    self.out_of_reach: set[str] = set()
    self.unturned: set[str] = set()
    self.turned: list[tuple] = []
    self.carried_paths: list[tuple] = []
    self.pulled: list[tuple] = []
    #: ...and each step asked (#525), (ahead, left, turn), and how a bow
    #: is held, as `gaze_routine` says it (#717; a test sets it)
    self.stepped: list[tuple] = []
    self.bow_held: dict | None = None
    #: ...and each tag it was asked to watch (#554), None a stop, and what
    #: a test says its newest reading is (`sighting`'s shape)
    self.watched: list = []
    self.sight: dict | None = None
    self._why: dict[str, str] = {}
    #: ...and what a test says stopped a hand's reach on its way (#743,
    #: `hand_stopped`'s shape)
    self.stopped: dict[str, dict] = {}
    #: ...and what its posture would have swung an arm into (#747,
    #: `hand_swung`'s shape)
    self.swung: dict[str, dict] = {}
    self.forgot = 0
    #: ...and how many of those were a true death's (`forget_world`'s
    #: `new_robot`)
    self.new_robots = 0
    #: ...what moved its belief (a test puts records in), the fixtures it
    #: was lost at, and whether a search finds one (a test sets it)
    self.belief_events: list[dict] = []
    self.match_counts: dict = {}
    self.lost_at: list[str] = []
    self.finds_fixture = False
    self.last_drive = None
    self.working = False
    self.docked = self.resting = False
    #: ...when it last moved, and when its LIDAR last saw each other robot,
    #: by root (a test sets them; `seen_at` answers them as they are)
    self.moved_at = 0.0
    self.sightings: dict[str, float] = {}
    #: ...and where its camera places each, by root (a test sets them;
    #: `placed` answers them, else the word under "cameras")
    self.placements: dict = {}
    self.others = []
    self.ask_way = None
    #: whether it makes way when asked (a test sets it), and every ask:
    #: (route, by)
    self.makes_way = False
    self.way_asked: list[tuple[list, str]] = []
    #: ...and every seat it asked a robot resting on to step off: (x, y)
    self.asked_off: list[tuple[float, float]] = []
    #: ...and whom its last dock's step to the seat was refused for (a test
    #: sets it with the dock that says so)
    self.seat_refused = None
    self.making_way = None
    self.way_refused = ""
    self.asides, self.last_aside = 0, None
    self.geom_ids = np.zeros(0, dtype=np.int32)
    self.peer_holds = self.collision_steps = 0

  model = property(lambda self: self._model)
  data = property(lambda self: self._data)
  step_hooks = property(lambda self: self._hooks)
  last_hooks = property(lambda self: self._last_hooks)
  stepper = property(lambda self: self._stepper)

  def run(self, routine, name=""):
    return tick.run(self._stepper, routine, name)

  def kept_state(self):
    return {"pose": [self.x, self.y, self.theta],
            "places": self.places.kept_state()}, {}

  def restore_kept(self, state, arrays) -> bool:
    self.x, self.y, self.theta = state["pose"]
    self.places.restore_kept(state.get("places"))
    return False

  def book_owed(self) -> bool:
    return False                          # it books nothing after a step

  def forgo_owed(self) -> None:
    pass

  def close(self) -> None:
    pass

  def _wait(self, seconds: float) -> Routine:
    for _ in range(round(seconds / self._model.opt.timestep)):
      yield self.STILL

  def start_at(self, x, y, yaw) -> None:
    self.x, self.y, self.theta = float(x), float(y), float(yaw)

  def go_to_routine(self, x, y, timeout=90.0, stop=None):
    self.went.append((float(x), float(y)))
    self.x, self.y = float(x), float(y)
    self.last_drive = {"why": "", "goal": (float(x), float(y)),
                       "seconds": 0.0, "shortM": 0.0}
    return True
    yield  # a routine that steps nothing

  def gave_up(self, record, peer="the other robot") -> str:
    return f"the drive gave up ({record.get('why')})"

  def face_routine(self, heading):
    self.theta = float(heading)
    return True
    yield

  def hold_routine(self, seconds):
    yield from self._wait(seconds)

  def look_around_routine(self):
    return
    yield

  def find_tag_routine(self, tag, near, patience, stop=None, resume=False):
    """Found at once where the test put the place in, and never otherwise:
    the stub searches nothing."""
    self.found.append(int(tag))
    p = self.places.get(tag)
    return {"tag": int(tag), "found": p is not None,
            "why": "found" if p is not None else "not found", "seconds": 0.0,
            **({"at": [p.x, p.y]} if p is not None else {})}
    yield

  def forget_world(self, new_robot: bool = False) -> None:
    self.grid.grid[...] = 0.0
    self.places.forget()
    self.forgot += 1
    self.new_robots += bool(new_robot)

  def settle_place(self) -> None:
    pass

  def lost_routine(self, fixture, stop=None):
    """Lost at once, its map forgotten, and found or not as the test set:
    the stub sees nothing to search for."""
    self.lost_at.append(fixture)
    self.forget_world()
    return self.finds_fixture
    yield

  def plan_frontier(self, blacklist):
    from pluggybot.behavior.navigation import plan
    return plan(self.grid, self.pose, blacklist)

  def reachable(self, points):
    return [True] * len(points)

  @property
  def pose(self):
    return self.x, self.y, self.theta

  def pose_xy(self):
    return self.x, self.y

  def true_pose(self):
    return self.pose

  def root_xy(self):
    return self.x, self.y

  def orientation(self):
    return self.attitude

  def footprint_centre(self):
    return self.x, self.y

  def as_seen(self, x, y):
    return x, y

  def from_seen(self, x, y):
    return x, y

  def seen_at(self, root):
    return self.sightings.get(root)

  def placed(self, root, word):
    return self.placements.get(root, None if self.sensors == "lidar" else tuple(word))

  def level(self) -> bool:
    w, x, y, z = self.attitude
    return 1.0 - 2.0 * (x * x + y * y) >= math.cos(self.level_tilt_rad)

  def start_discovery(self) -> None:
    pass

  def refresh_rack(self):
    return None

  def charge_standoff(self):
    x, y = self.rack.to_world(0.5, 0.0)
    return x, y, self.rack.heading

  def charge_seat(self):
    return self.rack.to_world(0.0, 0.0)

  def choose_station(self, free=None):
    """A stub's racks are its stations (`stations`, else its one rack): the
    one it is on the charger at, else the nearest of the free ones as the
    crow flies."""
    racks = self.stations or {"station": self.rack}
    if self.on_charger:
      return next((n for n, r in racks.items() if r == self.rack), "station")
    ways = {name: (r.to_world(0.5, 0.0), r.to_world(0.0, 0.0)) for name, r in racks.items()}
    if free is not None:
      ways = {name: way for name, way in ways.items() if free(*way)}
    if not ways:
      return None
    name = min(ways, key=lambda n: math.dist(ways[n][0], (self.x, self.y)))
    if self.stations:
      self.rack = self.rack_prior = racks[name]
    return name

  def dock_routine(self):
    self.on_charger = True
    return "stopped"
    yield

  def charging(self) -> bool:
    return self.on_charger

  def plugged_seat(self):
    """Its rack's seat while a test has it on the charger."""
    return self.charge_seat() if self.on_charger else None

  def anchor_at_dock(self) -> None:
    pass

  def dock_hold_routine(self, seconds):
    yield from self._wait(seconds)

  def redock_routine(self):
    return
    yield

  def undock_routine(self):
    self.on_charger = False
    return "arrived"
    yield

  def charge_trace(self) -> str:
    return "a stub body docks at once"

  def pack(self, capacity_wh, charge_scale):
    from pluggybot.power import Pack
    pack = Pack(capacity_wh=capacity_wh, charge_scale=charge_scale,
                draw_w=self.draw_w)
    if self.charge_w is not None:
      pack.charge_w = float(self.charge_w)
    return pack

  def depth_camera(self):
    return None

  def camera_frames(self):
    return self.frames

  def know_peer(self, root) -> None:
    pass

  def detect_tags(self) -> dict:
    return {}

  def build_cameras(self) -> None:
    pass

  def spot(self, tag, at_height=None):
    return None

  def watch(self, tag):
    """Noted (`watched`); what it reads is what a test put in `sight`."""
    self.watched.append(None if tag is None else int(tag))
    if tag is None:
      self.sight = None

  def sighting(self):
    return self.sight

  def peer_on_the_goal(self, x, y):
    near = min((math.dist(p, (x, y)) for p in self.peers_on), default=math.inf)
    return near if near <= 0.45 else None

  def _bodies(self) -> list[KeepClear]:
    return [KeepClear(*where()) for where in self.others]

  def plugged_on(self, x, y):
    """Off what the other robots say (`others`), as a body's own is."""
    return plugged_among(self._bodies(), x, y)

  def peer_by_seat(self, x, y):
    """Off where the other robots are placed and say they are (`others`)."""
    return nearest_by_seat(self._bodies(), x, y, SEAT_HELD_M)

  def seat_kept(self, sx, sy, seat):
    """Off where the other robots are placed (`others`), a body's width
    each (`SEAT_HELD_M`), under "cameras" (a test sets `sensors`); never one
    down or dead, as the body's."""
    if self.sensors == "lidar":
      return None
    up = [b for b in self._bodies() if not (b.down or b.dead)]
    return kept_on_way(up, (sx, sy), tuple(seat), lambda b: SEAT_HELD_M)

  def watch_for_peers(self, points):
    return None

  def make_way(self, route, by) -> bool:
    self.way_asked.append((list(route), by))
    self.way_refused = "" if self.makes_way else "no spot"
    return self.makes_way

  def ask_off(self, x, y, asked, beyond=()) -> bool:
    self.asked_off.append((x, y))
    return False

  def actuator(self, name) -> int:
    raise KeyError(f"a stub body has no actuator {name!r}")

  def ramp_routine(self, act, target, speed, settle=0.0):
    yield from self._wait(settle)

  def setpoint(self, act) -> float:
    raise KeyError(f"a stub body has no actuator {act!r}")

  def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                    turns=None, refuse=False, carry=True):
    if side in self.out_of_reach or (rot is not None and side in self.unturned):
      self._why[side] = "out of reach"
      return False
    self._why[side] = ""
    self.hands[side] = tuple(pos)
    self.carried.discard(side)
    return True
    yield

  def release_routine(self, side, refuse=False):
    self.hands.pop(side, None)
    self.grips.pop(side, None)
    self.carried.discard(side)
    self.shut[side] = False
    return "home"
    yield

  def grip_routine(self, side, closed, force=None):
    self.grips[side] = bool(closed) and side in self.hands
    self.shut[side] = bool(closed)
    self.squeezes[side] = force
    return self.grips[side] if closed else True
    yield

  def gripped(self, side) -> bool:
    return self.grips.get(side, False)

  def lost_grip(self) -> None:
    self.grips_lost += 1

  def grip_gap(self, side) -> float:
    """Shut on what a test put in it (`held_gap`), shut on nothing -- as
    each gripper starts -- or open, the Dex1-1's stroke."""
    if self.grips.get(side):
      return self.held_gap
    return 0.0 if self.shut.get(side, True) else 0.09

  def hand_force(self, side):
    return (0.0, 0.0, 0.0)

  def hand_follows(self, side, poses, rot=None) -> bool:
    """Anywhere: it has no body to be out of reach of."""
    return True

  def hand_reaches(self, side, pos, rot=None, verb=False) -> bool:
    """Anywhere, but with a hand a test put `out_of_reach` -- or, turned,
    `unturned`; no posture is kept."""
    return side not in self.out_of_reach and (rot is None or side not in self.unturned)

  def gaze_routine(self, down):
    """No head to turn: at once -- held as a test says (`bow_held`) where
    it bows."""
    return self.bow_held if down > 0.0 else None
    yield

  def verb_step_routine(self, ahead, left=0.0, turn=0.0):
    """The step as a procedure asks it: `step_routine`, which a test may
    stand in for."""
    return (yield from self.step_routine(ahead, left, turn))

  def step_routine(self, ahead, left=0.0, turn=0.0, patience=15.0, way_in=False):
    """The step at once, as asked -- its hands home, a hand that holds
    something carried (#682), turned, then walked; its asks kept in
    `stepped`."""
    self.stepped.append((float(ahead), float(left), float(turn)))
    # ...its hands home first, as a walk's are, but what holds is carried
    self.carry()
    c, s_ = math.cos(turn), math.sin(turn)
    dx, dy = c * ahead - s_ * left, s_ * ahead + c * left
    cw, sw = math.cos(self.theta), math.sin(self.theta)
    self.x += cw * dx - sw * dy
    self.y += sw * dx + cw * dy
    self.theta += float(turn)
    return {"why": "stepped", "seconds": 0.0, "dx": dx, "dy": dy, "turn": float(turn)}
    yield

  def depth_cloud(self, width, height, min_z, frames=1, apart=0.1):
    """No camera: nothing seen, after the time looking takes."""
    yield from self._wait(frames * apart)
    return np.zeros((0, 3))

  def depth_pictures(self, width, height, min_z, frames=1, apart=0.1):
    """No camera: no pictures, after the time looking takes."""
    yield from self._wait(frames * apart)
    return []

  def hand_at(self, side):
    """Where it sent the hand; hanging at its side, where it sent none."""
    x, y, _ = self.pose
    return tuple(self.hands.get(side, (x, y, 0.8)))

  def hand_sensed(self, side):
    """`hand_at`: a stub's hand is where it is, every command."""
    return self.hand_at(side)

  def hand_watched(self, side):
    """`hand_at`: a stub draws no noise to keep apart."""
    return self.hand_at(side)

  def depth_watched(self, width, height):
    """No camera: nothing returned anywhere."""
    return np.full((int(height), int(width)), np.nan)

  def _carried(self, side, to) -> dict:
    a = np.asarray(self.hand_at(side), dtype=float)
    self.hands[side] = tuple(float(v) for v in to)
    dx, dy, dz = (float(v) for v in np.asarray(to, dtype=float) - a)
    return {"seconds": 0.0, "moved": float(np.linalg.norm([dx, dy, dz])),
            "dx": dx, "dy": dy, "dz": dz}

  def move_hand_routine(self, side, pos, stiffness=1.0, speed=0.06, patience=20.0,
                        path=None, turns=None, verb=False):
    """The hand there at once, as asked (a hand that is out)."""
    self.carried_paths.append((side, list(path or []), tuple(pos),
                               None if turns is None else list(turns)))
    if turns is not None:
      self.turned.append((side, "move_hand", list(turns)[-1]))
    if side not in self.hands:
      return {"why": "not out", "seconds": 0.0, "moved": 0.0, "dx": 0.0, "dy": 0.0, "dz": 0.0}
    return {"why": "arrived", "shortM": 0.0, **self._carried(side, pos)}
    yield

  def hand_why(self, side) -> str:
    """Never short -- every reach holds at once -- but with a hand a test
    put `out_of_reach`."""
    return self._why.get(side, "")

  def hand_stopped(self, side) -> dict | None:
    """What a test put `stopped`: no reach of a stub's stops on its way."""
    return self.stopped.get(side)

  def hand_swung(self, side) -> dict | None:
    """What a test put `swung`: no stub's posture swings into anything."""
    return self.swung.get(side)

  def hand_kept(self, side) -> dict | None:
    """No other robot's body in any arm's way: none."""
    return None

  def posture_kept_by(self, side) -> str | None:
    """No posture to keep: none."""
    return None

  def arm_kept(self) -> dict | None:
    """No other robot's body in any arm's way home: none."""
    return None

  def carrying(self, side) -> bool:
    return side in self.carried

  def arm_held(self, side) -> bool:
    return side in self.held_arms

  def carry(self) -> None:
    """A walk's hand-over, as the body's (#682): a hand out whose grip holds
    is carried, every other comes home."""
    keep = {s for s in self.hands if self.grips.get(s)}
    self.carried = keep
    for s in list(self.hands):
      if s not in keep:
        self.hands.pop(s)

  def stop_hand(self, side) -> bool:
    """Its moves are done at once: none is under way to stop."""
    return False

  def pull_routine(self, side, direction, limit_n, distance_m, speed=0.06, patience=30.0,
                   give=True, verb=False):
    """The hand `distance_m` along `direction` at once: nothing holds it."""
    self.pulled.append((side, tuple(direction), float(limit_n), float(distance_m), bool(give)))
    if side not in self.hands:
      return {"why": "not out", "seconds": 0.0, "moved": 0.0, "along": 0.0, "dx": 0.0,
              "dy": 0.0, "dz": 0.0, "direction": list(direction), "force": 0.0, "stops": []}
    d = np.asarray(direction, dtype=float)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    to = np.asarray(self.hand_at(side), dtype=float) + float(distance_m) * d
    return {"why": "distance", **self._carried(side, to), "along": float(distance_m),
            "direction": [float(v) for v in d], "force": 0.0, "stops": []}
    yield

  @property
  def stance(self):
    return self.pose

  @property
  def reckoned(self):
    """`stance`: nothing corrects a stub's belief."""
    return self.stance

  def stand_routine(self):
    self.resting = False
    return
    yield
