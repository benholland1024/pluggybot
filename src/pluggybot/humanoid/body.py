"""The humanoid behind `Body` (issue #507, stages 3 and 4): its posture,
its senses and its arms -- what manipulation needs -- over its standing
policy (`humanoid.policy`) and its reach (`humanoid.reach`); and its walk,
over the `Navigator` (`humanoid.mission`: its map, its planner, its leg
odometry and IMU, its walking policy). A member this body cannot serve yet
says why (`NotImplementedError`).

WHERE IT BELIEVES IT IS: its pelvis, off its leg odometry and IMU, matched
to its map (`HumanoidMission.pose`); and its STANCE, the frame between its
soles that its reach works in (`humanoid.arms`), off that pose and where
its legs' encoders put the pelvis over its feet. Through the stance every
point it senses or is sent to goes between the world's frame and its own:
a tag its colour imager decodes, a hand's goal.
"""

import copy
import math

import mujoco
import numpy as np

from pluggybot import tick
from pluggybot.activity.station import SEAT_X, STANDOFF_X
from pluggybot.body import NOT_SEEN, SEAT_HELD_M, SEAT_KEPT, TOPPLE_HOLD_S, Body, RackPose, kept_on_way
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import parts as hp
from pluggybot.humanoid.arms import GRIP_S, HELD_GAP_M, HandGoal
from pluggybot.humanoid.policy import PITCH_RANGE, StandPolicy
from pluggybot.humanoid.mission import (DEPTH_PERIOD, KNEE_Z, LOW_MIN_Z, MOTION_EPS,
                                        STAND_BACK_S, STEP_SEEN_CELL_M, V_MIN,
                                        FloorMemory, HumanoidMission, seen_columns)
from pluggybot.humanoid import reach as reach_
from pluggybot.humanoid.reach import AT_EASE, HOLD_SPEED
from pluggybot.mapping import walls
from pluggybot.mapping.frontier import FREE_THRESH
from pluggybot.navigator import GRID_M
from pluggybot.perception.depth import DepthFrame
from pluggybot.perception.lidar import OVER_Z, robot_geoms
from pluggybot.perception.watch import TagWatch
from pluggybot.power import Pack
from pluggybot.robot import FIRST, RobotHandle

#: The command that holds it where it is: (forward m/s, sideways, turn
#: rad/s), the walking command stage 4's policy tracks.
STILL = (0.0, 0.0, 0.0)
#: Level enough for a reading to be a map's: its IMU's tilt under this.
LEVEL_TILT_RAD = math.radians(5.0)
#: The camera its tags are read off: the D435's colour imager, pitched at a
#: counter and the floor ahead (`model._trunk`), and its eye (#275): the
#: Camera Module 3 on the head, looking ahead.
TAG_CAMERA, HEAD_CAMERA = "color_eye", "nav_eye"
#: How much longer than `arms.GRIP_S` a shut gripper's word is waited
#: for, s, while its jaws stand open on something and squeeze it too
#: little to hold, read every `GRIP_READ_S`: a chest's knob
#: on its drop handle swung off a pad and back between the jaws, and read
#: at `GRIP_S` alone the grip said NOT HELD in 7 of 24 set-outs where the
#: pads held the knob 2 s later (#493).
GRIP_SETTLE_S, GRIP_READ_S = 1.5, 0.1
#: A gaze's bow is waited for this long at most, s (`gaze_routine`), and a
#: hand's way out and home this long (`release_routine`).
GAZE_WAIT_S, RELEASE_S = 4.0, 15.0
#: ...and its posture back at the stand after: `mission.STAND_BACK_S`.
#: A hand's carry or pull stops once the body's own odometry puts its
#: stance this far from where it began, m: a pull toward the robot dragged
#: it 0.3 m to the counter, its standing policy stepping under the arm
#: (#493). It reads the turn of the sole whose corner the count holds, 12 cm a
#: radian, and half of what one sole is dragged from the other: mostly, then,
#: that the body has been turned.
FEET_MOVED_M = 0.05
#: A STEP (`step_routine`, #525; SimNotes, "Stepping toward the work"): its
#: pace forward and back, m/s -- at the walker's slowest, 0.2, its feet slid
#: rather than lifted and its odometry counted the first stride backward:
#: asked 5 cm it went 16 and believed 5; backing up at 0.3 it went 4 cm and
#: believed it had gone FORWARD 1 -- and its turn, rad/s: at 0.6 the heading
#: sprang back 6-8 deg as the legs changed hands, at 1.0 it lands within 2
#: deg of the turn asked.
STEP_V, BACK_V, TURN_W = 0.3, 0.4, 1.0
#: ...stopped once what its legs reckon it has walked, and its speed times this,
#: s, reach the step asked -- its stride carries on that far, about 0.2-0.27
#: s of its pace -- and a turn this much short, rad.
STEP_STOP_S, TURN_STOP_RAD = 0.22, math.radians(0.5)
#: ...BLOCKED when it walks less than this, m, in this long, s, and given
#: this long, s; and stood still this long after, s, the standing policy's
#: own settle.
STEP_STUCK_M, STEP_STUCK_S, STEP_PATIENCE_S, STEP_SETTLE_S = 0.01, 1.0, 15.0, 0.5
#: ...its first window this long, s: from the standing policy's stance after
#: a reach a sidestep to the right slid up to 1.1 s before its first stride,
#: unseen by the legs' reckoning, and a 1 s window read it "blocked" (#560;
#: SimNotes, "Stepping toward the work"). ⚠ Not a foot's lift: the model of
#: itself read a sole 4-5 mm off through the slide that was under 2.
STEP_START_S = 2.0
#: A step's walk that went this little, m, by its own reckoning along the way
#: it was asked, did not walk (#649): "too short", never "stepped". ⚠ MEASURED,
#: on the walk as it is (`step_spike`'s floor sweep, SimNotes, "Stepping toward
#: the work"): the walker's stride starts 0.3-0.4 s in, and the pelvis alone
#: leans over planted feet before it, so an ask under about `STEP_SHORT_M`
#: often stops on the lean, its feet not having moved; the reckoning of a
#: stance that stayed reads up to 0.9 cm. Judged only where it asks this much.
STEP_LEAST_M = 0.01
#: ...and asked less than this, m, a walk may take no stride at all (its table
#: there, four stances and three draws an ask: 3 and 4 cm back never moved,
#: left went 0.7-3 cm, and from here up every ask went at least 2.7 cm).
STEP_SHORT_M = 0.06
#: A sidestep's `step.dy` reads this much less than its feet went, m, each
#: way (#649; the same sweep): the walker slides before its first stride, under
#: what the legs' reckoning can see -- to the left 1.2-3.7 cm over asks of 3-30
#: cm, to the right 0.6-2.4 (ahead and back, under a centimetre). Told to the
#: robot, never fed back: the reckoning is the legs'.
STEP_DY_SHORT_M = (0.01, 0.03)
#: ...and a step going left after a step ahead (`_step_walks`' two walks, the
#: second off the first's carry) much more: asked 3-10 cm ahead and 10-20 left,
#: its left read 1.3-19 cm short, 3-8 on average, its true left past the ask by
#: 2-6; to the right, 0.2-2.4 (#649, four stances and three draws an ask).
STEP_DY_LEFT_AFTER_M = 0.10
#: A STEP'S TURN IS THE STANCE'S (#649; SimNotes, "Stepping toward the work"):
#: the walker yaws its pelvis over planted feet for 0.2 s before a foot lifts,
#: so stopped on the pelvis's heading a few degrees' turn left the stance
#: where it was (asked 3, turned 0.3) and one of 15 to the right turned it 9.
#: A turn over `TURN_BIG_RAD` goes at the walker's pace to the pelvis's
#: heading, as ever; then short pulses of `TURN_W`, each read `TURN_SETTLE_S`
#: after (`TURN_SETTLE_BIG_S` after the walker's own, whose last foot is
#: landing), closed on the stance's own heading -- its reckoned turn is the
#: truth's to 0.2 deg -- until it is within `TURN_TOL_RAD`, at most
#: `TURN_PULSES` of them. ⚠ PULSES SHORTER THAN A STRIDE: under 0.2 s no
#: foot lifts and the stance twists 1-3 deg a pulse; at 0.25 s a foot lands
#: and it jumps 7-14. ⚠ NOT IN A WALKER STILL MOVING: read 0.3 s after its
#: own turn, a 0.14 s pulse moved the stance 7.8 deg where from rest it moves 2-3.
TURN_BIG_RAD, TURN_TOL_RAD = math.radians(6.0), math.radians(0.75)
TURN_PULSES, TURN_SETTLE_S, TURN_SETTLE_BIG_S = 8, 0.5, 0.7
#: ...one still this far off, rad, once its pulses are spent, its feet held,
#: reads "turned short" (a turn's flights ended within `TURN_TOL_RAD`, 144 of
#: 144); and the most its closing can take, s, over a step's patience.
TURN_MISS_RAD = math.radians(2.0)
TURN_CLOSE_S = TURN_SETTLE_BIG_S + TURN_PULSES * (0.14 + TURN_SETTLE_S)
#: A STEP KEEPS OFF ANOTHER ROBOT AS A WALK DOES (#670, `_kept_off`): the disc
#: a walk's plan keeps round that robot's middle, m, standing and lying, and
#: the walks' front stop turned to the step's way, m along it and either side
#: -- what its text says.
STEP_KEEP_M = HumanoidMission.OTHER_ROBOT_CELLS * GRID_M
STEP_KEEP_DOWN_M = HumanoidMission.DOWN_ROBOT_CELLS * GRID_M
#: ...but a charge's SEAT step with no LIDAR keeps a body's width off one
#: standing, the station's own rule for a held seat (`body.SEAT_HELD_M`): a
#: robot 0.62-0.68 m beside the seat, the disc's edge, left no way in once the
#: camera placed it a few cm nearer (#837; SimNotes, "The other robot by camera")
SEAT_STEP_KEEP_M = SEAT_HELD_M
STEP_FRONT_M, STEP_FRONT_HALF_M = HumanoidMission.FRONT_STOP_RANGE, HumanoidMission.FRONT_HALF_M
#: A STEP KEEPS OFF WALLS AND FURNITURE TOO (#717, Ben's option 1; `_Room`;
#: SimNotes, "A step into a wall, and the look's bow there"): its walk stops
#: before its stride's carry would bring its LIDAR within `STEP_WALL_M` of
#: what it reads at its head's height (`lidar.OVER_Z` and up; with no LIDAR,
#: its head of what its D435 saw from `mission.OVER_SEEN_Z` up), m -- or its
#: pelvis within `STEP_LOW_M` of what its depth camera has seen at its
#: knees' height, remembered where its belief placed it (`mission.KNEE_Z`,
#: `KneeMemory`: up close the camera sees none of a counter's face, and a
#: thigh pressed on it at 0.15-0.17 m) -- and, on a walk its memory of the
#: floor let go (past its look, or its every look taken leaning), of what that
#: memory met (`FloorMemory`,
#: `seen_before`: the knees' forget in `KNEE_S`, and the clear's bin, seen
#: once, stood 0.09-0.13 m past where its walks would stop). MEASURED: the
#: references' work spots kept 0.15 m clear of the first (the door's) and
#: 0.05 of the second. ⚠ ONLY
#: WHAT LIES AHEAD ALONG ITS WAY, AND BEGUN NEARER, IT MAY GO BUT NO NEARER
#: THAN `STEP_NEARER_M` LESS THAN IT BEGAN: a sideways step along a counter's
#: face or a wall goes on.
STEP_WALL_M = 0.30
STEP_LOW_M = 0.20
STEP_NEARER_M = 0.02
#: ...how many of the nearest it reads past, of either (a lone return is not
#: a surface: `box._agreed`).
STEP_NEAREST = 3
#: How near a step's way a cell lies that a row's record counts as by it
#: (`_by_the_way`): `STEP_LOW_M`, what its stride carries it on and how far
#: its walk strays from its line, with room to spare -- too wide says a flight
#: used the rule that did not, too narrow the reverse.
BY_THE_WAY_M = 0.40
#: A STEP ITS SCANS SAY WENT UNDER `STEP_PRESSED_SHARE` OF WHAT ITS LEGS COUNT,
#: these at least `STEP_PRESSED_M` along its way, did not go (#718, Ben's
#: option 1; `steps._step`; SimNotes, "A step into a wall, and the look's bow
#: there"): pressed on a counter's face, a stride lands where it lifted and the
#: legs' reckoning counts 7-9 cm a step where the pelvis moved 1-3 -- and its
#: matched belief (`stance`, the matcher's corrections in) moved 0.5-3.8.
#: MEASURED over 750 steps of the base's flights (P2, the loop of 11-16/17):
#: every step whose legs counted 4 cm or more over the truth's travel matched
#: under half of their count, and no step whose truth went more than half did.
STEP_PRESSED_M, STEP_PRESSED_SHARE = 0.04, 0.5
#: ...and a walk that STALLED ONCE UNDER WAY (`stuck`), under this share, the
#: walk that stalled judged alone (`walk`; #766; `steps._pressed`; SimNotes,
#: "A stall judged as a press"): a hand hanging at the robot's side pressed on
#: a counter at 21-41 N held the body back, its legs counting 1.5-3.4 cm past
#: where its soles went, and its scans saw 0.47-0.80 of the legs' count (16
#: stalls of 4.9-7.8 cm, every one under way, Rowan's `door_p7` line 39
#: replayed). MEASURED on untouched walks that stepped: 0.872 at the least of
#: 190 whose legs counted 4-8 cm, a stall's length (backward, 0.999 of 12);
#: 0.773 of all 748 (a 12 cm step back). ⚠ ONLY A STALL: walks that stepped
#: with a hand on the counter saw under this in 58 of 224.
STEP_STALL_PRESSED_SHARE = 0.8
#: ...never judged where a single correction past this, m, moved its belief
#: as it walked (`jump`): a relocation, a doubt's take, a station's fix --
#: the matcher's own corrections along a pressed step come under a cm a scan.
STEP_JUMP_M = 0.03
#: A LOOK'S BOW IS JUDGED AGAINST WHAT STANDS IN FRONT OF ITS HEAD (#717,
#: Ben's option 2; `bow_room`; SimNotes, "A step into a wall, and the look's
#: bow there"): bowed, its head's front goes as far ahead as its model of
#: itself's statue at that bow puts it (`head_front`: 7 cm past its LIDAR
#: upright, 22 at `spot`'s 0.25 rad, 33 at its 0.45), and a bow is taken only
#: where that leaves `BOW_CLEAR_M` short of the nearest its LIDAR reads at its
#: head's height (`lidar.OVER_Z` and up; with no LIDAR, its D435 saw from
#: `mission.OVER_SEEN_Z` up) within `BOW_HALF_M` either side of
#: its facing -- else the deepest that does, `BOW_STEP_RAD` at a time, and
#: none where none does: the lobby's wall met at a 0.25 rad bow from 0.12-0.14
#: m off the LIDAR, the head's front past it as the statue has it.
BOW_CLEAR_M, BOW_HALF_M, BOW_STEP_RAD = 0.05, 0.15, 0.05
#: ...off its newest scan where that is no older than this, s; else off one
#: taken where it stands.
BOW_SCAN_S = 1.0
#: WITH NO LIDAR A STEP'S WALK AND A BOW GO ONLY WHERE ITS D435 LOOKED (#837;
#: `_unseen`; SimNotes, "The switch"): off a frame taken where it stands
#: (`HumanoidMission._camera_look`), each cell of its way -- `STEP_SEEN_HALF_M`
#: (its head's half-width) either side, from its head out to where it would
#: stop plus what it keeps off there -- seen at some height it reads, from
#: `LOW_MIN_Z` up to the camera: a ray met it there or passed it to meet
#: something beyond, within `STEP_SEEN_TOL_M` (and three sigmas of the noise).
#: A pixel with no reading says nothing (`depth.py`). ⚠ A FOOT SEEN IS A WALL
#: SEEN: it sees its head's height only 0.19-1.1 m ahead of the camera and
#: never above its own 1.26 m, so a cell whose floor or lower face it saw is
#: clear on the house's word that whatever stands at head height there stands
#: on the floor (`tests/test_step_look.py` counts what does not: four shelves'
#: top boards, flush over boards it sees, whose highest is taken to go on up to
#: them, `mission.OVER_SEEN_Z`). AN OVERHANG BETWEEN 1.26 AND 1.48 M
#: WITH NOTHING UNDER IT IS SEEN BY NO CAMERA OF TODAY'S BUILD; the pair of
#: colour cameras, pitched 15 deg down, would see it. Cells past the nearest
#: thing it saw there at a height a step keeps off (its head's or its knees')
#: are none of it: its walk stops short of that.
#: (`STEP_SEEN_CELL_M` and `STEP_SEEN_TOL_M`, the reading's, are `mission`'s:
#: what the floor's memory folds by, `FloorMemory`.)
STEP_SEEN_HALF_M = 0.07
#: ...but nearer its head than this, m, no ray of the D435 passes across its
#: head's width (mounted 0.08 m ahead of the head, 40 deg down, 87 deg wide):
#: what stands there is what its memory kept walking in (`_Room`). MEASURED on
#: a bare floor: every cell of a way straight ahead or 10 deg off seen from
#: 0.15 m; 20 and 30 deg off, the near edge only from 0.175, so such a step
#: is refused.
STEP_OWN_M = 0.15
#: ...so with no LIDAR a step to the seat more than this off the heading it
#: would walk in, rad, turns to face its way first (`_seat_step_routine`):
#: under the 10 deg measured above.
STEP_FACE_RAD = 0.15
#: ...and with no LIDAR a step whose walk lies further off the way it then
#: faces than this, rad, is refused before it turns or its legs move
#: (`step_routine`): the 10 deg measured above is the most whose near edge a
#: look sees; one 20 deg off was refused only after its turn and its legs'
#: hand-over had moved it (#837's review). ⚠ BUT ONE OVER FLOOR ITS D435 SAW
#: BEFORE GOES (`seen_before`, `FloorMemory`): every cell of its way out to
#: where it would stop plus `STEP_WALL_M`, short of what it met there, seen
#: free or met within `FLOOR_FREE_S` (a met cell it does not know low,
#: `KNEE_S`), its walk kept `STEP_LOW_M` off what it met as it was judged and
#: off the point its way was cut at, laid by its legs (`_Room`) -- never for a step the
#: unplug asks, nor with its plug in (`_past_look`). The hand jobs sidestep
#: along a counter on floor seen walking in (SimNotes, "A step over floor
#: it saw").
STEP_VIEW_RAD = math.radians(10.0)
#: ...and with no LIDAR a walk's look taken leaning (`look_folded`: its
#: memories keep none, and the walk stops on them alone) is taken again every
#: `DEPTH_PERIOD`, standing, this long at most, s (`_look_routine`) -- past it
#: the walk is asked of its memory of the floor, whatever its way, never of
#: that look (`_walk_routine`). ⚠ NO LONGER WAIT ENDS EVERY LEAN: the walker
#: stands leaning back while its left foot stands 8 cm or more ahead, up to
#: 5.6 s in seven of eight flights and past 15 s in one; the walk ends it
#: (SimNotes, "A step whose every look leans").
STEP_LEVEL_WAIT_S = 2.0
#: ...and a step's check asks a met cell it does not know low as of when each
#: walk is expected to begin (log entry 351's RD11), s after the check: with
#: its hands home, or with an arm holding at its pose (`HAND_OVER_PHASES`; a
#: walker that has the legs is handed nothing, `to_walk_routine`) its legs'
#: hand-over -- then its turn's least (`_turn_s`) and a split step's earlier
#: walks' (`_walk_s`). Each the LEAST of eight home flights' 124 walks past
#: the look: hands home, 80 of 83 began at once, the rest within 0.2 s (a
#: level look); an arm holding after a pull, 32 handed over in 1.69-3.39 s.
#: ⚠ ERRS SHORT ON PURPOSE: asked
#: as of later than a walk begins, a cell that counted then refuses a walk
#: that would have gone -- as of the step's patience, a wall cell 46 s old
#: refused shelf start 4's sidestep, whose walk began at once, and its candle
#: was never lifted -- while one begun later asks again as it begins
#: (`_walk_routine`, `unseenWalk`), refused after its hand-over or turn.
#: ⚠ KNOWN LIMIT, NOT BUILT: `to_walk_routine` also waits where this does not
#: look -- an arm at rest not yet home (`home_over`), the waist not home, the
#: stand not settled, up to about 2.2 s; left out, it errs short: at worst a
#: refusal after the turn (log entry 350), and 0.0 s after every withdraw.
HANDS_HOME_DUE_S, HAND_OVER_DUE_S = 0.0, 1.68
#: ...the arm phases whose hand-over was measured (log entry 360's RD11.1):
#: `hold`, where a pull ends (all 32 walks') and a reach that got there --
#: with its jaws shut, as all 32 were (log entry 372's RD11.2): one open
#: (`Gripper.opened`) lets go of nothing (`let_go_routine`) and goes home
#: `GRIP_S` sooner than the measured walks did, from wherever it reached,
#: unmeasured -- so it adds none, erring short (never the least less
#: `GRIP_S`: a reach that ends near its rest goes home sooner still). Every
#: other phase adds none: an arm drawn in to its rest (#798) or left held
#: (`Reach.HELD_S`) was never measured and may go home in far less, and
#: counted, a walk that would have gone is refused (log entry 339's shelf
#: start 4); one as slow (a `blocked` hand) errs short, as above.
HAND_OVER_PHASES = ("hold",)
#: ...but one the unplug asks (`way_in`: its step back where it faces its
#: station, as it believes, within `STEP_VIEW_RAD`, or faced it so as its
#: dock put the plug in (`charge._step_back_routine`), and its back-off where
#: it points within `STEP_VIEW_RAD` of straight back; no other step) while
#: its plug is in (`charging`), put in by its dock (`plugged_by`: never a
#: redock's, from wherever it stood), that walks straight back, within
#: `STEP_VIEW_RAD` of its back, no further than this, m, walks unseen
#: (`_back_the_way_in`): back over the floor its own feet walked, facing it,
#: from the standoff to the seat; and never asked past this back in one
#: unplug, by its legs' own count of the steps given it before
#: (`charge._unseen_left`: a back-off's seat is a look's word; a restart
#: inside an unplug begins the count again). ⚠ NOTHING SEES BEHIND IT: its
#: D435 faced the station all the charge and its memories (`_Room`) forget
#: in `KNEE_S`, so after a charge longer than that -- every step back's --
#: they hold nothing there. It assumes nothing but the other robot comes
#: onto that floor while it charges; that robot is still kept off by its
#: word and the camera's sight of it (`_kept_off`'s disc), and the look
#: after the step places the station wherever the step ended. Refused, the
#: unplug's step back after a long charge was never taken and its hand
#: carried the plug into the station (SimNotes, "The unplug's step back with
#: no LIDAR").
PLUGGED_BACK_M = SEAT_X - STANDOFF_X
_HEADS: dict = {}


def head_front(height: float, pitch: float, head: str = "lidar") -> float:
  """How far ahead its head's front stands in its stance frame, m, in the
  posture (`height`, `pitch`, its waist square): its model of itself
  (`arms.SelfModel`) posed as that posture's statue, arms hanging
  (`reach.statue`); kept, a head's own (`model.HumanoidSpec.head`)."""
  key = (round(float(height), 3), round(float(pitch), 3), head)
  if key not in _HEADS:
    if ("model", head) not in _HEADS:
      from pluggybot.humanoid.arms import SelfModel
      spec = hm.spec_for(head)
      sm = SelfModel(spec)
      _HEADS["model", head] = (sm, np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES]),
                               [sm.m.geom(n).id for n in hm.head_geoms(spec)])
    sm, q0, geoms = _HEADS["model", head]
    reach_.statue(sm, (key[0], key[1], 0.0), q0)
    m, d = sm.m, sm.d
    front = -math.inf
    for g in geoms:
      rot = d.geom_xmat[g].reshape(3, 3)
      centre = d.geom_xpos[g] + rot @ m.geom_aabb[g, :3]
      front = max(front, float(centre[0] + np.abs(rot[0]) @ m.geom_aabb[g, 3:]))
    _HEADS[key] = front
  return _HEADS[key]
#: How far a walk's plan keeps its middle off what its map holds solid, m
#: (the map's inflation, taxicab: along a wall's face) -- what `drive_to`'s
#: text says (#700).
WALK_KEEP_M = HumanoidMission.INFLATION_CELLS * GRID_M
#: How far its measured depth's rays reach (`depth_cloud`, and a watcher's,
#: `depth_watched`), m: a counter's chest within arm's reach. Each draws its
#: own noise stream (`senses.Noise`: `measure`, `watched`), so watching
#: draws nothing a flight reads.
DEPTH_REACH_M = 3.0
#: A look at the station moves the belief only past this, m / rad: the
#: matched belief in the house is good to a few centimetres (#476). ⚠ AND
#: A FIX THAT MOVES IT DROPS THE MAP AND ITS PLACES (#681): kept, a region
#: holds the offset of the belief that laid it and the matcher holds the
#: belief to it (live 11-25, the counter's error back at once after a lobby
#: fix; SimNotes, "A station's fix that moves the belief drops the map").
FIX_TOL_M = 0.10
FIX_TOL_RAD = math.radians(2.0)
#: With no LIDAR the dock's fix keeps the map (`_fix_at`) only to here, m:
#: past it the map was laid by a belief that far off and goes. MEASURED in
#: the camera chains (c71-judge-cam, c70-legs): the dock's fixes 0.10-0.70 m,
#: median 0.20, 90 % under 0.36, 2 of 114 over this; every lost search's
#: fix 0.58-0.84 m.
KEEP_FIX_MAX_M = 0.5
#: ...and only under this turn, rad: the map is never turned, and was laid
#: on headings the walls held, so a fix that turns the belief this much
#: says the axes the map stands on were off; the tags' yaw is the noisier of
#: the two. MEASURED in the same chains: the dock's turns 0.0-1.2 deg.
KEEP_FIX_MAX_RAD = math.radians(2.0)
#: With no LIDAR the unplug's look after its step back fixes the belief
#: (`fix_at_unplug`) only to here, m; further, nothing moves. MEASURED at
#: that look in b60-f3's 51 camera leaves, by the truth: the belief 0.070 m
#: off at the median, 0.224 at most (a 1500 s hold, the creep 0.13 m); a
#: creep goes to `charge.CREEP_MOST_M` (0.183) and its turn swings the body
#: sideways too, so after hours about 0.3. 1.5 times the most measured. Too
#: tight, a long charge's real creep is refused and the robot walks off
#: 0.3 m out; too loose, a bad look within it moves the belief that far.
UNPLUG_FIX_MAX_M = 0.35
#: ...and only to this turn, rad: the creep turns the body up to 17 deg
#: (#703, `charge.CREPT_FACING_RAD`); in the same leaves at the charge's
#: end, before walls seen in the step back turned the belief back (in all
#: 51 by the look: 0.88 deg at most there), 0.06 deg at the median, 8.5-11.3
#: in the 1500 s holds, 4.5 at most in six-minute ones. 1.5 times the 17.
#: Too tight, a creep's turn no wall put right is kept and the walk home is
#: aimed off by it; too loose, a bad look turns the belief that far.
UNPLUG_FIX_MAX_RAD = math.radians(25.0)


def _yaw(rot: np.ndarray) -> float:
  return math.atan2(rot[1, 0], rot[0, 0])


def _fixed_to(prior, pose, seen) -> tuple[float, float, float, float, float]:
  """Where the station, seen as `seen` (its frame in the believed world,
  `charge.look`), puts a belief at `pose`, the station commissioned at
  `prior`, and how far that moves and turns it: (x, y, yaw, m, rad)."""
  x, y, yaw = pose
  c, s_ = math.cos(seen.yaw), math.sin(seen.yaw)
  lx, ly = (x - seen.x) * c + (y - seen.y) * s_, -(x - seen.x) * s_ + (y - seen.y) * c
  tx, ty = prior.to_world(lx, ly)
  tyaw = prior.yaw + (yaw - seen.yaw)
  return (tx, ty, tyaw, math.hypot(tx - x, ty - y),
          abs(math.remainder(tyaw - yaw, 2 * math.pi)))


def _turn_pulse(togo: float) -> float:
  """A step's turn's pulse of `TURN_W`, s, by the turn it has to go, rad:
  under a stride's first lift (`TURN_BIG_RAD`'s note). MEASURED from rest:
  0.08 s turns the stance 0.7-1.3 deg, 0.10 s 1-1.5 and 0.14 s 2-4."""
  d = math.degrees(abs(togo))
  return 0.08 if d < 1.0 else 0.10 if d < 2.0 else 0.14


def _turn_s(turn: float) -> float:
  """The least a step's turn of `turn` rad takes, s (`_turn_routine`): over
  `TURN_BIG_RAD` the walker's to within `TURN_STOP_RAD` at `TURN_W` and its
  settle, no pulse after -- of eight home flights' six turns of 0.68-0.77 rad
  three took none, read to 0.03 s, and three one or two, 0.58-0.64 s each --
  else its first settle alone: it pulses only if its stance, which the
  hand-over's shuffle or the settle's drift may have turned, is still off."""
  a = abs(turn)
  if a <= TURN_STOP_RAD:
    return 0.0
  if a > TURN_BIG_RAD:
    return (a - TURN_STOP_RAD) / TURN_W + TURN_SETTLE_BIG_S
  return TURN_SETTLE_S


def _walk_s(ahead: float, left: float) -> float:
  """The least a step's straight walk `ahead` and `left` takes, s
  (`_walk_routine`): its length at its pace less its stride's carry
  (`STEP_STOP_S`), never under none -- its stride's start uncounted: split
  steps' first walks of 3-7 cm took 0.30-0.45 s."""
  pace = BACK_V if ahead < -abs(left) else STEP_V
  return max(0.0, math.hypot(ahead, left) / pace - STEP_STOP_S)


def _ahead_of(pts: np.ndarray, ux: float, uy: float, at: float, carry: float) -> tuple[float, float]:
  """Of points (n, 2) round where a walk was, m, those ahead along its way
  (`ux`, `uy`) of where it is now, `at` m on: how near the `STEP_NEAREST`-th
  nearest is from there and from where the stride's `carry` would take it;
  inf where there are too few."""
  if not len(pts):
    return math.inf, math.inf
  q = pts - [at * ux, at * uy]
  front = q[q[:, 0] * ux + q[:, 1] * uy > 0.0]
  if len(front) < STEP_NEAREST:
    return math.inf, math.inf
  k = STEP_NEAREST - 1
  now = np.partition(np.hypot(front[:, 0], front[:, 1]), k)[k]
  then = np.partition(np.hypot(front[:, 0] - carry * ux, front[:, 1] - carry * uy), k)[k]
  return float(now), float(then)


def unseen_along(pic, origin, ux: float, uy: float, reach: float,
                 half: float = STEP_SEEN_HALF_M, own: float = STEP_OWN_M) -> float | None:
  """How far along its way (`ux`, `uy`, its level frame) from `origin` (its
  head, m from its pelvis) the first cell its look `pic` (a `DepthPicture` in
  its level frame) did not see lies, m -- None where it saw every cell out to
  `reach` (`STEP_SEEN_HALF_M`'s rule; nearer `own` none is asked)."""
  S, cx, cy, ask = _corridor(origin, ux, uy, reach, half, own)
  # ...short of the nearest thing it saw in the way at a height a step keeps off
  p = pic.points
  if len(p):
    kept = (p[:, 2] >= OVER_Z) | ((p[:, 2] >= LOW_MIN_Z) & (p[:, 2] <= KNEE_Z))
    ask &= S <= _nearest_along(p[kept], origin, ux, uy, reach, half) + STEP_SEEN_CELL_M
  if not ask.any():
    return None
  cx, cy, S = cx[ask], cy[ask], S[ask]
  seen = seen_columns(pic, np.stack([cx, cy], axis=1))
  return None if seen.all() else round(float(S[~seen].min()), 3)


def seen_before(floor: FloorMemory, origin, ux: float, uy: float, walk: float, pose, corrected,
                t: float, pelvis=(0.0, 0.0), half: float = STEP_SEEN_HALF_M,
                own: float = STEP_OWN_M, keep: dict | None = None, now: float | None = None,
                plain: bool = False, beside: bool = True) -> float | None:
  """`unseen_along`'s rule over the floor its D435 saw before (#837;
  `FloorMemory`, `FLOOR_FREE_S`): its way's cells out to `walk` m (where
  its walk would stop) and `STEP_WALL_M`, short of the nearest point there
  its memory met that still counts, each in a cell whose newest frame
  counts at time `t` -- a met one not known low at `now`, where given (the
  walk's own time: log entry 331's RD1) -- laid where its belief has it now (`pose`, the
  pelvis; `origin`, `ux`, `uy` in its level frame). How far along the first
  cell that does not lies, m -- else, where its pelvis's way from `pelvis`
  (its level frame) out to `walk`, or short of that point by `STEP_LOW_M`,
  comes nearer what its memory does not vouch for than it stood
  (`_nearer_unvouched`), how far along it, m -- or None. Into `keep`, where
  given, what the walk it judges keeps off (`_Room`): the points its memory
  met that count (`met`) and the one its way was cut at (`cut`, or None),
  on the floor plan of its believed world, and its odometry's corrections
  as they stood (`corrected`). `plain`, and without `beside`: what it would
  say without the one or both of its memory's rules for a low thing met again
  (`FloorMemory.counts`), for a row's record."""
  reach = walk + STEP_WALL_M
  S, cx, cy, ask = _corridor(origin, ux, uy, reach, half, own)
  x, y, yaw = (float(v) for v in pose)
  c, s = math.cos(yaw), math.sin(yaw)
  met = floor.met_points(t, corrected, now, plain, beside)
  cut, at = math.inf, None
  if len(met):
    dx, dy = met[:, 0] - x, met[:, 1] - y
    rel = np.stack([c * dx + s * dy, c * dy - s * dx], axis=1)
    cut, at = _nearest_along(rel, origin, ux, uy, reach, half, which=True)
    ask &= S <= cut + STEP_SEEN_CELL_M
  if keep is not None:
    keep.update(met=met, cut=None if at is None else met[at], corrected=np.array(corrected, dtype=float))
  if ask.any():
    cx, cy, S = cx[ask], cy[ask], S[ask]
    counts = floor.counts(np.stack([x + c * cx - s * cy, y + s * cx + c * cy], axis=1), t, corrected, now,
                          plain, beside)
    if not counts.all():
      return round(float(S[~counts].min()), 3)
  # ...and its pelvis, kept `STEP_LOW_M` off that point (`_Room`), goes no
  # further than that short of it
  walk = min(walk, (origin[0] - pelvis[0]) * ux + (origin[1] - pelvis[1]) * uy + cut - STEP_LOW_M)
  return _nearer_unvouched(floor, pelvis, ux, uy, walk, pose, corrected, t, now, plain, beside)


def _nearer_unvouched(floor: FloorMemory, pelvis, ux: float, uy: float, walk: float, pose, corrected,
                      t: float, now: float | None = None, plain: bool = False,
                      beside: bool = True) -> float | None:
  """WHAT GUARDS A REMEMBERED WALK'S SWEEP (#837's review; `seen_before`):
  `_Room`'s rule (`_nearer`) over the cells within `STEP_LOW_M` of its
  pelvis's way -- from `pelvis` (its level frame, m) along `ux`, `uy` out to
  `walk` m -- whose newest frame no longer counts at time `t` (`now`, as
  `seen_before`), or that it never saw: at each cell of the way the nearest such cell ahead, and where
  that is under `STEP_LOW_M` and more than `STEP_NEARER_M` nearer than the
  nearest as the walk begins, how far along, m; None where nowhere. A walk
  along a counter keeps its distance and goes; one toward it, or past a
  thing forgotten beside its way, does not."""
  if walk <= 0.0:
    return None
  x, y, yaw = (float(v) for v in pose)
  c, s = math.cos(yaw), math.sin(yaw)
  px, py = x + c * pelvis[0] - s * pelvis[1], y + s * pelvis[0] + c * pelvis[1]
  wx, wy = c * ux - s * uy, s * ux + c * uy
  ex, ey = px + walk * wx, py + walk * wy
  lo = np.floor((np.array([min(px, ex), min(py, ey)]) - STEP_LOW_M) / STEP_SEEN_CELL_M)
  hi = np.ceil((np.array([max(px, ex), max(py, ey)]) + STEP_LOW_M) / STEP_SEEN_CELL_M)
  i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
  mid = np.stack([i.ravel(), j.ravel()], axis=1) * STEP_SEEN_CELL_M
  ps = (mid[:, 0] - px) * wx + (mid[:, 1] - py) * wy
  pl = (mid[:, 0] - px) * -wy + (mid[:, 1] - py) * wx
  near = np.hypot(ps - np.clip(ps, 0.0, walk), pl) < STEP_LOW_M
  bad = ~floor.counts(mid[near], t, corrected, now, plain, beside)
  if not bad.any():
    return None
  ps, pl = ps[near][bad], pl[near][bad]
  at = np.append(np.arange(0.0, walk, STEP_SEEN_CELL_M), walk)
  d = np.where(ps[None, :] > at[:, None], np.hypot(ps[None, :] - at[:, None], pl[None, :]), math.inf)
  now = d.min(axis=1)
  hit = (now < STEP_LOW_M) & (now < now[0] - STEP_NEARER_M)
  return round(float(at[np.argmax(hit)]), 3) if hit.any() else None


def _by_the_way(cells: np.ndarray, pelvis, ux: float, uy: float, walk: float, pose) -> int:
  """How many of the floor points `cells` (n x 2, the believed world) lie by
  the way of a walk `seen_before` judges: within `BY_THE_WAY_M` of its
  pelvis's, `walk` m and `STEP_WALL_M` on. All it asks and all its walk
  keeps off (`_Room`) lies nearer while its head stands within 0.3 m of its
  pelvis (0.20 at most in ten flights' questions): where none does, it answers
  and walks as without them. ⚠ With its head further ahead, a deep bow's, one
  may have a part and go uncounted (at 0.4 m, 95 of 2,003 places)."""
  x, y, yaw = (float(v) for v in pose)
  c, s = math.cos(yaw), math.sin(yaw)
  dx, dy = cells[:, 0] - x, cells[:, 1] - y
  qx, qy = c * dx + s * dy - pelvis[0], c * dy - s * dx - pelvis[1]
  along, side = qx * ux + qy * uy, qy * ux - qx * uy
  return int(np.count_nonzero(np.hypot(along - np.clip(along, 0.0, walk + STEP_WALL_M), side) <= BY_THE_WAY_M))


def _corridor(origin, ux: float, uy: float, reach: float, half: float, own: float):
  """A step's way as its look reads it (`STEP_SEEN_HALF_M`): each cell's
  distance along it from `origin`, its middle in the level frame, and
  whether it is asked (none nearer `own`)."""
  ox, oy = origin
  nx, ny = -uy, ux
  along = np.arange(0.0, reach + 1e-9, STEP_SEEN_CELL_M)
  across = np.arange(-half, half + 1e-9, STEP_SEEN_CELL_M)
  S, L = (a.ravel() for a in np.meshgrid(along, across, indexing="ij"))
  cx, cy = ox + S * ux + L * nx, oy + S * uy + L * ny
  return S, cx, cy, np.hypot(cx - ox, cy - oy) > own


def _nearest_along(p: np.ndarray, origin, ux: float, uy: float, reach: float, half: float,
                   which: bool = False):
  """How far along the way (`ux`, `uy`) from `origin` the nearest of the
  points `p` (the level frame) lies, out to `reach` and within `half` and a
  cell of it either side, m; inf where none does -- and, where `which`,
  which point it is (its index, or None)."""
  ox, oy = origin
  ps = (p[:, 0] - ox) * ux + (p[:, 1] - oy) * uy
  pl = (p[:, 0] - ox) * -uy + (p[:, 1] - oy) * ux
  there = np.flatnonzero((ps >= 0.0) & (ps <= reach) & (np.abs(pl) <= half + STEP_SEEN_CELL_M))
  at = None if not len(there) else int(there[np.argmin(ps[there])])
  d = math.inf if at is None else float(ps[at])
  return (d, at) if which else d


class _Room:
  """WHAT A STEP'S WALK KEEPS OFF BESIDES ANOTHER ROBOT (#717; `STEP_WALL_M`):
  walls and what stands at its head's height, off its LIDAR's newest scan
  since `since` (`Navigator.over_returns`, from the sensor), moved on by
  what its legs have walked since it was taken (none before the walk began,
  at `walk_t`); and what its depth camera
  has seen at its knees' height, remembered where its belief placed it
  (`HumanoidMission.knee`), from its pelvis -- on a walk its memory of the
  floor let go, past its look or with its every look leaning (`keep`,
  `seen_before`'s), with what that
  memory met and counted as the walk was judged, held for the walk, and the
  one point its way was cut at, kept off alone -- each moved with every
  correction of the belief since by the same rigid motion about the pelvis
  (log entry 331's RD4: taken off component by component, a turn left them
  off by the way walked since times the turn), so none moves against its
  body, and laid from the belief -- and where its every look leaned, with what
  the last of them showed, held the same way (`HumanoidMission.look_shows`,
  `_shown`). Its way (`ux`, `uy`) in the trunk's frame as the walk began."""

  #: What a leaning look shows, by `look_shows`'s keys: what a stop there is
  #: said `by`, how near a step lets it, m, and the start (`began`) of what its
  #: memories hold there.
  SHOWN = {"low": ("low", STEP_LOW_M, "low"), "high": ("head", STEP_WALL_M, "wall"), "tall": ("head", STEP_WALL_M, "tall")}

  def __init__(self, mission, ux: float, uy: float, since: float, walk_t: float,
               keep: dict | None = None) -> None:
    self.mi, self.ux, self.uy, self.since, self.walk_t = mission, ux, uy, since, walk_t
    self.keep = keep
    #: what it holds (`keep`'s `met`, `cut`) on the floor plan of its believed
    #: world as last moved, and the corrections it was moved for
    self._held = None if keep is None else {k: keep.get(k) for k in ("met", "cut", *self.SHOWN)}
    self._moved_for = None if keep is None else np.array(keep.get("corrected", mission.odo.corrected), dtype=float)
    self.began: dict[str, float] = {}
    #: which of its leaning look's points stopped it (`SHOWN`), or None
    self.shown_by: str | None = None
    #: the newest scan's time, and how far the walk had gone as it came
    #: (one taken before the walk began, at `walk_t`: none); and its points,
    #: laid out once a scan
    self.scan_t, self.went_at = None, 0.0
    self._wall_t, self._wall_pts = None, None
    #: ...with no LIDAR, those of them at `OVER_Z` and up, whether they alone
    #: stopped it, and whether a stop they would not have made is written down
    #: (`_head_stops`)
    self._tall_pts, self._by_tall, self._noted = None, False, False
    # ...and a scan where it stands as it sets off, where the step has taken
    # none: standing still, the LIDAR takes none of its own, and a walk's
    # first comes a tenth of a second and 3 cm in
    seen = mission.over_returns
    if seen is None or seen[0] < since:
      mission.look_scan()

  def _wall(self) -> np.ndarray | None:
    seen = self.mi.over_returns
    if seen is None or seen[0] < self.since or not len(seen[1]):
      return None
    if seen[0] != self._wall_t:
      # ...laid out once a scan, never every physics step
      a, r = seen[1], seen[2]
      self._wall_t, self._wall_pts = seen[0], np.stack([np.cos(a) * r, np.sin(a) * r], axis=1)
      self._tall_pts = None
    return self._wall_pts

  def kept(self, carry: float, went: float) -> dict | None:
    """None while its walk, `went` m along its way by its legs, is clear of
    both, else how it keeps off: `by` "wall" (what its LIDAR reads at its
    head's height), "head" (with no LIDAR, what its D435 saw from `OVER_SEEN_Z`
    up) or "low" (what its depth camera saw at its knees), `m` how near it is
    now -- from its LIDAR, its head, or its middle -- and `keepM` how near a
    step lets it."""
    pts = self._wall()
    if pts is not None:
      t = self.mi.over_returns[0]
      if t != self.scan_t:
        self.scan_t, self.went_at = t, (went if t >= self.walk_t else 0.0)
      now, then = _ahead_of(pts, self.ux, self.uy, went - self.went_at, carry)
      stops = self._nearer("wall", now, then, STEP_WALL_M)
      # ...with no LIDAR what its D435 saw reach `OVER_SEEN_Z` (#837)
      by = "wall" if self.mi.sensors == "lidar" or self.mi.net else "head"
      if by == "head":
        stops, now = self._head_stops(stops, now, then, went - self.went_at, carry)
      if stops:
        return {"by": by, "m": round(now, 3), "keepM": STEP_WALL_M, "room": self}
    now, then = _ahead_of(self._low(), self.ux, self.uy, 0.0, carry)
    if self._nearer("low", now, then, STEP_LOW_M):
      return {"by": "low", "m": round(now, 3), "keepM": STEP_LOW_M, "room": self}
    # ...and on a walk its floor memory let go, the point its way was cut at,
    # however few lie there: never past what its memory was asked for
    now, then = self._cut(carry)
    if self._nearer("cut", now, then, STEP_LOW_M):
      return {"by": "low", "m": round(now, 3), "keepM": STEP_LOW_M, "room": self}
    # ...⚠ and last, what its leaning look showed, which no memory keeps: a
    # thing come into its way since its last level frame, a shelf last seen
    # past its arms' memory's minute. It can only stop the walk: what it
    # remembers was judged alone first
    for k, (by, keep, _) in self.SHOWN.items():
      if not self._shown_near(k, carry):
        continue
      now, then = self._shown(k, went - self.went_at, carry)
      if self._nearer(f"shown {k}", now, then, keep):
        self.shown_by = k
        return {"by": by, "m": round(now, 3), "keepM": keep, "room": self}
    return None

  def _head_stops(self, stops: bool, now: float, then: float, at: float, carry: float) -> tuple[bool, float]:
    """With no LIDAR, whether it stops for what its D435 saw at its head's
    height, and how near that stands, m: by all of that (`stops`, at `now`), or
    by what of it reaches `OVER_Z`, the LIDAR's number, from a start of its own.
    ⚠ One start for both let a walk begun 0.20 m beside a board go that near
    the wall it led to, a hand on the wall at 24 N. ⚠ That start is read where
    the walk begins, the rest only where a stop can be: the nearest of all it
    counts within `STEP_WALL_M` of where its carry takes it (`then`). A stop
    the LIDAR's number would not have made is written down for the flight's
    row, once a walk (`Body.head_kept`)."""
    if self._tall_pts is None:
      self._tall_pts = self._wall_pts[self.mi.tall_seen()]
    tall = self._tall_pts
    if len(tall) and "tall" not in self.began:
      self.began["tall"] = _ahead_of(tall, self.ux, self.uy, at, carry)[0]
    if then >= STEP_WALL_M:
      return stops, now
    was, to = _ahead_of(tall, self.ux, self.uy, at, carry)
    higher = len(tall) > 0 and self._nearer("tall", was, to, STEP_WALL_M)
    self._by_tall = higher and not stops
    if stops and not higher and not self._noted:
      self._noted = True
      self.mi.head_kept.append({"t": round(float(self.mi.data.time), 2), "act": "stopped", "m": round(now, 3),
                                "without": round(was, 3) if was < math.inf else None})
    return stops or higher, now if stops else was

  @property
  def remembered(self) -> bool:
    """Whether its walk is one its floor memory let go: past its look, or
    its every look taken leaning."""
    return self.keep is not None

  def now(self, by: str) -> float:
    """How near what it kept off by `by` stands now, m, ahead along its
    way: its stride's carry and its settle walked (off the scans its settle
    took, and the knees' memory as its legs carried it)."""
    if self.shown_by is not None:
      return self._shown(self.shown_by, 0.0, 0.0)[0]
    if by in ("wall", "head"):
      pts = self._wall()
      if pts is not None and self._by_tall:
        # ...the wall that stopped it, not the board it went along
        pts = pts[self.mi.tall_seen()]
      return math.inf if pts is None else _ahead_of(pts, self.ux, self.uy, 0.0, 0.0)[0]
    return min(_ahead_of(self._low(), self.ux, self.uy, 0.0, 0.0)[0], self._cut(0.0)[0])

  def _hold(self, k: str):
    """What it holds by `k` (`met`, `cut`), moved first as the belief was by
    each correction since the last reading: turned by its turn about where
    the pelvis stood before it, and carried by its move."""
    d = self.mi.odo.corrected - self._moved_for
    if d.any():
      self._moved_for = self.mi.odo.corrected.copy()
      x, y, _ = (float(v) for v in self.mi.pose)
      ox, oy = x - float(d[0]), y - float(d[1])
      c, s = math.cos(float(d[2])), math.sin(float(d[2]))
      for key, p in self._held.items():
        if p is not None:
          q = np.reshape(p, (-1, 2)) - (ox, oy)
          q = np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], axis=1)
          self._held[key] = q if np.ndim(p) == 2 else q[0]
    return self._held[k]

  def _laid(self, pts: np.ndarray) -> np.ndarray:
    """Floor points of its believed world (n, 2) from its pelvis along its
    heading now."""
    x, y, yaw = (float(v) for v in self.mi.pose)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    return np.stack([c * dx + s * dy, c * dy - s * dx], axis=1)

  def _low(self) -> np.ndarray:
    """What it keeps off at its knees, from its pelvis along its heading: its
    knees' memory, and on a walk its floor memory let go, what that met."""
    mi = self.mi
    pts = mi.knee.near(mi.pose, mi.odo.corrected)
    met = None if self.keep is None else self._hold("met")
    if met is None or not len(met):
      return pts
    return np.concatenate((pts, self._laid(met)))

  def _cut(self, carry: float) -> tuple[float, float]:
    """How near the point its way was cut at stands, from its pelvis and
    from where the stride's `carry` would take it, m, while it lies ahead;
    inf where it does not, or where there is none."""
    cut = None if self.keep is None else self._hold("cut")
    if cut is None:
      return math.inf, math.inf
    q = self._laid(np.reshape(cut, (1, 2)))[0]
    if q[0] * self.ux + q[1] * self.uy <= 0.0:
      return math.inf, math.inf
    return (float(math.hypot(q[0], q[1])),
            float(math.hypot(q[0] - carry * self.ux, q[1] - carry * self.uy)))

  def _shown(self, k: str, at: float, carry: float) -> tuple[float, float]:
    """How near what its leaning look showed at one height (`SHOWN`'s `k`)
    stands ahead along its way, counted with what it remembers there, `at` m on
    from its newest scan -- ⚠ one start for both, as after a level look, which
    its memories keep: from a start of its own a walk along a counter was
    stopped as it came abreast of what that look had shown further on -- and
    from where the stride's `carry` would take it, m: from its pelvis at its
    knees' height, from its head at its head's; inf where that look showed
    nothing there, or it took no such look."""
    held = None if self.keep is None else self._hold(k)
    if held is None or not len(held):
      return math.inf, math.inf
    q = self._laid(held)
    if k == "low":
      known = self._low()
    else:
      q, known = q - self.mi.head_origin(), self._wall()
      if known is not None:
        known = (known[self.mi.tall_seen()] if k == "tall" else known) - [at * self.ux, at * self.uy]
    return _ahead_of(q if known is None else np.concatenate((q, known)), self.ux, self.uy, 0.0, carry)

  def _shown_near(self, k: str, carry: float) -> bool:
    """Whether what its leaning look showed at one height (`SHOWN`'s `k`) can
    stop it now: the walk begins, its start still to be read, or one of those
    points lies within the keep-off of where the stride's `carry` ends.
    Elsewhere `_shown` would lay out and search all its memories hold there for
    nothing, every physics step: the nearest three are then the memories', and
    judged alone they had stopped it already -- ⚠ but where their own start was
    read later in the walk, from nearer, a frame having shown them first."""
    held = None if self.keep is None else self._hold(k)
    if held is None or not len(held):
      return False
    _, keep, alone = self.SHOWN[k]
    start = self.began.get(f"shown {k}")
    if start is None or self.began.get(alone, math.inf) < start:
      return True
    (x, y, yaw), (hx, hy) = self.mi.pose, (0.0, 0.0) if k == "low" else self.mi.head_origin()
    ax, ay, c, s = hx + carry * self.ux, hy + carry * self.uy, math.cos(yaw), math.sin(yaw)
    d = np.hypot(held[:, 0] - (x + c * ax - s * ay), held[:, 1] - (y + s * ax + c * ay))
    return bool(d.min() < keep + 1e-6)

  def _nearer(self, by: str, now: float, then: float, keep: float) -> bool:
    began = self.began.setdefault(by, now)
    return then < keep and then < began - STEP_NEARER_M


def _step_walks(ahead: float, left: float) -> list[tuple[float, float]]:
  """A step's walks: `ahead` and `left` as one motion -- or, where its
  forward speed would fall in the walker's dead band (`mission.command_for`
  raises one under `V_MIN` to it, and an oblique step walked 12 cm further
  ahead than asked, #525), the one and then the other."""
  length = math.hypot(ahead, left)
  if not length:
    return []
  vx = (BACK_V if ahead < -abs(left) else STEP_V) * ahead / length
  if abs(vx) < MOTION_EPS or abs(vx) >= V_MIN:
    return [(ahead, left)]
  return [w for w in ((ahead, 0.0), (0.0, left)) if any(w)]


def _walk_way(ahead: float, left: float) -> str:
  """One of `_step_walks`' two walks' own way, as a stall's words name it
  (#751): the first straight ahead or back, the second to one side."""
  if ahead:
    return "ahead" if ahead > 0 else "back"
  return "left" if left > 0 else "right"


def _along(at, start, ahead: float, left: float) -> float:
  """How far from `start` (x, y, heading) to `at` (x, y) goes along the way
  (`ahead`, `left`) in `start`'s frame, m."""
  n = math.hypot(ahead, left)
  way = _rz(start[2]) @ np.array([ahead / n, left / n, 0.0])
  return float((at[0] - start[0]) * way[0] + (at[1] - start[1]) * way[1])


class _Place:
  """Where a reach goes, as it was planned, stance frame (#837): carried
  through each turn its stance has counted since (`HumanoidBody.reckoned`,
  its heading `yaw0` as planned), the hand goes to the same place on the
  world, not to the same place on a body that turned. No turn is the place
  as planned, to the bit."""

  def __init__(self, goal, yaw0: float):
    self.pos, self.rot = np.array(goal.pos, dtype=float), np.array(goal.rot, dtype=float)
    self.yaw0, self.turned = yaw0, 0.0

  def carry(self, goal, yaw: float) -> None:
    """`goal` moved to where the place lies from the heading `yaw`."""
    self.turned = yaw - self.yaw0
    back = _rz(self.turned).T
    goal.pos, goal.rot = back @ self.pos, back @ self.rot


class _Move:
  """What a procedure's `move_hand` goes by, as `Reach.carry` took it, stance
  frame (#837): the points of its path, its end and where it began, carried
  as `_Place` carries a reach's, for as long as the hand is on its way -- and
  its command between them, which is carried by each tick's own turn, the
  line it walks being the room's. No turn writes nothing."""

  def __init__(self, reach, side: str, yaw0: float):
    goal, st = reach.goal[side], reach.pulls[side]
    self.places = [(np.array(p, dtype=float), np.array(r, dtype=float))
                   for p, r in [(goal.pos, goal.rot), *st["ways"]]]
    self.start = np.array(st["start"], dtype=float)
    self.side, self.yaw0, self.turned = side, yaw0, 0.0

  def carry(self, reach, yaw: float) -> None:
    """`reach`'s hand sent to where its places lie from the heading `yaw`."""
    was, self.turned = self.turned, yaw - self.yaw0
    if self.turned == was:
      return
    back, tick = _rz(self.turned).T, _rz(self.turned - was).T
    goal, cmd, st = reach.goal[self.side], reach.cmd[self.side], reach.pulls[self.side]
    # (the path's points still to come, the one it is on its way to first)
    now, *ways = [(back @ p, back @ r) for p, r in self.places[-1 - len(st["ways"]):]]
    (goal.pos, goal.rot), st["ways"], st["start"] = now, ways, back @ self.start
    cmd.pos, cmd.rot = tick @ cmd.pos, tick @ cmd.rot


def _count_carried(record: dict, what: str, turned: float) -> None:
  """One more of `what` in `record`, its place carried through a turn of
  `turned`, rad, of any size (`Body.places_carried`, `moves_carried`)."""
  if turned:
    record[what] += 1
    record["mostDeg"] = max(record["mostDeg"], abs(math.degrees(math.remainder(turned, math.tau))))


def _rz(yaw: float) -> np.ndarray:
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_OTHER = reach_.OTHER_SIDE


class HumanoidPack(Pack):
  """The pack's book with the humanoid's draw: its electronics always on
  (`parts.ELECTRONICS_W`), and every winding's heat at the torque its
  driver makes -- holding still does no work."""

  def __init__(self, body: "HumanoidBody", capacity_wh: float, charge_scale: float):
    from pluggybot.activity.station import CHARGE_W
    super().__init__(capacity_wh, charge_scale=charge_scale,
                     draw_w=hp.electronics_w(body.mission.head_kind))
    #: Its station's charger's (#559): the NPB-750-48 at 10 A.
    self.charge_w = CHARGE_W
    self.act = body.stand.joints.act
    motors = [hm.CHOSEN.motor(j) for j in hm.JOINT_NAMES]
    self.kt = np.array([m.kt for m in motors])
    self.r = np.array([m.r_phase for m in motors])

  def power_draw(self, data) -> float:
    i = data.actuator_force[self.act] / self.kt
    return self.draw_w + float((1.5 * self.r * i * i).sum())


def station_frames(model) -> dict[str, tuple[RackPose, tuple[int, ...]]]:
  """Every charging station in a compiled world (`activity.station.
  station_names`), the house's first: its frame (`activity.station`'s, its
  body's pose) and its tags. COMMISSIONED, each of them (#560)."""
  from pluggybot.activity.station import station_names, station_tags
  out = {}
  for name in station_names(model):
    b = model.body(name)
    q = b.quat
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    out[name] = (RackPose(float(b.pos[0]), float(b.pos[1]), yaw), station_tags(model, name))
  return out


class _SharedDepth:
  """Its depth camera as the loop's near-field reads it (#559): the SAME
  frames its planner's layer is laid from, levelled into the robot frame,
  at the camera's own period (`mission.DEPTH_PERIOD`). Its draw is in the
  body's electronics (`parts.ELECTRONICS_W`), so the loop adds none."""

  draw_w = 0.0
  period = DEPTH_PERIOD

  def __init__(self, mission: HumanoidMission) -> None:
    self.mission = mission

  @property
  def rng(self):
    return self.mission.depth.rng

  @property
  def peer_rng(self):
    return self.mission.depth.peer_rng

  def frame(self, data) -> DepthFrame:
    frame = self.mission.latest_depth()
    if frame is None:
      return DepthFrame(z=np.zeros((0, 0)), points=np.zeros((0, 3)), self_fraction=0.0,
                        peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
    return frame

  def exclude_robot(self, root_name: str) -> None:
    pass


def _seat(frame) -> tuple[float, float]:
  """Where a robot stands to plug in at the station `frame` (its
  commissioned one, `activity.station`'s +x into the wall): what every robot
  puts a station's seat at, so one's plug is another's seat (#731)."""
  from pluggybot.activity import station as st
  return frame.to_world(st.SEAT_X, st.SEAT_Y)


class HumanoidBody(Body):
  """The humanoid (module docstring)."""

  STILL = STILL
  #: A seat step with no LIDAR is walking (`_seat_step_routine`): its steps
  #: keep `SEAT_STEP_KEEP_M` off a robot standing (`_kept_off`)
  _seat_keep = False
  seat_refused = None
  #: ...and how the last step it judged was kept off another robot (`_kept_off`)
  _step_kept = None
  level_tilt_rad = LEVEL_TILT_RAD
  #: How long its get-up may hold its legs before it is the `stuck` death,
  #: s, timed from the get-up's start (#684); without its get-up policy,
  #: the topple's hold. MEASURED (`humanoid_spike.py --fall`): it stood from
  #: six shoves on a bare floor in 2.7-4.2 s, and from 17 of 20 in the
  #: house within 15 s, the slowest 11.9 s; of the three still down, one
  #: stood at 30 s, at the foot of the flight it had fallen down. Of #679's
  #: 151 falls, 119 stood within it and 6 more at 21.5-23.1 s, laid on
  #: their front, head back, against a face. The quadruped's 20 (its slowest
  #: 4.6), the margin for falls those places do not make.
  GETUP_BUDGET_S = 20.0

  def __init__(self, model, data, handle: RobotHandle = FIRST,
               policy: StandPolicy | None = None, walk: StandPolicy | None = None,
               grid_bounds=(-3, -3, 7, 7), viewer=None, realtime: bool = False,
               noise: str | None = None, sensors: str = "lidar", judge: bool = False,
               net: bool = False, eye=None, d435=None):
    self.handle = handle
    self._m, self._d = model, data
    self._policies = (policy, walk)
    self.root = model.body(handle.root).id
    # `noise`: whose noise it draws, the robot's own unless an instrument
    # keys a flight (`senses.Noise`)
    self.mission = HumanoidMission(model, data, handle, stand=policy, walk=walk,
                                   grid_bounds=grid_bounds, viewer=viewer,
                                   realtime=realtime, noise=noise, sensors=sensors,
                                   judge=judge, net=net, eye=eye, d435=d435)
    self._tags = None
    #: The tag its colour imager keeps reading while it moves (`watch`).
    self.mission.sight = TagWatch(model.opt.timestep, self._sighted)
    #: A watcher's own joint sense and model of itself (`hand_watched`), and
    #: its own depth camera (`depth_watched`).
    self._watch = self._depth_watch = None
    #: ...an array, as the loop indexes it (#559: a frozenset broke a pair's
    #: restore, `HubLifecycle.unclip`, and the near field's robots lying down)
    self.geom_ids = np.array([g for g in range(model.ngeom)
                              if self.mission._under_root(int(model.geom_bodyid[g]))],
                             dtype=np.int32)
    #: Its world's charging stations (#559; #560's three), each a
    #: COMMISSIONED pose off the compiled world as the quadruped's dock was,
    #: and the one a charge goes to (`choose_station`) -- its mission's, which
    #: a restart keeps: the house's until it chooses.
    self.mission.stations = station_frames(model)
    self.mission.station = next(iter(self.mission.stations), None)
    #: ...and the station as it last saw it.
    self._station_seen = None
    self._charge_trace: list = []
    self.rack_discovered = False
    #: Why each hand's last reach ended short of holding (`hand_why`), and
    #: the hands whose reach `stop_hand` stopped (#554).
    self._why: dict[str, str] = {}
    self._halted: set[str] = set()
    #: How each hand's last reach or withdraw was refused for another
    #: robot's body in its arm's way (#678; `hand_kept`), else absent.
    self._kept: dict[str, dict] = {}
    #: The hands that held as its step began (`step_routine`, `_remembered`).
    self._step_grips: tuple[str, ...] = ()
    #: `Body.places_carried` and `Body.moves_carried`: records for rows, kept
    #: through stand-ups and by no restart -- nothing decides on them.
    self._places = {"reaches": 0, "mostDeg": 0.0}
    self._moves = {"moves": 0, "mostDeg": 0.0}
    self.docked = False
    self.head_camera = handle.el(HEAD_CAMERA)
    self.collision_steps = 0

  falls = property(lambda self: self.mission.falls)
  draw_ins = property(lambda self: self.mission.draw_ins)
  hand_eased = property(lambda self: self.mission.hand_eased)
  sensors = property(lambda self: self.mission.sensors)
  d435 = property(lambda self: self.mission.d435)
  trunk_waits = property(lambda self: self.mission.trunk_waits)
  toe_stops = property(lambda self: self.mission.toe_stops)
  rise_stops = property(lambda self: self.mission.rise_stops)
  drawn_stops = property(lambda self: self.mission.drawn_stops)
  solves_again = property(lambda self: self.mission.solves_again)
  press_stops = property(lambda self: self.mission.press_stops)
  face_held = property(lambda self: self.mission.face_held)
  sway_m = property(lambda self: self.mission.sway_m)
  hung_s = property(lambda self: self.mission.hung_s)
  middle_m = property(lambda self: self.mission.odo.by_middle_m)
  walls_paid = property(lambda self: self.mission.walls_paid)
  eased_arrivals = property(lambda self: self.mission.eased_arrivals)
  face_turns = property(lambda self: self.mission.face_turns)

  @property
  def _station(self) -> RackPose | None:
    """The chosen station's frame (`activity.station`'s: +x into the wall),
    or None where the world has none."""
    st = self.mission.stations.get(self.mission.station)
    return None if st is None else st[0]

  @property
  def station_tags(self) -> tuple[int, ...]:
    """The chosen station's tags: which pair a look fits it by."""
    st = self.mission.stations.get(self.mission.station)
    return () if st is None else st[1]

  @property
  def rack(self) -> RackPose | None:
    """The chosen station as the loop works round it (`Body.rack`: +x out
    into the room)."""
    s = self._station
    return None if s is None else RackPose(s.x, s.y, s.yaw + math.pi)

  rack_prior = rack

  def choose_station(self, free=None) -> str | None:
    """The station whose catch holds its plug, else the nearest by a walk
    over its own map (`Navigator.nearest_by_walk`), its standoff the
    walk's end -- through floor it has not seen at the planner's price, as
    it would walk there -- of those `free` passes, where given."""
    from pluggybot.activity import station as st
    m = self.mission
    held = m.plugged_at()
    if held is not None:
      m.station = held
      return held
    ways = {name: (frame.to_world(st.STANDOFF_X, st.SEAT_Y), _seat(frame))
            for name, (frame, _) in m.stations.items()}
    if free is not None:
      ways = {name: way for name, way in ways.items() if free(*way)}
    if not ways:
      return None
    m.station = (next(iter(ways)) if len(ways) == 1 else
                 m.nearest_by_walk({name: way[0] for name, way in ways.items()}))
    return m.station

  @property
  def rights_itself(self) -> bool:
    """Whether it gets itself up: with its get-up policy, it does."""
    return self.mission.getup is not None

  @property
  def stuck_after_s(self) -> float:
    return self.GETUP_BUDGET_S if self.rights_itself else TOPPLE_HOLD_S

  @property
  def held_pitch(self) -> float:
    """The standing policy's bow, upright for the walker and the get-up:
    what its fall watch reads a tip past (`HumanoidMission._held_pitch`)."""
    return self.mission._held_pitch()

  @property
  def posture(self) -> str:
    """`getting_up` while its get-up policy has the joints, else `standing`
    (it rests standing)."""
    return "getting_up" if self.mission.legs == "getup" else "standing"

  # Its drivers are the mission's: the standing policy's, the walking
  # policy's and the arms'.
  stand = property(lambda self: self.mission.stand)
  walker = property(lambda self: self.mission.walker)
  reach = property(lambda self: self.mission.reach)

  # ---- which robot, and the seam -------------------------------------------

  @property
  def model(self):
    return self._m

  @property
  def data(self):
    return self._d

  @property
  def step_hooks(self) -> list:
    return self.mission.step_hooks

  @property
  def last_hooks(self) -> list:
    return self.mission.last_hooks

  @property
  def stepper(self):
    return self.mission.stepper

  def run(self, routine, name: str = ""):
    return tick.run(self.mission.stepper, routine, name)

  def kept_state(self):
    """What it believes and what its controllers hold, for a restart (#559:
    `HumanoidMission.kept_state`), and whether it rests -- and the station
    as its dock last saw it, in the believed world (#801), which its unplug,
    a re-plug and the dock's fix place the station by: forgotten, a restored
    unplug looked afresh where the charge flown straight through took none."""
    state, arrays = self.mission.kept_state()
    seen = self._station_seen
    return {**state, "stationSeen": (None if seen is None else
                                     [float(seen.x), float(seen.y), float(seen.yaw)])}, arrays

  def restore_kept(self, state, arrays) -> bool:
    if "legs" not in state:
      return False                      # saved before a humanoid kept any
    mapped = self.mission.restore_kept(state, arrays)
    # ...only of the station it was saved choosing, chosen back (#801): a save
    # from before it saw none
    seen = state.get("stationSeen")
    self._station_seen = (RackPose(*(float(v) for v in seen))
                          if seen is not None and state.get("station") == self.mission.station
                          else None)
    return mapped

  def book_owed(self) -> bool:
    return self.mission.book_owed()

  def forgo_owed(self) -> None:
    self.mission._owed = False

  @property
  def working(self) -> bool:
    """A hand out (#559): its move is a routine's, which no file holds, so
    a restart's save waits it out (`continuation.Keeper.busy`; one left out
    once its program is over, `HAND_OUT_S` at most) -- but not
    one carried at its side (#682), held there as a hanging arm is, its
    pose and its carry kept (`Reach.KEPT`): a carry lasts until a reach or a
    let-go, and saves held through it, a crash rolled the world back -- nor
    an arm left where its way home was held (`Reach.HELD_S`), its command
    kept where it is held, which lasts until a withdraw or a walk."""
    return any(p not in AT_EASE for p in self.reach.phase.values())

  def close(self) -> None:
    if self._tags is not None:
      self._tags.close()
      self._tags = None
    self.mission.close_places()

  # ---- where it is ---------------------------------------------------------

  def _true_stance(self) -> tuple[float, float, float]:
    """The stance as the simulator has it: the soles' middle on the floor
    and their mean heading -- the sim's own record, never an act."""
    m, d = self._m, self._d
    soles = [m.geom(self.handle.el(f"{s}_sole")).id for s in hm.SIDES]
    heads = [math.atan2(d.geom_xmat[g][3], d.geom_xmat[g][0]) for g in soles]
    yaw = math.atan2(sum(math.sin(h) for h in heads), sum(math.cos(h) for h in heads))
    mid = np.mean([d.geom_xpos[g] for g in soles], axis=0)
    return float(mid[0]), float(mid[1]), yaw

  @property
  def stance(self) -> tuple[float, float, float]:
    """Where it believes its stance is (`HumanoidMission.stance`)."""
    return self.mission.stance

  @property
  def reckoned(self) -> tuple[float, float, float]:
    """Its stance by its legs' own reckoning (`HumanoidMission.reckoned`)."""
    return self.mission.reckoned

  @property
  def unplanted(self) -> int:
    """How many of its legs' readings have not read both soles planted
    (#803: `HumanoidMission.unplanted`, counted at each of the odometry's
    ticks): nothing read afresh."""
    return self.mission.unplanted

  def to_stance(self, p) -> np.ndarray:
    """A believed world point in its stance frame."""
    x, y, yaw = self.stance
    return _rz(yaw).T @ (np.asarray(p, dtype=float) - [x, y, 0.0])

  def to_world(self, p) -> np.ndarray:
    """A point in its stance frame in the believed world."""
    x, y, yaw = self.stance
    return _rz(yaw) @ np.asarray(p, dtype=float) + [x, y, 0.0]

  def start_at(self, x: float, y: float, yaw: float) -> None:
    """Upright at (x, y) facing `yaw`, standing, its arms hanging, and told
    so: its odometry there, its drivers fresh and no robot seen (#675).
    Steps nothing (`Body.start_at`) and touches no map: a stand-up's goes
    in the lifecycle (#572)."""
    m, d = self._m, self._d
    adr = m.jnt_qposadr[m.joint(self.handle.el(f"{hm.ROBOT_ROOT}_root")).id]
    d.qpos[adr:adr + 3] = [x, y, hm.stand_height()]
    d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    stand = hm.stand_qpos()
    for name in hm.qpos_order():
      d.qpos[m.jnt_qposadr[m.joint(self.handle.el(name)).id]] = stand.get(name, 0.0)
    dadr = m.jnt_dofadr[m.joint(self.handle.el(f"{hm.ROBOT_ROOT}_root")).id]
    d.qvel[dadr:dadr + 6] = 0.0
    for name in hm.qpos_order():
      d.qvel[m.jnt_dofadr[m.joint(self.handle.el(name)).id]] = 0.0
    mujoco.mj_forward(m, d)
    self.mission.fresh_drivers()
    self.mission.drop_aside()
    # ...no placing window, nor the fall it would open one for: its points
    # were placed at the belief it was warped from (`unclip` keeps the map)
    self.mission._close_placing("warped")
    self.mission._fallen_at = None
    # ...and nobody its LIDAR saw from where it stood before (#675, #678),
    # nor what it read round it there (#717: a look's bow judged against it)
    self.mission.seen_t.clear()
    self.mission.peer_tracks.clear()
    self.mission._looked = None
    self.mission.over_returns = self.mission.peer_returns = self.mission.look_peers = None
    if self.mission.matcher is not None:
      self.mission.matcher.anchored(on=False)

  @property
  def pose(self):
    return self.mission.pose

  def pose_xy(self):
    x, y, _ = self.pose
    return x, y

  def true_pose(self):
    return self.mission.true_pose()

  def root_xy(self):
    return float(self._d.xpos[self.root][0]), float(self._d.xpos[self.root][1])

  def orientation(self):
    return tuple(float(v) for v in self._d.xquat[self.root])

  def footprint_centre(self):
    """Its soles' middle on its feet; while its get-up has its joints
    (`posture`) -- fallen, lying, getting up -- the middle of the floor its
    body covers (`Navigator.footprint_centre`). ⚠ Round its soles, a
    fallen robot's disc (`DOWN_ROBOT_CELLS`) left out its head and
    shoulders, 1.5 m from there, and another robot's plan ran through
    them (#580). The get-up takes the joints before the death seam reads
    it down (0.1-0.8 s, six falls); a body with no get-up policy never
    says it fell, and keeps its soles."""
    if self.posture == "standing":
      sx, sy, _ = self._true_stance()
      return sx, sy
    return self.mission.footprint_centre()

  def as_seen(self, x, y):
    return self.mission.as_seen(x, y)

  def from_seen(self, x, y):
    return self.mission.from_seen(x, y)

  def seen_at(self, root):
    return self.mission.seen_at(root)

  def placed(self, root, word):
    return self.mission.placed(root, word)

  moved_at = property(lambda self: self.mission.went_t)

  def level(self) -> bool:
    return self.mission.level()

  # ---- standing, and the motor level ---------------------------------------

  def hold_routine(self, seconds: float):
    return self.mission._drive_routine(seconds, 0.0, 0.0)

  def settle_routine(self, seconds: float):
    for _ in range(int(round(seconds / self._m.opt.timestep))):
      yield STILL

  def _arm_joint(self, act: int) -> tuple[str, int] | None:
    name = self._m.actuator(act).name[len(self.handle.prefix):]
    for s in hm.SIDES:
      joints = [f"{s}_{j}" for j in hm.ARM]
      if name in joints:
        return s, joints.index(name)
    return None

  def actuator(self, name: str) -> int:
    """An arm joint's driver or a gripper's, by its bare name
    (`left_elbow`, `right_gripper`): its id. The legs are the standing
    policy's and the waist the reach's posture's, never a caller's."""
    if name in hm.JOINT_NAMES and hm.kind(name) in hm.LEG:
      raise KeyError(f"{name} is the standing policy's")
    if name in hm.WAIST:
      raise KeyError(f"{name} is the reach's posture's")
    return int(self._m.actuator(self.handle.el(name)).id)

  def ramp_routine(self, act: int, target: float, speed: float, settle: float = 0.0):
    """An arm joint walked to `target` at `speed` (its arm's other joints
    held where they are, the arm's weight fed forward) -- an arm drawn in
    (#798) first walked back to its rest, but that joint, at `speed`, where
    that way is clear (`Reach.way_clear`) -- or a
    gripper's jaws to `target` m apart; then settled. ⚠ A fall lets go of the arm and
    ends the ramp (#520): ramped on, it drove the stand-up's fresh reach,
    whose hanging arms a walk's hand-over reads as home."""
    dt = self._m.opt.timestep
    joint = self._arm_joint(act)
    if joint is None:
      yield from self.mission.to_stand_routine()
      g = next(g for g in self.reach.grippers.values() if g.act == act)
      width = self.setpoint(act)
      want = min(max(target, 0.0), hp.GRIPPER.stroke)
      while abs(width - want) > 1e-9:
        width += max(-speed * dt, min(speed * dt, want - width))
        g.open(width)
        yield STILL
    else:
      yield from self.mission.to_stand_routine()
      side, k = joint
      falls = self.mission.falls
      q = self.reach.q_cmd[side].copy()
      # ...an arm drawn in for a push it read (#798) walked back to its rest
      # first, at this move's speed, the joint asked left where it is: a joint
      # moved alone moves from the arm a procedure posed (`Reach.drawn`) --
      # where that way keeps off its own parts and another robot, as its
      # draw-in's did (`Reach.way_clear`); refused, it moves from there
      back = None
      if self.reach.drawn[side] is not None:
        back = self.reach.rest[side].copy()
        back[k] = q[k]
        if not self.reach.way_clear(side, back):
          back = None
      self.reach.set_joints(side, q)
      while back is not None and np.abs(back - q).max() > 1e-9:
        if self.mission.falls != falls:
          return
        q += np.clip(back - q, -speed * dt, speed * dt)
        self.reach.q_to[side] = q.copy()
        yield STILL
      while abs(q[k] - target) > 1e-9:
        if self.mission.falls != falls:
          return
        q[k] += max(-speed * dt, min(speed * dt, target - q[k]))
        self.reach.q_to[side] = q.copy()
        yield STILL
      while not self.reach.done(side):
        if self.mission.falls != falls:
          return
        yield STILL
    yield from self.settle_routine(settle)

  def setpoint(self, act: int) -> float:
    joint = self._arm_joint(act)
    if joint is None:
      return 2 * float(self._d.ctrl[act])
    side, k = joint
    return float(self.reach.q_cmd[side][k])

  # ---- hands ---------------------------------------------------------------

  def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                    turns=None, refuse=False, carry=True):
    """⚠ True only once the hand HOLDS at the goal, never on `Reach.done`
    (#520): that is also a hand stopped short (`blocked`) and a hand
    hanging, as every hand is once a fall has let go of the reach and the
    stand-up has built a fresh one. A fall ends it at once; the next
    routine waits out the get-up. ⚠ ITS WAY OUT, AND ITS WAY HOME FROM
    THERE, KEEP OFF ANOTHER ROBOT ITS LIDAR SEES as it begins (#678;
    `HumanoidMission.look_round`, `Reach._kept_off`): where none does,
    `refuse` -- a verb's -- does not go, "kept off" (`hand_kept` says how,
    and whether the other hand's way would); the loop's own reach -- a
    charge's -- waits for one, looking again every `ARM_LOOK_S`,
    `ARM_WAIT_S` at most, then goes the way out that comes least near it:
    refused, a charge would fail, and a failed charge is a death. ⚠ A TURN
    ASKED, ITS PLACE IS CARRIED THROUGH THE TURN ITS STANCE COUNTS until the
    hand goes in (#837, `_Place`): every such reach's, the loop's own too,
    never a `path`'s -- nor, `carry` False, one to a place on its own body
    (the unplug's, to its port), which turned with it."""
    yield from self.mission.to_stand_routine()
    p = self.to_stance(pos)
    r = None if rot is None else _rz(self.stance[2]).T @ np.asarray(rot, dtype=float)
    self._why[side] = "out of reach"
    self._halted.discard(side)
    self._kept.pop(side, None)
    postures = reach_.REACH_POSTURES
    if path is not None:
      # ...the one it is in alone, a verb's, while the other hand holds something (#719)
      kept = self.reach.keep(side, refuse)
      # the posture the hand then follows its path in, and that one alone
      ways = [self.to_stance(q) for q in path]
      if turns is not None and len(turns) != len(ways):
        raise ValueError(f"a turn for each of the path's {len(ways)} points, not {len(turns)}")
      follow = self.reach.path_for(side, [p] + ways,
                                   rot=[r] + self._turns(list(turns)) if turns is not None else r,
                                   postures=None if kept is None else (kept,))
      if follow is None:
        return False
      postures = (follow,)
    went = False

    def goal() -> HandGoal:
      # ...planned afresh off each look, from the stance it stands in then
      return HandGoal(self.to_stance(pos), None if rot is None
                      else _rz(self.stance[2]).T @ np.asarray(rot, dtype=float), stiffness)

    def clear() -> bool:
      nonlocal went
      went = self._reached(side, goal(), postures, path is not None, words=refuse, verb=refuse)
      return went or refuse or self._why[side] != "kept off"
    why = yield from self.mission.arm_wait_routine(clear, (side,), "reach")
    if why == "fell":
      self._why[side] = "fell"
      return False
    if why == "waited":
      # ...waited out: the way out that comes least near it
      went = self._reached(side, goal(), postures, path is not None, words=False, refuse=False,
                           verb=refuse)
    if not went:
      return False
    falls = self.mission.falls
    # (the goal as taken: half a turn round, where the hand goes in so)
    place = (None if path is not None or rot is None or not carry
             else _Place(self.reach.goal[side], self.reckoned[2]))
    for _ in range(int(round(patience / self._m.opt.timestep))):
      if self.mission.falls != falls or self.reach.done(side):
        break
      if place is not None:
        if self.reach.phase[side] == "move" or self.reach.looking[side]:
          place.carry(self.reach.goal[side], self.reckoned[2])
        elif self.reach.phase[side] == "approach":
          # ...the hand goes in: its place carried no further
          _count_carried(self._places, "reaches", place.turned)
          place = None
      yield STILL
    held = self.mission.falls == falls and self.reach.phase[side] == "hold"
    self._why[side] = ("" if held else "fell" if self.mission.falls != falls
                       else "until" if side in self._halted
                       else "stopped short" if self.reach.done(side) else "out of time")
    return held

  @property
  def places_carried(self) -> dict:
    return {"reaches": self._places["reaches"], "mostDeg": round(self._places["mostDeg"], 2)}

  @property
  def moves_carried(self) -> dict:
    n = self._moves["moves"]
    return {"moves": n, "mostDeg": round(self._moves["mostDeg"], 2)} if n else {}

  def _reached(self, side, goal, postures, follows, words, refuse=True, verb=False) -> bool:
    """A reach planned and begun off one look round (`look_round`, #678):
    True; else False, `hand_why` and `hand_kept` saying why -- and, `words`,
    whether the other hand's way there would keep off that robot. `verb`: a
    procedure's reach, whose posture the other hand's grip keeps (#719)."""
    self._why[side] = "out of reach"
    self._kept.pop(side, None)
    self.reach.keep_out = self.mission.keep_out(self.mission.look_round())
    # ...a procedure's posture judged as it would swing its arms, against what
    # its depth camera saw where they swing (#747)
    self.reach.seen = self.mission.arms_seen() if verb else None
    try:
      if self.reach.reach(side, goal, postures=postures, flip=not follows, refuse=refuse,
                          verb=verb):
        return True
      # ...or where its approach is out of reach in that posture, in any: the
      # hand takes the path's posture once out (`Reach.carry`)
      # -- the grip asked, never half a turn round: the path's turns are its
      kept, own, swung = self.reach.kept[side], self.reach.own[side], self.reach.swung[side]
      if (follows and self.reach.kept_by[side] is None
          and self.reach.reach(side, goal, flip=False, refuse=refuse, verb=verb)):
        return True
      kept, own = self.reach.kept[side] or kept, self.reach.own[side] or own
      self.reach.swung[side] = self.reach.swung[side] or swung
      if own is not None and kept is None:
        # every way out passes through its own trunk (#722)
        self._why[side] = "own body"
      if self.reach.swung[side] is not None and kept is None and own is None:
        # every posture that puts it there swings an arm into what it saw
        # (#747) -- or, the first, brings its trunk into it (#763)
        self._why[side] = "head" if self.reach.swung[side].get("trunk") else "swing"
      if kept is not None:
        # every way out, or home from there, meets another robot's body
        self._why[side] = "kept off"
        # ...and what the other hand's way would do -- planned as its reach
        # would be, kept where this hand holds something -- or, where that hand
        # holds something and kept the body in its posture, that it does (#719)
        other = {}
        if words and not follows:
          its = self.reach.keeps(_OTHER[side], verb)
          other["other"] = ("holds" if self.reach.kept_by[side] is not None
                            else self.reach.clear_way(_OTHER[side], goal, **(
                              {} if its is None else {"postures": (its,)})))
        self._kept[side] = dict(kept, **other)
      return False
    finally:
      self.reach.keep_out = []
      self.reach.seen = None

  def hand_why(self, side) -> str:
    return self._why.get(side, "")

  def hand_stopped(self, side) -> dict | None:
    stopped = self.reach.stopped[side] if self._why.get(side) == "stopped short" else None
    return None if stopped is None else dict(stopped)

  def hand_swung(self, side) -> dict | None:
    swung = self.reach.swung[side] if self._why.get(side) in ("swing", "head") else None
    return None if swung is None else dict(swung)

  def hand_kept(self, side) -> dict | None:
    return self._kept.get(side)

  def posture_kept_by(self, side) -> str | None:
    return self.reach.kept_by[side]

  def arm_kept(self) -> dict | None:
    # ...one look, and only with an arm out that a walk would move: a hand
    # home, or carried at its side already (#682), sweeps nothing
    arms = self.reach
    out = [s for s in hm.SIDES if arms.phase[s] != "rest" and not arms.carried(s)]
    if not out:
      return None
    arms.keep_out = self.mission.keep_out(self.mission.look_round())
    if not arms.keep_out:
      arms.keep_out = []
      return None
    try:
      # ...each judged to where the walk takes it: carried, its carry pose
      carry = self.mission.carries()
      for s in out:
        if not arms.home_clear(s, carry.get(s)):
          return dict(arms.kept[s], hand=s, **({"carried": True} if s in carry else {}))
      return None
    finally:
      arms.keep_out = []

  def carrying(self, side) -> bool:
    return self.reach.carried(side)

  def arm_held(self, side) -> bool:
    return self.reach.held(side)

  @property
  def lifts_kept(self) -> list[dict]:
    return [dict(k) for k in self.mission.lifts_kept]

  @property
  def lifts_near(self) -> list[dict]:
    return [dict(k) for k in self.mission.lifts_near]

  @property
  def floor_share(self) -> dict | None:
    share = self.mission.floor_share
    return None if share is None else share.mark()

  def stop_hand(self, side) -> bool:
    # ⚠ only a hand of the standing body's: waiting out a get-up, the reach a
    # fall let go of still says its hand moves, and stopping that used up a
    # condition the stand-up's fresh reach then ran without
    if self.mission.legs != "stand" or not self.reach.halt(side, "until"):
      return False
    self._halted.add(side)
    return True

  def release_routine(self, side, refuse=False):
    """Out and home, waited for until its drivers read the arm there
    (`Reach.home`, #539), the posture back at the stand: "home"; "fell" -- a
    fall ends it at once, the next routine waiting out the get-up, as a
    reach's does -- or "held", not home in `RELEASE_S`: a hand that cannot
    come home ends the routine there, never the attempt it is in. ⚠ ITS
    GRIPPER IS OPENED FIRST, whatever it says it holds, as every way home
    lets go (`HumanoidMission.let_go_routine`, #669). ⚠ ITS
    LEGS GO BACK TO THE STANDING POLICY BEFORE ITS POSTURE IS WAITED ON,
    `STAND_BACK_S` AT MOST, the arm's word the answer (#668): an arm at
    rest is no hand out, and a step aside asked as it came home took them
    for the walker, under which the standing posture never moves. ⚠ ITS
    TRUNK IS WAITED ON STILL THERE (`Reach._posture_held`), never the posture
    the policy is shown alone (#693): off the stand, an arm with none of it
    ahead has its command home before the stand is asked (`Reach._go_home`),
    and the next verb began as the trunk still rose. The arm's word is its own as it
    came home: a waist turning home after swung the hanging arm into a
    counter's face, and read off its rest then it said "held". ⚠ ITS
    WAY HOME KEEPS OFF ANOTHER ROBOT ITS LIDAR SEES as it begins (#678;
    `Reach._kept_off`): where none does, `refuse` -- a verb's -- is "kept
    off", nothing moved and its gripper as it was, judged before the let-go
    (`hand_kept`); the loop's own -- a charge's -- waits for one as a walk's
    hand-over does (`HumanoidMission._arms_wait_routine`)."""
    yield from self.mission.to_stand_routine()
    falls = self.mission.falls
    self._kept.pop(side, None)
    try:
      # ...its way home judged against another robot its LIDAR sees, ONE look
      # as it begins (#678), before the let-go -- home to its rest, a hand
      # carried at its side too (#682), whose carry ends only once it goes
      if refuse:
        self.reach.keep_out = (self.mission.keep_out(self.mission.look_round())
                               if self.reach.phase[side] != "rest" else [])
        if self.reach.keep_out and not self.reach.home_clear(side, self.reach.rest[side]):
          self._kept[side] = dict(self.reach.kept[side])
          return "kept off"
        self.reach.drop_carry(side)
      else:
        self.reach.drop_carry(side)
        yield from self.mission._arms_wait_routine((side,), nav=False)
        if self.mission.falls != falls:
          return "fell"
      if not (yield from self.mission.let_go_routine((side,))):
        return "fell"
      self.reach.retreat(side)
      for _ in range(int(round(RELEASE_S / self._m.opt.timestep))):
        # ...or held, pressing on nothing where something holds it
        # (`Reach.HELD_S`): pressed on, a jaw on a counter's top tipped the
        # robot over backward inside this wait (#693's family)
        if self.mission.falls != falls or self.reach.home(side) or self.reach.held(side):
          break
        yield STILL
      came_home = self.reach.home(side)
    finally:
      self.reach.keep_out = []
    if self.mission.falls == falls:
      yield from self.mission.to_stand_routine(getup=False)
    left = int(round(STAND_BACK_S / self._m.opt.timestep))
    while left > 0 and self.mission.falls == falls and not (
        self.stand.settled and self.reach._posture_held()):
      left -= not self.reach.trunk_held          # (`reach.TRUNK_HELD_S`)
      yield STILL
    if self.mission.falls != falls:
      return "fell"
    return "home" if came_home else "held"

  def grip_routine(self, side, closed, force=None):
    """Shut -- squeezing with `force`, N a pad, or its sheet's (#525) -- its
    word is read once its jaws have closed or held (#493: `GRIP_SETTLE_S`),
    never while they stand open on something they do not yet squeeze."""
    yield from self.mission.to_stand_routine()
    g = self.reach.grippers[side]
    if closed:
      # ...a hand pressed on what it met eased first (`Reach.ease`): pressed,
      # its jaws dragged across a cube's board as they shut (#560)
      self.reach.ease(side)
      g.shut(force)
    else:
      g.open()
    yield from self.hold_routine(GRIP_S)
    if not closed:
      return True
    waited = 0.0
    while not g.held() and g.read()[0] > HELD_GAP_M and waited < GRIP_SETTLE_S:
      yield from self.hold_routine(GRIP_READ_S)
      waited += GRIP_READ_S
    return g.held()

  def gripped(self, side) -> bool:
    return self.reach.grippers[side].held()

  def lost_grip(self) -> None:
    self.mission.seen_floor.forget()

  @property
  def low_kept(self) -> list[dict]:
    return list(self.mission.low_kept)

  @property
  def lean_walks(self) -> list[dict]:
    return list(self.mission.lean_walks)

  @property
  def head_kept(self) -> list[dict]:
    return list(self.mission.head_kept)

  @property
  def searches_opened(self) -> list[dict]:
    return list(self.mission.searches_opened)

  @property
  def half_turns(self) -> dict[str, int]:
    return dict(self.reach.halves)

  @property
  def full_outs(self) -> dict:
    outs = self.reach.full_outs
    most = max(outs["mostNm"], *(v or 0.0 for v in outs["now"].values()))
    return {"ways": outs["ways"], "mostNm": round(most, 1),
            "stops": [dict(s) for s in outs["stops"]]}

  @property
  def homes_turned(self) -> dict:
    kept = self.reach.homes_turned
    return {**kept, "ways": [dict(w) for w in kept["ways"]]} if kept["read"] else {}

  @property
  def second_ways(self) -> dict:
    m = self.mission
    return ({"secondWays": [list(w) for w in m.second_ways]} if m.second_ways else {}) | (
      {"secondWaysMore": m.second_ways_more} if m.second_ways_more else {}) | (
      {"secondPlans": m.second_plans} if m.second_plans else {}) | (
      {"tollPlans": list(m.toll_plans)} if m.toll_plans[0] else {})

  def grip_gap(self, side) -> float:
    return self.reach.grippers[side].read()[0]

  def hand_at(self, side):
    p = self.to_world(self.reach.grip_now(side)[0])
    return float(p[0]), float(p[1]), float(p[2])

  def hand_sensed(self, side):
    got = self.reach.sensed_grip.get(side)
    if got is None or self.mission.legs == "getup":
      return None
    p = self.to_world(got)
    return float(p[0]), float(p[1]), float(p[2])

  def _watched(self) -> np.ndarray:
    """Every joint as the watcher's own reading has it (#530: a page's
    streams draw on their own noise, never the flight's)."""
    if self._watch is None:
      from pluggybot.humanoid.arms import SelfModel
      from pluggybot.humanoid.senses import JointSense
      self._watch = (JointSense(self._m, prefix=self.handle.prefix,
                                key=self.mission.noise.watcher),
                     SelfModel(hm.spec_for(self.mission.head_kind)))
    q, _, _ = self._watch[0].read(self._d)
    return q

  def hand_watched(self, side):
    q = self._watched()
    sm = self._watch[1]
    sm.pose(q, self.mission.stand.trunk.gravity())
    p = self.to_world(sm.grip_pose(side)[0])
    return float(p[0]), float(p[1]), float(p[2])

  def depth_watched(self, width, height):
    from pluggybot.perception.depth import DepthCamera
    key = (int(width), int(height))
    if self._depth_watch is None or self._depth_watch[0] != key:
      self._depth_watch = (key, DepthCamera(self._m, self.handle, width=key[0], height=key[1],
                                            mount="body", seed=self.mission.noise.seed("watched"),
                                            reach=DEPTH_REACH_M, unit=self.mission.d435))
    # ...its mount through the waist as the watcher reads it
    q, sm = self._watched(), self._watch[1]
    return self._depth_watch[1].frame(self._d, dict(zip(hm.WAIST, q[sm.waist]))).z

  def hand_follows(self, side, poses, rot=None) -> bool:
    return self.reach.path_for(side, [self.to_stance(p) for p in poses],
                               rot=self._turns(rot)) is not None

  def hand_reaches(self, side, pos, rot=None, verb=False) -> bool:
    r = None if rot is None else _rz(self.stance[2]).T @ np.asarray(rot, dtype=float)
    kept = self.reach.keeps(side, verb)
    # ...a procedure's judged as its reach would be, its swing too (#747)
    self.reach.seen = self.mission.arms_seen() if verb else None
    try:
      return self.reach.plans(side, HandGoal(self.to_stance(pos), r, 1.0),
                              **({} if kept is None else {"postures": (kept,)}))
    finally:
      self.reach.seen = None

  def _turns(self, rot):
    """A turn, or a list of them, the believed world frame's, in the stance
    frame's."""
    yaw = _rz(self.stance[2]).T
    if rot is None:
      return None
    if isinstance(rot, (list, tuple)):
      return [None if r is None else yaw @ np.asarray(r, dtype=float) for r in rot]
    return yaw @ np.asarray(rot, dtype=float)

  def gaze_routine(self, down):
    """A bow of `down` rad at the height it stands at, inside what the
    standing policy trained on, until its trunk is still there -- ⚠ NEVER
    WITH A HAND OUT, which keeps the posture it has: the bow carries the
    hand with it, and a look from a low reach's bow lifted the hand 43 cm
    (#525) -- ⚠ and no deeper than leaves its head clear of what stands in
    front of it (#717, `bow_room`). Returns None where it bowed as asked,
    else how it was held: the bow `asked` and the one taken (`bow`, rad),
    how far in front of its head, upright, that thing stands (`m`, `bow`
    then the one it leaves), and `pressed` where an arm the bow carried into
    something ended it."""
    yield from self.mission.to_stand_routine()
    if any(p != "rest" for p in self.reach.phase.values()):
      return None
    lo, hi = PITCH_RANGE
    height, want = float(self.reach.posture[0]), min(max(float(down), lo), hi)
    bow, held = want, None
    seeing = self.mission.sensors != "lidar" and not self.mission.net
    if seeing and want > float(self.reach.posture[1]) + 1e-9:
      # ...with no LIDAR (#837), its D435's look where it stands first: a room
      # in front of its head it did not see, no deeper than it stands,
      # `unseen` said, never a room read as clear (`_unseen`)
      self.mission.look_scan()
      if self._unseen(1.0, 0.0, head_front(height, want, self.mission.head_kind) + BOW_CLEAR_M) is not None:
        bow = float(self.reach.posture[1])
        held = {"asked": round(want, 4), "bow": round(bow, 4), "unseen": True}
    if held is None and want > float(self.reach.posture[1]) + 1e-9:
      bow, near = self.bow_room(want)
      if bow < want - 1e-9:
        held = {"asked": round(want, 4), "bow": round(bow, 4),
                "m": round(near - head_front(height, 0.0, self.mission.head_kind), 3),
                # ...what its D435 saw there, with no LIDAR (#837)
                **({"by": "camera"} if seeing else {})}
        was = self.bow_room(want, tall=True)[0] if seeing else bow
        if was > bow + 1e-9:
          self.mission.head_kept.append({"t": round(float(self._d.time), 2), "act": "bow", "m": held["m"],
                                         "bow": round(bow, 4), "without": round(was, 4)})
      if self.mission.sensors != "lidar" and not seeing:
        # ...a bow the skeleton refuses, the safety net's (#837), said
        self.mission.net_log.append({"t": round(float(self._d.time), 3), "net": "bow",
                                     "asked": round(want, 4), "bow": round(bow, 4)})
    self.reach.hold_posture(height, bow)
    waited = 0.0
    while not self.reach._posture_held() and waited < GAZE_WAIT_S:
      before = self.reach._held_down
      yield from self.hold_routine(GRIP_READ_S)
      # ...less what its ramps stood still for a held trunk (`reach.TRUNK_HELD_S`)
      waited += GRIP_READ_S - max(0.0, self.reach._held_down - before)
    if self.reach.press_ended is not None:
      # ...ended where an arm pressed (`Reach._press_stops`): the bow it took --
      # ⚠ but the room's own where that held it already (`m`): the robot is told
      # the room's reason, and reads this bow as what the room left it
      took = {} if held and "m" in held else {
        "bow": round(max(0.0, float(self.reach.posture[1])), 4)}
      held = {**(held or {"asked": round(want, 4)}), **took, "pressed": True}
    return held

  def bow_room(self, down: float, tall: bool = False) -> tuple[float, float]:
    """The deepest bow up to `down`, rad, at the height it stands at, whose
    head's front (`head_front`) stays `BOW_CLEAR_M` short of what its LIDAR
    reads at its head's height in front of it (`Navigator.over_returns`,
    and another robot's body the same scan saw, `peer_returns`: the
    `STEP_NEAREST`-th nearest within `BOW_HALF_M` either side of its
    stance's facing) -- 0 where even upright it does not -- and how far
    ahead that stands, m, its stance frame (inf: nothing). Off its newest
    scan where it was taken since it last walked and within `BOW_SCAN_S`,
    else one taken where it stands: the posture it stands in now is the one
    that scan was taken in. `tall`: with no LIDAR, of what its D435 saw only
    that at `OVER_Z` and up, for a flight's row (`Body.head_kept`)."""
    mi = self.mission
    t = float(self._d.time)
    over = mi.over_returns
    if over is None or t - over[0] > BOW_SCAN_S or over[0] < mi.last_motion_t:
      # ...one taken where it stands: none since it last walked, or old
      mi.look_scan()
    t_over, a, r, origin = mi.over_returns
    if tall:
      at = mi.tall_seen()
      a, r = a[at], r[at]
    ox, oy = origin if origin is not None else (0.0, 0.0)
    peers = mi.peer_returns
    looked = mi.look_peers
    if (not len(a) and (peers is None or peers[0] != t_over or not len(peers[1]))
        and (looked is None or looked[0] != t_over or not len(looked[1]))):
      return float(down), math.inf
    # ...and another robot's body the same scan saw: it stands at the head's
    # height too, and the head's room is the step's (`_kept_off`) no less
    if peers is not None and peers[0] == t_over and len(peers[1]):
      a, r = np.concatenate((a, peers[1])), np.concatenate((r, peers[2]))
    elif mi.look_peers is not None and mi.look_peers[0] == t_over and len(mi.look_peers[1]):
      a, r = np.concatenate((a, mi.look_peers[1])), np.concatenate((r, mi.look_peers[2]))
    # ...each return from the pelvis along its heading, into the stance
    # frame through its odometry's model of itself, posed every tick
    sm = mi.odo.sm
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, sm.d.qpos[3:7])
    yaw = _yaw(rot.reshape(3, 3))
    lx, ly = ox + np.cos(a) * r, oy + np.sin(a) * r
    sx = float(sm.d.qpos[0]) + math.cos(yaw) * lx - math.sin(yaw) * ly
    sy = float(sm.d.qpos[1]) + math.sin(yaw) * lx + math.cos(yaw) * ly
    ahead = sx[(sx > 0.0) & (np.abs(sy) <= BOW_HALF_M)]
    near = (float(np.partition(ahead, STEP_NEAREST - 1)[STEP_NEAREST - 1])
            if len(ahead) >= STEP_NEAREST else math.inf)
    height, bow = float(self.reach.posture[0]), float(down)
    while bow > 0.0 and head_front(height, bow, self.mission.head_kind) + BOW_CLEAR_M > near:
      bow = max(0.0, round(bow - BOW_STEP_RAD, 6))
    return bow, near

  def depth_cloud(self, width, height, min_z, frames=1, apart=0.1):
    """`depth_pictures`' points, one cloud."""
    pictures = yield from self.depth_pictures(width, height, min_z, frames, apart)
    return np.concatenate([p.points for p in pictures]) if pictures else np.zeros((0, 3))

  def depth_pictures(self, width, height, min_z, frames=1, apart=0.1):
    """Its D435's frames, each placed through its pelvis in its model of
    itself (posed off its encoders and IMU) and its stance: the camera
    rides the waist, its frame posed off the waist's reading."""
    from pluggybot.perception.depth import DepthCamera, DepthPicture
    key = (int(width), int(height), float(min_z))
    if getattr(self, "_depth", (None,))[0] != key:
      self._depth = (key, DepthCamera(self._m, self.handle, width=key[0], height=key[1],
                                      min_z=key[2], mount="body",
                                      seed=self.mission.noise.seed("measure"),
                                      reach=DEPTH_REACH_M, unit=self.mission.d435))
    cam = self._depth[1]
    out = []
    for _ in range(int(frames)):
      yield from self.hold_routine(apart)
      self.reach._pose()
      sm = self.reach.self_model
      joints = dict(zip(hm.WAIST, sm.q[sm.waist]))
      got = cam.frame(self._d, joints)
      rot = np.zeros(9)
      mujoco.mju_quat2Mat(rot, sm.d.qpos[3:7])
      rot = rot.reshape(3, 3)
      inside = got.points @ rot.T + sm.d.qpos[0:3]
      x, y, yaw = self.stance
      turned = _rz(yaw)
      origin, mat = cam.mount.pose(joints)
      out.append(DepthPicture(z=got.z, points=inside @ turned.T + [x, y, 0.0],
                              eye=(rot @ origin + sm.d.qpos[0:3]) @ turned.T + [x, y, 0.0],
                              turn=turned @ rot @ mat, focal=cam.focal_px, near=cam.min_z,
                              reach=cam.max_z, noise_k=cam.noise_k))
    return out

  def _report(self, rep: dict) -> dict:
    """A carry's or a pull's report (`Reach.report`), its stance frame's
    ways turned into the believed world frame."""
    out = dict(rep)
    yaw = _rz(self.stance[2])
    if "dx" in out:
      out["dx"], out["dy"], out["dz"] = (float(v) for v in yaw @ [rep["dx"], rep["dy"], rep["dz"]])
    if "direction" in out:
      out["direction"] = [float(v) for v in yaw @ np.asarray(rep["direction"], dtype=float)]
    return out

  def _held_routine(self, side, patience, move=None):
    """Wait out a hand's carry or pull: what it reported, or why it was cut
    short -- a fall (which lets go of the arms), its own feet moved
    (`FEET_MOVED_M`), or `patience`; its places carried through each turn
    its stance counts, where `move` (`_Move`) says so."""
    falls = self.mission.falls
    # ⚠ With no LIDAR by the step's own count, never the belief's: that one
    # holds the middle between its soles as it stands (`odometry.BOTH_TICKS`),
    # its stance is that middle, and a sole dragged 15 cm read as 0.5
    exact = self.mission.odo.exact
    x0, y0, _ = self.reckoned if exact else self.stance
    seen = self.mission.odo.corrected.copy()
    for _ in range(int(round(patience / self._m.opt.timestep))):
      if self.mission.falls != falls:
        return {"why": "fell", "seconds": 0.0, "moved": 0.0, "dx": 0.0, "dy": 0.0, "dz": 0.0}
      if self.reach.phase[side] != "carry":
        return self._report(self.reach.report[side])
      x, y, _ = self.reckoned if exact else self.stance
      # ...a step its legs count, never its belief put right as the hand works
      # (its place held by a face, `HumanoidMission._hold_step`), which
      # `reckoned` is less of already
      put = (0.0, 0.0) if exact else self.mission.odo.corrected - seen
      if math.hypot(x - x0 - float(put[0]), y - y0 - float(put[1])) > FEET_MOVED_M:
        self.reach.stop(side, "feet moved")
        return self._report(self.reach.report[side])
      if move is not None:
        move.carry(self.reach, self.reckoned[2])
      yield STILL
    self.reach.stop(side, "out of time")
    return self._report(self.reach.report[side])

  def move_hand_routine(self, side, pos, stiffness=1.0, speed=HOLD_SPEED, patience=20.0,
                        path=None, turns=None, verb=False):
    """...`path`, points it goes through on its way, in turn (#493: a lid's
    arc carried as one motion, from one posture that follows it all), and
    `turns`, the grip's turn at each. ⚠ A PROCEDURE'S (`verb`) GOES TO PLACES
    IN THE ROOM: carried through the turn its stance counts for as long as the
    hand is on its way (#837, `_Move`), never the loop's own (a charge's)."""
    yield from self.mission.to_stand_routine()
    ways = None if path is None else [self.to_stance(p) for p in path]
    if not self.reach.carry(side, self.to_stance(pos), stiffness, speed, path=ways,
                            turns=None if turns is None else self._turns(list(turns)),
                            verb=verb):
      rep = self.reach.report[side] if self.reach.out(side) else None
      return self._report(rep or {"why": "not out", "seconds": 0.0, "moved": 0.0,
                                  "dx": 0.0, "dy": 0.0, "dz": 0.0})
    move = _Move(self.reach, side, self.reckoned[2]) if verb else None
    rep = yield from self._held_routine(side, patience, move)
    if move is not None:
      _count_carried(self._moves, "moves", move.turned)
    return rep

  def pull_routine(self, side, direction, limit_n, distance_m, speed=HOLD_SPEED,
                   patience=30.0, give=True, verb=False):
    """THE PULL, a force move (#525): the hand that is out pulled -- or
    pushed -- along `direction` with at most `limit_n`, N, as the hand reads
    it, at most `speed`, m/s, going where what it holds takes it across that
    way, its turn giving -- or, not `give`, holding its line and its turn
    (`Reach.pull`); stopped at `distance_m` along its
    way, held fast, its grip lost ("let go"), out of reach, its feet moved,
    or `patience` run out."""
    yield from self.mission.to_stand_routine()
    d = _rz(self.stance[2]).T @ np.asarray(direction, dtype=float)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    t0 = float(self._d.time)
    if not self.reach.out(side):
      return self._report({"why": "not out", "seconds": 0.0, "moved": 0.0, "along": 0.0,
                           "dx": 0.0, "dy": 0.0, "dz": 0.0, "direction": list(d), "force": 0.0})
    start = self.reach.grip_now(side)[0].copy()
    gripped = self.gripped(side)
    if not self.reach.pull(side, d, limit_n, distance_m, speed, give, verb=verb):
      # ...nothing moved: no stop of its arm's read as this pull's (#744)
      rep = {**(self.reach.report[side] or {}), "why": "out of reach", "stops": []}
    else:
      rep = yield from self._held_routine(side, patience)
      rep = dict(self.reach.report[side] or rep) if rep["why"] not in ("fell", "feet moved",
                                                                     "out of time") else rep
    why = rep["why"]
    # ...a grip lost ends it "let go", but where its stop condition ended it
    # first, that is how it ended (the condition may be the grip's own word)
    if gripped and not self.gripped(side) and why not in ("fell", "until"):
      why = "let go"
    h = self.reach.grip_now(side)[0]
    disp = h - start
    n = float(np.linalg.norm(disp))
    way = rep.get("way") or list(disp / n if n > 1e-9 else d)
    return self._report({"why": why, "seconds": round(float(self._d.time) - t0, 3),
                         "moved": round(n, 4), "along": round(float(rep.get("went", disp @ d)), 4),
                         "dx": float(disp[0]), "dy": float(disp[1]), "dz": float(disp[2]),
                         "direction": [float(v) for v in way],
                         "force": round(float(rep.get("force") or 0.0), 2),
                         "stops": list(rep.get("stops") or ())})

  def hand_force(self, side):
    f = _rz(self.stance[2]) @ self.reach.sensed_force[side]
    return float(f[0]), float(f[1]), float(f[2])

  def verb_step_routine(self, ahead, left=0.0, turn=0.0):
    """A procedure's step: `step_routine`, `HumanoidMission.stepping` held
    for all of it (#798's (b')) -- a step at the work, the one walk a push a
    hanging hand reads is read in (`Reach.stepping`); never the loop's own
    steps (a charge's to its seat, the lost search's)."""
    self.mission.stepping = True
    try:
      return (yield from self.step_routine(ahead, left, turn))
    finally:
      self.mission.stepping = False

  def step_routine(self, ahead, left=0.0, turn=0.0, patience=STEP_PATIENCE_S, way_in=False):
    """THE STEP (#525): its hands home -- or a hand whose gripper says it
    holds something carried at its side, the walk's hand-over's (#682,
    `HumanoidMission.to_walk_routine`) -- it turns `turn` on the
    spot, walks `ahead` and `left` in the frame it then stands in -- one
    motion at `STEP_V` (`BACK_V` backing up), or the one and then the other
    where the walker would not walk that way (`_step_walks`) -- and stands:
    a walk stops once what its legs reckon it has walked, and its speed times
    `STEP_STOP_S`, reach its length, so a stride, about 5 cm of the
    stance's, is the least it goes (asked under `STEP_SHORT_M` a walk may
    take none). Its legs are the walking policy's meanwhile. Returns how it
    ended (`why`: "stepped", "too short" -- the walk its legs reckon went
    under `STEP_LEAST_M`, asked at least that -- "turned short" -- its feet
    held, the turn `TURN_MISS_RAD` off after its pulses, and no walk taken --
    "blocked"
    -- its walk got nowhere (then `stuck` says what its legs counted, in which
    window, #751, and `walk` that walk's own way, whether its own windows had
    it under way, and where its legs and its scans took it from where it set
    off, #766), or kept off another robot as
    a walk does (`_kept_off`, #670), or kept off a wall or what stands at its knees
    (`_Room`, #717: then `keptOff` says how) -- "fell", "out of time"), in
    how long, and where its stance went, by its own reckoning, in the stance
    frame it stood in before (`dx`, `dy`, m; `turn`, rad) -- and by its scans
    of the room, the matcher's corrections in (`mdx`, `mdy`: what a pressed
    step is told by, #718). ⚠ BY ITS LEGS' RECKONING
    ALONE, never a correction the matcher made meanwhile (`_by_legs`): a
    correction is no step, and the band's matcher at its station, its
    corrections walked as steps, stopped a step to the seat 3.6 cm inside it
    (#581's stage 2). ⚠ Under `exact` its stop and its report are its count
    by height, as the LIDAR robot's are, never the belief's by load
    (`odometry.HeightCount`). ⚠ ITS LEGS GO BACK TO STANDING ONCE BOTH SOLES READ
    DOWN, AND WHERE THE SETTLE'S BOUND RAN OUT FIRST IT SAYS SO, `feetDown`
    false (#740; `HumanoidMission.to_stand_routine`)."""
    mi = self.mission
    # ...the hands that hold as it begins: one empty once a walk is judged by
    # memory forgets the floor first (`_remembered`)
    self._step_grips = tuple(side for side in hm.SIDES if self.gripped(side))
    yield from mi._getup_routine()
    by_legs = self._by_legs()
    t0, s0, falls = float(self._d.time), by_legs(self.stance), mi.falls
    b0 = self.stance
    walks = _step_walks(ahead, left)
    # ...nor, any of its walks heading nearer another robot it would stand
    # too near as that walk begins (`_kept_off`), turns or hands its legs
    # over: refused at its walk, each such step took 1.3 s and moved its
    # feet (#670). Its walks' ways and starts as asked, after its turn.
    c, s = math.cos(turn), math.sin(turn)
    at = (0.0, 0.0)
    for a_, l_ in walks:
      wa, wl = c * a_ - s * l_, s * a_ + c * l_
      n = math.hypot(wa, wl)
      kept = self._kept_off(wa / n, wl / n, 0.0, math.inf, at)
      if kept is not None:
        return {"why": "blocked", "seconds": 0.0, "dx": 0.0, "dy": 0.0, "turn": 0.0,
                "keptOff": self._kept_said(kept)}
      at = (at[0] + wa, at[1] + wl)
    net = None
    back_in = False
    # ...and when its memory judged the walks before its turn: each walk asks
    # it as of then (log entry 328)
    judged = float(self._d.time)
    if walks and mi.sensors != "lidar":
      if not mi.net:
        # ...nor, with no LIDAR (#837), a walk whose way lies past what a look
        # of its D435 sees once it has turned (`STEP_VIEW_RAD`, `_unseen`),
        # refused before it turns or its legs move, as above, said ("unseen")
        # -- but the unplug's step back the way it came in (`way_in`,
        # `PLUGGED_BACK_M`), and a walk over floor it saw before (`_past_look`):
        # a met cell not known low as of when each walk is expected to begin
        # (log entry 351's RD11: its legs' hand-over where an arm holds at its
        # pose, its turn's least, a split step's earlier walks'), never as of its
        # patience's end -- a walk begun later asks again as it begins
        back_in = way_in and self._back_the_way_in(walks, turn)
        handing = mi.legs != "walk" and any(p in HAND_OVER_PHASES and not mi.reach.grippers[s].opened()
                                            for s, p in mi.reach.phase.items())
        due = judged + (HAND_OVER_DUE_S if handing else HANDS_HOME_DUE_S) + _turn_s(turn)
        if not back_in and self._past_look(walks, turn, remember=not way_in, now=due):
          return {"why": "blocked", "seconds": 0.0, "dx": 0.0, "dy": 0.0, "turn": 0.0,
                  "keptOff": {"by": "unseen"}, "pressed": "unjudged"}
      else:
        # ...but an instrument's safety net reads it, said (`net_log`)
        net = {"t": round(t0, 3), "net": "step"}
        mi.net_log.append(net)
    if abs(turn) > TURN_STOP_RAD:
      patience += TURN_CLOSE_S

    held = mi.held_s
    stuck = None

    def over() -> str | None:
      # ...a wait for an arm's way home counted against no patience, as a
      # walk's (#678), nor a hold through the other robot's blocking run (#690)
      if mi.falls != falls:
        return "fell"
      return "out of time" if float(self._d.time) - t0 - (mi.held_s - held) > patience else None
    length, why = math.hypot(ahead, left), "stepped"
    if abs(turn) > TURN_STOP_RAD or length:
      # the legs to the walker, its arms home, before anything is measured:
      # out of a deep bow the pelvis came 16 cm forward on its own, and the
      # hand-over outlasted `STEP_STUCK_S` (#525)
      yield from mi.to_walk_routine()
      why = over() or why
    if why == "stepped" and abs(turn) > TURN_STOP_RAD:
      why = yield from self._turn_routine(turn, over, by_legs, s0[2])
    # ⚠ A TURN IS TAKEN AS ON THE SPOT: its feet shuffle round, the stance
    # truly moves 2-6 cm and the odometry is 3-7 cm off over it (turns of
    # 17-86 deg) -- so the step's move is the walks' alone, measured from
    # where the turn left the belief
    s_mid = by_legs(self.stance)
    # ...and where its scans have it, the matcher's corrections in (#718)
    b_mid = self.stance
    self._jump = 0.0
    kept = None
    for k, (a_, l_) in enumerate(walks):
      if why == "stepped":
        # ...where each walk set off, by its legs and by its scans: a stall is
        # judged on the walk that stalled alone (#766, `steps._pressed`)
        walked = (by_legs(self.stance), self.stance, a_, l_)
        # ...each walk reading every scan the step has taken, its hand-over's
        # and its turn's included: standing still, the LIDAR takes none
        # ...the belief's planted foot by the weight it bears under `exact`,
        # the step's own count's by height (#837, `HumanoidMission.step_walk`,
        # `odometry.HeightCount`)
        mi.step_walk = True
        try:
          why, kept, stuck = yield from self._walk_routine(a_, l_, over, by_legs, since=t0,
                                                           back_in=back_in, judged=judged)
        finally:
          mi.step_walk = False
        if stuck is not None:
          # ...under way by its own windows, before the step's below: a walk
          # that got nowhere is never judged pressed (#766's review)
          walked += (stuck["underWay"],)
        if stuck is not None and len(walks) > 1:
          # ...one of an oblique step's two walks counts its own way alone,
          # never the step's (#751)
          stuck["way"] = _walk_way(a_, l_)
          if k and not stuck["underWay"]:
            # ...and the second is under way only where the first walked, as
            # a step's walk is judged (#649: its stance, `STEP_LEAST_M`), the
            # stride's carry in: the first's stop rule counts the carry, and
            # can end it on a lean over planted feet
            stuck["underWay"] = _along(by_legs(self.stance), s_mid, *walks[0]) >= STEP_LEAST_M
    seen = mi.odo.corrected.copy()
    # ...handed over once both soles read planted, or its bound out (#740)
    settled = yield from mi.to_stand_routine()
    d_ = mi.odo.corrected - seen
    self._jump = max(self._jump, math.hypot(float(d_[0]), float(d_[1])))
    for _ in range(int(round(STEP_SETTLE_S / self._m.opt.timestep))):
      yield STILL
    if mi.falls != falls:
      why = "fell"
    if why == "blocked" and kept and kept["by"] == "keep":
      # ...how far off the robot it kept off stands now, its stride's carry
      # and settle walked
      px, py, _ = mi.pose
      bodies = mi._bodies()
      if kept["of"] < len(bodies):
        b = bodies[kept["of"]]
        kept["m"] = round(math.hypot(b.x - px, b.y - py), 3)
    elif why == "blocked" and kept and "room" in kept:
      # ...and a wall or a counter, as its senses read it now (#717)
      now = kept["room"].now(kept["by"])
      if math.isfinite(now):
        kept["m"] = round(now, 3)
    x1, y1, yaw1 = by_legs(self.stance)
    b1 = self.stance
    if not length:
      x1, y1 = s_mid[0], s_mid[1]
      b1 = b_mid
    d = _rz(s0[2]).T @ np.array([x1 - s_mid[0], y1 - s_mid[1], 0.0])
    matched = _rz(b0[2]).T @ np.array([b1[0] - b_mid[0], b1[1] - b_mid[1], 0.0])
    if why == "blocked" and stuck is not None:
      # ...and the walk that stalled, from where it set off, in the same frames
      # (#766): one of an oblique step's two walks is no step that stepped
      (wx, wy, _), wb, wa, wl, own = walked
      wd = _rz(s0[2]).T @ np.array([x1 - wx, y1 - wy, 0.0])
      wm = _rz(b0[2]).T @ np.array([b1[0] - wb[0], b1[1] - wb[1], 0.0])
      walked = {"ahead": wa, "left": wl, "underWay": own, "dx": float(wd[0]),
                "dy": float(wd[1]), "mdx": float(wm[0]), "mdy": float(wm[1])}
    # ...and a walk its own legs reckon went nowhere did not walk (#649)
    if why == "stepped" and length >= STEP_LEAST_M:
      if _along((x1, y1), s_mid, ahead, left) < STEP_LEAST_M:
        why = "too short"
    rep = {"why": why, "seconds": round(float(self._d.time) - t0, 3), "dx": float(d[0]),
            "dy": float(d[1]), "turn": math.remainder(yaw1 - s0[2], 2 * math.pi),
            "mdx": float(matched[0]), "mdy": float(matched[1]), "jump": round(self._jump, 4),
            **({"keptOff": self._kept_said(kept)} if why == "blocked" and kept else {}),
            # ...or how its walk got nowhere (#751), and that walk's own way and
            # travel (#766)
            **({"stuck": stuck, "walk": walked} if why == "blocked" and stuck is not None
               else {}),
            # ...and its legs gone back to standing before both its soles had
            # read down, its settle's bound out (#740)
            **({"feetDown": False} if settled is False else {})}
    if mi.sensors != "lidar":
      # ...with no LIDAR no scan of the room says where it went (#837): the
      # belief's move is the legs' own, and a pressed step is judged by
      # nothing (`steps._pressed`), said, never read as one that went
      for r in (rep, rep.get("walk") or {}):
        r.pop("mdx", None), r.pop("mdy", None)
      rep["pressed"] = "unjudged"
    if net is not None:
      net.update(why=why, **({"by": rep["keptOff"]["by"]} if "keptOff" in rep else {}))
    return rep

  def _by_legs(self):
    """A pose of the belief's, (x, y, heading), as the legs' reckoning alone
    has it since now: less what corrections from outside it have moved the
    belief by since (`StanceOdometry.corrected`) -- and under `exact` moved as
    the step's own count by height has moved since, never the belief's by
    load or by the middle between its soles (`odometry.HeightCount`)."""
    odo = self.mission.odo
    at = odo.corrected.copy()
    if odo.exact:
      ahead = odo.count.ahead.copy()

      def by_count(pose):
        d, a = odo.corrected - at, odo.count.ahead - ahead
        return (pose[0] - float(d[0]) + float(a[0]), pose[1] - float(d[1]) + float(a[1]),
                pose[2] - float(d[2]))
      return by_count

    def by_legs(pose):
      d = odo.corrected - at
      return pose[0] - float(d[0]), pose[1] - float(d[1]), pose[2] - float(d[2])
    return by_legs

  def _turn_routine(self, turn, over, by_legs, s0):
    """A step's turn, `turn` rad from the heading `s0` its stance had as
    the step began (`TURN_BIG_RAD`'s note): over `TURN_BIG_RAD` the
    walker's own turn first, as before, on its pelvis's heading; then
    short pulses closed on the stance's own heading, read after a settle, until
    it is within `TURN_TOL_RAD`, at most `TURN_PULSES`. Returns "stepped",
    "turned short" (its pulses spent, still `TURN_MISS_RAD` off), or what
    `over` says."""
    mi, dt, why = self.mission, self._m.opt.timestep, "stepped"
    # the stance's heading counted unwrapped, from where it stood: wrapped,
    # one past pi never ended
    last = by_legs(self.stance)[2]
    done = math.remainder(last - s0, 2 * math.pi)

    def seen() -> None:
      nonlocal last, done
      now = by_legs(self.stance)[2]
      done += math.remainder(now - last, 2 * math.pi)
      last = now
    settle = TURN_SETTLE_S
    if abs(turn) > TURN_BIG_RAD:
      heading, turned = by_legs(mi.pose)[2], 0.0
      while why == "stepped" and turned * math.copysign(1.0, turn) < abs(turn) - TURN_STOP_RAD:
        yield from mi._twist_routine(0.0, 0.0, math.copysign(TURN_W, turn))
        seen()
        now = by_legs(mi.pose)[2]
        turned += math.remainder(now - heading, 2 * math.pi)
        heading = now
        why = over() or why
      settle = TURN_SETTLE_BIG_S
    pulses = 0
    while why == "stepped":
      for _ in range(int(round(settle / dt))):
        yield from mi._twist_routine(0.0, 0.0, 0.0)
        seen()
        why = over() or why
        if why != "stepped":
          return why
      togo = turn - done
      if abs(togo) <= TURN_TOL_RAD:
        break
      if pulses == TURN_PULSES:
        return "turned short" if abs(togo) > TURN_MISS_RAD else why
      for _ in range(int(round(_turn_pulse(togo) / dt))):
        yield from mi._twist_routine(0.0, 0.0, math.copysign(TURN_W, togo))
        seen()
        why = over() or why
        if why != "stepped":
          return why
      pulses, settle = pulses + 1, TURN_SETTLE_S
    return why

  def _walk_routine(self, ahead, left, over, by_legs, since, back_in=False, judged=None):
    """One straight walk of a step, its legs the walker's: "stepped" once
    what its legs reckon it has walked (`by_legs`), and its speed times
    `STEP_STOP_S`, reach its length; "blocked" where it gets nowhere in a
    window, its first `STEP_START_S`, or where it keeps off another robot
    (`_kept_off`, judged where its stride's carry would take it, off the
    scans taken since `since`, the step's start); else what `over` says.
    With no LIDAR a way its look did not see is "blocked" too, unless the
    step goes back the way it came in (`back_in`, `_back_the_way_in`); one
    past what a look sees, or whose every look leaned, asks its memory as of
    `judged`, the time its step judged it before its turn (`_past_look`).
    Returns (why, how it kept off, or None, and how it got nowhere, or None:
    under `m` m along its way in a window of `s` s, `underWay` once an earlier
    window had passed -- what its legs counted, never why, #751)."""
    mi, dt = self.mission, self._m.opt.timestep
    length = math.hypot(ahead, left)
    ux, uy = ahead / length, left / length
    keep = None
    if mi.sensors != "lidar" and not mi.net:
      # ...with no LIDAR (#837), its D435's look where it stands first -- one
      # taken leaning waited out (`STEP_LEVEL_WAIT_S`) -- and only a way it
      # saw (`_unseen`), or past what a look sees, or with every look
      # leaning, saw before (`_remembered`): standing still, its frames are
      # the layer's, taken a period apart, and one before its turn faced
      # elsewhere
      why = yield from self._look_routine(over, wait=not back_in)
      if why is not None:
        return why, None, None
      walk = length + STEP_V * STEP_STOP_S
      leaned = not mi.look_folded
      if back_in:
        unseen = None
      elif leaned and (self.charging() or not mi.maps()):
        # ...never asked of its memory with its plug in (`_past_look`), nor
        # with its trunk pulled over by an arm (`HumanoidMission._hangs`): its
        # legs are counted a walk there that its body does not take
        unseen = {"by": "unseen", "m": 0.0}
      elif leaned or abs(math.atan2(uy, ux)) > STEP_VIEW_RAD:
        # ...⚠ a look its memories did not keep lets no walk go, whatever its
        # way, since the walk stops on them: its memory of the floor judges it,
        # and it keeps off what that held as it was judged (`_Room`) -- and off
        # what that look itself showed
        keep = {}
        unseen = self._remembered(ux, uy, walk, keep=keep, t=judged)
        if leaned:
          lean = {"t": round(float(self._d.time), 2), "deg": round(math.degrees(math.atan2(uy, ux)), 1),
                  "m": None if unseen is None else unseen["m"]}
          mi.lean_walks.append(lean)
          keep.update(mi.look_shows())
      else:
        unseen = self._unseen(ux, uy, walk + STEP_WALL_M)
      if unseen is not None:
        # ...said as what is true here: its turn, or an oblique step's first
        # walk, may already have moved it ("unseenWalk", never "did not go")
        return "blocked", {**unseen, "by": "unseenWalk"}, None
    x0, y0, yaw = by_legs(mi.pose)
    # the walk's way in the world, and its twist in the trunk's frame
    wx, wy = math.cos(yaw) * ux - math.sin(yaw) * uy, math.sin(yaw) * ux + math.cos(yaw) * uy
    pace = BACK_V if ahead < -abs(left) else STEP_V
    speed, went, mark, window = 0.0, 0.0, (float(self._d.time), 0.0), STEP_START_S
    under_way = False
    held = mi.held_s
    seen = mi.odo.corrected.copy()
    # ...and walls and furniture (#717), off every scan the step has taken
    # as a walk's front stop reads the other robot's
    room = _Room(mi, ux, uy, since, float(self._d.time), keep)
    while True:
      if mi.held_s != held:
        # ...held through the other robot's blocking run (#690): its window
        # counts none of it
        mark, held = (mark[0] + mi.held_s - held, mark[1]), mi.held_s
      x, y, _ = by_legs(mi.pose)
      now = wx * (x - x0) + wy * (y - y0)
      speed += min(1.0, dt / 0.2) * ((now - went) / dt - speed)
      went = now
      # ...the largest single correction of its belief as it walks (#718)
      d = mi.odo.corrected - seen
      self._jump = max(self._jump, math.hypot(float(d[0]), float(d[1])))
      seen = mi.odo.corrected.copy()
      if went + max(speed, 0.0) * STEP_STOP_S >= length:
        return "stepped", None, None
      kept = self._kept_off(ux, uy, max(speed, 0.0) * STEP_STOP_S, since)
      if kept is None:
        kept = room.kept(max(speed, 0.0) * STEP_STOP_S, went)
        if room.shown_by is not None:
          lean["shown"] = {"by": kept["by"], "m": kept["m"]}
      if kept is not None:
        return "blocked", kept, None
      if float(self._d.time) - mark[0] >= window:
        if went - mark[1] < STEP_STUCK_M:
          return "blocked", None, {"m": STEP_STUCK_M, "s": window, "underWay": under_way}
        mark, window, under_way = (float(self._d.time), went), STEP_STUCK_S, True
      why = over()
      if why is not None:
        return why, None, None
      yield from mi._twist_routine(pace * ux, pace * uy, 0.0)

  def _unseen(self, ux, uy, reach, half=STEP_SEEN_HALF_M):
    """With no LIDAR (#837): None where its D435's look where it stands
    (`HumanoidMission.look_picture`) saw its way (`ux`, `uy`, its stance's
    frame) out to `reach` m from its head (`unseen_along`), else how it was
    kept: `by` "unseen", `m` how far along the first cell it did not see
    lies. No look at all is a way unseen."""
    mi = self.mission
    pic = mi.look_picture
    if pic is None or mi.look_t < mi.last_motion_t:
      return {"by": "unseen", "m": 0.0}
    m = unseen_along(pic, mi.head_origin(), ux, uy, reach, half)
    return None if m is None else {"by": "unseen", "m": m}

  def _remembered(self, ux, uy, walk, origin=None, pelvis=(0.0, 0.0), keep=None, t=None, now=None):
    """With no LIDAR (#837): None where its memory of the floor (`seen_before`)
    holds its way (`ux`, `uy`, its stance's frame) out to where its walk
    would stop, `walk` m on, from its head and its pelvis -- or from `origin`
    and `pelvis`, its level frame -- else how it was kept, as `_unseen` says
    it. A hand that held as the step began and holds nothing now forgets the
    floor first (`lost_grip`: its lift dropped what it held). Into `keep`,
    where given, what its walk keeps off (`seen_before`). As of time `t`,
    where given, else now: a walk asks as of the judgement before its turn
    (log entry 328: the turn took seconds, and floor that aged past
    `FLOOR_FREE_S` meanwhile refused the walk its judgement had let go) --
    but a met cell not known low as of `now`, where given (the step's check,
    as of when that walk is expected to begin: log entries 337's RD7 and
    351's RD11), else now (log entry 331's RD1)."""
    mi = self.mission
    if any(not self.gripped(side) for side in self._step_grips):
      self.lost_grip()
    at = float(self._d.time)
    now, t = at if now is None else now, at if t is None else t
    way = (mi.seen_floor, mi.head_origin() if origin is None else origin, ux, uy, walk,
           mi.pose, mi.odo.corrected, t, pelvis)
    m = seen_before(*way, keep=keep, now=now)
    n, k = (_by_the_way(cells, pelvis, ux, uy, walk, mi.pose)
            for cells in (mi.seen_floor.outlived(t, now), mi.seen_floor.beside_low(t, now)))
    if n or k:
      mi.low_kept.append({"t": round(at, 2), "cells": n, "without": seen_before(*way, now=now, plain=True),
                          "m": m, **({"beside": k, "withoutBeside": seen_before(*way, now=now, beside=False)}
                                     if k else {})})
    return None if m is None else {"by": "unseen", "m": m}

  def _past_look(self, walks, turn: float, remember: bool = True, now: float | None = None) -> bool:
    """With no LIDAR (#837): does a walk of these `walks` after `turn` lie
    past what a look sees (`STEP_VIEW_RAD`) -- over floor its memory does
    not hold (`_remembered`, each walk from where the one before it ends; a
    met cell not known low as of `now`, where given, the first walk's start,
    plus the earlier walks' least, `_walk_s`)? Never remembered where not
    `remember` (a step the unplug asks) nor with its plug in (`charging`):
    the unplug's step back is its own rule (`_back_the_way_in`)."""
    if all(abs(math.atan2(l_, a_)) <= STEP_VIEW_RAD for a_, l_ in walks):
      return False
    if not remember or self.charging():
      return True
    c, s = math.cos(turn), math.sin(turn)
    ox, oy = self.mission.head_origin()
    at, pelvis = (c * ox - s * oy, s * ox + c * oy), (0.0, 0.0)
    for a_, l_ in walks:
      n = math.hypot(a_, l_)
      wx, wy = (c * a_ - s * l_) / n, (s * a_ + c * l_) / n
      if (abs(math.atan2(l_, a_)) > STEP_VIEW_RAD
          and self._remembered(wx, wy, n + STEP_V * STEP_STOP_S, at, pelvis, now=now) is not None):
        return True
      at, pelvis = (at[0] + n * wx, at[1] + n * wy), (pelvis[0] + n * wx, pelvis[1] + n * wy)
      now = None if now is None else now + _walk_s(a_, l_)
    return False

  def _look_routine(self, over, wait: bool = True):
    """With no LIDAR (#837), its D435's look where it stands (`look_scan`)
    -- and, where `wait`, one taken leaning (its memories kept none,
    `look_folded`) taken again every `DEPTH_PERIOD`, standing,
    `STEP_LEVEL_WAIT_S` at most. Returns what `over` says meanwhile, else
    None."""
    mi = self.mission
    mi.look_scan()
    t0 = float(self._d.time)
    while wait and not mi.look_folded and float(self._d.time) - t0 < STEP_LEVEL_WAIT_S - 1e-9:
      why = over()
      if why is not None:
        return why
      yield from self.hold_routine(DEPTH_PERIOD)
      mi.look_scan()
    return None

  def _back_the_way_in(self, walks, turn: float) -> bool:
    """With no LIDAR (#837): does a step the unplug asks (`way_in`) of these
    `walks` after `turn` go back the way it came in to its seat, unseen as it
    is? Its plug in as the step begins (`charging`), put in by its dock
    (`plugged_by`: a redock's was put in from wherever it stood, and None is
    no dock's), no turn taken (`TURN_STOP_RAD`), each walk within
    `STEP_VIEW_RAD` of straight back, and `PLUGGED_BACK_M` at most in all --
    and the unplug gives it only while its earlier steps given it leave room
    (`charge._unseen_left`). Never asked for another step: after a failed
    unplug the undock's turn leaves it facing away, its plug in, and a
    procedure's step back would walk into the station. The other robot still
    keeps it off as any step's walk; nothing sees behind it."""
    mi = self.mission
    if (mi.sensors == "lidar" or mi.net or mi.plugged_by != "dock" or not walks
        or abs(turn) > TURN_STOP_RAD):
      return False
    for a_, l_ in walks:
      if abs(math.remainder(math.atan2(l_, a_) - math.pi, 2 * math.pi)) > STEP_VIEW_RAD:
        return False
    return sum(math.hypot(a_, l_) for a_, l_ in walks) <= PLUGGED_BACK_M and self.charging()

  def _kept_off(self, ux, uy, carry, since, at=(0.0, 0.0)):
    """A STEP KEEPS OFF ANOTHER ROBOT AS A WALK DOES (#670; SimNotes,
    "Two robots at the counter"): its walk going (`ux`, `uy`) in the trunk's
    frame from `at` (m, in that frame; where it stands, or where an earlier
    walk of the step will leave it), `carry` m more were it stopped now, None
    while it is clear -- else how it keeps off, `by`:

    - "keep": where its carry would take its middle is inside the disc a
      walk's plan keeps round that robot's middle (`Navigator._cells`, as
      `Body.others` answers it: its reported pose standing or walking, its
      body lying, resting or dead) and the walk heads nearer that middle --
      begun inside, a step only goes away (a walk out of a disc goes out);
      `m` between the middles now, `keepM` the disc, `of` which robot;
    - "body": the newest scan since `since` has that robot's body inside
      the walks' front stop turned to the way (`HumanoidMission.in_front`),
      its carry farther on, `m` along it -- and, for the dock alone
      (`_step_kept`, `_refuser`; never the record), where in its map the
      nearest of those returns lies. ⚠ ITS RETURNS ALONE
      (`Lidar.exclude_robot`'s split, #316, as the walks' depth camera holds
      for its peer channel's alone, #328): the work is nearer than the
      walks' stop -- stood at the chest's and the drawer's work spots, their
      own faces read 0.35-0.38 m ahead, inside its 0.40, and the door's and
      the cube's 0.42-0.46."""
    mi = self.mission
    px, py, th = mi.pose
    c, s = math.cos(th), math.sin(th)
    vx, vy = c * ux - s * uy, s * ux + c * uy
    qx = px + c * at[0] - s * at[1] + vx * carry
    qy = py + s * at[0] + c * at[1] + vy * carry
    for i, b in enumerate(mi._bodies()):
      keep = self._step_keep(b, self._seat_keep)
      dx, dy = b.x - qx, b.y - qy
      if math.hypot(dx, dy) < keep and vx * dx + vy * dy > 0.0:
        self._step_kept = {"by": "keep", "m": round(math.hypot(b.x - px, b.y - py), 3),
                           "keepM": round(keep, 2), "of": i}
        return self._step_kept
    seen = mi.peer_returns
    if seen is not None and seen[0] >= since and len(seen[2]):
      ahead, box = mi.front_box(seen[1] - math.atan2(uy, ux), seen[2], mi.FRONT_STOP_RANGE + carry)
      if box.any():
        i = int(np.flatnonzero(box)[np.argmin(ahead[box])])
        kept = {"by": "body", "m": round(float(ahead[i]), 3)}
        r, a = float(seen[2][i]), th + float(seen[1][i])
        self._step_kept = {**kept, "at": (px + r * math.cos(a), py + r * math.sin(a))}
        return kept
    return None

  def _step_keep(self, b, seat: bool) -> float:
    """How far a step's carried middle keeps off the robot `b` (`_kept_off`'s
    "keep"): the disc a walk's plan keeps round it -- but a seat step's with
    no LIDAR (`seat`, `_seat_step_routine`) a body's width off one standing
    (`SEAT_STEP_KEEP_M`)."""
    mi = self.mission
    keep = mi._cells(b) * mi.grid.resolution
    return min(keep, SEAT_STEP_KEEP_M) if seat and not b.down else keep

  def seat_kept(self, sx, sy, seat):
    """`Body.seat_kept`: the dock's steps' own keep (`_step_keep`, a seat
    step's), along their straight way from the standoff to where they aim
    (`_seat_step_routine`: the middle of the seat's window), each robot
    placed as the steps place it (`_bodies`). ⚠ FROM THE STANDOFF, NEVER
    WHERE IT STANDS: asked from a waiting spot or of another station, where
    it stands says nothing of the way its steps will take; a dock begun
    elsewhere (`NEAR_STANDOFF_M`) is held by the refusal it met
    (`seat_refused`). ⚠ NEVER ONE DOWN OR DEAD, neither waited for nor asked
    (`KeepClear`; #731 holds a station by one alive): its disc still refuses
    the steps, and the trip ends as it did before this rule."""
    from pluggybot.humanoid import charge
    mi = self.mission
    if mi.sensors == "lidar":
      return None
    seat = (float(seat[0]), float(seat[1]))
    length = math.dist((sx, sy), seat)
    if length <= 0.0:
      return None
    stepping = mi.sensors != "lidar" and not mi.net      # ...as `_seat_step_routine` steps
    short = 0.5 * (charge.SEAT_TOL_M - charge.SEAT_IN_M) if stepping else 0.0
    end = (seat[0] - (seat[0] - sx) * short / length, seat[1] - (seat[1] - sy) * short / length)
    up = [b for b in mi._bodies() if not (b.down or b.dead)]
    return kept_on_way(up, (sx, sy), end, lambda b: self._step_keep(b, stepping))

  def _refuser(self, kept: dict):
    """Which robot a step to the seat was refused for (`_kept_off`), as
    `seat_refused` says it, its word as it was then -- or None: "keep" names
    its robot (`of`); "body", its returns, the robot placed nearest the
    nearest of them (`at`) within its own disc of it, none further
    (furniture, a robot behind). ⚠ Never one down or dead (`seat_kept`'s
    rule)."""
    mi = self.mission
    bodies = mi._bodies()
    if kept.get("by") == "keep" and kept.get("of") is not None and kept["of"] < len(bodies):
      b = bodies[kept["of"]]
    elif kept.get("at") is not None:
      ax, ay = kept["at"]
      near = [b for b in bodies if math.hypot(b.x - ax, b.y - ay) <= mi._cells(b) * mi.grid.resolution]
      if not near:
        return None
      b = min(near, key=lambda b: math.hypot(b.x - ax, b.y - ay))
    else:
      return None
    if not b.root or b.down or b.dead:
      return None
    word = None if b.word is None else (float(b.word[0]), float(b.word[1]))
    return b.root, float(b.x), float(b.y), word

  @staticmethod
  def _kept_said(kept: dict) -> dict:
    """How a step kept off another robot, as its record says it: which robot
    it was is the step's own business."""
    return {k: v for k, v in kept.items() if k not in ("of", "room")}

  # ---- senses --------------------------------------------------------------

  def pack(self, capacity_wh: float, charge_scale: float):
    return HumanoidPack(self, capacity_wh, charge_scale)

  def depth_camera(self):
    """Its D435 as the loop's near-field reads it (#559): the frames its
    walk lays its low layer from (`HumanoidMission.latest_depth`)."""
    return _SharedDepth(self.mission)

  def camera_frames(self):
    eye = self.mission.eye
    return None if eye is None else eye.frames(self.handle.prefix)

  def know_peer(self, root: str) -> None:
    """The other robot's body out of its LIDAR's scan and its depth
    camera's points (#559), as the quadruped's: painted into the map, a
    robot walked past walls in the one that passed it -- with no LIDAR,
    found in them instead (#837)."""
    mi = self.mission
    if mi.sensors == "lidar":
      mi.lidar.exclude_robot(root)
      mi.depth.exclude_robot(root)
      # ...and whose geoms its points come off, by the sim's word
      mi.peer_root_of.update((int(g), root) for g in robot_geoms(self._m, root))
    # ⚠ WITH NO LIDAR ITS D435 SPLITS NOTHING (#837 lane B): the other robot's
    # pixels are the part's, owned by nobody, and it is FOUND in them
    # (`HumanoidMission._found_peers`)
    if mi.judge is not None:
      mi.judge.exclude_robot(root)

  def _detector(self):
    if self._tags is None:
      from pluggybot.perception.tags import TagDetector
      self._tags = TagDetector(self._m, self.handle.el(TAG_CAMERA))
    return self._tags

  def detect_tags(self) -> dict:
    return self._detector().detect(self._d)

  def build_cameras(self) -> None:
    self._detector()
    self.mission._place_detector()

  def spot(self, tag: int, at_height: float | None = None) -> dict | None:
    """One tag's centre in the believed world frame off one decode of its
    colour imager, through the camera's pose in its model of itself (the
    joints off their drivers, the tilt off its IMU) and its stance; or None
    where it does not decode. With `at_height`, the ray through the tag's
    centre is cut at that height instead of PnP's range: {x, y, z, range,
    normal}, the normal into the tag's face, world frame. ⚠ A CUBE WEARS
    ITS TAG ON EVERY FACE (`perception.tags.TagDetector.detect_all`): the face
    seen most square-on is the one read -- looking down on the chest's
    knob, the last decoded was its top, seen edge-on."""
    return self._decoded(tag, at_height)

  def watch(self, tag):
    if tag is None:
      self.mission.sight.stop()
    else:
      self.mission.sight.start(int(tag))

  def sighting(self):
    return self.mission.sight.newest

  def _sighted(self, tag: int) -> dict | None:
    """A watch's picture (`perception.watch.TagWatch`): `spot`'s decode,
    the camera placed through its model of itself as its arm's loop last
    posed it (#554) -- read afresh, every picture drew on its encoders'
    noise, and a watch nothing read changed the flight. A picture before
    that loop has posed it (a reach built by a stand-up) shows nothing."""
    if any(g is None for g in self.reach.sensed_grip.values()):
      return None
    return self._decoded(tag, fresh=False)

  def _decoded(self, tag: int, at_height: float | None = None,
               fresh: bool = True) -> dict | None:
    """`spot`'s reading, its model of itself posed afresh off its senses
    (`fresh`) or as its arm's loop last posed it."""
    faces = [d for d in self._detector().detect_all(self._d) if d["id"] == tag]
    if not faces:
      return None

    def square_on(d):
      t = np.asarray(d["t"])
      return float(np.asarray(d["normal"]) @ (t / np.linalg.norm(t)))
    seen = max(faces, key=square_on)
    if fresh:
      self.reach._pose()
    sm = self.reach.self_model
    # Kinematics places bodies; a camera is placed by `mj_camlight`.
    mujoco.mj_camlight(sm.m, sm.d)
    cam = sm.m.camera(TAG_CAMERA).id
    origin, rot = sm.d.cam_xpos[cam].copy(), sm.d.cam_xmat[cam].reshape(3, 3)
    # The detector's camera is x right, y down, z ahead; MuJoCo's looks along
    # its -z with y up.
    t = np.array(seen["t"])
    p = origin + rot @ np.array([t[0], -t[1], -t[2]])
    if at_height is not None:
      ray = p - origin
      cut = (at_height - origin[2]) / ray[2] if abs(ray[2]) > 1e-9 else 1.0
      p = origin + ray * cut
    n = rot @ np.array([seen["normal"][0], -seen["normal"][1], -seen["normal"][2]])
    e = rot @ np.array([seen["edge"][0], -seen["edge"][1], -seen["edge"][2]])
    w = self.to_world(p)
    nw, ew = _rz(self.stance[2]) @ n, _rz(self.stance[2]) @ e
    return {"x": float(w[0]), "y": float(w[1]), "z": float(w[2]),
            "range": float(np.linalg.norm(p - origin)), "normal": tuple(float(v) for v in nw),
            "edge": tuple(float(v) for v in ew)}

  # ---- posture and rest ----------------------------------------------------

  def rest_routine(self):
    """It rests STANDING, by itself: `resting` once it has stood still long
    enough (`humanoid.way`, #559); nothing to do."""
    return
    yield

  def stand_routine(self):
    return
    yield

  resting = property(lambda self: self.mission.resting)

  # ---- going places: its mission's -------------------------------------------

  def go_to_routine(self, x, y, timeout=None, stop=None):
    kw = {k: v for k, v in (("timeout", timeout), ("stop", stop)) if v is not None}
    return self.mission.drive_to_routine(x, y, **kw)

  last_drive = property(lambda self: self.mission.last_drive)

  def gave_up(self, record, peer="the other robot") -> str:
    """...a humanoid walks (#559)."""
    from pluggybot.navigator import gave_up
    return gave_up(record, peer).replace("the drive gave up", "the walk gave up", 1)

  def face_routine(self, heading):
    return self.mission.face_routine(heading)

  def verb_face_routine(self, heading):
    return self.mission.verb_face_routine(heading)

  def look_around_routine(self):
    return self.mission._spin_routine()

  def velocity_routine(self, seconds, v, w):
    return self.mission._drive_routine(seconds, v, w)

  grid = property(lambda self: self.mission.grid)
  belief_events = property(lambda self: self.mission.belief_events)

  @property
  def match_counts(self) -> dict:
    m = self.mission.matcher
    if m is not None:
      return dict(m.counts)
    # ...with no LIDAR, what the walls said of each frame (#837)
    w = self.mission.walls
    return {f"walls_{k}": n for k, n in w.counts.items()} if w is not None else {}

  def forget_world(self, new_robot: bool = False) -> None:
    """`Body.forget_world`: the map, its layer, the walls it is kept off,
    the plan it last made, the places it found, a search its interrupt
    stopped, a step aside under way to a spot on that map
    (`HumanoidWay.drop_aside`), and the station as its dock last saw it,
    in the frame the belief leaves (#801), gone; and with no LIDAR the
    building's axes its walls taught (#837), and at a true death
    (`new_robot`) the gyro's offset and scale they learnt too (a station's
    fix keeps both: `_fix_at`) and its camera's share off the floor
    (`FloorShare`: the camera's, not the place's, so a stand-up keeps it)."""
    m = self.mission
    if m.walls is not None:
      m.walls.forget(parts=new_robot)
    if m.floor_share is not None and new_robot:
      m.floor_share.forget()
    m.drop_aside()
    m.forget_map()
    m.places.forget()
    m.low[:] = 0.0
    m._walls_t, m._walls_mask, m._plan_memo = None, None, None
    m._find_kept = None
    self._station_seen = None

  def plan_frontier(self, blacklist):
    from pluggybot.behavior.navigation import plan
    grid = self.grid
    if self.mission.sensors != "lidar":
      # ...with no LIDAR (#837) its map holds only the floor its D435
      # measured, and the walls the layer laid are the planner's own: the
      # frontier is the edge of that floor on the planning grid, never the
      # foot of a wall whose far side is unknown
      grid = copy.copy(grid)
      grid.grid = self.mission._planning_grid()
      if not (grid.grid < FREE_THRESH).any():
        # ...and with none measured yet (a boot, a stand-up's forgotten map),
        # never "nothing left unseen": a look round where it stands
        return None, "only-near"
    return plan(grid, self.pose, blacklist, self.mission.INFLATION_CELLS,
                own_component=True)

  def reachable(self, points):
    return self.mission.reachable(points)

  def settle_place(self) -> None:
    self.mission.settle_place()

  def lost_routine(self, fixture, stop=None):
    """No station in sight where the belief puts it (#476's rule): lost, it
    looks for its station by its head's camera (`charge.LOST_*`, #572) --
    round where it stands, then from viewpoints outward from where it
    believes the station's standoff is, over its own map, nearest by the
    walk first and a look round at each, its walks watching for the tags (a
    find's search, `humanoid.places`) -- and once a look has seen them,
    walks nearer by what it saw (`_near_station_routine`) until a look fits
    the station near enough to put the belief right by (`_fix_at`): the
    station commissioned as the dock is. The loop's walk to the standoff
    then goes again on the belief put right. True once a look did; `stop`,
    asked between its moves, ends the search, as `charge.LOST_PATIENCE_S`
    does. ⚠ BY WHAT IT SEES, NEVER BY ITS BELIEF, which is what is wrong:
    stepping in toward where the belief put the station, the search looked
    at the wrong wall from 1.5 m off and further, and found it 0 times in
    43 (#572's stage 2). Its `lost` and `searched` records are those the
    quadruped's were (`belief_event`), and its search keeps its map until a
    fix moves the belief (`_fix_at`)."""
    from pluggybot.humanoid import charge
    from pluggybot.humanoid.places import LOOKED_M, VIEWPOINT_PATIENCE_S, next_viewpoint
    if self._station is None:
      return False
    t0, m = float(self._d.time), self.mission
    m.belief_event("lost", fixture="station", station=m.station)
    until = t0 + charge.LOST_PATIENCE_S
    near = self.charge_standoff()[:2]
    looked: list[tuple[float, float]] = []
    tried: list[tuple[float, float]] = []
    since, fix, ended, rounds = t0, None, "", 0

    def over() -> str:
      if stop is not None and stop():
        return "interrupted"
      return "out of time" if float(self._d.time) >= until else ""

    def seen() -> bool:
      s = m.station_sighting
      return s is not None and s["t"] >= since

    def halt() -> bool:
      return seen() or bool(over())

    while not ended:
      if seen():
        if rounds == charge.NEAR_ROUNDS:
          ended = "seen, never near"
          break
        rounds += 1
        found, fix = yield from self._near_station_routine(over)
        if found:
          ended = "found"
          break
        # ...and seen again after this, nearer by it again
        since = float(self._d.time) + 1e-9
        continue
      ended = over()
      if ended:
        break
      here = self.pose_xy()
      if not any(math.hypot(here[0] - lx, here[1] - ly) < LOOKED_M for lx, ly in looked):
        yield from m._look_around_routine(halt)
        looked.append(here)
        continue
      wall, seen_over, frontier, walk, known = m._search_map(looked, near)
      vp = next_viewpoint(near, here, looked, tried, wall, frontier, seen_over, walk, known)
      if vp is None:
        ended = "seen, never near" if rounds else "not found"
        break
      tried.append(vp)
      left = until - float(self._d.time)
      yield from m.drive_to_routine(vp[0], vp[1], timeout=min(left, VIEWPOINT_PATIENCE_S),
                                    stop=halt)
    found = ended == "found"
    m.belief_event("searched", found=found, ended=ended, fixture="station",
                   seconds=round(float(self._d.time) - t0, 1), viewpoints=len(tried),
                   arounds=len(looked), dropped=bool(fix is not None and fix["dropped"]),
                   station=m.station)
    return found

  def _near_station_routine(self, over):
    """Its station seen by its head's camera: nearer by what it saw --
    `charge.NEAR_M` out of the station's face as the newest look places it
    (`charge.rough`) -- facing it, and a look of the colour imager (the
    dock's, `charge.look_routine`) and of the head's camera (`charge.
    near_fit`), in `charge.NEAR_TRIES` at most: the first that fits the
    station puts the belief right off it (`_fix_at`). (True and the fix's
    record -- None where the look agreed with the belief -- or False and
    None.) ⚠ THE STATION IT SAW, WHICHEVER (#560): its charge goes there
    -- each station is commissioned, and its pair says which it is -- for a
    lost robot looking for one station sees another as often."""
    from pluggybot.humanoid import charge
    from pluggybot.humanoid.places import VIEWPOINT_PATIENCE_S
    m = self.mission
    for _ in range(charge.NEAR_TRIES):
      if over():
        break
      m.station = m.station_sighting.get("station", m.station)
      rough = charge.rough(m.station_sighting)
      ax, ay = rough.to_world(-charge.NEAR_M, 0.0)
      yield from m.drive_to_routine(ax, ay, timeout=VIEWPOINT_PATIENCE_S,
                                    stop=lambda: bool(over()))
      cx, cy = rough.to_world(0.0, 0.0)
      yield from self.face_routine(math.atan2(cy - self.pose[1], cx - self.pose[0]))
      seen = yield from charge.look_routine(self)
      if seen is None:
        t = float(self._d.time)
        m.look_for_places()
        if m.station_sighting is not None and m.station_sighting["t"] >= t:
          seen = charge.near_fit(m.station_sighting)
          # ...fitted on the pair this look saw, whichever station's
          if seen is not None:
            m.station = m.station_sighting.get("station", m.station)
      if seen is not None:
        return True, self._fix_at(seen)
    return False, None

  def _fix_at(self, seen, dock: bool = False, unplug: bool = False) -> dict | None:
    """The belief put where the station, seen as `seen`, says it stands
    (`_fixed_to`), as the dock is (#476). Past `FIX_TOL_*` the
    belief moves, and the map laid on the old belief goes, its places with
    it (`forget_world`, #681); the dock's fix lays it afresh round the seat
    (`anchor_at_dock`) -- ⚠ but with no LIDAR (#837) the dock's fix (`dock`)
    keeps its floor alone by default, or as it lies, or drops it
    (`HumanoidMission.fix_keeps`, `keep_map`; SimNotes, "A station's fix
    keeps the camera robot's map"). Only where the walls had taught the axes
    before it and keep them, and never past `KEEP_FIX_MAX_M` or
    `KEEP_FIX_MAX_RAD` nor after the lost search: those drop it. ⚠ The
    unplug's look after its step back (`unplug`, `fix_at_unplug`) measures
    the creep, the body moved while its legs counted nothing, never the
    map's skew: its heading is set as known (`WallHeading.known`), the axes
    and the gyro's parts not weighed, and the map kept (`keep_map`) whatever
    the turn, unless `fix_keeps` is `drop`. Its `fixed` record, `dropped`
    where the map went, or None where the look agreed with the belief."""
    x, y, yaw = self.pose
    tx, ty, tyaw, moved, turned = _fixed_to(self._station, (x, y, yaw), seen)
    if moved < FIX_TOL_M and turned < FIX_TOL_RAD:
      # ...the belief where the station says: a placing window has its answer
      self.mission._close_placing("station")
      return None
    mi = self.mission
    mi._set_pose(tx, ty, tyaw)
    told = {}
    heading = mi.walls
    # ...the axes as the map was laid on them, read before the fix weighs
    # them: untaught, `fixed` keeps nothing and says True
    taught, axes = heading is not None and heading.taught, True
    if heading is not None and unplug:
      # ...a turn nobody counted, the body's: no error of the filter's
      heading.known(float(self._d.time), tyaw, walls.FIX_SD_RAD)
      told = {"wallAxes": "kept"}
    elif heading is not None:
      # ...the station's heading weighed against the axes: one they disagree
      # with forgets the axes they taught (#837)
      axes = heading.fixed(float(self._d.time), yaw, tyaw, walls.FIX_SD_RAD)
      told = {"wallAxes": "kept" if axes else "forgotten"}
    keep = mi.sensors != "lidar" and mi.fix_keeps != "drop" and (
      unplug or (dock and taught and axes and moved <= KEEP_FIX_MAX_M
                 and turned < KEEP_FIX_MAX_RAD))
    if keep:
      # ...everything of the old belief but the map: a step aside, a placing
      # window's points, a search its interrupt stopped, the dock's look
      mi.drop_aside()
      mi._close_placing("station")
      mi._walls_t, mi._walls_mask, mi._plan_memo = None, None, None
      mi._find_kept = None
      self._station_seen = None
      mi.keep_map()
    else:
      # ...the axes and the gyro's parts are no map's: put back
      held = None if heading is None else heading.kept_state()
      self.forget_world()
      if heading is not None:
        heading.restore_kept(held)
    return mi.belief_event("fixed", (x, y, yaw), fixture="station", tags=2,
                           atM=round(math.hypot(seen.x - x, seen.y - y), 2),
                           moved=True, dropped=not keep, station=mi.station, **told)

  places = property(lambda self: self.mission.places)

  def find_tag_routine(self, tag, near, patience, stop=None, resume=False):
    """Its mission's search (`humanoid.places`, #559's stage 3): the
    quadruped's, its looks through the head's navigation camera."""
    return self.mission.find_routine(tag, near=near, patience=patience, stop=stop,
                                     resume=resume)

  # ---- the quadruped's world: not the humanoid's yet -----------------------

  def start_discovery(self) -> None:
    """No rack in its world to watch for (#559): the quadruped's went with
    it, and the day begins here all the same."""

  def refresh_rack(self):
    return None

  def charge_standoff(self):
    """Where its walk to the station ends, facing it: its tags in view, room
    to line up (`activity.station.STANDOFF_X`)."""
    from pluggybot.activity import station as st
    x, y = self._station.to_world(st.STANDOFF_X, st.SEAT_Y)
    return x, y, self._station.yaw

  def charge_seat(self):
    """Where it stands to plug in: another robot there holds the station."""
    return _seat(self._station)

  def dock_routine(self):
    """From the standoff, plugged in (`humanoid.charge`): it faces the
    station, fits it off its tags, steps to the seat as it sees it (again
    while off it) and plugs itself in. "docked", or why not -- `NOT_SEEN`
    where the tags were not in sight."""
    from pluggybot.activity import station as st
    from pluggybot.humanoid import charge
    self._charge_trace = []
    self.seat_refused = None
    # ...and no clock until this dock puts the plug in (#703), nor its facing
    self.mission.plugged_t = self.mission.plugged_facing = None
    if self._station is None:
      return "no station"
    # ...facing the cup from where it stands, never the station's own
    # heading: from 0.2 m to one side that put the far tag out of view
    cx, cy = self._station.to_world(0.0, 0.0)
    yield from self.face_routine(math.atan2(cy - self.pose[1], cx - self.pose[0]))
    seen = yield from charge.look_routine(self)
    if seen is None:
      return NOT_SEEN
    # ...and the legs' own reckoning from the look `seen` is, never a
    # correction of the belief's since (`plugged_facing`)
    legs = self._by_legs()

    def to_seat(seen):
      # ...the seat from where it stands now, as `seen` fits the station:
      # (ahead, left, turn, placed, lined up)
      sx, sy = seen.to_world(st.SEAT_X, st.SEAT_Y)
      x, y, yaw = self.pose
      c, s_ = math.cos(seen.yaw), math.sin(seen.yaw)
      ahead, left = (sx - x) * c + (sy - y) * s_, -(sx - x) * s_ + (sy - y) * c
      turn = math.remainder(seen.yaw - yaw, 2 * math.pi)
      self._charge_trace.append({"seat": [round(ahead, 3), round(left, 3), round(turn, 3)]})
      placed = -charge.SEAT_IN_M <= ahead <= charge.SEAT_TOL_M and abs(left) <= charge.SEAT_TOL_M
      return ahead, left, turn, placed, placed and abs(turn) <= charge.SEAT_TOL_RAD

    refused = None
    for _ in range(charge.SEAT_STEPS):
      ahead, left, turn, placed, lined = to_seat(seen)
      if lined:
        break
      self._step_kept = None
      r = yield from self._seat_step_routine(ahead, left, turn, placed)
      # ...with no LIDAR its steps go on past one kept off another robot (a
      # later one may go in: B49's batch): the robot its LAST step was kept
      # off, where it names one
      refused = (self._refuser(self._step_kept) if self.mission.sensors != "lidar"
                 and self._step_kept is not None
                 and (r.get("keptOff") or {}).get("by") in ("keep", "body") else None)
      looked = yield from charge.look_low_routine(self)
      if looked is not None:
        seen, legs = looked, self._by_legs()
    else:
      if refused is None:
        return "not lined up"
      if not to_seat(seen)[4]:
        # ...its last step kept off that robot, and where it stands then,
        # read once off the look after that step, not lined up: the station
        # held while that robot stays (`seat_refused`, `HubLifecycle._seat_held_by`)
        self.seat_refused = refused
        return SEAT_KEPT
    self._station_seen = seen
    why = yield from charge.plug_in_routine(self, seen, self._charge_trace)
    if self.charging():
      # ...its own clock from here, whatever its last try's word: the port may
      # seat a plug just after it (#703; SimNotes, "The unplug after a long charge")
      self.mission.plugged_t, self.mission.plugged_by = float(self._d.time), "dock"
      # ...and how it faced the station as its last look saw it, turned since
      # by its legs' reckoning alone (#837)
      self.mission.plugged_facing = math.remainder(seen.yaw - legs(self.pose)[2], 2 * math.pi)
    return "docked" if why == "plugged in" else why

  def _seat_step_routine(self, ahead, left, turn, placed):
    """A step to the seat (`dock_routine`), as asked -- but with no LIDAR and
    no net (#837) aimed at the middle of the seat's window (no look of its
    sees a way back past it), and one whose way then lies more than
    `STEP_FACE_RAD` off the heading it would walk in turns to face its way,
    walks straight where its D435 looks and turns back; one `placed` turns
    alone (a few cm sideways is a way no look of its sees). Its steps keep a
    body's width off a robot standing (`SEAT_STEP_KEEP_M`), not the disc."""
    from pluggybot.humanoid import charge
    mi = self.mission
    if mi.sensors == "lidar" or mi.net:
      return (yield from self.step_routine(ahead, left, turn))
    self._seat_keep = True
    try:
      if placed:
        return (yield from self.step_routine(0.0, 0.0, turn))
      ahead -= 0.5 * (charge.SEAT_TOL_M - charge.SEAT_IN_M)
      b = math.atan2(left, ahead)
      if abs(b) <= STEP_FACE_RAD:
        return (yield from self.step_routine(ahead, left, turn))
      r = yield from self.step_routine(math.hypot(ahead, left), 0.0,
                                      math.remainder(turn + b, 2 * math.pi))
      if r["why"] == "stepped":
        return (yield from self.step_routine(0.0, 0.0, -b))
      if r["why"] != "fell":
        # ...and back to the station's heading whatever stopped it but a fall:
        # left facing its way, the next look saw no tags (#837's review)
        yield from self.step_routine(0.0, 0.0, math.remainder(turn - float(r.get("turn", 0.0)), 2 * math.pi))
      return r
    finally:
      self._seat_keep = False

  def charging(self) -> bool:
    """Its pack takes the charger's current: a station's port catch holds
    its plug (`activity.station`) -- the BMS reads the current."""
    return self.mission.plugged_in()

  def plugged_seat(self):
    """The seat of the station whose port catch holds its plug
    (`HumanoidMission.plugged_at`), off that station's commissioned frame
    as `charge_seat` puts it (`_seat`), or None."""
    name = self.mission.plugged_at()
    if name is None or name not in self.mission.stations:
      return None
    return _seat(self.mission.stations[name][0])

  def anchor_at_dock(self) -> None:
    """The station fixes its belief as it charges (#476), off the look it
    plugged in by (`_fix_at`): a look in the frame the fix left is no look.
    ⚠ A FIX THAT MOVED IT LAYS ITS NEXT SCANS WHERE THE STATION PUT IT, the
    map it dropped laid afresh round the seat (`ScanMatcher.anchored`, #681):
    plugged in and standing still it lays none on time alone, and its map
    would be one scan. NEVER THE LOST SEARCH'S FIX, which walks on at once:
    its window laid the legs' reckoning into the fresh map, and
    `station_spike.py --lost --far`'s docks ended 1.9-3.1 cm off at the
    median, 0.7 without."""
    if (self._station_seen is not None and self._station is not None
        and self._fix_at(self._station_seen, dock=True) is not None):
      self._station_seen = None           # ...as `_fix_at` did (#801)
      if self.mission.matcher is not None:
        self.mission.matcher.anchored()

  def fix_at_unplug(self, seen: RackPose, trace: list) -> RackPose:
    """With no LIDAR (#837), the look after the unplug's step back
    (`charge._step_back_routine`) puts the belief right by the station
    (`_fix_at`, `unplug`: the map kept by `keep_map` unless `fix_keeps` is
    `drop`, the heading set as known): plugged in, the creep
    moved the body while its legs counted nothing, and walked off from the
    old belief it laid a door's jamb a second time beside the first (SimNotes,
    "The unplug's step back with no LIDAR"). ⚠ Only within what a creep
    explains (`UNPLUG_FIX_MAX_*`): further, nothing moves (`far`). The
    station to aim the hand by: where the fix put it (`_station`, the same
    against the body as `seen`), else `seen` -- the belief within `FIX_TOL_*`
    or the look `far` -- with the fix's word in `trace`. Under the LIDAR
    `seen`, nothing moved: its matcher followed the creep."""
    if self.mission.sensors == "lidar":
      return seen
    *_, moved, turned = _fixed_to(self._station, self.pose, seen)
    if moved > UNPLUG_FIX_MAX_M or turned > UNPLUG_FIX_MAX_RAD:
      trace.append({"fix": "far"})
      return seen
    fixed = self._fix_at(seen, unplug=True)
    trace.append({"fix": "none" if fixed is None else "dropped" if fixed["dropped"] else "kept"})
    return seen if fixed is None else self._station

  def dock_hold_routine(self, seconds):
    return self.hold_routine(seconds)

  def redock_routine(self):
    """Its plug out while it charged: plugged in again from where it stands,
    its clock kept (`plugged_s`): the creep it counts goes on from its dock --
    a body moved meanwhile (a fall) steps back further than it crept, and its
    look places the station -- but with no LIDAR never unseen
    (`plugged_by`): no way in lies behind where it stood."""
    from pluggybot.humanoid import charge
    seen = self._station_seen or charge.look(self)
    if seen is None or self.charging():
      return
    self.mission.plugged_by, self.mission.plugged_facing = "redock", None
    yield from charge.plug_in_routine(self, seen, self._charge_trace)

  @property
  def plugged_s(self) -> float | None:
    """How long its plug has been in, s by its own clock since its dock put
    it in (#703's option 2), or None where it does not know: a save from
    before the clock, or a clock ahead of the world's. Read only while it is
    plugged in."""
    t, now = self.mission.plugged_t, float(self._d.time)
    return None if t is None or t > now else now - t

  def undock_routine(self):
    """Unplugged from its seat -- stepped back to it first where a charge
    crept it in (`charge.unplug_routine`, #703), and after a charge its own
    clock says was long enough to creep, first straight back and a look of
    its own (`charge.crept`, whatever its belief says) -- the plug left to
    its balancer at the cup, and turned away from the station: its walker
    barely backs up (4 cm in 3 s asked 0.25 m/s), so it walks off forward."""
    from pluggybot.humanoid import charge
    # ...its trace the unplug's alone, for a failed one's log
    self._charge_trace = []
    seen = self._station_seen or charge.look(self) or self._station
    # ...and how it faced the station as its dock put the plug in, for this
    # unplug alone: after a failed one the turn below may end short (#837)
    docked, self.mission.plugged_facing = self.mission.plugged_facing, None
    if self.charging():
      why = yield from charge.unplug_routine(self, seen, self._charge_trace,
                                             back=charge.crept(self.plugged_s), docked=docked)
      self._charge_trace.append({"undock": why})
    if not self.charging():
      # ...and the station its dock saw, once this unplug has the plug out
      # (#801): the next charge's dock sees it again before anything reads it
      self.mission.plugged_t, self._station_seen = None, None
    yield from self.step_routine(0.0, 0.0, math.pi)

  def charge_trace(self) -> str:
    return "; ".join(str(t) for t in self._charge_trace)

  def make_way(self, route, by) -> bool:
    return self.mission.make_way(route, by)

  making_way = property(lambda self: self.mission.making_way)
  way_refused = property(lambda self: self.mission.way_refused)
  asides = property(lambda self: self.mission.asides)
  last_aside = property(lambda self: self.mission.last_aside)

  def ask_off(self, x, y, asked, beyond=()) -> bool:
    return self.mission.ask_off(x, y, asked, beyond)

  def peer_on_the_goal(self, x, y):
    return self.mission.peer_on_the_goal(x, y)

  def plugged_on(self, x, y):
    return self.mission.plugged_on(x, y)

  def peer_by_seat(self, x, y):
    return self.mission.peer_by_seat(x, y)

  def watch_for_peers(self, points):
    return self.mission.watch_for_peers(points)

  peer_holds = property(lambda self: self.mission.peer_holds)

  @property
  def others(self):
    return self.mission.others

  @others.setter
  def others(self, where) -> None:
    self.mission.others = where

  @property
  def ask_way(self):
    return self.mission.ask_way

  @ask_way.setter
  def ask_way(self, ask) -> None:
    self.mission.ask_way = ask
