"""The humanoid on the map (issue #507, stage 4): the `Navigator` over a
humanoid -- the map, the planner, the LIDAR, the scan matcher and the drive
the quadruped walks by -- with what only this body says: where it believes
it is (its leg odometry and IMU, `humanoid.odometry`), how it walks a
velocity (its walking policy, `humanoid.walk`), its front stop, and what
its depth camera sees by its feet.

ITS MAP IS LAID FROM ITS LIDAR'S POINTS LAID FLAT (#581's stage 2,
`Lidar.band`): per bearing the nearest surface between a foot's clearance
and over its head, levelled through its IMU and set over the floor by its
model of itself -- the fences, the tables, the couch and the beds with the
walls -- and laid while it stands or walks in the posture its legs hold,
bowed too (`maps`). ⚠ Upside down 1.41 m up, the LIDAR's steepest ray meets
the floor 1.10 m out, so by its feet the D435's points under 1.35 m are a
layer of their own the planner plans round (`_fold_low`, the quadruped's
rule, `LOW_MAX_Z`).

Its legs are one of two policies': the WALKING one's while it moves, the
STANDING one's while it stands to reach (`humanoid.policy`, `humanoid.
reach`). The legs change hands only at a standstill, the arms home
(`to_walk_routine`, `to_stand_routine`), and back to the standing one only
once both soles read planted (#740).

A FALL is its get-up policy's (stage 5, `humanoid.getup`): once its senses
say it is falling -- tipped 35 deg off the posture its legs hold and off
upright both (a bow the standing policy was asked is no fall, #520, nor a
trunk on its way back from one, #724), or folded down under 0.40 m over its
soles -- every joint, arms too, goes to that policy until it
stands, and the legs come back to the standing policy (`legs` is "getup"
between).

A walker that SEES THE GROUND (`walk.SEEING_NPZ`) is shown the
D435's map at its grid (`humanoid.scan.HeadScan`): the scan then owns the
camera's frames, the low layer folds the scan's (one render, not two), and
the odometry keeps its height and finds its planted foot on the map
(`humanoid.odometry`).
"""

from collections import deque
import dataclasses
import math
from typing import Iterable

import mujoco
import numpy as np

from pluggybot import tick
from pluggybot.behavior.navigation import BACKOFF_TIME
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.arms import GRIP_S, SelfModel, kept_value, value_back
from pluggybot.humanoid.getup import GETUP_NPZ, FallWatch, GetupDriver, tipped
from pluggybot.humanoid.odometry import PlantedRun, StanceOdometry
from pluggybot.humanoid.places import HumanoidPlaces
from pluggybot.humanoid.policy import (HEIGHT_RANGE, HEIGHT_RATE, PITCH_RANGE, PITCH_RATE,
                                       StandDriver, StandPolicy)
from pluggybot.humanoid.reach import (AT_EASE, CARRY_LIFT_M, CARRY_LIFT_N, FAST_SHARE, NOT_OUT,
                                      Reach)
from pluggybot.humanoid.scan import HeadScan
from pluggybot.humanoid.senses import Noise
from pluggybot.humanoid.walk import WALK_NPZ, WalkDriver
from pluggybot.humanoid.way import HumanoidWay
from pluggybot.mapping import facehold, occupancy_grid, optimistic, placing, walls
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH
from pluggybot.mapping.occupancy_grid import GRAZE_M
from pluggybot.navigator import Navigator
from pluggybot.perception import depth, eye_frames, imu
from pluggybot.perception.depth import UNCULLED, DepthCamera, DepthFrame, DepthPicture
from pluggybot.perception.lidar import LIDAR_PERIOD, OVER_Z, Lidar, Scan
from pluggybot.perception.mount import site_mount
from pluggybot.perception.peers import (FOOT_Z, PLUGGED_KEEP_M, REANCHOR_M, RETEACH_JUMP_M, SPAN_CONTINUE_M,
                                       SPAN_STANDING_M, TRACK_KEEP_M, Z_HI, PeerTrack, alike, bodies, columns, cut,
                                       find, shape_for)
from pluggybot.robot import FIRST, RobotHandle

STILL = (0.0, 0.0, 0.0)

#: A velocity as the walking policy walks it (`command_for`): under these
#: it is no motion at all, m/s and rad/s; a forward speed under `V_MIN`
#: with a turn to make is a turn on the spot; and the fastest it trained
#: to track (`walk.LIN_X`, `LIN_Y`, `ANG_Z`).
MOTION_EPS = 1e-3
V_MIN, W_MIN = 0.2, 0.3
VX_RANGE, VY_MAX, W_MAX = (-0.8, 1.4), 0.4, 1.0
#: The standing policy's hand-back: the walking one is held still this
#: long first, s, its stride settled -- ⚠ AND ON, ITS SOLES NOT BOTH READ
#: PLANTED FOR `PLANTED_S` RUNNING (#740; `odometry.PlantedRun`), at most
#: `SETTLE_MORE_S` longer, a `step` then saying so (`to_stand_routine`):
#: after a sidestep the walker held still steps on in place, a foot still
#: lifting in the settle's last 0.3 s one time in fifteen (never after a
#: step ahead or back). ⚠ It reads no load: both soles down and still for
#: an instant between two steps in place pass (on the base's flights, 9
#: of the 56 settles with a late lift, each landed 0.10-0.28 s before).
SETTLE_S = 0.8
PLANTED_S, SETTLE_MORE_S = 0.1, 1.2
#: A posture back at the stand -- a withdraw's (`HumanoidBody.release_routine`)
#: and a walk's hand-over's -- is waited on this long at most, s: 4.0, twice
#: the 2.0 s the standing policy's posture takes to cross its whole range at
#: its rates, the time they stand still for a held trunk not counted
#: (`reach.TRUNK_HELD_S`). ⚠ Unbounded, a withdraw waited 2,191 s (#668;
#: SimNotes, "Making way, standing").
STAND_BACK_S = 2.0 * max((HEIGHT_RANGE[1] - HEIGHT_RANGE[0]) / HEIGHT_RATE,
                         (PITCH_RANGE[1] - PITCH_RANGE[0]) / PITCH_RATE)
#: A PROCEDURE'S TURN ON THE SPOT WHOSE HANGING HAND IS CAUGHT ENDS
#: (`verb_face_routine`; SimNotes, "A turn that is carried away"): a joint of
#: an arm this much further off its command than as the turn began, rad, for
#: `FACE_HELD_S` running -- `FACE_CAUGHT_RAD` at any distance, or
#: `FACE_LEANT_RAD` with the pelvis `FACE_CARRIED_M`, m, by the belief (less,
#: with no LIDAR, what corrections moved it), from
#: where it began. A table's leg caught by a hanging hand walked the body 33-49
#: cm (by the truth) into a bin, and it fell. Of 24 such turns 15 read 0.115-
#: 0.162 rad (a hand under the table's top, before the leg) and nine 0.088-
#: 0.139; 83 ordinary ones 0.078 at most, and 0.009 past 18 cm. ⚠ 0.05 rad at any
#: distance, or 18 cm with the arms not read, ended ordinary turns whose flights
#: then lost their pass. ⚠ Growth alone: a hand that comes free is no catch. ⚠
#: One line in radians is another push at each joint: 0.11 is about 35 N m at the
#: shoulder's pitch and roll, 7.3 at its yaw and the elbow, 1.7 and 1.2 at the
#: wrist (not measured on a load that slips). ⚠ The verb's alone: the loop's own
#: turns (a charge's, a place's) and a `step`'s run as they did.
FACE_CAUGHT_RAD, FACE_LEANT_RAD, FACE_HELD_S = 0.11, 0.05, 0.3
FACE_CARRIED_M = 0.18
#: A turn ended so is not begun again until the walks since have moved its stance
#: this far, m, straight, or turned it this far, rad, by its legs' own reckoning
#: from standing to standing, or an arm was sent joints this far off those it was
#: last sent, rad. ⚠ Each `face` measures from its own start: asked again at once
#: the turn went on, and 5 of 10 keys fell.
FACE_AGAIN_M, FACE_AGAIN_TURN_RAD, FACE_AGAIN_RAD = 0.05, 0.5, 0.01
#: ...and a walk its legs reckon went under this far, m, moved it nowhere (what
#: a step calls too short, `body.STEP_LEAST_M`). MEASURED on a bare floor, a hand
#: held: a step that takes no stride reads 0.5-0.7 cm out as it walks and most of
#: it back as it stands, and six to eight of 3 cm back, their walks alone added
#: up, freed the turn with the feet 1.8-3.1 cm from where it ended.
FACE_WALK_LEAST_M = 0.01
#: Its heading is held at a standstill (`imu.HeadingHold`, #593) once it has
#: rested this long since anything moved it (`_settled`), s. MEASURED
#: (`humanoid_drift_spike.py --still --hold-after S`), a humanoid stopped
#: turns on as it settles: on either policy 0.3-0.75 deg/s at once,
#: 0.03-0.08 at 20 s, under 0.001 from 45 s; after a turn on the spot 2,
#: 0.34 and 0.07 at 40 s. Held so, its scans unmatched, on the part's worst
#: offset, it was off by at most 3.6 deg from the rest's 8.6 s or 20 s (the
#: settle taken for stillness), 3.0 from 60 s (the offset's own first), and
#: 1.5-2.6 from 30 s; unheld, 9 in three minutes.
HOLD_AFTER_S = 30.0

#: What a camera robot's dock fix may do with its map
#: (`HumanoidMission.fix_keeps`): `drop` it, leave it as it `lies`, or keep
#: its `floor` and forget its walls (`keep_map`).
FIX_KEEPS = ("drop", "lies", "floor")
#: The floor a `floor` fix keeps, in log-odds, at most this sure, the map's
#: and the planner's layer's: kept at the clamp (-5) a wall the drifted
#: floor runs into (0.05-0.25 m) took ~7 hits to lay (`L_OCC` 0.85), the
#: layer's ~8 (-4, `LOW_HIT` to `LOW_OCC`); here 2 and 4, and still floor to
#: the planner (`FREE_THRESH` -0.5).
KEPT_FLOOR = -1.0

#: THE DEPTH CAMERA'S OBSTACLES: a point this high over the floor, and no
#: higher, is something the body walks into -- over a foot's clearance
#: (the walking policy is trained on flat ground), under the LIDAR's level
#: ring (1.41 m) less a margin. ...and a point under `FLOOR_Z` is floor.
#: ⚠ The layer takes a point only from `_wall_floor` up, `LOW_MIN_Z` at the
#: part's told figure: from 0.08 m alone, at the datasheet's error, bare
#: floor was laid as something 0.08-0.13 m high and shut a door. ⚠ Its cost
#: there, the camera reading long: a box 0.09 m high is laid 0.6-0.9 m off,
#: and a cup that high (8 cm across) at 0.5-0.8 m or not at all (1 of 8).
LOW_MIN_Z, LOW_MAX_Z, FLOOR_Z = 0.08, 1.35, 0.03
#: The quadruped's rules for the layer (#387), kept: points within this
#: of the trunk, three frames' evidence, never beside what the LIDAR maps.
LOW_RANGE_M, LOW_WALL_CELLS = 1.8, 3
LOW_HIT, LOW_MISS, LOW_CLAMP, LOW_OCC = 0.9, 0.4, 4.0, 2.5
LOW_BURN = OCC_THRESH + 2.0
#: WITH NO LIDAR ITS D435 MAPS (#837; `_fold_map`; SimNotes, "The switch"):
#: each level frame is a scan from its eye into the grid's own update, one
#: ray a bearing this wide, rad (5 cm across at 3 m, a cell), ending on its
#: nearest return from `LOW_MIN_Z` up (a wall from `FAR_FLOOR_M2`'s floor)
#: or, with none, on nothing past its farthest floor; out to the part's
#: `MAX_Z` (3.0 m along its axis: floor to about 2.8 m ahead, walls to 3.4).
#: A wall stays until a ray passes through its cell. ⚠ THE BLIND STRIP:
#: nearer than a bearing's first return (its lowest ray meets the floor
#: about 0.57 m ahead of the pelvis) cells are freed by rays passing over
#: them, never measured, as the LIDAR's near rule freed them
#: (`OccupancyGrid.update`'s `free_from`): nothing measures that floor until
#: it bows. ⚠ ANOTHER ROBOT IS NO WALL WHERE IT IS FOUND: the points that
#: have a body's shape near where that robot says it is leave the frame
#: (`_found_peers`, never the sim's word), so no ray ends on it, nor clears a
#: wall behind it; one farther off its word than the gate is laid in as walls.
MAP_BIN_RAD = math.radians(1.0)
#: THE MAP'S WALL FLOOR IN THE CAMERA'S OWN FIGURES (#837's B54; `wall_floor`;
#: SimNotes, "The D435 at its datasheet's error"): one hit lays a wall, and a
#: point's height error is its told noise along the AXIAL depth times the
#: ray's rise per metre of it, sigma = noise_k z_ax |p_z - e_z|. `LOW_MIN_Z`
#: is 5.9 of the part's sigmas at its farthest floor (`depth.MAX_Z` out, the
#: eye `walls.EYE_Z_M` up), this product, m^2; a noisier told figure keeps
#: that margin at every range, capped here so the part's floor is `LOW_MIN_Z`
#: for every point (a reading past `MAX_Z`, an eye bobbed up: uncapped, a
#: 3.09 m read under a long bias asked 0.0824 m; past the cap the margin is a
#: little under 5.9, 5.4 at a 3.27 m read). At the sheet's 0.01 floor points
#: read 0.08-0.12 m high 2.3-3.3 m out laid the walls that shut a door.
FAR_FLOOR_M2 = depth.MAX_Z * walls.EYE_Z_M
#: A WALL ITS D435 LAID IS LAW WHILE THE BELIEF THAT LAID IT IS GOOD, AND
#: EVIDENCE AFTER (#837; `_old_walls`, `optimistic.doubted_costs`): each wall
#: cell keeps the walk at which a frame last hit it -- the belief's path plus
#: `TURN_M` a radian turned, m -- and one last hit more than `FRESH_M` of walk
#: back is OLD, which a plan the walls shut off doubts once. MEASURED over
#: the 42 development traces at ec882a23 (SimNotes, "The switch"): the error
#: grows at the turns, 0.026 m a metre walked and 0.017 a radian turned, and
#: within 2 m of such walk 9 pairs of sightings in 10 lie under 0.15 m apart
#: -- what a 1.0 m door has to spare under the inflation's 0.35 m a side and
#: the lattice's three free cells. Counted by distance alone, a turn on the
#: spot left a wall it shifted fresh.
FRESH_M, TURN_M = 2.0, 0.7
#: ...and that walk is COUNTED A GRAIN AT A TIME, m (`_count_walk`): a move of
#: the belief once it is over this from where it was last counted, and then
#: whole. Summed frame by frame, a stand's tremble (1.75 mm a frame) walked
#: 0.53 m a minute: four minutes on a charger made every wall out of the
#: picture old. MEASURED off 18 recordings (SimNotes, "A stand is no walk"):
#: the tremble spans 4 mm in 10 s (90th 5.5), and 5 mm lets it pass (0.5-0.8 m a
#: charge of 25 min); at 1 cm a charge counts 0.28-0.42 m, its body truly
#: turning on the plug, and a walk 0.9 % less than frame by frame (1.8 % at 3).
WALK_GRAIN_M = 0.01
#: A WALL CELL OF ITS MAP WORTH NO MORE THAN ONE HIT (log-odds; a hit is
#: `occupancy_grid.L_OCC`, 0.85, a ray through it 0.4 off): `_lone_walls`, a
#: second plan's evidence. ⚠ What the evidence weighs, never how many hits: two
#: on floor not seen before are over this unless two rays cleared the cell too,
#: and a cell seen free first may have had three or four (from -2.0, three stand
#: at 0.55).
#: Measured (#837; SimNotes, "The door its own map shuts"): of 601 such lone
#: cells laid on a true wall 36 were still lone with the robot facing them
#: within 2 m, 10 within 1.5 m and 1 within 1 m.
LONE_MAX = 0.9
#: WHAT STANDS AT ITS KNEES, REMEMBERED (#717; `KneeMemory`, what a step
#: keeps off low down, `HumanoidBody._Room`): its depth camera's points from
#: `LOW_MIN_Z` up to this, m -- a counter's face, a chair; never a table's
#: top on legs (0.71-0.75 m), whose edge the table's lay stands its pelvis
#: 0.17 m from -- kept this long, s, and within this, m. ⚠ REMEMBERED, PLACED
#: AS ITS BELIEF PLACES THEM: the camera's picture ends 69 deg below level,
#: 1.26 m up, so it loses a counter's face below 0.6 m from 0.33 m out (its
#: pelvis's) and the top's edge from 0.21-0.25 m -- nearer than a thigh
#: pressed on it (0.15-0.17 m), so what it saw is all it has. ⚠ NEVER BY ITS
#: LEGS ALONE: carried so from 1.5 m out, the storeroom counter's face read
#: 5-21 cm nearer than it stood at the tour's work spots (a step's legs count
#: a fifth short, and pressed, three times over), and the keep-off stopped 12
#: of 50 references short; its matched belief tracks a step to the truth.
KNEE_Z, KNEE_S, KNEE_M = 0.6, 60.0, 1.5
#: ...and forgotten where the belief jumps past this, m or rad (a relocation,
#: a station's fix): what it saw is placed where it no longer is.
KNEE_JUMP_M, KNEE_JUMP_RAD = 0.10, math.radians(3.0)
#: ...and what a frame sees afresh replaces what was kept there: past this
#: from the pelvis, m, the camera's picture holds the knees' whole height
#: (0.08 m over the floor from 0.45 m ahead of the camera, 7.5 cm ahead of
#: the pelvis), within this either side of where the camera faces, rad.
KNEE_FULL_M, KNEE_VIEW_RAD = 0.55, math.radians(35.0)
#: ...where the frame saw past it, m, along its bearing (`KNEE_BINS` round).
KNEE_PAST_M, KNEE_BINS = 0.05, 180
#: WHAT STANDS WHERE ITS ARMS SWING, REMEMBERED (#747; `ArmsMemory`, what a
#: procedure's reach judges its posture's swing against, `Reach._swing`): its
#: depth camera's points from `LOW_MIN_Z` up to this, m, in voxels this wide,
#: m, kept as its knees' are (`KNEE_S`, `KNEE_M`, `KNEE_FULL_M`, a jump). ⚠
#: WALKED IN, IT HOLDS A COUNTER'S FACE TO A CENTIMETRE; PLACED UP CLOSE, NONE
#: OF IT: from 0.2-0.3 m off the face the picture holds the top alone, and a
#: frame walking in from 0.65 m saw the face on its plane over its whole
#: height, 4-7 mm nearer than it stood.
ARMS_TOP_Z, ARMS_VOX_M = 1.35, 0.02
#: ...a column's top is what lies within this of its highest voxel, m: a
#: counter's top seen 0.5-1 m off reads a voxel or two deep, and read as a
#: face it was met by every hand that came over it.
ARMS_TOP_M = 0.03
#: WITH NO LIDAR, WHAT ITS D435 SAW FROM THIS HIGH UP, m OVER THE FLOOR, IS
#: TAKEN TO GO ON UP TO ITS HEAD (#837; `_camera_over`, what a step keeps its
#: head off and a look's bow is judged against; SimNotes, "The switch"): 1.26 m
#: up and looking down, it never sees a shelf's top board (1.34-1.36 m, all
#: four shelves'), and the highest it sees there, 0.94-0.96 m, is under
#: `OVER_Z`: with nothing kept off it, the head bowed into the top board and
#: the robot fell, 12 of 12 starts 0.35-0.50 m off a shelf (none with this).
#: ⚠ BETWEEN TWO HEIGHTS OF THE HOUSE: over what a head goes over -- its
#: fences, counters and chairs (0.90 m), a station's plug and boss (0.912 and
#: 0.92, read 7 mm high by a camera 2 % short), a plate's rim in a carrying hand
#: (0.84) -- and under those boards (`tests/test_step_look.py` holds both).
OVER_SEEN_Z = 0.93
#: A step's look reads its way in cells this wide, m, each seen where a ray
#: met or passed its column within this, m, and three sigmas of the noise
#: (`seen_columns`; `body.STEP_SEEN_HALF_M` has the rule).
STEP_SEEN_CELL_M, STEP_SEEN_TOL_M = 0.025, 0.05
#: WITH NO LIDAR A STEP PAST WHAT ITS LOOK SEES GOES OVER FLOOR ITS D435 SAW
#: (#837; `FloorMemory`, `body.seen_before`): a cell's newest level frame
#: counts this long, s, where its ray met or passed the cell's column at any
#: height -- a cell it met before, only at the knees' height or under and
#: from within `KNEE_M` (`KNEE_Z`: from up close the D435 sees a counter's top alone, and its face
#: met walking in stays met; asked so of every cell, standing it saw none
#: within 0.34 m and refused every sidestep) -- and as long where it met a
#: point a step keeps off only at its knees (`LOW_MIN_Z` to `KNEE_Z`), its
#: walk kept `body.STEP_LOW_M` off that point (`body._Room`); ⚠ ONLY WHILE
#: IT KNOWS THE CELL LOW (`FloorMemory.low`: a frame met it there whose ray
#: at its head's height, `OVER_Z`, went on past it, `_seen_past`, and nothing
#: at that height and up within `STEP_SEEN_TOL_M`; counted from that frame,
#: log entry 339's RD9), or one within `STEP_SEEN_TOL_M` of it, nothing that
#: high met near its own (`_by_a_low_one`), ELSE `KNEE_S`, as the arms' memory
#: holds what stands there: a wall's face is kept `body.STEP_WALL_M` off while
#: that holds it, and kept 0.20 m off past it a wall was neared 10 cm closer;
#: the D435 sees that height only 0.19-1.1 m ahead, so a wall seen from further
#: is met only at its knees (#837's reviews). MEASURED on the hand jobs'
#: tours: a sidestep needs floor
#: seen 30-300 s before, walking in; at 120 s 15 of 47 stayed refused; the
#: clear's steps toward its bin came 179-256 s after the one look at it,
#: refused all 28 while a met word counted `KNEE_S`; and its last carry back
#: to the tray came 301-319 s after its floor was last seen, refused at 300 s
#: in five home flights (log entry 328). ⚠ THAT LONG IT STEPS
#: UNLOOKED ONTO FLOOR IT SAW FREE, AND STOPS SHORT OF WHERE IT MET A THING:
#: what the world sets down or takes away there meanwhile is not sensed (a
#: grip lost forgets it, `Body.lost_grip`; the other robot is kept off by its
#: disc).
FLOOR_FREE_S = 420.0
#: ...and a cell is kept while its pelvis stays within this of it, m, met
#: as free: ⚠ A MET WORD DROPPED SOONER LET A COUNTER'S FACE, seen again from
#: over its top on the way back, be written free floor. MEASURED on the hand
#: jobs' tours: working along a counter it stands 1.48-1.51 m from the floor
#: at the far end it saw free walking in, and kept to `KNEE_M` that floor was
#: gone in 17 of 21 refused sidesteps; to this 13 went, to 3 m none more. ⚠
#: IT TRUSTS FLOOR AFTER WALKING THIS FAR OFF AND BACK: those cells lay
#: 2.5-7.4 cm from where its belief then put them (the cells kept within
#: `KNEE_M` up to 7.4). A frame writes out to this too: written to `KNEE_M`
#: alone, the shelf's carry asked floor its D435 saw only 1.50-1.55 m off.
FLOOR_KEEP_M = 2.0
#: ...but past `KNEE_M` a frame writes a cell free only where a ray met or
#: passed its column at this many of its lowest heights in view: asked at
#: every height, the columns hidden behind the shop's shelf took a fold from
#: 6.6 to 11.6 ms on `shelf checkout 1` (log entry 327). And there no free
#: word goes over a met one, and a point at the knees is met only from
#: `wall_floor` up (log entry 329), a cell holding one under it losing a free
#: word it held (log entry 334): a pixel there is 2.8-3.7 cm wide at the
#: thing, so a 3 cm leg falls between two, and at the datasheet's noise a
#: floor point's height there errs by 3 cm (sigma), 0.08 m under three.
#: Nor is a cell met there known low but as a nearer frame left it: the
#: D435 framed `OVER_Z` out to 1.85 m in `shelf checkout 1`'s frames, and
#: 602 cells were made known low from past `KNEE_M` in 41 of its 253 folds.
FLOOR_RING_LOW = 3

#: HOW FAR ITS CAMERA READS LONG OR SHORT, OFF ITS OWN FLOOR (#837;
#: `FloorShare`; SimNotes, "The floor read as a thing in the way"): at the
#: sheet's 2 % short the bare floor reads 2.5 cm high and, with the noise,
#: crosses `LOW_MIN_Z`, and steps were refused for it. A level frame's
#: points within this of the floor, m (`LOW_MIN_Z` and a margin: closer, the
#: floor that reads high is left out of its own measure)...
SHARE_BAND_M = 0.10
#: ...and within this of the pelvis, m (further, the square law and the
#: tilt's error outgrow the share), at least this many (fewer are a mat's
#: or a board's: bowed at a counter hardly any floor is in view).
SHARE_REACH_M, SHARE_MIN_POINTS = 2.0, 400
#: A running mean over this many frames (walking, one frame's is up to 1.2 %
#: off either way), used from this one on (one frame's alone is that far off)...
SHARE_FRAMES, SHARE_FROM = 25, 5
#: ...and each frame's held within this as it enters the mean: the sheet's 2 % and 1 % for the legs and the tilt
#: (past it something else is wrong, and a real low thing would go with it).
SHARE_MAX = 0.03


def seen_columns(pic: DepthPicture, q: np.ndarray, top: float | None = None,
                 lowest: int | None = None) -> np.ndarray:
  """Which floor cells `q` (n x 2, `pic`'s level frame, m) a ray of `pic`
  met or passed at some height, `STEP_SEEN_CELL_M` apart from `LOW_MIN_Z`
  up to its camera -- or to `top`, m; of those in view only the `lowest`
  where given -- within `STEP_SEEN_TOL_M` and three sigmas: the step's
  reading (`body.unseen_along`). A pixel with no reading says nothing.
  ⚠ A FRAME'S FOLD ASKS ~20,600 COLUMNS (`FloorMemory.fold`; every height
  of every column in front asked at once cost it 90-180 ms): only a column
  whose bearing lies between its picture's corners' is framed, only its
  heights inside what the camera sees are asked (each face of its view a
  plane through the eye, a pixel wide of the picture's edge), the lowest
  first, then the next two, then the rest, a column met dropping out."""
  n = len(q)
  out = np.zeros(n, dtype=bool)
  if not n:
    return out
  zs = np.arange(LOW_MIN_Z, (float(pic.eye[2]) if top is None else top) + 1e-9, STEP_SEEN_CELL_M)
  rows, cols = pic.z.shape
  f = pic.focal
  left = _within_bearing(pic, q)
  # ...a column's point at height z lies at its foot's place in the camera's
  # frame and z along the turn's third row
  foot = (np.column_stack([q[left, 0], q[left, 1], np.zeros(len(left))]) - pic.eye) @ pic.turn
  up = pic.turn[2]
  # ...the heights inside each face: h = p + z q >= 0 (in front; then the
  # picture's four edges)
  lo, hi = np.full(len(left), zs[0]), np.full(len(left), zs[-1])
  faces = [(-foot[:, 2] - 1e-6, -up[2])]
  for half, j, sign in ((rows / 2 + 1.0, 1, 1.0), (rows / 2 + 1.0, 1, -1.0),
                        (cols / 2 + 1.0, 0, 1.0), (cols / 2 + 1.0, 0, -1.0)):
    faces.append((-half * foot[:, 2] + sign * f * foot[:, j], -half * up[2] + sign * f * up[j]))
  for hp, hq in faces:
    if hq > 0.0:
      lo = np.maximum(lo, -hp / hq)
    elif hq < 0.0:
      hi = np.minimum(hi, -hp / hq)
    else:
      hi = np.where(hp < 0.0, -np.inf, hi)
  ilo = np.maximum(np.floor((lo - zs[0]) / STEP_SEEN_CELL_M), 0.0)
  ihi = np.minimum(np.ceil((hi - zs[0]) / STEP_SEEN_CELL_M), len(zs) - 1.0)
  framed = np.flatnonzero((lo <= hi) & (ilo <= ihi))
  left, foot = left[framed], foot[framed]
  ilo, ihi = ilo[framed].astype(np.int64), ihi[framed].astype(np.int64)
  # ...a pixel past the picture's edge reads nothing
  framed = np.full((rows + 2, cols + 2), np.nan)
  framed[1:-1, 1:-1] = pic.z
  framed = framed.ravel()
  # ...the lowest height; the next two; the rest
  first = np.arange(len(zs))[:lowest]
  for ask in (first[:1], first[1:3], first[3:]):
    if not len(left) or not len(ask):
      break
    i = ilo[:, None] + ask
    z = zs[np.minimum(i, len(zs) - 1)]
    axial = -(foot[:, 2:3] + z * up[2])
    with np.errstate(divide="ignore", invalid="ignore"):
      r = np.clip(np.rint(-f * (foot[:, 1:2] + z * up[1]) / axial + rows / 2 - 0.5), -1, rows)
      c = np.clip(np.rint(f * (foot[:, 0:1] + z * up[0]) / axial + cols / 2 - 0.5), -1, cols)
      at = np.where((i <= ihi[:, None]) & (axial > 1e-6), (r + 1) * (cols + 2) + c + 1, 0)
      met = (framed[at.astype(np.int64)]
             >= axial - STEP_SEEN_TOL_M - 3.0 * pic.noise_k * axial * axial).any(axis=1)
    out[left[met]] = True
    on = ~met & (ilo + ask[-1] < ihi)
    left, foot, ilo, ihi = left[on], foot[on], ilo[on], ihi[on]
  return out


def _within_bearing(pic: DepthPicture, q: np.ndarray) -> np.ndarray:
  """The indices of floor cells `q` (`pic`'s level frame) whose bearing from
  its eye lies between those of its picture's four corners (a pixel wide),
  each corner's ray a vertical plane's edge: no point of a column outside
  falls inside the picture -- every one where its corners span 150 degrees
  (a picture holding the straight-down or straight-up way spans more than
  180: its corners lie all round it)."""
  rows, cols = pic.z.shape
  f, t = pic.focal, pic.turn
  every = np.arange(len(q))
  bear = []
  for r in (-1.5, rows + 0.5):
    for c in (-1.5, cols + 0.5):
      u, v = (c - cols / 2 + 0.5) / f, -(r - rows / 2 + 0.5) / f
      wx, wy = t[0, 0] * u + t[0, 1] * v - t[0, 2], t[1, 0] * u + t[1, 1] * v - t[1, 2]
      if math.hypot(wx, wy) < 1e-6:
        return every
      bear.append(math.atan2(wy, wx))
  ahead = math.atan2(sum(math.sin(b) for b in bear), sum(math.cos(b) for b in bear))
  off = [(b - ahead + math.pi) % (2 * math.pi) - math.pi for b in bear]
  lo, hi = min(off) - math.radians(1.0), max(off) + math.radians(1.0)
  if hi - lo >= math.radians(150.0):
    return every
  wx, wy = q[:, 0] - pic.eye[0], q[:, 1] - pic.eye[1]
  ul, uh = ahead + lo, ahead + hi
  return np.flatnonzero((math.cos(ul) * wy - math.sin(ul) * wx >= 0.0)
                        & (wx * math.sin(uh) - wy * math.cos(uh) >= 0.0))


def _bins(a: np.ndarray) -> np.ndarray:
  return np.floor((np.asarray(a) + math.pi) / (2 * math.pi / KNEE_BINS)).astype(np.int64) % KNEE_BINS
#: THE SELF-FILTER (#682; Ben, 2026-11-12): a LIDAR return within this of a
#: grip whose gripper says it holds something, m -- placed off the robot's
#: model of itself, as its band is -- is the robot's own (`_held_drop`): seen,
#: 7 of 10 poses holding the table's plate or cup never arrived walked to a
#: goal 4 m off, the front stop backing it off its own plate. Never by the
#: simulator's geoms: the robot knows its own hand and its grip's word, never
#: what is in it. ⚠ SIZED BETWEEN TWO MEASURES (#762, `test_self_filter.py`;
#: SimNotes, "The self-filter sized by what a job carries"): over what a
#: carried candle's own returns need at one sigma of the range noise, 0.154
#: (at 0.12 they fired the front stop on a fifth of the scans carried, and its
#: walks crawled), and narrow enough for the front stop to see the pass's edge
#: beside a carried fork or plate as its walk begins (at 0.25 it saw it on a
#: third as many scans, and the walk turned into it).
HELD_DROP_M = 0.16
#: ...and its depth camera's for its knees' and arms' memories, m, #682's: a
#: cup or a candle whole, its noise a few mm; a plate's rim and a fork's head
#: stay in what a reach's swing, its trunk and a step's knee room are judged
#: against (#762: at 0.20 the pass laid no better).
HELD_DEPTH_M = 0.12
#: ...and for the planner's low layer, m (#805): every piece a job carries
#: whole, to the cm -- a plate's far rim, 0.198 with the grip's 3 cm and the
#: noise. ⚠ AT `HELD_DEPTH_M` THE RIM AND A FORK'S HEAD WERE LAID AS WALLS
#: wherever the robot stood and turned with them, and stayed until a frame saw
#: floor there: beside a table they shut the planner's 0.5 m escape and the
#: walk out gave up "no route" (#758's reference; flown at 0.20 and at 0.25,
#: its two flights the same to the bit). ⚠ ANY GRIP THAT READS HELD, a handle
#: held fast too: until its lift the robot cannot tell a piece from a handle.
HELD_LOW_M = 0.20
#: A carry's first lift (`reach.CARRY_LIFT_M`) is waited on this long at most,
#: s, then ended where the hand is, come
#: away only where it rose its distance (`_came_away`): 2 cm at the hand's
#: 0.06 m/s is a third of a second, and a hold that gives slowly would hold
#: every walk for good (#668's class).
CARRY_LIFT_S = 3.0
#: A depth frame this often, s -- the ground's map's too (`humanoid.scan`):
#: at the part's 10 Hz, its ray-cast frames slowed one robot's real time
#: from 2.7x to 1.8x, and at 1 m/s two frames 0.2 m apart still overlap.
DEPTH_PERIOD = 0.2
#: The judge's casts kept for an instrument to read (`HumanoidMission.
#: judge_log`): an hour of them at the LIDAR's 10 Hz.
JUDGE_KEPT = 36_000
#: ...and the placing window's entries (`HumanoidMission.placing_log`), one a
#: fit, a second at the most: the last hour's of a stand with one open.
PLACING_LOG_MOST = 3_600
#: The building's four ways as a record names them (`facehold.KnownWalls`), and
#: the payments kept for a row (`HumanoidMission.walls_paid`): six an hour.
WAYS, PAID_MOST = ("+x", "+y", "-x", "-y"), 100
#: A turn the walls make of the belief's heading this large or larger is a
#: belief event (#837, cameras only): every frame's would be five rows a
#: second, and the gyro's offset alone turns it a degree in 20-60 s.
WALLS_TOLD_RAD = math.radians(1.0)
#: What its gyro ran on by, taken back by a look as it stands
#: (`HumanoidMission._ran_on`), is no correction up to this at once, rad: past
#: it, 5 s and more with no wall in view, what its near memories laid
#: meanwhile may lie too far round to be kept. ⚠ And a turn taken back moves
#: the command of a hand on its way in ONE TICK (`humanoid.body._Move.carry`):
#: 4.1 mm at this, 8.2 at a degree, 0.6 its ramp's own.
RAN_ON_MAX_RAD = math.radians(0.5)
#: What a flight's row says of it (`HumanoidMission.taken_back`), at first.
NOTHING_TAKEN = {"turns": 0, "rad": 0.0, "mostRad": 0.0, "corrected": 0}


#: What each policy's driver carries between its policy steps, beside its
#: step count (`HumanoidMission.kept_state`).
_DRIVER = {"stand": ("last_action", "goal", "posture", "target"),
           "walk": ("last_action", "twist", "target"),
           "getup": ("last_action", "target", "_still")}


#: A HAND'S WAY KEEPS OFF ANOTHER ROBOT THIS ROBOT'S LIDAR SEES (#678;
#: `keep_out`, `reach.OTHER_BODY_M`; SimNotes, "The arms keep off the other
#: robot"): one within this of the stance's middle, m -- past 1.24 m no part
#: of an arm comes within the body's 0.33 m of it in any posture a reach or
#: a carry takes (its farthest point 0.91 m out, on the drawing), so one
#: further off is never judged...
ARMS_NEAR_M = 1.5
#: ...and a walk's hand-over with an arm out whose every way home would meet
#: its body waits for it to leave, this long at most, s, looking again this
#: often (`to_walk_routine`), and then brings the arm home the way that comes
#: least near it -- at a counter, today's: the loop's own walks, a charge's
#: among them, are never refused (Ben, 2026-11-12), where the walk verbs
#: refuse (`Body.arm_kept`). A minute: a robot walking by is gone in seconds,
#: and one standing still is asked by its mind every 10-90 s.
ARM_WAIT_S = 60.0
ARM_LOOK_S = 1.0
#: ...and the latest this many waits kept for the instruments (`arm_waits`).
ARM_WAITS_KEPT = 100


def walk_between(a, b) -> float:
  """The walk from pose `a` to pose `b` as a wall's age counts it (`FRESH_M`):
  the straight line, and `TURN_M` a radian turned."""
  return math.hypot(b[0] - a[0], b[1] - a[1]) + TURN_M * abs(math.remainder(b[2] - a[2], math.tau))


def command_for(vx: float, vy: float, w: float) -> tuple[float, float, float]:
  """A velocity as the walking policy walks it: out of its dead band and
  inside what it trained on (the quadruped's rule, kept: a creep with a
  turn to make is a pivot)."""
  if abs(vx) < MOTION_EPS and abs(vy) < MOTION_EPS and abs(w) < MOTION_EPS:
    return STILL
  if MOTION_EPS <= abs(vx) < V_MIN and abs(w) >= W_MIN:
    vx = 0.0
  if abs(vx) >= MOTION_EPS:
    vx = math.copysign(max(abs(vx), V_MIN), vx)
  elif abs(w) >= MOTION_EPS and abs(vy) < MOTION_EPS:
    w = math.copysign(max(abs(w), W_MIN), w)
  return (min(max(vx, VX_RANGE[0]), VX_RANGE[1]), min(max(vy, -VY_MAX), VY_MAX),
          min(max(w, -W_MAX), W_MAX))


class HumanoidStepper:
  """Steps one humanoid's physics (`tick.py`'s stepper): its legs' policy,
  its arms and its senses before the world steps; its reckoning and its
  hooks after."""

  STILL = STILL

  def __init__(self, mission: "HumanoidMission") -> None:
    self.mission = mission

  @property
  def model(self):
    return self.mission.model

  @property
  def data(self):
    return self.mission.data

  def apply(self, command) -> None:
    self.mission._before_step(command)

  def after_step(self) -> None:
    self.mission._after_physics()

  def step(self, command) -> None:
    self.apply(command)
    mujoco.mj_step(self.model, self.data)
    self.after_step()

  def held(self, steps: int) -> None:
    """Held standing through another robot's blocking run (`tick._Loop.run`,
    #690): a walk counts none of it (`Navigator.held_s`) -- but where an arm
    waits for its way, whose wait counts all its own time there."""
    if not self.mission.arm_waiting:
      self.mission.held_s += steps * self.model.opt.timestep

  def run(self, routine, name: str = ""):
    return tick.run(self, routine, name)


def _held_out(points: np.ndarray, drop) -> np.ndarray:
  """A levelled frame's points less those within a held grip's reach
  (`HumanoidMission._held_drop`: centres and a radius; None for none)."""
  if drop is None or not len(points):
    return points
  c, r = drop
  d2 = ((points[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
  return points[~(d2 <= r * r).any(axis=1)]


def wall_floor(points: np.ndarray, eye: np.ndarray, axis: np.ndarray, noise_k: float) -> np.ndarray:
  """How high each levelled point must read to be a wall of the camera's
  map, m (`FAR_FLOOR_M2`): `LOW_MIN_Z`, raised by the told `noise_k` where
  the point's height error, z_ax |p_z - e_z| (its axial depth along `axis`
  from `eye`, both in its level frame), outgrows the part's margin --
  exactly `LOW_MIN_Z` at the part's figure and under."""
  rel = points - eye
  zd = np.abs(rel @ axis) * np.abs(rel[:, 2])
  return LOW_MIN_Z * np.maximum(1.0, (noise_k / depth.NOISE_K) * np.minimum(1.0, zd / FAR_FLOOR_M2))


class FloorShare:
  """THE SHARE BY WHICH ITS D435 READS LONG OR SHORT, READ OFF ITS OWN FLOOR,
  and its points as the memories of things in its way read them (#837;
  `SHARE_BAND_M`): built with no LIDAR, a camera told noisier than the part.
  Each level frame's floor points' median height over the camera's eye's
  height is that frame's share; `share` their running mean over `n` of
  them. ⚠ GIVEN ITS PARTS' WORDS ALONE: the depth picture's points (the
  D435), the eye's height (the leg and waist drivers' joint replies, the
  trunk IMU's tilt: `HumanoidMission._eye_axis`) and the noise its sheet
  told it -- never the unit's own error, which no robot knows."""

  def __init__(self) -> None:
    self.forget()

  def forget(self) -> None:
    """A new robot's: another camera."""
    self.share, self.n = 0.0, 0
    #: for a flight's row: the frames read with a share out of them, and the
    #: points at its knees' height that were then the floor's
    self.used, self.taken = 0, 0

  @property
  def out(self) -> float:
    """The share it takes out now."""
    return 0.0 if self.n < SHARE_FROM else self.share

  def learn(self, points: np.ndarray, eye_z: float) -> None:
    """A level frame's points (z over the floor), its eye `eye_z` up."""
    if not len(points):
      return
    z = points[(np.abs(points[:, 2]) < SHARE_BAND_M)
               & (np.hypot(points[:, 0], points[:, 1]) <= SHARE_REACH_M), 2]
    if len(z) < SHARE_MIN_POINTS:
      return
    self.n += 1
    one = min(SHARE_MAX, max(-SHARE_MAX, -float(np.median(z)) / eye_z))
    self.share += (one - self.share) / min(self.n, SHARE_FRAMES)

  def read(self, points: np.ndarray, eye: np.ndarray, axis: np.ndarray,
           noise_k: float) -> tuple[np.ndarray, np.ndarray]:
    """`points` with the share out, about the eye, and which of them are IN
    DOUBT: at the knees' height, and `wall_floor` calls them no thing. ⚠ One
    in doubt makes no mark and takes none away: what a memory met there from
    nearer stands till its own clock ends it (seen again from further, a
    thing 10 cm high was forgotten)."""
    k = self.out
    self.used += bool(k)
    if not len(points):
      return points, np.zeros(0, dtype=bool)
    q = eye + (points - eye) / (1.0 + k)
    doubt = ((q[:, 2] >= LOW_MIN_Z) & (q[:, 2] <= KNEE_Z)
             & (q[:, 2] < wall_floor(q, eye, axis, noise_k)))
    self.taken += int(((points[:, 2] >= LOW_MIN_Z) & (points[:, 2] <= KNEE_Z)
                       & (doubt | (q[:, 2] < LOW_MIN_Z))
                       & (np.hypot(points[:, 0], points[:, 1]) <= KNEE_M)).sum())
    return q, doubt

  def mark(self) -> dict:
    """A flight's row's (`floorShare`)."""
    return {"share": round(self.share, 5), "frames": self.n, "used": self.used, "points": self.taken}

  def kept_state(self) -> dict:
    return {"share": self.share, "n": self.n, "used": self.used, "taken": self.taken}

  def restore_kept(self, state: dict | None) -> None:
    """As it was kept: `learn` holds each frame within `SHARE_MAX`, so no save
    of this rule holds a share past it, and none is held again here."""
    self.forget()
    if state is not None:
      self.share, self.n = float(state["share"]), int(state["n"])
      self.used, self.taken = int(state["used"]), int(state["taken"])


def kept_plugged_by(state: dict) -> str | None:
  """What put its plug in (`HumanoidMission.plugged_by`) as a save kept it:
  None, no dock nor redock, restored as None; a save from before the field
  reads the dock (#837's F3)."""
  by = state.get("pluggedBy", "dock")
  return by if by in (None, "redock") else "dock"


class KneeMemory:
  """What its depth camera has seen at its knees' height (`KNEE_Z`) in the
  last `KNEE_S`, within `KNEE_M`: points on the floor plan, one a 2 cm
  cell, placed in its believed world (its matched belief: the legs' count
  corrected by its scans), what a frame sees afresh replacing what was kept
  there (`KNEE_FULL_M`), and forgotten where the belief jumps
  (`KNEE_JUMP_M`) or no leg counts how the body moved (a get-up, a warp)."""

  def __init__(self) -> None:
    self.pts = np.zeros((0, 2))
    self.t = np.zeros(0)
    #: its odometry's corrections as last read, moved since by the place hold's
    #: own (`HumanoidMission._no_jump`): a jump since is a forget
    self.seen: np.ndarray | None = None

  def forget(self) -> None:
    self.pts, self.t = np.zeros((0, 2)), np.zeros(0)

  def _jumped(self, corrected) -> None:
    c = np.array(corrected, dtype=float)
    if self.seen is not None:
      d = c - self.seen
      if math.hypot(d[0], d[1]) > KNEE_JUMP_M or abs(d[2]) > KNEE_JUMP_RAD:
        self.forget()
    self.seen = c

  def _from(self, pose) -> np.ndarray:
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = self.pts[:, 0] - x, self.pts[:, 1] - y
    return np.stack([c * dx + s * dy, c * dy - s * dx], axis=1)

  def _in_cells(self, q: np.ndarray, pose) -> np.ndarray:
    """Which of its points lie in the place of one of a frame's points `q`
    (`_cells_round`)."""
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    at = np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], axis=1)
    return np.isin(_cell_keys(self.pts[:, :2]), _cells_round(at))

  def fold(self, points: np.ndarray, t: float, pose, corrected, facing: float = 0.0,
           doubt: np.ndarray | None = None) -> None:
    """A levelled frame's points (from the pelvis along its heading, z over
    the floor; what a hand holds already out) at time `t`, its camera turned
    `facing` rad off the heading: those at its knees' height within reach
    kept, in the believed world -- in place of what was kept where the frame
    saw past it afresh (a point the frame saw beyond, along its bearing:
    behind another robot, what a hand holds or its own body, never); what is
    older or further gone. One in `doubt` (`FloorShare.read`) is not kept,
    and what was kept in its place (`_cells_round`) is not replaced."""
    self._jumped(corrected)
    p = points
    keep = ((p[:, 2] >= LOW_MIN_Z) & (p[:, 2] <= KNEE_Z)
            & (np.hypot(p[:, 0], p[:, 1]) <= KNEE_M)) if len(p) else np.zeros(0, dtype=bool)
    if doubt is not None:
      keep &= ~doubt
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    q = p[keep]
    new = np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], axis=1)
    rel = self._from(pose)
    r = np.hypot(rel[:, 0], rel[:, 1])
    bearing = np.arctan2(rel[:, 1], rel[:, 0])
    off = np.abs(np.remainder(bearing - facing + math.pi, 2 * math.pi) - math.pi)
    afresh = (r >= KNEE_FULL_M) & (off <= KNEE_VIEW_RAD)
    if afresh.any():
      # ...seen past: the frame's furthest point (any height) along its bearing
      # lies beyond it
      far = np.full(KNEE_BINS, -np.inf)
      if len(p):
        np.maximum.at(far, _bins(np.arctan2(p[:, 1], p[:, 0])), np.hypot(p[:, 0], p[:, 1]))
      afresh &= far[_bins(bearing)] > r + KNEE_PAST_M
      if doubt is not None and doubt.any():
        afresh &= ~self._in_cells(p[doubt], pose)
    old = (t - self.t <= KNEE_S) & (r <= KNEE_M) & ~afresh
    pts = np.concatenate((new, self.pts[old]))
    ts = np.concatenate((np.full(len(new), float(t)), self.t[old]))
    if not len(pts):
      self.pts, self.t = pts.reshape(0, 2), ts
      return
    # ...one a cell, the newest sight of it
    cells = np.round(pts / 0.02).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    self.pts, self.t = cells[first] * 0.02, ts[first]

  def near(self, pose, corrected) -> np.ndarray:
    """The points from its pelvis along its heading, where its belief has
    it now."""
    self._jumped(corrected)
    return self._from(pose) if len(self.pts) else self.pts

  def kept_state(self) -> tuple[dict, dict]:
    return ({"seen": None if self.seen is None else [float(v) for v in self.seen]},
            {"kneePts": self.pts, "kneeT": self.t})

  def restore_kept(self, state: dict | None, arrays: dict) -> None:
    if state is None or "kneePts" not in arrays:
      self.forget()
      self.seen = None
      return
    self.pts = np.asarray(arrays["kneePts"], dtype=float).reshape(-1, 2)
    self.t = np.asarray(arrays["kneeT"], dtype=float)
    self.seen = None if state["seen"] is None else np.array(state["seen"], dtype=float)


class ArmsMemory(KneeMemory):
  """What its depth camera has seen where its arms swing (`ARMS_TOP_Z`), kept
  as its knees' are (`KneeMemory`) but in three dimensions: voxels
  `ARMS_VOX_M` wide, placed in its believed world, the newest sight of each
  kept, what a frame sees afresh past `KNEE_FULL_M` replacing what was kept
  there, forgotten where the belief jumps or no leg counts how the body
  moved. Read by a procedure's reach alone (`HumanoidMission.arms_seen`)."""

  def __init__(self) -> None:
    super().__init__()
    self.pts = np.zeros((0, 3))

  def forget(self) -> None:
    self.pts, self.t = np.zeros((0, 3)), np.zeros(0)

  def _in_cells(self, q: np.ndarray, pose) -> np.ndarray:
    # ...one further off says nothing of how high they stand here
    q = q[np.hypot(q[:, 0], q[:, 1]) <= KNEE_M]
    if not len(q):
      return np.zeros(len(self.pts), dtype=bool)
    return super()._in_cells(q, pose) & (self.pts[:, 2] <= float(q[:, 2].max()) + ARMS_VOX_M)

  def fold(self, points: np.ndarray, t: float, pose, corrected, facing: float = 0.0,
           doubt: np.ndarray | None = None) -> None:
    """A levelled frame's points (from the pelvis along its heading, z over
    the floor; what a hand holds already out) at time `t`, its camera turned
    `facing` rad off the heading: those from `LOW_MIN_Z` to `ARMS_TOP_Z`
    within `KNEE_M` kept, in the believed world, in place of what was kept
    where the frame saw past it afresh (`KneeMemory.fold`'s rule, and its
    `doubt`'s, for what was kept no higher than the points in doubt); what is
    older or further gone."""
    self._jumped(corrected)
    p = points
    keep = ((p[:, 2] >= LOW_MIN_Z) & (p[:, 2] <= ARMS_TOP_Z)
            & (np.hypot(p[:, 0], p[:, 1]) <= KNEE_M)) if len(p) else np.zeros(0, dtype=bool)
    if doubt is not None:
      keep &= ~doubt
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    q = p[keep]
    new = np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1], q[:, 2]], axis=1)
    rel = self._from(pose)
    r = np.hypot(rel[:, 0], rel[:, 1])
    bearing = np.arctan2(rel[:, 1], rel[:, 0])
    off = np.abs(np.remainder(bearing - facing + math.pi, 2 * math.pi) - math.pi)
    afresh = (r >= KNEE_FULL_M) & (off <= KNEE_VIEW_RAD)
    if afresh.any():
      far = np.full(KNEE_BINS, -np.inf)
      if len(p):
        np.maximum.at(far, _bins(np.arctan2(p[:, 1], p[:, 0])), np.hypot(p[:, 0], p[:, 1]))
      afresh &= far[_bins(bearing)] > r + KNEE_PAST_M
      if doubt is not None and doubt.any():
        afresh &= ~self._in_cells(p[doubt], pose)
    old = (t - self.t <= KNEE_S) & (r <= KNEE_M) & ~afresh
    pts = np.concatenate((new, self.pts[old]))
    ts = np.concatenate((np.full(len(new), float(t)), self.t[old]))
    if not len(pts):
      self.pts, self.t = pts.reshape(0, 3), ts
      return
    # ...one a voxel, the newest sight of it: its index packed into one key
    # (a voxel's three indices each well inside 2**20 either side)
    v = np.round(pts / ARMS_VOX_M).astype(np.int64) + (1 << 20)
    key = (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]
    _, first = np.unique(key, return_index=True)
    self.pts, self.t = (v[first] - (1 << 20)) * ARMS_VOX_M, ts[first]

  def near(self, pose, corrected) -> np.ndarray:
    """The voxels from its pelvis along its heading, z over the floor, where
    its belief has it now."""
    self._jumped(corrected)
    if not len(self.pts):
      return self.pts
    return np.concatenate((self._from(pose), self.pts[:, 2:3]), axis=1)

  def since(self, pose, t0: float, corrected=None) -> np.ndarray:
    """The voxels last seen at or after `t0`, tops kept, from its pelvis along
    its heading, z over the floor, where its belief has it now (#763, what a
    procedure's posture judges its trunk against, `Reach._trunk`) -- none
    where the belief jumped since the memory last read it (`KNEE_JUMP_M`,
    `KNEE_JUMP_RAD`: placed where it no longer is; no frame folds while the
    body is bowed) -- a read that forgets nothing (`near` forgets on a jump):
    nothing a flight reads after it changes."""
    if corrected is not None and self.seen is not None:
      d = np.asarray(corrected, dtype=float) - self.seen
      if math.hypot(d[0], d[1]) > KNEE_JUMP_M or abs(d[2]) > KNEE_JUMP_RAD:
        return np.zeros((0, 3))
    keep = self.t >= t0 - 1e-9
    if not keep.any():
      return np.zeros((0, 3))
    return np.concatenate((self._from(pose)[keep], self.pts[keep, 2:3]), axis=1)

  def faces(self, pose, corrected, top_m: float = ARMS_TOP_M) -> np.ndarray:
    """`near`'s, less each column's top (`ARMS_TOP_M` under its highest):
    what stands at a face. ⚠ THE TOP OF WHAT STANDS THERE IS NO FACE: a hand
    comes down over a counter's top, a board on it or a table's, to the work
    it reaches for."""
    pts = self.near(pose, corrected)
    if not len(pts):
      return pts
    v = np.round(self.pts / ARMS_VOX_M).astype(np.int64) + (1 << 20)
    column = (v[:, 0] << 21) | v[:, 1]
    _, inverse = np.unique(column, return_inverse=True)
    high = np.full(int(inverse.max()) + 1, -np.inf)
    np.maximum.at(high, inverse, self.pts[:, 2])
    return pts[self.pts[:, 2] < high[inverse] - top_m - 1e-9]

  def kept_state(self) -> tuple[dict, dict]:
    return ({"seen": None if self.seen is None else [float(v) for v in self.seen]},
            {"armsPts": self.pts, "armsT": self.t})

  def restore_kept(self, state: dict | None, arrays: dict) -> None:
    if state is None or "armsPts" not in arrays:
      self.forget()
      self.seen = None
      return
    self.pts = np.asarray(arrays["armsPts"], dtype=float).reshape(-1, 3)
    self.t = np.asarray(arrays["armsT"], dtype=float)
    self.seen = None if state["seen"] is None else np.array(state["seen"], dtype=float)


#: A floor cell's two indices packed in one key (the first shifted 32 bits),
#: each offset by this: positive, so the key keeps its sign bit clear.
_CELL_OFF = 1 << 30
#: The floor's memory is a ring of this many cells a side (`FloorMemory`),
#: a cell at its indices modulo it: ⚠ MORE THAN THE CELLS WITHIN
#: `FLOOR_KEEP_M` OF ITS PELVIS SPAN (161), so no two cells it holds share a
#: place.
_RING = 256


def _cell_ij(xy: np.ndarray) -> np.ndarray:
  return np.rint(np.asarray(xy, dtype=float).reshape(-1, 2) / STEP_SEEN_CELL_M).astype(np.int64)


def _ij_keys(ij: np.ndarray) -> np.ndarray:
  return ((ij[:, 0] + _CELL_OFF) << 32) | (ij[:, 1] + _CELL_OFF)


def _cell_keys(xy: np.ndarray) -> np.ndarray:
  return _ij_keys(_cell_ij(xy))


def _cell_centres(keys: np.ndarray) -> np.ndarray:
  return np.stack([(keys >> 32) - _CELL_OFF, (keys & 0xFFFFFFFF) - _CELL_OFF],
                  axis=1).astype(float) * STEP_SEEN_CELL_M


def _ring_at(keys: np.ndarray) -> np.ndarray:
  return ((((keys >> 32) - _CELL_OFF) % _RING) * _RING
          + ((keys & 0xFFFFFFFF) - _CELL_OFF) % _RING)


def _seen_past(pic: DepthPicture, q: np.ndarray, z: float, floor: bool = False,
               empty: bool = True) -> np.ndarray:
  """Whether `pic`'s ray through the point `z` m over each floor point `q`
  (n x 2, `pic`'s level frame) went on past it: the pixel that point falls on,
  in front of its camera, holds a reading further than it by more than
  `STEP_SEEN_TOL_M` and three sigmas of the told noise (as `seen_columns`
  counts them; log entry 331's RD2) -- or holds none where that ray,
  unobstructed, meets the floor further along its axis than `pic.reach` (the
  point's axial depth times the eye's height over the eye's height less `z`;
  a ray level or rising never meets it): open room gives the part no return
  (log entry 336's RD6). Never a pixel with no reading whose floor lies in
  range (a shadow, a lost return, the other robot), nor one that read a thing
  nearer or at it. `floor`: whether it went on to the FLOOR -- a reading half
  the way there from the point is enough: at `LOW_MIN_Z` the whole way is 7 %
  of the point's depth, less than that margin at every range at the data
  sheet's told noise (`SHEET_K`: asked by it, one look knew 21 % of the bare
  floor it read free to be bare; by half the way, 84 %). Without `empty`:
  only by a reading, never by a pixel that holds none -- its own raised arm's
  hold none, whatever stands behind it."""
  rows, cols = pic.z.shape
  p = (np.column_stack([q, np.full(len(q), z)]) - pic.eye) @ pic.turn
  axial = -p[:, 2]
  with np.errstate(divide="ignore", invalid="ignore"):
    r = np.rint(-pic.focal * p[:, 1] / axial + rows / 2 - 0.5)
    c = np.rint(pic.focal * p[:, 0] / axial + cols / 2 - 0.5)
  inside = np.flatnonzero((axial > 1e-6) & (r >= 0) & (r < rows) & (c >= 0) & (c < cols))
  out = np.zeros(len(q), dtype=bool)
  read, a = pic.z[r[inside].astype(np.int64), c[inside].astype(np.int64)], axial[inside]
  eye = float(pic.eye[2])
  past = a + STEP_SEEN_TOL_M + 3.0 * pic.noise_k * a * a
  if floor:
    past = np.minimum(past, a + 0.5 * a * z / (eye - z))
  with np.errstate(invalid="ignore"):
    out[inside] = (read > past) | (empty & np.isnan(read) & (a * eye > pic.reach * (eye - z)))
  return out


def _cells_near(xy: np.ndarray, tol: float) -> np.ndarray:
  """The keys of every cell that lies within `tol` m of one of the floor
  points `xy` (n x 2) or holds it, each once."""
  n = int(math.ceil(tol / STEP_SEEN_CELL_M + 0.5))
  off = np.stack([a.ravel() for a in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))], axis=1)
  ij = _cell_ij(xy)[:, None, :] + off[None]
  gap = np.maximum(np.abs(np.asarray(xy, dtype=float).reshape(-1, 1, 2) - ij * STEP_SEEN_CELL_M)
                   - STEP_SEEN_CELL_M / 2, 0.0)
  return np.unique(_ij_keys(ij[np.hypot(gap[..., 0], gap[..., 1]) <= tol + 1e-9]))


def _cells_round(xy: np.ndarray) -> np.ndarray:
  """The keys of the cells that hold one of the floor points `xy` (n x 2) and
  of those round each, once: a point's place, as two frames from two ranges
  agree on it (from 1.35 m a frame's rows and its noise lie wider than a
  cell: by the cell alone half of a low thing's marks went)."""
  off = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
  return np.unique(_ij_keys((_cell_ij(xy)[:, None, :] + off[None]).reshape(-1, 2)))


def _disc(r: float) -> np.ndarray:
  n = int(math.ceil(r / STEP_SEEN_CELL_M)) + 1
  return np.array([(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)
                   if math.hypot(i, j) * STEP_SEEN_CELL_M <= r + STEP_SEEN_CELL_M], dtype=np.int64)


#: The cells within `FLOOR_KEEP_M` of a cell's middle, as index offsets:
#: where a fold writes -- and, nearest first, with how far their middles
#: lie, m, where it looks for what has gone out of reach.
_DISC = _disc(FLOOR_KEEP_M)
_DISC_R = np.hypot(_DISC[:, 0], _DISC[:, 1]) * STEP_SEEN_CELL_M
_DISC_OUT, _DISC_R = _DISC[np.argsort(_DISC_R, kind="stable")], np.sort(_DISC_R, kind="stable")
#: ...and those within `STEP_SEEN_TOL_M` of it, middle to middle, itself left
#: out, as how far their keys lie from its own (`FloorMemory._by_a_low_one`).
_BESIDE = np.array([(i << 32) + j for i, j in _disc(STEP_SEEN_TOL_M).tolist()
                    if 0 < math.hypot(i, j) * STEP_SEEN_CELL_M <= STEP_SEEN_TOL_M + 1e-9], dtype=np.int64)


class FloorMemory:
  """WITH NO LIDAR, THE FLOOR ITS D435 SAW (#837; `FLOOR_FREE_S`): cells
  `STEP_SEEN_CELL_M` wide on the floor plan of its believed world, written
  and kept within `FLOOR_KEEP_M` of its pelvis, each by its newest level
  frame --
  `met` where that frame held a point in it at a height a step keeps off
  (`OVER_Z` and up, `LOW_MIN_Z` to `KNEE_Z` -- none in doubt within
  `KNEE_M`, `FloorShare`; past it from
  `wall_floor` up, a cell there holding a point under it and none met
  losing a free word it held, a low flag with it, and gaining none; those
  points kept, `pts`;
  known `low` where a frame met it and its ray at its head's height went on
  past it, `_seen_past` -- never one from past `KNEE_M` -- and no point at
  `OVER_Z` and up within `STEP_SEEN_TOL_M`, as of that frame (`low_t`), and
  kept so by any frame that meets it while that flag still counts, as of
  the frame that set it (log entry 339's RD9), ⚠ whether or not a frame read
  the cell free between (SimNotes, "A low thing read free beside itself":
  one frees the cell 2 cm beside what it met, and one its rays passed over
  the thing's top); a point at that height within it, from any frame,
  unknows it, and so does a frame that saw the floor bare there -- its ray
  `LOW_MIN_Z` over the cell gone on to the floor (`_seen_past`), nothing met
  at its knees within `STEP_SEEN_TOL_M`),
  else free where a ray of it met or passed the cell's column at any height
  (`seen_columns`; past `KNEE_M` only at its `FLOOR_RING_LOW` lowest in
  view) -- a cell that holds a met word, counting or not, only
  from `LOW_MIN_Z` to `KNEE_Z` within `KNEE_M`: seen only higher, or from
  further, it stays met at its own age; and one whose met word counts, not
  where that frame holds a point in doubt in its place (`_cells_round`,
  `FloorShare`: within `KNEE_M` no such point is met, nor takes a free word)
  and its lowest point since it last read free (`_z`) stood no higher than the
  highest in doubt, and `ARMS_VOX_M` -- and when (`t`); none older than it counts
  (`FLOOR_FREE_S`, free, or met and known low from its flag's time; `KNEE_S`
  met else, from its newest met word -- ⚠ and past that, till `FLOOR_FREE_S`
  from that word, while a cell within `STEP_SEEN_TOL_M` of it holds a low flag
  that counts, `_by_a_low_one`, unless something that high was met near it,
  `_tall`: a frame may hold a thing's foot and not the air over it, so one look
  says where it stands and another how high it is. ⚠ SOMETHING TALL WHOSE FOOT
  A FRAME HELD AND NOT ITS HEAD'S HEIGHT, within those 5 cm of a thing known
  low, IS PASSED LIKE THE LOW THING: not a post alone, a door's leaf or a board
  of any width, flat before it, met at a picture's side. A step goes its whole
  length toward it and its pelvis's middle ends about 0.2 m from the leaf
  (`body.STEP_LOW_M`, where a wall is kept `body.STEP_WALL_M` off): its arms
  are not clear of it there). Forgotten where the belief jumps
  (`KNEE_JUMP_M`), no leg counts how the body moved (a get-up, a warp, new
  drivers) or a hand lost what it held (`Body.lost_grip`). What a step's
  walk past its look, or with its every look leaning, reads
  (`body.seen_before`). Held in a ring (`_RING`):
  a fold writes in place."""

  def __init__(self) -> None:
    #: each place of the ring: the cell's key (`_cell_keys`; -1 none), its
    #: newest frame's time, and whether that frame met a point there
    self._key = np.full(_RING * _RING, -1, dtype=np.int64)
    self._t = np.zeros(_RING * _RING)
    self._met = np.zeros(_RING * _RING, dtype=bool)
    #: ...and whether it is known low once met (the class docstring; a free
    #: one's flag says nothing until it is), and as of when: the last frame
    #: that set it, never one that kept it
    self._low = np.zeros(_RING * _RING, dtype=bool)
    self._low_t = np.zeros(_RING * _RING)
    #: ...and whether a free word came between that frame and its met word (for
    #: a row's record alone, `outlived`; as of its newest met word)
    self._outlived = np.zeros(_RING * _RING, dtype=bool)
    #: ...and the cell there, by its key, where a point of its head's height
    #: (`OVER_Z`, less a pixel) and up was met near it -- within what a flag is
    #: lent, `STEP_SEEN_TOL_M`, and what the belief may have slid between two
    #: looks, `KNEE_JUMP_M` (further in one jump it forgets) -- its foot met or
    #: not, and no frame READ anything further on at its own head's height since
    #: (-1: none such): it borrows none
    self._tall = np.full(_RING * _RING, -1, dtype=np.int64)
    #: ...and how high over the floor the lowest point stood that marked a met
    #: one since it last read free, m (0.0: not known, as low as any), from the
    #: first frame told its points in doubt on; None before one
    self._z: np.ndarray | None = None
    #: the met cells' points on the floor plan, their newest frame's
    self.pts = np.zeros((0, 2))
    #: its odometry's corrections as last read, moved since by the place hold's
    #: own (`HumanoidMission._no_jump`): a jump since is a forget
    self.seen: np.ndarray | None = None
    #: where its pelvis stood at the last fold (none since a restore): every
    #: cell it holds lies within `FLOOR_KEEP_M` of it
    self._at: tuple[float, float] | None = None

  @property
  def keys(self) -> np.ndarray:
    """The cells it holds, their keys sorted."""
    return np.sort(self._key[self._key >= 0])

  def _held(self) -> np.ndarray:
    at = np.flatnonzero(self._key >= 0)
    return at[np.argsort(self._key[at])]

  @property
  def t(self) -> np.ndarray:
    """Their newest frames' times, as `keys`."""
    return self._t[self._held()]

  @property
  def met(self) -> np.ndarray:
    """Whether their newest frames met a point there, as `keys`."""
    return self._met[self._held()]

  @property
  def low(self) -> np.ndarray:
    """Whether they are met and known low, as `keys` (counted from `low_t`)."""
    return self._met[self._held()] & self._low[self._held()]

  @property
  def low_t(self) -> np.ndarray:
    """As of when those known low are (the last frame that set it), as
    `keys`; 0.0 where not."""
    at = self._held()
    return np.where(self._met[at] & self._low[at], self._low_t[at], 0.0)

  def forget(self) -> None:
    self._key[:] = self._tall[:] = -1
    self.pts = np.zeros((0, 2))

  def _jumped(self, corrected) -> None:
    c = np.array(corrected, dtype=float)
    if self.seen is not None:
      d = c - self.seen
      if math.hypot(d[0], d[1]) > KNEE_JUMP_M or abs(d[2]) > KNEE_JUMP_RAD:
        self.forget()
    self.seen = c

  def _counting(self, keys: np.ndarray, t: float, now: float | None = None,
                plain: bool = False, beside: bool = True) -> np.ndarray:
    at = _ring_at(keys)
    low = self._met[at] & self._flagged(at, t)
    if plain:
      low &= ~self._outlived[at]
    here = self._key[at] == keys
    counts = here & (low | (self._asked(at, t, now) - self._t[at] <= self._lasts(at) + 1e-9))
    if beside and not plain:
      ask = np.flatnonzero(here & self._met[at] & ~counts & (t - self._t[at] <= FLOOR_FREE_S + 1e-9))
      counts[ask] = self._by_a_low_one(keys[ask], t)
    return counts

  def _by_a_low_one(self, keys: np.ndarray, t: float) -> np.ndarray:
    """Whether each of the cells `keys` has one within `STEP_SEEN_TOL_M` of
    it, middle to middle, whose low flag counts at `t`, met or free: what a
    met cell past its `KNEE_S` is asked (the class docstring; SimNotes, "A low
    thing met at its foot alone"), till its own word is `FLOOR_FREE_S` old --
    other looks may renew that flag for good. ⚠ NOT ONE SOMETHING TALL WAS MET
    NEAR (`_tall`): a tall point takes the flags within the tolerance of
    itself, and those of the cells beyond stand. ⚠ ASKED, NEVER WRITTEN:
    written, each met cell would flag the next, and a wall beside a low thing
    be low from end to end."""
    near = (keys[:, None] + _BESIDE).ravel()
    at = _ring_at(near)
    lent = ((self._key[at] == near) & self._flagged(at, t)).reshape(len(keys), len(_BESIDE)).any(axis=1)
    return lent & (self._tall[_ring_at(keys)] != keys)

  def _flagged(self, at: np.ndarray, t: float) -> np.ndarray:
    """Whether each place of the ring `at` holds a low flag that counts at
    `t`, met or free: `FLOOR_FREE_S` from its own time (`_low_t`; log entry
    339's RD9: a frame from further that kept the flag renews nothing, nor
    does a free word)."""
    return self._low[at] & (t - self._low_t[at] <= FLOOR_FREE_S + 1e-9)

  def outlived(self, t: float, now: float | None = None) -> np.ndarray:
    """The middles, on the floor plan of its believed world (n x 2), of the
    cells that count at time `t` (`now`, as `counts`) only because their low
    flag outlived a free word: for a row's record (`Body.low_kept`)."""
    at = np.flatnonzero(self._outlived & self._low & self._met & (self._key >= 0))
    keys = self._key[at]
    return _cell_centres(keys[self._counting(keys, t, now, beside=False)
                              & ~self._counting(keys, t, now, plain=True)])

  def beside_low(self, t: float, now: float | None = None) -> np.ndarray:
    """...and of those that count only by a neighbour's low flag
    (`_by_a_low_one`), for the same record."""
    keys = self._key[np.flatnonzero(self._met & (self._key >= 0))]
    return _cell_centres(keys[self._counting(keys, t, now) & ~self._counting(keys, t, now, beside=False)])

  def _asked(self, at: np.ndarray, t: float, now: float | None):
    """When the word at each place of the ring `at` is asked where not
    known low: at `t` -- a met one at `now`, where given."""
    return t if now is None else np.where(self._met[at], now, t)

  def _lasts(self, at: np.ndarray) -> np.ndarray:
    """...and how long from its newest frame it counts, s: met, `KNEE_S`."""
    return np.where(self._met[at], KNEE_S, FLOOR_FREE_S)

  def fold(self, pic: DepthPicture, t: float, pose, corrected,
           doubt: np.ndarray | None = None) -> None:
    """A level frame `pic` (its level frame from the pelvis, z over the
    floor; what a hand holds already out of its points) at time `t`, taken
    where its belief has it at `pose`: each cell it met or saw replacing
    what was kept there; what is further gone. (A cell too old to count is
    kept until then: none reads it.) `doubt`: which of its points are in
    doubt (`FloorShare.read`), where that rule is on."""
    self._jumped(corrected)
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    # ...what is kept: within reach (a cell gone out of it was within it at the
    # last fold, and as far as it lies now less how far the pelvis went)
    if self._at is None:
      slots = np.flatnonzero(self._key >= 0)
    else:
      went = math.hypot(x - self._at[0], y - self._at[1])
      far = np.searchsorted(_DISC_R, FLOOR_KEEP_M - went - 0.04)
      ij = np.rint(np.array(self._at) / STEP_SEEN_CELL_M).astype(np.int64) + _DISC_OUT[far:]
      slots = (ij[:, 0] % _RING) * _RING + ij[:, 1] % _RING
      slots = slots[self._key[slots] >= 0]
    r = np.hypot(*(_cell_centres(self._key[slots]) - (x, y)).T)
    self._key[slots[r > FLOOR_KEEP_M]] = -1
    self._at = (x, y)
    # ...the points it met, where a step keeps off -- past `KNEE_M` one at
    # its knees only from `wall_floor` up, by the picture's told noise: a cell
    # there holding one under it, and none met, loses a free word it held and
    # gains none
    p = pic.points
    low = ((p[:, 2] >= LOW_MIN_Z) & (p[:, 2] <= KNEE_Z)) if len(p) else np.zeros(0, dtype=bool)
    kept = ((p[:, 2] >= OVER_Z) | low) if len(p) else low
    q = p[kept, :2]
    tall = p[kept, 2] >= OVER_Z
    new = np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], axis=1)
    new_keys = _cell_keys(new)
    r = np.hypot(*(_cell_centres(new_keys) - (x, y)).T)
    there, unsure, spared = r <= FLOOR_KEEP_M, new_keys[:0], new_keys[:0]
    z = p[kept, 2]
    # ...every one at its knees, in doubt or not: no floor by one is bare
    knees = new[there & (z <= KNEE_Z)]
    if doubt is not None:
      # ...within `KNEE_M` one in doubt makes no mark and takes none away that
      # stood no higher
      near = there & (r <= KNEE_M) & doubt[kept]
      spared, there = _cells_round(new[near]), there & ~near
      spared_z = float(z[near].max(initial=0.0)) + ARMS_VOX_M
      if self._z is None:
        self._z = np.zeros(_RING * _RING)
    if pic.noise_k > depth.NOISE_K and len(new_keys):
      pk = p[kept]
      under = (there & (r > KNEE_M) & low[kept]
               & (pk[:, 2] < wall_floor(pk, pic.eye, -pic.turn[:, 2], pic.noise_k)))
      unsure, there = new_keys[under], there & ~under
      at = _ring_at(unsure)
      self._key[at[(self._key[at] == unsure) & ~self._met[at]]] = -1
    new, met_keys, tall, z = new[there], new_keys[there], tall[there], z[there]
    # ...and the rest of the cells in reach whose column a ray met or passed
    # at any height (past `KNEE_M` at its lowest in view, `FLOOR_RING_LOW`)
    # -- but a cell holding a met word, counting or not, only where one did
    # from `LOW_MIN_Z` to `KNEE_Z` within `KNEE_M`: a counter's face seen from
    # over its top stays met, and so does a chair's leg a frame from further
    # saw past between two pixels
    ij = np.rint(np.array([x, y]) / STEP_SEEN_CELL_M).astype(np.int64) + _DISC
    mid = ij * STEP_SEEN_CELL_M
    dx, dy = mid[:, 0] - x, mid[:, 1] - y
    q = np.stack([c * dx + s * dy, c * dy - s * dx], axis=1)
    r = np.hypot(dx, dy)
    near, ring = r <= KNEE_M, (r > KNEE_M) & (r <= FLOOR_KEEP_M)
    seen = np.zeros(len(q), dtype=bool)
    seen[near] = seen_columns(pic, q[near])
    seen[ring] = seen_columns(pic, q[ring], lowest=FLOOR_RING_LOW)
    seen = np.flatnonzero(seen)
    free = _ij_keys(ij[seen])
    at = _ring_at(free)
    held = (self._key[at] == free) & self._met[at]
    drop = held & ring[seen]
    ask = np.flatnonzero(held & near[seen])
    if len(ask):
      drop[ask[~seen_columns(pic, q[seen[ask]], top=KNEE_Z)]] = True
    if len(unsure):
      drop |= np.isin(free, unsure)
    if len(spared):
      # ...only while it counts: bare floor in doubt frame after frame would
      # else never read free again (`plain`: a flag that outlived a free word
      # moves no word)
      drop |= held & np.isin(free, spared) & self._counting(free, t, plain=True) & (self._z[at] <= spared_z)
    free = free[~drop]
    # ...a low flag that still counts outlives a free word, unless this frame
    # saw the floor bare there: a frame that met the thing beside the cell
    # frees the cell too (`seen_columns` asks what a ray met or passed within
    # `STEP_SEEN_TOL_M`), and so does one whose rays passed over its top
    at = _ring_at(free)
    lasts = np.flatnonzero((self._key[at] == free) & self._flagged(at, t))
    if len(lasts):
      d = _cell_centres(free[lasts]) - (x, y)
      bare = _seen_past(pic, np.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0]], axis=1), LOW_MIN_Z,
                        floor=True)
      if bare.any():
        bare &= ~np.isin(free[lasts], _cells_near(knees, STEP_SEEN_TOL_M))
      lasts = lasts[~bare]
    lasts = at[lasts]
    # ...the newest word on each cell: the old points of a cell seen again go
    old = self.pts
    if len(old):
      ok = _cell_keys(old)
      at = _ring_at(ok)
      old = old[(self._key[at] == ok) & self._met[at]]
    # ...a met cell known low where this frame's ray at its head's height went
    # on past it from within `KNEE_M`, as of this frame -- else as its flag
    # that still counts knew it (`_low`), as of the frame that set it
    mk = np.unique(met_keys)
    at = _ring_at(mk)
    d = _cell_centres(mk) - (x, y)
    past = (_seen_past(pic, np.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0]], axis=1), OVER_Z)
            & (np.hypot(d[:, 0], d[:, 1]) <= KNEE_M))
    kept = (self._key[at] == mk) & self._flagged(at, t)
    low, low_t = past | kept, np.where(past, float(t), self._low_t[at])
    outlived = kept & ~past & (self._outlived[at] | ~self._met[at])
    # ...and how low: begun again only where the cell held no met word. ⚠ Not
    # where this frame's rays met or passed it as well: a thing standing in it
    # does that by itself, and a chair's leg would give a rung's mark away
    if self._z is not None:
      self._z[at[~((self._key[at] == mk) & self._met[at])]] = np.inf
      np.minimum.at(self._z, _ring_at(met_keys), z)
    for keys, met in ((free, False), (met_keys, True)):
      at = _ring_at(keys)
      self._key[at], self._t[at], self._met[at], self._low[at] = keys, float(t), met, False
    self._low[lasts] = True
    at = _ring_at(mk)
    self._low[at], self._low_t[at], self._outlived[at] = low, low_t, outlived
    # ...and none it holds within `STEP_SEEN_TOL_M` of a point at `OVER_Z` and up
    near = _cells_near(new[tall], STEP_SEEN_TOL_M)
    at = _ring_at(near)
    self._low[at[self._key[at] == near]] = False
    # ...nor does any near one borrow a flag (`_tall`) until a frame READS
    # something further on at the cell's own head's height
    barred = self._tall[self._tall >= 0]
    d = _cell_centres(barred) - (x, y)
    r = np.hypot(d[:, 0], d[:, 1])
    over = _seen_past(pic, np.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0]], axis=1), OVER_Z,
                      empty=False)
    self._tall[_ring_at(barred[(over & (r <= KNEE_M)) | (r > FLOOR_KEEP_M)])] = -1
    # ...from one pixel under `OVER_Z`, as high at the point's range as it is
    # wide: the ray asked at that height reads what the pixel it falls on holds,
    # and a wall 1.05 m ahead may end 3 mm under it, at the picture's top
    q = p[p[:, 2] >= OVER_Z - np.hypot(*(p[:, :2] - pic.eye[:2]).T) / pic.focal, :2]
    high = np.unique(_cell_keys(np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], axis=1)))
    near = _cells_near(_cell_centres(high), STEP_SEEN_TOL_M + KNEE_JUMP_M)
    self._tall[_ring_at(near)] = near
    if len(old):
      fresh = np.zeros(_RING * _RING, dtype=bool)
      fresh[_ring_at(free)] = fresh[_ring_at(met_keys)] = True
      old = old[~fresh[_ring_at(_cell_keys(old))]]
    self.pts = np.concatenate((new, old))

  def counts(self, xy: np.ndarray, t: float, corrected, now: float | None = None,
             plain: bool = False, beside: bool = True) -> np.ndarray:
    """Whether each floor point `xy` (n x 2, its believed world) lies in a
    cell whose word counts at time `t`: seen free within `FLOOR_FREE_S`, or
    met and known low within it of its flag's time (log entry 339's RD9) --
    else met within `KNEE_S` of its newest met word, at `now` where given (log
    entry 331's RD1: the arms' memory drops a wall by the clock), or beside a
    cell known low (`_by_a_low_one`). `plain`: as were no flag to outlive a
    free word (`outlived`), nor any asked of a neighbour; without `beside`,
    the second alone (`beside_low`)."""
    self._jumped(corrected)
    return self._counting(_cell_keys(xy), t, now, plain, beside)

  def met_points(self, t: float, corrected, now: float | None = None, plain: bool = False,
                 beside: bool = True) -> np.ndarray:
    """The points its cells that count met (`FLOOR_FREE_S` from its flag's
    time a cell known low, or from a neighbour's and its own word's, else
    `KNEE_S`, at `now` where given, as `counts`, `plain` and `beside` too), on
    the floor plan of its believed world."""
    self._jumped(corrected)
    if not len(self.pts):
      return self.pts
    k = _cell_keys(self.pts)
    return self.pts[self._counting(k, t, now, plain, beside) & self._met[_ring_at(k)]]

  def kept_state(self) -> tuple[dict, dict]:
    at = self._held()
    low = self._low[at]          # ...a free cell's flag too: its next met word reads it
    arrays = {"floorKeys": self._key[at], "floorT": self._t[at], "floorMet": self._met[at],
              "floorLow": low, "floorLowT": np.where(low, self._low_t[at], 0.0), "floorPts": self.pts,
              "floorOutlived": low & self._met[at] & self._outlived[at],
              "floorTall": self._tall[self._tall >= 0]}
    if self._z is not None:
      arrays["floorZ"] = np.where(self._met[at], self._z[at], 0.0)
    return {"seen": None if self.seen is None else [float(v) for v in self.seen]}, arrays

  def restore_kept(self, state: dict | None, arrays: dict) -> None:
    self.forget()
    self._at = self._z = None
    if state is None or "floorKeys" not in arrays:
      self.seen = None
      return
    keys = np.asarray(arrays["floorKeys"], dtype=np.int64)
    at = _ring_at(keys)
    self._key[at] = keys
    self._t[at] = np.asarray(arrays["floorT"], dtype=float)
    self._met[at] = np.asarray(arrays["floorMet"], dtype=bool)
    # ...a save from before the flag, or from before its time: no met cell
    # known low
    flagged = "floorLow" in arrays and "floorLowT" in arrays
    self._low[at] = np.asarray(arrays["floorLow"], dtype=bool) if flagged else False
    self._low_t[at] = np.asarray(arrays["floorLowT"], dtype=float) if flagged else 0.0
    self._outlived[at] = np.asarray(arrays.get("floorOutlived", False), dtype=bool)
    tall = np.asarray(arrays.get("floorTall", ()), dtype=np.int64)
    self._tall[_ring_at(tall)] = tall
    # ...one from before the heights: every met cell as low as any
    if "floorZ" in arrays:
      self._z = np.zeros(_RING * _RING)
      self._z[at] = np.asarray(arrays["floorZ"], dtype=float)
    self.pts = np.asarray(arrays["floorPts"], dtype=float).reshape(-1, 2)
    self.seen = None if state["seen"] is None else np.array(state["seen"], dtype=float)


class HumanoidMission(HumanoidWay, HumanoidPlaces, Navigator):
  """The Navigator over a humanoid (module docstring), making way for the
  other robot as it rests (`humanoid.way`, #559), and finding the places a
  job sends it to (`humanoid.places`, #559's stage 3)."""

  #: Its sizes. Half its width with its hands hanging is 0.27 m: the map's
  #: inflation is that and 8 cm, as the quadruped's covers its half-width.
  INFLATION_CELLS = 7
  #: The disc round another robot, cells: its outline standing (0.27 m) and
  #: this one's and 10 cm; fallen, the farthest it reaches from the middle
  #: of what it covers (`HumanoidBody.footprint_centre`) and this one's
  #: half-width -- the reach MEASURED 0.69-0.92 m while lying after a fall
  #: its get-up took, shoved over six ways (`humanoid_spike.py --fall`,
  #: #580). ⚠ Not the standing disc's 10 cm as well: at 26 cells, two walks
  #: of four past one lying in the living room never got by.
  OTHER_ROBOT_CELLS = 13
  DOWN_ROBOT_CELLS = 24
  #: The front stop, from the LIDAR over the pelvis: its toes and its hands
  #: hanging reach 0.2 m ahead of it, and it stops 0.2 m short of them --
  #: inside the clearance the planner grants (the inflation and 8 cm).
  FRONT_STOP_RANGE = 0.40
  FRONT_HALF_M = 0.27
  BACKOFF_V = 0.3
  #: A waypoint before a walk's last is passed this near, m: its turning
  #: radius at its slowest walk (1 rad/s at 0.2 m/s, `command_for`). At the
  #: rover's 8 cm a replan's waypoint 0.2-0.36 m off at 40-90 deg was
  #: overshot 60-110 deg and the next lay on the other side: the heading swung
  #: where a route bent (#835; SimNotes, "A replan's waypoint beside the
  #: robot"). ⚠ Larger cuts bends more: #817's walks crossed doorways up to
  #: 8.3 cm off their middle at 0.20, 6.1 at 8 cm.
  WAYPOINT_PASSED_M = 0.20
  PEER_STOP_AHEAD_M, PEER_STOP_HALF_M, PEER_CLEARANCE_M = 0.75, 0.27, 0.34
  FACING_TOLERANCE = math.radians(4.0)
  PROGRESS_ALONG_ROUTE = True
  OPTIMISTIC = True
  PROGRESS_MAP_GROWTH = True
  #: ...its D435's map's reach (`_fold_map`): MEASURED, one level frame on a
  #: bare floor frees it 2.9 m ahead of the pelvis on its axis.
  CAMERA_SIGHT_M = 2.8
  #: Its IMU's tilt under which a depth frame goes into the planner's layer
  #: and a look finds places (`level`): a walking trunk rocks a degree or so.
  LEVEL_TILT = math.radians(2.0)
  #: ...and how far its trunk may tip off the posture its legs hold, by its
  #: IMU (`getup.tipped`), and its LIDAR's points still go into the map
  #: (`maps`): through its tilt and its model of itself on its feet they are
  #: laid where they are, bowed or swaying -- walking it tipped up to 6.6
  #: deg off upright, bowed 52 deg with its tilt read to 0.6 -- and past
  #: it, it is stumbling or falling, its model of a body standing on its
  #: soles no longer the body (the get-up's 35 deg, `getup.FALL_TILT_RAD`).
  MAP_TIP_RAD = math.radians(12.0)
  #: The odometry's tick, s.
  ODO_S = 0.01
  #: With no LIDAR, what the dock's fix that moves the belief does with the
  #: map (`HumanoidBody._fix_at`, `FIX_KEEPS`): `drop` it, as under the
  #: LIDAR, leave it as it `lies`, or keep its `floor` (`keep_map`); an
  #: instrument's switch. ⚠ `floor` is the default: it passed the judges,
  #: and lies lost the walk home (SimNotes, "A station's fix keeps the
  #: camera robot's map").
  fix_keeps = "floor"
  #: ...and what the last kept fix kept (`keep_map`), for an instrument.
  map_kept: dict | None = None

  def __init__(self, model, data, handle: RobotHandle = FIRST,
               stand: StandPolicy | None = None, walk: StandPolicy | None = None,
               grid_bounds=(-3, -3, 7, 7), viewer=None, realtime: bool = False,
               getup: StandPolicy | None = None, noise: str | None = None,
               sensors: str = "lidar", judge: bool = False, net: bool = False,
               eye: "eye_frames.EyeSpec | None" = None,
               d435: "depth.Unit | depth.Units | None" = None) -> None:
    self._getup_policy = getup if getup is not None else (
      StandPolicy(GETUP_NPZ) if GETUP_NPZ.exists() else None)
    self.stepper = HumanoidStepper(self)
    #: Whose noise its parts draw (`senses.Noise`): the robot's own, None,
    #: as served, or an instrument's key for a flight.
    self.noise = Noise(handle, noise)
    #: Its D435's error (`perception.depth.Unit`; a preset names each
    #: robot's, `Units.of`): the part as built unless an instrument, or
    #: `serve.py --d435`, names one. Every depth camera the body builds takes it.
    self.d435 = (depth.PART if d435 is None else
                 d435.of(handle) if isinstance(d435, depth.Units) else d435)
    root = model.body(handle.root).id
    #: Which head it was built with (#837; `model.HumanoidSpec.head`), read
    #: off its model, never told: a head with no LIDAR flies on its cameras,
    #: with neither the judge nor its net (both are a LIDAR's).
    self.head_kind = hm.head_of(model, handle.prefix)
    if self.head_kind != "lidar" and (sensors == "lidar" or judge or net):
      raise ValueError(f"a head with no LIDAR flies on its cameras, with no judge or net "
                       f"(sensors {sensors!r}, judge {judge}, net {net})")
    if eye is not None and sensors == "lidar":
      raise ValueError("the colour cameras' eye draws for the cameras, never beside the LIDAR")
    if (judge or net) and sensors == "lidar":
      raise ValueError("the judge and its net run beside the cameras, never beside the LIDAR")
    judge = judge or net
    if sensors == "lidar":
      lidar = site_mount(model, model.site(handle.el("lidar")).id, handle.root)
      #: The LIDAR's place on the trunk: the scan's origin for the map. It
      #: rides the waist's axis, so the waist turns it where it is: each scan
      #: is laid from where its mount puts it (`Scan.origin`, `_scan`).
      at = lidar.pose({j: 0.0 for j in lidar.joints})[0]
      self.LIDAR_ORIGIN = (float(at[0]), float(at[1]))
    # ...and with no LIDAR, the head's site is read only by a judge: a head
    # built without one builds this body (#837's lane A)
    super().__init__(model, data, handle=handle, grid_bounds=grid_bounds,
                     viewer=viewer, realtime=realtime, match=True,
                     lidar_seed=self.noise.seed("lidar") if sensors == "lidar" else None,
                     sensors=sensors)
    #: THE COLOUR CAMERAS' EYE (#837; under "cameras" alone, where a flight
    #: names one): the world's one exchange, every robot's pair drawn at one
    #: step (`perception/eye_frames.py`); None draws none.
    self.eye = None
    if eye is not None:
      self.eye = eye_frames.exchange_for(model, data, eye)
      self.eye.join(handle)
    #: THE JUDGE (#837; under "cameras" alone): today's LIDAR cast beside the
    #: cameras on a noise stream of its own, every `LIDAR_PERIOD` of its own
    #: clock, into `judge_log` and nothing else -- read by instruments,
    #: never by anything that steers; None without one.
    self.judge = (Lidar(model, site_name=handle.el("lidar"), robot_body=handle.root,
                        seed=self.noise.seed("lidar-judge")) if judge else None)
    #: ...each cast's (t, how far ahead the nearest return in the front
    #: stop's box stood or None, the roots of the robots it saw)
    self.judge_log: deque = deque(maxlen=JUDGE_KEPT)
    self._next_judge = 0.0
    #: THE SAFETY NET (#837; an instrument's, off unless asked, under
    #: "cameras" alone): the judge's casts answer the three things the
    #: skeleton cannot -- the front stop's box, a step's room and a bow's at
    #: the head's height (`over_returns`, `look_scan`) -- and nothing else:
    #: never the belief, the map, the plan nor whom it saw. Each time it stops
    #: a walk the cameras let go on, or answers what the skeleton refuses, a
    #: row in `net_log`.
    self.net = bool(net)
    self.net_log: deque = deque(maxlen=JUDGE_KEPT)
    #: Each other robot's geoms, by id, to its root (`HumanoidBody.know_peer`):
    #: whom a D435 frame's peer points came off -- the LIDAR's robot alone now.
    self.peer_root_of: dict[int, str] = {}
    #: With no LIDAR (#837), each other robot as its D435 FOUND it, by root
    #: (`_found_peers`, `perception.peers.PeerTrack`): where it was last seen
    #: and what its word said then, which places it between sightings.
    self.peer_tracks: dict[str, PeerTrack] = {}
    #: ...and the frames in which two bodies alike shared a gate (a count the
    #: judge reads; it decides nothing)
    self.peer_ambiguities = 0
    #: ...in which a body too far from a taught track's place to teach it was
    #: refused (`RETEACH_JUMP_M`), and in which such a body had held the place
    #: taught while the word walked, and the offset went (counts; they decide
    #: nothing), and in which a body found was cut by the picture's side edge
    #: (`peers.EDGE_COLS`) and taught nothing
    self.peer_far = self.peer_still = self.peer_cut = 0
    self.root = root
    #: Where its rules spared what a hand had met or holds, by kind
    #: (`Reach.hand_eased`), one record through stand-ups: `Body.hand_eased`.
    self.hand_eased: dict[str, list] = {}
    #: Every hanging hand its reach drew in for a push it read, or did not
    #: (#798, `Reach._told`), kept through stand-ups: `Body.draw_ins`.
    self.draw_ins: list[dict] = []
    #: ...and every time its posture stood still for a trunk held down
    #: (`Reach._tell_held`), kept so too: `Body.trunk_waits`.
    self.trunk_waits: list[dict] = []
    #: ...and every move of an empty hand it ended with the body on its toes
    #: (`Reach._toes_ended`), kept so too: `Body.toe_stops`.
    self.toe_stops: list[dict] = []
    #: ...and every rise it gave up under one for want of room to its toes
    #: (`Reach._stop_rise`), kept so too: `Body.rise_stops`.
    self.rise_stops: list[dict] = []
    #: ...and every pull of a closed hand it ended as it drew the body over its
    #: toes (`Reach._drawn_ended`), kept so too: `Body.drawn_stops`.
    self.drawn_stops: list[dict] = []
    #: ...and every run of ticks it solved an arm again in (`Reach._follow`),
    #: kept so too: `Body.solves_again`.
    self.solves_again: list[dict] = []
    #: ...and every posture it ended for an arm the trunk carried into
    #: something (`Reach._press_stops`), kept so too: `Body.press_stops`.
    self.press_stops: list[dict] = []
    #: ...and every hand it eased as its reach arrived pressing
    #: (`Reach._arrived`), kept so too: `Body.eased_arrivals`.
    self.eased_arrivals: list[dict] = []
    #: ...and every turn of a procedure's `face` (`verb_face_routine`), kept so
    #: too: `Body.face_turns`.
    self.face_turns: list[dict] = []
    #: The last of them it ended, until walks have moved the stance or an arm was
    #: sent elsewhere since (`_leave_ended_turn`), it fell or was stood up: {at: its
    #: stance reckoned as a walk was last asked from rest (until one is, now), or
    #: None before a first tick, gone: (x, y, turn) the walks come to rest since
    #: have moved it, m and rad, rest: its heading so as the last of them came to
    #: rest, or None, walked: a walk asked since `at`, shifted: ...and one that was
    #: more than a turn on the spot, sent: each arm's joints as last commanded,
    #: hand, joint}, or None.
    self._ended_turn: dict | None = None
    #: Whether the step being taken was asked a walk (`_before_step`), a routine's
    #: or a step aside's, and whether one that goes anywhere (no turn on the spot).
    self._walk_asked = self._shift_asked = False
    #: Whether a hand-over to the walking legs moves the arms (`to_walk_routine`).
    self._handing_over = False
    #: Whether the walking policy has the legs for a procedure's `step`
    #: (`HumanoidBody.verb_step_routine` says), told to the reach every step: a push
    #: at a hanging hand is read while walking only then (`Reach.stepping`).
    self.stepping = False
    #: Whether one of `HumanoidBody.step_routine`'s walks runs (the hands'
    #: `step`, a dock's seat steps, the unplug's step back): its odometry's
    #: planted foot goes by load under `exact` (`StanceOdometry.sideways`,
    #: #837). Not kept: a restore ends the walk, and the gate it set is, for
    #: that walk's last strides alone.
    self.step_walk = False
    #: With no LIDAR (#837), the building's axes and the heading its D435's
    #: walls hold (`walls.WallHeading`, `_walls_turn`); None under the LIDAR,
    #: whose matcher holds it.
    self.walls = walls.WallHeading(unit=self.d435.told > depth.NOISE_K) if sensors != "lidar" else None
    #: ...and the faces that hold its PLACE while it stands
    #: (`facehold.FaceHold`, `_hold_step`)
    self.face_hold = facehold.FaceHold() if sensors != "lidar" else None
    #: ...and the building's walls it remembers from stand to stand
    #: (`facehold.KnownWalls`), which its looks as it stands teach (`_hold_step`)
    #: and the day loop's pass pays (`settle_place`): gone with its place put
    #: afresh (`_close_placing`), silent from a fall, or a hang of
    #: `placing.HUNG_M`, until then
    self.known_walls = facehold.KnownWalls() if sensors != "lidar" else None
    #: ...and every payment, for a flight's row (`Body.walls_paid`), deciding
    #: nothing (no save keeps them: each is a belief event too)
    self.walls_paid: list[dict] = []
    #: ...and what those looks' walls turned its HEADING by (`_walls_turn`),
    #: for a flight's row (`face_held`): how many took back what its gyro ran
    #: on by, how much in all and the most at once, rad; how many corrected it
    self.taken_back = dict(NOTHING_TAKEN)
    #: ...and up from a fall, its D435's frames fitted to the map the fall
    #: left before any is laid in (`mapping.placing`, `_open_placing`): the
    #: window, while one is open; what its IMU read as the fall was counted
    #: (`_fell`: when, its heading, which way its top leaned); and every
    #: window's opening, take and end, for an instrument (none of it the
    #: wire's, none kept)
    self.placing: placing.Window | None = None
    self._fallen_at: tuple[float, float, float | None] | None = None
    self.placing_log: list[dict] = []
    #: ...and the planner's layer as the fall left it, put back as the
    #: window closes (`_close_placing`)
    self._placing_low: np.ndarray | None = None
    #: ...and what its legs counted as it hung by an arm (`_hangs`), summed, m,
    #: since its place was last put right or searched: `placing.HUNG_M` of it
    #: opens a window too (`_open_hung`)
    self.hung_by = np.zeros(2)
    #: ...and how long it hung so in all, s, for a flight's row (`Body.hung_s`),
    #: deciding nothing (no save keeps it)
    self.hung_s = 0.0
    self._build_drivers(stand, walk)
    self._odo_every = max(1, round(self.ODO_S / model.opt.timestep))
    self._steps = 0
    #: Whether both soles read planted over the odometry's last `PLANTED_S`
    #: (#740's rule, a reading a tick), and how many of its readings did not
    #: -- a tick the get-up held the legs among them: a verb over which the
    #: count stood still stood on planted soles (`HumanoidBody.unplanted`,
    #: #803).
    self.planted = PlantedRun(int(round(PLANTED_S / (self._odo_every * model.opt.timestep))))
    self.unplanted = 0
    #: Whose the legs are: "stand" (the standing policy's), "walk", or
    #: "getup" (the get-up policy's, and the arms with them).
    self.legs = "stand"
    #: Falls the get-up policy has taken over.
    self.falls = 0
    #: Each hand a walk carried though its lift fell short, newest last
    #: (`_came_away`'s last clause): a flight's row says them, no robot reads
    #: them.
    self.lifts_kept: list[dict] = []
    #: ...and each lift that left a posture its hand reached from as too far
    #: (`Reach._far_said`), newest last, `up` and `kept` filled in as it ends.
    self.lifts_near: list[dict] = []
    #: When its dock last put its plug in, sim s by its own clock (#703's
    #: option 2, `HumanoidBody.plugged_s`), or None where it does not know.
    self.plugged_t: float | None = None
    #: ...and what put it in: "dock" (`HumanoidBody.dock_routine`, at its
    #: seat after the way in), "redock" (`redock_routine`, from where it
    #: stood once the plug came out, a fall's get-up perhaps), or None where
    #: neither has (a plug put in by hand at the seat it was set down on,
    #: `station_spike.py --seats`): only a dock's has the way in behind it
    #: that its unplug steps back over unseen with no LIDAR (#837's F3,
    #: `HumanoidBody._back_the_way_in`).
    self.plugged_by: str | None = None
    #: ...and how far its belief faced off its station's way as that dock put
    #: it in, rad (`charge.to_seat`'s turn), or None where it does not know (a
    #: redock, a save from before it): read once by its next unplug and
    #: forgotten as that unplug begins, so a restart inside an unplug finds
    #: none and steps back as before it, and by a fall. With no LIDAR the unplug's step back
    #: goes the way in by it as well as by its facing then
    #: (`charge._step_back_routine`).
    self.plugged_facing: float | None = None
    #: When something but a walk command last moved it, sim s, and the
    #: falls it had counted then: the heading's hold waits from it too
    #: (`_settled`).
    self._moved_t, self._falls_seen = float(data.time), 0
    #: When its BODY last went anywhere, sim s -- a motion command, a
    #: get-up, a warp; never a hand at work (`Body.moved_at`, #675).
    self.went_t = float(data.time)
    #: The latest times an arm waited for its way to clear of another robot
    #: (`_arms_wait_routine`, `HumanoidBody.reach_routine`, #678), for the
    #: instruments: when, how long, which hands, why it ended.
    self.arm_waits: deque[dict] = deque(maxlen=ARM_WAITS_KEPT)
    #: The latest look's sim time, whom it saw (`look_round`) -- one scan
    #: an instant, however many moves ask -- and, with no LIDAR, where it
    #: saw a body it named nobody (`unnamed_seen`).
    self._looked: tuple[float, frozenset, tuple] | None = None
    #: With no LIDAR, the newest periodic D435 frame's time and where in this
    #: robot's map it kept a body off and gave it no robot's name
    #: (`_found_peers`): a first sighting not yet held, two bodies alike in
    #: one gate, a robot plugged in or one a fresh track places that the frame
    #: missed -- never one down or dead (`keep_out`'s rule).
    self.unnamed_seen: tuple[float, list] | None = None
    #: Whether an arm waits for its way now (`arm_wait_routine`): busy,
    #: never asked aside (`HumanoidWay._busy`).
    self.arm_waiting = False
    #: A tag watched while it moves (`perception.watch.TagWatch`, the
    #: body's `watch`), stepped after every physics step; None for none.
    self.sight = None
    self.depth = DepthCamera(model, handle, mount="body", reach=UNCULLED,
                             seed=self.noise.seed("near"), unit=self.d435)
    self._frame: DepthFrame | None = None
    self._frame_t = -math.inf
    self._frame_used_t = -math.inf
    #: ...and the frame whom it saw and its front stop last read, with no
    #: LIDAR (`_camera_step`)
    self._camera_used_t = -math.inf
    self._frame_level = False
    self.low = np.zeros_like(self.grid.grid, dtype=np.float32)
    self._walls_t, self._walls_mask = None, None
    #: ...and with no LIDAR, the walk it has gone (`FRESH_M`), where the last
    #: frame was folded, where the walk was last counted from (`_count_walk`),
    #: and the walk at which a frame last hit each cell
    self.walked_m, self._walk_pose, self._walk_from = 0.0, None, None
    #: ...and what its frames' own moves came to beyond it, m: its tremble,
    #: for a flight's row (`Body.sway_m`), deciding nothing
    self.sway_m = 0.0
    self.wall_walk = np.full_like(self.grid.grid, -np.inf, dtype=np.float32)
    #: ...and what it saw at its knees' height, kept for its steps (#717),
    #: and the noise of the scans a step or a look takes where it stands
    #: (`look_scan`): a stream of their own
    self.knee = KneeMemory()
    #: ...and what it saw where its arms swing, kept for a procedure's reach
    #: (#747, `arms_seen`)
    self.swing = ArmsMemory()
    #: ...and with no LIDAR the floor it saw, kept for a step's walk past
    #: what its look sees (#837, `FloorMemory`)
    self.seen_floor = FloorMemory()
    #: ...and each step it judged with a cell by its way that counted only by
    #: a low flag that had outlived a free word, or by a neighbour's
    #: (`Body.low_kept`)
    self.low_kept: list[dict] = []
    #: ...and each walk of a step asked of that memory because no look of its
    #: wait was level (`Body.lean_walks`)
    self.lean_walks: list[dict] = []
    #: ...and each walk or bow `OVER_SEEN_Z` answered otherwise than `OVER_Z`
    #: would have (`Body.head_kept`), read off which of `over_returns`, by its
    #: time, its D435 saw at `OVER_Z` and up (`_camera_over`)
    self.head_kept: list[dict] = []
    self.over_tall: tuple[float, np.ndarray] | None = None
    #: ...and the share its D435 reads long or short, taken out of what those
    #: three and a step's look read (#837, `FloorShare`): None under the
    #: LIDAR and at the part's told noise, where nothing they read moves
    self.floor_share = (FloorShare() if sensors != "lidar" and self.d435.told > depth.NOISE_K
                        else None)
    self._look_rngs = (np.random.default_rng(self.noise.seed("lookscan")),
                       np.random.default_rng(self.noise.seed("lookscan") + 1))
    #: ...and what such a scan read of another robot (`look_scan`)
    self.look_peers: tuple | None = None
    #: ...and with no LIDAR, the D435's look where it stood and when
    #: (`_camera_look`), None before one
    self.look_picture: DepthPicture | None = None
    self.look_t = -math.inf
    self.look_folded = False
    self._init_way()
    # THE PLACES IT FINDS (`humanoid.places`): the quadruped's search, its
    # looks through the head's navigation camera
    self._init_places(model)

  # ---- what only a body says ------------------------------------------------

  @property
  def pose(self):
    return self.odo.x, self.odo.y, self.odo.yaw

  def pose_xy(self) -> tuple[float, float]:
    return self.odo.x, self.odo.y

  def _set_pose(self, x: float, y: float, theta: float) -> None:
    self.odo.correct(x, y, theta)

  def true_pose(self):
    d = self.data
    rot = d.xmat[self.root].reshape(3, 3)
    return (float(d.xpos[self.root][0]), float(d.xpos[self.root][1]),
            math.atan2(rot[1, 0], rot[0, 0]))

  def level(self) -> bool:
    return self.stand.trunk.attitude.tilt() <= self.LEVEL_TILT

  def maps(self) -> bool:
    """On its feet, its trunk within `MAP_TIP_RAD` of the posture its legs
    hold: its LIDAR's points, levelled, are the room's (`_scan`)."""
    return (self.legs != "getup"
            and tipped(self.stand.trunk.gravity(), self._held_pitch()) <= self.MAP_TIP_RAD)

  def _settled(self) -> bool:
    """Its heading held (`odometry`'s, `imu.HeadingHold`): `HOLD_AFTER_S`
    since anything moved it -- a motion command, or busy (`_busy`: a hand
    out, a walk of its own, a step aside, a get-up), a fall, a warp
    (`fresh_drivers`). ⚠ Not the motion command alone: a stand-up's warp
    and a get-up's end leave that where it was, and the hold began at once,
    inside the very settle it waits out -- after a warp 2.36 deg off where
    from a boot 1.60 (`humanoid_drift_spike.py --still standup`)."""
    t = float(self.data.time)
    # ...an arm left where its way home was held moves nothing: no rest, but
    # its heading held as it stands (#693b's fourth review: busy, it drifted)
    if self._busy(still=True) or self.falls != self._falls_seen:
      self._moved_t, self._falls_seen = t, self.falls
      return False
    return t - max(self.last_motion_t, self._moved_t) >= HOLD_AFTER_S

  def run(self, routine, name: str = ""):
    return tick.run(self.stepper, routine, name)

  # ---- the physics seam ------------------------------------------------------

  def _before_step(self, command) -> None:
    if self._aside is not None:
      # Making way (#559, `humanoid.way`) beneath whatever routine holds it:
      # its legs to the walker where they are the standing policy's, its
      # posture back at the stand first, as `to_walk_routine` hands them
      # over -- a bow left held (a `spot` cut off) is no stance to walk from
      command = self._aside_command(command, float(self.data.time))
      if any(command) and self.legs == "stand":
        self._walk_stand()
        if not self.stand.settled or not self.reach.waist_home():
          command = STILL
        else:
          self.walker.last_action[:] = 0.0
          self.legs = "walk"
    # ...its odometry told a sideways ask, or a step's walk
    # (`StanceOdometry.sideways`, #837): held through the strides that end it
    # (the walker asked nothing) and ended by ANY other move asked: read off
    # the command here, never cleared by whoever walks next -- a step cut off
    # (a save in it, restored; closed) leaves its legs walking, and neither
    # the drive nor the step aside after it is counted by load
    # (a plain bool: a command of numpy floats made it numpy's, and a save's
    # json.dumps raised on it)
    held = self.odo.sideways and not any(command)
    self.odo.sideways = bool(self.legs == "walk" and (held or self.step_walk
                                                      or abs(command[1]) >= MOTION_EPS))
    self._walk_asked, self._shift_asked = any(command), any(command[:2])
    if self._walk_asked:
      self.last_motion_t = float(self.data.time)
    if any(command) or self.legs == "getup":
      self.went_t = float(self.data.time)
    if self.legs == "getup":
      # Getting up: every joint the get-up policy's, a walk asked meanwhile
      # walks nowhere -- but the waist's, which it knows nothing of: held
      # home, stiff.
      self.reach.hold_waist()
      self.getup.step()
      if self.getup.stood:
        self._stood_up()
      return
    if self.legs == "walk":
      self.walker.ask(*command)
      # ...shown its arms at rest while a hand is carried (#751): read off the
      # reach as it stands, so a restart's or a stand-up's carry is its own
      self.walker.step(carrying=any(self.reach.carried(s) for s in hm.SIDES))
    else:
      if any(command):
        raise RuntimeError("a walk was asked of the standing policy's legs: "
                           "`to_walk_routine` hands them over")
      self.stand.step(self.reach.pace)
    # ...a hand's force off the whole body only on both soles (`Reach.standing`)
    self.reach.standing = self.legs == "stand"
    self.reach.stepping = self.stepping
    self.reach.step()
    if (self.getup is not None and self._steps % self._fall_every == 0
        and self.fall.falling(self.data, self._held_pitch())):
      self._fell()

  @property
  def stance(self) -> tuple[float, float, float]:
    """Where it believes its stance is, (x, y, heading): its pelvis where it
    believes it, less where its legs' encoders put the pelvis over its feet
    (its odometry's model of itself, posed every tick)."""
    x, y, yaw = self.pose
    sm = self.odo.sm
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, sm.d.qpos[3:7])
    syaw = yaw - math.atan2(rot[3], rot[0])
    c, s = math.cos(syaw), math.sin(syaw)
    px, py = float(sm.d.qpos[0]), float(sm.d.qpos[1])
    return x - (c * px - s * py), y - (s * px + c * py), syaw

  @property
  def reckoned(self) -> tuple[float, float, float]:
    """Its stance by its legs' own reckoning (#746): `stance` less every
    correction from outside it -- a scan match, a station's look -- summed
    (`StanceOdometry.corrected`), as a step's walk is measured (`_by_legs`).
    ⚠ NEVER THE PELVIS'S PLACE OVER THE FEET TURNED BY THE SUMMED TURN: the
    odometry moves the pelvis in the believed heading, and so turned, a bow
    read as the feet moving. A turn corrected while a verb runs leaves that
    place turned by it, at most the place times the turn: mm, and 3 cm at the
    widest turn its walls make (10 deg) in the deepest bow. Off the
    odometry's state as it last ticked: nothing read afresh. Under `exact`
    moved as the step's count by height has moved, never the belief's by load
    or by the middle between its soles (`odometry.HeightCount`)."""
    x, y, yaw = self.stance
    c = self.odo.corrected
    if self.odo.exact:
      a = self.odo.count.ahead
      return x - float(c[0]) + float(a[0]), y - float(c[1]) + float(a[1]), yaw - float(c[2])
    return x - float(c[0]), y - float(c[1]), yaw - float(c[2])

  def _held_pitch(self) -> float:
    """The trunk's pitch its legs' policy holds, rad: the standing policy's
    posture (`Reach.held_pitch`), the walker's upright."""
    return self.reach.held_pitch() if self.legs == "stand" else 0.0

  def _fell(self) -> None:
    """The get-up policy takes every joint: the arms' reach is let go, and
    what it saw at its knees forgotten -- no leg counts how a fall moves the
    body (#717)."""
    self.falls += 1
    self.legs = "getup"
    # ...and how its dock faced its station: what turned it is no creep (#837)
    self.plugged_facing = None
    self._ended_turn = None
    self.getup.begin()
    self.knee.forget()
    self.swing.forget()
    self.seen_floor.forget()
    if self.sensors != "lidar":
      # ...and with no LIDAR, what its IMU says of the fall, for the get-up's
      # move (`_open_placing`): when, its heading, and which way it leant; and
      # the walls it remembers say nothing of where it lies now
      self._fallen_at = (float(self.data.time), float(self.pose[2]), self._lean_toward())
      self.known_walls.fell = True

  def _lean_toward(self) -> float | None:
    """Which way its top leans by its IMU, deg in its own frame (0 forward,
    90 its left, -90 its right, +-180 back), or None upright."""
    att = self.stand.trunk.attitude
    if att.tilt() < self.LEVEL_TILT:
      return None
    w, x, y, z = att.q
    return math.degrees(math.atan2(-2.0 * (y * z + w * x), -2.0 * (x * z - w * y)))

  def _wire_draw(self) -> None:
    """A fresh reach's draw-in (#798, `Reach._draw_in`): its way kept off
    another robot ONE look sees as it is judged (#678: `look_round`,
    `keep_out` -- alone, no look at all), and each told to `draw_ins`, as each wait for a
    trunk held down is to `trunk_waits`, each move ended on its toes to `toe_stops`,
    each rise given up before them to `rise_stops`, each closed hand's pull ended as it
    drew the body over them to `drawn_stops`, each lift that left a posture as
    too far to `lifts_near`, each run of ticks an arm was solved again in to
    `solves_again`, each posture ended for a pressed arm to
    `press_stops` and each hand eased as it arrived to `eased_arrivals`."""
    self.reach.others_look = lambda: self.keep_out(self.look_round())
    self.reach.on_draw = self.draw_ins.append
    self.reach.on_trunk_held = self.trunk_waits.append
    self.reach.on_toe_stop = self.toe_stops.append
    self.reach.on_rise_stop = self.rise_stops.append
    self.reach.on_drawn_stop = self.drawn_stops.append
    self.reach.on_press_stop = self.press_stops.append
    self.reach.on_arrival_eased = self.eased_arrivals.append
    self.reach.on_too_far = lambda said: self.lifts_near.append({**said, "up": None, "kept": False})
    self.reach.on_solve_again = self.solves_again.append

  def _stood_up(self) -> None:
    """Stood again: the legs back to the standing policy at the stand, the
    arms to a fresh reach from where they hang, the grippers as they were
    asked (no policy drives them; built afresh, a shut gripper read as
    never shut, #520), what one still holds held as it was taken (`half`,
    `shut_at`, `raised`) -- and, as at boot, its height the stand's over the
    ground it stands on, its planted foot read afresh (its odometry held
    through the get-up, `_after_physics`), the ground's map laid anew. ⚠
    Kept through a fall down the flight, the height was 0.41 m off at the
    foot, past what a frame registers, for good."""
    key = self.noise.name
    self.stand.last_action[:] = 0.0
    self.stand.posture[:] = 0.0
    self.stand.ask(0.0, 0.0)
    grippers, halves, outs = self.reach.grippers, self.reach.halves, self.reach.full_outs
    turned = self.reach.homes_turned
    # ...and a thing the jaws are still shut on is held as it was taken: half
    # a turn round (forgotten, the next reach turned it over), come away, shut
    # at that height. ⚠ `held` reads here as the fall began (no gripper is
    # sampled through a get-up): of a thing that fell out, the first tick ends
    # the height and `raised` (`Reach._grips_held`), and `half` is read only
    # beside `held`
    kept = {s: (self.reach.half[s], self.reach.shut_at[s], self.reach.raised[s])
            for s, g in grippers.items() if g.held()}
    self.reach = Reach(self.model, self.data, self.stand, prefix=self.handle.prefix, key=key)
    for s, (half, shut_at, raised) in kept.items():
      self.reach.half[s], self.reach.shut_at[s], self.reach.raised[s] = half, shut_at, raised
    self.reach.halves, self.reach.full_outs = halves, outs
    self.reach.homes_turned = turned
    self.reach.trunk_view = self.trunk_seen
    self.reach.hand_eased = self.hand_eased
    self._wire_draw()
    self.reach.grippers.update(grippers)
    self.legs = "stand"
    self.odo.z, self.odo.foot, self.odo.count.foot = hm.stand_height(), None, None
    self.knee.forget()
    self.swing.forget()
    self.seen_floor.forget()
    if self.head is not None:
      self.head.forget()
    if self.matcher is not None:
      # ...its heading what its IMU followed of the fall (#690): until a scan
      # fits, its map is searched at every heading
      self.matcher.fell()
    if self.sensors != "lidar":
      self._open_placing()

  def _open_placing(self) -> None:
    """WITH NO LIDAR, UP FROM A FALL (#837 lane C; `mapping.placing`; SimNotes,
    "Placed again after a fall"): the belief moved by the get-up's measured
    move where the get-up was the kind it was measured on (`placing.typical`,
    off its IMU: the seconds since the count, the gyro's turn, the lean at the
    count), and a window opened round where that puts it -- the typical's
    narrow, any other's wide round where the fall began -- in which its frames are fitted
    to the map the fall left, and none laid in, until its second look places it, a
    station fixes it, or the bound (`_placing_step`); none where that map
    holds too little wall round it to fit (`placing.MIN_ON_WALLS`). A second
    fall closes one open and opens it afresh."""
    hung = math.hypot(*self.hung_by) >= placing.HUNG_M
    self._close_placing("fell")
    t, (x, y, th) = float(self.data.time), self.pose
    fell = self._fallen_at
    seconds = t - fell[0] if fell else math.inf
    turn = math.degrees(math.remainder(th - fell[1], math.tau)) if fell else 0.0
    toward = fell[2] if fell else None
    kind = placing.typical(seconds, turn, toward)
    dx, dy = placing.getup_move(fell[1] if fell else th)
    entry = {"t": round(t, 3), "kind": "open", "typical": kind, "seconds": round(seconds, 3),
             "turnDeg": round(turn, 2), "towardDeg": None if toward is None else round(toward, 2),
             "before": [round(x, 4), round(y, 4)], "truth": [round(v, 4) for v in self.true_pose()[:2]]}
    if kind:
      # ...the get-up's own move, as the legs' count is the walk's: no look
      self._set_pose(x + dx, y + dy, th)
    # ...wide too where it had hung by an arm before it fell
    self._open_window(entry, placing.TYPICAL_HALF_M if kind and not hung else placing.WIDE_HALF_M)

  def _hangs(self) -> bool:
    """With no LIDAR, whether it hangs by an arm: its legs walking, an arm's way
    home stopped by what holds it (`Reach.held`), and its trunk pulled off the
    posture its legs hold, further than its map is laid at (`maps`). Its legs
    step on there and are counted, the body with them or not, and its belief
    takes none of it (`_after_physics`). ⚠ An arm held with the trunk upright
    pulls on nothing: that walk is any other's."""
    return (self.sensors != "lidar" and self.legs == "walk"
            and any(self.reach.held(s) for s in hm.SIDES) and not self.maps())

  def _open_hung(self) -> None:
    """UPRIGHT AGAIN AFTER HANGING BY AN ARM (C148; SimNotes, "Hung by an arm"),
    at its first level picture and before that is laid anywhere: its legs
    counted `placing.HUNG_M` or more that its body did not walk, and nothing
    else takes that back. So its place is searched as after a fall that is not
    typical, wide, round where the belief stands. A window open already goes:
    its pictures are from before the pull."""
    hung = math.hypot(*self.hung_by)
    self._close_placing("hung")
    x, y, _ = self.pose
    self._open_window({"t": round(float(self.data.time), 3), "kind": "open", "hungM": round(hung, 3),
                       "before": [round(x, 4), round(y, 4)],
                       "truth": [round(v, 4) for v in self.true_pose()[:2]]}, placing.WIDE_HALF_M)

  def _open_window(self, entry: dict, half_m: float) -> None:
    """A window `half_m` wide either side of the belief as it stands, `entry` its
    line in the log; none over a map with too little wall there to fit."""
    x, y, _ = self.pose
    entry["after"] = [round(x, 4), round(y, 4)]
    win = placing.Window(self.grid, (x, y), half_m, self._walked_here(), t0=float(self.data.time))
    entry["walls"] = win.walls
    self.placing_log.append(entry)
    self.placing = win if win.walls >= placing.MIN_ON_WALLS else None
    self._placing_low = None if self.placing is None else self.low.copy()

  def _walked_here(self) -> float:
    """`walked_m` as the next frame's fold has it with the belief where it is
    (`_count_walk`): a window's metres begin there, and a fit's move of the
    belief moves where they began. ⚠ Counted from `walked_m` itself, the fall's
    turn and the get-up's move were 2 m of its walk."""
    gone = 0.0 if self._walk_from is None else walk_between(self._walk_from, self.pose)
    return self.walked_m + (gone if gone > WALK_GRAIN_M else 0.0)

  def _placing_step(self, points: np.ndarray) -> None:
    """A level frame's wall points into the open window, at the belief; once
    in `FIT_EVERY_S` a fit (`_placing_look`), which moves the belief along each
    way it fixes, and from `placing.AGAIN_M` of walk on the second look before
    it, which ends the window as it is taken; else the bound does. ⚠ BOTH WAYS
    FIXED BEFORE THAT END NO WINDOW: the first walls seen fixed them."""
    win, t = self.placing, float(self._frame_t)
    x, y, th = self.pose
    # ...above the frame's own floor (`placing.above_floor`): above the IMU's
    # level, a get-up's first frames' floor was wall
    wall = placing.above_floor(points, LOW_MIN_Z, LOW_MAX_Z)[:, :2]
    if len(wall):
      c, s = math.cos(th), math.sin(th)
      win.add(np.stack([x + c * wall[:, 0] - s * wall[:, 1], y + s * wall[:, 0] + c * wall[:, 1]], axis=1))
    placed = False
    if win.due(t):
      placed = win.again(self.walked_m) and self._placing_look(t, again=True)
      if not placed and len(win.fixed) < 2:
        self._placing_look(t)
    if placed:
      self._close_placing("placed")
    elif win.ends(self.walked_m):
      self._close_placing("bound")

  def _placing_look(self, t: float, again: bool = False) -> bool:
    """One fit of the open window, and the belief moved along the ways it
    fixes (a `relocated` belief event, as the LIDAR's matcher's): whether it
    fixed any. `again`: the second look (`placing.AGAIN_M`), the belief put
    where it lies from where the window opened, ⚠ both ways at once or not at
    all. A narrow window whose best lies on its edge widens."""
    win, half = self.placing, self.placing.half_m
    x, y, th = self.pose
    fit = win.fit(t, about=(x, y), again=again)
    if fit is None:
      return False
    fixed = [e for e, _, _, f in fit.ways if f]
    if again and len(fixed) < 2:
      fixed = []
    if fixed:
      d = fit.correction()
      if again:
        d, win.fixed = d - win.moved, []
      walked = self._walked_here()
      self._set_pose(x + float(d[0]), y + float(d[1]), th)
      win.placed(d, fixed)
      win.walked0 += self._walked_here() - walked        # ...a jump is no metre walked
      # ⚠ ...and what the window laid at the belief as it was goes: beside the
      # way no floor point clears it, and no plan sees it (`_plan_low`)
      if self._placing_low is not None and np.abs(d).max() > self.grid.resolution / 2:
        self.low[...] = self._placing_low
      self.belief_event("relocated", (x, y, th), inliers=int(fit.n))
    elif fit.edge and win.half_m < placing.WIDE_HALF_M:
      win.widen()
    self.placing_log.append({
      "t": round(t, 3), "kind": "fit", "again": again, "n": int(fit.n), "score": round(float(fit.score), 4),
      "edge": bool(fit.edge), "halfM": half, "widened": win.half_m > half,
      "offset": [round(float(v), 3) for v in fit.offset], "turnDeg": round(math.degrees(fit.turn), 2),
      "ways": [[round(float(e[0]), 3), round(float(e[1]), 3), round(sd, 3), rival, f]
               for e, sd, rival, f in fit.ways],
      "before": [round(x, 4), round(y, 4)], "after": [round(v, 4) for v in self.pose[:2]],
      "truth": [round(v, 4) for v in self.true_pose()[:2]]})
    # ...an instrument's list, bounded: a stand of hours fits once a second
    del self.placing_log[:-PLACING_LOG_MOST]
    return bool(fixed)

  def _end_search(self) -> bool:
    """A WALK THAT GOT NOWHERE FOR `STAGNATION_S` ENDS THE SEARCH for its place,
    and then plans again and goes on (`Navigator.drive_to_routine`; SimNotes,
    "Placed again after a fall"): a wall its map has not is on no plan while the
    window is open (`_plan_low`), so the front stop halts the walk at it and the
    next plan leads into it again. ⚠ Once a search, for it is over then: the
    next stall is the walk's end. ⚠ None as it hangs by an arm or steps aside
    for another robot: no wall halts that walk."""
    if self.placing is None or self.making_way is not None or self._hangs():
      return False
    self._close_placing("stalled")
    return True

  def _close_placing(self, why: str) -> None:
    """The window closed: its frames laid in again from the next -- and the
    planner's layer, which the front stop reads, laid through it at the
    belief the get-up moved, put back as the fall left it (`_placing_low`):
    a line it laid 0.30 m off a wall, and the wall laid again after the fit,
    walled a robot in past the halo escape (c73-headfall). ⚠ But at a walk's
    stall (`_end_search`) it stays as the window laid it, at the belief as it
    stands (a fit that moved that put it back): put back there, the fence that
    halted the walk, 0.5 m ahead, was in neither plan nor front stop -- floor
    seen often takes 8 frames to read as a thing -- and it walked on against
    it. ⚠ And, window or none, what it counted as it hung (`_open_hung`) is
    forgotten with its place put right or its search begun afresh; at the bound
    and at a stall it is not: nobody has."""
    if why not in ("bound", "stalled"):
      self.hung_by[:] = 0.0
    if why in ("station", "forgotten", "warped") and self.known_walls is not None:
      # ...and the walls it remembers, read by the belief that goes. ⚠ At a
      # station's fix it agreed with too: after a fall they speak again only so
      self.known_walls.clear()
    if self.placing is None:
      return
    self.placing_log.append({"t": round(float(self.data.time), 3), "kind": "close", "why": why,
                             "fixed": len(self.placing.fixed),
                             "truth": [round(v, 4) for v in self.true_pose()[:2]],
                             "belief": [round(v, 4) for v in self.pose[:2]]})
    self.placing = None
    if self._placing_low is not None and why != "stalled":
      self.low[...] = self._placing_low
    self._placing_low = None

  def forget_map(self) -> None:
    """`Navigator.forget_map`, and a placing window with it: the map it
    fitted to is gone (a station's fix, a stand-up, a true death)."""
    self._close_placing("forgotten")
    super().forget_map()

  def keep_map(self) -> dict:
    """With no LIDAR (#837), a dock's fix that moved the belief and keeps
    the map (`HumanoidBody._fix_at`, `fix_keeps` not `drop`) leaves it, and
    the places on it, as they lie: the belief moves and the map stays --
    under `floor` its floor alone (`KEPT_FLOOR`), every wall and the low
    layer's back to unseen: a wall the old belief laid and one the new lays
    shut a door between them. What it kept, for an instrument
    (`map_kept`)."""
    if self.fix_keeps == "floor":
      np.clip(self.grid.grid, KEPT_FLOOR, 0.0, out=self.grid.grid)
      np.clip(self.low, KEPT_FLOOR, 0.0, out=self.low)
      self.wall_walk[...] = -np.inf
    self.map_kept = {"how": self.fix_keeps, "cells": int((self.grid.grid > OCC_THRESH).sum())}
    return self.map_kept

  def _after_physics(self) -> None:
    # The reckoning first: the scan lays its frame through it. ⚠ NONE WHILE
    # THE GET-UP HAS THE LEGS (#572): no foot is planted under a body
    # tumbling and rising, and followed through it a fall walked the belief
    # 1.7-2.1 m in flights and Luca's 3.7 m live, past the wide search's 2.
    # Held, it is off by what the fall moved the body, a metre or so, which
    # the matcher's searches take back.
    if self._steps % self._odo_every == 0:
      if self.legs != "getup":
        q, _, tau = self.stand.joints.read(self.data)
        was = self.odo.x, self.odo.y
        self.odo.step(q, self.stand.trunk.gravity(), tau)
        if self._hangs():
          # ...taken back, as its place put right by what holds it: the belief
          # stays, and a walk ends "stalled" on it (`STAGNATION_S`)
          dx, dy = self.odo.x - was[0], self.odo.y - was[1]
          self.hung_by += (dx, dy)
          self.hung_s += self._odo_every * self.model.opt.timestep
          self.odo.correct(*was, self.odo.yaw)
          self._no_jump(-dx, -dy)
          if math.hypot(*self.hung_by) >= placing.HUNG_M:
            self.known_walls.fell = True      # ...nor of where it was pulled to
      self._leave_ended_turn(self._read_planted())
    if self.head is not None:
      self.head.step()
    if self.sight is not None:
      # ...nothing seen while the get-up policy has every joint: no arm's
      # loop poses its model of itself, so no picture can be placed
      self.sight.step(float(self.data.time), sees=self.legs != "getup")
    if self.eye is not None:
      # ...the colour cameras at EVERY physics step of every robot, booked or
      # not (a capture or a delivery waits for no routine; the second robot's
      # call in a step does nothing), before the hooks a save is taken in
      self.eye.step(float(self.data.time))
    if self.face_hold is not None:
      # ...before the hooks a save is taken in, off the frame the step before
      # this one took: a restore's first step says what this one would have
      self._hold_step()
    self._steps += 1
    self._on_step()

  def _read_planted(self) -> bool:
    """One of the odometry's ticks, read by #740's rule (#803): whether both
    soles read planted over its last `PLANTED_S`, returned, and counted where not
    (`unplanted`) -- and a tick the get-up holds the legs, which the
    odometry takes no reading of, empties the window and counts: a body
    tumbling and rising reads nothing planted, nor its first 0.1 s back on
    its feet."""
    if self.legs == "getup":
      self.planted.window.clear()
      planted = False
    else:
      planted = self.planted.read(self.odo.apart, self.odo.spread)
    if not planted:
      self.unplanted += 1
    return planted

  # ---- whose legs ------------------------------------------------------------

  def _getup_routine(self):
    """Held still while a fall's get-up has the legs, until it stands. ⚠
    Unheld, a walk asked of a body that fell with its arms home found them
    at rest and the posture settled, and took the legs off the floor. ⚠ No
    budget of its own: a body that cannot stand is the lifecycle's `stuck`
    death after `stuck_after_s`, whose stand-up closes the routine, and
    where nothing dies the same clock ends the run (`lifecycle.Stuck`,
    #684); a script with no lifecycle bounds its own run."""
    while self.legs == "getup":
      yield from self._booked_routine(STILL)

  def let_go_routine(self, sides: Iterable[str]) -> tick.Routine:
    """Each of `sides`' grippers its own command has not open
    (`Gripper.opened`) opened, and `GRIP_S` given to the jaws standing
    still, before an arm is sent home: True, or False the step a fall comes
    (#669). ⚠ WHATEVER IT SAYS IT HOLDS: shut on a door's lever that read
    nothing held, an arm sent home levered the trunk into the counter. A
    hand let go carries nothing: its way home is its rest (#682)."""
    sides = list(sides)
    for s in sides:
      self.reach.drop_carry(s)
    shut = [self.reach.grippers[s] for s in sides if not self.reach.grippers[s].opened()]
    if not shut:
      return True
    falls = self.falls
    for g in shut:
      g.open()
    for _ in range(int(round(GRIP_S / self.model.opt.timestep))):
      yield from self._nav_routine(0.0, 0.0)
      if self.falls != falls:
        return False
    return True

  def carries(self) -> dict[str, np.ndarray]:
    """What a walk's hand-over would carry (#682): by side, each arm whose
    gripper says it holds something and that is out at a pose of its own
    (`Reach.out`, which its lift tests) or carried already, and the carry
    pose it is taken to -- the one it is held at, carried, else its own
    (`Reach.carry_pose`). An arm on its way anywhere else, or walked joint by
    joint, is none: nothing has shown that what it holds comes away. Nothing
    moves, and no joint is read."""
    out = {}
    for s in hm.SIDES:
      if not self.reach.grippers[s].held():
        continue
      if self.reach.carried(s):
        out[s] = self.reach.carry_q[s].copy()
      elif self.reach.out(s):
        out[s] = self.reach.carry_pose(s)
    return out

  def to_walk_routine(self):
    """The legs to the walking policy: the arms home and the posture back to
    the stand first, the waist home (the walking policy knows no waist),
    then handed over -- ⚠ an arm that is out letting go first, as a
    withdraw's does (`let_go_routine`, #669) -- ⚠ BUT ONE WHOSE GRIPPER
    SAYS IT HOLDS SOMETHING IS CARRIED (#682; Ben, 2026-11-12): out along
    its line, then to its carry pose (`Reach.CARRY_POSE`, `carries`) its
    judged way, its gripper as it is, and held there through the walk, the
    trunk carrying it -- never walked where the reach left it (over a
    table's top, walk2 fell in 16 of 37) -- ⚠ ONLY ONCE IT HAS COME AWAY:
    lifted first, what does not come (held fast) is let go, as a hand that
    holds nothing is (`_lift_routine`) -- ⚠ and waiting first,
    `ARM_WAIT_S` at most, while every way home, or to its carry pose, it
    has would meet another robot's body (`_arms_wait_routine`, #678): its
    way then judged against the robot as its last look saw it. ⚠ A fall as
    they came home went to the walker if its step was the one that settled
    them (#520): the get-up stands it first."""
    yield from self._getup_routine()
    if self.legs == "walk":
      return
    self._handing_over = True
    try:
      carry = self.carries()
      if carry:
        carry = yield from self._lift_routine(carry)
      for s in hm.SIDES:
        if s in carry:
          self.reach.carry_q[s] = carry[s]
      yield from self._arms_wait_routine()
      yield from self._getup_routine()
      if not (yield from self.let_go_routine([s for s in hm.SIDES if s not in carry
                                               and self.reach.phase[s] != "rest"])):
        yield from self._getup_routine()
      for s in hm.SIDES:
        # ...a way home held where it would tip the body over
        # (`Reach._shoved`), the walk going on with it held (`armHeld`)
        if self.reach.phase[s] != "rest" and not self.reach.carried(s):
          self.reach.retreat(s)
      # ...the stand asked as each arm sets off home, by its own way
      # (`Reach._go_home`, #693: off the stand, one with none of it ahead
      # once its command is home), and the trunk waited on still there,
      # `STAND_BACK_S` at most
      if all(p in NOT_OUT for p in self.reach.phase.values()):
        self.reach.hold_posture(0.0, 0.0)
        self.reach.posture_must = True           # (`_walk_stand`)
      # ...each arm's way home over by its drivers -- home, or held where
      # something holds it (`Reach.HELD_S`, #693's family: read home by its
      # command alone, a walk walked a jaw on a counter's top), which the walk
      # carries as it is, pressing on nothing, and says so (`Body.arm_held`)
      waist_waited = 0.0
      while (any(p not in AT_EASE for p in self.reach.phase.values())
             or not all(self.reach.home_over(s) for s in hm.SIDES) or self.reach.posture.any()
             or not self.stand.settled or not self.reach.waist_home()):
        at_ease = (all(p in AT_EASE for p in self.reach.phase.values())
                   and all(self.reach.home_over(s) for s in hm.SIDES))
        # ...and the waist an arm left held kept turned (#785's option 1)
        # taken home now, every arm at ease and its way home over: neither the
        # walker nor the get-up knows it, and nothing else asks it -- unasked,
        # an arm held again on its way home here kept the hand-over waiting
        # for good -- and what is left of a stand a press ended on that way
        if at_ease:
          self._walk_stand()
        # ...and waited on, with the stand's settle, `STAND_BACK_S` at most
        # once every arm is at ease and its way home over (a terminal loop's
        # budget; both take 2.2 s at most): a waist its driver never reads
        # home -- an arm held against something turning it back -- or a
        # settle that never holds would keep the hand-over, a charge's walk
        # too, for good; the walker takes the legs with the waist commanded
        # home, after the posture's own wait below. ⚠ Never while the get-up
        # has the legs: its reach's phases unread there, a get-up past the
        # budget spent it, and the walker took the legs the step it stood
        # ...and it stands still while the ramps do for a held trunk
        # (`_trunk_held_step`), as the posture's own wait below does
        still = self._trunk_held_step()
        if not at_ease or self.legs == "getup":
          waist_waited = 0.0
        elif not still:
          waist_waited += self.model.opt.timestep
        if waist_waited >= STAND_BACK_S:
          break
        yield from self._booked_routine(STILL)
      left = int(round(STAND_BACK_S / self.model.opt.timestep))
      # ...a fall in it is the get-up's, waited out below
      while left > 0 and self.legs != "getup" and not self.reach._posture_held():
        left -= not self._trunk_held_step()
        yield from self._booked_routine(STILL)
    finally:
      self.reach.keep_out = []
      # ...what it sent the arms is no program's (`_leave_ended_turn`)
      self._handing_over = False
      if self._ended_turn is not None:
        self._ended_turn["sent"] = self._sent()
    yield from self._getup_routine()
    self.walker.last_action[:] = 0.0
    self.legs = "walk"

  def _walk_stand(self) -> None:
    """The walker's stand: asked where any of the posture is left, and from
    now ended by no press (`Reach._press_stops`) -- a posture ended reads as
    settled, and the walker would take a bowed body."""
    if self.reach.posture.any():
      self.reach.hold_posture(0.0, 0.0)
    self.reach.posture_must = True

  def _trunk_held_step(self) -> bool:
    """Whether the ramps stand still this step of a hand-over's wait for a
    held trunk (`reach.TRUNK_HELD_S`): no budget of the wait's counts it, nor
    a walk's or a step's own clocks (`held_s`) -- counted there, a drive read
    "stalled" before its first stride."""
    held = self.legs != "getup" and self.reach.trunk_held
    if held:
      self.held_s += self.model.opt.timestep
    return held

  def _lift_routine(self, carry: dict) -> tick.Routine:
    """A carry's first move (`CARRY_LIFT_M`, #682): each hand of `carry` that
    is out at a pose of its own (`Reach.out`; one carried already came away
    before) pulled straight up, holding its line and turn, all at once, and
    waited on. Returns `carry` less every hand whose lift did not go its
    distance (`_came_away`) -- held fast, its grip lost, or a fall -- which a
    walk lets go. ⚠ THE BODY STANDS NO LOWER, BOWS NO DEEPER AND TURNS NO
    FURTHER FROM SQUARE than the posture asked as the lift began, past
    `reach.LIFT_NEAR` (SimNotes, "The lift that bowed the body"): read once,
    before any hand's pull takes one; a lift that left one so is marked
    (`lifts_near`)."""
    lifting = [s for s in carry if self.reach.out(s)]
    began, marked = tuple(float(v) for v in self.reach.posture), len(self.lifts_near)
    for s in lifting:
      self.reach.pull(s, (0.0, 0.0, 1.0), CARRY_LIFT_N, CARRY_LIFT_M, give=False,
                      near_to=began)
    falls, t0 = self.falls, float(self.data.time)
    while any(self.reach.phase[s] == "carry" for s in lifting) and self.falls == falls:
      if float(self.data.time) - t0 >= CARRY_LIFT_S:
        # ...a lift that will not end, ended where the hand is: come away only
        # where it rose its distance (`_came_away`)
        for s in lifting:
          self.reach.stop(s, "out of time")
        break
      yield from self._booked_routine(STILL)
    if self.falls != falls:
      return {}
    kept = {s: q for s, q in carry.items() if s not in lifting or self._came_away(s)}
    for m in self.lifts_near[marked:]:
      m["up"], m["kept"] = (self.reach.report[m["hand"]] or {}).get("went"), m["hand"] in kept
    return kept

  def _came_away(self, side: str) -> bool:
    """Whether `side`'s lift (`_lift_routine`) went its distance: its pull
    read "distance" -- or, whatever word ended it, its own reading of the
    hand's rise (its report's `went`, off its senses) reached `CARRY_LIFT_M`
    with its gripper still reading held (#806). ⚠ THE WORD IS NOT THE
    DISTANCE: a pull whose arm's solve misses by more than `reach.BLOCKED_M`
    ends before it reads its distance, and one whose posture is still coming
    runs on to `CARRY_LIFT_S` -- read off the word, four cups on the pass's
    bar that rose 6.8-7.1 cm were let go at that bound and fell. ⚠ THE RISE,
    NEVER `moved`, which counts the hand's drift across its line: a door's
    lever lifted with the door open moved 2.6 cm, rose 0.8 and ran to the
    bound. ⚠ OR IT HAD COME AWAY BEFORE, AND NOTHING HELD IT BACK NOW (#837;
    SimNotes, "A lift that finds no way up"): its gripper still held, a
    procedure's own pull had raised it since the gripper shut
    (`Reach.raised`), and the lift, not itself ended "held fast", ended with
    less force on the hand than one held fast reads (`Reach.pushed`). ⚠ EACH
    ALONE IS WRONG: a lift with no way up never pushes on a handle either; a
    lever let up from held down rises its 2 cm. ⚠ THE WHOLE FORCE, NEVER ITS
    UPWARD PART: a chest's lid raised by its knob hung on the hand with 17.3
    N, 0.2-0.7 of it up. Each such hand is marked (`lifts_kept`)."""
    rep = self.reach.report[side] or {}
    if rep.get("why") == "distance":
      return True
    if not self.reach.grippers[side].held():
      return False
    if float(rep.get("went") or 0.0) >= CARRY_LIFT_M:
      return True
    if rep.get("why") == "held fast":
      return False
    push = self.reach.pushed(side) if self.reach.raised[side] else None
    if push is None or push >= FAST_SHARE * CARRY_LIFT_N:
      return False
    self.lifts_kept.append({"t": round(float(self.data.time), 3), "hand": side,
                            "pushN": round(push, 2), "why": rep.get("why"), "went": rep.get("went")})
    return True

  def _arms_wait_routine(self, sides=hm.SIDES, nav: bool = True):
    """The loop's own move home for `sides`' arms that are out -- a walk's
    hand-over, a release no verb asked for (#678): while some arm out could
    come home by no way that keeps off a robot its look sees
    (`Reach.home_clear`), waited for (`arm_wait_routine`; `nav`, the walk's
    bookkeeping each step, as a hand-over's own). Leaves the reach keeping
    off the robots its last look placed (`Reach.keep_out`): the way home is
    judged against them -- the first that keeps clear or, waited out, the
    one that comes least near (`Reach._kept_off`)."""
    # ...an arm held at its carry pose already goes nowhere (#682)
    out = [s for s in sides if self.reach.phase[s] != "rest" and not self.reach.carried(s)]
    self.reach.keep_out = []
    if not out or not self.others:
      return

    def clear() -> bool:
      self.reach.keep_out = self.keep_out(self.look_round())
      return all(self.reach.home_clear(s) for s in out)
    t0 = float(self.data.time)
    yield from self.arm_wait_routine(clear, out, "home", nav)
    # ...stood still for no walk: a walk counts none of it (`held_s`)
    self.held_s += float(self.data.time) - t0

  def arm_wait_routine(self, clear, sides, move: str, nav: bool = False):
    """THE LOOP'S OWN ARM WAITS FOR ITS WAY (#678; Ben, 2026-11-12: the
    verbs refuse, the loop's waits): `clear()` asked now and every
    `ARM_LOOK_S`, the body held still meanwhile -- never asked aside
    (`arm_waiting`: standing still with no hand out, a reach's wait would
    rest, and a robot resting is walked off) -- until it says yes, a fall,
    or `ARM_WAIT_S` has gone by. Returns "clear", "fell" or "waited", the
    wait kept in `arm_waits` where it took any time."""
    t0, falls, why = float(self.data.time), self.falls, "waited"
    self.arm_waiting = True
    try:
      while True:
        if clear():
          why = "clear"
          break
        if float(self.data.time) - t0 >= ARM_WAIT_S:
          break
        for _ in range(int(round(ARM_LOOK_S / self.model.opt.timestep))):
          if nav:
            yield from self._booked_routine(STILL)
          else:
            yield STILL
          if self.falls != falls:
            break
        if self.falls != falls:
          why = "fell"
          break
    finally:
      self.arm_waiting = False
    if float(self.data.time) > t0 or why != "clear":
      self.arm_waits.append({"t": round(t0, 3), "s": round(float(self.data.time) - t0, 3),
                             "sides": list(sides), "move": move, "why": why})
    return why

  def look_round(self) -> frozenset[str]:
    """ONE SCAN AT A HAND'S MOVE'S START (#678; Ben, 2026-11-12): its
    LIDAR's band now, its sighting recorded as every scan's is
    (`Navigator._scan_step`: the returns off another robot, `peer_returns`,
    and whom they came off, `seen_t`) -- never into the map nor the front
    stop. Standing still, its LIDAR takes none of its own (#670), and a
    hand's way keeps off only a robot one sees (with no LIDAR, one its track
    is sure of too: `keep_out`). Returns whom this scan saw,
    by root -- none, scanning nothing, with no other robot about
    (`others`): alone, a flight is what it was, bit for bit."""
    if not self.others:
      return frozenset()
    t = float(self.data.time)
    if self._looked is not None and self._looked[0] == t:
      # ...once an instant: a walk verb's look and its hand-over's are one
      return self._looked[1]
    if self.sensors != "lidar":
      # ...with no LIDAR, its D435's newest frame, one taken now where the
      # last is a period old: whom its cone saw (`_camera_sighted`), and
      # where it saw a body it named nobody (`unnamed_seen`)
      frame = self.latest_depth()
      roots = (frozenset() if frame is None else
               self._camera_sighted(frame, float(self._frame_t)))
      u = self.unnamed_seen
      self._looked = (t, roots, () if frame is None or u is None or u[0] != self._frame_t else tuple(u[1]))
      return roots
    scan = self._scan()
    self._sighted(scan, t)
    self._looked = (t, frozenset(scan.peer_roots), ())
    return self._looked[1]

  def _camera_sighted(self, frame: DepthFrame, t: float) -> frozenset[str]:
    """With no LIDAR (#837), whom one D435 frame saw and where, kept as a
    scan's sighting is (`Navigator._sighted`): each other robot with points
    in it by its root (`seen_t`), the frame's time (`scanned_t`) and those
    points flattened from its pelvis (`peer_returns`) -- ⚠ AS THE CAMERA
    FOUND IT (`_found_peers`, by root; one kept off unseen, root "", is
    nobody seen), never the sim's word for whose body a ray met; never a
    head-height reading (`over_returns`). Returns the roots seen."""
    peers = frame.peers
    roots = (frozenset() if not len(peers) else frozenset(str(r) for r in frame.peer_roots if r)
             if len(frame.peer_roots) else
             frozenset(self.peer_root_of[int(g)] for g in np.unique(frame.peer_geoms)
                       if int(g) in self.peer_root_of))
    self.peer_returns = (t, np.arctan2(peers[:, 1], peers[:, 0]) if len(peers) else np.zeros(0),
                         np.hypot(peers[:, 0], peers[:, 1]) if len(peers) else np.zeros(0))
    self.scanned_t = t
    for root in roots:
      self.seen_t[root] = t
    return roots

  def look_scan(self) -> None:
    """A scan where it stands, for a step's walk or a look's bow to read
    (#717; `HumanoidBody._Room`, `bow_room`): its returns at the head's
    height (`over_returns`) and another robot's (`look_peers`) alone, never
    into the map, the matcher, the front stop nor whom it saw -- ⚠ ITS NOISE
    A STREAM OF ITS OWN (`_look_rngs`): drawn from the LIDAR's, every scan
    after it drew otherwise, and a flight the rules never stopped flew
    another flight. With no LIDAR, the safety net's cast (`net`), where one
    runs; else its D435's look (`_camera_look`)."""
    if self.sensors != "lidar" and not self.net:
      self._camera_look()
      return
    if self.net:
      scan = self._judge_scan()
    else:
      lidar = self.lidar
      rngs = lidar.rng, lidar.peer_rng
      lidar.rng, lidar.peer_rng = self._look_rngs
      try:
        scan = self._scan()
      finally:
        lidar.rng, lidar.peer_rng = rngs
    t = float(self.data.time)
    self.over_returns = (t, scan.over_angles, scan.over_ranges, scan.origin)
    self.look_peers = (t, scan.peer_angles, scan.peer_ranges)

  def _camera_look(self) -> None:
    """WITH NO LIDAR A STEP AND A BOW LOOK FIRST (#837; `HumanoidBody._unseen`):
    one D435 frame taken where it stands, now -- ⚠ ON THE LOOK'S OWN NOISE
    (`_look_rngs`, as the LIDAR's look scan), so a look draws nothing another
    frame reads -- kept as a picture with where the camera stood and how it
    faced in its level frame (`look_picture`, the step's corridor reads it);
    into its knees' and arms' memories where it stands level on its feet (the
    planner's layer keeps its own frames); its head's height from what the
    memory then holds (`_camera_over`), and another robot's points from this
    frame (`look_peers`), laid from its head as the LIDAR's were."""
    t = float(self.data.time)
    joints = self.waist_read()
    cam = self.depth
    rngs = cam.rng, cam.peer_rng
    cam.rng, cam.peer_rng = self._look_rngs
    try:
      frame = self._levelled(cam.frame(self.data, joints))
    finally:
      cam.rng, cam.peer_rng = rngs
    # ...the other robot found in it as in every frame (`_found_peers`), its
    # tracks taught by the periodic frames alone (one instant, one lesson)
    frame = self._found_peers(frame, t, quiet=True)
    # ...what a hand holds no point of it, as in every frame (#682): its own
    # points ended the corridor's check short of what lies past it (#837's review)
    points = _held_out(frame.points, self._held_drop(HELD_DEPTH_M))
    # ...and whether its memories kept it: a step's walk stops on what they
    # hold (`_Room`), so a look they did not keep lets none go -- the walk is
    # asked of its memory of the floor instead, and stops at what that look
    # shows (`_walk_routine`, `look_shows`)
    self.look_folded = self.legs != "getup" and self.level()
    points, z, doubt = self._floor_out(points, frame.z, level=self.look_folded)
    self.look_picture = self._picture(z, points, cam, joints)
    self.look_t = t
    if self.look_folded:
      facing = float(self.odo.sm.q[self.odo.sm.waist][0])
      self.knee.fold(points, t, self.pose, self.odo.corrected, facing=facing, doubt=doubt)
      self.swing.fold(points, t, self.pose, self.odo.corrected, facing=facing, doubt=doubt)
      self.seen_floor.fold(self.look_picture, t, self.pose, self.odo.corrected, doubt=doubt)
    # ...one in doubt is nothing in its way: no memory stops the walk at it,
    # so the look must ask the floor beyond it (`unseen_along`)
    if doubt is not None:
      self.look_picture = dataclasses.replace(self.look_picture, points=points[~doubt])
    self._camera_over(t)
    ox, oy = self.head_origin()
    q = frame.peers[:, :2] - (ox, oy) if len(frame.peers) else np.zeros((0, 2))
    self.look_peers = (t, np.arctan2(q[:, 1], q[:, 0]), np.hypot(q[:, 0], q[:, 1]))

  def look_shows(self) -> dict[str, np.ndarray]:
    """What the look it took this instant (`_camera_look`) shows that a step
    keeps off, one its memories did not keep (`look_folded`): as they would
    have kept it -- within `KNEE_M`, one a cell, nothing a hand holds nor any
    point in doubt -- its points at its knees' height (`low`) and from
    `OVER_SEEN_Z` up (`high`, and of those the ones at `OVER_Z` and up,
    `tall`: `_camera_over`), on the floor plan of its believed world. Read by
    the walk let go past that look alone, which stops short of it
    (`HumanoidBody._Room`): ⚠ no memory of it is made, so no other step, no
    bow, no arm and no map is told of it."""
    knee, arms = KneeMemory(), ArmsMemory()
    for memory in (knee, arms):
      memory.fold(self.look_picture.points, self.look_t, self.pose, self.odo.corrected)
    high = arms.pts[arms.pts[:, 2] >= OVER_SEEN_Z]
    return {"low": knee.pts, "high": high[:, :2], "tall": high[high[:, 2] >= OVER_Z, :2]}

  def _floor_out(self, points: np.ndarray, z: np.ndarray,
                 level: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """A levelled frame's `points` and depths `z` as its knees', arms' and
    floor memories and a step's look read them (`FloorShare`; as they are
    where it has none), and which of the points are in doubt (`None` where it
    has none), a `level` frame teaching it first. ⚠ Once a frame,
    before every fold, and theirs alone: the map, the layer, the walls'
    heading, whom it saw and the hands' measuring read the picture as it is."""
    share = self.floor_share
    if share is None:
      return points, z, None
    eye, axis = self._eye_axis()
    if level:
      share.learn(points, float(eye[2]))
    points, doubt = share.read(points, eye, axis, self.depth.noise_k)
    return points, z / (1.0 + share.out), doubt

  def _picture(self, z: np.ndarray, points: np.ndarray, cam: DepthCamera, joints: dict) -> DepthPicture:
    """A depth frame `z` and its `points` from camera `cam`, laid in its
    level frame: where the camera stands and how it faces as its trunk and
    the waist's `joints` read now."""
    pos, mat = cam.mount.pose(joints if cam.mount.joints else None)
    level = self.stand.trunk.attitude.level()
    eye = level @ pos
    eye[2] += float(self.odo.sm.d.qpos[2])
    return DepthPicture(z=z, points=points, eye=eye, turn=level @ mat, focal=cam.focal_px,
                        near=cam.min_z, reach=cam.max_z, noise_k=cam.noise_k)

  def _camera_over(self, t: float) -> None:
    """WITH NO LIDAR, WHAT STANDS AT ITS HEAD'S HEIGHT IS WHAT ITS D435 HAS SEEN
    REACH `OVER_SEEN_Z` (#837; `HumanoidBody._Room`, `bow_room`): its arms'
    memory's voxels there and up (`ArmsMemory`: 60 s, within 1.5 m, placed by
    its belief, what a frame sees afresh replacing it) -- ⚠ REMEMBERED: it sees
    `OVER_Z` and up only from 0.19 m to about 1.1 m ahead of its camera and
    never above its own 1.26 m, so up close what it saw walking in is all it
    has, as its knees' rule says -- laid from its head (`head_origin`), as
    `over_returns`, at time `t`; and which of them stood at `OVER_Z` and up, the
    LIDAR's number, which a step judges from a start of its own (`over_tall`,
    `HumanoidBody._Room._head_stops`)."""
    pts = self.swing.near(self.pose, self.odo.corrected)
    pts = pts[pts[:, 2] >= OVER_SEEN_Z] if len(pts) else np.zeros((0, 3))
    ox, oy = self.head_origin()
    q = pts[:, :2] - (ox, oy)
    self.over_returns = (t, np.arctan2(q[:, 1], q[:, 0]), np.hypot(q[:, 0], q[:, 1]), (ox, oy))
    self.over_tall = (t, pts[:, 2] >= OVER_Z)

  def tall_seen(self) -> np.ndarray:
    """Which of `over_returns` its D435 saw at `OVER_Z` and up (a step's
    `_head_stops`, and a row's `Body.head_kept`): every one where that was not
    kept of them (a save carries `over_returns` alone), until its next frame."""
    seen, tall = self.over_returns, self.over_tall
    if tall is None or tall[0] != seen[0] or len(tall[1]) != len(seen[1]):
      return np.ones(len(seen[1]), dtype=bool)
    return tall[1]

  def head_origin(self) -> tuple[float, float]:
    """Where its head stands on the floor plan, m from its pelvis along its
    heading: `lidar_z` up its trunk through its IMU's tilt, where its LIDAR's
    rays began (the waist turns it where it is) -- what a step keeps
    `STEP_WALL_M` off and a look's bow is judged from."""
    p = self.stand.trunk.attitude.level() @ np.array([0.0, 0.0, hm.CHOSEN.lidar_z])
    return float(p[0]), float(p[1])

  def keep_out(self, seen) -> list[tuple[float, float]]:
    """What a hand's way keeps off (#678): each other robot its LIDAR saw
    (`seen`, by root: a look, `look_round`) standing within `ARMS_NEAR_M`
    of its stance's middle, that robot's soles' middle in the stance frame,
    placed as `others` places one seen (#675: at its body, through this
    robot's own pose error) -- ⚠ NEVER WHERE IT SAYS IT IS: at the counter
    its word lay 0.49 m from its body at the median, 1.13 m at the 90th
    percentile, and one unseen is kept off nowhere. Not one down or dead:
    it lies on the floor under the arms' work, and the walks' wider disc
    keeps the feet off it. ⚠ WITH NO LIDAR THE LOOK IS ONE PICTURE, AHEAD,
    and one standing beside or behind is kept off where its track places
    it, as its walks and steps keep off it, while that place is sure
    (`PeerTrack.sure`, `peers.ARMS_PLACE_WALK_M`): kept off nowhere, an arm
    lay on the hand of the robot beside it until that one fell. One never
    placed, or not since a jump, a fall or a longer walk, still is: a place
    that far off refuses more good reaches than it saves. ⚠ AND EVERY BODY
    THIS INSTANT'S LOOK FOUND AND NAMED NOBODY (`look_round`,
    `unnamed_seen`), where the camera saw it: one first seen in the look
    holds no three frames, and no arm kept off it (#837 lane B's review); of
    two bodies alike in one gate, both -- furniture kept off is no harm,
    named it teaches wrong; and a robot plugged in, or one a fresh track
    places that the look missed, where its points were kept off: at its word
    as this robot places it."""
    look = self._looked
    unnamed = look[2] if look is not None and look[0] == float(self.data.time) else ()
    if self.sensors != "lidar":
      seen = {*seen, *(r for r, track in self.peer_tracks.items() if track.sure(self.walked_m))}
    if not seen and not unnamed:
      return []
    sx, sy, syaw = self._stance_frame()
    c, s = math.cos(syaw), math.sin(syaw)
    out = []
    places = [(b.x, b.y) for b in self._bodies() if b.root in seen and not (b.down or b.dead)]
    for px, py in [*places, *unnamed]:
      dx, dy = px - sx, py - sy
      x, y = c * dx + s * dy, c * dy - s * dx
      if math.hypot(x, y) <= ARMS_NEAR_M:
        out.append((x, y))
    return out

  def to_stand_routine(self, getup: bool = True):
    """The legs to the standing policy: the walking one held still
    `SETTLE_S` first, its stride settled, then handed over -- ⚠ ONLY ONCE
    ITS SOLES HAVE BOTH READ PLANTED `PLANTED_S` RUNNING (#740;
    `odometry.PlantedRun`, its legs' reckoning), held on for it
    `SETTLE_MORE_S` at most: handed over as the settle ended, a sole coming
    down from the walker's last step unloading and lifting again, the
    standing policy let the robot fall forward. Returns True where they
    did, False where the bound ran out first (handed over all the same),
    None where it handed nothing over. ⚠ A fall while it settles is the
    get-up's until it stands (#520): at the settle's end the legs went to
    the standing policy whatever had happened in it -- or, `getup` False, a
    get-up under way or begun as it settles ends it there, for a caller a
    fall ends at once (`Body.release_routine`). ⚠ It ends a step aside
    under way (#559), and one asked as it settles (#668): the aside walked
    the settle's STILL steps, and the legs went to the standing policy
    mid-stride."""
    if getup:
      yield from self._getup_routine()
    if self._aside is not None:
      self._end_aside("its own move", STILL)
    if self.legs == "stand":
      return None
    dt = self.model.opt.timestep
    least, most = int(round(SETTLE_S / dt)), int(round((SETTLE_S + SETTLE_MORE_S) / dt))
    run, planted = PlantedRun(int(round(PLANTED_S / dt))), False
    for k in range(most):
      if self.legs != "walk" or (k >= least and planted):
        break
      if self._aside is not None:
        self._end_aside("its own move", STILL)
      yield from self._booked_routine(STILL)
      planted = run.read(self.odo.apart, self.odo.spread)
    if self.legs != "walk":
      if getup:
        yield from self._getup_routine()
      return None
    self.stand.last_action[:] = 0.0
    self.stand.posture[:] = 0.0
    self.legs = "stand"
    return planted

  # ---- the drive -------------------------------------------------------------

  def _nav_routine(self, v: float, w: float):
    yield from self._twist_routine(v, 0.0, w)

  def _twist_routine(self, vx: float, vy: float, w: float):
    """One physics step at a velocity, as the walking policy walks it --
    the legs handed to it first if they were the standing one's."""
    cmd = command_for(vx, vy, w)
    if cmd != STILL and self.legs != "walk":
      yield from self.to_walk_routine()
    yield from self._booked_routine(cmd)

  def travel_routine(self, distance: float, v: float):
    """`distance` of believed travel along its heading at `v` (negative
    backs up): "arrived", or "timeout" at twice the time it should take."""
    x0, y0, _ = self.pose
    speed = max(abs(v), V_MIN)
    budget = 2 * abs(distance) / speed
    t0 = float(self.data.time)
    while math.hypot(self.pose[0] - x0, self.pose[1] - y0) < abs(distance):
      if float(self.data.time) - t0 > budget:
        return "timeout"
      yield from self._twist_routine(math.copysign(speed, distance), 0.0, 0.0)
    return "arrived"

  def _build_drivers(self, stand: StandPolicy | None, walk: StandPolicy | None) -> None:
    """Its policies' drivers, its senses and its reckoning, where the body
    stands now: the IMU's filter from the boot's orientation, the odometry
    at the pelvis, and -- for a walker that sees the ground -- the scan."""
    model, data, handle = self.model, self.data, self.handle
    key = self.noise.name
    self.stand = StandDriver(model, data, stand, prefix=handle.prefix, key=key)
    walk = walk or StandPolicy(WALK_NPZ)
    att = self.stand.trunk.attitude
    self.head = None
    if "height_scan" in walk.observation_names:
      self.head = HeadScan(model, data, handle,
                           belief=lambda: (self.odo.x, self.odo.y, self.odo.z, self.odo.yaw),
                           level=att.level, correct=self._height_drifted, period=DEPTH_PERIOD,
                           seed=self.noise.seed("ground"), joints=self.waist_read, unit=self.d435)
    self.walker = WalkDriver(model, data, walk, prefix=handle.prefix, key=key,
                             trunk=self.stand.trunk, joints=self.stand.joints,
                             scan=None if self.head is None else self.head.scan)
    was = getattr(self, "reach", None)
    self.reach = Reach(model, data, self.stand, prefix=handle.prefix, key=key)
    if was is not None:
      self.reach.halves, self.reach.full_outs = was.halves, was.full_outs
      self.reach.homes_turned = was.homes_turned
    # ...a procedure's posture judges its trunk against what it saw (#763)
    self.reach.trunk_view = self.trunk_seen
    self.reach.hand_eased = self.hand_eased
    self._wire_draw()
    self.getup = None if self._getup_policy is None else GetupDriver(
      model, data, self._getup_policy, prefix=handle.prefix, key=key, trunk=self.stand.trunk,
      joints=self.stand.joints)
    self.fall = FallWatch(self.stand.trunk, self.stand.joints)
    self._fall_every = max(1, round(self.stand.policy.period / model.opt.timestep))
    x, y, yaw = self.true_pose()
    # It boots standing on the floor it maps from: its pelvis at the stand's
    # height (the walker's scan reads it before the odometry's first tick).
    self.odo = StanceOdometry(SelfModel(hm.spec_for(self.head_kind)), att, x, y,
                              z=hm.stand_height(),
                              terrain=None if self.head is None else self.head.under,
                              felt=None if self.head is None else self.head.feel,
                              ground_at=None if self.head is None else self.head.ground_at,
                              clock=lambda: float(data.time), settled=self._settled,
                              exact=self.sensors != "lidar",
                              torque_top=self.stand.joints.tau_top)
    self.odo.correct(x, y, yaw)
    self.legs = "stand"
    # ...its heading known where it boots or is stood up: the walls' gate
    # narrow again, and the axes learnt here if none are
    if self.walls is not None:
      self.walls.known(float(data.time), yaw)
      self.face_hold.drop()                   # ...and it stands somewhere else

  def _height_drifted(self, dz: float) -> None:
    self.odo.z += dz

  # ---- a restart (#345; served since #559) ----------------------------------

  def _own_acts(self) -> np.ndarray:
    """Every actuator of this robot's: what its drivers hold lives in the
    MODEL (`humanoid.drivers.Drivers.pd`: the gains; a gripper's force limit,
    `arms.Gripper`), which a restart builds fresh."""
    m = self.model
    joint = int(mujoco.mjtTrn.mjTRN_JOINT)
    return np.array([a for a in range(m.nu) if int(m.actuator_trntype[a]) == joint
                     and self._under_root(int(m.jnt_bodyid[m.actuator_trnid[a, 0]]))],
                    dtype=int)

  def _under_root(self, body: int) -> bool:
    while body > 0:
      if body == self.root:
        return True
      body = int(self.model.body_parentid[body])
    return False

  def kept_state(self) -> tuple[dict, dict]:
    """What it believes and what its controllers hold, for a restart (#345,
    the quadruped's rule): its reckoning, the three policies' drivers and
    the gains they set in the model, its senses' noise, its reach (`Reach.
    kept_state`), the depth frame it last took, the plan it last made, its
    clocks, who its LIDAR saw (#675); the grid, the camera's layer and the
    walls it is kept off as arrays. A periodic save waits for a hand out (one
    its program left out, `HAND_OUT_S` at most), a get-up and a step aside
    (`continuation.Keeper.busy`); a run's end and a stop past its bound save
    them (#804): a get-up goes on from its driver's state, but a hand's move
    is a routine's, which the restore ends, and a step aside (`_aside`) is
    not kept. ⚠ The walker that
    sees the ground (not served) keeps no scan: it starts its ground anew,
    as after a fall. ⚠ Nor is the hands' depth cloud's noise kept
    (`HumanoidBody.depth_cloud`, `measure`): nothing served measures until
    the hands are (#559's stage 3)."""
    match, arrays = (self.matcher.kept_state() if self.matcher is not None else (None, {}))
    acts = self._own_acts()
    m = self.model
    arrays = {"grid": self.grid.grid, "low": self.low, **arrays,
              "gains": np.array(m.actuator_gainprm[acts], dtype=float),
              "bias": np.array(m.actuator_biasprm[acts], dtype=float),
              "forceRange": np.array(m.actuator_forcerange[acts], dtype=float)}
    if self._walls_mask is not None:
      arrays["walls"] = self._walls_mask
    knee, knee_arrays = self.knee.kept_state()
    arrays.update(knee_arrays)
    swing, swing_arrays = self.swing.kept_state()
    arrays.update(swing_arrays)
    seen_floor, floor_arrays = self.seen_floor.kept_state()
    arrays.update(floor_arrays)
    over = None
    if self.over_returns is not None:
      t, a, r, origin = self.over_returns
      over = {"t": t, "origin": None if origin is None else list(origin)}
      arrays.update(overA=a, overR=r)
      if self.look_peers is not None:
        over["lookT"] = self.look_peers[0]
        arrays.update(lookA=self.look_peers[1], lookR=self.look_peers[2])
    frame = None
    if self._frame is not None:
      f = self._frame
      frame = {"t": self._frame_t, "used": self._frame_used_t, "self": f.self_fraction,
               "level": self._frame_level}
      arrays.update(frameZ=f.z, framePoints=f.points, framePeers=f.peers,
                    framePeerGeoms=f.peer_geoms)
      if len(f.peer_roots):
        arrays["framePeerRoots"] = np.array(f.peer_roots, dtype=str)
    o, trunk = self.odo, self.stand.trunk
    drivers = {}
    for name, drv in (("stand", self.stand), ("walk", self.walker), ("getup", self.getup)):
      if drv is None:
        continue
      drivers[name] = {"steps": drv.steps, **{k: kept_value(getattr(drv, k)) for k in _DRIVER[name]}}
    torqued = {name: d.torqued for name, d in self._all_drivers().items()}
    memo = self._plan_memo
    state = ({"legs": self.legs, "falls": self.falls, "steps": self._steps,
             "lastMotion": self.last_motion_t,
             "moved": [self._moved_t, self._falls_seen],
             "went": self.went_t,
             "odometry": o.kept_state(),
             # ...and whether its soles read planted, and how many readings
             # did not (#803): a verb begun as the save came back reads its
             # feet as it would have
             "planted": {"window": [list(r) for r in self.planted.window],
                         "unplanted": self.unplanted},
             # ...and its model of itself as the odometry last posed it,
             # which the LIDAR's band and a look are placed through
             "selfModel": o.sm.kept_state(),
             "trunk": {"imu": trunk.imu.kept_state(), "q": list(trunk.attitude.q),
                       "rate": kept_value(trunk.rate), "accel": kept_value(trunk.accel)},
             "jointsRng": self.stand.joints.kept_state(),
             "sight": None if self.sight is None else self.sight.kept_state(),
             "drivers": drivers, "torqued": torqued,
             "reach": self.reach.kept_state(),
             "frame": frame,
             # ...and what a step keeps off: what it saw at its knees and its
             # newest scan at its head's height (#717)
             "knee": knee, "swing": swing, "seenFloor": seen_floor, "over": over,
             "memo": None if memo is None else
             [list(memo[0]), memo[1], list(memo[2]),
              None if memo[3] is None else [list(p) for p in memo[3]],
              None if memo[4] is None else list(memo[4]),
              None if memo[5] is None else list(memo[5])],
             "clocks": {"scan": self._next_scan, "backoff": self.backoff_until,
                        "walls": self._walls_t},
             # ...and whether the step saved in is owed its bookkeeping
             # after the hooks (#749): the keeper saves inside them
             "owed": self._owed,
             "peerSeen": [self.peer_seen_m, self.peer_seen_t],
             # ...and who its LIDAR saw, and when (#675)
             "lidarSeen": [self.scanned_t, dict(self.seen_t)],
             "lidarRng": ([self.lidar.rng.bit_generator.state,
                           self.lidar.peer_rng.bit_generator.state]
                          if self.sensors == "lidar" else None),
             "lookRng": [r.bit_generator.state for r in self._look_rngs],
             "depthRng": [self.depth.rng.bit_generator.state,
                          self.depth.peer_rng.bit_generator.state],
             "match": match,
             # ...and the run of scans its map has refused, and whether it
             # was told (#697), with the map it is of
             "refusals": self.refusals.kept_state(),
             # ...and the places it has found, with the map they are laid in
             "places": self.places.kept_state(),
             # ...and when and where it last looked for them
             "placeLook": self._place_look_kept(),
             # ...and the station its charge went to (#560): restarted plugged
             # in at the mall, an unplug would reach for the house's plug
             "station": self.station,
             # ...and when its plug went in, its unplug's clock (#703;
             # SimNotes, "The unplug after a long charge")
             "pluggedT": self.plugged_t,
             # ...and what put it in (#837's F3): a save from before reads the dock
             "pluggedBy": self.plugged_by,
             # ...and how it faced its station as its dock put it in (#837)
             "pluggedFacing": self.plugged_facing,
             # ...and the turn it ended and may not begin again where it stands
             # (`went`: what the build before this one reads at its restore)
             "endedTurn": None if self._ended_turn is None else {
               **self._ended_turn, "went": [0.0, 0.0],
               "sent": {s: [float(v) for v in q]
                        for s, q in self._ended_turn["sent"].items()}}},
             arrays)
    if self.sensors != "lidar":
      # ...with no LIDAR (#837): which senses, whom its D435 saw, and no
      # stream of a part it has not -- nor the judge's, which is no part of
      # the robot (a save with it restores without it, and the reverse)
      kept = state[0]
      del kept["lidarRng"]
      kept["cameraSeen"] = kept.pop("lidarSeen")
      kept["cameraUsed"] = self._camera_used_t
      # ...and where its D435 last found each other robot, against its word
      kept["peerTracks"] = {r: tr.kept() for r, tr in self.peer_tracks.items()}
      # ...and where its newest frame saw a body it named nobody, which a
      # hand's look at that frame keeps its arm off (`keep_out`)
      u = self.unnamed_seen
      kept["unnamed"] = None if u is None else [u[0], [[float(x), float(y)] for x, y in u[1]]]
      kept["sensors"] = self.sensors
      # ...and the walk at which its D435 last hit each wall, which decides a
      # doubting plan (`FRESH_M`)
      kept["walk"] = [self.walked_m, None if self._walk_pose is None else list(self._walk_pose)]
      # ...and where that walk was last counted from, beside what it left out
      kept["walkFrom"] = [None if self._walk_from is None else list(self._walk_from), self.sway_m]
      state[1]["wallWalk"] = self.wall_walk
      # ...and the building's axes and when its heading was last known or
      # taken from a wall, which decide every turn its walls give
      kept["wallHeading"] = self.walls.kept_state()
      # ...held at a rest or not, till its next tick says it again
      kept["headingStill"] = bool(self.odo.hold.still)
      # ...and the faces its place is held by as it stands
      kept["faceHold"] = self.face_hold.kept_state()
      # ...and the building's walls it remembers, and what they say it owes
      kept["knownWalls"] = self.known_walls.kept_state()
      kept["takenBack"] = dict(self.taken_back)
      # ...and the share its camera reads long or short by its floor
      if self.floor_share is not None:
        kept["floorShare"] = self.floor_share.kept_state()
      # ...and a placing window, open or none, and what its IMU read of the
      # last fall, which decide the get-up's move and every fit
      kept["fallenAt"] = None if self._fallen_at is None else list(self._fallen_at)
      kept["hungBy"] = [float(v) for v in self.hung_by]
      if self.placing is not None:
        kept["placing"], more = self.placing.kept_state()
        state[1].update(more)
        if self._placing_low is not None:
          state[1]["placingLow"] = self._placing_low
      # ...and its colour cameras' exchange (#837): the captures to come and
      # in flight, and the newest delivered, asked for again at the restore
      if self.eye is not None:
        kept["eye"] = self.eye.kept_state()
    return state

  def restore_kept(self, state: dict, arrays: dict) -> bool:
    """`kept_state` put back into a fresh body built where the save stood;
    True where its map came back with it."""
    acts = self._own_acts()
    m = self.model
    if "gains" in arrays and len(arrays["gains"]) == len(acts):
      m.actuator_gainprm[acts] = arrays["gains"]
      m.actuator_biasprm[acts] = arrays["bias"]
      m.actuator_forcerange[acts] = arrays["forceRange"]
    self.legs = state["legs"]
    self.falls = int(state["falls"])
    self._steps = int(state["steps"])
    self.last_motion_t = float(state.get("lastMotion", 0.0))
    # ...a save from before the hold (#593): its clock starts at the restore
    moved = state.get("moved", [float(self.data.time), self.falls])
    self._moved_t, self._falls_seen = float(moved[0]), int(moved[1])
    # ...a save from before #675: it went at the restore, as far as anyone knows
    self.went_t = float(state.get("went", self.data.time))
    self.odo.restore_kept(state["odometry"])
    # ...a save from before #803: its window begun afresh, its first 0.1 s
    # reading nothing planted
    planted = state.get("planted")
    self.planted.window.clear()
    if planted is not None:
      self.planted.window.extend(tuple(r) for r in planted["window"])
      self.unplanted = int(planted["unplanted"])
    # ...a save from before it: posed at the odometry's next tick
    if "selfModel" in state:
      self.odo.sm.restore_kept(state["selfModel"])
    trunk = self.stand.trunk
    trunk.imu.restore_kept(state["trunk"]["imu"])
    trunk.attitude.q = tuple(float(v) for v in state["trunk"]["q"])
    trunk.rate = value_back(state["trunk"]["rate"])
    if "accel" in state["trunk"]:             # a save from before it: read at the next step
      trunk.accel = value_back(state["trunk"]["accel"])
    self.stand.joints.restore_kept(state["jointsRng"])
    if self.sight is not None and state.get("sight") is not None:
      self.sight.restore_kept(state["sight"])
    for name, drv in (("stand", self.stand), ("walk", self.walker), ("getup", self.getup)):
      kept = state["drivers"].get(name)
      if drv is None or kept is None:
        continue
      drv.steps = int(kept["steps"])
      for k in _DRIVER[name]:
        setattr(drv, k, value_back(kept[k]))
    for name, d in self._all_drivers().items():
      d.torqued = bool(state["torqued"].get(name, d.torqued))
    self.reach.restore_kept(state["reach"])
    frame = state.get("frame")
    if frame is not None:
      self._frame = DepthFrame(z=arrays["frameZ"], points=arrays["framePoints"],
                               self_fraction=float(frame["self"]),
                               peers=arrays["framePeers"],
                               peer_geoms=np.asarray(arrays["framePeerGeoms"], dtype=np.int32),
                               peer_roots=np.array(arrays.get("framePeerRoots", ()), dtype=object))
      self._frame_t, self._frame_used_t = float(frame["t"]), float(frame["used"])
      self._frame_level = bool(frame["level"])
    # ...a save from before #717 saw nothing at its knees, nor at its head
    self.knee.restore_kept(state.get("knee"), arrays)
    # ...and one from before #747 saw nothing where its arms swing
    self.swing.restore_kept(state.get("swing"), arrays)
    # ...and one from before #837's floor memory saw no floor
    self.seen_floor.restore_kept(state.get("seenFloor"), arrays)
    over = state.get("over")
    self.over_returns = (None if over is None or "overA" not in arrays else
                         (float(over["t"]), np.asarray(arrays["overA"], dtype=float),
                          np.asarray(arrays["overR"], dtype=float),
                          None if over["origin"] is None else tuple(over["origin"])))
    self.look_peers = (None if over is None or "lookT" not in over or "lookA" not in arrays else
                       (float(over["lookT"]), np.asarray(arrays["lookA"], dtype=float),
                        np.asarray(arrays["lookR"], dtype=float)))
    memo = state.get("memo")
    # ...and what kept its stand-in off the goal (#700): none in a save from before
    kept_by = memo[5] if memo is not None and len(memo) > 5 else None
    self._plan_memo = (None if memo is None else
                       (tuple(memo[0]), float(memo[1]), tuple(memo[2]),
                        None if memo[3] is None else [tuple(p) for p in memo[3]],
                        None if memo[4] is None else tuple(memo[4]),
                        None if kept_by is None else tuple(kept_by)))
    clocks = state["clocks"]
    self._next_scan = float(clocks["scan"])
    self.backoff_until = float(clocks["backoff"])
    # ...a save from before #749 owes nothing: its step's bookkeeping comes
    # at the first step booked after the restore, as it always did
    self._owed = bool(state.get("owed", False))
    self.peer_seen_m, self.peer_seen_t = state["peerSeen"]
    # ...a save from before #675 saw nobody: its next scan sees afresh
    scanned, seen = state.get("lidarSeen" if self.sensors == "lidar" else "cameraSeen",
                              [None, {}])
    self.scanned_t = None if scanned is None else float(scanned)
    self.seen_t = {str(k): float(v) for k, v in seen.items()}
    if self.sensors == "lidar":
      self.lidar.rng.bit_generator.state = state["lidarRng"][0]
      self.lidar.peer_rng.bit_generator.state = state["lidarRng"][1]
    else:
      self._camera_used_t = float(state.get("cameraUsed", -math.inf))
      self.peer_tracks = {str(r): PeerTrack.back(v) for r, v in state.get("peerTracks", {}).items()}
      # ...a save from before it saw no body it named nobody
      u = state.get("unnamed")
      self.unnamed_seen = None if u is None else (float(u[0]), [(float(x), float(y)) for x, y in u[1]])
      walk, pose = state.get("walk", [0.0, None])
      self.walked_m = float(walk)
      self._walk_pose = None if pose is None else tuple(float(v) for v in pose)
      # ...a save from before the grain counted every frame: from its last
      at, sway = state.get("walkFrom", [pose, 0.0])
      self._walk_from, self.sway_m = None if at is None else tuple(float(v) for v in at), float(sway)
      # ...a save from before the walls' heading: its axes learnt afresh at
      # the next known heading
      self.walls.restore_kept(state.get("wallHeading", walls.WallHeading().kept_state()))
      self.odo.hold.still = bool(state.get("headingStill", False))
      # ...a save from before its place was held: no face held yet
      self.face_hold.restore_kept(state.get("faceHold"))
      self.taken_back = {**NOTHING_TAKEN, **state.get("takenBack", {})}
      # ...one from before its floor's share: learnt afresh
      if self.floor_share is not None:
        self.floor_share.restore_kept(state.get("floorShare"))
      # ...a save from before the placing window: none open, no fall read
      fell = state.get("fallenAt")
      self._fallen_at = None if fell is None else (float(fell[0]), float(fell[1]),
                                                   None if fell[2] is None else float(fell[2]))
      # ...and one from before it was counted: none
      self.hung_by[:] = state.get("hungBy", (0.0, 0.0))
      # ...a save with no eye, or from before it: the first capture at once
      if self.eye is not None:
        self.eye.restore_kept(state.get("eye"))
    # ...a save from before #717 took no look's scan: its stream from its seed
    for r, kept in zip(self._look_rngs, state.get("lookRng", ())):
      r.bit_generator.state = kept
    self.depth.rng.bit_generator.state = state["depthRng"][0]
    self.depth.peer_rng.bit_generator.state = state["depthRng"][1]
    if state.get("station") in self.stations:
      self.station = state["station"]
    # ...a save from before the clock: how long it has been plugged in unknown
    plugged = state.get("pluggedT")
    self.plugged_t = None if plugged is None else float(plugged)
    self.plugged_by = kept_plugged_by(state)
    # ...a save from before it, or one inside an unplug: its facing then alone
    facing = state.get("pluggedFacing")
    self.plugged_facing = None if facing is None else float(facing)
    # ...a save from before it: no turn it may not begin again
    # ...and one from before its walks were read from rest to rest: from here
    ended = state.get("endedTurn")
    self._ended_turn = None if ended is None else {
      "at": tuple(ended["at"]) if ended.get("at") else None,
      "gone": tuple(ended.get("gone", (0.0, 0.0, 0.0))), "rest": ended.get("rest"),
      "walked": ended.get("walked", False), "shifted": ended.get("shifted", False),
      "sent": {s: np.array(q, dtype=float) for s, q in ended["sent"].items()},
      "hand": ended["hand"], "joint": ended["joint"]}
    if self.head is not None:
      self.head.forget()
    grid = arrays.get("grid")
    mapped = grid is not None and grid.shape == self.grid.grid.shape
    if mapped:
      self.grid.grid[...] = grid
      self.low[...] = arrays["low"]
      if "wallWalk" in arrays:                # ...a save from before it: every wall old
        self.wall_walk[...] = arrays["wallWalk"]
      if "walls" in arrays:
        self._walls_mask, self._walls_t = np.array(arrays["walls"], dtype=bool), clocks["walls"]
      if self.matcher is not None and state.get("match"):
        self.matcher.restore_kept(state["match"], arrays)
    # ...the places, and the run of refusals (#697), only with the map they
    # were laid in or are of (#419)
    self.refusals.restore_kept(state.get("refusals") if mapped else None)
    self.places.restore_kept(state.get("places") if mapped else None)
    self._place_look_back(state.get("placeLook") if mapped else None)
    # ...the walls it remembers, of the belief that map was laid by (a save from
    # before them: none)
    if self.known_walls is not None:
      self.known_walls.restore_kept(state.get("knownWalls") if mapped else None)
    # ...and a placing window only with the map it fits to, laid out on it
    self.placing = (placing.Window.from_kept(self.grid, state["placing"], arrays)
                    if mapped and self.sensors != "lidar" and state.get("placing") else None)
    # ...and the layer as its fall left it (a save from before it: kept as laid)
    held = arrays.get("placingLow")
    self._placing_low = (np.array(held, dtype=self.low.dtype) if self.placing is not None
                         and held is not None and np.shape(held) == self.low.shape else None)
    return mapped

  def _all_drivers(self) -> dict:
    """Every set of its drivers, by name: the legs' under each policy, each
    arm's."""
    out = {"stand": self.stand.legs, "walk": self.walker.legs}
    if self.getup is not None:
      out["getup"] = self.getup.drivers
    out.update({f"arm:{s}": arm.drivers for s, arm in self.reach.arms.items()})
    out["waist"] = self.reach.waist.drivers
    return out

  def fresh_drivers(self) -> None:
    """Its drivers and senses built again where the body stands now (a
    start, a stand-up): a body moved, which the heading's hold waits out
    (`_settled`) and another robot's old sighting of it (`went_t`). The map
    is not touched here."""
    parted = self.odo.by_middle_m
    self._build_drivers(self.stand.policy, self.walker.policy)
    self.odo.parted_m = parted                # a row's, of the whole flight (`Body.middle_m`)
    self._moved_t = self.went_t = float(self.data.time)
    self._ended_turn = None
    self.knee.forget()
    self.swing.forget()
    self.seen_floor.forget()
    if self.sensors != "lidar":
      # ...nor its last picture: a hand's work books no step, so no look may
      # have read it yet. Read from here, the wall it worked at taught the
      # building's axes askew, and turned the heading with them (#837)
      self._frame, self._frame_t = None, -math.inf

  def waist_read(self) -> dict:
    """The waist's angle as its driver last read it, bare name -> rad: the
    reading its odometry posed its model of itself with (`_after_physics`,
    every `ODO_S`), off which the head's sensors are posed -- the LIDAR's
    turn and the depth camera's mount ride the waist (#560's stage (c3))."""
    sm = self.odo.sm
    return {j: float(v) for j, v in zip(hm.WAIST, sm.q[sm.waist])}

  def _scan(self) -> Scan:
    """Its LIDAR's points laid flat (`Lidar.band`): through its IMU's tilt
    and its waist's turn and set over the floor at its pelvis's height off
    its legs' encoders (its model of itself), as its depth frames are
    (`_levelled`)."""
    return self.lidar.band(self.data, self.stand.trunk.attitude.level(),
                           float(self.odo.sm.d.qpos[2]), joints=self.waist_read(),
                           drop=self._held_drop())

  def _scan_step(self) -> None:
    """Today's LIDAR (`Navigator._scan_step`): with none, no scan -- and the
    judge's cast where one runs beside the cameras (`_judge_step`)."""
    super()._scan_step()
    if self.judge is not None:
      self._judge_step()

  def _judge_step(self) -> None:
    """THE JUDGE'S CAST (#837), on its own clock at the LIDAR's rate: today's
    band as `_scan` lays it -- through the IMU's tilt and the model of
    itself the step already read, drawing on no stream but its own -- into
    `judge_log` alone: how far ahead the nearest return in the front stop's
    box stood (would today's stop have fired?), and whom it saw. Nothing
    that steers reads it -- but the safety net (`net`): the head's height,
    and the front stop where the cameras let the walk go on, said."""
    t = float(self.data.time)
    if t < self._next_judge:
      return
    self._next_judge = t + LIDAR_PERIOD
    scan = self._judge_scan()
    ahead = self.in_front(np.concatenate((scan.angles, scan.peer_angles)),
                          np.concatenate((scan.ranges, scan.peer_ranges)))
    self.judge_log.append((t, float(ahead.min()) if len(ahead) else None,
                           tuple(scan.peer_roots)))
    if self.net:
      self.over_returns = (t, scan.over_angles, scan.over_ranges, scan.origin)
      if t >= self.backoff_until and len(ahead):
        self.backoff_until = t + BACKOFF_TIME
        self.net_log.append({"t": round(t, 3), "net": "front", "m": round(float(ahead.min()), 3)})

  def _judge_scan(self) -> Scan:
    """The judge's band, laid as `_scan` lays the LIDAR's, on its own stream."""
    return self.judge.band(self.data, self.stand.trunk.attitude.level(),
                           float(self.odo.sm.d.qpos[2]), joints=self.waist_read(),
                           drop=self._held_drop())

  def _held_drop(self, radius: float | None = None) -> tuple[np.ndarray, float] | None:
    """The self-filter (#682): each grip whose gripper says it holds
    something, levelled as a scan's points are -- x and y from the pelvis
    along its heading, z over the floor -- off its odometry's model of itself
    as last posed (its drivers' readings and its IMU), and the radius round
    it: `radius`, else the LIDAR's (`HELD_DROP_M`, read as it is called);
    None with nothing held."""
    held = [s for s in hm.SIDES if self.reach.grippers[s].held()]
    if not held:
      return None
    sm = self.odo.sm
    d = sm.d
    rot, root = d.xmat[sm.root], d.xpos[sm.root]
    yaw = math.atan2(rot[3], rot[0])
    c, s_ = math.cos(yaw), math.sin(yaw)
    out = []
    for side in held:
      p = d.site_xpos[sm.grip[side]]
      v = p - root
      out.append((c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1], float(p[2])))
    return np.array(out), HELD_DROP_M if radius is None else radius

  def _front_blocked(self, angles, ranges) -> bool:
    return bool(len(self.in_front(angles, ranges)))

  def in_front(self, angles, ranges, reach: float | None = None) -> np.ndarray:
    """The front stop's box over a scan's bearings (rad, its way ahead at 0)
    and ranges: how far ahead each return in it lies, m -- ahead within
    `reach` (`FRONT_STOP_RANGE`) and `FRONT_HALF_M` either side. The walks'
    stop and a step's, turned to its way (`HumanoidBody._kept_off`, #670)."""
    ahead, box = self.front_box(angles, ranges, reach)
    return ahead[box]

  def front_box(self, angles, ranges, reach: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """`in_front`'s box over every return: how far ahead each lies, and
    which are in it -- for a step that names whose the nearest was
    (`HumanoidBody._kept_off`)."""
    ahead = np.cos(angles) * ranges
    side = np.sin(angles) * ranges
    reach = self.FRONT_STOP_RANGE if reach is None else reach
    return ahead, (ahead > 0.0) & (ahead < reach) & (np.abs(side) <= self.FRONT_HALF_M)

  def _backoff_routine(self):
    yield from self._twist_routine(-self.BACKOFF_V, 0.0, 0.0)

  def face_routine(self, heading: float, budget: float = 12.0, carried=None):
    """Turn where it stands to a heading in its map (`pose`'s, the belief's):
    a turn on the spot at a rate the error sets, then stood still. False if
    its budget ran out, or once `carried()`, asked each step of the turn, is
    true (`verb_face_routine`)."""
    dt, squared = self.model.opt.timestep, True
    for _ in range(int(budget / dt)):
      err = math.remainder(heading - self.pose[2], 2 * math.pi)
      if abs(err) < self.FACING_TOLERANCE:
        break
      if carried is not None and carried():
        squared = False
        break
      yield from self._twist_routine(0.0, 0.0, max(-W_MAX, min(W_MAX, 1.5 * err)))
    else:
      return False
    for _ in range(int(0.5 / dt)):
      yield from self._twist_routine(0.0, 0.0, 0.0)
    return squared

  def verb_face_routine(self, heading: float):
    """A procedure's `face`: `face_routine`'s turn, ended, not squared up, once
    a hanging hand is caught (`FACE_CAUGHT_RAD`), or leans on something with
    the pelvis `FACE_CARRIED_M` from where the turn began, straight, by the
    belief -- with no LIDAR less what corrections moved that by. The arms are
    read by their drivers' replies (`Reach.arm_errors`),
    each joint by how much further off it is than as the turn began. ⚠ That is
    this turn's own zero: a hand caught before it began ends none. It begins
    once the walking legs have it: the hand-over's way up out of a bow, inside the first
    step, is no carry (16 cm, `step_routine`). Each is told to `face_turns`.
    ⚠ One ended so is not begun again where it was: until walks have moved the
    stance or an arm was sent elsewhere (`_leave_ended_turn`), any heading is
    answered not squared up at once, with no step taken. A walk not yet come
    to rest is read as it is then, and read again at its rest."""
    def place() -> tuple[float, float]:
      x, y = self.pose[:2]
      if self.sensors == "lidar":
        return x, y
      # ...a placing after a get-up moves the belief in one step, and no body
      return x - float(self.odo.corrected[0]), y - float(self.odo.corrected[1])

    (x, y), since = place(), float(self.data.time)
    handed = self.legs == "walk"
    turn = {"t": round(float(self.data.time), 3), "m": 0.0, "rad": 0.0, "ended": None}
    self.face_turns.append(turn)
    if self._ended_turn is not None and self._away(self._gone()):
      self._ended_turn = None
    if self._ended_turn is not None:
      turn["ended"] = {"by": "again", "hand": self._ended_turn["hand"],
                       "joint": self._ended_turn["joint"], "rad": 0.0, "m": 0.0, "s": 0.0}
      return False
    first: dict = {}       # ...each arm's errors as the turn began
    # ...and its furthest joint's growth at each step since, `FACE_HELD_S` of them
    steps = round(FACE_HELD_S / self.model.opt.timestep) + 1
    read = {s: deque(maxlen=steps) for s in hm.SIDES}

    def carried() -> bool:
      nonlocal x, y, since, handed
      if not handed and self.legs == "walk":
        (x, y), handed, since = place(), True, float(self.data.time)
        turn["m"] = 0.0
      far = math.dist(place(), (x, y))
      turn["m"] = max(turn["m"], far)
      if self.legs != "walk":     # ...a fall's torques are no commands to be off
        for was in read.values():
          was.clear()
        return False
      for s, error in self.reach.arm_errors().items():
        off = np.abs(error) - np.abs(first.setdefault(s, error))
        read[s].append(float(off.max()))
        held = min(read[s]) if len(read[s]) == steps else 0.0
        turn["rad"] = max(turn["rad"], held)
        caught = held >= FACE_CAUGHT_RAD
        if caught or (held >= FACE_LEANT_RAD and far >= FACE_CARRIED_M):
          turn["ended"] = {"by": "caught" if caught else "carried", "hand": s,
                           "joint": hm.ARM[int(off.argmax())], "rad": read[s][-1], "m": far,
                           "s": round(float(self.data.time) - since, 3)}
          self._ended_turn = {"at": None, "gone": (0.0, 0.0, 0.0), "rest": None,
                              "walked": False, "shifted": False, "sent": self._sent(),
                              "hand": s, "joint": turn["ended"]["joint"]}
          return True
      return False
    squared = yield from self.face_routine(heading, carried=carried)
    # ...and where it stood still after it
    turn["m"] = max(turn["m"], math.dist(place(), (x, y)))
    return squared

  def _sent(self) -> dict[str, np.ndarray]:
    """Each arm's joints as last commanded, by side."""
    return {s: q.copy() for s, q in self.reach.q_cmd.items()}

  def _gone(self) -> tuple[float, float, float]:
    """How far the walks since the turn it ended have moved its stance by its
    legs, (x, y, turn), one still under way as far as it has: a vector, so out
    and back is nowhere. ⚠ A walk that only turned on the spot counts by its
    heading alone: its legs read up to 8 cm there that the feet do not go; and
    so does one they read under `FACE_WALK_LEAST_M`. ⚠ What its heading has
    changed as it stood since the last of them came to rest is taken off what
    they turned it, down to nothing, and never added: a step's soles twist back
    as it stands, but so does the whole robot after the ended turn itself,
    nothing asked of it: up to 0.35 rad in the first minute and then no further,
    0.41 with a hand held. ⚠ By where that stand has left it, never tick by
    tick: only ever taken off, the reading's noise alone wears 0.3 rad to
    nothing in 15 s."""
    ended = self._ended_turn
    x, y, turn = ended["gone"]
    if ended["rest"] is not None:
      stood = turn + math.remainder(ended["at"][2] - ended["rest"], 2.0 * math.pi)
      turn = min(max(stood, min(turn, 0.0)), max(turn, 0.0))
    if ended["walked"]:
      now, at = self.reckoned, ended["at"]
      dx, dy = now[0] - at[0], now[1] - at[1]
      if ended["shifted"] and math.hypot(dx, dy) >= FACE_WALK_LEAST_M:
        x, y = x + dx, y + dy
      turn += math.remainder(now[2] - at[2], 2.0 * math.pi)
    return x, y, turn

  @staticmethod
  def _away(gone) -> bool:
    """Whether a stance moved by `gone` stands elsewhere than its ended turn."""
    return math.hypot(*gone[:2]) >= FACE_AGAIN_M or abs(gone[2]) >= FACE_AGAIN_TURN_RAD

  def _leave_ended_turn(self, planted: bool) -> None:
    """One of the odometry's ticks, both soles read `planted` or not: the turn
    it ended forgotten, once the walks since have moved its stance
    `FACE_AGAIN_M` or turned it `FACE_AGAIN_TURN_RAD`, or an arm was sent
    elsewhere (`FACE_AGAIN_RAD`). ⚠ Each walk read from where the stance was as
    it was asked to where it came to rest (as `to_stand_routine` settles one, its
    bound too: a sole on a thin plate never reads planted), never a tick's:
    standing, its legs reckon it 4-7 cm on in a minute, the feet where they were
    (SimNotes, "A turn that is carried away"). ⚠ Only an arm a
    PROGRAM sent: a bow moves `data.ctrl`, its gravity feed in it, so the joints
    commanded are compared; a hand drawn in for a push is its own reflex's
    (`Reach.drawn`, None once the hand is sent out), and what a hand-over to
    the walk sends home is the walk's."""
    ended = self._ended_turn
    if ended is None:
      return
    still = float(self.data.time) - self.last_motion_t
    if self._walk_asked:
      ended["at"] = ended["at"] or self.reckoned
      ended["walked"], ended["shifted"] = True, ended["shifted"] or self._shift_asked
    elif not ended["walked"]:
      ended["at"] = self.reckoned
    elif (still >= SETTLE_S + SETTLE_MORE_S
          or (planted and (self.legs == "stand" or still >= SETTLE_S))):
      ended["gone"], ended["at"] = self._gone(), self.reckoned
      ended["rest"], ended["walked"], ended["shifted"] = ended["at"][2], False, False
    if self._handing_over:
      ended["sent"] = self._sent()
    if (self._away(ended["gone"])
        or any(self.reach.drawn[s] is None
               and np.abs(self.reach.q_cmd[s] - ended["sent"][s]).max() > FACE_AGAIN_RAD
               for s in hm.SIDES)):
      self._ended_turn = None

  # ---- what the depth camera sees under the LIDAR ---------------------------

  def _plan_low(self) -> np.ndarray:
    """The layer the planner reads: while a placing window is open the
    layer as the fall left it (`_placing_low`), never what the window's
    frames laid at the belief the get-up moved (the front stop reads that);
    otherwise the layer."""
    if self.placing is not None and self._placing_low is not None:
      return self._placing_low
    return self.low

  def _planning_grid(self, pads: bool = True) -> np.ndarray:
    """The LIDAR's grid, with what the depth camera saw between the floor
    and the LIDAR's plane burned in as obstacles (`_plan_low`)."""
    low = self._plan_low() > LOW_OCC
    if not low.any():
      return self.grid.grid
    out = self.grid.grid.copy()
    out[low] = np.maximum(out[low], LOW_BURN)
    return out

  def _planning_at(self, x: float, y: float) -> float | None:
    """`_planning_grid` at the cell (x, y) lies in, without its copy (a
    find's address walk reads it every second, #787); None off the grid."""
    cx, cy = self.grid.world_to_cell(x, y)
    rows, cols = self.grid.grid.shape
    if not (0 <= cx < cols and 0 <= cy < rows):
      return None
    v = float(self.grid.grid[cy, cx])
    return max(v, LOW_BURN) if self._plan_low()[cy, cx] > LOW_OCC else v

  def _look_step(self) -> None:
    """The depth camera, at its rate: what it sees under the LIDAR's plane
    goes into the planner's layer, off a frame taken level and on its feet
    -- and none is taken otherwise but for the loop's near field
    (`latest_depth`): bowed for a reach, it renders nothing. And the walking
    look for places (`HumanoidPlaces._place_step`, #559). With no LIDAR,
    every new frame also says whom it saw and stops its walk
    (`_camera_step`)."""
    self._layer_step()
    if self.sensors != "lidar":
      self._camera_step()

  def _layer_step(self) -> None:
    """`_look_step`'s layer, off a frame taken level and on its feet."""
    if self.legs == "getup" or not self.level():
      return
    self._place_step()
    frame = self.latest_depth()
    if frame is None or self._frame_t == self._frame_used_t or not self._frame_level:
      return
    self._frame_used_t = self._frame_t
    # ...what a hand holds is no obstacle (#682's self-filter): the knees' and
    # arms' memories at the depth camera's radius, the planner's layer at its
    # own, round the grips placed once
    drop = self._held_drop(HELD_DEPTH_M)
    points = _held_out(frame.points, drop)
    low = points if drop is None else _held_out(points, (drop[0], HELD_LOW_M))
    if self.walls is not None:
      self._walls_turn(low)
    if math.hypot(*self.hung_by) >= placing.HUNG_M:
      self._open_hung()
    self._fold_low(low)
    if self.placing is not None:
      self._placing_step(low)
    if self.sensors != "lidar":
      self._fold_map(low)
    points, z, doubt = self._floor_out(points, frame.z, level=True)
    facing = float(self.odo.sm.q[self.odo.sm.waist][0])
    self.knee.fold(points, self._frame_t, self.pose, self.odo.corrected, facing=facing, doubt=doubt)
    self.swing.fold(points, self._frame_t, self.pose, self.odo.corrected, facing=facing, doubt=doubt)
    if self.sensors != "lidar" and not self.net:
      self._camera_over(self._frame_t)
      cam = self.depth if self.head is None else self.head.cam
      self.seen_floor.fold(self._picture(z, points, cam, self.waist_read()), self._frame_t,
                      self.pose, self.odo.corrected, doubt=doubt)

  def _camera_step(self) -> None:
    """With no LIDAR (#837), every new D435 frame is whom it saw and its
    front stop's, whatever its tilt or its legs, as each of the LIDAR's
    scans was (`Navigator._scan_step`, which takes none here): only the
    layer waits for a level frame (`_layer_step`, folded first)."""
    frame = self.latest_depth()
    if frame is None or self._frame_t == self._camera_used_t:
      return
    self._camera_used_t = t = float(self._frame_t)
    self._camera_sighted(frame, t)
    if t >= self.backoff_until and self._camera_blocked(frame):
      self.backoff_until = t + BACKOFF_TIME

  def _camera_blocked(self, frame: DepthFrame) -> bool:
    """The front stop with no LIDAR (#837): anything the D435's layer holds
    (`low` over `LOW_OCC`: three frames' evidence, laid through the belief),
    a FRESH wall of its map (`FRESH_M`), or another robot's points in this
    frame, inside the LIDAR's box (`in_front`: `FRONT_STOP_RANGE` ahead of
    the pelvis, `FRONT_HALF_M` either side). ⚠ The map's walls too: the
    layer is kept off them (`_walls`; not in a placing window, `_fold_low`),
    and read alone it let the left hand
    into a door's jamb and a table's edge, the box holding the map's wall
    0.4-0.8 s before. ⚠ Never an old wall, which a doubting plan crosses.
    ⚠ Ahead alone, as the LIDAR's: the back-off walks backwards unlooked."""
    g = self.grid
    x, y, th = self.pose
    r = int(math.ceil(math.hypot(self.FRONT_STOP_RANGE, self.FRONT_HALF_M) / g.resolution)) + 1
    cx, cy = g.world_to_cell(x, y)
    rows, cols = self.low.shape
    x0, x1, y0, y1 = max(cx - r, 0), min(cx + r + 1, cols), max(cy - r, 0), min(cy + r + 1, rows)
    if x0 < x1 and y0 < y1:
      held = ((self.low[y0:y1, x0:x1] > LOW_OCC)
              | ((g.grid[y0:y1, x0:x1] > OCC_THRESH)
                 & (self.wall_walk[y0:y1, x0:x1] >= self.walked_m - FRESH_M)))
      iy, ix = np.nonzero(held)
      if len(ix):
        wx = g.x_min + (ix + x0 + 0.5) * g.resolution - x
        wy = g.y_min + (iy + y0 + 0.5) * g.resolution - y
        c, s = math.cos(th), math.sin(th)
        ahead, side = c * wx + s * wy, c * wy - s * wx
        if np.any((ahead > 0.0) & (ahead < self.FRONT_STOP_RANGE)
                  & (np.abs(side) <= self.FRONT_HALF_M)):
          return True
    peers = frame.peers
    if not len(peers):
      return False
    return bool(len(self.in_front(np.arctan2(peers[:, 1], peers[:, 0]),
                                  np.hypot(peers[:, 0], peers[:, 1]))))

  def arms_seen(self) -> np.ndarray:
    """What its depth camera has seen where its arms swing (`ArmsMemory`) at a
    face, never a top (`ArmsMemory.faces`), where its belief has it now:
    voxels (n, 3) in its stance frame, z over the floor -- placed from its
    pelvis along its heading through its
    odometry's model of itself, as a look's bow places its LIDAR's returns
    (`HumanoidBody.bow_room`)."""
    return self._in_stance(self.swing.faces(self.pose, self.odo.corrected))

  def trunk_seen(self) -> np.ndarray:
    """What its depth camera has seen where its arms swing, TOPS KEPT, since
    its feet last moved (`ArmsMemory.since`, `last_motion_t`), placed as
    `arms_seen` places its faces: what a procedure's posture judges its trunk
    against (#763, `Reach._trunk`). ⚠ A TOP IS WHAT A HEAD COMES DOWN ON: a
    shelf's board, 2 cm thick, is a column's top whole, no face. ⚠ AND ONLY
    SINCE THE FEET MOVED: walking to a shelf's label the belief moved 6-8 cm
    against what it saw on the way, and a board laid before the last steps
    stood 2-7 cm nearer than it was (seen since, within 1 cm). Empty just
    after a step, before the camera has seen again, or where the belief
    jumped since the memory last read it: nothing is judged."""
    return self._in_stance(self.swing.since(self.pose, float(self.last_motion_t),
                                            self.odo.corrected))

  def _in_stance(self, pts: np.ndarray) -> np.ndarray:
    """Voxels from its pelvis along its heading (the memory's), in its stance
    frame through its odometry's model of itself."""
    if not len(pts):
      return np.zeros((0, 3))
    sm = self.odo.sm
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, sm.d.qpos[3:7])
    yaw = math.atan2(rot[3], rot[0])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([float(sm.d.qpos[0]) + c * pts[:, 0] - s * pts[:, 1],
                     float(sm.d.qpos[1]) + s * pts[:, 0] + c * pts[:, 1], pts[:, 2]], axis=1)

  def latest_depth(self) -> DepthFrame | None:
    """The newest depth frame, levelled, taken now if the last is a period
    old: ONE render feeds the planner's layer, the near-field map and the
    peer channel (`HumanoidBody.depth_camera`, #559), as the quadruped's.
    ⚠ Only a frame taken level goes into the layer (`_frame_level`): one
    the near field asked for bowed is no map's."""
    t = float(self.data.time)
    if t - self._frame_t >= DEPTH_PERIOD - 1e-9:
      self._frame_t = t
      self._frame_level = self.legs != "getup" and self.level()
      raw = (self.depth.frame(self.data, self.waist_read()) if self.head is None
             else self.head.frame)
      self._frame = None if raw is None else self._found_peers(self._levelled(raw), t)
    return self._frame

  def _found_peers(self, frame: DepthFrame, t: float, quiet: bool = False) -> DepthFrame:
    """WITH NO LIDAR, THE OTHER ROBOT IS FOUND IN THE DEPTH, NEVER NAMED BY THE
    SIM (#837 lane B; `perception.peers`; docs/SimNotes.md, "The other robot
    by camera"): a levelled frame's points are the part's, every pixel with no
    owner, and each other robot is looked for where its WORD (`KeepClear.word`,
    its believed pose over the network) puts it, carried by the offset its
    last sighting taught (`PeerTrack`); found, its points leave the frame's
    for its peer channel (`peers`, by root in `peer_roots`) -- out of the map
    and the layer, into the drive -- and the sighting is kept, ⚠ taught only
    by a frame taken on its feet and level (`maps`' rule), ⚠ and with no
    offset (never seen, or its offset dropped) only once it holds
    `REANCHOR_FRAMES` running (`PeerTrack.candidate`; its points the drive's
    with root "" until then): one frame's edge of furniture taught a 1.7 m
    offset (SimNotes, "The other robot by camera"). ⚠ A LOOSE track that
    keeps its offset searches the widest gate and is taught by one frame
    (`PeerTrack.saw`). ⚠ Any other taught track is never taught by a body
    farther from its place than a body's width (`RETEACH_JUMP_M`, counted in
    `peer_far`; that body is kept off the map unseen), unless this robot's own
    belief is YOUNG after its fall (`placing.Window.young`); one holding
    the place that track was taught at while its word walked,
    `REANCHOR_FRAMES` running, drops its offset (`PeerTrack.held_still`,
    counted in `peer_still`: the lesson was a thing). ⚠ A body cut by the
    picture's side edge (`peers.EDGE_COLS`, counted in `peer_cut`) teaches no
    offset -- no first sighting, no loose track, no taught one -- and keeps a
    taught track fresh (`PeerTrack.seen`): its middle lies on the side in
    view; but not while its belief is young either -- ⚠ save that one cut blob
    never re-anchors a robot unaccounted, young or not (an offset made anew off
    floor merely measured free; in B50's flights it cost the window's first
    lesson one frame, 6 times). ⚠ What is kept off
    the map unseen goes to the drive with root "": two bodies alike in one
    gate (`AMBIGUOUS_M`, counted in `peer_ambiguities`), a robot plugged in
    pressed to its station (`PLUGGED_KEEP_M`), one seen that a frame misses
    or finds only too far to teach (`TRACK_KEEP_M` round its place, while
    `PeerTrack.fresh`), and while a robot is
    UNACCOUNTED -- its word said it was down, or this robot fell, since it was
    last seen, and its gate found nobody -- every body near its word on floor
    the map holds measured free (`REANCHOR_M`); one alone, with one robot alone
    unaccounted, `REANCHOR_FRAMES` running, re-anchors its track. ⚠ The offset
    goes when either belief jumps: this robot's (`odo.corrected`) or the
    other's (its word moving more than a walk could in a frame,
    `WORD_JUMP_M`). `quiet` (a look's own frame): split alike, no track
    taught nor counted. With the LIDAR, or alone, the frame as it was."""
    if self.sensors == "lidar" or not self.others or not len(frame.points):
      return frame
    x, y, th = self.pose
    c, s = math.cos(th), math.sin(th)

    def on_map(px, py):
      return x + c * px - s * py, y + s * px + c * py

    learn = not quiet and self.legs != "getup" and self.level()
    young = self.placing is not None and self.placing.young(t)
    pts = frame.points
    cols, width = columns(frame.z, len(pts)), frame.z.shape[-1]
    taken = np.zeros(len(pts), bool)
    found, roots, unaccounted, unnamed = [], [], [], []
    corrected = np.array(self.odo.corrected, dtype=float)

    def take(rows, root):
      taken[rows] = True
      found.append(pts[rows])
      roots.extend([root] * len(rows))

    def keep_off(gate, keep, place, up):
      rest = np.flatnonzero(~taken)
      q = pts[rest]
      near = rest[(np.hypot(q[:, 0] - gate[0], q[:, 1] - gate[1]) <= keep)
                  & (q[:, 2] >= FOOT_Z) & (q[:, 2] <= Z_HI)]
      take(near, "")
      if len(near) and up:
        # a hand keeps off it where it was kept: its word as THIS robot places it
        # (`track.place`, this robot's map, its own belief's error riding it)
        unnamed.append(place)

    for kc in self._bodies():
      if not kc.root or kc.word is None:
        continue
      track = self.peer_tracks.setdefault(kc.root, PeerTrack(falls_then=self.falls))
      if not quiet:
        track.heard(kc.word, corrected, standing=not (kc.down or kc.dead), falls=self.falls)
      gx, gy = track.place(kc.word)
      gate = (c * (gx - x) + s * (gy - y), -s * (gx - x) + c * (gy - y))
      free = np.flatnonzero(~taken)
      looked = (gate, track.radius(kc.word, self.walked_m), shape_for(bool(kc.down), bool(kc.dead)),
                SPAN_CONTINUE_M if track.fresh(t) else SPAN_STANDING_M)
      got = find(pts[free], *looked)
      keep = (PLUGGED_KEEP_M if kc.plugged is not None
              else TRACK_KEEP_M if track.fresh(t) else None)
      up = not (kc.down or kc.dead)
      if got is None and keep is not None:
        keep_off(gate, keep, (gx, gy), up)
      elif got is None:
        if track.loose:
          unaccounted.append((kc, track, gate))
      elif got[0] is None:
        self.peer_ambiguities += 0 if quiet else 1
        take(free[got[1]], "")
        if up:
          unnamed.extend(on_map(*p) for p in alike(pts[free], *looked))
      else:
        at = on_map(*got[0])
        # ...but never by a body a body's width from where a taught track places
        # it (`RETEACH_JUMP_M`), unless loose or this robot's own belief is
        # `young` after its fall; one holding the place the
        # track was taught at while its word walked shows the lesson was a
        # thing, and the offset goes
        far = (track.at is not None and not track.loose and not young
               and math.dist(at, (gx, gy)) > RETEACH_JUMP_M)
        # ...nor by a body cut by the picture's side edge (`peers.EDGE_COLS`),
        # unless this robot's own belief is young
        edge = not far and not young and cut(cols, width, free[got[1]])
        self.peer_far += 1 if far and not quiet else 0
        self.peer_cut += 1 if edge and not quiet else 0
        if far and learn and track.held_still(t, at, kc.word):
          self.peer_still += 1
          track.at = track.word_then = track.cand = track.still = None
        elif far and learn:
          track.cand = None
        elif edge and learn and track.at is not None and not track.loose:
          track.seen(t)
        elif edge:
          pass
        elif learn and track.at is None:
          track.candidate(t, at, kc.word, self.walked_m, corrected, self.falls)
        elif learn:
          track.saw(t, at, kc.word, self.walked_m, corrected, self.falls)
        take(free[got[1]], kc.root if track.at is not None and not far else "")
        if (track.at is None or far or (edge and track.loose)) and up:
          unnamed.append(at)
        if far and track.at is not None and keep is not None:
          keep_off(gate, keep, (gx, gy), up)
    blobs = []
    rows_n, cols_n = self.grid.grid.shape
    for kc, track, gate in unaccounted:
      free = np.flatnonzero(~taken)
      for place, mine in bodies(pts[free], gate, REANCHOR_M):
        at = on_map(*place)
        ix, iy = self.grid.world_to_cell(*at)
        if 0 <= ix < cols_n and 0 <= iy < rows_n and self.grid.grid[iy, ix] < FREE_THRESH:
          take(free[mine], "")
          blobs.append((at, cut(cols, width, free[mine])))
    if len(unaccounted) == 1 and not quiet:
      kc, track, _ = unaccounted[0]
      if len(blobs) == 1 and blobs[0][1]:
        self.peer_cut += 1
      elif len(blobs) == 1 and learn:
        track.candidate(t, blobs[0][0], kc.word, self.walked_m, corrected, self.falls)
      else:
        track.cand = None
    if not quiet:
      self.unnamed_seen = (t, [(float(ux), float(uy)) for ux, uy in unnamed])
    if not found:
      return frame
    return DepthFrame(z=frame.z, points=pts[~taken], self_fraction=frame.self_fraction,
                      peers=np.concatenate(found), peer_geoms=np.zeros(0, dtype=np.int32),
                      peer_roots=np.array(roots, dtype=object))

  def placed(self, root: str, word: tuple[float, float]) -> tuple[float, float] | None:
    """`Body.placed`: with no LIDAR, where this robot's camera puts the robot
    `root` that says it stands at `word` -- its word carried by the offset its
    last sighting taught (`PeerTrack.place`), or its word alone before any;
    with the LIDAR, None (its sighting places it, `HubLifecycle.keep_clear`)."""
    if self.sensors == "lidar":
      return None
    track = self.peer_tracks.get(root)
    return tuple(word) if track is None else track.place(word)

  def _levelled(self, frame: DepthFrame) -> DepthFrame:
    """A frame from the trunk's own axes into the robot's level frame: its
    IMU's roll and pitch taken out, z over the floor under its feet (the
    pelvis's height off its legs' encoders, its model of itself)."""
    att = self.stand.trunk.attitude
    lv = att.level()
    h = float(self.odo.sm.d.qpos[2])
    pts = frame.points @ lv.T
    pts[:, 2] += h
    peers = frame.peers @ lv.T if len(frame.peers) else frame.peers
    if len(peers):
      peers[:, 2] += h
    return DepthFrame(z=frame.z, points=pts, self_fraction=frame.self_fraction,
                      peers=peers, peer_geoms=frame.peer_geoms, peer_roots=frame.peer_roots)

  def _faces(self, points: np.ndarray, axis=None) -> walls.Faces:
    """A levelled frame's vertical faces (`walls.faces`), seen from its eye
    over the floor, judged against its camera's own noise."""
    ex, ey = self.eye_xy()
    cam = self.depth
    pos, _ = cam.mount.pose(self.waist_read() if cam.mount.joints else None)
    ez = float((self.stand.trunk.attitude.level() @ pos)[2]) + float(self.odo.sm.d.qpos[2])
    return walls.faces(points, (ex, ey, ez), noise_k=cam.noise_k, axis=axis)

  def _hold_step(self) -> None:
    """With no LIDAR (#837), its place held while it stands by the upright
    faces its D435 sees (`mapping.facehold`): planted feet creep under a
    hand's pull, and no leg counts it. Through a pull, a reach and a hand's
    move too, bowed or upright, where no step is booked and no other look
    reads a frame; a robot at rest stands, and is held as one. And its
    heading, by the walls in the same frame (`_walls_turn`), where no booked
    look has read it: the gyro's offset ran a belief 12 deg off in a chest's
    four minutes, to be turned back at once after them.

    ⚠ It takes no frame and draws no noise: it reads the one the near field
    or a booked look took in the step before this one, or none -- so a flight
    it never moved is the flight without it, to the last digit.

    ⚠ The stand is over, and its faces dropped, at a step asked, off its feet
    (`maps`), and where anything else moves its place (a station's fix, a
    placing window's, a stand-up: `odo.corrected`) -- ⚠ never for a placing
    window being open: it reads no map, and a robot up from a fall stands for
    minutes with one. With its plug in its place is its station's: its dock
    and its unplug read the creep of a charge by it (`HumanoidBody._fix_at`),
    and nothing is held. ⚠ What the last look read and left, up to two
    thirds of the slide it saw, is let go with the faces, and what the body
    did after it nothing read: over 100 stands the belief ended 0.5 cm off
    along its facing in the mean size, 1.2 with nothing held."""
    hold = self.face_hold
    if self._frame_t <= hold.read_t:
      return
    hold.read_t = float(self._frame_t)
    if self.placing is not None and self.placing.ends(self.walked_m):
      # ...a window's end too: read where its frames are fitted alone, a walk
      # whose last look passed it left it open all through a hand's work,
      # which books no step
      self._close_placing("bound")
    t = float(self.data.time)
    if (t - self.last_motion_t < facehold.STOOD_S or not self.maps()
        or self.plugged_in()):
      hold.drop()
      return
    stand = self._stand_key()
    if stand != hold.stand:
      self.known_walls.stand()
    hold.of(stand)
    if self._frame is None or t - self._frame_t > facehold.FRAME_S or self._frame_t < hold.next_t:
      return
    hold.next_t = float(self._frame_t) + facehold.LOOK_S
    points = _held_out(self._frame.points, self._held_drop(HELD_LOW_M))
    # ...its walls' look first, whose runs it reads too; none on a frame a
    # booked look has read
    found = (walls.runs(self._faces(points)) if self._frame_t == self._frame_used_t
             else self._walls_turn(points, stands=True).runs)
    # ⚠ ...and the pose as the walls left it: the heading before their turn,
    # given back here, is counted as a correction
    x, y, th = self.pose
    sound = [r for r in found if walls.judge(r, None) == "wall"]
    dx, dy = hold.see(sound, (x, y, th), th - float(self.odo.corrected[2]))
    if dx or dy:
      self.odo.correct(x + dx, y + dy, th)
      hold.stand = self._stand_key()          # ...its own move ends no stand
      self._no_jump(dx, dy)
    # ...and what the walls it remembers say of the place so held: kept, and
    # nothing moved (`settle_place`)
    if self.walls.axis is not None:
      self.known_walls.see(sound, self.pose, self.walls.axis)

  def settle_place(self) -> None:
    """`Body.settle_place`: with no LIDAR (#837), its believed place moved by
    what the walls it remembers say it has gone off by since it first read them
    (`facehold.KnownWalls.pay`), whole, and the stand's hold begun again there.
    A `relocated` belief event, as a placing window's.

    ⚠ ONLY WHERE NO PROGRAM RUNS, which its caller alone knows
    (`HubLifecycle._day_routine`'s pass). ⚠ A correction as a station's fix is,
    no slide taken back (`_no_jump`): its body has not moved, and what it keeps
    of what it saw was laid by the belief as it was. Not with its plug in,
    where its place is its station's (`_hold_step`); nor as it steps aside,
    which a pass may come in: the spot it walks to, off the other's way, was
    chosen from where it believed it stood."""
    if (self.known_walls is None or self.walls.axis is None or self.plugged_in()
        or self._aside is not None):
      return
    x, y, th = self.pose
    dx, dy = self.known_walls.pay(self.walls.axis)
    if not (dx or dy):
      return
    self._set_pose(x + dx, y + dy, th)
    self.face_hold.drop()
    paid = []
    for n, by in self.known_walls.paid:
      way, wx, wy = self.known_walls.walls[n][:3]
      paid.append({"wall": WAYS[way], "at": [round(wx, 2), round(wy, 2)], "cm": round(100 * by, 1)})
    self.walls_paid.append({"t": round(float(self.data.time), 2), "by": paid})
    del self.walls_paid[:-PAID_MOST]
    self.belief_event("relocated", (x, y, th), walls=paid)

  def _no_jump(self, dx: float, dy: float) -> None:
    """The hold's move of the belief, (dx, dy), as no jump of it: what it
    keeps of what it saw was laid before its feet crept, and is right again
    where the move puts the belief, toward the faces it is held by (a creep
    along one seen alone nothing reads). Its near memories and the other
    robots' tracks forget on the SUM of `odo.corrected` since they last read
    it (`KNEE_JUMP_M`, `peers.BELIEF_JUMP_M`), and a hand's pulls read none of
    them: past 10 cm in one stand its trunk was judged against nothing for
    two minutes (#763). So what each last read moves too, and a jump from
    elsewhere is as far off as it was -- nor is the count taken back as it hangs
    by an arm (`_hangs`) one, the body and what it saw being where they were. ⚠
    Never the move left out of `odo.corrected`, as a heading's run-on is
    (`_walls_turn`): what the legs alone walked is the belief less that sum
    (`HumanoidBody.reckoned`, `_held_routine`), and would read the hold's move
    as a step."""
    for memory in (self.knee, self.swing, self.seen_floor):
      if memory.seen is not None:
        memory.seen = memory.seen + (dx, dy, 0.0)
    for track in self.peer_tracks.values():
      cx, cy, turn = track.corrected_then
      track.corrected_then = (cx + dx, cy + dy, turn)

  def _stand_key(self) -> tuple[float, float, float]:
    """What stays as it is while it stands: when its last step was asked, and
    how far its place has been moved by anything but its legs."""
    return float(self.last_motion_t), float(self.odo.corrected[0]), float(self.odo.corrected[1])

  @property
  def face_held(self) -> dict:
    if self.face_hold is None:
      return {}
    r = self.taken_back
    return {**self.face_hold.told(), **({} if not r["turns"] + r["corrected"] else {
      "turns": r["turns"], "deg": round(math.degrees(r["rad"]), 2),
      "mostDeg": round(math.degrees(r["mostRad"]), 2), "corrected": r["corrected"]})}

  def _ran_on(self) -> float:
    """The most its gyro can have turned the belief by since a wall, a word
    from outside or a step asked last put its heading right or moved it, rad:
    twice the offset its sheet leaves (`imu.BIAS_MAX`), and never more than
    `RAN_ON_MAX_RAD`."""
    since = float(self._frame_t) - max(self.walls.right_t, float(self.last_motion_t))
    return min(imu.BIAS_MAX * since, RAN_ON_MAX_RAD)

  def _walls_turn(self, points: np.ndarray, stands: bool = False) -> walls.Seen:
    """With no LIDAR (#837), a level frame's walls turn the belief's
    heading (`walls.WallHeading`) BEFORE its points are laid: the heading
    only, the place left where the legs put it. Judged against its
    camera's own noise, seen from its eye over the floor (its pelvis's
    height off its legs, as `_levelled`); a turn of `WALLS_TOLD_RAD` or
    more is a belief event (a `drift` row), its verdicts the samples'
    `matched` (`HumanoidBody.match_counts`).

    `stands`: a look as it stands (`_hold_step`), whose turn is no correction
    where its gyro alone can have run on so far (`_ran_on`): it is taken back
    (`StanceOdometry.take_back`), ⚠ never summed into `odo.corrected`, by
    whose SUM since their last fold the near memories forget -- a tenth of a
    degree a second, right every time, emptied them at a stand's end as the
    one jump it saved them from. Nor does it open the walls' doubt."""
    x, y, th = self.pose
    self.walls.held(self.odo.hold.bias)
    axis = None if self.walls.unit_bias is None else self._eye_axis()[1]
    ran_on = self._ran_on() if stands else 0.0
    plug = self.plugged_in()
    # ...half a metre is a wall only as it stands: in the step back that pulls
    # its plug out, one 1.1 deg askew left the belief 1.2 deg off, and the
    # whole wall was refused for three seconds
    stood = float(self._frame_t) - self.last_motion_t >= facehold.STOOD_S
    seen = self.walls.see(self._faces(points, axis), th, float(self._frame_t), (x, y), doubting=not stands,
                          least=walls.PLUGGED_RUN_M if plug and stood else walls.RUN_MIN_M,
                          held=self.odo.hold.still and not plug, plugged=plug)
    if seen.turn and abs(seen.turn) <= ran_on:
      self.odo.take_back(seen.turn)
      r = self.taken_back
      r.update(turns=r["turns"] + 1, rad=r["rad"] + seen.turn, mostRad=max(r["mostRad"], abs(seen.turn)))
    elif seen.turn:
      self.odo.correct(x, y, th + seen.turn)
      if abs(seen.turn) < WALLS_TOLD_RAD:
        # ...a small one takes a slip back and is no jump: the other robots'
        # tracks, dropped on the turns' SUM, hear none of it
        for track in self.peer_tracks.values():
          cx, cy, turned = track.corrected_then
          track.corrected_then = (cx, cy, turned + seen.turn)
      self.taken_back["corrected"] += stands
      if self.placing is not None:
        self.placing.turned(seen.turn, (x, y))
      if abs(seen.turn) >= WALLS_TOLD_RAD:
        self.belief_event("walls", (x, y, th), turnDeg=round(math.degrees(seen.turn), 2),
                          gateDeg=round(math.degrees(seen.gate), 2), runM=round(seen.length, 2))
    return seen

  def _fold_low(self, points: np.ndarray) -> None:
    """A levelled frame's points, what a hand holds already out of them
    (`_held_out` at `HELD_LOW_M`), into the planner's layer."""
    if not len(points):
      return
    x, y, th = self.pose
    c, s = math.cos(th), math.sin(th)
    wx = x + c * points[:, 0] - s * points[:, 1]
    wy = y + s * points[:, 0] + c * points[:, 1]
    g = self.grid
    ix = np.floor((wx - g.x_min) / g.resolution).astype(np.int64)
    iy = np.floor((wy - g.y_min) / g.resolution).astype(np.int64)
    rows, cols = self.low.shape
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    z = points[:, 2]
    near = np.hypot(points[:, 0], points[:, 1]) <= LOW_RANGE_M
    seen = ok & near & (z >= LOW_MIN_Z) & (z <= LOW_MAX_Z)
    hit = seen & (z >= self._wall_floor(points))
    floor = ok & near & (z < FLOOR_Z)
    cells = np.unique(iy[hit] * cols + ix[hit]) if hit.any() else np.zeros(0, dtype=np.int64)
    if floor.any():
      # ⚠ A CELL A FRAME HITS IS NO FLOOR IN IT (#559): a thin thing fills a
      # part of its 5 cm cell and the floor round it the rest, and each of
      # the floor's points voted it down -- the garden light's 4 cm pole read
      # -0.4 to -1.0 from 1 m off, under the LIDAR's plane and never in the
      # layer, and a walk into it stood there all day. (The quadruped's
      # LIDAR, 0.51 m up, maps the pole.) ...nor one holding a point its
      # wall floor refused: a box laid from near would go from farther off
      # (a cup still does: the floor's points beside it take its cells)
      fl = iy[floor] * cols + ix[floor]
      fl = fl[~np.isin(fl, np.unique(iy[seen] * cols + ix[seen]))]
      np.subtract.at(occupancy_grid.flat_view(self.low), fl, LOW_MISS)
    else:
      fl = cells[:0]
    # ⚠ ...and a refused point's cell is floor no longer: from -4 a thing standing there now needs
    # 8 hits, and under a raised height a 0.09 m one gets 5 to 8 before the robot is on it. Only
    # while it moves (off the last frame folded): stood still, a camera reading short errs at the
    # same pixels every frame, and the lift laid bare floor
    refused = seen & ~hit
    if refused.any() and (self._walk_pose is None or math.hypot(x - self._walk_pose[0], y - self._walk_pose[1]) > 0.02):
      held = np.unique(iy[refused] * cols + ix[refused])
      self.low.flat[held] = np.maximum(self.low.flat[held], 0.0)
    if len(cells):
      # ⚠ ...BUT IN A PLACING WINDOW A WALL OF THE MAP STAYS IN THE LAYER: no
      # frame stamps one hit then (`_fold_map`), so after `FRESH_M` of walk
      # the one in full view is old, which the front stop leaves out. No plan
      # reads what the window lays (`_plan_low`)
      if self.placing is None:
        cells = cells[~self._walls().flat[cells]]
      self.low.flat[cells] += LOW_HIT
    # ...the cells it moved alone, as a whole clip would (#755: the layer's whole pass was ~0.7 ms a
    # frame on the served house's grid)
    moved = np.concatenate([fl, cells])
    self.low.flat[moved] = np.clip(self.low.flat[moved], -LOW_CLAMP, LOW_CLAMP)

  def _count_walk(self) -> None:
    """The walk it has gone (`walked_m`), at a frame folded: the belief's move
    from where it was last counted (`_walk_from`), once over `WALK_GRAIN_M`,
    and then whole -- a tremble round one place never adds up, a slow creep
    counts as what it comes to. ⚠ Not from where the last FRAME was folded
    (`_walk_pose`), which the layer's refused points read (`_fold_low`)."""
    at = self.pose
    if self._walk_from is None:
      self._walk_from = at
    else:
      self.sway_m += walk_between(self._walk_pose, at)
      gone = walk_between(self._walk_from, at)
      if gone > WALK_GRAIN_M:
        self.walked_m, self.sway_m, self._walk_from = self.walked_m + gone, self.sway_m - gone, at
    self._walk_pose = at

  def _fold_map(self, points: np.ndarray) -> None:
    """With no LIDAR (#837), a levelled frame's points, what a hand holds
    already out of them, into the map where it maps (`maps`): a scan from
    its eye, `MAP_BIN_RAD`'s rule -- each cell a hit lands in stamped with
    the walk it has gone (`FRESH_M`)."""
    self._count_walk()
    # ...nothing laid while a placing window is open (`_placing_step`): laid
    # at a belief the get-up moved, every wall it sees goes in twice
    if not len(points) or not self.maps() or self.placing is not None:
      return
    ex, ey = self.eye_xy()
    z = points[:, 2]
    floor_at = self._wall_floor(points)
    band = (z >= floor_at) & (z <= LOW_MAX_Z)
    # ...one from `LOW_MIN_Z` up that its wall floor refuses is no wall and no
    # floor: its ray ends short of its cell, laying nothing -- run on to the
    # floor behind, it cleared a box laid from nearer (none at the part's figure)
    unsure = (z >= LOW_MIN_Z) & (z < floor_at)
    use = band | unsure | (z < FLOOR_Z)
    if not use.any():
      return
    q = points[use, :2] - (ex, ey)
    r, a = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
    band, over = band[use], (band | unsure)[use]
    _, inv = np.unique(np.floor(a / MAP_BIN_RAD).astype(np.int64), return_inverse=True)
    near = np.full(int(inv.max()) + 1, np.inf)
    np.minimum.at(near, inv, r)
    walled = np.zeros(len(near), dtype=bool)
    walled[inv[over]] = True
    # ...each bearing's nearest return from `LOW_MIN_Z` up, else its farthest floor
    key = np.where(over, r, np.where(walled[inv], np.inf, -r))
    order = np.lexsort((key, inv))
    pick = order[np.unique(inv[order], return_index=True)[1]]
    # ...a cell's diagonal short: its free stretch ends on its last sample,
    # and one cell's side back from a far corner on a diagonal is that cell
    short = over[pick] & ~band[pick]
    back = math.sqrt(2.0) * self.grid.resolution
    hit = self.grid.update(self.pose, a[pick], np.where(short, r[pick] - back, r[pick]),
                           math.inf, origin=(ex, ey), free_from=near[inv[pick]], graze_m=GRAZE_M,
                           hits=band[pick])
    self.wall_walk.flat[hit] = self.walked_m

  def _wall_floor(self, points: np.ndarray):
    """`wall_floor` for a levelled frame's points, its camera's told noise
    from its eye as its waist and legs read it (`_walls_turn`'s height):
    `LOW_MIN_Z` alone at the part's figure and under."""
    if self.depth.noise_k <= depth.NOISE_K:
      return LOW_MIN_Z
    return wall_floor(points, *self._eye_axis(), self.depth.noise_k)

  def _eye_axis(self) -> tuple[np.ndarray, np.ndarray]:
    """Its D435's eye, over the floor, and the axis it looks along, in its
    level frame as `_levelled` lays a frame's points: a point's axial depth
    is `(p - eye) @ axis`."""
    cam = self.depth
    pos, mat = cam.mount.pose(self.waist_read() if cam.mount.joints else None)
    lv = self.stand.trunk.attitude.level()
    eye = lv @ pos
    eye[2] += float(self.odo.sm.d.qpos[2])
    return eye, -(lv @ mat[:, 2])

  def _old_walls(self) -> np.ndarray:
    """The walls its D435 laid that a frame last hit more than `FRESH_M` of
    walk back: OLD, evidence to a doubting plan; the layer's never -- the
    layer the planner reads (`_plan_low`: in a placing window, the fall's)."""
    return ((self.grid.grid > OCC_THRESH) & (self.wall_walk < self.walked_m - FRESH_M)
            & ~(self._plan_low() > LOW_OCC))

  def _lone_walls(self) -> np.ndarray:
    """The walls one stray hit of its D435 could have laid: worth no more than
    one (`LONE_MAX`), with no wall in the eight cells round them; the layer's
    never (`_plan_low`, as `_old_walls`)."""
    g = self.grid.grid
    lone = (g > OCC_THRESH) & (g <= LONE_MAX) & ~(self._plan_low() > LOW_OCC)
    iy, ix = np.nonzero(lone)
    wall = np.pad(g > OCC_THRESH, 1)
    lone[iy, ix] = ~np.any([wall[iy + 1 + dy, ix + 1 + dx] for dx, dy in optimistic.STEPS], axis=0)
    return lone

  def _end_tolls(self, planning: np.ndarray) -> np.ndarray | None:
    """`Navigator._end_tolls`: with no LIDAR, for its D435 sees a wall 3 m
    at a time and the rest of it is floor to the plan until it is seen."""
    if self.sensors == "lidar":
      return None
    return optimistic.end_tolls(planning, self.grid.resolution * optimistic.BLOCK)

  def _second_costs(self, planning: np.ndarray) -> np.ndarray | None:
    """`Navigator._second_costs`: with no LIDAR, its lone walls
    (`_lone_walls`) as evidence and every other wall a cell less wide. None
    while a placing window is open: no picture lays or clears a cell then, so
    a lone one that is a real wall is not hit again as the robot nears it."""
    if self.sensors == "lidar" or self.placing is not None:
      return None
    return optimistic.second_costs(planning, self._lone_walls(), self.INFLATION_CELLS,
                                   self.UNKNOWN_COST)

  def _doubted_costs(self, planning: np.ndarray) -> np.ndarray | None:
    """`Navigator._doubted_costs`: with no LIDAR, its old walls
    (`_old_walls`) as evidence, the fresh ones, the layer and every other
    robot law."""
    if self.sensors == "lidar":
      return None
    old = self._old_walls()
    if not old.any():
      return None
    return optimistic.doubted_costs(planning, old, self.INFLATION_CELLS, self.UNKNOWN_COST)

  def eye_xy(self) -> tuple[float, float]:
    """Where its D435 stands in its level frame, (forward, left) m off its
    pelvis, its waist as its driver reads it."""
    cam = self.depth
    pos, _ = cam.mount.pose(self.waist_read() if cam.mount.joints else None)
    e = self.stand.trunk.attitude.level() @ pos
    return float(e[0]), float(e[1])

  def _walls(self) -> np.ndarray:
    """What the LIDAR maps, grown by `LOW_WALL_CELLS`, over the window the
    camera's points can land in (`LOW_RANGE_M` round the robot), as the
    quadruped's: the camera's layer stays out of it. Recomputed at most once
    a scan. ⚠ Over the whole grid it was 3.6 s of a pair's 155 in 100 sim s
    (#558, #559), and it grows with the map."""
    # ...with no LIDAR, once a frame folded: no scan moves `_next_scan`
    key = self._next_scan if self.sensors == "lidar" else self._frame_used_t
    if self._walls_t != key:
      from scipy import ndimage
      g = self.grid
      rows, cols = g.grid.shape
      cx, cy = g.world_to_cell(self.pose[0], self.pose[1])
      r = int(math.ceil(LOW_RANGE_M / g.resolution)) + LOW_WALL_CELLS + 1
      x0, x1 = max(cx - r, 0), min(cx + r + 1, cols)
      y0, y1 = max(cy - r, 0), min(cy + r + 1, rows)
      mask = np.zeros_like(g.grid, dtype=bool)
      if x0 < x1 and y0 < y1:
        occ = g.grid[y0:y1, x0:x1] > OCC_THRESH
        if occ.any():
          mask[y0:y1, x0:x1] = ndimage.binary_dilation(occ, iterations=LOW_WALL_CELLS)
      self._walls_mask, self._walls_t = mask, key
    return self._walls_mask
