# Parts List

Specs and sourcing for the real parts the sim is modelled on, and the sim
parameter each number feeds. Hardware honesty (PluggyPlan.md, "What stays
fixed") is why this file exists: every part is purchasable, and a sim
constant with no part behind it is a guess and is marked as one.

> **The list is data:** `protocol/parts.json`, emitted by `uv run python -m
> pluggybot.humanoid.bill` (issue #185) — the humanoid's bill, every part in
> it with its number,
> source, mass, price and the sim constant it feeds, the constant's value
> READ OFF THE MODEL when the file is built, so the fixture cannot describe a
> number the sim does not use. A number this doc does not know is `null`
> there with a reason, never a guess. One shelf, `build`: the bill of
> materials below. The website's parts page renders it. This doc keeps the reasoning; the spec→parameter tables live
> there.

---

## The build: the bill of materials (#379)

Everything bought to build the humanoid and its charging station, and to
build them safely: spares and the shop's tools. **Nothing is ordered**
until #379's gate passes, and even then the first order is one leg (#379,
"The first build step"). The table is rendered under "The humanoid body",
below, from `humanoid/bill.py`'s `LINES` by `uv run python -m
pluggybot.humanoid.bill`, and a test fails if the two differ. The
quadruped's own bill is at the tag `quadruped-final` (#559).

How to read it:
- **A price is a seller's page on the day it was read**, VAT in, as a buyer
  in Germany pays; a lead time is the seller's own words. A seller quoting
  dollars or ex VAT is converted, and the line says so.
- **An allowance is a sum set aside for something not designed yet** (the
  motors' brackets, the frame's plates, the soles, the grippers' plates),
  never a price; its basis, under the table, says what it rests on. It
  becomes a price when the drawing gets a quote.
- **The contingency** covers shipping, the drift between reading a price
  and ordering, and the part bought twice.
- **Feeds** are the sim constants the part sets; `protocol/parts.json` has
  each one's value, read off the model when the file was built.
- **Not in it:** labour, and the budget's VAT question: a business that
  reclaims VAT spends 16 % less than the total.

**What the bill decided** (each part's entry in `humanoid/catalog.py` carries
the rest):
- **The pack is built here.** No German seller was found publishing a 12S
  pack built to order (the smallest Molicel one is a 12S3P at €860 in 2–4
  weeks; the rest quote on request), so the bill buys the cells, a BMS, cell
  strip and a spot welder. The BMS is a 120 A one because the 60 A and 80 A
  versions were sold out.
- **The e-stop cuts the motors, not the computer.** A contactor on the
  motor bus holds closed only while its coil circuit runs through the
  button on the robot AND the wireless relay; the Pi stays up to log what
  happened. A pre-charge resistor fills the drivers' capacitors before the
  contactor closes. The wireless half is a hobby RC link whose receiver's
  failsafe opens the relay, at a fifth of a commercial wireless e-stop.
- **Four CAN buses on the Pi, through two stacked HATs**, six drivers a
  bus and the waist's a seventh on one; four USB adapters are the fallback.
- **The bench leg hops on the pack.** The lab supply is for current-limited
  first power-ups: it cannot take back what the motors return on landing.

**Watch before ordering:**
- **The joints and the grippers are pre-orders**: a RobStride part
  OpenELAB holds no stock of ships from Shenzhen, and the Dex1-1 is
  dispatched 10–20 days after ordering.
- **The D435 has the longest lead** (DigiKey's maker lead is 14 weeks; one
  German reseller quotes 21 days at a higher price), and RealSense is being
  sold to Cognex (announced 2026-09-22).
- **The contactor's coil must be continuous-rated**; the seller does not say
  which coil class it sells.
- **Open in #379, which reopens when the demos have results:** every
  drawing an allowance waits on, and the computer's budget. The bill
  carries a Pi 5 8 GB (the 16 GB is in stock); a Jetson beside it, for
  camera depth and #817's navigation models, is priced in #816's stage 3.

---

## The sensors

What the robot senses with, and what the sim keeps honest of each; where
each sits on the humanoid is under "The humanoid body", below.

### Vision & ranging

**Two colour cameras side by side and the D435, and no LIDAR** (#837; Ben,
2026-12-24). This reverses August 2026's "never a stereo pair", whose
measurement stands: real SGBM on the sim's own stereo pair, in the best case
a pair could ever have, produced disparity for only **49.7 %** of the
mapper's scan row at **593 mm** median error mid-room, against a 50 mm grid
cell (σ_z ±649 mm at 5 m on a 60 mm baseline): rooms are flat painted walls,
the classic no-disparity case (SimNotes "Sensor-realism pass"). #837 made
that a problem to solve, not a reason to refuse. The colour cameras read the
tags: the D435's the charging station's and the props', the pair's left one
the places' signs. The D435's depth lays the map, gives the heading, stops a
walk and finds the other robot (its own section, below). Nothing takes over
the LIDAR's position corrections, ten a second: between stations the
position is the legs' count, held by the faces the D435 sees as the robot
stands and fitted to its map in a window after a fall. No code reads the right
camera's pictures yet.
⚠ The served robots wear the LIDAR head, below, until a deploy that is Ben's
call.
Decided are the sensors; the cameras, lenses and mounting named next are
PROPOSED, for his word ("Open decisions").

### The colour pair, proposed: two Arducam B0445 behind 3.6 mm lenses (#837)

Two colour global-shutter cameras side by side in the head, 70 mm apart,
in the LIDAR's place; the left one (`nav_eye`) also does the Camera Module
3's jobs, the places' tags and the eye a `look` sees through.
- **Each camera: an Arducam B0445**, Sony IMX296 colour (IMX296LQR-C),
  global shutter, 1456 × 1088 at 3.45 µm, 60 fps, MIPI CSI-2, an M12 lens
  holder, a 38 × 38 mm board, IR-cut. A global shutter exposes the whole
  frame at once, so a moving robot sees no skew; it plugs into the Pi 5's
  own camera ports, and Raspberry Pi's software supports the sensor (its
  own Global Shutter Camera uses it).
- **Each lens: an Arducam LN012** (M25360H06S), 3.6 mm, F3.0, 4 g: 55.1°
  tall and 69.8° wide on the sensor (`model.EYES_FOVY_DEG`); the tag look
  reads the whole frame (`perception.tags.PAIR_PICTURE`), at 1043 px of
  focal length against the Camera Module 3's 962.9 px at 1280 × 720.
- **Synchronised in software** (`rpicam-apps --sync`): two cameras of one
  model on one Pi start their frames "within several tens of
  microseconds" (Raspberry Pi's documentation). Whether the B0445 has a
  trigger pad is not confirmed.
- **Where:** their middle 0.68 m over the hip axes (1.41 m standing, the
  LIDAR's old height), 71 mm ahead of them, pitched 17° down
  (`HumanoidSpec.eyes_z`, `eyes_pitch_deg`) (or 21.1°: "Open decisions").
- **The head round them:** the face, its visor and the D435 unchanged; the
  LIDAR's dome, back panels, cap, rim, fin and plate gone
  (`model.CAMERA_HEAD_LESS`), a PETG crown of the same outline (3 mm
  wall, to the old cap's top, 1.48 m standing) closed on top, and a dark
  window the lenses sit in, its front 5 mm behind them. The head goes from
  0.978 to 0.698 kg and the robot from 44.905 to 44.505 kg; the draw
  whatever the joints do from 76.63 to 71.33 W
  (`parts.electronics_w(head)`).
- **Estimates** (`parts.CAMERA_HEAD`), each settled on the bench: a
  camera's board, holder and lens 20 g (Arducam publishes no weight: a
  scale), both streaming 2.0 W (unpublished: a USB meter at 60 fps), the
  lens's true field (the seller's "120/90/75°" does not follow from 3.6
  mm: a chart at a known distance).

### The LIDAR head: Livox Mid-360S, upside down (issue #581; the served robots' head)

**A 3D LIDAR, because the world's low things must localize.** The RPLIDAR
C1 before it spun one plane 1.41 m up, and the house's fences are 0.9 m:
outdoors it saw only the buildings' walls, 6-8 m off in the middle street,
and 9 of #572's 14 drift flights came home lost (SimNotes, "Where the
humanoids get lost"). Raising the fences to 1.8 m fixed it (14 of 14
docked), and Ben chose the sensor over the fences (2026-11-01): the real
world has low fences a robot must neither cross nor ignore -- and the
Mid-360S of the candidates below (call 2, the same day). The part is
`perception/lidar.py`: 15 rings 4° apart from -52 to +4°, 360 bearings
each (Ben's call 3: 30 rings, 2° apart, ran the served pair too slowly),
in one `mj_multiRay` at its 10 Hz (its manual: a 0.1 s frame covers
the field as "a 32-line mechanical LiDAR"), its sheet's range noise (≤ 4 cm
at 0.2 m to ≤ 2 cm at 10 m) and angle noise (0.15°), 2 % dropout, its 0.1 m
blind zone, under-ranged to 8 m on purpose; the robot's own returns
dropped, another robot's split out (#316), its noise its robot's own.

**What it answers** (SimNotes, "The 3D LIDAR on the head" and "The band
served"): its points LAID FLAT -- per bearing the nearest surface 0.15-2.2 m
over the floor, through the IMU's tilt (`Lidar.band`) -- are the scan the
map is laid from and matched by (#581's stage 2): they see the fences, the
tables, the couch and the bed. Its LEVEL RING, the 360 bearings at 0°, is
the C1's plane.

**The candidates, and why each lost:**
- **Unitree L2** ($419 on Unitree's page, about €437 with VAT; 230 g): a
  third of the Mid-360S's points (64,000 a second) over a field 1.6 times
  as tall (360 × 96°), a round every 0.18 s, and 10 W against 6.5. Upside
  down its field reaches straight down, where the body is.
- **Livox Mid-360L** (its sheet: 360 × 44°, -10 to +34°, 100,000 points a
  second, ≤ 3 cm at 10 m, 4.2 W, 245 g): no seller's price, and upside down
  its field ends 34° down: the floor from 2.2 m out, against 1.15.
- **The D435 folded into the scan**: pitched 40° down, 3 m and 87° ahead,
  it sees nothing of a fence 3 m to the side, and its cells are cleared by
  the LIDAR's rays that pass over them: #572's probe pinned the heading at
  fewer of the street's places with it than without (78 % unpinned).
- **A second RPLIDAR tilted at the floor**: one line, as the D435's
  candidates found.

**Its mount: in the head** (#581's stage 3). Stage 1 hung it from a 20 × 3
mm post 10 cm over the head, and Ben rejected that (2026-11-01): it put a
€773 sensor at the robot's highest point, on a strip that swayed at about
12 Hz, where a fall or a door frame would find it first. It is upside down
now, the sheet's -7 to +52° turned over, and the head is built round it,
one cylinder 136 mm across above and below its window (SimNotes, "The
sensor in the head"):
- **The window:** open all round between the face and the cap; its manual
  allows nothing in its field, "including glass", and wants 10 mm of air
  round it. Every part of the head keeps 2 mm out of the whole field but
  the fin and the back's panels (below).
- **The cap:** its base bolts under a 6082 plate inside a printed cap, on
  four M3 rubber-metal buffers (`rs_189_3249`) so a blow on the cap reaches
  it through rubber. The cap rides a padded rim printed in TPU, 4 mm proud,
  the first of the head a fall meets.
- **The fin and the back:** one 6 mm 6082 fin up the head's back carries
  the cap, edge-on to the sensor: its shadow is 9 bearings. Seven printed
  panels round the back half close the window under -26°: the rings the
  band's walls and fences come off, -24° and up, pass over them, and the
  steeper ones, the floor within 2.6 m behind, meet them. #572's probe pins
  every outdoor place with them as without them; a back closed to every
  ring over ±55° left 3 % of the street loop unpinned.
- **Its height:** its rays leave 0.68 m over the hips, 1.41 m up standing,
  4 mm over the lowest from which the steepest ray, -52°, clears the
  navigation camera's front, which came 3.5 cm down into the face with it.
  The cap's top is 1.48 m up, and 18 mm over the unit's base: no plane
  meets the unit before the head does.
- **What it hides:** standing, 25.6 % of a frame, nearly all of it the back's
  steep rays; a hand held at a counter, a shelf or the floor, 26-29 %
  (`lidar_spike.py --hidden`). Nothing within 60° of ahead.
- **Its power:** its own 12 V converter (its 18 W start-up and the
  contactor's 13 W are past one DDR-30L-12's 30); it takes the Pi 5's
  Ethernet port.

Every part collides, the unit too; in a fall the rim and the cap strike
first.

### The depth camera: RealSense D435 (issues #34, #837)

An active IR stereo unit: 87° × 58°, 848 × 480 depth, a 50 mm baseline,
72 g (75 g in the March 2026 datasheet), 90 × 25 × 25 mm, USB 3. It was
bought for the one place a scan plane never looks: the floor, and what is on
it.

**Beside the LIDAR it is the near-field camera. With no LIDAR
(`sensors="cameras"`, #837) it is the robot's only ranging sensor**, and its
depth also:
- lays the map, walls and free floor alike, out to 3 m (SimNotes, "The
  switch: a robot with no LIDAR feeding it");
- gives the heading, from the walls it sees, on the assumption that a
  building's walls stand square to each other (SimNotes, "The heading from
  the walls");
- finds the other robot (SimNotes, "The other robot by camera");
- stops a walk, and clears a step's and a bow's way.

Position between the charging stations is the legs' count: as the robot
walks the walls give a heading and no place. As it stands the faces it sees
hold its place (SimNotes, "The place held while it stands"), and in the
window after a fall the D435's wall points are fitted to the map the fall
left (SimNotes, "Placed again after a fall"). Its colour imager reads the
stations' tags under either stack, and a fix at one is what puts the place
right.

**The candidates, and why each lost**, decided on lessons this repo had
already paid for, not on a spec sheet:
- **RealSense D405** (7–50 cm, the true near-field unit): *passive* stereo,
  no projector. The stereo pair's measured failure above is this camera's
  failure on a painted floor and on the matte printed things it would be
  looking for.
- **A second RPLIDAR tilted at the floor** (~€90, 110 g): one line across
  the floor, swept only while moving; it cannot look at a thing from a
  standstill.
- **A CSI time-of-flight module** (Arducam ToF class, ~€50) lost when two
  cameras held the Pi 5's two CSI ports. The bill buys one camera, so a
  port is free and that reason is gone; the D435 stays on the other two.
- **D435** wins because the projector makes textureless surfaces work and
  the depth is computed on the unit (no Pi 5 budget beyond USB).

**What the sim keeps honest** (each pinned in `tests/test_depth.py`): axial
depth from the datasheet's nearest reading (`MIN_Z` 0.28 m, Table 4-12) to
the code's own cutoff (`MAX_Z` 3 m: the sheet's feature list says "0.2 m to
over 3 m", with no upper limit, and Table 4-15 bounds its errors only up to
2 m); noise **quadratic in z** (0.08 px of
disparity → 3.6 mm at 1 m, 14 mm at 2 m); the **occlusion shadow** on the
image-left of every near edge, `f·B·(1/z_near − 1/z_far)` pixels wide; the
robot's own body dropped (and still occluding); and **no return is NOT a
reading** — the LIDAR's rule inverted: an out-of-range pixel is unknown,
never free space. The frame is 120 × 70 (the part's aspect at 1/7), 8400
batched ray casts, deterministic and off the GPU.

**Its parameters, the sim's beside the part's.** "The sheet" is the D400
Series Datasheet 337029-017 (its March 2026 file is revision 023), read
2026-12-28; k is an error of k·z² at axial depth z.

| parameter | the sim | the part | whose figure the sim's is |
|---|---|---|---|
| a reading's random error (`NOISE_K`) | k = 0.0036: 1.4 cm at 2 m | RMS error ≤ 2 %: 4 cm at 2 m, k = 0.01 (Table 4-15) | an estimate, 0.08 px of disparity, about a third of the sheet's bound: **BEN'S CALL** |
| the share of it drawn afresh each frame | all of it | temporal noise ≤ 1 %, k = 0.005 (Table 4-15) | goes with the call |
| bias, every reading long or short | none | Z-accuracy ± 2 %: 4 cm at 2 m, k = 0.01 (Table 4-15) | goes with the call |
| lost readings (`DROPOUT`) | 1 % | fill rate ≥ 99 % (Table 4-15) | the sheet's |
| nearest reading (`MIN_Z`) | 0.28 m | 0.28 m at 1280 × 720, 0.195 m at 848 × 480 (Table 4-12) | the sheet's, at the resolution the robot does not stream: the careful one |
| farthest reading (`MAX_Z`) | 3.0 m | "0.2 m to over 3 m (varies with lighting conditions)" (the sheet's feature list), no upper limit given; "ideal" 0.3-3 m (the maker's product page) | the code's choice |
| depth picture | 120 × 70 | 848 × 480 | the code's choice, for the cost of the rays |
| frames | 5 a second (`mission.DEPTH_PERIOD`) | up to 90 at 848 × 480 (Table 4-2) | the code's choice |
| field of view, baseline | 87° × 58°, 50 mm | the same (Table 3-49) | the sheet's |
| place and tilt | 1.26 m up standing, 40° down (`HumanoidSpec`) | | the design's |

What the sheet does not say, so the sim's datasheet preset
(`perception.depth.PRESETS`, `datasheet`; SimNotes, "The D435 at its
datasheet's error") has to choose:
- **The z² law is the code's.** The sheet bounds a percentage "≤ 2 meters".
  The preset meets it at 2 m and falls with z² nearer in, so at 1 m it errs 1
  cm where the sheet would allow 2; from 2 to 3 m it goes past what the sheet
  covers.
- **The bounds are for "HD resolution"**, on a white target, over the middle
  80 % of the picture. The sheet gives none at 848 × 480, or for the edges.
- They are bounds, "validated at the factory" for "typical conditions", never
  a measured unit. A unit bought is measured on the bench: a flat wall at 1, 2
  and 3 m.

**The representation, measured.** A robot-centric **2.5D height map**
(`perception/heightmap.py`), 4 m square at 2 cm = 40 000 cells, updated in
0.7 ms (480 KB); a voxel map of the same window to 0.5 m, with the
free-space carving that lets it forget a moved object, took 111 ms. Voxels
earn their keep only when what is UNDER an overhang matters. The
humanoid's planner reads the camera's points, never the height map: under
its LIDAR's level ring beside a LIDAR (`HumanoidMission._fold_low`), and
with none those and the walls' (`_fold_map`).

**Its colour imager reads the tags the robot works by** (`spot`;
`humanoid.body.TAG_CAMERA`): a prop's at the counter and the charging
station's. The part was already bought; nothing is added.

### The IMU and the encoders, as the robot reads them (#386)

The robot is never told the sim's exact angles or rates: `perception/imu.py`
and its drivers' fields (`humanoid/senses.py`, counted by
`perception/encoders.py`) give every reading the part's own error, each
number from its sheet or a stated range.

| part | what the sim adds | from |
|---|---|---|
| IMU: TDK **ICM-42688-P** | gyro 0.0028 °/s/√Hz white noise; accelerometer 65 µg/√Hz (x, y), 70 (z) | DS-000347 rev 1.9, Tables 1–2 (tested in production) |
| | the offset left after the boot calibration: ±0.005 °/s/°C (gyro) and ±0.15 mg/°C (accel) over `TEMP_SWING_C` = 10 °C — ±0.05 °/s and ±1.5 mg, drawn per axis | the sheet's variation over temperature (characterised); the 10 °C swing is a stated choice. The initial ±0.5 °/s and ±20 mg are what the calibration removes |
| | scale ±0.5 % per axis, gyro and accelerometer | the sheet's initial tolerance (tested in production) |
| | full scale ±2000 °/s and ±16 g, the widest ranges: past them each axis reads its full scale, where the part's output ends (to within a count: the sim does not quantise an IMU reading), after the noise, offset and scale | `GYRO_FS_SEL` and `ACCEL_FS_SEL` 0 (Tables 1–2), the 20-bit FIFO's only ones; why the widest: `perception.imu.ACCEL_RANGE`. The sim's landings pass ±16 g, up to 43 g (#696) |
| | not modelled: cross-axis (±1.25 % gyro, ±1 % accel), nonlinearity (±0.1 %) | small against rates that average out on a near-level body |
| joints (RobStride RS, MIT mode) | position in 16 bits over ±12.57 rad (0.38 mrad), speed and torque in 12 bits over each part's own ranges, on top of the gearbox backlash; the torque off the phase current with 25 mA RMS of sense noise times its Kt | each part's manual, section 6.5 (`humanoid.parts.FIELDS`); the noise a stated current sense at rest, which no sheet publishes |

---

## The humanoid body (#507)

The body, in simulation first: our own design from real parts, drawn
from Booster Robotics' T2 as its maker publishes it (`BoosterRobotics/
booster_assets`, BSD-3-Clause, `models/booster_assets.LICENSE`): its
proportions, its legs' joint order and ranges, and its masses as a check
on ours. The geometry is our own, never its meshes. The body is
`pluggybot.humanoid.model.CHOSEN` (`models/humanoid.xml`), every part's
number sits at its constant in `humanoid/parts.py` with its source, and
the tables that size it are SimNotes, "The humanoid body". **Nothing is
ordered**: #379's gate stands.

**The joints, 25, and a gripper on each arm.** Each is there for a reason,
because a joint costs money, training and serving speed (#507, rule 4):

| joints | part | why that part |
|---|---|---|
| hip pitch, hip roll, knee, ankle pitch | RobStride **RS04** (120 N·m peak, 35 continuous turning, 28.5 held still; 1.51 kg) | where the body's weight passes: walking's push-off is ~70 N·m at the ankle, and up the house's flight, flown by the walker that sees the ground, the knee 118 (98 % of its peak; its RMS 110 % of its rating over the 5.9 s, a burst its overload table allows for at least 290 s) and coming down 116; getting up off its front, the hip's pitch 118 too (98 %, the served get-up, #679) |
| hip yaw, ankle roll, shoulder pitch and roll, the waist's yaw | RobStride **RS03** (60 / 20 / 13 N·m; 0.93 kg) | the hip's turn (24-37 N·m on the flight, flown, where it was estimated at ~51), the ankle's roll (53 coming down a flight, 88 % of its peak), an arm held out with a load -- and pushing the body up off the floor at its whole 60 (the get-up); the waist turns the trunk above it, 19.5 kg, holding at most 8.1 N·m over the table's reaches and 10.1 under a 20 N `pull` sideways at a hand, 78 % of its 13 stalled, where an RS02's 6 would not (#560); flown, at most 10 N·m walking and 18 down a flight, and its whole 60 getting up, as the shoulders' are (RMS 17-23 over the 2-3 s it takes: 116 % of its rating off its back, a burst; the served get-up, #679) |
| upper-arm twist, elbow | RobStride **RS02** (17 / 6 / 6 N·m; 0.42 kg) | down the arm, where mass costs the shoulder; ⚠ the get-up pushes both to their 17 N·m peak, every time |
| wrist pitch | RobStride **RS00** (14 / 5 / 3.6 N·m; 0.31 kg) | the gripper and what it holds, ahead of it |
| wrist roll | RobStride **RS05** (5.5 / 1.6 / 1.35 N·m; 0.24 kg) | turns only the gripper, to the handle |
| grippers | Unitree **Dex1-1** (90 mm, 5–120 N, 550 g) | a parallel gripper on sale, built for a humanoid this size, that takes a stiffness in each command and reports its angle and a torque estimate |

**The waist's yaw** (#560's stage (c3); SimNotes, "The waist built"): an
RS03 stood in the pelvis's middle between the hips' pitch motors, its axis
up the pelvis's middle, turning everything above the pelvis's top -- the
torso, the pack, the head and its sensors, the port and the arms -- ±60°,
on a 5 mm turntable plate: +1.73 kg, €320.95 before the contingency (the
part, its two bracket plates, the plate, a connector pair). Each hand works
only its own side of a place without it (#560's table); measured on the
robot's model of itself before it was built (SimNotes, "A waist, measured
before it is built", and "The table's put-downs, measured before the waist
is built"), the yaw reaches past the middle of a table, makes every
pick-up standing tall and, its grip asked the other way round, lets one
stance lay the whole place. It joins one of the four CAN buses: seven
drivers on it, six on the others.

**Not here, and why:** the T2's waist's pitch and roll (the hips bend the
body to a low reach; Ben, 2026-11-05: a pitch only if the stance still turns
as an arm goes out with the yaw built), its head's two (the depth camera is
fixed, pitched at the counter and the floor ahead; a shelf above the head is
out of its view), and its seventh arm joint (redundancy, not reach). Each is
the first joint to add if a stage's measurement comes up short. Nor a force
sensor at either wrist (#544): `pull` asks at most what the standing body holds, 20 N, and shown a
hand's true force in training's physics the standing policy held 60 N, where
the robot's own readings will not do -- the arm's currents read too rough,
and the whole body's (#547), true to a few newtons, comes off the legs'
torques, the policy's own commands: shown it, the policy fell at 20 N --
the part to add if a job needs more, its mass at the wrist re-measured
against every policy.

**One maker for every joint.** RobStride's RS line shares one MIT-mode CAN
frame, one 48 V bus and one driver's algebra, and each part's sheet gives
its torque constant, resistance, output-side inertia, torque-speed table and
overload durations turning and held still. K-Scale's K-Bot, its design
open since K-Scale stopped selling it in November 2025, uses the same parts
at the same joints (RS04 at hip pitch and knee, RS03 at hip roll and yaw,
RS02 at shoulder yaw and elbow), and Hugging Face's LeRobot humanoid buys
RS00/02/03/05.

**What the datasheets leave open, and what the sim does about it:**
- **RobStride's documents disagree with themselves** (the manual against the
  spec sheet): the RS04 is 1.42 or 1.51 kg and holds 120 N·m for 3 s or 10;
  the RS03 weighs 880, 900 or 928 g and turns at 200 or 195 rpm. The sim
  takes the weaker torque, the slower speed and the heavier mass.
- **The continuous rating depends on a heat sink** (the RS04's 40 N·m on a
  345 mm square of aluminium, 35 on 220 × 200 mm): the smaller, nearer a
  leg's brackets. **Held still** a phase carries the current, 1.414× its
  heat turning (RobStride's words), so each part has a stalled rating too
  (`Motor.stall_torque`), and a pose held is judged against it.
- **Unpublished for every RS part:** the rotor's own inertia (the sheet's
  output-side inertia is the joint's armature), backlash (15 arcmin, both
  Steadywin tables' figure for a planetary of the class, stands in),
  thermal resistance (derived from the continuous
  rating: the torque that holds the winding at its limit at 25 °C), and
  friction (0.5 % of peak, Katz's measured ratio on the Mini Cheetah
  actuator; the sheets' no-load currents bound it from above).
- **The MIT speed field clips under the motor:** the RS04 reports ±15 rad/s
  against a 20.9 rad/s no-load speed, the RS03 ±20 against 20.4. A joint
  turning faster reads the field's last count (`humanoid.senses`).
- **The drivers' standby draw** is published only for the RS03 (≤ 40 mA);
  carried for all 25, an upper bound: 43 W of the body's 77 W always on.

**The gripper.** Unitree's Dex1-1 publishes its stroke, force, speed, mass,
size, what it reports and its motor's 1:25 reduction; not its flange, its
rotor or its torque estimate's resolution. Its jaws carry 3.6 kg of reflected
inertia each, the least that holds its drive's line on the sim's 2 ms step
(`parts.Gripper.jaw_armature`, #628; SimNotes, "The gripper's drive on its
line"): any rotor its size reflects more through 1:25. Its grip is judged by
what it reports (the jaws stalled short of closed, the squeeze off its torque
estimate), never by what the jaws touch (`humanoid.senses.GripperSense`).
Passed over: the ROBOTIS RH-P12-RN(A),
every register published but €3,912.36 a gripper, and Inspire's EG2-5C, the
T2's own, 0–20 N with its registers unpublished.

**The pack:** 12S, four in parallel: 48 Molicel P45B, 778 Wh, 3.76 kg with
its BMS, strip and printed case, built here (the build, above). The T2
carries 480 Wh for "2 hours of continuous walking"; this pack is sized by
SimNotes' energy table.

**The sensors** ("The sensors", above), placed for a body 1.4 m tall. The
D435 is fixed in the head, 1.26 m up and pitched 40° down: it sees the
counter's height from 0.12 to 1.64 m ahead and the floor from 0.48 m, and
its colour imager reads the tags within reach (a counter's props, the
station). It sits in the face's dark visor. On the LIDAR head (#581), the
one served, the Camera Module 3 sits in the visor too, pitched 20°, and the
Mid-360S upside down under the cap, its rays leaving 1.41 m up. The camera
head (#837) is a candidate that waits for Ben's word, and has neither: its
colour pair is in the crown above the D435, 1.41 m up, behind a window of
its own, modelled at 17° down ("Open decisions"); the left camera reads the
tags on the walls that mark places, and is the eye a `look` sees through.
The IMU rides the pelvis, under the
waist; the head's sensors ride the waist, and each of their frames is laid
through the waist's encoder as it reads (`perception.mount`).

**The bill.** `humanoid/bill.py`, rendered here and written to
`protocol/parts.json` by `uv run python -m pluggybot.humanoid.bill`: a part
bought off a seller's page keeps its facts in the catalog
(`humanoid/catalog.py`), and the shop's tools are bought here now that the
humanoid is the one build (#559). **Not in it yet:** a gantry to hang its
43 kg from and a bench rig for its first leg; neither is drawn, and the
quadruped's were sized for 10 kg.

<!-- humanoid bom: rendered by `uv run python -m pluggybot.humanoid.bill` from humanoid/bill.py's LINES; edit those, not this -->
Prices and lead times read 2026-10-16, the charging lines 2026-10-30 (the catalog's parts, the shop's among them: 2026-09-28); € incl. 19% VAT; $1 = €0.8770 (ECB, 2026-09-25).

| part | qty | € each | € line | lead time | feeds |
|---|---|---|---|---|---|
| **actuation** | | | **5,307.35** | | |
| [RobStride RS04 joint actuator (9:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride04-qdd-120n-m-integrated-joint-motor-module) `RS04` | 8 | 254.75 | 2,038.00 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_hip_pitch.forcerange`, `left_hip_pitch.armature`, `humanoid.parts.RS04.rated_torque`, +2 |
| [RobStride RS03 joint actuator (9:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride03-qdd-60n-m-integrated-joint-motor-module) `RS03` | 9 | 215.95 | 1,943.55 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_hip_yaw.forcerange`, `left_hip_yaw.armature`, `humanoid.parts.RS03.rated_torque`, +2 |
| [RobStride RS02 joint actuator (7.75:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride02-qdd-17n-m-joint-motor-module-dual-encoders) `RS02` | 4 | 149.95 | 599.80 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_shoulder_yaw.forcerange`, `left_shoulder_yaw.armature`, `humanoid.parts.RS02.rated_torque`, +2 |
| [RobStride RS00 joint actuator (10:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride00-qdd-14n-m-integrated-joint-motor-module) `RS00` | 2 | 129.95 | 259.90 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_wrist_pitch.forcerange`, `left_wrist_pitch.armature`, `humanoid.parts.RS00.rated_torque`, +2 |
| [RobStride RS05 joint actuator (7.75:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride05-qdd-joint-motor-module) `RS05` | 2 | 106.95 | 213.90 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_wrist_roll.forcerange`, `left_wrist_roll.armature`, `humanoid.parts.RS05.rated_torque`, +2 |
| [Amass XT30(2+2) connector pair: power and signal in one (male, female and pins)](https://www.3dptronics.com/electronics/xt3022-connectors-pair) `XT30(2+2)` | 31 | 5.00 /pair | 155.00 | dispatched within 2-3 days, UPS or DHL (3DPTronics, Italy) | — |
| [LAPP UNITRONIC BUS CAN 1 x 2 x 0.22 mm², shielded, by the metre](https://www.conrad.de/de/p/lapp-2170260-1-busleitung-unitronic-bus-1-x-2-x-0-22-mm-violett-meterware-603992.html) `2170260/1` | 15 | 1.98 | 29.70 | 176 m in stock, delivered on 2026-09-30 (Conrad) | — |
| [Silicone wire, 14 AWG (2.08 mm²), 1 m](https://www.mylipo.de/Silikonkabel-14AWG-208mm-schwarz_1) `SK14S / SK14R` | 30 | 2.25 | 67.50 | available now, 1-3 working days (MyLipo) | — |
| **grippers** | | | **1,436.90** | | |
| [Unitree Dex1-1 parallel gripper (Standard)](https://openelab.io/de/products/unitree-dex1-1-robotic-gripper) `Dex1-1` | 2 | 703.45 | 1,406.90 | pre-order: estimated dispatch 10-20 days after ordering; Standard marked sold out (OpenELAB) | `left_gripper.forcerange`, `left_jaw_a.range`, `humanoid.parts.DEX1_1.grip_force_n`, +1 |
| A USB to RS-485 adapter that runs at the grippers' 6 Mbps | 1 | allowance | 30.00 | unknown: none chosen | — |
| **power** | | | **635.90** | | |
| [Molicel INR21700-P45B Li-ion cell (21700, 4.5 Ah)](https://www.akkuteile.de/en/lithium-ionen-battery/size-21700/molicel/molicel-inr21700-p45b-4500mah-li-ion-battery-3-6v-3-7v_100852_3119) `INR21700-P45B` | 48 | 7.00 | 336.00 | ready to ship in 1-2 days (akkuteile.de) | `humanoid.parts.PACK.wh`, `humanoid.parts.PACK.kg` |
| [JBD smart BMS, 10S-17S, 120 A, Bluetooth](https://bikebattery.de/JBD-10S-17S-120A-360A-Intelligentes-Smart-Bluetooth-BMS-RS485-Android-iOS-APP-11S-12S-13S-14S-15S-16S) `10S-17S-120A-BT-UART` | 1 | 112.99 | 112.99 | short stock, 1-5 working days (bikebattery.de) | — |
| [Hilumin (nickel-plated steel) cell strip, 10 x 0.15 mm, 10 m](https://www.akkuman.de/shop/Schweissband-aus-Hilumin-10-mm-015-dick-10-m-lang) `2645314` | 1 | 19.95 | 19.95 | in stock, 1-3 working days (AKKUman) | — |
| [Mean Well DDR-60L-5 DC-DC converter, 18-75 V in, 5 V 12 A, isolated (DIN rail)](https://www.reichelt.com/de/en/dc-dc-converter-60w-5v-12a-ddr-60l-5-p256746.html) `DDR-60L-5` | 1 | 43.80 | 43.80 | in stock, 1-2 business days (Reichelt) | `humanoid.parts.ELECTRONICS_W['compute + cameras']` |
| [Amass XT90-S anti-spark connector pair](https://www.mhm-modellbau.de/part-AM-XT90S.php) `XT90S` | 3 | 4.05 /pair | 12.15 | in stock, 1-2 working days (MHM) | — |
| [Victron MIDI fuse 60 A / 58 V](https://www.klimaworld.com/products/victron-midi-fuse-sicherungen-58v-48v-60a) `CIP133060010` | 1 | 14.29 | 14.29 | in stock, 1-3 working days (Klimaworld) | — |
| [Victron MIDI fuse holder](https://www.offgridtec.com/victron-midi-fuse-sicherung-halter.html) `CIP000050001` | 1 | 10.12 | 10.12 | ships in 1-3 working days (Offgridtec) | — |
| [Silicone wire, 10 AWG (6 mm²), 1 m](https://www.modellbau-skeries.de/p/silikonkabel-10awg-6mm-x-1000mm-rot) `2392 (red), 2393 (black)` | 4 | 4.40 | 17.60 | in stock, 1-3 days (Skeries) | — |
| [NOEIFEVO 50.4 V 5 A Li-ion charger (12S, CC/CV)](https://www.noeifevo.de/products/noeifevo-50-4v-5a-lithium-ladegerat-fur-12s-44-4v-li-ionen-lipo-akku-e-bike-roller-ladegerat-led-anzeige-aluminiumgehause) `HRH-300L-50405-XT60` | 1 | 69.00 | 69.00 | 3-7 working days from its Polish warehouse, 7-15 from China; the page does not say which | — |
| **compute** | | | **327.55** | | |
| [Raspberry Pi 5, 8 GB](https://www.berrybase.de/raspberry-pi-5-8gb-ram) `SC1112` | 1 | 184.90 | 184.90 | in stock, 1-3 days (BerryBase) | `humanoid.parts.ELECTRONICS['pi5 (packed)']` |
| [Raspberry Pi Active Cooler for the Pi 5](https://www.berrybase.de/raspberry-pi-active-cooler-luefter-fuer-raspberry-pi-5) `SC1148` | 1 | 5.90 | 5.90 | in stock, 1-3 days (BerryBase) | — |
| [Raspberry Pi SSD Kit, 256 GB (M.2 HAT+ and NVMe)](https://www.berrybase.de/raspberry-pi-ssd-kit-fuer-raspberry-pi-5-256gb) `SC1675` | 1 | 54.90 | 54.90 | not deliverable now (BerryBase); the 512 GB kit is in stock at Reichelt for €166.10 | — |
| [Waveshare 2-CH CAN HAT+ (MCP2515, isolated) for the Raspberry Pi](https://eckstein-shop.de/WaveShare-2CH-Isolated-CAN-Bus-Expansion-HAT-for-Raspberry-Pi) `27338` | 1 | 29.95 | 29.95 | in stock, 1-3 days (Eckstein) | `humanoid.parts.ELECTRONICS['waveshare_can_hat_plus']` |
| [Waveshare 2-CH CAN FD HAT (MCP2518FD, isolated) for the Raspberry Pi](https://www.welectron.com/Waveshare-17075-2-CH-CAN-FD-HAT_1) `17075` | 1 | 51.90 | 51.90 | in stock (short supply), 1-3 business days (Welectron) | `humanoid.parts.ELECTRONICS['waveshare_can_fd_hat']` |
| **sensors** | | | **1,306.93** | | |
| [RealSense D435 depth camera (active IR stereo)](https://www.digikey.de/de/products/detail/realsense/82635AWGDVKPRQ/9926002) `D435` | 1 | 340.01 | 340.01 | none in stock, the maker's standard lead 14 weeks (DigiKey DE); 21 days at MyBotShop for €419.99 | `depth_eye.fovy`, `humanoid.parts.D435_KG`, `humanoid.model.CHOSEN.depth_pitch_deg`, +1 |
| [Livox Mid-360S 3D LIDAR (360 x 59 deg, non-repetitive scan)](https://funduino.com/en/products/livox-mid-360s-lidar) `Mid-360S` | 1 | 772.95 | 772.95 | only 3 left in stock, 1-3 working days (Funduino) | `humanoid.parts.LIDAR.kg`, `humanoid.parts.ELECTRONICS_W['lidar']`, `perception.lidar.FOV_DEG`, +4 |
| [Livox connection cable: M12 aviation connector to power, Ethernet and signal wires, 1.5 m](https://funduino.com/en/products/three-core-livox-connection-cable) `Livox Three Wire Aviation Connector` | 1 | 89.95 | 89.95 | currently unavailable (Funduino) | — |
| [Rubber-metal buffer, M3 male to male, 8 x 8 mm, natural rubber, Shore A60 (RS PRO)](https://de.rs-online.com/web/p/schwingungsdampfer/1893249) `189-3249` | 4 | 2.51 | 10.03 | temporarily out of stock: 19 ship from 2026-11-30, 41 more from 2026-12-07 (RS) | — |
| [Mean Well DDR-30L-12 DC-DC converter, 18-75 V in, 12 V 2.5 A, isolated (DIN rail)](https://www.reichelt.com/de/en/shop/product/dc_dc_converter_30w_12v_2_5a-256735) `DDR-30L-12` | 1 | 27.10 | 27.10 | in stock, 1-2 business days (Reichelt) | — |
| [Raspberry Pi Camera Module 3](https://www.berrybase.de/raspberry-pi-camera-module-3-12mp) `Camera Module 3` | 1 | 28.90 | 28.90 | in stock, 1-3 days (BerryBase) | `nav_eye.fovy` |
| [Raspberry Pi camera cable, standard to mini, 200 mm](https://www.berrybase.de/raspberry-pi-camera-cable-standard-mini-200mm) `SC1128` | 1 | 1.20 | 1.20 | in stock, 1-3 days (BerryBase) | — |
| [TDK InvenSense ICM-42688-P evaluation board (IMU)](https://www.digikey.de/de/products/detail/tdk-invensense/EV-ICM-42688-P/18634550) `EV_ICM-42688-P` | 1 | 36.79 | 36.79 | 138 in stock, the maker's standard lead 16 weeks (DigiKey DE) | `perception.imu.GYRO_NOISE` |
| **frame** | | | **2,645.40** | | |
| The motors' brackets: two 5 mm 6082 plates a joint, each its motor's diameter square, machined, with their fasteners | 1 | allowance | 1,666.67 | unknown: nothing drawn to quote | `humanoid.model._bracket` |
| The pelvis's and the torso's frame: 3 mm 6082 plates | 1 | allowance | 300.00 | unknown: nothing drawn to quote | `humanoid.model.structure[pelvis_side, pelvis_deck, torso_side, torso_back, torso_top]` |
| The thighs' and shanks' side plates, 5 and 4 mm 6082 | 1 | allowance | 266.67 | unknown: nothing drawn to quote | `humanoid.model.structure[thigh_plate, shank_plate]` |
| The soles: a 6 mm 6082 plate and its 5 mm rubber | 1 | allowance | 86.67 | unknown: nothing drawn to quote | `humanoid.model.structure[sole_plate, sole_rubber]` |
| The upper arms and forearms: 40 x 2 and 35 x 2 mm 6082 round tube, cut to length | 1 | allowance | 40.00 | unknown: nothing drawn to quote | `humanoid.model.structure[upper_arm_tube, forearm_tube]` |
| The ankles' parallelogram rods: 8 x 1.5 mm tube, an M5 rod end at each end | 1 | allowance | 20.00 | unknown: nothing drawn to quote | `humanoid.model.structure[ankle_rod]` |
| The plates the grippers bolt to on the wrists' roll, 6 mm 6082 | 1 | allowance | 66.67 | unknown: nothing drawn to quote | `humanoid.model.structure[gripper_adapter]` |
| The waist's turntable plate over the pelvis, the torso's frame on it: 5 mm 6082 | 1 | allowance | 33.33 | unknown: nothing drawn to quote | `humanoid.model.structure[waist_plate]` |
| The LIDAR's frame in the head: a 6 mm 6082 fin up its back and the plate the unit's base bolts under | 1 | allowance | 66.67 | unknown: nothing drawn to quote | `humanoid.model.structure[lidar_fin, lidar_plate]` |
| [igus igubal KCRM-05 rod end, M5 female, right-hand](https://www.igus.de/product/igubal_KCRM_KCLM?artNr=KCRM-05) `KCRM-05` | 4 | 5.43 | 21.72 | ready to ship in 24 hours (igus) | — |
| [PETG filament, 1.75 mm, 1 kg (DAS FILAMENT)](https://dasfilament.de/produkt/petg-filament-175-mm-schwarz-1-kg/) `F10765` | 2 | 21.00 | 42.00 | unknown: in stock; the page and its terms give no delivery time | — |
| [TPU filament (flexible, Shore 94A), 1.75 mm, 1 kg (DAS FILAMENT)](https://dasfilament.de/produkt/tpu-v2-filament-flexibel-175-mm-schwarz-1-kg/) `F10908` | 1 | 35.00 | 35.00 | unknown: in stock; the page gives no delivery time | — |
| **safety** | | | **291.58** | | |
| [Albright SW80B contactor, 12 V coil, with blowouts (100 A, 96 V DC)](https://www.rijregeling.nl/en/product/albright-contactors-and-accessories/sw80-series/sw80b549-albright-contactor-12v-contactor/) `SW80B549` | 1 | 82.28 | 82.28 | unknown: the page states none (it can be put in the cart) | `humanoid.parts.ELECTRONICS_W['contactor']` |
| [Schneider Harmony XB5AS8442 emergency stop, 40 mm twist-release head, 1 NC](https://www.reichelt.com/de/en/shop/product/emergency_stop_switch_harmony_xb5_twist_unlock_22_mm_1_nc-382385) `XB5AS8442` | 1 | 30.95 | 30.95 | available on 2026-10-01 (Reichelt) | — |
| [RadioMaster Pocket ELRS transmitter (EU LBT)](https://n-factory.de/RadioMaster-Pocket-ELRS-Remote-Control-EU-LBT) `Pocket ELRS EU-LBT` | 1 | 79.95 | 79.95 | ships the same day (n-Factory) | — |
| [RadioMaster ER6 ELRS PWM receiver (LBT)](https://n-factory.de/RadioMaster-ER6-ELRS-LBT-24-GHz-PWM-Receiver) `ER6 ELRS LBT` | 1 | 31.95 | 31.95 | ships the same day (n-Factory) | — |
| [Pololu RC Switch with Relay (assembled)](https://eckstein-shop.de/Pololu-RC-Switch-with-Relay-Assembled-EN) `2804` | 1 | 21.36 | 21.36 | about 8-10 days (Eckstein) | — |
| [Molicel INR18650-P28A Li-ion cell (18650, flat top)](https://www.lipo24.de/products/molicel-inr18650-p28a-2800mah-35a-lithium-ionen-akku-3-6v-3-7v) `INR18650-P28A` | 2 | 5.95 | 11.90 | available, 1-3 days (LiPo24) | — |
| [Mean Well DDR-30L-12 DC-DC converter, 18-75 V in, 12 V 2.5 A, isolated (DIN rail)](https://www.reichelt.com/de/en/shop/product/dc_dc_converter_30w_12v_2_5a-256735) `DDR-30L-12` | 1 | 27.10 | 27.10 | in stock, 1-2 business days (Reichelt) | — |
| [Arcol HS25 wirewound resistor, 47 Ω, 25 W, aluminium housing](https://www.reichelt.com/de/en/shop/product/wirewound_resistor_axial_25_w_47_ohm_1_-233471) `HS25 47R F` | 1 | 2.99 | 2.99 | in stock, 1-2 business days (Reichelt) | — |
| [Hongfa HF115F relay, 12 V coil, 16 A changeover](https://www.reichelt.com/de/en/shop/product/miniature_power_relay_12_v_dc_16_a_1_changeover_contact-260113) `HF115F-012-1ZS3A` | 1 | 3.10 | 3.10 | in stock, 1-2 business days (Reichelt) | — |
| **charging** | | | **370.87** | | |
| [Rosenberger RoPD panel plug, C003-B1 (magnetic, 60 V DC, 25 A): the charge port on the torso's front](https://products.rosenberger.com/_ocassets/db/C003-B1-XXX-Y_DB.pdf) | 1 | allowance | 40.00 | unknown: Rosenberger sells in lots (Rodantech: 150); none quoted | `humanoid.parts.PORT_KG`, `activity.station.BREAK_N` |
| The charge port's funnel, printed in PETG: 70 mm across its mouth, 15 mm deep | 1 | allowance | 1.00 | unknown: printed | `humanoid.parts.PORT_FUNNEL` |
| [Rosenberger RoPD cable jack, C003-03 (25 A), on Rosenberger's C003 cable: the station's plug](https://products.rosenberger.com/_ocassets/db/C003-03-XXX-Y_DB.pdf) | 1 | allowance | 45.00 | 6 weeks (Powell) | `activity.station.JACK_LEN_M`, `activity.station.PLUG_R_M` |
| [Mean Well NPB-750-48 charger (42-80 V CV, 11.3 A CC, 93 %): the station's](https://www.meanwell.com/Upload/PDF/NPB-750/NPB-750-SPEC.PDF) `NPB-750-48` | 1 | 164.87 | 164.87 | unknown: RS Belgium gives none; Jameco 14 weeks | `activity.station.CHARGE_A` |
| [Tecna 9300 tool balancer (0.2-0.5 kg, 1.6 m stroke): draws the plug home](https://www.westermans.com/assets/products/18927/files/8886/dcb0000002_rev.04_v2_generale-bilanciatori_en_09-2021r-1.pdf) `9300` | 1 | allowance | 120.00 | unknown: none quoted | `activity.station.BALANCER_N` |
| **spares** | | | **931.98** | | |
| [RobStride RS04 joint actuator (9:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride04-qdd-120n-m-integrated-joint-motor-module) `RS04` | 2 | 254.75 | 509.50 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_hip_pitch.forcerange`, `left_hip_pitch.armature`, `humanoid.parts.RS04.rated_torque`, +2 |
| [RobStride RS03 joint actuator (9:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride03-qdd-60n-m-integrated-joint-motor-module) `RS03` | 1 | 215.95 | 215.95 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_hip_yaw.forcerange`, `left_hip_yaw.armature`, `humanoid.parts.RS03.rated_torque`, +2 |
| [RobStride RS02 joint actuator (7.75:1 planetary, FOC driver, CAN, MIT mode), 48 V](https://openelab.io/products/robstride02-qdd-17n-m-joint-motor-module-dual-encoders) `RS02` | 1 | 149.95 | 149.95 | pre-order where none is in local stock; ships from Shenzhen (OpenELAB's terms) | `left_shoulder_yaw.forcerange`, `left_shoulder_yaw.armature`, `humanoid.parts.RS02.rated_torque`, +2 |
| [Molicel INR21700-P45B Li-ion cell (21700, 4.5 Ah)](https://www.akkuteile.de/en/lithium-ionen-battery/size-21700/molicel/molicel-inr21700-p45b-4500mah-li-ion-battery-3-6v-3-7v_100852_3119) `INR21700-P45B` | 4 | 7.00 | 28.00 | ready to ship in 1-2 days (akkuteile.de) | `humanoid.parts.PACK.wh`, `humanoid.parts.PACK.kg` |
| [Victron MIDI fuse 60 A / 58 V](https://www.klimaworld.com/products/victron-midi-fuse-sicherungen-58v-48v-60a) `CIP133060010` | 2 | 14.29 | 28.58 | in stock, 1-3 working days (Klimaworld) | — |
| **shop** | | | **1,304.81** | | |
| [Korad KA6005P lab power supply, 0-60 V, 0-5 A, safety terminals](https://www.welectron.com/Korad-KA6005P-Benchtop-Power-Supply-Safety-Terminals) `KA6005P` | 1 | 239.00 | 239.00 | in stock, 1-3 business days (Welectron) | — |
| [UCAN V1.0 USB-CAN adapter (candleLight firmware)](https://eckstein-shop.de/ucan-v1-usb-can-adapter) `OP00014` | 1 | 8.99 | 8.99 | in stock, 1-3 days (Eckstein) | — |
| [keenlab kWeld spot welder, complete kit, cables assembled](https://www.keenlab.de/index.php/product/kweld-complete-kit/) `kWeld complete kit` | 1 | 210.63 | 210.63 | 28 in stock (keenlab) | — |
| [keenlab kCap ultracapacitor module for the kWeld](https://www.keenlab.de/index.php/product/kweld-ultracapacitor-module/) `kCap` | 1 | 153.51 | 153.51 | 41 in stock (keenlab) | — |
| [Engineer PA-09 crimping tool (JST-PH/GH class, AWG 32-20)](https://www.kiwi-electronics.com/en/jst-crimping-tool-pa-09-916) `PA-09` | 1 | 47.59 | 47.59 | 31 in stock, ships the same day (Kiwi, NL) | — |
| [Knipex 97 62 145 A ferrule crimping pliers, 0.25-2.5 mm²](https://www.reichelt.com/de/en/shop/product/crimping_pliers_for_end_sleeves_ferrules_-184328) `97 62 145 A` | 1 | 30.80 | 30.80 | in stock, 1-2 business days (Reichelt) | — |
| [Pine64 Pinecil V2 soldering iron](https://eleshop.de/pinecil-smart-mini-tragbarer-lotkolben.html) `PINECIL-BB2` | 1 | 39.90 | 39.90 | in stock, ships the same day (eleshop) | — |
| [UNI-T UT161E true-RMS multimeter](https://eleshop.de/uni-t-ut161e.html) `UT161E` | 1 | 95.60 | 95.60 | expected on 2026-10-07 (eleshop) | — |
| [Proxxon MicroClick MC 5 torque wrench, 1-5 N·m, 1/4"](https://www.reichelt.com/de/en/shop/product/micro-click_torque_screwdriver_5_s-91768) `23347` | 1 | 77.99 | 77.99 | in stock, 1-2 business days (Reichelt) | — |
| [Wera 950 PKS/9 SM N metric hex key set, 1.5-10 mm](https://www.reichelt.com/de/en/shop/product/spanner_set_hex_950_pks_smn_9-pieces-169289) `05133163001` | 1 | 21.80 | 21.80 | in stock, 1-2 business days (Reichelt) | — |
| [Bambu Lab P1S 3D printer (printer only)](https://eu.store.bambulab.com/products/p1s) `P1S` | 1 | 379.00 | 379.00 | ships from the EU warehouse in 1-3 business days (Bambu Lab) | — |

| | € | $ |
|---|---|---|
| priced lines | 11,776.59 | |
| allowances (nothing designed yet) | 2,782.68 | |
| contingency, 15% | 2,183.89 | |
| **total** | **16,743.16** | **19,092.23** |

**The allowances**, each a sum set aside, never a price:
- **A USB to RS-485 adapter that runs at the grippers' 6 Mbps** (grippers), €30.00: an FTDI-class USB to RS-485 adapter good for 6 Mbps; none chosen
- **The motors' brackets: two 5 mm 6082 plates a joint, each its motor's diameter square, machined, with their fasteners** (frame), €1,666.67: fifty machined 6082 plates with their fasteners, at €33.33 a machined part (#379's rate for the quadruped's legs: €800 for twenty-four)
- **The pelvis's and the torso's frame: 3 mm 6082 plates** (frame), €300.00: eight 3 mm 6082 plates, as #379 priced the quadruped's frame (€300 for six to eight): AluFritze's configurator prices a plain 300 x 150 mm one at €20.02; a plate with holes is priced from its drawing
- **The thighs' and shanks' side plates, 5 and 4 mm 6082** (frame), €266.67: eight machined side plates at €33.33 a machined part (#379's rate)
- **The soles: a 6 mm 6082 plate and its 5 mm rubber** (frame), €86.67: two machined sole plates at €33.33 a machined part (#379's rate), and €20 of 5 mm rubber sheet
- **The upper arms and forearms: 40 x 2 and 35 x 2 mm 6082 round tube, cut to length** (frame), €40.00: 0.8 m of 6082 round tube in two sizes, cut to length; not priced for this bill
- **The ankles' parallelogram rods: 8 x 1.5 mm tube, an M5 rod end at each end** (frame), €20.00: two 0.34 m rods cut from 8 mm tube and threaded M5 at each end
- **The plates the grippers bolt to on the wrists' roll, 6 mm 6082** (frame), €66.67: two machined plates at €33.33 a machined part (#379's rate), drawn when the gripper's flange is known (Unitree does not publish it)
- **The waist's turntable plate over the pelvis, the torso's frame on it: 5 mm 6082** (frame), €33.33: one machined part at €33.33 a machined part (#379's rate)
- **The LIDAR's frame in the head: a 6 mm 6082 fin up its back and the plate the unit's base bolts under** (frame), €66.67: two machined parts at €33.33 a machined part (#379's rate): the cap is printed, the fin that carries it 6082 (a printed fin as thin would sway with the unit on it)
- **Rosenberger RoPD panel plug, C003-B1 (magnetic, 60 V DC, 25 A): the charge port on the torso's front** (charging), €40.00: the cable jack's listed $43.58
- **The charge port's funnel, printed in PETG: 70 mm across its mouth, 15 mm deep** (charging), €1.00: 25 g of PETG
- **Rosenberger RoPD cable jack, C003-03 (25 A), on Rosenberger's C003 cable: the station's plug** (charging), €45.00: $43.58 at Powell
- **Tecna 9300 tool balancer (0.2-0.5 kg, 1.6 m stroke): draws the plug home** (charging), €120.00: a light tool balancer; none quoted
<!-- /humanoid bom -->

---

## Open decisions

- **The D435's streaming draw.** The sim carries 2.0 W
  (`humanoid.parts.ELECTRONICS_W`; `power.DEPTH_CAMERA_W`), the
  community-measured ~1.9 W streaming depth with the projector, against the
  datasheet's 3.40 W for depth and 1080p colour at once.
- **The depth error a camera robot is simulated and judged at: our estimate
  of the part (k = 0.0036, about a third of the sheet's bound, no bias) or
  the datasheet's bounds** ("The depth camera", above). No unit has been
  measured. `serve.py` serves the first unless `--d435` / `$PLUGGY_D435`
  names our datasheet setting (`datasheet`, or `datasheet-` with the two
  robots' signs exchanged; docs/Webserver.md).
- **The colour pair itself**: two B0445 with LN012 lenses in place of the
  Camera Module 3, or the fallback below.
- **The pair's pitch: 17° or 21.1°.** 21.1° keeps the counter strip
  nearest the robot in a `look` (cut off 0.48 m ahead at 17°, 0.42 m with
  the Camera Module 3); it costs sight of an obstacle at the top of the
  robot's own head out to 0.60 m (0.36 m at 17°). Placing from the pair's
  pictures was studied at 15°, then built and flown at 17° on a branch
  (`loop-cam-views`) and left off; the lost search's near look, the
  one placing the pair's left camera does, is flown at whichever is chosen.
- **A padded rim on the crown.** Falling onto its right side, the LIDAR
  head's cap and TPU rim met the floor at 5.9 and 6.3 kN peaks, the crown
  at 6.6 and 7.3 (the sim's stiff contacts: they compare the heads, not
  real impacts); both heads stood up after every fall. A bench drop test
  settles what a printed crown withstands. With a rim, the TPU line stays.
- **Synchronisation: software, or a trigger wire** (a pad on the B0445,
  unconfirmed): a bench film of one flashing LED on both cameras.
- **The fallback (candidate D):** both cameras on ONE camera port through
  a two-camera board, the Camera Module 3 kept; not known whether such a
  board exists for the IMX296, nor its price, draw, driver or frame size.
- The build's own are #379's: "Watch before ordering", above.
