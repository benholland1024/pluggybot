# Hands — the humanoid's manipulation vocabulary

The verbs a mind writes a procedure in to work with the humanoid's hands
(issue #525): the verb set, what each says and how it fails, the language
around it, the capability check that gates it, and the migration from
#493's practice verbs. Every demo after #493 (#465) and #487's skill
library stand on this vocabulary.

Read alongside:
- `docs/SimNotes.md`, "The force move (issue #525)", "Stepping toward
  the work" and the force move's three #547 sections, to "The force loop"
  -- how each number here was measured. This doc says what the constraint
  is.
- `docs/Challenges.md` §10 -- the three new checks' graders.
- `docs/Evaluation.md` §4 -- practice first, and the arms the vocabulary
  replaces.
- `procedure/steps.py` (`HANDS_VERBS`, `hand_facts`) and
  `humanoid/reach.py` (`Reach.pull`): the code. The verbs' own text is what
  a mind is shown; this doc does not repeat it.

---

## 1. What was studied

**Robot motion primitives.** Industrial controllers move a tool by joint
(MoveJ), along a line (MoveL), an arc (MoveC) or a path of points blended
into one motion (MoveP). Contact work adds three kinds of force control: a
GUARDED move (a position move that stops on a force), a FORCE MODE (UR's:
the tool pushes with a set force along chosen axes and is position
controlled along the others), and HYBRID position/force control (Raibert
and Craig 1981), which splits the task frame into the directions a contact
constrains and the ones it leaves free -- Mason's (1981) natural and
artificial constraints. Impedance control (Hogan 1985) makes the arm a
spring; admittance closes a loop on a measured force and moves the
command. Kröger, Finkemeyer and Wahl's manipulation primitives are a hybrid
move plus a stop condition, the unit a program is built from. Opening doors
and drawers without a model of them (Karayiannidis et al. 2013; Jain and
Kemp's equilibrium point control) comes down to letting the mechanism's
constraint steer a compliant hand and reading the way it went.

**Human manipulation.** Cutkosky (1989) and Feix et al.'s GRASP (2016) sort
grasps by power against precision and by which surfaces of the hand
oppose; a two-jaw gripper has one, the pad-against-pad pinch. Bullock, Ma
and Dollar (2013) sort manipulation by contact, whether it is prehensile,
whether the hand moves, and whether anything moves within the hand -- a
light grip that lets a held object turn between the pads is "within hand,
motion at contact". Non-prehensile work (Mason; Lynch: push, slide, pivot,
tilt) is what a hand does without grasping. Two hands together (Guiard
1987; Krebs and Asfour 2022) usually divide into a hand that holds a frame
and a hand that works in it.

**This body.** Two Unitree Dex1-1 two-jaw grippers (90 mm stroke, 5-120 N a
pad, adjustable: `humanoid/parts.py`), each on a six-joint arm whose grip
reaches 0.58 m from a shoulder 1.15 m up; the hand's force read off the
whole body's motor currents through the robot's model of itself while the
hand is out and the body stands -- the legs feel what a straight arm
carries through its structure (#547: within a newton every way on a bench,
SimNotes) -- else off its arm's; the
grip's own word -- its jaws' gap and
squeeze; the colour camera's tags (a face's middle, the way into it, which
way its edges run); the D435's depth (`measure`); a posture -- the
pelvis's height and the trunk's pitch -- that the standing policy holds;
and its feet, which the walking policy moves.

## 2. The principles

1. **Two kinds of hand move, and only two.** A POSITION move puts the hand
   where it is told (`reach`, `move_hand`, `withdraw`). A FORCE move pushes
   with a force along a way and lets what the hand holds take it (`pull`):
   the one thing no composition of position moves can do, because its loop
   closes on what the hand feels every command (100 a second), inside the
   verb. A procedure's loop runs between verbs (100 rounds, 200 verb calls
   at most); a hinge's steer needs every command. Either kind may stop on a
   reading (#554, §3's end): the one reaction a procedure gets inside a
   move. The feet have a move of their own, `step`, with the hands home and
   empty.
2. **Every report is a sensor, every failure readable.** What a verb did
   rides `read(...)`, and `if verb(...)` reads its failure without ending
   the procedure. ⚠ A procedure's `read` moves nothing: every sensor is
   what the body last measured, a hand's place as its arm's loop last read
   it, at most 0.01 s old -- and none where that loop is not reading:
   before its first reading, and while a get-up has the legs (#721: read
   afresh, a read nobody acted on drew on the drivers' noise and moved the
   flight). A verb's own record of what its hand felt still reads its
   joints afresh, as part of the verb.
3. **No verb knows a job** (Ben's call 2 on #493). No verb is a lid, a
   drawer, a door or a swing; each is generic, for any object.
4. **A verb earns its place by doing what no composition can.** A swing is
   a path and the maths; a re-aimed pull is two pulls and a `read`. Those
   are skills a robot writes for itself (#487, demo 3).
5. **The posture is the body's; where it stands is the procedure's.** Every
   hand verb chooses the posture its whole motion is followed from, and a
   procedure never names one; `step` moves the feet, and the hand verbs
   take their postures from where they then stand. ⚠ While one hand is out
   holding something, the other's `reach`, `move_hand` and `pull` take none
   but the one the body is in (#719's option 2: a rise and a turn asked with
   the other hand's jaws on a lever tipped the body over backward), and say
   so where it does not reach; a piece carried at the side keeps nothing.

## 3. The verbs

| verb | what it does | its report | how it fails | built from |
|---|---|---|---|---|
| `spot(tag)` | stands still and looks for a tag, named by its number as its text says (#640), in its colour camera, which looks down -- as it stands, then bowing lower (`SPOT_GAZES`) until it sees it -- and stands up again; its text says what that camera takes in, off the model (#660: its picture 19 to 61 deg below level and 34 deg either side of where the head faces at its top and more than 50 at its bottom, a thing at x in the stance frame in it only if lower than (1.27 - 0.34 x) m over the floor, the whole of a tag inside it, a small block's tag read to about 1.5 m; and #728's option 2: none of its bows brings in a tag beside the picture higher than 0.5 m over the floor, `SPOT_BOW_SIDE_UNDER_M`, the statue's 0.44 m rounded up to a tenth -- lower, near the bottom's corners, a bow takes some in -- and turning swings the picture) | `spot.x/y/z` (the face's middle: of a small block with its tag on every face, the face seen most square-on, as its text says, #650), `spot.nx..nz` (into the thing it is on: which face), `spot.ex..ez` (along an edge), `spot.range` | not in its picture from where it stands, or too far: the refusal names the colour camera and the top of its picture, which no bow raises (#660), and its sides, which no bow of its own widens higher than 0.5 m over the floor (#728; the run's History line says them only where they move nothing else in it, else the top alone) -- or, where a bow was held, the top and what stood in front of its head and how far it bowed (#717: a bow goes no deeper than leaves its head's front 5 cm short of what its LIDAR reads at its head's height, and none where the head is that near already), never the sides as well, which beside it would not fit History's line (#629) | the colour imager's tag detector (`perception.tags`), `Body.gaze_routine` |
| `watch(tag)` | keeps the colour camera (`spot`'s; its text gives the top of its picture, off the model, #660) reading a tag, by its number as `spot`'s, while the procedure goes on, 15 pictures a second, each read 0.1 s after it was taken; ends with the procedure or the next `watch`, one that fails before it begins too (#686) | as `spot`'s, where the newest picture that showed it put it (`watch.*`; of a small block, the face that picture shows most square-on, so which face can change as it moves, #650), and `watch.seen` (whether the newest picture shows it), `watch.age` | not in view as it begins: it watches on | `spot`'s decode, placed through the robot's model of itself as its arm's loop last posed it (`perception.watch`) |
| `measure(x, y)` | the depth camera's look at what stands within 0.45 m of (x, y) (`MEASURE_NEAR_M`, its text says so): the top under (x, y), the highest flat height (its points spread across the plane, `box.FLAT_ACROSS`) that 30 of its points within 2 cm of it stand at, whatever stands lower, read off its own run of flat bins, and that face alone (`MEASURE_AT_M`, `box.top_height(least=)`, `box.joined`, #704), or where there is too little of a flat top there (a strip under about 1 cm wide is none), or too little of it to read its ends, the highest within the window holding a quarter of the fullest | `object.top/near/far/left/right`, and `object.under` (1 for the top under the point, 0 for the window's); an end reads only where the camera saw past it (#630, #636): the top running on past the window, off the picture or out of the part's range (0.17 to 3 m), or on past where it reads, leaves that end no reading, and its read says which. `object.near_taller` (`far`, `left`, `right`) reads 1 where something taller stands just past an end, which then reads where the free top stops | no flat top seen, 6 cm over the floor or more (`box.FLOOR_M`: lower, the floor's own noise) | the D435's pictures (`Body.depth_pictures`) and `perception/box.py` |
| `reach(hand, x, y, z, fingers, jaws, stiffness)` | the grip to a point, turned as asked or as the arm finds; out to a point short of it -- straight in joint space, or round by its side where straight would sweep the arm low ahead of the robot (`Reach.way_out`, the way home's judgment) -- then in along the fingers, a hand that arrives pushing on along them past 33 N eased to where it is, as before a close (`reach.ARRIVED_EASE_N`); a turn asked, the point is carried through the turn the body's legs count until the hand goes in, so a body that swivels as it bows still reaches the place it was given (#837; SimNotes, "A hand's place carried through the turn") | `hand.x/y/z`, `hand.fx..fz`; `reach.dx/dy`, `reach.turn` (where the stance went while it ran, in the frame it stood in before, by its legs' reckoning as `step.*`, however it ended: a posture swivelled Luca's feet 15-26 deg, #746; `dx` and `dy` 0 where both soles read planted at every one of the legs' readings as it ran and it turned under 5 deg, #803: the reckoning read a bow's pelvis carried over planted feet as the feet moving, and the soles' heights never see a flat swivel, which the turn does) | out of reach (and whether the other hand could, as asked or turned another way), turned as asked or not -- or, the other hand out holding something, that the body kept its posture and the hand does not reach from it (#719: never what the holding hand could do), and whether turned another way it does; each planned as that reach would be, kept where the other hand holds something; stopped short (on its way in, out of reach or pushing on something -- a hand stopped on a push held where it is, at its command's turn, pressing on nothing, so what comes next begins where the hand is: held at the command it drove on to, a jaw pressed on a chest's bracket was dragged back over it by the withdraw and the robot went over, #750 -- but where its arm cannot hold that turn there, held at the command it drove on to and pressing as before; on its way out, caught on something, its own body too, so that what its arm reads would tip the body toward the hand past 20 N m -- for 0.03 s running while the body still takes its posture, #708 -- or, from a hand held where a push stopped it, its arm sent nowhere since (a shut leaves it so, and a way out from it stopped on its way gives it back), pressing on what it pushed, so that what its arm reads would tip the body away from the hand or back past 15 N m for 0.2 s running with the arm 0.2 rad behind its command, #821, or, a hand that holds something, pressing on whatever it met so for 0.1 s running, #837), its words saying which (#743: told both, a robot read a push on the cube's board as a stance too close), judged on the run of ticks behind the stop: the push where it held at least half of it, at the hardest it read, else out of reach (on the stop's tick alone, a push's last dip or a lone spike named the other); kept off another robot (#678: every way out, or home from there, would meet the body of another robot its LIDAR sees as it begins -- nothing moves, and the words say where that robot stands and what the other hand's way would do); kept off its own body (#722: a hand already out whose every way there -- straight, by its side or drawn in -- would pass through its own torso or head -- nothing moves, "own body"; and #726: every plan that reaches -- in each posture it may take, each of its arm's solves, the grip half a turn round too -- would put the arm in its torso or head at the goal or at the point short of it it comes in from -- nothing moves, "own body", where a plan that keeps clear was taken before any); kept off what its depth camera saw (#747: every plan whose posture, taken as the arm sets off, would swing a part of either arm more than 5 mm into a face it saw where its arms swing -- the work round its goal aside -- nothing moves, "swing", saying which part and where; a plan that keeps clear is taken before any, and one taken after a plan was passed over is the one the hand goes in from, its look taking none). ⚠ What it touches on its way in under the blocking force can hold it a few cm short while it holds: the hand's place says where (§5), and one that stopped short on its way says how far from where it was asked its grip was as it stopped, along and across its fingers (#711) -- or, caught or pressed on its way out, how far alone (#743: its fingers had not begun their way in). ⚠ One that holds says nothing of how short: its body routine ends as its command arrives, the hand still coming in and its force read as a holding hand's, and a tenth of the grips that read held so touched nothing (SimNotes, "Stepping toward the work") | the arm's IK on the robot's model of itself, a planned posture; another robot as its look placed it (`HumanoidMission.keep_out`, `Reach._kept_off`) |
| `via(hand, x, y, z, turn)` | adds a point to the hand's next move; nothing moves | -- | a path holds 40 points | -- |
| `move_hand(hand, x, y, z, speed, stiffness, turn)` | a hand that is out carried along a line, or through its `via` points, as ONE motion from one posture, the line and its end staying where they are in the room while the body turns on its feet (#837, as a `reach`'s point); asked a turn, there once its place and its turn are (#767: its command's turn too, then the hand within 0.1 rad of it, the solve's own, beyond the turn its solve misses it by and the hand's own off its kept turn as it began; so a turn under about 6 deg can read there with the hand not turned) | `hand.x/y/z`, `hand.fx..fz`, as `reach`'s hand readings (never `reach.*`: where the feet went is a reach's and a withdraw's, #746); `move_hand.short` (how far short of where it was going the hand ended, by its own reading, however it ended -- none after a hand not out or a fall, #774 (b)) | not out (a hand whose way home stopped short and left it held is told so, never what holds it nor where, #827); out of reach (planned or partway; from the posture the body is in, where the other hand is out holding something and another posture would reach, #719, or where the hand holds nothing and read a push past 20 N, #699 -- and ended there where that push tipped the body away from the hand past 15 N m for 0.2 s, its arm let go of it where its drivers read it, #782; or ended where it is, the hand empty and not on its way back in, once the body stands under 4.5 cm from an edge of its soles the hand is out past, `reach.TOES_ROOM_M`), held back (still more than 1 cm short, by its own reading, 1 s after its command got there -- or, asked a turn, its place there and its turn not: its words say how far short, or how far off the turn, and name no cause, #774 (b), #767; `move_hand.short` reads the place's, and no reading carries the turn's -- a load sags the hand short, and an empty one truly within the 1 cm read further; a retry of a turn just held back can read there with the hand still off, its offset carried in as sag; judged on its place alone, a turn on the spot read "arrived" with its command still turning and the next move kept that half-made turn, #767); a grip it began with lost on its way, where the hand is, as a pull's ("let go", #742: carried on, jaws slid off the board's edge they had shut on and the empty hand "arrived"; a procedure's carry, never the loop's own -- and one whose stop condition is its own grip, `until="right.held", below=...`, ends as that condition's stop: the rule reads the grip inside the physics step, the condition between steps, so where their phases align the rule always came first) | `Reach.carry`, `path_for` |
| `pull(hand, dx, dy, dz, force, distance, speed, give)` | THE FORCE MOVE (§4), at most 20 N: what the standing body holds, pushing away around two thirds of it (#544) | `pull.moved`, `pull.force` (the hardest along its way, as felt), `pull.held` (1 if it ended held fast by what it pulls, or drew its body over its toes on it, `reach.DRAWN_ROOM_M`: none of its arm's joints on its stop, #650, #744), `pull.reach` (1 if it could reach no further, #744: Rowan asked which -- or was ended there, empty and not pulled back in, its body under 4.5 cm from an edge of its soles the hand is out past, `reach.TOES_ROOM_M`), `pull.joint_end` (1 if one of its arm's joints read at an end of its range as it ended, within `reach.JOINT_END_RAD` (5 mrad) of it or past it by its drivers, whatever ended it, #744: held fast at its own wrist's end, Luca read the lid's open stop), `pull.dx..dz` (the way the hand was going at its end) | reads false only for an argument refused, a hand not out (one whose way home stopped short and left it held is told so, #827), a way all 0 or a fall, as its text says (#650), and none of its readings is left then; stopped short any other way (held fast, let go, out of reach, feet moved, out of time) it is ok. The rest of why it stopped -- let go, its feet moved, out of time -- is the record's, which a practice's mind is shown and a served robot is not | `Reach.pull` |
| `close_hand(hand, force)` | shuts the gripper with at most `force` a pad, 5-120 N, a hand pressed on what it met eased to where it is first (`Reach.ease`) | `hand.held`, `hand.gap` | closed on nothing it holds | the Dex1-1's torque limit, its encoder and current |
| `open_hand(hand)` | opens the gripper | -- | -- | -- |
| `withdraw(hand)` | its gripper opened first, whatever it says it holds -- one already open its whole stroke left as it is -- and `GRIP_S` given to it before the hand moves (#669: jaws left shut on a lever held the hand, and the way home levered the trunk over; SimNotes, "Letting go before the way home"); then the hand back along its way in (from a hand held where a push stopped it -- its arm sent nowhere since, or a way out from it stopped on its way -- held as a way home is, below, where what its arm reads would tip the body away from the hand or back past `HOME_TIP_NM` for `HOME_TIP_S` running, #821: a jaw left pressing on a drawer cabinet's top was dragged back over it and the robot went over; SimNotes, "A hand a push stopped, dragged on its next move") -- but one stopped on its way out from rest, its line in not begun, goes home from there at once: it came in along none (SimNotes, "A hand caught on its way out goes home from where it is") -- then the arm home: straight, or out to its side first and lowered there, its shoulder pitched back, where that keeps the arm higher in front of the robot than straight would (SimNotes, "The way home") -- but a hand whose last move was a `pull` with `give`, begun closed on something, elbow first and then by the side, which draws it back from a shut lid's knob where either other way often took it on through the lid's handle (SimNotes, "A hand that let go of a lid goes home elbow first"), unless none of the arm is ahead of the front or the body going home beside it leaves straight clear; off the stand, an arm with none of it ahead of the front has its command home before the stand is asked, as it was judged (#693; SimNotes, "The way home flown in the posture it was judged in"); ok once its drivers read it home, the trunk then waited on still in the stand; read off its rest `HELD_S` with its rest commanded, the way home is held: raised `LIFT_M` and sent home again `LIFTS` times -- never with another robot by, nor held with the trunk rolled past `TIP_ROLL_RAD` (#693's leftover (a), round 2: raised, the next way home dragged the jaw again) -- then left where it is held, pressing on nothing, the stand then asked keeping the waist where it is (#785: rising and turning home with the held arm fixed to it, the held hand swung into a cupboard's door) (#693's family; SimNotes, "A way home something holds"); and so on its way, where its drivers read the arm more than `STALL_RAD` off its command for `STALL_S` running (#693's withdraw case: walked on, a jaw on a top's edge wound the arm up and it snapped home; SimNotes, "A way home whose arm stalls"), and on its way or at its rest where its drivers read the arm more than `TIP_BACK_LAG_RAD` off its command while the trunk, as its IMU reads it, tips back `TIP_BACK_RAD` off the posture its legs hold, or rolls `TIP_ROLL_RAD` either way off level, for `TIP_BACK_S` running (#693's second path: a jaw dragged over a counter's top shoved the body back with the arm neither stalled nor reading it; SimNotes, "A way home that tips the body back"; and its leftover (a): crouched, the drag rolled the trunk before it tipped it back; SimNotes, "A way home that rolls the body"), and on its way or at its rest where what its arm reads would tip the body away from the hand, or back over its heels, past `HOME_TIP_NM` (15 N m) for `HOME_TIP_S` running (#818: an open hand come down on a counter's edge, its arm's command walking on, pushed the robot over backward; SimNotes, "A withdraw's way home that shoves the body over"); raised, its hand goes straight up, its turn let go where its arm cannot keep both (#818; whatever held it, #825) | `withdraw.dx/dy`, `withdraw.turn` (where the stance went while it ran, as `reach.*`, #746, #803) | held (something holds it: at once where it is left held, else not home by `RELEASE_S`); a fall; kept off another robot (#678: every way home would meet the body of another robot its LIDAR sees as it begins, judged before the let-go -- nothing moves, its gripper as it was) | the gripper's own command (`Gripper.opened`, `HumanoidMission.let_go_routine`), `Reach.way_home` on the robot's model of itself, `Reach.home`, `Reach._homed`, `Reach._stalled`, `Reach._leaning_back` (the IMU), `Reach._shoved` (the force its arm reads), `Reach._straight_up` |
| `step(ahead, left, turn)` | the feet to the work, its hands home first -- a hand that holds carried at its side, as every walk carries it (#682, §7); an arm whose way home was held, left where it is held, goes with it there, its report saying so (`armHeld`, #693's family), and its hands' ways home are held so at once where what an arm reads tips the body away from its hand past `HOME_TIP_NM` (15 N m) for `HOME_TIP_S` (0.2 s) running (#693's live family of 11-18: after a pull toward the body the way home swung the open jaws through what was pulled, and the robot went over backward; SimNotes, "A way home that shoves the body back"), and, as every way home is, where its drivers read the arm more than `STALL_RAD` off its command for `STALL_S` running (#693's withdraw case; SimNotes, "A way home whose arm stalls") or, the arm held back past `TIP_BACK_LAG_RAD`, the trunk tips back `TIP_BACK_RAD` off the posture its legs hold, or rolls `TIP_ROLL_RAD` either way off level, for `TIP_BACK_S` running (#753: sent home again from where it was held on a counter's top, the jaw dragged and the robot went over backward; SimNotes, "A way home that tips the body back") -- as `drive_to`'s, `face`'s and `find`'s do: a turn on the spot, closed on the stance's own heading (#649; within a degree or two of what is asked), then a walk in the frame it then stands in -- one motion, or ahead then left where the walker would skew it -- and a stand, the legs back to the standing policy once both soles read planted, the walker held still up to 1.2 s past its 0.8 s settle for it (#740: after a sidestep it steps on in place; SimNotes, "The step's hand-back once its soles are planted"); the feet walk in strides, about 5 cm of the stance's, and a walk asked under 6 cm may take none | `step.dx/dy` (where the stance went, in the frame it stood in before), `step.turn`; the verb's text turns a place read before into the frame after; `feetDown` false where its legs went back before both soles read planted (#740) | too short (a walk asked at least 1 cm that its own legs reckon went under it, #649), turned short (a turn whose pulses ran out still 2 deg off, its feet held), blocked (nowhere in its first 2 s, or under 1 cm in a second after -- its words say which, and what its legs counted, never what stood there, #751; or kept off another robot as a walk is, #670: its middle 0.65 m from that robot's, 1.2 m from one fallen, and begun nearer it goes only away -- one any of whose walks would head nearer neither turns nor moves; or that robot's body inside the walks' front stop turned to its way, 0.40 m along it and 0.27 m either side, off its returns alone in the scans the step takes -- each judged where its stride's carry would take it, and saying how; or kept off a wall, #717: its LIDAR 0.30 m off what that reads at its head's height, 1.05 m up, or its middle 0.20 m off what its depth camera has seen at its knees, 0.6 m down, remembered where its belief placed it -- ahead along its way, and begun nearer it goes along but no nearer), pressed (its scans of the room say it went under half of what its legs count, these 4 cm or more, #718: `step.*` then the scans' -- or under 0.8 of it where its walk stalled once under way, judged on that walk alone, #766: a hand at its side pressed on a counter held the body back while its legs counted on), fell, out of time (not done 15 s after it began, 20.8 with a turn; its text says this and the stall's windows beforehand, #766 (b)); and, before anything moves, a hand out whose every way home -- or to its carry pose, holding -- would meet another robot's body (#678, `Body.arm_kept`: a step brings the arms home, or to its side, first) -- as `drive_to`, `face` and `find` refuse too. ⚠ A turn's shuffle moves the feet 2-6 cm the report does not count, a sidestep's first slide from the stance a reach leaves 1-4 cm, and `step.dy` counts a sidestep 1-3 cm short, one going left after a step ahead up to 10 cm or more | the walking policy, the legs' odometry |

Beside them stay `wait` and `move(axis, target)` -- the motor level, one arm
joint walked to a setpoint -- and the sensors `time` and each hand's place,
force, `held` and `gap`. A verb that never ran leaves no reading behind
(a call a computed argument refuses included, `steps.forget_readings`, #650),
nor one whose last call failed, and reading it says that call failed, never
that the verb has not run (#686) -- in that run: the next one's read of a
verb it never called says it has not run (`steps.end_run`); and a humanoid
with a hand out keeps its posture to look (a bow would carry the hand with
it).

**A move that stops on a reading** (#554; `steps.GUARDED_VERBS`, behind
`WorldFacts.guarded`, the practice's flag): `reach`, `move_hand` and `pull`
each take one stop condition after their own arguments, `until="<sensor>"`
and `above=N` or `below=N`, N computed as the procedure likes -- §1's
GUARDED move, its condition any reading a move changes and not only a
force. The sensor is read as often as its part reads it, and no oftener
(`Sensor.every_s`): a hand's place, its force (the whole body's reading is
solved once a command too, #547), its grip and the clock once a command, 100
a second -- the place as the arm's own loop last read it (`Body.hand_sensed`),
so a condition never met moves the flight not at all. It is read from the
move's first command -- a hand's force from `axes.FORCE_FROM_S` (0.1 s) into
it, as a move's first commands read the move (#631) -- and the first reading past N (strictly) stops the
move where it is, as its own stops do (`Body.stop_hand`, `Reach.halt`): a
carry or a pull where the hand IS, a reach on its line in where its command
is, and one still swinging out where its arm is commanded and its body in
the posture it had got to -- out, every way. ⚠ A reach's way out may go
round by its side (`Reach.way_out`, #560), its hand 1.0-1.1 m up and 0.74 m
from the body's middle, and it is read there too: a condition on the hand's
height or place may stop it out at its side. The verb is ok, its verdict
says what it read (`until`), and `<verb>.stopped` reads 1. A condition
already met stops a move before it moves; one never met ends the move as it
would have ended. Waiting out a get-up, no hand is stopped. What a verb
last reported (`spot.*`, `pull.*`) no move changes, so it is refused as a
stop condition. ⚠ What a procedure reads of a hand's force
(`Reach.sensed_force`) takes the body's own motion in while the hand goes
its own way (`arms.Motion`, #631), and reads a hand that holds or is held
as still (`reach.HELD_PHASES`: there the estimate's noise was more than its
motion); the body's own loops read it as still always (`Reach.force`).
Moving through free air, nothing touched, a hand still reads up to
`axes.MOVING_N` (12 N; 6 or under on most reaches) from 0.1 s into its
move, which the robot is told: taken as still, a reach swinging out read
11-14 N, and a stop at 3 N stopped one by the robot's side; a carry's or a
pull's first commands read 13-16 (SimNotes, "A moving hand's force, its
motion taken in"; `scripts/humanoid_spike.py --moving`). The scene is `scripts/hands_check.py
--view until`. No condition knows a job: the robot turns what it wants -- a lid's
angle, say -- into a reading and a number itself.

**A tag watched while moving** (#554's stage 2; `steps.HANDS_VERBS`'
`watch`, `perception.watch.TagWatch`, behind `hand_facts(watching=)`):
`watch(tag)` keeps the head's colour camera reading one tag while the
procedure goes on -- a hand moving, the feet stepping, a wait -- through
`spot`'s own decode, a picture each 34 physics steps (15 a second, the
D435's 15 fps mode, rounded up) and each picture the robot's 0.1 s after
it was taken (its capture and its decode on a Pi 5). Each is placed
through the robot's model of itself as its arm's loop last posed it, so
watching draws nothing on its encoders' noise; nothing is seen while the
get-up policy has the body. `watch.x..range` are where the newest picture
that showed the tag put it, `watch.seen` whether the newest picture shows
it -- out of view or hidden, the robot's own hand too, it is 0 and the
last place is kept -- and `watch.age` how long ago that was. It neither
bows nor turns to look: ⚠ THE COLOUR CAMERA IS FIXED ON THE TRUNK, and in
our lid procedure the knob's tag was in view through the reach and the
grip but never past 50 deg of lid, and its own jaws hid it the whole lift
at one set-out (SimNotes, "A tag watched while moving"). A stop condition
may read it, at a picture's rate; one whose sensor never had a reading
says so. The procedure's end, or the next `watch`, ends it. Its scene is
`scripts/hands_check.py --view watch`.

**The language** is the served robots' (`procedure/lang.py`), with three
switches on wherever there are hands (`steps.hand_facts`): a verb may be an
`if`'s test (`WorldFacts.verb_tests`; a fall ends the run all the same,
the verb it came in ended that step, #671), an expression may call `sin`,
`cos`, `atan2` and `sqrt` (`WorldFacts.math`), and a source's defs may call
each other with arguments, a hand's name among them (`WorldFacts.calls`,
#560; Overseer.md §2b). Its caps: 3,000 characters a source (#560; 1,500
before), nesting 4, `for` over a literal count of at most 100, `while`
stopped at 100 rounds, 200 verb calls, the budget's seconds, calls 4 deep
and 100,000 statements a run.

## 4. The force move

`pull(hand, dx, dy, dz, force, distance, speed, give)`, in
`Reach._pulled` every command:

- **Along its way, the force is CLOSED on what the hand feels**
  (admittance) -- off the whole body, standing (`SelfModel.felt`, #547):
  the command walks at `speed` while the force a moment ahead -- the
  hand's reading over `ADMIT_SMOOTH_S`, carried `AHEAD_S` on at the rate it
  rises -- is under half `force` along the way, slows to a stand as it
  reaches it, and backs off past it twice as fast (`BACK_SPEED`) --
  `speed * clip(2 (force - ahead) / force, -1, 1)`, doubled backing off --
  and leads the hand by `LEAD_MAX_M` at most, backing off past its force
  while its body takes a posture too (#547: stood still, it held on reading
  15 times its force). A hand GOING along its way is only slowed by where
  its force is going, and backs off past it as read, at its speed. ⚠ Closed
  on its force as it stood, it built over 100 N/s against a locked bar and
  put 1.7 times its ask on it, even closed on the bar's true force (#547;
  SimNotes, "The force loop"). ⚠ Never the arm's spring as a force cap:
  its model put three times the limit on a drawer's stop.
- **Across it, GIVING (`give` 1), the hand goes where what it holds pushes
  it**: the command follows the hand across the way, no faster than
  `ACROSS_SPEED` times its speed -- hybrid force and position, the hinge
  or the runners steering. ⚠ Unbounded, a lid let go of its weight fell.
- **HOLDING (`give` 0) it keeps its line and its turn**: a set-down.
  ⚠ Giving, a cube set down slid 13 cm along what it touched.
- **Its turn gives to what it holds** (`GIVE_RATE` of the gap a command),
  **but never about the jaws' own line**: what a two-jaw grip holds turns
  about that line between the pads (a light grip lets it), and a lid's
  weight bent the wrist about it, the give following it down and out of
  reach. ⚠ Held about every axis, the pads dragged a drop handle's knob
  sideways through its pin.
- **Its posture** is the one from which the hand reaches the way's end,
  taken before it moves; going on where the arm misses its command, it
  takes ANOTHER posture from the arm as it is, never one it has left this
  move (`posture_for(onward=, past=)`): ⚠ an arm stood at its elbow's stop
  short of its way while a fresh seed of the same posture "reached". ⚠ A
  HAND HELD TAKES NONE: one not going (`GO_ON_M` along its way in `GO_S`)
  whose command is out of reach where the hand itself is not keeps its
  command where the arm last reached, backing off toward the hand past its
  force -- against a hand held, the command's lead is the miss, and
  postures taken for it put 30-100 N on a locked bar for an ask of 10-20;
  frozen there, 21-24 N stood on it for 20 (#547). One the arm cannot hold
  where it is takes one as before. ⚠ AND A HAND THAT HOLDS NOTHING TAKES
  ONE ONLY WHILE IT READS LIGHT (#699; `PRESSED_SHARE`, `PRESSED_ASK_N`): at
  its start or on its way, none while it reads past twice the pull's ask,
  whichever way -- as it reads as the pull begins, over `MEAN_S` on its
  way; an ask of 20 N at least, the most a procedure's pull asks, so 40 N
  for every pull a robot writes -- and one that is coming is given up where
  it reads past it: the body backs off toward the posture the pull began
  in, only until the hand reads no more than the ask (20 N at least), and
  is held there, as a move stopped is (`halt`), the hand waiting on it;
  that pull takes no other and goes as far as its arm reaches from there, out of
  reach at once where it cannot follow. A posture bowed, crouched and
  turned the body over an open hand resting on a cupboard door's top; the
  arm's solve lost the hand, its joints stood, and the body bore on it at
  45-150 N for a 15-20 N pull until the hand slipped off and the robot fell
  (SimNotes, "A pull's posture and the hand it rests on"). ⚠ AND A
  PROCEDURE'S PULL OF A HAND THAT HOLDS NOTHING TAKES NO POSTURE BOTH BOWED
  DEEPER THAN THE POSTURE ASKED BEFORE IT AND TURNED OTHER THAN TOWARD
  SQUARE FROM IT (#795; SimNotes, "A pull's bow out of a shelf"): rising out
  of the bow turned 60 deg such a pull took, a robot went over backward. A
  hand that grips what it pulls refuses no posture and gives none up (our
  door's lever press leans on its lever), but from that pull until the hand
  lets go its body takes one no faster than its balance allows, so the robot
  may be seen to stand with its hand closed while one comes in (#763; SimNotes,
  "A posture taken with the hand closed on a lid"; it waits on Ben's word).
- **It stops** at `distance` along its way ("distance"); held fast -- the
  hand moved under `FAST_M` in `FAST_S` pushing at least `FAST_SHARE` of
  its force over `MEAN_S`, or went nowhere along its way that long with its
  command as far ahead as it may go: at its lead's end whatever it read, at
  its arm's reach only pushing that share, else out of reach (in free air,
  past the arm's reach, it said held fast: #547), or, begun closed on
  something, it draws the body over its toes instead (`reach.DRAWN_ROOM_M`;
  SimNotes, "A pull that draws the robot over"); a grip it began with lost
  ("let go"); out of reach; its feet moved; out of time. Then it holds where
  the hand is.
- **Its report** is how far it went, the hardest it pushed along its way
  as the hand felt it, and the way the hand was going over its last
  `TRAIL_M` -- what the mechanism allowed, which a procedure re-aims by.

A drawer is one pull straight out; a lid one pull up and a little back,
the hinge steering the hand round the arc, and one down toward the body; a
door one pull toward the body and one along the way the hand went. None of
them needs the mechanism's geometry, and none was handed it.

**The grip's force** is the other half of compliance: `close_hand(hand,
force)` shuts with 5-120 N a pad (the Dex1-1's range), and `held` reads the
squeeze against half of what the drive pushes at the gap it reads -- the
force asked, or under 2 cm at a hard squeeze the spring's, short of it
(`arms.pushes`; #646: against the force, the plate's 8 mm wall read
nothing held at 120 N wherever its jaws stopped 1 cm apart or less) -- ⚠
each on its running mean (`arms.SQUEEZE_S`): one reading's noise misread a
light grip, and at the gap as it read that step a grip lost read held up
to 40 ms longer. ⚠ At 120 N a
door's lever could not turn in the jaws; at 15 N its tip turns between them
as the door swings.

## 5. The capability check

#493's gate pattern: before any mind flies the vocabulary, a procedure WE
wrote in it, for each generic job, flown at the job's set-outs and graded
by the job's own grader, the bar written first -- **a job passes at 6 of
its 8 set-outs** (`evaluation/hands_check.py`, `BAR`, `SET_OUTS`).

| job | grader | the set-out (`evaluation/counter.py`) | what its procedure knows |
|---|---|---|---|
| lid | `challenge/lid.py`: past 57 deg, set down, let go | #493's chests on the 0.72 m counter | the knob's cube from its tag, gripped 2 cm short of its middle, back level (SimNotes, "The chest's grip"); lift up and a little back, lower toward the body |
| drawer | `challenge/drawer.py`: 15 cm out, let go | a cabinet on the counter, its knob where a chest's is | pull straight out |
| door | `challenge/door.py`: 50 deg open, let go | a cupboard hinged on its left, its lever's tip 0.40-0.44 ahead | press the lever, let go, look: a door already open is done; else grip it lightly and pull toward the body, then on the hand's way |
| place | `challenge/place.py`: on the mat within 2.5 cm, flat on a face, set down, let go | a cube 0.40-0.46 ahead on a 6 cm board -- in sight, out of reach where the robot stands -- the mat 6-8 cm further | a step in and aside until the cube is 0.32 ahead and 0.18 to its left, what it read turned into the frame it then stands in; grip it from above-front; lift, carry, set down holding the line; a try that failed, the mat and the cube read again and tried again (#560) |
| table (#560) | `challenge/table.py`: a plate, a fork and a cup each at its spot off a place card, set down, let go | the dishware beside a place on the restaurant's table, the robot at the place (`counter.table_set_out`) | one stance 0.14 m to the left for the whole place: the cup by the right hand from 10 cm over it, 3 cm short of its middle, where the plate's tag puts it; the plate (1.5 cm inside its wall) and the fork (at 25 N) by the left, the jaws the other way round at 60 deg, each reach aimed at its grip (#627); each piece set down by where its jaws left it, the card read again once it is lifted (SimNotes, "The table's reference on the waist") |

The procedures and what each knows that a mind would have to find out are
in `hands_check.py`; `scripts/hands_check.py --source JOB` prints one.

**The table's, the shelf's and the drawer's checks begin with their job's own
walk in** (#837; `hands_check.WALKS_IN`, `walk_in`), on either robot: the
robot starts where an offline flight of the job starts (the pass, the
checkout, the storeroom), walks in by the job's reference -- its `find` taken
out, the tag's place given from the layout -- and runs the job's own program,
inside the check's own time limit. Set down beside its work, a robot with no
LIDAR has seen none of the floor there, and its first sidestep was refused:
the shelf passed 0 of 8 by camera and the table 1, for the test's reason and
never the skill's. The check says nothing of what a found place costs, which
the jobs do. The drawer's walks in for the stance: set down square to the
counter, a stance its job never takes, it lost the set-outs whose cabinet is
turned left. The other three begin at their work, and so does a mind's
practice (SimNotes, "The checks walk in").

![The lid at set-out 0: lifted by one force move, the hinge steering the
hand, and set down by another](figures/hands_lid.png)
![The drawer at set-out 0: one pull straight out](figures/hands_drawer.png)
![The door at set-out 0: the lever pressed, let go, gripped lightly and
pulled, the door swinging on its hinge](figures/hands_door.png)
![The cube at set-out 0: a step in, gripped from above-front, lifted,
carried and set down on the mat holding its line](figures/hands_place.png)

(`MUJOCO_GL=egl uv run python scripts/hands_check.py --strip JOB 0 --out
docs/figures/hands_JOB.png`; `--view JOB K` watches one in the viewer.)

**The result**, flown from `3b4065e` (`scripts/hands_check.py --jobs 3
--into DIR`): two jobs of four meet the bar.

| job | passed | the set-outs that failed, and why |
|---|---|---|
| lid | **7 of 8** | 2: no tilt's grip held the knob (its reach stopped short, its jaws closed on nothing) |
| drawer | 3 of 8 | 4, 5: no grip, its reaches stopped short (at 4 the jaw's pad on the counter); 2: the pull out of reach 8 mm out; 6, 7: held fast at its 15 N, 2 and 11 cm out |
| door | **6 of 8** | 2: opened 44 deg, its pull out of reach; 4: never opened, its reaches out of reach or stopped short |
| place | 3 of 8 | 2, 4: the carry to the mat out of reach; 5, 7: let fall at 0.6 m/s; 6: set down 3 cm from the mat's middle |

**The table's place (#560)**, a job added after: 0 of 8 -- not met, and
not offered; 6 of 32 held-out set-outs laid; its pieces each at an edge of
what the hands reach at a 0.72 m table (SimNotes, "Setting a table"). **The
hands' small fixes at a table** (#560's stage (a), SimNotes there): a step
given 2 s to get going, a way out judged as the way home is, a pressed hand
eased before it shuts, and the side way's roll in pitched back. Flown on one
pod before and after them (a Xeon Gold 6152, osmesa): the lid 6 to 7, the
drawer 4 and 4, the door 5 to 6, the cube 4 to 5 (2 and 4 gained, the
grip's scrub gone; 6 lost), the table 0 and 0 -- and the served jobs from
the tour, the drawer 7 and 7, the door 8 and 8, the chest 7 and 7. A first
pod (a Threadripper 3970X) read the same but the door 5 and 5, the table 0
to 1 and the chest 5 and 5.

**On the waist's body, each set-out its own noise** (#560's seeds stage;
one pod, a Xeon Gold 6138, osmesa; in brackets the one realization every
set-out shared before, on the same pod; SimNotes, "The waist built"): of the
five jobs the lid alone meets the bar.

| job | of 8 | of 32 | the set-outs 0-7 that failed, and why |
|---|---|---|---|
| lid | **8** (8) | 22 (22) | |
| drawer | 5 (5) | 22 (20) | 2, 6, 7: out 8-10 cm, short of 15 |
| door | 5 (5) | 25 (22) | 0, 3: opened 41-42 deg, a reach or a carry out of reach; 2: opened, a pad still on it after the call |
| place | 4 (4) | 15 (15) | 0, 1, 6: set down 3 cm from the mat's middle; 7: closed on nothing |
| table | 0 (0) | 0 (0), and 0 of 32 held out | each a piece 20-23 cm off its place: a reach stopped short or out of reach, or a grip closed on nothing -- the procedure before the waist's (`TABLE_STANCES`); its own, on the next pod, below |

The served jobs from the tour, each draw its own noise: the drawer 8 of 8
and 31 of 32, the door 5 (7) and 28 (30), the chest 8 (6) and 32 (25).
Since its tries read the mat and the cube again after one that failed
(#560; SimNotes, "The cube from the tour"), the cube's check places 20 of 32
at set-outs 0-31 where it placed 17, on one pod (an EPYC 7B12), and the
served cube 28 of 32 from the tour.

**The table's reference on the waist** (#560; SimNotes, "The table's
reference on the waist"): one stance for the whole place, flown on one pod (a
Xeon E5-2697 v4, osmesa), each set-out its own noise -- **32 of 32 places at
set-outs 0-31**, 8 of 8 at the check's 0-7, and 32 of 32 at #618's held out;
on sets nobody tuned on, 46 of 48 at public 80-127 and 30 of 32 at the
practice arms' held out; no flight falling. The procedure before it laid
none of 0-31 there. Offered since its reference passed from the tour
(Challenges.md §12).
Since #627 its reaches are aimed at their grips, the reach planning where the
robot reads itself standing: 29 of 32 at set-outs 0-31 on another pod (an AMD
EPYC 7B12), where the procedure aimed past them laid 32 on today's planner.

**Our procedures were written against the set-outs they are checked on.**
The review redrew the drawer's, the door's and the cube's set-outs (each
now draws off a stream of its own: off one seed, the cube's hidden weight
was where it stood). On the draws the procedures were written against, the
same code passes the drawer 7 of 8, the door 7 and the cube 4 -- the
set-outs it passed before the review, whose fixes changed no outcome
there. The fresh draws are the first the procedures were not written
against, and where they fail it is the props' geometry against the
gripper's 8 cm fingers, not a missing verb:
- *the drawer*: on the way in to a knob 15 cm over the counter on a 2 cm
  stem, the jaws' pads met the cabinet's top or the counter (the reach
  blocked at 50-65 N), and for some knobs and turns the one grip turn
  the procedure asks is out of reach -- letting the arm find the turn as
  a last try passed no more (4 of 8 on set-outs 8-15 either way);
- *the cube*: the grip point is the fingers' middle, so at a tilt that
  reaches a 26 mm cube on a board the tips meet the board first and the
  jaws pinch its top few millimetres, and it tips or drops as it is let go
  (SimNotes, "Stepping toward the work"). Standing put it passed 3 of 8;
  stepping in, 4 of the draws written against and 3 fresh.

The door's procedure flown over its 32 public set-outs passed 20, its
slowest in 35.8 sim-s, which set the door's own time limit when a mind
practiced it (#535; Evaluation.md §4, "The door, with no new help").

**The props and their set-outs**, each placement's reason at its constant,
are SimNotes' ("The force move", the checks' props).

**What it cannot show.** The check proves the vocabulary EXPRESSES each
job -- each passes some of its set-outs -- not that a mind finds the
expression, nor yet that one procedure holds over draws it was not written
against; it is one body, one hand at a time, on a counter at 0.72 m. Each
set-out draws noise of its own (Evaluation.md §5): until #560's seeds
stage every set-out replayed one realization of the robot's, and an
unchanged cube's count ran 16-22 of 32 over four seeds of it.

**The checks are the served humanoids' first jobs** (#559, stage 3;
Challenges.md §11): each prop on a counter in the storeroom, square at the
middle of its set-outs, and each check's procedure the second half of its
job's reference (the drawer's pulling 4 cm further and letting go of the
knob before its arm goes home), after a walk there that turns once to its
prop's stance and steps the handle to where the set-outs had it.

## 6. The migration

**#493's practice verbs:**

| #493 | #525 | |
|---|---|---|
| `spot` | kept | bows lower until it sees; reports the edges' way |
| `measure` | kept | an arm may still go without it (`--no-measure`) |
| `reach` | kept | |
| `move_hand` | kept, MERGED with `follow` | goes through the `via` points first |
| `via` | kept | |
| `follow` | DROPPED | `move_hand` carries a path |
| `pull` | REBUILT as the force move | `stiffness` and the turn dropped (the arm's gains are the move's; its turn gives); `give` added; `force` is a force it pushes with, never a condition it stops on |
| `close_hand` | kept, `force` added | |
| `open_hand`, `withdraw` | kept | |
| -- | `step`, NEW | the feet to the work (§3) |

The practice's arms (`--pull`, `--verb-tests`, `--path`) were the
vocabulary's stages; it is one vocabulary now, `measure` and `step` with
it (`--no-measure`, `--no-step` the arms without), and Evaluation.md §4 keeps the rule that
#493's rows are never pooled with its.

**The served robots write in this vocabulary** (#559). A served
humanoid's procedures are its practice's hands with every switch on
(`steps.served_hand_facts`: the verb test, the maths, a move's stop
condition, a tag watched), beside its walks over its map (`drive_to`,
`face`) and `find` where its world has task areas; its procedure rule
carries the practice's language and body byte for byte
(`overseer.hands_procedure_rule`, Overseer.md §8b). The hands' verbs are
still a table of their own (`HANDS_VERBS`), which the language reads only
where a world's facts name them.

**The practice prompt** (`mind/practice.py`) is built off the facts: the
verbs' text, the sensors, the maths and the verb test are each shown
because the world has them, and none of its rules prescribes a job (a test
reads them). Stage 3 of #493 flew on it twice (Evaluation.md §4,
"Practice first on the hands' vocabulary"): neither arm passed a practice
chest, and both lost the grip -- the grasps they chose, not the verbs
under them. With the reach's reply fixed, an arm's frozen copies passed
22 of 29 held-out chests within 3 (§4's "What changed the grasp"). With
no new help, two arms learned the cupboard's door on it: 15 of 22 and 22
of 29 within 3, one of them falling in every try (§4's "The door, with
no new help") -- tries a fall now fails (#544). Told so, with `pull` at
20 N, two door arms passed 30 and 32 of 32 held-out set-outs within 3 and
none of their held-out tries fell, while the lid's two passed 1 of 8 and 5
of 12 (§4's "The readings again, under the new rule"). Given a move that
stops on a reading (#554, §3's end), two more lid arms passed 3 of 10 each
there: the one whose skill stopped its lift on its hand's height let the
lid fall in 4 of 38 held-out tries where the other let it fall in 19 of 43,
and lost the knob instead (§4's "A move that stops on a reading, flown
where the lid is lost"). Given a tag watched while moving too (#554's
stage 2, §3), two more wrote no `watch` in 402 sources -- the knob in the
hand is the hand's own height, and its tag is hidden or out of view as the
lid rises -- and one kept a skill using neither tool that passed 19 of 26
there (§4's "A tag watched while the robot moves").

## 7. What it does not do

- **Pull harder than the body holds.** A hand at a counter's height holds
  20-40 N across the floor before the body goes over, so `pull` asks at
  most 20 N (`steps.PULL_MOST_N`; Ben, 2026-10-25) and says pushing away
  holds around two thirds of it (#544; SimNotes, "Holding the pull verb's
  60 N at a hand"): the standing policy does not feel a pull until the body
  moves. Shown the hand's force, a policy trained on the true one held 60
  N, but the robot's readings will not do: its arm's is too rough, and
  shown the whole body's -- the legs' torques, the policy's own commands --
  it fell at 20 N every way (#547).
- **Hold a pull up at its force against what holds the hand.** Closed on
  a locked bar's true force the move keeps within a quarter of its ask
  every way (`humanoid_spike.py --bar --oracle`: at most 1.2 times), and on
  the robot's own reading every way but up: pulled up, the grip turns on
  the bar, the arm's joints swing, and the whole body's reading runs 2-10 N
  under the truth while they do -- 13.9 N for 10, 32.7 for 20 (#547;
  SimNotes, "The force loop"). Once built, it holds 0.8-0.9 of its ask.
- **Tell its hand from the rest of it.** The whole body's reading is
  everything the world pushes on the robot but at its soles: a forearm on
  a counter's edge reads as the hand's push.
- **Two hands at once.** Every verb is one hand's; a bimanual frame-and-work
  split waits for a job that needs it.
- **Motion within the hand** beyond a light grip's turn between the pads.
- **Contact without a grip** other than pushing with a pull (a negative
  way): no slide or pivot verb, nor yet a job needing one.
- **Carry more than one piece, or anywhere but at its side.** A walk
  carries what a hand holds (#682, Ben's calls of 2026-11-12): its hand-over
  lets go of a hand that is out holding nothing, as a `withdraw` does
  (`HumanoidMission.let_go_routine`, #669), and CARRIES one whose gripper
  says it holds something and whose lift (2 cm straight up at the most the
  standing body holds) went its distance -- held fast, a handle or a lever is
  let go as an empty hand is -- out along its line, then its arm to one carry
  pose (`Reach.CARRY_POSE`, Ben's `close`: the forearm folded up, the hand at
  the hips), its wrist keeping the hand turned against the floor as it was,
  solved on the stand's statue where the walk carries it -- and holds it
  there through every walk, a `step` too, until a reach or a let-go ends it
  (SimNotes, "Carrying, served"). There is no `carry` verb, and no other
  pose: one piece in one hand, close. The body text says it beside the
  let-go, and that a walk, carrying a hand to its side or sending it home --
  its way home held too, the walk going with it there -- ends it being out:
  `move_hand` and `pull` refuse such a hand (#774 (a); "sends", since a way
  home can be held, `loop-693t`). A walk
  verb's report says what it carried (`carried`) and what
  its grip read empty by the end (`dropped`). The walker under it is walk2,
  trained before any carry, and shown its arms at rest while a hand is carried
  (#751: seeing its folded elbow it stood still at the first carried step
  after a pick, and veered toward the carrying arm 9-12 deg a metre; blind,
  0.4-3.3) -- until a walker trained carrying is served
  (`Pluggy-Humanoid-Walk-Carry`, #682's stage B, Ben's call), which is shown
  its arms as they are. Nor does a walk verb move with a hand out whose
  every way home -- or to its carry pose, holding -- would meet another
  robot's body (#678), whose loop's own walks wait for it instead.
- **A way out or home that looks, or feels.** Both are judged on the
  robot's model of itself alone (#539, #560): what the hand works over is
  taken to lie under it ahead of the robot's front, and the space at its
  side and behind its front to be clear -- the side way rolls the arm out
  where it hangs and brings it in pitched back, clear on its model of a
  surface at the robot's toes turned up to 10 deg to it; any nearer, and
  its own rest is inside it. Nothing checks either against the depth
  picture: an arm with none of it ahead, as over its head, comes home
  straight through whatever stands there, and a hand still caught on
  something after the line out takes it along (a jaw left under a knob
  lifted a shut lid). Its jaws open first (#669), so what it gripped is let
  go; what holds an open hand -- the counter's top under a jaw, a lid come
  down over the hand, as on 11-08 -- still holds it. A guard on the hand's
  force could not yet tell that from a blocked reach's press (SimNotes,
  "The way home"). And no timing of the stand is safe in every room (#693):
  held until the arm was home, a crouch's side way met an opened door and a turn
  swung the hanging arm into a table's leg; asked as the arm set off, a bow's
  straight way met a counter's top (SimNotes, "The way home flown in the posture
  it was judged in"). So an arm with none of it ahead of the robot's front comes
  home in the posture held, and one with some of it ahead as the stand rises
  under it, its way judged on the body as it goes (SimNotes, "A way home judged
  on the posture going home beside it"), but not judged again where a pressed arm
  ends that rise. And a hand that a program's own condition stops on its way out,
  even one on its force, counts as having touched nothing: it goes home from where
  it is, and may go straight from against what it met, as a hand that caught never
  does. A way out stops where what its arm reads
  would tip the body toward the hand past 20 N m (#708: a jaw caught on a
  chest's bracket as the way drew it back, the arm dragging the robot over
  its toes) -- while the body still takes its posture, once that has lasted
  0.03 s, a shorter transient of its own motion being no catch -- and a way
  out from a hand already out keeps off the robot's own torso and head on
  its model of itself (#722), as a reach's plan keeps its arm off them at
  the pre-grasp and the goal (#726), but nothing keeps the open hand from
  what the way swings it through in the world, nor a way from the arm
  hanging, nor a way home, nor a pull, from the robot's own body (a pull
  drew a drawer's knob in to the chest and the way home from there pressed
  the torso, the 11-18 wake's drawer runs; the cube's ways home can begin
  with the gripper on the head after its deep bows): our references'
  ways out touch the counter, a drawer's top, the door's top and the chest's
  knob in 57 of 304 at the check's set-outs 0-31, and press on (SimNotes, "A
  hand on its way out that meets something").
- **Keep its arms off a robot it does not see, or see it turned.** A
  reach's way out and home and a withdraw's keep off another robot's body
  where the LIDAR's one look as the move begins sees it (#678; SimNotes, "The
  arms keep off the other robot"): a cylinder round its middle, never turned
  to its heading, so a robot standing square to the counter beside this one
  refuses an arm where its own arms would have been passed (stage 1: 15 of 40
  refusals at 0.71-0.95 m came where the flight without them never touched).
  A carried hand (`move_hand`, `pull`) is not judged, and nor is anything
  after a move begins: a robot walking up beside an arm already out is
  judged at the arm's next move. At a counter there is no other way: today's
  way out rolls the arm out by its side and every way that keeps it in dips
  into the counter's face, so a robot within about 1 m on the reaching side
  refuses that arm, and the minds work it out -- the other hand, a step, a
  `tell`.
- **A small thing low down, or a knob on a short stem.** The fingers are 8
  cm and the grip point their middle, so their tips meet the surface before
  a steep grip reaches a small object's middle (§5).
- **Lay a place without the waist.** At a 0.72 m table without the waist's
  yaw each hand reaches its own side in bands a few centimetres deep, one
  carry never crossing from one band to the next: a place takes a stance a
  piece, and a sidestep lands as far off as a stance's window is wide
  (SimNotes, "Setting a table"). On the waist's body, its grips asked the
  other way round, our procedure lays it from one stance (SimNotes, "The
  table's reference on the waist").
- **A reading of how far what it holds has turned** (a lid's angle, which
  every arm of #493 said it lacked). Measured off the hinge's own sensor at
  chests 0-7, the robot's own readings carry it, each in one phase: its
  hand's place about the hinge `measure` finds, to a median 1.3 deg as a
  lid opens but 10-16 deg off above 60 deg coming down; the way its last
  pull went (`pull.d*`), to 4 deg coming down but not above 60 opening up.
  A plane fitted to the D435's points is sub-degree where it fits, but the
  trunk's camera, pitched 40 deg down, saw the lid at 45 stops of 55 opening
  and 17 of 33 lowering: a raised lid leaves its view. A move may stop on
  the hand's place (#554, §3), which is how a procedure acts on an angle
  inside a move; the angle itself is the procedure's to work out.
- **Stop on more than one reading.** One condition a move. A tag can be
  watched while the body moves (#554's stage 2, §3), but the colour camera
  is fixed on the trunk: a tilting head is Parts.md's first joint to add
  if a measurement needs one.
- **See how far a top runs on behind what hides it.** `measure` reads the
  end of the free surface where something taller stands on a top, and says
  so (`object.*_taller`, #636); how far the top goes on behind that is the
  robot's to go and look at (SimNotes, "Where `measure` looks").
