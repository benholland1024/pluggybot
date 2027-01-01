# The humanoid (`src/pluggybot/humanoid/`)

The rules for the body's code (#807; the root `CLAUDE.md` says how this file
loads). Each rule names its constants and issue; a quoted heading is SimNotes'
(its measurements and story) unless another doc is named.

## The body and its parts

- **Our own body from real parts, in simulation first** (#507; Parts.md, "The
  humanoid body"): `models/humanoid.{xml,json}` are GENERATED (`uv run python
  -m pluggybot.humanoid.model`). Every part's number sits at its constant in
  `parts.py` with its sheet: the weaker torque and the heavier mass where a
  maker's documents disagree, a number nobody publishes stated with its basis;
  a fabricated part's mass is its drawing's volume (`model.structure`). ⚠ A
  pose held is a stalled motor: judged against `Motor.stall_torque`, never the
  turning rating. ⚠ Its proportions and the legs' ranges are Booster T2's
  published model's, credited (BSD-3-Clause, `models/booster_assets.LICENSE`);
  never its meshes. ⚠ Deployed as `home_humanoid` (#559 stage 4); otherwise a
  `Body` in worlds of its own.
- **The parts list is data, and the fixture is read off the sim** (#185;
  `catalog.py`, `bill.py` → `protocol/parts.json`, vendored to the site's parts
  page, and Parts.md's bill; `uv run python -m pluggybot.humanoid.bill` writes
  both, a test fails if either differs): one shelf, `build`, the bill of
  materials (#379, #507); `LINES` buy the parts, an undesigned one at an
  ALLOWANCE with its basis, never a price, a printed one its filament's line. ⚠
  Every `feeds` value is read off the robot's model (`WORLDS`: `humanoid.xml`)
  or the live constant, never typed (`test_no_feed_is_typed`), so a moved
  literal is a stale fixture; an `expect` pins the datasheet's number to the
  sim's. ⚠ A number the doc does not know is `null` with a `why`, never a guess
  (`NULLABLE`, `validate`), and a `why` beside a non-null field fails;
  `partNumber` is what you order by, and a class of part stays null. Nothing in
  `economy/` or `mind/` imports it.
- ⚠ **The joint drivers are MuJoCo's position-mode `dcmotor`** (#385,
  `drivers.py`): the PD and the envelope in C, commanded as the RobStrides' FOC
  drivers are in MIT mode. Every command carries its gains: a policy's its own,
  an arm's the default gains scaled by `ARM_GAIN_SCALE`, the waist's by
  `WAIST_GAIN_SCALE`, `limp()` holding nothing; so the policies and the arms
  share one body. The default gains are ONE definition,
  `actuator.driver_gains`, which `training/` reads from `humanoid.json`. ⚠
  Running a policy loads none of torch, jax, warp, onnx or mjlab: it is an
  `.npz` run by `policy.py` in numpy (made by `training/`,
  `training/CLAUDE.md`).
- ⚠ **The head is built round the LIDAR** (the part is
  `perception/CLAUDE.md`'s; #581 stage 3, `model._head`; Ben, 2026-11-01 and
  11-02): one cylinder above and below its window, open all round but where a
  fin carries the cap and where panels round the back half close it under -26
  deg -- the rings the band's walls and fences come off, -24 and up, pass over
  them, the steeper meet them (#572's probe). Every part collides, none is in a
  camera's view, none in the part's whole field but the fin and the back, and
  no plane meets the unit before the head (18 mm): each a test. Its rays leave
  `lidar_z` over the hips (0.68, 1.41 m up), 4 mm over the lowest from which
  its steepest ray clears the navigation camera's front.
- ⚠ **A second head, PROVISIONAL: the cameras'** (#837; `HumanoidSpec.head`,
  `model._camera_head`): the LIDAR's place given to two colour cameras 70 mm
  apart under a crown of the same outline, the left the navigation camera
  (`nav_eye`, 17 deg down, 1.41 m up). The LIDAR head stays the body to the
  byte (`models/humanoid.xml`) and the bill's; the camera head's masses and
  draw are `parts.CAMERA_HEAD`'s, its estimates marked. The body reads its
  head off its model (`model.head_of`), never told: with no LIDAR it flies on
  its cameras, with no judge or net, and every model of itself it plans or
  reckons on is its head's (`spec_for`) -- the LIDAR head's would keep an arm
  off a head it does not wear (`tests/test_camera_head.py`).
- **The sensors that feed an estimate are the parts'** (the root's rule;
  `senses.py`, Parts.md's table): every joint off its driver's reply (the
  RobStrides' CAN fields, `senses.JointSense`). ⚠ Every stream off one key a
  body (`senses.Noise`: a served robot's its name's, an instrument's flight its
  set-out's), and a part's own: the legs' and the arms' drivers draw one block
  in their order, a part added since a stream of its own (`senses.SHARED`; "The
  cube and the robot's noise": dealt over every joint, the waist re-drew every
  other joint's noise and an unchanged body's cube read 9 of 32 for 22). ⚠ It
  enters a world through `model.attachable()`: the include form has no
  `<compiler>`, and parsed alone MuJoCo reads its joint ranges in DEGREES.

## Standing and the arm's solve

- **It stands and reaches off its own senses** (#507 stage 2; `policy.py`,
  `arms.py`, `reach.py`; "The humanoid stands, reaches and grasps"): its legs a
  standing policy (`models/humanoid_stand.npz`, `Pluggy-Humanoid-Stand`) asked
  a POSTURE (the pelvis's height, the trunk's pitch, the waist's turn), its
  arms an IK reach.
- ⚠ What steers reads the parts: the IMU through its filter, every joint
  through its driver's reply, the grip through the gripper's encoder and
  current; a test spies on `MjData` and fails on the simulator's truth.
- ⚠ A hand's target is in the stance frame (between the soles), solved on the
  robot's model of itself (its own drawing compiled alone, `arms.SelfModel`),
  never the world's model; so the feet stay planted, and training charges each
  sole's distance from the episode's stance (`feet_anchor`).
- ⚠ The arm's solve ends where its joints come back bit for bit to joints it
  held, with those its cap would end on (#769, `SelfModel.solve`; "A solve
  ended where its joints come back"). ⚠ Never on a tolerance (ended at 1e-9 rad
  of motion, 26 of 38 flights parted from their paths).
- ⚠ **The arms' loop sends an arm by `Reach._follow`, never by the solver's
  answer as it comes** (#820, `SelfModel.follow`; "A joint on its stop, left out
  of the arm's solve"): where that answer has a joint on its stop, misses and is
  no nearer than the arm as it is, the arm is solved again from there with the
  stopped joints left out of the step, none turned more than `RAISE_RATE` allows
  in a tick (0.05 rad, from its range's margin where it began past that), or,
  that no nearer either, kept as it is; every other answer is the solver's own,
  to the bit. ⚠ Left out, never clipped after: the rest of a step worked out for
  six joints took a cup 8 cm where 2 were asked, and threw it. ⚠ A solve added
  to the loop goes through `_follow`, a plan's never does: another answer there
  is another posture (`tests/test_follow.py` reads every call). Rows say where
  it acted (`solvesAgain`, only where it did).
  ⚠ **NOT FOR A HAND BESIDE ITS BODY** (`BESIDE_M`, `Reach.at_side`; "A hand
  beside its body, solved as it was"): with its command under 0.10 m ahead of the
  soles' middle (the feet's, not the trunk's, however the waist is turned), and
  until it stands at 0.12, the solver's answer is sent as it comes. Solved again
  there a door's pulls went on until the hand was behind the body, and its way
  home shoved the robot over (4 falls in 256 runs, none before). ⚠ By the command,
  whatever place is asked: a tick's solves are of one kind. ⚠ Never by the verb:
  Rowan's chests are won by pulls solved again, 0.33 m ahead and more. Rows say
  where (`solvesBeside`).
- ⚠ A plan makes no goal solve without slack that its slack pass saw come back
  none (#788, `_goal_arm`'s `memo`, one plan's own; "A plan's no-slack pass,
  remembered"): keyed on that solve's whole input bit for bit (the posed
  model's `qpos`, never the posture), the model posed as it left it.
- ⚠ The reach's model of itself is only ever posed whole (`SelfModel.pose`,
  `_set_arm`, `restore_kept`): the arm loop poses an arm again only where its
  command moved it (`Reach._arm_at_cmd`), and its per-tick code (a pose, a
  grip's Jacobian, a count, the waist's command) runs no numpy round a few
  numbers, the old arithmetic to the bit (`tests/test_arm_loop_cost.py` keeps
  each old body as its oracle; "The arm loop's cost, cut bit for bit"): a
  standing pair's thread 3.5-4 % shorter, every flight the same (Ben's bar's
  736 and the robots' 200 tries, every end hash).
- ⚠ The solve keeps the arm nearest how it is (`solve_seeded`, hanging where
  none is given: in its seeds' order, the hanging seed's arm over the top was
  planned); the goal and its slack point are each solved from the other's arm
  too.
- ⚠ MuJoCo 3.10 reads two boxes apart as 0.0 at some poses (`reach.apart` reads
  them again).

## A reach's plan

- ⚠ It goes in once the trunk is still (`reach.TRUNK_STILL_RATE`, or after
  `POSTURE_WAIT_S`; #520).
- ⚠ It plans where it reads itself standing (#627, `reach.Lean`, `statue`,
  `Reach._look`; "The reach planned where the live trunk stands"): each
  posture's statue balanced where its model of itself puts its weight over its
  soles, shifted, turned and rolled as its pelvis stands, the other arm where
  it is; with its arm out at its pre-grasp it reads itself again and takes the
  least bent posture that reaches, its hand waiting (`LOOKS`, never a posture
  it left). `posture_for` and `path_for` stand on the same statue.
- ⚠ The plan keeps the arm off the trunk at its pre-grasp and its goal (#726,
  `plan`'s `own`, `_reached`'s `clear`, `reach.in_trunk`; "A reach's plan kept
  off the robot's own trunk"): today's where both keep clear, else the goal's
  other solves as `solve_seeded` ranks them, else the next posture's, else the
  grip half a turn round; none, and a procedure's reach moves nothing ("own
  body") while the loop's own takes today's. `hand_reaches` answers so, and a
  look at the pre-grasp passes over a posture whose plan lies in it.
- ⚠ A procedure's plan is judged as it swings, against what its depth camera
  saw at a face where its arms swing (#747, `Reach._swing`, `swing_clock`,
  `plan`'s `swing`, `mission.ArmsMemory`; "A reach's posture swung into the
  counter"): the posture walked on the commands' clocks, the arm
  `SWING_ARM_LAG_S` (0.2 s) behind, no part of either arm more than
  `SWING_CLEAR_M` (5 mm) into a face (a column's top `ARMS_TOP_M` deep is none,
  nor the work round its goal), or, begun further in, no further; a posture
  that would is passed over, and with none left it moves nothing, "swing"
  (`Body.hand_swung`). ⚠ One passed over for its swing, its look takes no
  second posture. ⚠ It sees only what its camera saw, for a minute (`KNEE_S`):
  up close a counter's face is unseen, and a flight standing on a bare `STILL`,
  which steps no `_after_step`, judges nothing.
- ⚠ A procedure's posture judges its trunk too: a reach's plan and look, a
  carry's and a pull's at their ask and on their way (#763, `Reach._trunk`,
  `posture_for`/`path_for`'s `judge`, `HumanoidMission.trunk_seen`; "A reach's
  bow under a shelf's board"): the torso, the head's parts and the LIDAR walked
  on the commands' clocks into the posture and back up to the stand, none
  nearer than `TRUNK_CLEAR_M` (0) to what the depth camera saw since the feet
  last moved, tops kept, or, begun nearer, no nearer. None clear: a reach moves
  nothing ("head"), a carry is refused before it moves or held, a pull is held.
  ⚠ Nothing seen since the feet moved judges nothing, nor anything over 1.35 m
  (`ARMS_TOP_Z`). ⚠ Never the loop's own, a posture held or got to, the words'
  own queries, nor a way home. ⚠ The live trunk goes deeper than its walk, ⚠
  and its view drifts through a bow: a reach steps no scan.
- ⚠ A refusal searches every posture: 6.2-6.6 s of the one physics thread,
  11.5-12.3 s where the trunk's judgment sends it to full stretch, plus each
  plan its words ask (#788's memo). ⚠ The loop's own reach is never judged.

## A hand stopped, and its ways out and home

- ⚠ A hand that cannot get there stops (`reach.BLOCKED_M`/`BLOCKED_N`, held
  `BLOCKED_S`): its own solve out of reach, or a push read on its way in. ⚠ It
  says which rule stopped it, judged on the run behind the stop (#743,
  `Reach.stopped`, `_pushes`, `Body.hand_stopped`, `steps.REACH_STOPPED_BY`;
  its Observatory period): the push where it held at least half the run, else
  out of reach (judged on the stop's tick, a last dip or a lone spike named the
  other).
- ⚠ A procedure's reach is not there because its COMMAND is: its hand still over
  7 cm off by its own reading 0.3 s after, and reading a load, it is stopped as
  by a push, or as out of reach where its solve misses the place (`reach.FAR_M`, `FAR_S`, `Reach._far`; "A reach that ended far from
  its place"). ⚠ Never tighter: a good grip ends 2.5-3 cm short, and a hand
  5.6 cm short was still coming in.
- ⚠ Stopped on a push, it is held where it is at its command's turn, pressing
  on nothing, its goal at the reach's own turn (#750, `Reach._eased_stop`; "A
  hand stopped on a push, held where it is"); a carry after keeps that turn. ⚠
  Where the arm cannot hold its command's turn there (`REPLAN_M`, `REPLAN_ROT`)
  it eases nothing, held at the command it drove on to (held as read, a jaw on
  the cube's board stayed on it, the way home dragged it over the counter's
  top, and the robot went over backward).
- ⚠ On its way out, the tick what it reads would tip the body toward the hand
  past `reach.OUT_TIP_NM` (20 N m: its pull toward the body at the hand's
  height less its press down at its reach), or, while the body still takes the
  posture it was asked (`POSTURE_TOL`), once it has for `OUT_TIP_S` (0.03 s)
  running, it is held where its joints read (#708, `Reach._tipping`,
  `_tipped`, `_struck`; "A hand on its way out that meets something"). ⚠ A
  transient is no catch, ⚠ but in the posture the first tick stops it (held
  0.02 s there, #708's fresh draws fell 3 of 16 for 1). Never on a push or a
  press. ⚠ It reads a push on the robot's own body as the world's.
- ⚠ From a hand held where a push stopped it (`Reach.push_stopped`: set at a
  reach's push stop, left by a refused call and a shut's `ease`, taken by every
  call that sends the arm, `_sent` -- ⚠ a new such call calls it -- and given
  back where a way out from it stops on its way, `halt`: caught, "pressed", a
  stop condition; a reach or withdraw sent over a way out or back-out from it
  still under way begins from it too), a way out or a back-out that reads a tip
  of the body away from the hand, or back, past `HOME_TIP_NM` (15 N m) for
  `HOME_TIP_S` (0.2 s) running is held (#821, `from_push`, `_dragged`; "A hand a
  push stopped, dragged on its next move"): the way out only with its drivers
  past `TIP_BACK_LAG_RAD` (0.2 rad) behind its command, stopped as #708's catch,
  "pressed"; the back-out as a way home, raised, never its raise. Dragged on, a
  jaw on a drawer cabinet's top tipped the robot over (3 falls). ⚠ The lag
  clause was chosen after seeing it: without it, a jaw that slid off the top
  (16 N m, 0.08 rad behind) was held and its pass lost. ⚠ Never gated on the
  posture: the falls dragged with the body 0.21-0.30 rad off the posture it was
  asked, and #708's posture clause holds a catch at most 0.03 s (`OUT_TIP_S`).
- ⚠ A way out (`move`) of a hand that HOLDS something, by its gripper's reading,
  is stopped so too, "pressed", once its arm's reading tips the body away from
  the hand, or back, past `HOME_TIP_NM` for `FULL_TIP_S` (0.1 s) running,
  whatever its drivers' lag and wherever it began, from a hand a push stopped
  before too, sooner than `_dragged` and without its lag (#837,
  `Reach._full_out`; "A full hand's way out that presses on what it meets"): a
  jaw on a tray's wall tipped the robot over in 1 s, and #821's 0.2 s with the
  lag came too late (both off one flight).
  ⚠ Never an empty hand (a door's way out drags an open jaw over its top). Rows
  count every full hand's way out (`fullOuts`), a record that decides nothing.
- ⚠ An empty hand a `reach` sent out from rest and that stopped before its line
  in began (`Reach.lineless`: a catch, a stop condition) goes home from where its
  joints are, never `APPROACH_M` back along its fingers (`retreat`; `_home_from`
  starts there too, or the way judged against another robot is not the way
  flown): backed out so, it lifted a chest's lid by its side and dropped it at
  2-4 rad/s ("A hand caught on its way out goes home from where it is"). ⚠ From
  rest only, and never one that holds: one already out, sent on and stopped, backs
  out along its fingers. Rows tell each (`handEased`), no robot reads it.
- ⚠ A hand whose last move was a procedure's `pull`, begun closed on something and
  giving across its way (`Reach.gave`: `verb and gripped and give`), goes home
  elbow first once back `APPROACH_M` along its fingers (`_elbow_way`: to
  `TUCK_ELBOW` where the arm stands, then the side way; "A hand that let go of a
  lid goes home elbow first"): by the side alone it went through a shut lid's
  handle and lifted it (35 of 66 let-gos; 0 of 67 so). ⚠ Not where the body going
  home beside it leaves straight clear (`_picked_turning`): let go of low, it went
  under a cart's top. ⚠ Nor with none of the arm ahead (a drawer pulled close,
  #560), to a carry pose, or for a plan's question (`_returns`). ⚠ Never handed to
  `_turning_home`, which raises on a way it has no name for. Another robot by is
  asked of it first, of the other ways after it. The mark is taken by every other
  call that sends the arm (`_sent`: after a `move_hand` or a `give=0` pull the
  hand goes home as it did) and as its way home is chosen (`_go_home`); kept
  through its line out and a restart. `hand_eased`'s `elbow` tells each.
- ⚠ A PLACE A HAND IS TOLD STAYS WHERE IT IS IN THE ROOM while its stance turns
  (#837; SimNotes, "A hand's place carried through the turn"): carried back
  through the turn its legs have counted since, by `reckoned`, never `stance` (a
  correction turns no foot) nor the truth, always from the place as taken, never
  from the last tick's. A reach's that asks a turn and follows no path, until the
  hand goes in, the loop's own too (`body._Place`) -- ⚠ never the unplug's
  (`carry=False`): its own port turns with it. A procedure's `move_hand`, its
  path's points and its command with it, for as long as it runs (`body._Move`) --
  never a pull's, nor the loop's own moves. The turn alone: the reckoned shift of
  a standing stance is worse than none. No turn counted writes nothing. Rows
  count both (`placesCarried`, `movesCarried`), records that decide nothing.
- ⚠ A withdraw is ok once its arm is home (`Reach.home`: the rest commanded and
  read by its drivers), by the way `Reach.way_home` judges on the same model
  (straight in joint space, an arm raised before its shoulder came down on the
  counter's edge, #539); its side way's roll comes in pitched back
  (`reach.HOME_BACK`: lowered in the hanging arm's line, it dragged a jaw over
  a counter the robot stood turned to for 10 s, #560). ⚠ A reach's way out is
  judged so too, from its other end (`Reach.way_out`, #560). ⚠ No `BLOCKED_N`
  guard on either ("The way home"), but a way home is held for a shove
  (below).
- ⚠ A way out from a hand already out keeps off the robot's own trunk (#722,
  `Reach._own_kept`, `reach.own_rooms`, `OWN_CLEAR_M`; "A way out from a hand
  already out"): sampled on its model of itself, the upper arm, forearm and
  gripper against the torso, the head and the LIDAR, its end included: straight
  where it never goes through them (a pair begun in each other, no deeper),
  else the side way or the way drawn in that keeps so and dips no deeper ahead,
  else a procedure's reach moves nothing ("own body") and the loop's own (a
  charge's: no wait frees it) takes the way that comes least near
  (`Reach.reach(verb=)`): straight, the wake's door runs drove the gripper into
  the torso at 36-165 N. ⚠ Never from a hand at rest.
- ⚠ Judged on the posture that goes home beside it, flown so (#693, #837,
  `Reach._go_home`, `_ahead`, `_turning_home`; "The way home flown in the
  posture it was judged in", "A way home judged on the posture going home beside
  it"): with the body off the stand (`_off_stand`: its height and its bow as its
  legs are shown them, less the trim; or its waist turned) and no other hand
  out, the ways to its rest are read on the body as it goes to the stand, on the
  commands' clocks (⚠ not again where a press then ends that rise). ⚠ Straight
  may dip 7 cm (`HOME_RISE_DIP_M`) the whole way where the arm sets off with the
  body as low or as bowed as a plan's least posture (`LEAST_POSTURE`), else
  `HOME_DIP_M`'s 1 cm. ⚠ The stand it goes to is posed as the stand, asked
  already or not (`_body_home`). ⚠ With another robot by, that pick only where it
  keeps off it all the way home, else the way and the words of the body held
  still: it never refuses or waits where that went. ⚠ Nor straight for the side
  way where a touch ended the hand's last move (`touched`: a reach pushed, caught
  or pressed, a loaded carry stopped, a way home held; never a pull): what
  stopped it is in no judge. ⚠ Never a plan's question (`_returns`). Rows count
  them (`homesTurned`). Off the stand, an arm with none of it ahead of the front
  (judged straight, unchecked) has the stand once its command is home, before its
  drivers read it; one with some ahead has it as it sets off (held, the check
  lost 3 doors and 23 tables of 32). A withdraw and a walk's hand-over wait for
  the trunk still in the stand (`_posture_held`, `STAND_BACK_S` at most), a
  withdraw's word the arm's as it came home.
- ⚠ A way home is over by its drivers, never its command (#693, `Reach.HELD_S`,
  `_homed`, `held`; "A way home something holds"): read off its rest `HELD_S`
  (0.5 s) with its rest commanded, it is raised `LIFT_M` (5 cm) and sent home
  again `LIFTS` (2) times (never with another robot by, nor with the trunk
  rolled past `TIP_ROLL_RAD`, nor from a raise its arm did not follow), then
  left where it is held, pressing on nothing: phase "held", out, saved through
  as a carry is, never rested with. A withdraw ends there ("held"); a walk's
  hand-over waits for it and goes with the arm left held, saying so
  (`armHeld`). ⚠ A raise goes STRAIGHT UP, whatever held it, its turn let go
  for the rest of it where the solver cannot keep both (`RAISE_OFF_M`, 3 mm;
  #818, #825; one inside it keeps its turn, to the last bit): kept, the hand
  went 4-7 cm aside for 4 up, its jaw knocked a plate just laid 1.8-4.1 cm, and
  the arm, short of its raise, was left held (a door's check so stopped at 20
  deg). Let go, it is solved from its joints' last command, none told to turn
  faster than `RAISE_RATE` (5 rad/s): an arm a door held past its stops was
  told its wrist 0.31 rad round in one tick.
- ⚠ The stand it then asks keeps the waist where it is (#785 option 1,
  `_stand_at_ease`): rising and turning home with the held arm fixed to the
  torso, the held hand swung into a cupboard's door at 36-134 N and the robot
  went over backward. The waist goes home with the next posture asked, the
  arm's next way home, or a walk's hand-over, which asks for whatever is left of
  the stand once every arm is at ease (an arm held there turns with it) and
  waits on it with the stand's settle, `STAND_BACK_S` (4 s) at most from then: a
  terminal loop's budget, none spent while a get-up has the legs (spent there,
  the walker took them the step the get-up stood).
- ⚠ Any way home, a withdraw's too, is held so at once where what its arm
  reads tips the body away from the hand, or back over its heels, past
  `HOME_TIP_NM` (15 N m) for `HOME_TIP_S` (0.2 s) running (#693, #818,
  `Reach._shoved`, `_tipping_off`; "A way home that shoves the body back", "A
  withdraw's way home that shoves the body over"). ⚠ Both readings, one count:
  along the hand's bearing alone, a hand by the robot's side pushing a counter
  ahead read as a pull toward it, and the robot fell. ⚠ Never a tip forward,
  nor a hand still backing out: a jaw drags off a door so, on ways home that
  pass (but one from a hand a push stopped, above).
- ⚠ Any way home, a withdraw's too, is held so where its drivers read the arm
  more than `STALL_RAD` (0.5 rad) off its command for `STALL_S` (0.3 s) running
  (#693, `Reach._stalled`; "A way home whose arm stalls"): walked on, a jaw on
  a top's edge wound the arm 0.7 rad behind, shoving the robot 13 cm back, then
  slipped off and the arm snapped home, and the robot went over backward. ⚠
  Held, never at once: the door check's first ways home catch a jaw on the
  door's top up to 0.97 rad behind and slip free, past 0.5 rad 0.25 s at most.
- ⚠ Any way home is held so where its drivers read the arm more than
  `TIP_BACK_LAG_RAD` (0.2 rad) off its command while the trunk, as its IMU
  reads it, tips back past `TIP_BACK_RAD` (2 deg) off the posture its legs
  hold, for `TIP_BACK_S` (0.1 s) running (#693, #753, `Reach._leaning_back`,
  `trunk_back`; "A way home that tips the body back"): a withdraw's, and a
  hand-over sending an arm left held home again. ⚠ Never one nothing holds:
  held for a lean an earlier drag left, a free way home after a raise was held
  again and again, the arm left out, and the robot fell where the base's came
  home. ⚠ A door that gives reads as a counter. ⚠ Off the pitch the standing
  policy is shown, less its trim (`held_pitch`), never upright: out of a bow
  the shown pitch walks down ahead of the trunk, which mostly reads forward of
  it.
- ⚠ And so, on the same count, where the trunk rolls past `TIP_ROLL_RAD` (5
  deg) either way off level (#693 leftover (a), `Reach.trunk_roll`; "A way home
  that rolls the body"): crouched with the stand kept, a withdraw's drag rolled
  the trunk away from the hand 2 -> 8.6 deg in a second, its pitch within 1.5
  deg, then it went over backward in 0.3 s, the back line reading it 0.2 s
  before. ⚠ Not lower: the door check's first way home begins rolled 4-6 deg,
  and comes home. ⚠ Not higher: held at 6 deg with another robot by, the
  stand's rise it asks tipped the robot over. ⚠ Held with the trunk rolled past
  it, by this rule or any, an arm is left held at once, never raised
  (`_held_home`), and the robots read so (`steps.HELD_SAID`).
- ⚠ Both ways keep off another robot the LIDAR sees in one look as the move
  begins (#678, `Reach._kept_off`, `HumanoidMission.look_round`, `keep_out`;
  "The arms keep off the other robot"): a cylinder 0.28 m round its middle,
  1.55 m tall, kept 5 cm off, placed as `others` places one seen (#675) within
  `ARMS_NEAR_M` (1.5 m), never at its reported pose; alone, no look (bit for
  bit); ⚠ with no LIDAR also every body its D435's look found and named
  nobody, where the camera saw it (`unnamed_seen`: a first sighting not yet
  held, both of two alike in a gate; SimNotes, "The other robot by camera"),
  or a robot first seen as the move begins is kept off by no arm, and one
  plugged in or a fresh track's that the look missed at its word as this
  robot places it; ⚠ and one no look holds, beside or behind it, where its
  track places it while that is sure (`PeerTrack.sure`: taught, not loose,
  both robots' walks since at most `ARMS_PLACE_WALK_M`; never at its bare
  word): an arm lay on the hand of the robot beside it and felled it; never
  one down or dead. A reach's
  way out and home; a withdraw's way home, judged before #669's
  let-go from where it begins (its line out, 8 cm, first): the first way that
  keeps clear and dips no deeper over the work, else the verb is refused
  (`refuse`) saying where that robot stands. ⚠ The loop's own never is (a
  charge's plug-in): it waits `ARM_WAIT_S` (60 s) at most, never asked aside,
  then takes the way that comes least near. With a hand out that could not come
  home the walk verbs refuse (`Body.arm_kept`) and the loop's walks wait, then
  bring it home. ⚠ That wait counts against no walk's patience nor its
  stagnation clock (`Navigator.held_s`).
- ⚠ Then its legs go back to the standing policy, and its posture is waited on
  `STAND_BACK_S` at most (#668; "Making way, standing"). ⚠ The posture's trim
  runs on under the walker (`Reach._trim`), and the hand jobs are measured on
  it: trimmed only while the standing policy steps, the table's tour laid 20 of
  32, not 27.
- ⚠ A hand hanging at rest that reads a push is drawn in (#798 (b),
  `Reach._pushed_at_rest`, `_draw_in`, `PRESS_REST_N`/`_S`, `DRAWN_BACK`; "A
  hanging hand drawn in"): its arm's own reading past 20 N every command for
  0.2 s running, the shoulder pitched 0.2 rad back, held there while at rest,
  through walks and steps, until it next goes out. ⚠ Never at a way home's end
  (`HELD_S`'s), nor an arm its drivers have not read at its rest since it came
  there (`rested`: a stand-up's fresh reach drives the arms home, and the drive
  reads as a push). ⚠ Its way is judged first, from its command and its reading
  (`_draw_clear`): 2 cm off its own trunk, legs and other arm (begun nearer, no
  nearer), then off another robot one look sees (#678's form); else nothing
  moves, said once, until the push lets up and is read again; never the world.
  ⚠ Watched by its drivers alone (`_drawn_there`, `HELD_S`; its 0.2 rad is
  under #693's stall and tip-back lines), the hand moving until read there
  (`drawing`), though a step aside goes on. ⚠ No push read while the trunk
  topples (`PRESS_TIP_RAD`, 12 deg off the posture its legs hold), ⚠ nor where
  its model of itself, both arms posed as read, puts that arm within
  `PRESS_OWN_M` (1 cm) of its own trunk, legs or other arm (`_on_itself`, #798
  (b'): on Ben's bar 8 of (b)'s 12 draw-ins were a forearm on its own thigh),
  judged as a run reaches the hold, never every command. ⚠ The walking policy
  holding the legs, only in a procedure's `step` (`Reach.stepping`, off
  `HumanoidMission.stepping`, held by `HumanoidBody.verb_step_routine`), never
  the loop's own walks: walked across a room a hand brushes what it passes, and
  drawn in there 2 of 3 served lays were lost (#798's drag is a step's).
- ⚠ A joint `move` of an arm drawn in walks it back to its rest first, at the
  move's speed, the joint asked left where it is, where that way is judged
  clear as a draw-in's (`Reach.way_clear`, `HumanoidBody.ramp_routine`;
  refused, it moves from where it was drawn in): left 0.2 rad back, a
  procedure's joint-by-joint pre-pose began there unknowing. ⚠ No word the
  robots read says a draw-in: each is a log line alone (`ARM:`,
  `Body.draw_ins`, `HubLifecycle._draw_in_step`).

## Pull and carry

- ⚠ A hand held takes no posture (#547; "The force move against a held hand";
  `humanoid_spike.py --bar`): out of the arm's reach, a pull's command stays
  where the arm last reached (backing off toward the hand past its force), and,
  going nowhere, the pull ends held fast, or out of reach pushing under
  `FAST_SHARE` of its ask.
- ⚠ A hand that took its grip half a turn round (#493) keeps it while it holds
  (#837, `Reach.half`, in `KEPT`; "The half turn a hand keeps"): a procedure's
  `reach`, a path's too, or `move_hand` with a turn, goes half a turn round or is
  refused, and ⚠ a holding hand never swaps its grip for the other where that one
  alone plans (`_planned`; `clear_way` and `plans` answer alike): either turns
  what it holds over (8 flights that swapped, 8 lost). Never a charge's. ⚠ What
  sets the hand's turn otherwise clears the bit (a new way to set it must), but
  a carry at the side does not, nor a get-up with the jaws still shut on the
  thing (with `shut_at` and `raised`, `_stood_up`), and an empty hand's reach
  stopped on its way out keeps it only where the hand reads nearer that reach's
  turn (`_came_round`).
  `Reach.halves` counts, and decides nothing: `swapped` and `fellBack` say what an
  arm did and read 0 now, the refusals `swapRefused` and `turnBackRefused`, and
  `reasonKept` and `askedKept` an answer that leaves the other grip out: with
  those four at 0 the rule changed nothing (a path's reach apart, which counts
  `kept` alone and no verb asks), and a new place it acts must count.
- ⚠ A hand that holds nothing takes a posture only while it reads light (#699,
  `reach.PRESSED_SHARE`, `PRESSED_ASK_N`; "A pull's posture and the hand it
  rests on"): none while it reads past twice the pull's ask (20 N at least, so
  40 N for every pull a procedure writes), and one coming is given up there:
  the body backs off toward the posture the pull began in only until the hand
  reads no more than the ask, is held there, and that pull takes no other. ⚠
  Never none at all. ⚠ Back only as far as unloads it. ⚠ A hand that grips what
  it pulls refuses no posture and gives none up: two of our door's 72 held-out
  passes opened only by the body leaning on the gripped lever, and a gripped
  fork or knob still falls the same way (widening it is Ben's call).
- ⚠ A body takes a posture with its hand closed on what a procedure's pull
  pulls no faster than its balance allows (#763, `reach.ROOM_LOW_M`,
  `ROOM_SPAN_M`, `ROOM_REST_M`, `Reach._take_pace`; "A posture taken with the
  hand closed on a lid"; IT WIDENS #699 ABOVE, ON BEN'S WORD OF 12-21): all
  three ramps, height, pitch and waist, at (room - 3 cm) / 4 cm of their rates,
  the room how far inside its soles' edge its own centre of mass, its speed and
  its hand's own force leave its balance (never a contact), until that hand lets
  go or is moved otherwise, its arm out of reach or not. ⚠ It slows: it refuses
  no posture, turns none back and never lets the hand give. ⚠ A body at rest
  nearer its edge than 4 cm goes at a quarter, never at none. ⚠ A pull it
  slowed, over with its hand closed and its posture not in, leaves the body held
  where it has got to (`_end`). ⚠ Nothing waits for the ramps alone while a hand
  is tied (`_ramps_done`): they may be held for as long as it pulls. ⚠ Not an
  open hand's pull, a carry, a withdraw (#818's falls, the hand empty), nor the
  loop's own pulls (a charge's, a walk's lift).
- ⚠ A body coming up waits for a trunk something holds down
  (`reach.TRUNK_HELD_RAD`, 0.15 rad, `Reach.trunk_held`; "A stand asked with the
  head under a shelf board"): while its trunk's pitch, by its IMU, is that much
  deeper than the pitch it is held at, all three ramps stand still; ramped on,
  the robot fell. ⚠ `TRUNK_HELD_S` (10 s) at most, added up over one rise, then
  they run until they are in. ⚠ A CLOCK SIZED ON THE RAMPS' OWN TIME STANDS
  STILL WHILE `trunk_held`: a withdraw's wait and both of the walk's hand-over's
  (`STAND_BACK_S`), a look's (`GAZE_WAIT_S`), a carried or pulled hand's
  (`POSTURE_WAIT_S`); each still has its own bound after it, and only a step
  aside waits with none. A hand-over's hold goes into `held_s`, which a walk's
  and a step's own clocks leave out. ⚠ So the rule acts only where it alone stops the ramps:
  where the balance (#763) has them at 0 it neither counts nor says
  `trunk_held`, or those clocks could stand still past the 10 s. ⚠ Never on the
  way down. ⚠ A hand at its pre-grasp waits it out (`_ramps_done`), as it does
  not #763's. ⚠ It does not free the head. Rows count it (`trunkWaited`).
- ⚠ A posture ends where the body has got to once the trunk carries an arm into
  something (`reach.TRUNK_PRESS_N`/`_S`, `Reach._press_stops`; "The trunk stops
  for a pressed arm"): an arm at rest, on its way home or left held whose
  drivers read its hand pushing 20 N THE WAY THE TRUNK GOES, up in a rise and
  down in a crouch or a bow, for 0.2 s running, not on its own body
  (`_on_itself`); never by the push's size alone, nor waited out. ⚠ Blind along a
  hanging arm: one that comes straight down on a flat top is mostly not caught.
  ⚠ What was under way takes no such posture again: a look another (`left`), a
  carry or a pull none (`given`), a way home its stand again as every arm is at
  ease (`stand_home`). ⚠ Its trim stands still with it while that arm still reads
  20 N (`_pressed_on`), and after a posture its toes ended (`_stay_short`):
  trimmed on, the trunk was lifted into the arm and the arm's next move tipped
  the robot over. ⚠ NEVER THE STAND A WALK ASKS (`posture_must`,
  `HumanoidMission._walk_stand`: a hand-over's, a step aside's): a posture ended
  reads as settled, and the walker would take a bowed body. ⚠ An arm's alone: a
  hand at work has rules of its own, and a pelvis that meets a counter's edge as
  the body rises has none. ⚠ No word a robot reads tells it: rows do
  (`pressStops`, only where it acted).
- ⚠ A procedure's move of a hand that holds nothing, a carry or a pull, ends out
  of reach where the body stands on its toes (`reach.TOES_ROOM_M`, 4.5 cm to the
  nearest edge of its soles the hand is out past, for 0.1 s running,
  `Reach._on_toes`; "An empty hand far out, over the toes"), the body kept in
  the posture it has got to: moved on, the next posture tipped it over. ⚠ Not a
  body near its heels while the hand presses ahead: a carry's press and a way
  home's that tip the body away have rules of their own (#782, #818); a pull has
  no rule for it: its asked force (20 N at most) bounds only the push along its
  way, and #699 gives up a posture past 40 N. ⚠ Nor a body on its toes for the
  other arm, while this hand is beside or over the soles. ⚠ Never a hand on its
  way back in (`_inward`: decided once a leg as it begins, never off what is
  left of it; a path by its end; a pull only while the hand is no further out
  than it began), one that holds something (its pull has a rule of its own,
  below), nor the loop's own moves; one straight up it ends. ⚠ Told with the
  plain sentence alone, never another hand's hold, a load or a trunk. ⚠ The room
  is read with the arms where their encoders have them (before `_update` poses
  the model at `q_cmd`). ⚠ On carries alone it still fell, in the pull after.
  Rows count it (`toesStopped`, only where it acted).
- ⚠ And a body coming up under such a move, its room toward that hand under 8 cm
  for 0.1 s running, stops where it has got to: the move takes no other posture
  and the hand goes on (`reach.RISE_ROOM_M`, `Reach._stop_rise`; "A rise that
  stops short of the toes"). Risen on with the hand held 0.6 m out, it went over
  its toes 2 s after the ask (28 of 36 flights; 0 of 35 with it). ⚠ A hand on
  its way back in too, unlike the rule above, which stays beside it; ⚠ never a
  body backing off a load (`backing`, #699): stopped, it left the hand pressed.
  ⚠ The arm solved again off its stop (`_follow`) never goes without it. Rows
  count it (`risesStopped`).
- ⚠ A procedure's pull begun closed on something ends held fast where it draws
  the body over its toes instead of moving what it holds (`reach.DRAWN_ROOM_M`,
  `Reach._drawn_ended`; "A pull that draws the robot over"): that room under 6
  cm for 0.1 s running, begun where the hand's force over the last 0.1 s tips
  the body toward it past 20 N m (`DRAWN_TIP_NM`; its weight holds it back from
  there with 26), ⚠ the room alone from then on, until it is back over the line:
  a body going over reads less and less on the hand. ⚠ Ended at the 4.5 cm above
  it fell all the same. ⚠ Never on either alone, nor on one tick's force: a pull
  that opens a door reads 27 N m, with 8.3 cm of room at the least; a full hand
  0.55 m out and further leaves 2-6 cm, and reads 11 at the most, but 20 for a
  tick: on one over 10 a set-down ended in mid-air, which reads as set down.
  ⚠ It does not see a pull of 20 N straight back (17 N m at a lever's height) that
  tips the body from under 4 cm, nor a hand over 40 deg to the side of the way it
  is drawn. ⚠ A pull's ask bounds only the force along its way: 20 N asked at an
  angle to a bolted door is 30-37 N toward it, and the body tips at about 38. In
  a held-fast pull's words and readings, the jaws shut, the posture kept where it
  has got to (#699's, above, gives none up). Not a carry, a reach, a hold, nor
  the loop's own pulls. Rows count it (`drawnStops`).
- ⚠ A procedure's pull of a hand that holds nothing takes no posture both bowed
  deeper than the posture asked before it and turned other than toward square
  from it (further round, or past square), at its ask and in its onward replans
  (#795, `Reach.pull`'s `deepest`, `_past_bound`; "A pull's bow out of a
  shelf"). ⚠ A deeper bow square, or turned back toward square, it takes:
  bounded at the pitch alone, the table's cup's pull down turned the waist
  instead and its open hand tipped the cup. ⚠ The posture asked (or where a
  stop held the body) within its own tolerances, never as sensed. ⚠ It keeps a
  pull from bowing deeper, never a rise out of a bow the body is in; a pull
  asked turned may bow deeper turned as far; a procedure's `move_hand` of an
  empty hand is not bounded; a gripped pull and the loop's own are as they
  were.
- ⚠ A procedure's carry (`move_hand`) of a hand that holds nothing takes no
  posture while it reads past 20 N, at its ask (held where the body is) and on
  its way, one coming given up and backed off so too, but only for a load held
  past `MEAN_S` (#699 on a carry, `reach.CARRY_PRESSED_SHARE`). ⚠ Its load is
  read off the whole body's balance alone, where it closes (`Reach.closed`),
  and its back-off goes on only while one that closes reads the load (on a mean
  held through ones that did not, a body was walked back into a deep bow). ⚠ It
  reads the robot's own forearm on its own thigh as the hand's load (20-29 N
  closed, nothing on the hand: Ben's bar's door_31 gave a posture up so). ⚠ The
  body held where it stood at a loaded ask is no posture given up
  (`held_here`); a path's or a turned carry's posture withheld at its ask is
  planned again once light (`recheck`, none on its way); one so ended out of
  reach where another posture would reach says why (`steps.MOVE_LOADED`). Never
  the loop's own (a charge's). ⚠ One whose arm's reading (on commands that
  close, none while an asked posture still comes) tips the body away from the
  hand past `HOME_TIP_NM` (15 N m) for `HOME_TIP_S` (0.2 s) running ends there,
  out of reach and loaded, its arm held where its drivers read it and its body
  where it got to (#782, `Reach._carry_shoved`, `_carry_held`; "An open hand
  pressed down onto a top").
- ⚠ While one hand is out at its work and its gripper reads it holds something,
  the other's reach, carry and pull (a procedure's, `verb`; never the loop's
  own, a charge's or a walk's lift) take no posture but the one the body stands
  in, read once as each is asked, and plan none on their way (#719 option 2,
  `Reach.keep`, `kept_by`, `Body.posture_kept_by`; "A posture change out of a
  deep bow"). A piece carried at the side holds the body in nothing. One that
  does not reach from it, where another posture would, says so (`REACH_KEPT`,
  `MOVE_KEPT`); a refusal's word of a turn or of the other hand is planned as
  that reach would be (`Reach.keeps`, `Body.hand_reaches(verb=)`); the three
  verbs' texts say the rule.

## The grip, the carry and the step

- **The verbs are `procedure/CLAUDE.md`'s; their mechanism is here** (#525;
  docs/Hands.md). `pull`'s loop closes on what the hand feels inside the verb
  (admittance along its way, below); ⚠ never on the arm's spring. Its turn
  gives to what it holds, ⚠ never about the jaws' line; a grip it began with,
  lost, ends it where the hand is; where the arm misses it goes on in ANOTHER
  posture from the arm as it is, never one it has left (`posture_for(onward=,
  past=)`).
- ⚠ A procedure's `move_hand` ends where a grip it began with is lost too, read
  false, "let go" (#742, `Reach._held`, its `verb`; never the loop's own, a
  charge's plug: carried on, jaws slid off a board's edge and the empty hand
  "arrived", 16 of 16).
- ⚠ The arms' and the waist's friction is calibrated once and kept
  (`friction.py`, `models/humanoid_friction.json`, `humanoid_spike.py
  --friction --write`; a test fails on a table off the motors' sheets), taken
  off the hand's force where a joint turns.
- **`close_hand`'s `held`** is read against half of what its drive pushes at
  the gap it reads (`arms.pushes`, #646). ⚠ The squeeze and the gap each on
  its running mean (`arms.SQUEEZE_S`, sampled every physics step: one
  reading's 5.1 N of noise misread a 15 N grip 7 % of the time, and at the gap
  as it read that step a grip lost on 26-35 mm read held up to 40 ms longer).
  ⚠ At 120 N a lever could not turn in the jaws. ⚠ A hand pressed on what it
  met is eased to where it is before it shuts (`Reach.ease`, `EASE_N`:
  pressed, a cube's jaws dragged across its board and the feet swivelled 4-6
  deg, #560), ⚠ and as its reach ARRIVES pushing on along its fingers past 33 N
  (`ARRIVED_EASE_N`, `Reach._arrived`; "A hand that arrives pressing"): it has
  arrived all the same. ⚠ Not from `EASE_N` on: at 10 N it changed 16 of 56
  copies with nothing wrong in them. ⚠ Never a pull's end, nor a push begun
  later; and 30 N for 0.15 s on the way in still stops it short. Rows count it,
  with the verb it arrived in and the next (`easedAtArrival`, only where it
  acted). ⚠ The jaws' inertia is stated against their drive's line
  (`parts.Gripper.jaw_armature`, #628; a test): a jaw's mechanical time
  constant at least a physics step.
- ⚠ A `withdraw` opens its gripper `GRIP_S` before its hand moves, whatever
  it says it holds (but one refused for another robot's body is judged
  first, #678), and so does a walk's hand-over for a hand that is out
  holding nothing (#669, `HumanoidMission.let_go_routine`; one already open,
  `Gripper.opened`, is left alone).
- ⚠ A hand out whose grip reads held is carried (#682; Ben, 2026-11-12: one
  piece in one hand, `close`, the walk taking the pose itself and saying so;
  `HumanoidMission.carries`, `Reach.CARRY_POSE`, `tests/test_carry.py`;
  "Carrying, served"): ⚠ only a hand out at a pose of its own (`Reach.out`) or
  carried already, ⚠ lifted first, 2 cm at 20 N (`CARRY_LIFT_M`, its bound
  `CARRY_LIFT_S`, `_lift_routine`), carried only once what it holds came
  away -- ⚠ its own reading of the hand's rise (`went`) at 2 cm, its gripper
  still held, whatever word ended the lift (#806, `_came_away`: on the word
  alone, four cups risen 6.8-7.1 cm were let go at the 3 s bound), never
  `moved` (a door's lever moved 2.6 cm, rising 0.8) -- ⚠ or, its gripper
  still held, one a procedure's own pull straight up had raised 2 cm since the
  gripper shut (`Reach.raised`, gone at any pull of its held fast) whose
  lift, not itself "held fast", ended with under 16 N on the hand in all
  (`Reach.pushed`, the force's size, never its upward part: a chest's lid hangs
  sideways on it; #837: a product whose arm found no way up fell), ⚠ never on
  either alone; held fast, a drawer's
  handle or a door's lever is let go as an empty hand is
  (carried unasked, a drawer came out 19 cm with the arm; let go where the
  arm's force passed 30 N, the robot fell). Then its gripper as it is, out
  along its line, then its judged way (`way_home`'s) to the forearm folded up
  and the hand at the hips, the wrist keeping the hand's turn.
- ⚠ A walk's own lift takes no posture that stands lower, bows deeper or turns
  further from square than the one its body was asked as the lift began, past
  `reach.LIFT_NEAR` (0.16 m, 0.15 rad, 15 deg, each past `POSTURE_TOL`;
  `_too_far`; `Reach.pull`'s `near_to`, `_lift_routine` alone;
  `tests/test_lift_near.py`; "The lift that bowed the body"): free to take any, a
  held fork's last 7 mm at the pass asked a bow of 46 deg, the waist 120 deg
  round, and the robot went over backward. ⚠ One that is none of the three is taken
  however far: bounded the other way too, a lift begun in a deep bow let go what
  it had carried. ⚠ Never measured from one it took since nor, two hands lifting,
  from what the first took. Where none it may take reaches, the hand goes as far
  as its arm does. ⚠ Each posture is still tried in its old place, so a lift that
  leaves none out is the one it was to the bit; the row's `liftsNear` marks each
  that left one, as it happens.
- ⚠ For jaws that hold something thin (`CARRY_THIN_M`, 3 cm: the plate's wall,
  the fork's handle; never the cup) that way is judged by the hand's descent
  while further out than both where the way began and the carry pose (#682
  round 2, `carry_descent`, `CARRY_AHEAD_M`; "The place laid from the pass"),
  the side way where straight comes down more there. ⚠ Past the carry pose
  alone, a plate held level out in front went the side way, which rolls the arm
  out, and dropped (7 of 32 round the house where 3); ⚠ past where it began
  alone, the descent into a carry pose further out counted for every way alike.
  ⚠ The hand's judge replaces the arm's for such a way, reads the hand alone,
  never the piece past it, and with another robot by the keep-off weighs the
  ways as before.
- ⚠ The carry pose is solved on the stand's statue, where the walk carries it,
  and held through every walk, a `step` too, until a reach or a let-go ends it
  (`Reach.drop_carry`). ⚠ While it is, the walker is shown its arms at rest
  (#751, `WalkDriver.observation(arms_at_rest=)`, `carry_blind`; "The walker
  shown its arms at rest while a hand is carried"): every arm joint at its own
  default and still, the drivers read as ever (seeing the folded elbow, walk2
  stood still at the first carried step after a pick in 93 of 109 trips and
  veered 9-12 deg a metre toward the carrying arm). ⚠ Never a walker trained to
  carry (`CARRY_TASK`, carry2). ⚠ Never walked where the reach left it. A walk
  verb's report says `carried` (and `dropped`), the body text beside the let-go
  (`practice.WALK_LETS_GO`); with another robot by, the way judged is the way
  to the carry pose, one carried there judged not at all, and a withdraw's
  judged home before its carry ends (`Body.arm_kept`'s `carried`). ⚠ A carried
  hand is no hand at work (`Body.working`, `way._hand_out`): the world saves
  through a carry, and the robot rests and is asked aside carrying it.
- **The feet's move is `step`** (`HumanoidBody.step_routine`,
  `tests/test_step.py`): hands home or a hand that holds carried, a turn on the
  spot and a walk on the walking policy, its report where the stance went in
  the frame before (`step.*`; and while a `reach` or a `withdraw` ran,
  `reach.*` and `withdraw.*` by its legs' reckoning, #746, `Body.reckoned`; ⚠
  their `dx` and `dy` 0 where #740's rule read both soles planted at every one
  of the legs' readings as it ran and it turned under `steps.PLANTED_TURN_RAD`,
  5 deg: `Body.unplanted`, #803). ⚠ Its legs, and every walk's, go back to the
  standing policy only once both soles have read planted `PLANTED_S` (0.1 s)
  running (#740,
  `HumanoidMission.to_stand_routine`, `odometry.PlantedRun`; "The step's
  hand-back once its soles are planted"): the other sole's lowest corner within
  `DOWN_M` (4 mm) of the planted one's either way, every reading of the window
  within `STILL_M` (3 mm) of the others, and neither sole's corners spread over
  `SPREAD_M` (15 mm) of height (⚠ the heights alone miss #740's own fall); held
  still `SETTLE_S` (0.8 s), else on, `SETTLE_MORE_S` (1.2 s) at most, then all
  the same, saying so (`feetDown`: false). ⚠ Never a sole's tilt of a few
  degrees.
- ⚠ A walk its own legs reckon went under `STEP_LEAST_M` reads `too short`,
  never `stepped` (#649: a walk's first 0.3 s are the pelvis leaning over
  planted feet, so a short ask could end before a foot lifted and read
  `stepped`). ⚠ A turn is closed on the stance's heading (`_turn_routine`,
  `TURN_*`, #649: stopped on the pelvis's heading the feet did not follow its
  last degrees, asked 3 the stance turned 0.3), measured from where the stance
  stood when the step began: the walker's own turn first over 6 deg, then
  pulses too short to lift a foot (⚠ under 0.2 s), read after a settle; one
  still `TURN_MISS_RAD` off when its pulses run out reads `turned short`. ⚠
  Measured only once the walker has the legs, ⚠ its first window `STEP_START_S`
  (2 s: from the stand's stance after a reach a sidestep to the right slid up
  to 1.1 s, unseen by its odometry, and read `blocked` in 1 s, #560); an
  oblique step the walker would skew is walked as two, a turn's 2-6 cm of
  shuffle uncounted.
- ⚠ A step keeps off another robot as a walk does (#670, `_kept_off`; "Two
  robots at the counter"): the walks' disc round its middle (`Body.others`,
  0.65 m, 1.2 round one fallen) and the walks' front stop turned to its way,
  each judged where the stride's carry would take it; a step any of whose walks
  would head nearer from inside the disc neither turns nor moves. ⚠ The front
  stop reads the LIDAR's returns off that robot alone, from the scans the step
  takes (standing still, it takes none): `blocked`, `keptOff` saying how.
  ⚠ With no LIDAR a charge's SEAT step keeps a body's width
  (`SEAT_STEP_KEEP_M`, the station's own `SEAT_HELD_M`) off one standing (#837):
  between 0.54 and 0.65 m beside the seat a charge neither waited nor lined up.
  ⚠ So with no LIDAR the station is held while a seat step from the standoff
  would be refused for one (`seat_kept`, the steps' own keep in closed form,
  `body.kept_on_way`), and a dock whose LAST step was refused for one it can
  name (`seat_refused`, `_refuser`: "keep"'s own, or for "body" the one whose
  disc holds the nearest return, a point the step's record never carries)
  and is not lined up where that step left it (read once, off the look after
  it) holds the station while that one's word moves under
  `SEAT_HELD_MOVED_M` from that step's (B49; SimNotes, "The other robot by
  camera"); ⚠ the steps go on past a refusal (stopped at the first, a later
  one that would have gone in never came: a mall dock failed); ⚠ never one
  down or dead, then or since, neither waited for nor asked (`KeepClear`,
  #731). Under "lidar" the gap is still 0.50-0.65.
- ⚠ And walls and what stands at its knees (#717, `_Room`, `KneeMemory`,
  `Scan.over_*`; "A step into a wall, and the look's bow there"): its LIDAR
  `STEP_WALL_M` (0.30 m) off what it reads at its head's height (`OVER_Z`, 1.05
  m up), its pelvis `STEP_LOW_M` (0.20 m) off what its depth camera has seen at
  its knees (`KNEE_Z`, 0.6 m down: a table's top on legs, which the lay stands
  0.17 m from, is none of it), remembered where its matched belief placed it,
  what a frame sees afresh replacing it, each ahead along its way; begun
  nearer, along but no nearer. ⚠ The scans a step or a look takes for itself
  draw noise of their own (`look_scan`).
- ⚠ **With no LIDAR and a camera told noisier than the part, the knees', arms'
  and floor memories and a step's look read the frame with the camera's own
  share out, and a point at the knees under `wall_floor` is IN DOUBT: it makes
  no mark, and what they hold in its place stands till its own clock ends it**
  (#837; `FloorShare`, `_floor_out`; SimNotes, "The floor read as a thing in
  the way"): at 2 % short the bare floor was a thing in its way, and steps were
  refused. ⚠ The arms' and floor memories hold so only what stood no higher
  than the points in doubt and `ARMS_VOX_M` (a floor cell by its lowest point
  since it last read free): one kept whatever its height ran out unfreed, and
  a step was refused for floor not seen. ⚠ The share comes off its parts alone
  (the picture, the joints' replies, the tilt), a level frame teaching it once,
  before every fold. ⚠ THEIRS ALONE: the map, the layer, the walls' heading,
  the other robot's finding and `measure` read the picture as it is. It is the
  camera's: a restart, a fall, a stand-up, a fix and a dropped map keep it, a
  true death begins it again. A flight's row says it (`floorShare`) only where
  it is on.
- ⚠ A humanoid with a hand out keeps its posture to look (a bow carried the
  hand 43 cm up), ⚠ and a look's bow goes no deeper than leaves its head's
  front `BOW_CLEAR_M` (5 cm) short of what its LIDAR reads at its head's height
  (#717, `bow_room`, `head_front`, the statue's), and `spot` says so.
- ⚠ With no LIDAR (`sensors="cameras"`, #837) A STEP'S WALK AND A BOW GO ONLY
  WHERE A D435 FRAME TAKEN WHERE IT STANDS SAW (`HumanoidMission._camera_look`,
  `HumanoidBody._unseen`, `body.unseen_along`; `STEP_SEEN_HALF_M`): every cell
  of the way out to where it would stop plus `STEP_WALL_M`, a ray met or
  passed at some height, nearer than `STEP_OWN_M` none asked; a walk more
  than `STEP_VIEW_RAD` (10 deg) off the way it faces once turned (past it no
  look sees the way's near edge) goes only over floor its D435 saw before
  (`FloorMemory`, `seen_before`; SimNotes, "A step over floor it saw"): ⚠ a
  frame writes it out to `FLOOR_KEEP_M` (2.0 m), but past `KNEE_M` a cell free
  only by its `FLOOR_RING_LOW` lowest heights in view and never over a met
  word, and a point at the knees met there only from `wall_floor` up, by the
  told noise, a cell holding one under it and none met losing a free word
  it held and its low flag, gaining none (log entries 327, 329 and 334); each
  cell seen free or met within `FLOOR_FREE_S` (420 s, log entry 328: the
  clear's last carry back came 301-319 s after its floor was seen; ⚠ a met
  word as long, log entry 320: its bin was seen 179-256 s before -- ONLY
  WHILE IT KNOWS THE CELL LOW, a frame met it from within `KNEE_M` whose ray
  at the cell's `OVER_Z` went on past it (`_seen_past`: the pixel read
  further by `STEP_SEEN_TOL_M` and three sigmas, log entry 331; in the
  picture was not enough -- or read nothing where that ray, unobstructed,
  meets the floor past the picture's range along its axis, open room, log
  entry 336; an empty pixel whose floor lies in range is a shadow, a lost
  return or the other robot) and nothing that high within `STEP_SEEN_TOL_M`,
  counted from that frame, one from further keeping a flag that still
  counts at its time (`low_t`, log entry 339: renewed by those, a bin seen
  from afar every 100 s stayed known low while they came); else `KNEE_S` from its
  newest met word: `FloorMemory.low` and `low_t`, riding a save, one
  without either none low; a wall seen from past 1.1 m was trusted five
  minutes) -- at its walk as of the check before its turn
  (`_remembered(t=)`: floor aging past the window mid-turn refused it), a met
  cell not known low as of the walk (`now`, log entry 331) -- and at the
  check as of when each walk is expected to begin, erring short (log entry
  351's RD11: the legs' hand-over only where an arm holds at its pose with
  its jaws shut, `HAND_OVER_PHASES`, `HAND_OVER_DUE_S` (log entry 372: open,
  it lets go of nothing and goes home sooner), else `HANDS_HOME_DUE_S` -- never an
  arm drawn in or left held, unmeasured (log entry 360) -- plus its turn's least,
  `_turn_s`, plus a split step's earlier walks', `_walk_s`; log entry 345:
  asked as of the step's patience, a sidestep whose walk began at once was
  refused), a walk begun later refused at itself (`unseenWalk`) -- cut at
  what it met, its pelvis kept `STEP_LOW_M` off what it met as by its knees'
  memory -- ⚠ THE POINTS THAT COUNTED AS THE WALK WAS JUDGED, held for it
  (`_Room(keep=)`: read afresh, one turning old mid-walk let it on), moved
  with each correction of the belief by the same rigid motion about the
  pelvis and laid from the belief (`_Room._hold`; the corrections taken off
  component by component, a turn left them off by the way walked since times
  the turn, log entry 331), and off the point its way was cut at ALONE (the third-nearest rule left
  floor nobody asked) -- else refused before it turns or its
  legs move (`keptOff` `unseen`, as #670's: one refused at the look had
  moved); one
  refused at its look says `unseenWalk`, and ⚠ A LOOK ITS MEMORIES DID NOT KEEP
  (off level, `look_folded`) LETS NO WALK GO, whatever its way, AND ONLY STOPS
  ONE: its wait out (`STEP_LEVEL_WAIT_S`), the walk is asked of its memory of
  the floor as one past the look is -- never with its plug in, nor with its
  trunk further over than it maps at (`maps`: hung by an arm, its legs are
  counted a walk its body does not take) -- and keeps off
  what that look shows too, held for that walk and told no memory
  (`look_shows`, `_Room._shown`: judged last, with what they hold and by one
  start); the row marks it (`leanWalks`, `Body.lean_walks`; SimNotes, "A step
  whose every look leans"); the look holds no point of what a hand holds; what the camera
  remembers from `OVER_SEEN_Z` (0.93 m) up is taken to go on up to its head
  (`_camera_over`: `keptOff` `head`, and a look's bow) -- ⚠ OVER WHAT A HEAD
  GOES OVER (a station's boss 0.92 m, fences and counters 0.90, a carried
  plate's rim) AND UNDER A SHELF'S HIGHEST SEEN BOARD (0.94-0.96): the top one,
  1.35, is in no picture, and with nothing kept off it the head bowed into it
  and the robot fell, 12 of 12 starts (`TOPS` in `tests/test_step_look.py`,
  which also asks that whatever hangs over the camera stands over something
  seen that high; SimNotes, "The switch"). It holds no hand's posture. ⚠ What
  reaches `OVER_Z` is judged from its own start as well (`_Room._head_stops`):
  by one start for both, a step begun beside a board went as near the wall
  beyond it. A row says where it acted (`headKept`, `Body.head_kept`). A step's
  record says `pressed: "unjudged"` and carries no `mdx`/`mdy`; a hand's first
  look and the step's stop for the other robot read the D435's newest frame
  (`_camera_sighted`). ⚠ The charge's seat step aims at the seat window's
  middle and faces a way off its heading first (`_seat_step_routine`). ⚠ A
  step the UNPLUG asks (`step_routine`'s `way_in`, given by
  `charge._step_back_routine` and `_back_off_routine` alone) with its plug in,
  put in by its dock (never a redock's, nor one no dock put in: `plugged_by`),
  that walks straight back (within `STEP_VIEW_RAD`, no turn) no further than
  `PLUGGED_BACK_M` (0.40 m, the standoff behind the seat) walks unseen, back
  over its own way in (`_back_the_way_in`; SimNotes, "The unplug's step back
  with no LIDAR"): NOTHING SEES BEHIND IT (the room's memories forget in
  `KNEE_S`, and after a long charge hold nothing there); its guards are the
  other robot's disc (`_kept_off`), the bound, and the look after it. Never
  asked past `PLUGGED_BACK_M` back in one unplug, by its legs' own count of
  the steps given it before (`charge._unseen_left`: a back-off's seat is a
  look's word; a restart inside an unplug begins the count again). One step,
  the unplug's step back -- only facing its station, as it believes, within
  `STEP_VIEW_RAD`, now or as its dock put the plug in
  (`HumanoidMission.plugged_facing`, kept as `pluggedFacing`; B67): the creep
  turns the body up to 18.8 deg in 25 minutes and its belief follows (by the
  walls, `walls.PLUGGED_RUN_M`; in the count here by the gyro, most of
  it), so by its facing now alone 9 of 30 such charges stayed plugged in (0
  of 30 with its dock's, `b67-unplug`); by its dock's -- only while its
  belief turned no more than `UNPLUG_FIX_MAX_RAD` (25 deg) since -- the body
  faces at most 10 deg and the creep's turn off the way in, and the step
  ends up to 11 cm across. ⚠
  The docked facing is the last look's, turned since by the legs' reckoning
  alone (`_by_legs`: a correction is no turn); the next undock's alone,
  forgotten as that undock begins (after a failed unplug the undock's turn
  may end short inside `CREPT_FACING_RAD`; a save inside an unplug has
  none), by a fall, a redock and a dock's start -- and its back-off only
  within 10 deg of straight back: a
  back-off turned further by a look that saw the creep's turn is refused as
  before, and the hand tries from where the robot stands; every other step
  back is refused, a procedure's with its plug in too (a turn on the spot
  never is).
- ⚠ WHAT THE FLOOR'S MEMORY KNOWS LOW STAYS KNOWN THROUGH A FRAME THAT READS
  ITS CELL FREE (#837; `FloorMemory.fold`; SimNotes, "A low thing read free
  beside itself"): a frame frees the cell 2 cm beside what it met, and one its
  rays passed over the thing's top; met again with its head height out of the
  picture that cell counted a minute (the clear's step toward its bin refused in
  12 of 180 flights, all lost: in five of the six looked at, over one such cell).
  A free word takes the flag only where that frame saw the floor BARE there: its
  ray `LOW_MIN_Z` over the cell gone on half the way from there to the floor (⚠
  never asked by `_seen_past`'s own margin: at the data sheet's told noise that is
  more than the whole way, and a bin taken away stayed known low), nothing met at
  its knees within `STEP_SEEN_TOL_M`. Neither word renews it (`low_t`), a free
  cell's rides a save too, and it moves NO WORD (`tests/test_low_kept.py`). ⚠
  Something tall put there unseen is taken for the low thing till the flag ends,
  and the arm presses it (176 N): nothing in this house moves so. A row says where
  it had a part (`lowKept`, `Body.low_kept`).
- ⚠ A THING MET AT ITS FOOT ALONE IS AS LOW AS THE CELL BESIDE IT (#837;
  `FloorMemory._by_a_low_one`; SimNotes, "A low thing met at its foot alone"): a
  picture's edge runs through a low thing, and one cell met with its head height
  outside it, 2.5 cm from one the same frame knew low, counted a minute and
  refused the clear's step toward its bin. Past its `KNEE_S` a met cell counts
  while one within `STEP_SEEN_TOL_M` holds a flag that counts, met or free, no
  longer than that flag nor than `FLOOR_FREE_S` from its own met word. ⚠ ASKED,
  NEVER WRITTEN: written, the next cell would ask it in turn, and a wall beside a
  bin be low from end to end. ⚠ None borrows near a tall point, its own foot met
  yet or not (`_tall`, `floorTall` in the save): one from a pixel under `OVER_Z` up
  bars 15 cm round it (`STEP_SEEN_TOL_M` and `KNEE_JUMP_M`: a belief slid 8 cm got
  round 5) until a frame READS something further on at the cell's own head's
  height, ⚠ never by an empty pixel: the robot's raised arm leaves those,
  whatever stands behind it. ⚠ WHAT IT GIVES UP: something tall met at a picture's
  side, its foot in it and not its head's height, within 5 cm of a thing known
  low, is passed like it -- a leaf or a board of any width, not a post alone:
  the step goes its whole length and its middle ends 0.2 m from the leaf, not
  0.30. ⚠ Two heights count as tall, on purpose: what the HEAD is kept off counts
  from 0.93 m up, for a minute, and this memory asks at 1.05 m (`OVER_Z`), so a
  shelf's board at 0.95 m is kept off the head that minute and is low here after.
  A row's `beside` and `withoutBeside` (`lowKept`) say where it let a step go.

## A hand's force

- ⚠ A hand at work, standing, reads its force off the whole body (#547 stage 2,
  `arms.SelfModel.felt`, `reach.FELT_PHASES`, `Reach.standing`; "A hand's force
  off the whole body"; `--feel`): the robot's balance in least squares over the
  trunk's six rows and the legs', the waist's and the working arm's joints,
  each weighed by the friction it may hold still. ⚠ A joint on its stop is left
  out (`STOP_RAD`: the elbow's stop read 11 of 20). ⚠ The hand's twist is an
  unknown of about 1 N m (`TWIST_SD`; as none, the jobs read 1.3-3x worse). ⚠ A
  balance whose rows will not agree reads nothing (`CLOSES`). ⚠ The arm's alone
  for a hand not out and while walking (`Reach.standing` is off until the
  mission says so, every step). All the world pushes on but the soles reads as
  the hands'.
- ⚠ What the robot reads of it takes the body's own motion in while the hand
  goes its own way, as its senses have it (#631, `Reach.sensed_force`, which
  `Body.hand_force` returns; `arms.Motion`; "A moving hand's force, its motion
  taken in"): the trunk's off its IMU, the arms' and the waist's off their
  drivers' speeds differenced over two physics steps (`MOTION_STEPS`), the
  legs' left still; 9.9 N at most after a move's first 0.1 s (`axes.MOVING_N`,
  12, which the robot is told); a hand that holds or is held
  (`reach.HELD_PHASES`) is read as still.
- ⚠ The body's own loops never read it (`Reach.force`: the stop on a push, the
  ease, the force move's loop): as they are, every flight that reads no force
  sensor is today's bit for bit. ⚠ Never fed to a standing policy: it is the
  legs' torques, the policy's own commands.
- ⚠ The force loop slows before its ask (#547 stage 3, `reach.AHEAD_S`,
  `BACK_SPEED`; "The force loop"; `--bar --oracle`): closed on the hand's
  reading over 0.03 s carried 0.1 s ahead at its rise, backing off at twice its
  speed, a held hand backing off toward the hand (joints no faster than
  `JOINT_RATE`, a setpoint ramped): the bar takes at most 1.2x its ask on the
  truth (1.7x before), on the robot's reading every way but up (1.4-1.6x: the
  reading lags a turning grip). ⚠ A hand going is only slowed by where its
  force is going; `pull.force` and held fast stay on the 0.1 s mean (the cube's
  "it pressed" reads it).

## The waist

- **A yaw at the pelvis's top, +-60 deg** (#560 (c3); `HumanoidSpec.waist_yaw`,
  `arms.Waist`, `reach.with_waist`; "The waist built"; Parts.md, "The waist's
  yaw"): an RS03 turning the torso, the head and its sensors, the port and the
  arms, #620's `yaw` candidate exactly (a test), at its zero the body before it
  to 1e-15 m; `waist_yaw=False` draws that body byte for byte, the one #620's
  and #621's instruments measure from. The served stand is waist16, retrained
  on it (`training/CLAUDE.md`).
- ⚠ A posture is (height, pitch, waist), every square one first, then the
  turned ones by #620's cost (`with_waist`: by that cost alone it turned before
  it bowed deeper, and the served door and chest passed 23 and 14 of 32 draws
  where square first 28 and 25); held in its posture through a carry, and no
  `move` axis (Ben, 2026-11-05).
- ⚠ WHAT RIDES IT IS POSED OFF ITS ENCODER every frame (`perception/mount.py`'s
  `Mount.pose`, `HumanoidMission.waist_read`), the LIDAR's band levelled
  through the IMU's tilt composed with its turn; a pose handed no reading is
  refused, never laid at zero.
- ⚠ The walker and the get-up never knew it: a walk takes the legs once it
  reads home (`Reach.waist_home`), or, its hand-over's budget spent
  (`STAND_BACK_S` once every arm is at ease), with it commanded home; the
  get-up walks it home stiff (`Reach.hold_waist`).
- ⚠ Its gains are its own (`WAIST_GAIN_SCALE`), and it is set going and stopped
  at `WAIST_ACCEL` only because the stand's training turns it so (a test reads
  training's source).

## Body, walking and the map's height

- ⚠ ITS TERRAIN IS BOXES ALONE.
- **A `Body` that walks through the Navigator** (#507 stages 3-4; `body.py`,
  `mission.py`, `walk.py`, `odometry.py`; "The humanoid behind Body", "The
  humanoid walks"): `body_for` builds it by its joints. A hand's members are
  `Body`'s (`reach_routine`, `release_routine`, `grip_routine`, `gripped`,
  `hand_force`). Its legs are the walking policy's while it moves
  (`models/humanoid_walk.npz`, walk2, `Pluggy-Humanoid-Walk`) and the standing
  policy's while it reaches, handed over at a standstill with its arms home, or
  a hand that holds carried at its side (#682, below).
- ⚠ `reach_routine` is True only of a hand holding at its goal, never on
  `Reach.done` (which a hand stopped short is) nor of any hand after a fall's
  stand-up; a fall ends a ramp too, and the stand-up keeps the grippers (#520).
- ⚠ A blind walker gives up what risks a fall (rough4, gone).
- ⚠ Its map is laid from its LIDAR's points laid flat (#581 stage 2;
  `perception/CLAUDE.md`), over the house's 2.4 m walls.
- ⚠ Under `sensors="cameras"` a point is a wall of its D435's map only from
  `wall_floor` up (`_fold_map`, `FAR_FLOOR_M2`, #837's B54; SimNotes, "The
  D435 at its datasheet's error"): `LOW_MIN_Z`, raised by the TOLD figure
  where its height error, noise_k z_ax |p_z - e_z| along the AXIAL depth,
  outgrows the part's 5.9 sigma at its farthest floor, and capped there, so
  at the part's figure it is `LOW_MIN_Z` for every point (one hit lays a
  wall: at the sheet's 0.01 single far-floor points shut a door). ⚠ A ray
  still ends on its bearing's nearest return from `LOW_MIN_Z` up: one under
  its wall floor ends it a cell's diagonal short, laying nothing (run on to the floor
  behind, it cleared a box laid from nearer). ⚠ The low layer takes a point
  from the same height ON BOTH STACKS (`_fold_low`; from `LOW_MIN_Z` alone the
  sheet's bare floor shut a door; `serve.py` refuses `--d435` with the LIDAR,
  so there only an instrument's rows move). A cell holding a point it refused
  takes no floor's vote and, only while the robot moves (over 2 cm since the
  last frame folded: stood still, a short-reading camera laid bare floor), is
  raised to 0 (from floor already seen, -4, a 0.09 m box needed 8 hits and got
  5 to 8). ⚠ Its cost at the sheet's figure,
  the camera reading long: a 0.09 m box is laid 0.6-0.9 m off, a cup that high
  0.5-0.8 m off in 7 approaches of 8 and in one not at all, and a cup laid from
  near goes again seen from 1.5 m (a box keeps most of its cells).
- ⚠ A headlight lights the robot's cameras: a scene the robot sees by keeps the
  house's light, and a filmstrip brightens its own tiles alone.
- ⚠ Its limbs meet each other and its trunk only as the model names
  (`model.LEG_GEOMS`' and `ARM_GEOMS`' pairs): its geoms touch nothing else of
  its own.
- ⚠ Its odometry tells the planted foot at 3 mm (`odometry.SWAP_M`), and the
  Navigator never walks it sideways. Under `sensors="cameras"` the BELIEF, in
  a step's walks and any walk asked a sideways part, tells it by the weight
  each sole bears instead (`HEAVIER`, `StanceOdometry._bearing`,
  `HumanoidMission.step_walk`; SimNotes, "A sidestep's planted foot"): by
  height a sidestep read 2.2 cm short at the median and 5.6 at the worst, and
  by load a walk between places reads long. ⚠ The gate is read off each
  command (`_before_step`): any other move asked ends it, so no walk after a
  step cut off (a restore, a close) inherits it.
- ⚠ But under `sensors="cameras"` everything the BODY does in a step reads a
  second count by height on the same ticks (`odometry.HeightCount`; SimNotes,
  "A step stops by the height's count"): the walks' stop, stall windows, "too
  short" and report (`_by_legs`), a reach's and a withdraw's feet
  (`reckoned`), how far the walks since an ended turn went (`mission._gone`, by
  `reckoned` too), and both soles planted (`StanceOdometry.apart`: the
  hand-back, #803's counter) -- the jobs' references and `STEP_DY_SHORT_M`
  were made on that step, and counted right the set-the-table job fell 17 ->
  6 of 20. Only the belief's own bookkeeping reads the load rule and the middle
  between its soles (below); under the LIDAR the count never runs.
- ⚠ Under `sensors="cameras"` its odometry's step is EXACT
  (`StanceOdometry.exact`, #837; SimNotes, "The legs' two faults"): each
  corner's place laid through its own tick's heading, the tick the planted
  foot changes counted off the foot it leaves, a correction turning the frame
  the held corner was laid in, and that heading kept across a restart
  (`laid`). Under the LIDAR the step is as it stood -- a turn over a planted
  sole read as a move, a tick lost every step (3-4 % of the way) -- because
  the matcher hides both there and fixing them changes the deployed design.
- ⚠ Under `sensors="cameras"` its odometry holds a planted sole at the
  corner nearest its CENTRE OF PRESSURE, where the ankle's two drivers'
  torques place the floor's push (`StanceOdometry._centre`, `ANKLES`,
  `LIGHT`; SimNotes, "The sole turns about its loaded corner"), never its
  lowest: a flat sole's corners lie within 0.15 mm and the model of itself
  reads them 0.8 mm off, and the sole turns on the floor about the loaded
  one (0.6 % of the way across, as built). The whole weight with the other
  sole up; with both down the load is not read, and the corner is the one
  nearest the line the centre moves along. The torques are the drivers'
  replies, noise drawn as always; the corner rides a restart (`loaded`).
- ⚠ Under `sensors="cameras"`, once both its soles have read planted for half a
  second (`odometry.BOTH_TICKS`, `PlantedRun`) and lie flat, its odometry holds
  the MIDDLE between them, no corner of one (SimNotes, "Standing on both soles,
  the middle between them"): the floor gives under a standing body, its soles
  turn and slide, and the corner's own way over it read as the pelvis moving, 4.1
  cm a stand over 21 recorded ones, 1.5 by the middle. ⚠ The mean of what the two
  soles slide it does not read: the faces it sees give that back
  (`mapping/CLAUDE.md`), and alone it ended worse than the corner in 6 of 13 chest
  stands, by up to 7.1 cm. ⚠ Not on a tick that changes the foot, and not under
  half a second: at 0.1 s it acts in turns on the spot too. ⚠ On every tick it
  acts its difference from the corner's count goes into `HeightCount.ahead`, so a
  step's stop and report, and `reckoned`, stay the corner's. ⚠ And so does what
  ends a hand's pull, "feet moved" (`_held_routine`, by `reckoned`): the stance
  is the very middle held, and read a sole dragged 15 cm as half a centimetre. By
  the corner it reads mostly the held sole's turn, 12 cm a radian, and half of what
  one sole is dragged from the other. The LIDAR robot's count is as it was to the
  bit, and so is every tick the rule does not act on. ⚠ It acts on the walking legs
  too: on a walk's first 0.2 s, until a sole lifts, and wherever both soles have
  then been down for half a second (17 and 90 of a day's 395 s, standing still).
  Its half second rides a restart (`onBoth`, `bothRun`) and begins again after a
  get-up; a flight's row carries a mark that it acted (`middleCm`), no distance.
- ⚠ Under `sensors="cameras"` the building's walls it remembers put its place
  right at the day loop's pass alone (`settle_place`, `known_walls`; the rules are
  `mapping/CLAUDE.md`'s), by up to 15 cm each way at once: never ask it where a
  program, a walk or a hand is under way. ⚠ Whatever puts its place afresh goes
  through `_close_placing`, which clears them, and whatever loses it says so to
  them (`known_walls.fell`: a fall, a hang of `placing.HUNG_M`).
- ⚠ A procedure's `face` ends when a hanging hand is caught ("A turn that is
  carried away"; `mission.verb_face_routine`): a joint of an arm 0.11 rad further
  off its command than as the turn began, 0.3 s running (`FACE_CAUGHT_RAD`), or
  0.05 rad with the pelvis, by the belief, 18 cm from its start
  (`FACE_LEANT_RAD`, `FACE_CARRIED_M`): a hand caught by a table's leg walked the
  body into a bin, and it fell. ⚠ Neither the distance nor 0.05 rad alone: each
  ended ordinary turns whose flights then lost their pass. Read off the drivers'
  replies (`Reach.arm_errors`), never the waist. ⚠ The verb's alone, never the
  loop's own turns nor a `step`'s; the start is after the hand-over (a bow's way
  up is no carry); with no LIDAR the distance is less what corrections moved the
  belief by (a placing after a fall moves no body), under the LIDAR never; not
  read once the heading is reached. ⚠ A turn ended so
  is not begun again where it was: until the walks since have moved its stance
  5 cm or turned it 0.5 rad, or a program has sent an arm somewhere
  (`FACE_AGAIN_M`, `FACE_AGAIN_TURN_RAD`, `FACE_AGAIN_RAD`,
  `mission._leave_ended_turn`), any `face` is answered no at once, on whichever
  legs, with no step taken; kept through a restart, cleared by a fall and a
  stand-up. ⚠ A WALK IS READ BY ITS LEGS (`mission.reckoned`) FROM WHERE IT WAS
  ASKED TO WHERE IT CAME TO REST (both soles planted, 2 s at most: on a thin
  plate one never reads so), the walks added as vectors: never a sum of ticks,
  one read under 1 cm no way at all (`FACE_WALK_LEAST_M`), nor the believed place
  (a bow, a scan's correction move it). ⚠ STANDING ADDS NOTHING: the legs reckon
  the stance 2-7 cm on in a minute, its middle 1 cm at most (3 with a hand
  held), and after a turn it truly twists back, up to 0.35 rad in the first
  minute and then no further (0.41 with a hand held); what it so twists BACK
  comes off what the walks turned it, by the whole stand and never tick by tick (the reading's noise wears it to nothing).
  ⚠ A turn on the spot counts by its heading alone (up to 8 cm read
  that the feet do not go); a sidestep to the left is read short, and a step that
  turns and walks counts the turn's error. ⚠ Only an arm a PROGRAM sent: the
  joints commanded (`Reach.q_cmd`), never `data.ctrl` (a bow moves its gravity
  feed), never a hand drawn in for a push (`Reach.drawn`), nor what a hand-over
  to the walk sends home (`_handing_over`; a run ended within the half second it
  is on its way frees the turn). ⚠ Each other `face` takes its zero,
  the place and the arms' readings, as it begins: a hand already caught then, after a walk, does
  not end it; a leg or the trunk caught with quiet arms has no line at all.
  Rows count it (`faceCarried` in each, `faceStopped` only where it acted, a
  turn refused so as `again`).

## Climbing, falling and getting up

- **It climbs the house's flight on its own map, and gets up** (#507 stage 5;
  `scan.py`, `odometry.py`, `getup.py`; "The humanoid climbs, falls and gets
  up", "One walker that sees the ground"; `tests/test_humanoid_stairs.py`): the
  walker that sees the ground (`models/humanoid_walk_seeing.npz`,
  `-Walk-Seeing-Fine`) is NOT served (serving it is Ben's call); it is shown
  the D435's map at its grid (`HeadScan`), laid at `mission.DEPTH_PERIOD` (5
  Hz; at 10 Hz one robot's real time fell 2.7x -> 1.8x). Coming down a flight
  is the open half.
- ⚠ It is shown ground it could step on: a wall's cell (one frame's points
  taller than `WALL_SPAN_M`) and what joins its ground only through a rise
  taller than `STEP_UP_M` (a counter's top, the deck) read as the nearest
  ground.
- ⚠ Its height is never laid off the map: the planted foot on a flight is the
  one nearer the mapped ground under it (the height under 30 % of its
  footprint, never its highest point), the height moves only as the planted
  sole does, and frames register it on flat cells; under a sole is ground, and
  a sole tipped over a tread's edge is followed by its corner on the ground.
- ⚠ A planted sole's footprint goes into the map at the legs' height, the
  camera's cells included; a footprint a few cm off a flat floor is a step.
- **A fall is the get-up policy's** (`models/humanoid_getup.npz`, getupwall14
  of `-Getup-Wall3-Mirror` since #679, every joint): a tilt `FALL_TILT_RAD` off
  the posture the legs hold and off upright both, or the pelvis under
  `COLLAPSED_M` over the lower sole, handed back once stood still.
- ⚠ A tip is read off the bow the legs hold and off upright, the nearer
  (#520, #724; `getup.tipped_past`, `Reach.held_pitch`, exactly upright at
  the stand; "A fall backward out of a bow"); a forward fall from a bow is
  the collapse's to take.
- ⚠ The mission waits out a get-up before a walk takes the legs or the standing
  policy takes them back, and on standing forgets its ground map and starts its
  height again.
- ⚠ `stuck_after_s` is `GETUP_BUDGET_S` (20 s), timed from the get-up's start
  whatever its tilt (#684); a stand under `STOOD_AGAIN_S` (5 s) between two
  get-ups is one struggle on one clock; a fall off the landing, or one that
  leaves it on its side front to a face within 0.1 m, still ends stuck (#679;
  "The wall get-up's second and third rounds").

## The pair in the house

- **Served in the house, and deployed** (#559 stages 1 and 4; `world.py`,
  `lifecycle.world_config`, `tests/test_humanoid_served.py`; "The humanoid pair
  served"; its Observatory period): `home_humanoid` is the house with its own
  fixtures (`home/CLAUDE.md`), its jobs the hands' (`economy/CLAUDE.md`), the
  pair colliding (`PAIR_BITS`, the root's two-robots rules). ⚠ It is built at
  LOAD from the house's file (`world.py`): the humanoid(s), then the lab
  plates' signs (#419), the boards' and the areas' tags and the park's sign,
  its three stations and the storeroom's counter -- one house, no second XML;
  its robots are attached AFTER the house, so read them by name. Its cameras'
  near plane is 0.10 m, set on top of the house's pinned extent (`NEAR_M`:
  MuJoCo's own, 0.37 m, cut a hand near the head).
- ⚠ Its restart keeps parity (`HumanoidMission.kept_state`: the drivers' steps
  and targets, the gains they set in the model, the senses' noise, the reach,
  the reckoning's planted foot, the walls its layer is kept off), ⚠ its models
  of itself as last posed (`SelfModel.kept_state`: the band and a look are
  placed through them until the next tick), ⚠ and the station as its dock last
  saw it, which its unplug places the station by where that station is chosen
  back (`HumanoidBody.kept_state`, #801; forgotten once an unplug takes the
  plug out, and by `forget_world`). Its periodic save never with a hand at work
  (`Body.working`; one its program left out, after `HAND_OUT_S`) -- a run's end
  and a stop past its bound save one (#804), and the restore ends the routine
  that moves it; a test saving on a step every controller's period divides read
  a fresh reach as kept.
- ⚠ It rests standing (`way.py`: no motion command for `REST_S`, 8.6 s, no walk
  of its own, no hand out, on its feet) and is asked aside by #415's one rule
  and walk (`HumanoidWay`) beneath whatever routine holds it, its posture the
  stand's before the walker takes its legs, ended by a routine that takes them,
  a stand-up or a true death (`drop_aside`, #580); its front stop backs it off
  within the step, never ends it.
- ⚠ Never asked aside while its plug is in (`plugged_in`, the port's catch; its
  refusal "charging"), read off the plug, never `Body.docked`.
- ⚠ Its walks keep off no plate (its shock plate is off), ⚠ and no verb presses
  one: a walk across one presses it (#559 stage 4).

## Charging

- **It charges by a cable it plugs into itself** (#559 stage 2; `charge.py`,
  `activity/station.py`, `tests/test_station.py`; "The humanoid's charging
  station"): a station in each building (the living room's wall, the research
  center's lobby, the mall's concourse; tags 58-59, 64-65, 66-67;
  `world.stations`), a plug on a tool balancer that draws it home into a cup, a
  magnetic RoPD port on the torso's front (Ben, 2026-10-30: no trunk point is
  in a head camera's view). The routine is ours, off its senses (the station
  off its two tags, the port off its model of itself): the open jaws slid along
  the plug's axis, never in from its side; pushed to the body and let go; a
  miss fetched again from the cup a step aside; the seat never more than 3 cm
  nearer the station. 339 W net; the reserve 19.5 Wh, to the nearest station
  from the park's west sidewalk.
- ⚠ Which station is the body's to choose, once a charge
  (`Body.choose_station`, #560; "The grown world"): the one its plug is in,
  else the nearest by a walk over its own map (`Navigator.nearest_by_walk`); a
  lost robot fixes off whichever station it sees and charges there; kept across
  a restart (restarted plugged in at the mall, an unplug reached for the
  house's plug).
- ⚠ The plug-in takes the seat as the walker leaves it (`charge.GRIPS`, #559
  stage 3): the fingers swung 20 deg toward the plug's back and the grip 1 cm
  further back, straight across where that hand's way in is barred; the port
  read once the hand holds the plug.
- ⚠ A squeeze on a plug a catch holds begins at 5 N. ⚠ It holds the plug only
  at the jack's width (`PLUG_GAP_TOL_M`): wider is the station's boss, and the
  hand draws back along the plug and grips again.
- ⚠ A try's hand is placed off a look of its own, taken standing still, the
  station carried as the feet carry it (#596, `charge._carried`,
  `LOOK_SETTLE_S`; "A plug-in that missed every try"): moved as far as the
  belief moves its stance, never turned with it; the port read at each move. ⚠
  The plug is let go where the push stops, pressed on the body: put back on its
  line after (the push slides the hand 6-11 mm), it was let go 9-12 mm off the
  body and the port missed 20 let-goes in 140 seats. ⚠ A step to the seat walks
  by its legs' reckoning (`step_routine`, #581 stage 2): the band's matcher at
  the station, its corrections walked as steps, stopped one 3.6 cm inside the
  seat, and the walker cannot back up so little.
- ⚠ The unplug lets go at the cup's mouth (`CUP_SHORT_M`: carried to the seat,
  the plug was driven into the boss and the robot fell). ⚠ It begins at its
  seat too (#703, `charge.unplug_routine`'s back-off, `UNPLUG_IN_M`; "The
  unplug after a long charge"): plugged in, the balancer's 2 N creeps the robot
  in; further in than 6 cm it backs off to its seat first, never turned on the
  spot first, by the station as it last saw it, and a failed try goes again off
  a look of its own; a charge's end that left the plug in says so
  (`UNPLUG_FAILED`). ⚠ After a charge its own clock says was long enough to
  creep, the first try steps straight back first and looks (#703 option 2,
  Ben's call of 11-23; `charge.crept`, `CREPT_AFTER_S` 300 s,
  `HumanoidMission.plugged_t`, set by its dock and kept across a restart): the
  creep its clock gives and `CREPT_PAST_M` (5 cm) more, whatever its belief
  says (docked, the belief walked 0.13-0.21 m off the body with every fit
  `ok`); a charge of unknown length steps back as far as a creep goes. ⚠ One
  that fails twice leaves the plug in, and after the undock's turn the rope
  pulls it into the port's face, which the catch holds: the walk stalls.

## The station's fix, and a robot lost

- ⚠ A look at a station's two tags past `FIX_TOL_*` (10 cm, 2 deg) moves the
  belief and drops the map and its places, whatever it moved by (#476, #681;
  `HumanoidBody._fix_at`, `forget_world`; "A station's fix that moves the
  belief drops the map"), the dock's window laying the map afresh
  (`mapping/CLAUDE.md`; never the lost search's). ⚠ A copy under `FIX_TOL`
  fires none (Luca's house dock of 11-25 sat 8.4-9.4 cm west for 80 minutes).
  ⚠ Under `sensors="cameras"` it keeps the walls' axes where its heading
  agrees with them and forgets them where it does not (`WallHeading.fixed`,
  put back after `forget_world`, `wallAxes` on its row; `mapping/CLAUDE.md`).
- ⚠ **Under `sensors="cameras"` the DOCK's fix keeps the map's floor alone
  by default** (`HumanoidMission.fix_keeps` `floor`, `FIX_KEEPS`;
  `keep_map`; SimNotes, "A station's fix keeps the camera robot's map"):
  its floor sure at most `KEPT_FLOOR` (-1.0), every wall and the low
  layer's back to unseen: the layer's obstacles go as at a dropped fix, and
  the knee's and the arms' memories stay as at a dropped fix. Seeing 3 m, a
  robot whose map was dropped walked
  the long way round after every charge (`drop`), and one that kept it as
  it `lies` walked the long way home once, its true way cut by walls
  laid off where they stand (missing home in 6 of 20 one-lap draws
  against drop's 2).
  `floor` passed every judge, all flown on the LIDAR's head (three laps'
  walk medians summed 1484 s, drop 1626, lies 1420; home 19 of 20 as
  drop). ⚠ A wall it forgot and has not
  seen since reads as a gap between kept floors: a walk past one can plan
  through it until it sees it (lap 2's shop walk, 178 s against drop's
  108). ⚠ Nothing explores by itself after one (`floorExplored` stays
  true); a decided `explore` finds a frontier at every forgotten wall and
  walks to them, each laid again as it is seen (drop left the whole house
  frontier). ⚠ The scripts' `--keep` defaults to the robot's own
  (`test_long_flight.py`). ⚠ Only on axes taught BEFORE the fix that keep
  through it, a move up to `KEEP_FIX_MAX_M` (0.5 m; 2 of 114 measured dock fixes past it) and a
  turn under `KEEP_FIX_MAX_RAD` (2 deg; dock turns measured 0.0-1.2): the
  map is never turned nor moved. ⚠ The lost search's fix, one past a bound,
  on axes untaught or forgotten, and every fix under the LIDAR drop it as
  above. ⚠ A kept fix closes a placing window and drops a step aside and the
  find's memory; the explore stays laid, its blacklist cleared
  (`HubLifecycle._belief_step`); no History line (narrated only), `MAP_GONE`
  only where dropped. ⚠ `fix_keeps` is the class's (an instrument's switch,
  `long_flight.py` and `stack_routes.py --keep`); the LIDAR's stack drops
  whatever it says.
- ⚠ **With no LIDAR the look after the unplug's step back puts the belief
  right by the station** before the hand is aimed, its aim against the body
  unchanged (`HumanoidBody.fix_at_unplug`, `_fix_at(seen, unplug=True)`;
  SimNotes, "The unplug's step back with no LIDAR"): plugged in, the body
  creeps and turns while its legs count nothing, and walked off from the
  crept belief the D435 laid a door's jamb beside itself and shut the door.
  ⚠ Only within `UNPLUG_FIX_MAX_M` (0.35 m) and `UNPLUG_FIX_MAX_RAD` (25
  deg), what a creep explains: further, nothing moves and the trace says
  `far`. ⚠ It keeps the map (`keep_map`) whatever the turn and the axes,
  unless `fix_keeps` is `drop`, and sets the heading as known, the axes and
  the gyro's parts not weighed (the turn is the body's); no History line
  where kept. ⚠ Under the LIDAR it moves nothing: the matcher followed the
  creep.
- ⚠ Lost, it looks by its head's camera and walks nearer by what it saw, never
  by its belief (`HumanoidBody.lost_routine`, #572 stage 3; "The station found
  from far off"): a look round where it stands, then viewpoints outward from
  where it believes the station is, and, seen, to `charge.NEAR_M` out of the
  station as the look placed it (`charge.rough`); a look that fits it near
  (`near_fit`: the colour imager's, or within 1.6 m the head's) is a fix
  (`_fix_at`, the anchor's too), ⚠ never a far one (past 2 m the pair's facing
  reads up to 40 deg off). Searched too after walks that never got there
  (unless the other robot stopped them), bounded by the pack; the walk itself
  is given 6 s a metre of the straight line (`CHARGE_WALK_S_M`). ⚠ It finds the
  station from within 5 m of the truth (109 of 109); begun further off, across
  the street, 6 of 38 ran out of their 600 s outside the house's south fence.

## Finding places

- **`find` is a verb where `world_config` has `places`** (#419; `places.py`,
  `home/places.json`; "Places, not coordinates"; the root's places rule): the
  search looks where the fixture puts it, then from the address, then on a
  lattice outward from the address. A place merges as `mapping/CLAUDE.md` says.
- ⚠ The walking look is a render: once a metre or 45 deg of turn, never oftener
  than 0.5 s (`LOOK_MOVED_M`, `LOOK_TURNED_RAD`, `LOOK_EVERY_S`).
- ⚠ The walk to where it should be is given what a walk that long needs (#698,
  `places.guess_patience`): 10 s (`GUESS_WALK_S_M`) a metre of the walk there
  as the planner prices it over its own map (`Navigator.walk_m`), at least a
  viewpoint's 90 s.
- ⚠ A look from where it should be that the other robot stands across waits for
  it (#783, `HumanoidPlaces._wait_across_routine`): a robot its LIDAR sees
  (`seen_at`), standing or resting where `others` places it, between its head
  and the place within a body's width of the line (`SEAT_HELD_M`), is waited
  for, standing still, `HIDDEN_WAIT_S` (120 s) at most and never past the
  find's patience; then it looks again from there (walking back to its standoff
  first if it stands more than `LOOKED_M`, 1.25 m, off it, asked aside
  meanwhile) and searches as before. ⚠ Never one placed only where it says it
  is, nor one down, dead, beside or behind its head.
- ⚠ A walk for the address whose stand-in is a detour goes to the floor it has
  seen nearest the address, on its own side (#787,
  `HumanoidPlaces.address_floor`): where its map holds that no body stands on
  the address (its lattice cell no floor, the map's doing, never a disc), has
  seen the address's own cell, and prices the walk to its stand-in more than
  `ADDRESS_DETOUR_M` (15 m) longer than the walk to that floor; asked of the
  walk's first plan and of its stand-ins as it walks, each again once
  `ADDRESS_REJUDGE_S` (10 s) has passed, taken once (a sign's coordinates 5 cm
  off the storeroom's east wall stood in outside it, and the walk went 53-89 m
  round the building). Its side: of the seen floor within `ADDRESS_FLOOR_M`
  (2.5 m), the stretch its walk comes to first. ⚠ An address whose own cell it
  has not seen (a wall seen from its far side) walks as before. ⚠ The check's
  plan leaves nothing in the memo (`_plan_near`, never `_plan_to`: left there,
  a drive whose first step planned nothing took it later, and a try parted from
  the base).
- ⚠ Inside the address's building, its rooms it has not seen come first (#796,
  `places.building`, `next_viewpoint`'s `inside`; "A find looks inside its
  address's building first"): the building is its OWN planning map's walls --
  the solid cells joined across gaps under `DOOR_M` (1.6 m; this world's doors
  are 1.0-1.5 m, its streets and alleys 3 m or more), the piece most of 64 rays
  from the address meet first within the LIDAR's 8 m, where at least 32 do, its
  smallest rectangle less `INSIDE_M` (0.15 m) -- and the lattice points inside
  it in space it has not mapped that a walk reaches come first, then its own
  floor inside, then those inside no walk reaches, then outside as before. ⚠
  Never the world's rooms (#419), nor the places it has found: each hangs on a
  wall its map already holds. ⚠ A door wider than `DOOR_M` splits a building's
  walls: under 32 rays on one piece there is no building, and the order is the
  old one. ⚠ And anything solid within `DOOR_M` of its walls joins them: the
  house's gardens are inside its building (beyond its address's search radius).
- ⚠ With no LIDAR, its building's OPEN EDGES come right after the unseen rooms
  a walk reaches (#837, `places.Building.open_edge`, `next_viewpoint`'s
  `open_edge`, `HumanoidPlaces._building`; "With no LIDAR, a find looks from
  its building's open edges"): frontier cells inside, within `SEARCH_STEP_M`
  (2.5 m) of a side of the rectangle, with none of the BUILDING'S OWN walls,
  joined across gaps under `DOOR_M`, on the line to that side, and a walk
  reaching them; then the rest of its floor inside, every other group as
  before (the camera map's 2.7 m of walls ended the rectangle at the dining
  room's wall: the shop's tag was found at the first search in 29 of 48
  flights, 47 of 48 with the rule). ⚠ Joined, never the bare cells: through
  the depth camera's 0.15-0.95 m holes in a seen wall, 153-178 of the dining
  room's frontier cells read open. ⚠ An open edge no walk reaches stays with
  the rest of its floor (moved up, each cost up to a viewpoint's 90 s). ⚠
  With a LIDAR, none: its order is #796's. ⚠ Nor in a lost station's search,
  which passes no building.
- ⚠ With no LIDAR, what a look round had IN OPEN SIGHT is no unseen room and no
  way on (#837, `HumanoidPlaces._looked_at`; "With no LIDAR, what a look round
  had in open sight is no unseen room"): inside the building, a lattice point
  its map does not hold or an open edge, within `BUILDING_REACH_M` (8 m) of a
  look round and nothing solid on its own map between, waits with the rest of
  its floor there (the depth camera maps 4 m round a look: the far ends of two
  rooms it had looked round in came before the shop, 4-8 viewpoints a search to
  the LIDAR's 2); a wall its map does not hold yet is open floor to it
  (SimNotes, the known gaps). ⚠ Never by distance alone: 3.5 m through walls
  sent back 91 points of rooms not looked in, at 191 picks. ⚠ AND AN OPEN EDGE
  IT WALKED FOR IS PASSED, no look round there, WHERE ITS WALK ENDED SHORT TOO,
  and a find its interrupt stopped on a walk goes on from where it stands
  (`find_routine`'s `passed`): looked round from, a corridor's next edge is in
  sight of that look and waits too (on paper the shop in 0 searches of 16;
  passed, 16; the walk in cut 1 m short, 0 of 8; passed, 8). One that led on to
  nothing new (no room unseen, no way on) is looked round from after all, ⚠ and
  that look shuts no way on (`after_all`), also where its interrupt cut it short
  and it is taken again, or had stopped a walk to any viewpoint there: it is the
  look that uncovers the way on, and shut by it the robot turned back one door
  short of the shop, out of its 600 s. A search that reached one never "gave up",
  and one that left one so has "been to" every place near there, never "looked
  from" it. ⚠ None of it with a LIDAR, nor in a lost station's search, which looks
  round at every stop.
- ⚠ With no LIDAR, a find measures its walks from floor THE ROBOT CAN GET TO
  (#837, `places.own_floor`; "With no LIDAR, a find measures its walks from floor
  the robot can get to"): where none from the address's own floor -- the free
  square nearest it -- reaches the robot, and the robot's floor is the larger,
  from the square of that nearest the address (one free square inside the table
  at the mall's address: every walk "no way", nothing counted as new, out of its
  600 s). ⚠ The larger alone: the robot itself may stand in such a hole. ⚠ A
  lost station's search tells `_search_map` nothing of where it stands, and keeps
  its walks.
- ⚠ A `find` WHOSE WALKS TOOK IT NOWHERE NEW TO LOOK FROM "gave up", in its
  last walk's words, never "not found" (#439: "looked from every place near
  there" in 23 s beside a resting robot); its walks are the log's `trace`.
- ⚠ The signs are put in at load (`world.py`), after the robots. ⚠ Places ride
  a restart with the map (no map back, no places), and a true death, a stand-up
  or a station's fix that drops the map forgets both (`Body.forget_world`); a
  kept one leaves them where they lie.
