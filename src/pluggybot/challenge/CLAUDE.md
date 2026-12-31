# Graded jobs (`src/pluggybot/challenge/`; docs/Challenges.md)

The rules for challenges, procedure jobs and their grading, the references
(`solutions.py`) and the served hand jobs' and tables' terms (#807; the root
`CLAUDE.md` says how this file loads). How the loop watches, sets out and runs
out a held job is `economy/CLAUDE.md`'s; the capability check that flies a
reference is `evaluation/CLAUDE.md`'s.

## Challenges and procedure jobs

- **A challenge is a task whose criteria were written before the robot saw it**
  (issue #120; Challenges.md): same MEASURE / JUDGE / PAY door; the sampler
  reads the WORLD, never the errand's `result`; graded at the call and after a
  hold (`lid.HOLD_S` = 5 s). ⚠ Its reward row is `economy/challenges.json`, NOT
  `rewards.json` (a row there is shown to the overseer and moves the header's
  `dataHashes`). ⚠ The house's blocks carry `GRIP_SOLIMP` (`home/props.py`), or
  a grade on them is the solver's. ⚠ A REASON PRINTS A READING AGAINST ITS LINE
  THROUGH `lid.against` (#737; `tests/test_grade_words.py`): rounded alone, a
  drawer short of its line read "came out 15 cm, short of the 15".
- **A procedure job has no errand behind it** (issues #207, #559;
  Challenges.md): `TaskKind.discharge` is `procedure` or `act` (`DISCHARGES`;
  the quadruped's `errand`s went with it, #559); claiming a hand job queues
  NOTHING — the robot writes the procedure, runs it, and sets `done` to the
  task id. The grade is `HubLifecycle._grade_routine` (`_grade_hands_routine`:
  its check's grader on the seam, the hold, one verdict), ⚠ AT THE WORD, BEFORE
  ITS ANSWER'S ACTION (#689: after it, 15 of 15 said with `idle` were graded a
  minute late; `CHALLENGE_RULE` says so, Overseer.md §2b), unless that answer
  runs a procedure, whose run is the work and is graded by the day loop once
  the queue is empty -- and a robot that died while it thought is graded there
  after its stand-up, which closes its answer, a grade mid-hold too. ⚠ A `done`
  BESIDE A RUN THAT NEVER BEGAN IS NOT GRADED (#706, Ben's call): its grade
  waits on the errand its answer builds (`_grade_waits`, that errand's alone,
  kept across a restart, which drops it), and one never built or never
  validated is not made at the loop's pass: the `done`'s one History line says
  so (said "graded once everything queued has run" only as its run begins), the
  job held and its time running on, said again it is graded; a dead robot's
  too; the rule says so. ⚠ GATED ON A MIND, NOT MOVED INTO `rewards.json` (a
  prop is a target only where `world_targets(..., procedures=True)`, and every
  `task_producer` caller passes whether there is a mind). ⚠ `_claim_task` gates
  on `claim_budget_wh`, not `spendable_wh`.
- **Every OFFERED challenge has a hand-written solution that passes its own
  grader, and the mind never sees it** (issue #264; Evaluation.md §7): a
  feature whose solution cannot be written is a DEFECT, fixed before pay or
  prompt. `challenge/solutions.py` holds the hand jobs' references (each two
  procedures: the walk there, then the hands' check's own), flown by
  `scripts/solve.py --feature drawer|door|cube|chest|table`, and nothing under
  `mind/` may import them (`tests/test_solutions.py`). ⚠ The offers say where
  by the AREA's terms -- its building's address and its directions -- never the
  props' positions (#419's rule; the rover's said where they were set out).

## The hand jobs on the storeroom's counter (#559 stage 3; Challenges.md §11)

- **The humanoids' first jobs** (`tasks.HAND_JOBS`, `solutions.py`;
  `tests/test_hand_jobs.py`, `tests/test_humanoid_places.py`; SimNotes, "The
  humanoids' first jobs"; the counter is `home/CLAUDE.md`'s): `open_chest`,
  `open_drawer`, `open_door`, `place_cube`: procedure jobs (above), each its
  prop's target and its own row (paid, `shown: false`: shown where a world
  names it, `Menu.kinds`), graded by its check's evaluator. ⚠ Its `find`
  (`HumanoidPlaces.find_routine`, its world's places `world_places`;
  `humanoid/CLAUDE.md`, "Finding places") looks with the head's NAVIGATION
  camera, placed through its odometry's model of itself; a find stops at its
  tag's first sight, so its facing may be only where it was seen from: the
  references find the row's neighbour first (one tag seen from the lobby left a
  robot 28 deg off, and its arm's way home toppled it), then turn once off the
  handle's tag to each prop's `STANCE`, a little left of square (squared, the
  way home pushed the drawer back in). ⚠ THAT ONE LOOK MAY BE A MIRROR (at 20
  px a tag's picture fits two facings): past 0.25 rad of slant the walk looks
  again where it stands, twice at most, keeping what it read where a look
  reads nothing (`APPROACH`; SimNotes, "A tag read in the mirror"). ⚠ THE DRAWER'S WALK SQUARES ITS FEET
  AFTER ITS ONE `face` (`SQUARED`, #837: `face` closes on the pelvis, the feet
  3-12 deg right), three turns at most, ⚠ by job, never in `APPROACH` nor in
  the verb (every `face` squared cost the far shelf 10 of its 17 by camera).
  ⚠ A LOOK THAT MISSES IS TAKEN AGAIN THE WAY ITS OWN PLACE NEEDS, only after
  the miss and by job (#837; SimNotes, "A look that misses is taken again"):
  the walk to a table steps ahead (`TABLE_APPROACH`, four jobs' text), the
  pass's cup is lined up to again (`PASS_CUP_UNREAD`), the shop's candle steps
  back (`STOCK_UNREAD`, its text at 2,999 of the language's 3,000 characters),
  the squaring at either cart steps back (`STOCK_APPROACH`).
  OFFERED: the drawer, the door and the
  chest, 16 minutes each (3x the slowest pass, 313 s), each paying 90 (Ben's
  call); and the cube on the table's terms since #560 (9 minutes,
  `CUBE_MINUTES`, 3x its 180 s from the mall's station, its area remembered,
  Ben's call: 3x the tour's 159 s left a claim there about 300 s to write in;
  paying 51), its reference placing 28 of 32 draws over the tour, its bar 24 --
  (its tries read again: `evaluation/CLAUDE.md`). The others' bar is 6 of the 8
  draws `solve.py --from tour` flies first: on the waist's body, each draw its
  own noise (#560's seeds stage, one pod), 8, 5 and 8 of them, and 31, 28 and
  32 of 32 -- ⚠ THE DOOR UNDER ITS BAR AT ITS 8, Ben's call (the one
  realization every draw shared before, on the same pod: the door 7 of 8 and 30
  of 32, the chest 6 and 25; today's body on #560's stage (a) pods: 8, 8 and 7
  of 8; the reach planned where the robot stands, on #627's pod: 8, 8 and 8 and
  30, 29 and 32 of 32, where the tree before it flew 8, 7 and 8 and 30, 28 and
  32).
- **`stock_shelf_far` keeps its left foot off the stock cart's leg** (#837;
  `solutions.FAR_CANDLE_AHEAD`, `FAR_OFF_CART`; SimNotes): the candle is
  picked with its tag 0.36 m ahead of the feet, ⚠ under the 0.4 from which
  `near` takes a tag for a label, and carried a step back before the drive,
  which may begin with a turn on the spot.

## The table's kinds (#560; Challenges.md §12)

- **A table set is #560's first task, built into the served world and offered
  in the rotation** (`activity/dishware.py`, `challenge/table.py`,
  `home/restaurant.py`, `counter.table_set_out`, `hands_check.TABLE`,
  `practice.py --job table`; `tests/test_table_job.py`; Challenges.md §12;
  SimNotes, "Setting a table" and "The table set served"): a plate, a fork and
  a cup laid at a place card on the restaurant's dining table 0, the dishware
  beside the place (a walk carries a hand that holds at its side since #682,
  `humanoid/CLAUDE.md`; the lay walks with none). ⚠ The set-out stands at the
  SERVED table, a top on legs, table 0's south chair away (crouching to reach,
  a robot met a one-box table with its thighs at about 200 N). ⚠ A DROP IS A
  FREE PIECE'S FALL (`table.Watch`, and the cube's `place.Watch`, Ben's call):
  read at every step, the cube's line failed cubes held fast in a swinging
  carry. ⚠ Our procedure lays the place from ONE STANCE left of the start on
  the waist's body (SimNotes, "The table's reference on the waist" and "The lay
  from the tour"): 24 of 32 at set-outs 0-31 (the bar 24), one pod, the
  procedure the served lay is. ⚠ ITS LEFT GRIP CARRIES ONLY TAKEN HALF A TURN
  ROUND (#560 (c2)): the reference asks it the other way round, tilted 60 deg;
  each reach is aimed at its grip (#627), a carry by `pull`. Tags 90-93; 76-89
  are left for the store's. ⚠ EVERY OFFERED KIND'S ROWS AND OFFER SAY EACH SIDE
  AS THE ROBOT'S OWN AS IT FACES THE CARD ("to your left") -- the grader's left
  is the diner's -- AND ITS DIRECTIONS SAY WHERE AN OFFER SETS ITS PIECES OUT,
  EACH KIND ITS OWN (#723; `places.json`'s `byKind`): on the table near the
  card, none where it goes (`set_table`'s, the area's own), on the pass's
  counter, or in the kitchen on its shelf's third board -- two tests read the
  side off `table.place_frame` and each kind's words against its own set-out,
  32 draws each. The dishware put away between jobs is `activity/CLAUDE.md`'s.
  ⚠ `set_table` IS ONE MORE KIND IN THE ROTATION (`cadence.json`'s
  `home_humanoid`) since its reference (`solutions.TABLE`) laid 24 of 32 over
  the tour, its bar written first (a fall fails its try; 12 on the tree before
  it; SimNotes, "The lay from the tour"): ⚠ the lay holds in a patch of stances
  a couple of cm wide (nearer than 1 cm of the check's start the cup's reach
  stands up, further than 2 cm it bows the plate's tag out of view; under 14 cm
  left of the card's line the fork's posture flips), and a step walks in whole
  strides, so the walk steps out what it leaves across the card's line off two
  looks, squares itself by its own reckoning past 1.5 deg, and the lay carries
  what it read through its step's own turn; ⚠ its walk squares its feet after
  its `face`, as the drawer's does (`_squared`), the pass's, the shelf's and
  the clear's walks off the same `TABLE_APPROACH` never; ⚠ the cup's reach is
  aimed inside the band its shallow posture holds, a pull carrying it the last
  of the way, and its hand comes down on the cup by a `move_hand`, never by a
  pull that gives across its way (SimNotes, "The table's cup, met by a jaw"); ⚠
  the left arm lifts 9 cm before its way home (at 6 a hand nearer the table
  struck its edge going home). On draws nothing was tuned on, 46 of 64 (the 24
  and the 46 are the tree before #799). ⚠ A left reach that took more than 3.1
  s is taken back and asked again from home before its jaws shut (#799;
  SimNotes, "A fork's reach planned deep": at a knife edge the fork's reach
  planned a square deep bow, and its carry from that crouch swung into a deep
  bow turned the other way, onto the table's top; on one pod the table's 192
  flights a tree laid 175 for 164 and fell 0 for 1, the bar's 32 draws over the
  tour 28 for 27); ⚠ the source sits at 2,988 of the language's 3,000
  characters, the served lay at 2,993. 14 minutes, 79 points (90 for 16 minutes
  pro rata, Ben's call), 9.82 Wh from the dearest station (`energy.json`). ⚠
  ITS PLACE LAID FROM THE PASS IS A KIND OF ITS OWN, OFFERED on Ben's word of
  11-30 once its bar was met on the release tree (A3 read it under its tour
  half, 22 of 32; B8's three levers met it, below; Challenges.md §12)
  (`set_table_pass`, #682's stage C; `counter.pass_set_out`, the kind choosing
  the set-out, `restaurant.SET_OUTS`; `solutions.PASS` over
  `solutions.LIBRARY`; `solve.py --feature pass`; Challenges.md §12; SimNotes,
  "The place laid from the pass"): ⚠ its pieces lie near the pass's dining edge
  -- a carried piece hangs under the pass's 0.90 m top, 0.32-0.35 m ahead, so a
  walk's hand-over clears the counter only 0.37 m off it -- and ⚠ its reference
  grips the plate's wall 1 cm lower than the table check (there the pads' tips
  catch 0.7-0.9 cm of the wall, and carried it fell in 37 of 42 legs) and ⚠
  grips the cup AT ITS MIDDLE (aimed 2.5 cm short, as the table check's 3, the
  cup's side met each pad only at the fingertip's corner and carried, it crept
  out of the jaws in 20 of 32 flights a walker; at the middle none of 64), ⚠
  brought down to it by `move_hand` (by `pull` it drifted onto the lid's rim),
  ⚠ takes the plate from 0.50 m and brings it back by `move_hand`, never `pull`
  (that far, a pull bowed over the counter and fell), ⚠ in two moves, the last
  to no nearer the body's middle than 0.25 m (in one, a grip near the middle
  took the waist turned 30-60 deg and fell, 3 of 64 legs), ⚠ eases it before
  its let-go (let go tilted, it dropped), ⚠ brings the fork back in ONE pull,
  to 0.33 m (one of 0.24 m or more bowed 31 deg, stood up out of it and fell, 6
  of 21; on to 0.21 in a second, the gripped fork's pull took a posture about
  once in 300 legs, its feet moved and the hand-over fell), ⚠ steps the card
  ahead before the plate's put-down where its hand would go nearer the body's
  middle than 5 cm (under 4.5 cm it found no posture or bowed 0.95 rad, the
  waist turned, and dropped the plate or fell, 7 of 21), ⚠ steps sideways
  before the cup's put-down where its hand would go further right of the middle
  than 20 cm, and before the fork's where further left than 17 cm, held to that
  line again after its step as the shelf's is (there the reach took no waist
  turn, its pull down crouched and the feet swivelled 3-7 deg under it: 25 of
  44 cups within 2.5 cm, 75 of 75 nearer; aimed 17-18 cm left, the fork's pull
  down ended out of reach above the table 4 times in 40 and the fork was let go
  up to 8 cm over it), ⚠ looks at the card again once the cup is set down and
  still held, and where the cup's place lies 1 cm or more from where its hand
  was sent slides it there on the table, 5 mm up from where its press left the
  hand, never lifted or pressed again, and lets go where that move ends (the
  reach and the pull down turned the stance under it, 0.6 cm a degree;
  `PASS_CUP_SLIDE`, the loop of 11-30's B8: lifted 1.5 cm, the move swung out
  of reach about 7 cm and the second press drifted the cup 1-2.7 cm; ⚠ never
  taken back by the shelf's undo, whose `go` dragged a cup the jaws no longer
  held across the table at 0.56 m/s), ⚠ turns the plate's trip left 0.10 rad
  after its walk to the pass (the walk's `face` stops a median 5.6 deg short of
  square, and from a stance turned right 8 deg or more the hand-over swung the
  plate into the pass's top, a drop), ⚠ turns the walk's last step in by
  `face`'s target less the way its feet face (`stance.heading`; never by
  `step.turn`, right for the feet and the wrong amount: `face` closes on the
  pelvis, the feet 3-12 deg right of it, and the fork's tag then left the
  picture: 12 of 20 by camera, 18 so turned), and takes it again, read afresh,
  three times at most, where it failed and its tries' `step.dx` come to under
  5 cm in all (walked further, never; SimNotes, "A step's look after `face`"),
  ⚠ tries the
  cup's pick again where its
  descent is held back on the lid (every such pick was lost) and ⚠ reads the
  plate again once laid, its hand home -- its own tag against the card's -- and
  takes it again where it reads further than `PASS_CHECK` (2 cm) from its spot
  (`fix`: at its wall's middle, where at the pick's 6.6 cm the closing jaws
  shoved it 2.6 cm; lifted 1.5 cm, moved by `move_hand`, set down), ⚠ never the
  cup or the fork (re-taken at the table, the cup's descent ran out of reach or
  its lift swung it, 2 of 4 pushed out of the line, and the fork's reach or
  descent ran out of reach or its swing was refused, 3 of 4 never moved; the
  loop of 11-30's B8): `test_solutions`. ⚠ ITS BAR (24 of 32 over the tour, a
  fall failing the try) IS MET ON THE RELEASE TREE (the loop of 11-30's B8): 27
  of 32 on the bar's draws and 25 of 32 on 32 draws sealed by 90a6453e (its
  three levers above on `loop-staging` 84dfebdd), no fall, one pod, where on
  the release tree the reference without them read 22 and 28 (A3) and with the
  first two 22 and 25 (SimNotes, "The place laid from the pass", has every
  round): 26 minutes, 146 points, 20.593 Wh from the dearest station, offered.
  ⚠ ITS PLACE LAID FROM THE KITCHEN'S SHELF IS A KIND OF ITS OWN TOO, OFFERED
  (`set_table_shelf`, #682's stage C, the full task; `counter.shelf_set_out`,
  the pass's row on the shelf's third board, top 0.96 m; `solve.py --feature
  kitchen`, `--from shelf`; Challenges.md §12; SimNotes, "The place laid from
  the kitchen's shelf", has every number), no tag added. Its reference
  (`solutions.SHELF`) is the pass's three runs, each piece fetched from the
  shelf and laid as the pass lays it -- its plate read again once laid and its
  cup's re-set slid on the table included since its round 12 -- but a check
  that it is still held (`test_solutions`): ⚠ the board above is at the
  standing head's height (1.34 m), ⚠ `spot` reads a piece there only from close
  in (the walk stands 2.2 m behind the pass's tags), ⚠ the left pre-pose rolls
  out to 1.2 before its elbow bends to 1.9 (the pass's puts the gripper on the
  board's edge), ⚠ the cup is read before its pre-pose and its retries come out
  from under the board above, ⚠ each thin piece is brought back from over the
  board and lowered to 0.92 m before the walk (the hand-over's side way rises
  up to 0.39 m; ⚠ the fork's head, 0.125 m ahead of its grip, can still stand
  over the board's edge, and a lowering asking 20 N then turns it in the jaws:
  40 of 658 dev trips, the fork's largest failure -- ⚠ SO IT ASKS 3 N WHERE THE
  GRIP READS UNDER `SHELF_FORK_EDGE` (0.425 m) AS ITS MOVE BACK BEGINS, the tip
  then within 1 cm of the edge, AND ONLY THERE: asked of every stow, 3 N flew
  almost every fork trip afresh; SimNotes, "Rounds 6-8" and "Round 9"), ⚠ the
  fork's hand stays at least 0.25 m left of the middle (nearer, its pulls bowed
  the head onto the board), ⚠ the fork's look after its left pre-pose that
  misses (the fork past 32 deg left, the pre-pose having turned the robot right
  about 3 deg) turns `SHELF_LOOK_TURN` toward it, takes the pre-pose again and
  looks again (aimed at the look from before the turn, the grip landed 1.8 cm
  along the fork and 2.6 across, and 11 of 18 such forks were lost; nothing the
  robot reads says the pre-pose's turn), and `near`'s three missed looks turn
  `SHELF_NEAR_TURN` toward it and look again, ⚠ the shelf's own `near`
  (`SHELF_NEAR`) turns before its third look by what the feet are off the
  heading `face` was given, never a step ahead (that moved the piece further
  out of the picture), and squares feet a stopped last step left over 0.2 rad
  off the heading it stood at for the look that read (to `face`'s own, it turned
  the piece back out; #837), ⚠ the fork's put-down steps
  sideways first where its aim reads further left than `SHELF_FORK_PUT` (0.17
  m, the pass's too since the loop of 11-30: aimed 0.17-0.18 m and unstepped,
  18 of 83 failed, its pull down out of reach or the stance turning under it),
  and is held to that line again after its step, with one more (a step goes
  about half its way: `SHELF_FORK_STEP`), ⚠ goes 0.18 m short of the card where
  the last look at the fork, the hand over it, read it flat and was followed,
  else 0.20 (`SHELF_FORK_LOOK`; ⚠ a look with 1 cm to go or less is not
  followed: a `move_hand` that short ends half done; ⚠ THE PASS'S RUN TAKES NO
  SUCH LOOK and goes 0.20 always: there the look moved the hand onto the fork,
  often past it, and 12 of the 207 forks it read lay past the grade's 2.5 cm,
  none of the 84 it missed; the shelf's keeps it, for its run already aims by
  whether the hand followed it, and lost jobs flown without it; #837, SimNotes,
  "The fork's aim follows its last look"), and ⚠ a put-down waits on its hand
  reading held (from the hanging arm the reach fell). ⚠ ITS BAR (the pass's) IS
  MET, BOTH HALVES: 24 of 32 over the tour and 27 of 32 on 32 draws sealed by
  bd98064e, no fall -- the bar's 24 round 10's own flights replayed, the sealed
  27 round 10's too on a kind pool, its own gain +8 -0 over 256 fresh draws
  (SimNotes has each round); ⚠ ON THE RELEASE TREE, WITH THE PASS'S TWO LEVERS,
  IT MEETS ITS BAR AGAIN: 25 and 25 of 32 sealed by 11240b13, no fall
  (SimNotes, "Round 12"; its slowest pass 603 s, past three times its minutes'
  580 s: Ben's call), ⚠ that count flown on the fork's old aim, always 0.20 m
  (`SHELF_FORK_LOOK`'s owes its own on fresh draws): 29 minutes, 163 points,
  25.164 Wh from the dearest station, offered (Ben's word of 11-30) -- the
  dearest job, which sizes the tests' pack (`humanoid.world.DEMO_WH`, 50 Wh); the plate's wall is #771 -- ⚠
  on the served plate the reference cannot steer the pinch that lets a heavy
  plate go (SimNotes, "Round 12"). ⚠ The dev draws 4000-4063 flatter it (it was
  chosen on them; on fresh draws it laid 65 of 128 on the served plate): read a
  lever that flies the fork's trip afresh on fresh draws.

## The checkout (#764; Challenges.md §15)

- **A checkout at the store, offered in the served house** (#764's stage 1;
  `home/checkout.py`, `activity/scanner.py`, `challenge/checkout.py`,
  `counter.checkout_set_out`, `solutions.CHECKOUT`; `tests/test_checkout.py`;
  Challenges.md §15; SimNotes, "A checkout at the store"): the candle and the
  frame, the checkout's own bodies (`stock.CHECKOUT_BODIES`), each read at
  the scanner and set on the mat; the job `check_out`, its check `checkout`
  (`tasks.HAND_JOBS`). ⚠ SERVED since its offering (`checkout.SERVED`, Ben's
  word of 12-13): its scanner, tags (87-89, 200), mat and products moved the
  fingerprint. ⚠ Its products wear tags of their own, 201 and 202
  (`tags.ITEM_TAG_IDS`), never the shelf stock's 76 and 77: a look beside a
  stocking job's set-out tells the two jobs' things apart. ⚠ THE SCANNER
  READS AS ITS PART READS, never the robot's word: a code's every point in the
  DS9308's field and reach and seen by one `mj_ray` from the window, the same
  SYMBOL (a product, its copies one) again only after 0.5 s out of view. ⚠
  `register.lines` is in a world's facts and its prompt only where it has a
  checkout (`world_config`'s `register`), the served house's since its
  offering: its words are a draft for Ben. ⚠ It counts from the job's take,
  off the board's `claimed_t` (`HubLifecycle.sale_since`), the grade's own
  count: never a stamp kept beside the scanner's log. ⚠ Every `mj_setConst` counts its
  products' hold too (`dishware.set_const`). ⚠ A LOOK NO TEST READS ENDS THE
  PROGRAM WHERE IT READS NOTHING, so the reference's `near` takes its last one
  again a step back, and a pick's first look is that look (`near(t,j=3)`):
  never a bare `spot` in its place. Its eight sources fill the library, and
  `item` stands at 2,989 of the language's 3,000 characters. ⚠ THE FRAME
  CLOSED ON PAST ITS PANEL'S DIAGONAL (14.9 deg askew) IS TURNED OUT OF THE
  HAND by the squeeze: its pick is never asked more than `FRAME_ASKEW` to the
  right of the frame's own turn, whatever else turns it right. To the left of
  it the wrist's end rules (`TURN_FROM`), and nothing bounds it.
