# Measurement (`src/pluggybot/evaluation/`; docs/Evaluation.md is the record and the rules)

The rules for the six qualities, the attempt kit, practice's protocols, the
capability check and the opener (#807; the root `CLAUDE.md` says how this file
loads, and holds the arms and how the observatory is read).

## The qualities and the attempt kit

- **The six qualities are SHAPES over ROWS** (issue #155, the sixth #265;
  Evaluation.md §3; `evaluation/qualities.py`, `scripts/qualities.py
  --observe`): one pure function per metric over the observatory's own columns,
  one adapter per source (`from_observe`; and `from_attempts`, a demo's record,
  feeding the per-task record alone, #493); a later source ADDS rows to a
  shape, never a second version of it. Four rules, each pinned in
  `tests/test_qualities.py`: nothing that must stay apart is summed; no mean;
  **absent is `None`, never 0**; never pooled across a build identity. ⚠ A
  reading of the observatory is NOT a result; it reports into the issue it
  informs. ⚠ `serves` IS NOT ON THE WIRE: the KEY is the test, and quality
  five's ratio off the observatory is `None`. ⚠ A test reads §3's shape table
  against `SHAPES` both ways: a row with no function fails. Nothing in
  `economy/` imports `evaluation` (`economy/CLAUDE.md`). ⚠ **The sixth quality
  is NOT time alive** — five shapes read together (Evaluation.md §3's table),
  `idling` BESIDE deaths in `QUALITIES` because high idling with low deaths is
  the failure mode; hearts bought for oneself come off the `HEART_BOUGHT` /
  `HEART_REFUSED` narration, a two-repo contract pinned in
  `tests/test_hearts.py`. The prompt does not change for it (`mind/CLAUDE.md`).
- **A demo's attempt is one try from a FRESH set-out, graded by the world**
  (#493 stage 1; `evaluation/attempts.py`, the kit; `challenge/lid.py`;
  Evaluation.md §4, Challenges.md §9): a task is data (`Task`: chest, body,
  mount, grader), every attempt builds its set-out anew and a reset is the
  world's help, counted on the row; the call is where the skill ended or its
  budget did; one verdict through `scoring.evaluate`, a row of the record an
  attempt, the skill's own word beside it and never read; an attempt that
  raises or whose world MuJoCo reset (`Unstable`) has no verdict, its task kept
  and unflown from there. ⚠ A SKILL IS HANDED THE BODY, never the world (the
  chest's truth is the harness's). ⚠ THE DEMOS' ROWS ARE `shown: false` and pay
  0 (`TaskReward.shown`: the lid's, and #525's drawer, door and place): a mind
  with a library sees every other challenge row, and these would change the
  deployed prompt. ⚠ A FALL FAILS THE TRY (Ben, 2026-10-25, #544; it was lost
  time from 10-17, and learned skills fell to open a door): every grader's
  criterion, a fall the body's own watch counted (`Body.falls`; the humanoid's
  is its trunk 35 deg off the posture its legs hold and off upright both, so a
  bow is none, #520, #724) from the attempt's start to the hold's end, said
  FIRST in the verdict (`lid.judged`) and stated in the job the robot is told
  (`practice.JOBS`). The job is the lid inside the TASK's time limit, the
  budget (`attempts.LIMIT_S`, the grader's `limitS`: 3x the humanoid
  reference's slowest pass at 0f98e24, 68 s); its tilt is recorded, the body's
  to say -- the grader names no part. It imports nothing of the chest's:
  everything loads `scoring`. ⚠ Held-out chests start at `HELD_OUT_FROM`
  (1,000,000), drawn by the frozen commit's first seven hex digits (`seed_of`;
  a pod's `COMMIT` file, a dirty tree refused), and a reading says what it
  flatters (`FLATTERS`) and that it is weaker than a sealed pool.

## Practice's protocols (`practice.py`; the mind's side is `mind/CLAUDE.md`'s)

- **Practice** (#493; `scripts/practice.py`): the library admits a procedure
  only on a sealed passing verdict (`Library.admit`,
  `attempts.attempt(sealed=)`). Two protocols (Evaluation.md §4): FRESH, a
  fresh robot a chest; KEPT (`--acquire`, Ben), one robot practicing the public
  chests in turn carrying only what passed (`evaluation.practice.keep`, never a
  conversation: ⚠ under each name the procedure that passed the MOST chests,
  sources compared as programs, never the newest pass alone, #535), then a
  frozen copy a held-out chest, ⚠ stopped once the bar is out of reach
  (`out_of_reach`); `--notes` carries the robot's own notes and a draft too
  (`Practice.carry`, pass or fail). Practice chests may take more tries than
  held-out ones (`--practice-attempts`; Ben, 2026-10-19: within a chest the
  whole conversation is the lesson).
- ⚠ THE DOOR IS PRACTICED WITH NO NEW HELP (#535; `practice.py --job door`):
  its own job text and time limit (`practice.JOBS`, `attempts.JOB_LIMIT_S`) and
  the practice's texts naming its cupboard (`Practice.thing`), nothing else --
  a test pins the lid's texts byte for byte.

## The capability check (`hands_check.py`; Hands.md)

- ⚠ THE CAPABILITY CHECK (`evaluation/hands_check.py`,
  `scripts/hands_check.py`, `tests/test_hands_check.py`): our procedure for the
  lid, a drawer, a door's lever and a cube placed (`challenge/drawer.py`,
  `door.py`, `place.py`, `shown: false`, paying 0), 8 set-outs each
  (`evaluation/counter.py`), the bar 6 written first; ⚠ a set-out draws off a
  stream of its own, never its prop's hidden draw's (`_drawn`: off one seed,
  the furthest cube was always the heaviest); ⚠ EACH SET-OUT FLIES NOISE OF ITS
  OWN (#560, Ben's answer of 11-06; Evaluation.md §5; `tests/test_noise.py`): a
  body's every stream is seeded off one key (`senses.Noise`), and the kit keys
  a set-out by its job and number (`attempts.noise_of`), a held-out one's
  sealed with its number, a row saying which (`run.noise`) -- seeded by the
  robot's name, every set-out replayed one realization and the cube's 22 of 32
  ran 16-22 over four; `--noise KEY` flies a draw again (`robot` the robot's
  own), refused with `--held-out`; ⚠ a procedure there is a solution, and
  nothing under `mind/` may reach one (a test).
- ⚠ THE TABLE'S, THE SHELF'S AND THE DRAWER'S CHECKS BEGIN WITH THEIR JOB'S
  OWN WALK IN AND RUN THE JOB'S OWN PROGRAM (#837, `hands_check.WALKS_IN`, `walk_in`, `skill`;
  SimNotes, "The checks walk in"), on either robot, over the served map, inside
  the task's time limit, the drawer's its own (`hands_check.CHECK_LIMIT_S`):
  set down beside its work, a robot with no LIDAR has seen
  none of the floor there and its first sidestep is refused. ⚠ Never the walk
  with the check's own table lay (a fixed 15 cm aside: 13 of 32 lost the fork).
  ⚠ The drawer's for its stance: square to the counter, as its job never
  stands, it lost every cabinet turned left. The `find` is left out, the tag's
  place the layout's (the drawer's over its set-outs' middle, never over the
  cabinet drawn). A row says
  `run.walkIn`, the walk's verbs in `walkIn`; the practice, the scenes and the
  other three begin at their work (`attempts.set_out`'s `start` None).
- ⚠ OUR DOOR'S AND LID'S REFERENCES, A REACH FAILED (THE LID'S: STOPPED SHORT,
  ITS HAND OUT), TRY THE GRIP TURNED TOWARD THE MIDDLE BEFORE THEY TILT
  (`hands_check.DOOR`, `LID`; SimNotes, "The door's reach the stop sends
  back"): tilted at once, the door's twelve turned-crouch set-outs bowed the
  robot onto the counter.
- ⚠ THE STAND (waist16) HOLDS ITS STANCE THROUGH A STEP, AND A PROCEDURE STEPS
  WHERE IT MEANS TO STAND (SimNotes, "The cube and the robot's noise"): stand4
  turned it 2.5 deg clockwise over one, which had carried the cube to where our
  procedure's left hand could carry it to its mat; waist16 turns it 0.4 and the
  cube's procedure steps aside too (`hands_check.PLACE`), 19.0 of 32 over three
  paired seeds where today's body, stepped in alone, placed 18.3 (each set-out
  its own noise, 15).
- ⚠ THE CUBE'S TRIES READ AGAIN (`hands_check.PLACE`; SimNotes, "The cube from
  the tour"): a try that failed moved the feet 3-7 cm and the next aimed at the
  first read, and a lift that lost the cube is a try that failed.
- ⚠ THE LID'S GRIP IS AIMED 2 CM SHORT OF THE KNOB'S MIDDLE, BACK LEVEL ALONG
  ITS FACING (`hands_check.LID`; a test pins it at every tilt it tries;
  SimNotes, "The chest's grip"): the pads reach 4 cm past the grip and the
  rising lid's front edge swings up under them -- at the middle, where the
  grips landed 0.9 cm deeper, they met it at 43 deg and this body's lift ran
  out of reach. Back along the tag's normal it climbs the tilted knob, and 2.5
  cm short a knob read true sticks out past the tips.

## The opener (`opener.py`, `counter.py`)

- The demo's world is `evaluation/counter.py`: #466's chest on a counter,
  seeded (`set_out(k)`), never served.
- **The humanoid opens the chest at a counter** (#493 stages 2-3;
  `evaluation/opener.py`, `evaluation/counter.py`; SimNotes, "The humanoid
  opens the chest"; `tests/test_hands.py`): the counter is 0.72 m (Ben). The
  reference is #466's probe's plan, on the hands -- the knob off its tag, the
  box off the D435 at 848 x 480 (`Body.depth_cloud`), the lid's arc carried
  as ONE path (`Body.hand_follows`, `move_hand_routine(path=, turns=)`), the
  knob gripped in the posture that follows it (`reach_routine(path=)`). ⚠ THE
  DROP HANDLE'S ARM LIES ON THE LID'S FRONT EDGE 57 DEG UP: past
  `opener.FREE_RAD` (50 deg) the hand turns as the lid does. ⚠ The live robot
  leans back as it lifts: a path's points further from the shoulder are
  reached `LIVE_MARGIN_M` (2 cm) ahead, on the robot as it stands (its
  measured arm) or a statue standing as it reads itself (#627); a carry keeps
  the turn it was ASKED. ⚠ ONE POSTURE A PATH: switching partway jerked lids
  to 81 deg and dropped them at 2.3 rad/s. It opened 23 of 32 at 0f98e24,
  whose slowest pass (22.5 s) set the humanoid task's limit at three times it
  (`attempts.LIMIT_S`); on the waist's body, each chest its own noise, 19
  (the one realization every chest shared before, 21), 20 once the reach
  planned where the robot stands (#627's pod, where the tree before it opened
  19), and 22 gripping short. ⚠ IT GRIPS `SHORT_M` (2 CM) SHORT OF THE KNOB'S
  MIDDLE, back level along the box's facing, as the lid check does: at the
  middle, where the reach gets to since #627, 13 of its 40 grips did not hold
  (1 of 29 before, its hand arriving 2 cm short). The humanoid looks lower by
  bowing (`Body.gaze_routine`).
