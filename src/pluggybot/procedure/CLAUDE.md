# Procedures and the hands' verbs (`src/pluggybot/procedure/`)

The rules for the language, the library, the verbs and composed programs, and
for `lifecycle.py`'s History lines about a run (#807; the root `CLAUDE.md` says
how this file loads). The body under the verbs is `humanoid/CLAUDE.md`'s; a
quoted heading is SimNotes' unless another doc is named.

## The language (`lang.py`, `axes.py`, `library.py`; Overseer.md §2b)

- **Python-SHAPED, parsed with `ast` and interpreted as a routine, NEVER
  executed** (#166; a test asserts no `exec`/`eval`/`compile`). The grammar is
  closed (the verbs as statements, `read("sensor")`, locals, arithmetic, `if`,
  `for ... in range(N)` and `while` capped at `MAX_ITER`); anything else is
  refused with its line, every reason at once, before a step runs.
- ⚠ A refusal inside a call names the call once, as History names a failed step
  (`line 3, wait: …`, #463): `check_step`'s reasons never name it, their
  callers do.
- ⚠ A verb may be an `if`'s test only where the world's facts say so
  (`WorldFacts.verb_tests`: `if not move_hand(...)`, its failing read, never
  the procedure's end; everywhere else a failed verb still ends it), and
  `sin`/`cos`/`atan2`/`sqrt` likewise (`WorldFacts.math`): the served
  humanoids' facts turn both on (`served_hand_facts`), and their rule says so.
  A verb test and the maths are in every hands world (`hand_facts`).
- ⚠ A fall ends the run, a test or not, and a death ends it at once (#671;
  `steps.run_verb`, its `_until_down_routine` closing the verb the step
  `Body.falls` counts or `dead` is set, a dead robot beginning none;
  `lang.LIMITS`): a fall is the step the run stopped at, in the verb's own
  words (`FELL` where it has none), no test read false for it, and the
  language's text says so; a death is `stopped: died`, "my death ended it at
  line N", the verb's hand halted (`Body.stop_hand`), and a death in the
  interrupt's ask between two verbs (it steps the world) is read before the
  next.
- ⚠ The motor level is `move(axis, target)` and `read(sensor)` over registries
  (`axes.AXES`, `axes.SENSORS`): a new tool or body adds its entries there and
  the language does not change. Budgets (`budget(steps=, seconds=)`, steps the
  verbs a run calls) are capped by code (`MAX_STEPS` 200, `MAX_BUDGET_S` 1800)
  and checked at every verb; a computed argument by the same `check_arg`.
- ⚠ The text says its numbers off their constants: the caps, 60 verbs and 600 s
  without a budget, a name's rule (`lang.name_rule`, `MAX_NAME_CHARS`),
  `step`'s bounds off its own arguments (`steps.step_bounds`, #794); a tag is
  named by its number in each verb that takes one (#640: unsaid, 11 of 11 first
  answers were refused; a test moves the constants); a refused name says its
  own reason, once, never "reserved" for one that is not.
- ⚠ A source is `MAX_SOURCE_CHARS` (3,000, #560), said in the text, and one
  over it that parses is refused with every reason (the cap's alone hid six
  other faults). A served answer's source is cut and judged in `mind/`
  (`mind/CLAUDE.md`), so a refused define's `reasons` may name a line past the
  `source` its event carries.
- ⚠ A define's refusal says at most `library.MAX_FAULTS_SAID` (20) of its
  source's faults and counts the rest (`(+N more)`: judged whole, one fault a
  line said 5,401, 1.26 MB on the status line and the wire), and the library
  refuses one past `MAX_PARSE_CHARS` unread, as `lang` does.
- ⚠ A run is `MAX_STATEMENTS` (100,000, ~0.1 s: four nested loops in one def
  could run 10^8 on the physics thread).
- ⚠ Defs call defs where the facts give calls (`WorldFacts.calls`, #560: every
  hands world, the served pair's too; `tests/test_calls.py`): a source holds
  one def or more, the FIRST runs (no argument without a default), and a def
  calls another (its own source's, else the library's) as a statement or an
  `if`'s test, its arguments numbers or names typed by their use (names join
  with `+`, the one thing a name does), a name a call passes checked against
  the world through the calls it came by (`lang._named`); one budget, the first
  def's; `MAX_CALL_DEPTH` 4, never round to itself; no returned value, and a
  callee's locals ride the readout as `callee.name`.
- **The library** (`MAX_PROCEDURES` 8; `define {name, source}` / `undefine`)
  survives a restart and is recompiled against today's world; a replacement is
  ONE answer (`_define` removes before it adds). ⚠ A refused define says every
  reason at once, the library's and its source's (`Library.refusal`, `define`'s
  and `check`'s one door: told its room alone, a robot made room and was
  refused again for its source, 8 of 21 "library is full" refusals on 11-14),
  in History on two lines where both stand (`_remember_refusal`: on one, its
  cap cut the faults). ⚠ Every entry is recompiled against the others, callees
  first, after every change (`Library._relink`): a caller whose callee went is
  kept and marked, and History says it (`callers_moved`); one whose first def
  needs arguments is callable, never `runnable`.
- ⚠ `drive_to(x, y, patience=)` (#381): 60 s unsaid, `MAX_PATIENCE_S` 600,
  never past the run's own budget (`run_verb(until=)`); an argument with a
  `default` may be left out; its text says the walk's keep-off off
  `WALK_KEEP_M` (the humanoid's `INFLATION_CELLS`) and where a walk sent to a
  wall or a counter's edge ends, `steps.WALK_ENDS_M`, ⚠ flown, never derived:
  the keep-off moved, fly it again (#700; "Where a walk ends by a wall").

## What a run leaves (`lifecycle.py`'s lines about it)

- ⚠ A procedure's locals are its readout (#227: `lang.run_procedure_routine`
  returns them, the `procedure` event carries them, and History says them
  beside the run's line, on the next, or on both, `_readout`). ⚠ Every name
  said or counted, `(+N more)`, the two lines' width the only limit (a silent
  cap at twelve hid names from 97 runs of 167, #658).
- ⚠ Every run leaves one History line (`lifecycle.procedure_outcome`), its
  tests that read false counted and each line's first reason said inside
  History's cap (`tests_read_false`, #629: said to the log alone, 80 measures
  that read false came out "(2 steps)", and the robot built theories on it),
  and what each stop condition read (`stops_said`, #631); its `program` verdict
  is the run's own end (`ok`), never its count.
- ⚠ A reason with a shorter form (a step's `brief`, the start of its reason: a
  `spot` that saw nothing names its picture's sides, its `brief` the top
  alone, #728) is said in full only where that moves nothing else in the run's
  lines, each in the run's order, else in its shorter form (none in full, the
  lines byte for byte as before), the layout reading lengths alone (a test; in
  full, the sides crowded out the `spot`'s own reason in 24 of 74 runs, its
  Observatory period).
- ⚠ The site's Procedures section is built off the `procedure` event
  (`library`, `failedLine`; `failedAt` counts verb calls, not lines;
  `completed` every call made but one that ended the run, a test that read
  false among them, and `testsFalse` beside it, #629: it reads a failed call as
  `total > completed`).

## The hands' verbs (`steps.py`; docs/Hands.md)

- **The hands' vocabulary is ONE, designed from how hands move** (#525;
  `HANDS_VERBS`, `hand_facts`; `tests/test_force_move.py`): `spot`, `measure`,
  `reach`, `via`, `move_hand`, `pull`, `close_hand`, `open_hand`, `withdraw`,
  `step`, as stated priors. Two kinds of hand move: POSITION (`reach`;
  `move_hand`, through its `via` points as ONE motion from one posture;
  `withdraw`) and FORCE (`pull`), whose loop closes on what the hand FEELS
  inside the verb: admittance along its way, `speed * clip(2 (force - ahead) /
  force, -1, 1)`, doubled backing off, `ahead` the reading 0.1 s on at its rise
  (#547); the hand giving across its way (`give` 1) or holding its line and
  turn (`give` 0: hybrid). `close_hand(force)` takes the Dex1-1's 5-120 N. A
  hands world calls exactly the verbs its facts name (`language`), a world that
  names none `VERBS`. The mechanism under them is `humanoid/CLAUDE.md`'s.
- ⚠ No verb knows the chest (Ben's call 2; a test reads every doc and default).
- ⚠ No sensor reads a humanoid joint off `qpos` (`axes.HAND_SENSORS`,
  `PULL_SENSORS`, `STEP_SENSORS`, `STANCE_SENSORS`, `BODY_AXES["humanoid"]`);
  `stance.heading` (`FEET_SENSORS`, #837) is the BELIEVED stance's: `face`
  closes on the pelvis, the feet up to 12 deg off it, and a step's turn is
  counted from the feet.
- ⚠ Feedback is the body's and the language's, never the chest's: every hand
  verb says what the hand FELT (`steps._felt_routine`: its grip's place, force
  and hold off `Body` members, driven as `yield from` would), a dotted sensor
  is refused naming its `read`, and a reach out of reach says whether the other
  hand could (`Body.hand_reaches`, its own plan, nothing moved).
- ⚠ `pull` asks at most 20 N, what the standing body holds (`PULL_MOST_N`; Ben,
  2026-10-25, #544; "Holding the pull verb's 60 N at a hand";
  `humanoid_spike.py --pulls`), and its text says pushing away holds around two
  thirds of it. Retrained against 60 N, no policy held it on what the robot
  reads (its arm's currents are ~20 N off); a wrist force sensor is the part to
  add for more (Parts.md).
- ⚠ A carried hand may turn: `move_hand` takes `fx..jz` as `reach` does (the
  hand turning with a lid had no verb). ⚠ AND A PROCEDURE'S CARRY ASKED A TURN
  ARRIVES ONLY ONCE TURNED (#767; `Reach._held`, `reach.ARRIVE_ROT`; SimNotes,
  "A turned carry arrives once turned"): its command there once its place AND
  its turn are -- the held-back clock starts then -- and the hand within the
  solve's own 0.1 rad (`arms.REACH_ROT_TOL`) of that turn beyond the turn its
  solve misses it by and the hand's own off its kept turn as the carry began,
  else "held back", its report saying which (`heldBy`) and its words how far off
  (`steps.MOVE_TURN_SHORT`). ⚠ No tighter: a held plate sat 0.03-0.04 rad off
  its turn at rest. ⚠ Never against the goal's turn alone: a carry goes on to
  `HOLD_ROT_TOL` off, and a restated turn under a load sags. ⚠ ITS LIMITS: a
  turn under that allowance (about 6 deg, more with a sag or a solve's miss) can
  read "arrived" unturned, and so can a retry of a turn just held back (its
  offset carried in as sag). The loop's own carries and every carry that keeps
  its turn are as they were, bit for bit. ⚠ A hand's path is one motion (`via`
  then `move_hand`): separate moves each took a posture of their own.
- ⚠ A `move_hand` whose stop condition is its own grip (`until="right.held",
  below=...`) ends as that condition's stop, ok (`steps._on_its_grip`): the
  let-go rule (`humanoid/CLAUDE.md`) reads the grip inside the physics step and
  the condition between steps, so it always came first.
- ⚠ Your body says the fingertips reach 4 cm past the grip (#711;
  `model.fingers_past_grip`, a test reads the model's pads), and a reach that
  STOPPED SHORT says how far from its goal its grip was as it stopped, along
  and across its fingers (`steps._short_of`). ⚠ One that holds says nothing of
  it ("Stepping toward the work": its routine ends with the hand still coming
  in; judged at rest, the cube check placed 12 of 32 for 20).
- ⚠ A step its scans say went under half of what its legs count (4 cm or more)
  reads `pressed` (#718, `steps._pressed`: pressed on a counter, the legs
  counted 7-9 cm a stride where the pelvis went 1-3) -- ⚠ AND ONE WHOSE WALK
  STALLED ONCE UNDER WAY, THAT WALK ALONE, UNDER 0.8 OF IT
  (`STEP_STALL_PRESSED_SHARE`, the record's `walk`, #766; SimNotes, "A stall
  judged as a press"): a hand at its side pressed on a counter held the body
  back, the scans 0.47-0.80 of the legs' count, free walks of a stall's length
  0.872 at the least; never a walk that stepped, 58 of 224 of which read under
  it with a hand on the counter, nor one that got nowhere in its walk's first
  window; its two counts printed against each other (`lid.against`), and before
  the colon its shorter form (#728's).
- ⚠ `pull` reads false only where its text says (#650; `tests/test_hands.py`):
  an argument refused, a hand not out, a way all 0, a fall; held fast it is ok,
  and `pull.held` says so (a served robot is shown no step's `why`); `spot` and
  `watch` say they read a block's face seen most square-on. ⚠ `pull.held` is
  what it pulls: held fast with one of its arm's joints on its stop is
  `pull.joint_end` (#744, `Reach._on_stops`, `JOINT_END_RAD` off
  `Reach.sensed`, never read afresh; `tests/test_readings.py`: held at its own
  wrist's end, Luca read a lid's open stop), and out of reach is `pull.reach`
  (Observatory.md, the period of #744 and #746).
- ⚠ `spot` and `watch` say which camera they read and what it takes in (#660;
  `SPOT_TOP_DEG` and the rest of its picture's numbers, off the model and in
  the stance frame, a test reading them against `color_eye`; but
  `SPOT_BLOCK_READS_M` flown, and `SPOT_BOW_SIDE_UNDER_M` typed off the
  statue): the colour camera, looking down; `look`, `find`, a practice's first
  picture and the lab's view are the navigation camera (`Body.head_camera`),
  and nothing a robot reads calls either "the head camera" (a test reads every
  prompt). ⚠ `spot`'s text says none of its bows brings in a tag beside its
  picture higher than `SPOT_BOW_SIDE_UNDER_M` (0.5 m), and that turning swings
  it (#728 option 2; "A tag beside `spot`'s picture, and its bows"): the
  statue's 0.44 m at every bow `spot` can take, rounded up to a tenth; a test
  works it out there and from every 5 cm of crouch, and fails otherwise.
- ⚠ A call refused before it ran leaves its verb no reading
  (`steps.forget_readings`): what it last reported would read as this call's.
- ⚠ A hand's move may stop on a reading (#554; `GUARDED_VERBS`, behind
  `WorldFacts.guarded`, on in `hand_facts`, `--unguarded` its arm without;
  `tests/test_guard.py`): `reach`, `move_hand` and `pull` take
  `until="<sensor>"` and `above` or `below`, the sensor read from the move's
  first command (⚠ a hand's force from `axes.FORCE_FROM_S`, 0.1 s, into it: a
  carry's or a pull's first commands read 13-16 N in free air, #631) and no
  oftener than its part reads it (`Sensor.every_s`, rounded UP to physics
  steps; a verb's report has none and is refused; a hand's place as its loop
  last read it, `Body.hand_sensed`, as a procedure's `read` reads it too, #721:
  read afresh, a read nobody acted on moved the flight; none before the loop's
  first reading nor during a get-up). The first reading past stops the hand
  where it is (`Body.stop_hand`, `Reach.halt`: a carry or a pull where the hand
  IS, a reach where its arm is commanded, ⚠ and its body where it had got to,
  on its way out and as its hand waits at its pre-grasp for its posture:
  held at its joints alone, the hand rode its plan's crouch and the next verb
  stepped a joint 1.4 rad; none during a get-up), the verb ok and
  `<verb>.stopped` 1. ⚠ Nothing it reads is the simulator's truth (a test spies
  on `MjData`), and no condition knows a job.
- ⚠ A tag may be watched while the body moves (#554 stage 2; `watch(tag)`,
  `perception.watch.TagWatch`, `Body.watch`/`sighting`; on in `hand_facts`,
  `--unwatched` its arm without; `tests/test_watch.py`): `spot`'s decode a
  picture every 34 steps (15 a second, rounded UP), each the robot's 0.1 s
  after it was taken, `watch.*` the newest picture that showed it, `seen` and
  `age`; ⚠ placed through the model of itself as its arm's loop last posed it
  (posed afresh, every picture drew on the encoders' shared noise and moved the
  flight), nothing while the get-up has the body or before a stand-up's fresh
  reach has posed it; it ends with the procedure; a stop condition reading it
  whose sensor never had a reading says why. ⚠ The colour camera is fixed on
  the head: the knob's tag leaves its view past 50 deg of lid.

## `measure` (`steps.py`, over `perception/box.py` and `depth.py`)

- ⚠ `measure` (the depth camera's flat top) is feedback as a person's eyes give
  it, never a shortcut past the strategy (Ben, 2026-10-19: demo 1 is TRY AND
  REACT): its own arm (`--no-measure` without it), never pooled, named in
  `FLATTERS`.
- ⚠ It never reads its window's rim as where a top ends (#630; "Where `measure`
  looks"): it looks within `MEASURE_NEAR_M` (0.45 m) of its point, and its text
  says so; an end whose points stand within `MEASURE_RIM_M` of that window's
  rim is no reading, and its read says why (a robot crept on a rim it read as
  an end); under `box.FLOOR_M` (6 cm) is the floor's (at 1 cm the D435's noise
  read bare floor as a top 1.2-2.6 cm up).
- ⚠ An end counts only where the camera saw past it (#636;
  `Body.depth_pictures`, `box.past_end`): each of its points is walked outward
  across the depth picture and told by the first pixel past the top. Lower: the
  top stopped there (a pixel with no reading is walked past, the D435's shadow;
  unread to the picture's edge more than a dropout could be, the top stopped, a
  far edge's floor beyond the 3 m reach). The picture's edge with the top still
  on it (`PAST_CUT_PX`), points at the part's nearest or farthest reading, or
  its own top going on past where it reads (`PAST_OVER_M`, 3 cm): no reading,
  and its read says which. Something taller (`object.<end>_taller`, Ben,
  2026-11-08): the end of the top's free surface, and it reads so. ⚠ Nothing
  here reads whose geom a pixel was: the robot's own body reads nothing and is
  walked past as any other, and another robot is a taller thing. ⚠ The noise in
  a pixel's height is its ray's share of it (`DepthPicture.rises`: as the ray's
  whole noise, it passed a face 5 cm behind an end for the top). ⚠ A lone pixel
  is not a surface (`box._agreed`, no pixel walked twice): the noise passes 3
  sigma once in a quarter of hundred-pixel walks. ⚠ An end takes the walks'
  most common word, a tie the one that claims less (`steps.MEASURE_WORDS`).
- ⚠ `measure` reads the top under its point (#704; `steps.measured_top`, its
  one selection): the highest FLAT height among the points within 2 cm of it
  that 30 stand at (`box.top_height(least=)`), whatever stands lower, flat
  meaning spread across the plane (`box.FLAT_ACROSS`, `FLAT_WIDE_M`: a face's
  slice is a line), read off its own run of flat bins (never its noise's tail,
  nor a wider top under 1 cm below), that face alone (`box.joined`: bins'
  middles within 3 cm); else, or too little of it to read its ends, the
  window's, `object.under` saying which. ⚠ A strip under about 1 cm wide (a
  plate's wall) or a top tilted past ~15 deg is no flat top there, and past a
  metre a face's slice may pass for one.

## Composed programs (`steps.py`, #58)

- **A composed errand is a PROGRAM over the step vocabulary**: DATA (a name, a
  sim-time budget, `roles: {role: [steps]}`) over the verbs, each an existing
  routine; one verdict per step measured off the world, stopping at the first
  failure. ⚠ Validation is total and first (`Refused` before step one; caps are
  code's, `MAX_STEPS` 24, `MAX_BUDGET_S` 1800, `MAX_WAIT_S` 60; choices are the
  world's, `lifecycle.world_facts`). ⚠ A program with several roles runs one
  role per robot, named at the claim; unnamed, it is refused.
