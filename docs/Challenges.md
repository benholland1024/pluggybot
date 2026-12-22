# Challenges — how to grade a job nobody wrote a scorer for

The decision issue #120 asked for: how a challenge the robot has never seen
gets a verdict, without the thing being graded touching the grade. One of
the pattern docs, beside `TaskPattern.md`, and written first as a decision
with one worked example rather than a framework — the framework came with
the challenge set: demo 1's lid (#493, §9), the hands' three checks (§10)
and the humanoids' jobs in the house built on them (§11). The first two,
the 2026-09-11 batch's tower and bench, went with the quadruped (#559), as
did its pair's hiding spot; the tag `quadruped-final` keeps them.

Read alongside:
- `docs/TaskPattern.md` §4 — grading measures the world, never the report.
  Everything here inherits that; this doc adds what a *novel* job needs on top.
- `docs/PluggyPlan.md` — the six qualities; a challenge is an instrument for
  the first one (capability: can it acquire new skills by its own effort).
- `docs/Evaluation.md` §5 — what silently invalidates a number; two of its
  warnings decide against two of the candidates below.

---

## 1. The problem, stated once

Every task kind names an evaluator, and `Task.create` refuses a kind whose
evaluator does not exist. That rule is right — an agent that can score its own
work learns to declare victory — and it means **a challenge is blocked on
scoring, not on tools.** A robot that can build a ramp and cannot be told
whether the ramp worked has learned nothing, and neither have we.

So the question is not "what can the robot attempt" but "what can code grade
that was never scripted" — and the answer has to keep `scoring.py`'s founding
property: **the thing being graded cannot influence the grade.**

## 2. The candidates, against the three example challenges

The challenges from #45, as the shape of the thing: *find a hiding spot the
other robot has to search for*; *stack a tower of three blocks, then roll in a
circle around it*; *build a ramp that gets you onto the coffee table*.

| approach | hiding spot | tower + circle | ramp | keeps the property? |
|---|---|---|---|---|
| **Geometric predicate** off `xpos` / contacts | ✗ — the goal is a relation between two minds, not a pose | ✓ tower (a world state) · ✗ circle (a *trajectory*: needs sampling during the run, not after) | ✓ — "chassis on the table top, stationary"; the ramp itself is not graded | ✓ by construction: reads the world, knows nothing about method |
| **Visitor rating**, generalised | ✓ but slow, and a rating of a *hiding* spot is a rating of the audience's search | ✗ — a tower either stands or it does not; asking a person is a worse instrument than a ruler | ✗ same | ✓ for taste, ✗ as a measurement — Evaluation.md §5: a result reachable by a visitor measures the audience |
| **LLM-as-judge** | ✓ in principle, ✗ in practice: it would judge a *description* of the hiding | ✓ but strictly worse than the ruler it would be paraphrasing | ✓ same | ✗ **by default** — the judge is shown text, and the nearest text is the actor's own account. Made safe only by rules (§5), never by construction |
| **Pre-declared predicate**, written by a human with the challenge | ✓ with a second robot to seek (M12): "the seeker never sights the hider inside T seconds" | ✓ tower · circle only with a sampler on a step hook (§6; the lid's is the first, §9) | ✓ | ✓ — it is the geometric predicate with the one thing it lacked: written down before the robot saw the job |

Reading the table: the first and fourth rows are the same mechanism. A
geometric predicate is what a pre-declared criterion *compiles to*; what makes
it a challenge rather than a task kind is only that a person wrote the
criterion before the robot saw the challenge, and that it says nothing about
how. The visitor tier stays what it is — the instrument for taste, quality 4 —
and is not a grader. The LLM judge is not chosen, and §5 says the terms on
which it could be.

## 3. The decision

**A challenge is graded by a success predicate written before the robot sees
it, evaluated by code against the measured world through the existing
MEASURE / JUDGE / PAY chain.** Concretely, a challenge is:

1. **Criteria, first and in writing.** Numbered, in the challenge module's
   docstring and as the constants the evaluator reads (`challenge/lid.py`
   is the shape). Each criterion is a statement about the *world* — poses,
   contacts, time — and none is a statement about method. "Set down shut"
   is a criterion; "lifted by its knob" is not.
2. **An evaluator and a sampler on `scoring.py`'s registry**, the same
   door every task goes through: the sampler reads the sim, the evaluator is
   pure, `evaluate` seals the verdict, `Ledger.award` re-derives the points.
   The sampler is handed the errand's `result` because the seam hands it to
   every sampler, and **reads nothing from it** — a test hands it a report
   that says "opened" over a world that says "not" and asserts the failure.
3. **A hold.** Grading happens twice: at the moment the robot says it is done
   and again after a wait during which nothing may touch the work. The
   second reading is the verdict; the first is what stops "it was a tower
   until I let go" from being paid. Where a challenge's success is a state
   that has to persist, the hold is a criterion, not an implementation detail.
4. **Its own props.** A challenge adds what it needs to a world spec through
   `MjSpec` rather than editing a committed world, so no fixture is
   re-emitted and no mission trajectory reshuffles for a world that does not
   offer it: the counter's props come into a world of their own for practice
   (`evaluation/counter.py`) and into the humanoids' house at load when
   offered there (`home/storeroom.py`, attached by `humanoid/world.py`).
   ⚠ The one exception is deliberate (issue #215): the lab's props -- the
   bench and its two masses and the cage (`home/props.py`,
   `activity/cage.py`) -- landed in the generator with the second house,
   before any grader or activity behind them, because a world change is the
   largest regime break there is and it was to happen ONCE. The tower's
   blocks joined them when it was offered (#207), and all of them stay now
   that their jobs have gone: the house's geometry is what a continuation
   fingerprints.
5. **A reward row in `economy/challenges.json`, not `rewards.json`.** Same
   format, same loader (`scoring.challenge_table()`), deliberately a separate
   file: a row in `rewards.json` is shown to the overseer as a job it can take
   and is hashed into the header's `dataHashes`, so moving a row across is
   the PR that offers the challenge, and a new period. The jobs offered so
   far stayed in it instead: a procedure job's target is named only where a
   mind can write the procedure (`lifecycle.world_targets`), and a mind is
   shown the rows its world's jobs name (`RewardTable.as_context(kinds=)`,
   §11) -- offering one changes the served prompt all the same.

What this gives up is generality, and that is the trade the issue predicted:
a challenge is exactly as gradeable as its author's ability to write its
success as a predicate. §6 is the list of what that excludes.

## 4. The worked example: the three-block tower

The first challenge (`challenge/stack.py`, #120), graded at the call and
again `HOLD_S` = 10 s later: three blocks one tower three high, each
resting on the one below within half an edge, and free-standing -- every
block touching only the floor or another block. It went with the
quadruped (#559), and what it established holds for every grader since
(the lid's, §9, and the hands' checks, §10):

- **The criteria were written before the physics was run**, and the
  measurement knows nothing of method; a failing reason names what it saw
  (`touchedBy`: whatever foreign geom was holding the tower up).
- **The passing run is placed by a test's hand**: there is no robot in it,
  and the grader cannot tell -- that is the point.
- **One failing run per criterion, each failing for its own reason**
  (`tests/test_lid.py` does the same for the lid): *it fell* -- a tower
  leaning 9 mm a layer passed every geometric check at the call and was on
  the floor 0.3 s later, paid without the hold; *propped up* -- the rover's
  claw closed on the top block, geometry passing and contacts not; *merely
  reported* -- the sampler handed a report of success over the untouched
  world, zero points; *never measured, or measured early* -- an absent
  snapshot or a short hold fails, because a missing measurement is not a
  passing one.
- **A challenge's props are part of its criteria.** On MuJoCo's default
  soft contact a stack offset 2 and 4 mm -- a tower by any standard --
  crept over and fell at 16.9 s: `SimNotes.md`'s regularised-friction drift
  ("The grip that leaked"), fixed at its source with the hard `GRIP_SOLIMP`
  (`home/props.py`; the house's blocks still carry it). With it a tower
  whose centre of mass was over its support stood the 30 s measured, and
  one whose was not fell inside 0.31 s, which is what wood does. A prop
  that creeps grades the solver, not the robot.

## 5. If an LLM judge is ever used

Not now, and not for anything a ruler can measure. If a challenge's success
genuinely cannot be written as a predicate (§6) and is not a matter of taste
(the visitor tier), the terms on which a model may grade are:

- **a different model from the actor**, named in the record like `build.model`;
- **shown the world, never the actor's account of it** — rendered frames,
  poses, the board book; not the reason line, not `History.md`, not the
  errand's `result`. A judge reading the robot's narration is the sim marking
  its own homework with extra steps;
- **its verdict sealed the same way** — through `scoring.evaluate`, with the
  criteria it was asked to apply written down first and committed, so that a
  re-run against the same world is a re-grade and not a new opinion;
- and treated, in the write-up, as what it is: a measurement of the judge as
  much as of the robot, which Evaluation.md §5 already says of the audience.

## 6. What this mechanism cannot grade

The boundary of the next milestone, stated so it is designed against rather
than discovered:

1. **Behaviour.** A predicate over the finished world grades a *state*; "roll
   in a circle around it" is a *trajectory*, and `score_errand` samples once,
   at the end. Grading it needs a sampler with a step hook — the activity
   pattern's `sense()` on the scoring seam — accumulating bearing swept and
   radius held about the tower, with the tower still standing at the end.
   That is one seam and no new principle (the lid's grader reads its lid on
   one every step, §9), and the circle half of the example was never built.
2. **Relations between minds.** A hiding spot is gradeable ("the seeker
   never sights the hider inside T") only with a seeker: the quadrupeds
   played it, refereed off the world (#167, #404). What stays ungradeable
   is the *quality* of a hiding spot — item 3, method — and the hider's win
   rate over many games is the nearest honest proxy.
3. **Method, and elegance.** By design the grader does not know how the work
   got there, so it cannot pay more for a better way. A challenge that is
   *about* the method ("open it without touching the lid") has to state the
   method as a world criterion (nothing of the robot's touches the lid, off
   the contact list, as a hold's criteria read it), or it is not gradeable
   here.
4. **Taste.** A predicate cannot say a tower is beautiful. That is the visitor
   tier's job and stays there.
5. **Anything whose success its author cannot write down in advance.** This
   is the real limit: the mechanism grades exactly what a person could
   specify before the attempt. A challenge that only becomes clear once
   attempted — most of what "arbitrary" meant in #45 — is a research question
   until someone can write its predicate, and writing it is the work.

## 9. Open the chest and set its lid down (issue #493)

Demo 1's verdict: #466's drop-handle chest (`activity/chest.py`), its
dynamics hidden and drawn, opened and its lid set down. `challenge/lid.py`;
proof in `tests/test_lid.py`. It is the first challenge graded on a
TRAJECTORY as well as a state (§6's item 1): a sampler with a step hook,
`lid.Watch`, reads the lid every physics step of the attempt and the hold.

**The criteria**, written before any robot learns the job: (1) the lid's
true angle reached 57 deg (1.0 rad, #469's "open"); (2) while it was open,
above 5 deg, it never closed faster than 1.0 rad/s, through the attempt and
the hold: lowered, never let fall; (3) 5 s after the call it is under 5 deg,
whether the catch holds it again (`caught`) said beside and gating nothing;
(4) nothing but the chest touches the lid, its bracket, its handle or its
knob during the hold: let go; (5) the call came within the task's time
limit of the attempt's start, where the harness makes it at the latest --
the TASK's data (`attempts.LIMIT_S`, handed to the grader as `limitS`;
`TIME_LIMIT_S`, 300 s, where none is): the humanoid's three times its
reference's slowest pass, 68 s (#493); (6) the
body's own watch counted no fall (`Body.falls`) from the attempt's start
to the end of the hold, whether the fall was used or an accident (Ben,
2026-10-25, #544). From 2026-10-17 a fall was lost time against the limit
and judged by nothing, and learned skills leaned on it: a hard pull swung a
door open and the body over with it, every held-out try of one door arm
(#535). A failed verdict says the fall first, then what the world shows
(`lid.fell`), and the job tells the robot the rule. A fall also ends the
procedure's run where it comes, an `if`'s test or not (#671; Overseer.md
§2b): what ran after it, in a tested verb's case, was a try already
failed, on a body still getting up. Said beside, and
judged by nothing: its worst tilt (`Body.orientation`). What a fall is,
is the body's to say, so the grader names none: the humanoid's watch is its
trunk 35 deg off the posture its legs hold and off upright both, by its
IMU, or its pelvis sunk
-- so a bow its reach asks is no fall (#520). The
numbers are judged as measured and only shown
rounded; the call is wherever the attempt ended (Evaluation.md §4); the
reason never carries the catch, whose number is secret on the row. ⚠ A
reason prints a reading against its line at the places that tell the two
apart (`lid.against`, #737), every hands check's too: rounded alone, a
reading up to half a unit short read as the line it failed ("the drawer
came out 15 cm, short of the 15", Luca's on 11-22; "called 960 s after the
start, past the 960 s", Rowan's), and the lid's line, 1 rad, prints "57.3"
beside a lid at 57.1 deg, where the job says "past 57 degrees".

**What the lines were read off** (`scripts/attempts.py --drops`, the 128
drawn lids on a bare floor): let go from rest 1 deg over the shut line,
every lid crosses it at 1.03-1.31 rad/s; from 2 deg over, 1.45-1.85; from 57
deg, 2.9-8.3. The quadruped's probe lowered each at 0.49-0.57 at its fastest
while open (its 128 records, #479). So the line passes a lowering with a
margin and fails a lid let go a degree or more over the shut line. Every lid
let go at the shut line is caught inside 0.07 s and one let go from 57 deg
inside 2.0, so the hold is 5 s. ⚠ A DROP CAN LEAVE THE CHEST OPEN: let go at
the top of its sweep, 57 of the 128 came to rest 8.5 deg open, propped on
their own handle, which swung back under the lid and wedged its knob against
the front wall. Such a lid fails (2) and (3) both.

Re-graded under it, the quadruped's probe (#466) passed all 32 of its
public chests at its first attempt: the reference row (Evaluation.md §4).

**The departure: `shown: false`.** Its row in `challenges.json` pays 0,
because a demo's attempt is practice graded by the world (Ben, 2026-10-10),
and it is a row no mind is shown (with §10's three, `TaskReward.shown`): a
mind is shown the rows its world's jobs name, no world offers a practice
row, and a row in the table is the deployed prompt changed. The served job
on the storeroom's chest is paid on a row of its own (`open_chest`, §11). ⚠
The grader imports nothing of the chest's: everything loads `scoring`, and
the chest's module holds its truth. Its parts are read by their names, and
`caught` is the catch's pull on the hinge.

**What it cannot grade**, beyond §6: a lid's ELEGANCE (a slam stopped a
hair over the shut line passes, and so does a lowering at 0.9 rad/s); and
whether the robot KNEW it had done it, which is its own test, beside the
verdict in the record and never read by it.

## 10. The hands' capability checks: a drawer, a door, a cube (issue #525)

Three graders beside the lid's, for the hands' vocabulary's gate
(docs/Hands.md §5): `challenge/drawer.py`, `door.py` and `place.py`, each
over an activity of its own (`activity/drawer.py`, `door.py`, `cube.py`)
whose dynamics are hidden and drawn, set out on the humanoid's counter
(`evaluation/counter.py`) and attempted through #493's protocol
(`evaluation/attempts.py`, `GRADERS`). Each is the lid's shape: a `Watch`
every physics step, a snapshot at the call and after a `HOLD_S` hold,
judged unrounded and shown rounded, the time limit the task's. Proof in
`tests/test_hands_check.py`.

**The criteria**, written before any procedure flew them:
- *drawer*: (1) out at least 15 cm at the call and still so 5 s later --
  its runners hold it where it is left; (2) nothing but the cabinet touches
  the drawer, its front or its knob during the hold; (3) in time.
- *door*: (1) open at least 50 deg at the call and still so 5 s later --
  an arm reaches in past its edge; (2) nothing but the cupboard touches the
  door, its lever or the lever's tip during the hold; (3) in time. Its
  latch frees the door only once the lever is pressed past most of its
  travel (`activity.door`): the grader reads none of it.
- *place*: (1) 5 s after the call the cube rests on the mat -- its middle
  within 2.5 cm of the mat's, its bottom within 4 mm of the mat's top,
  flat on a face within 10 deg, any face (`place.resting_tilt`: read off
  one, a cube set down upside down "tipped 180 deg"); (2) it never came
  down faster than 0.5 m/s while nothing of the robot touched it, in the
  attempt or the hold -- let go over the mat, or knocked off: set down, not
  dropped (#560: read held too, the line failed cubes held fast while the
  carry swung them down); (3) nothing of the robot's touches it during the
  hold; (4) in time. Slid there, it passes as well as carried.

And each, the lid's (6): the body's own watch counted no fall from the
attempt's start to the end of the hold (`lid.judged`, #544).

Said beside and judging nothing: the most the drawer came out and the door
opened, how far the lever was pressed, the fastest each moved, the cube's
lift and the fastest it came down held, and the body's worst tilt.

**The departure is the lid's: `shown: false`, paying 0** -- a check is our
instrument, offered by no world, and a row a mind reads would change the
deployed prompt; the served jobs are paid on rows of their own (§11).

**What they cannot grade**, beyond §6: a door pushed open by the open hand
rather than pulled by its lever passes -- the door is the job -- and so
does a drawer pulled by its front.

## 11. The hands' jobs in the house (issue #559, stage 3)

The hands' four checks (§9's lid, §10's three) set into the served
humanoids' house: on a counter against the east wall of the research
center's storeroom (`home.storeroom`), the chest, a cabinet of drawers, a
cupboard and the cube with its mat, each square to the counter where the
middle of its practice set-outs had it, and over each a 120 mm tag in a row
on the wall. Each is a job of its own -- `open_chest`, `open_drawer`,
`open_door`, `place_cube` (`tasks.HAND_JOBS`) -- its target its prop, so
they may all stand at once, and each is discharged by a procedure the robot
writes (`TaskKind.discharge = "procedure"`, #207): claiming queues nothing;
the robot writes the procedure, runs it and sets `done` to the job's id --
graded at that word, before its answer's action, or once the run is over
where the same answer runs a procedure (#689), and not at all where that
run never began (#706: Overseer.md §2b) -- and only a mind with a
library is offered one (`lifecycle.world_targets`).
All four are offered (cadence.json), the cube's since its reference passed
from the tour (below).

**The criteria are the checks'**, through the same evaluators, with two
departures, both about where an attempt starts:

- *from the CLAIM.* The watch the checks run from an attempt's start runs
  from the claim, through the walk there, to the end of the hold after
  `done` (`HubLifecycle._watch_job`, `_grade_hands_routine`): a fall
  anywhere in it fails the job (#544's rule), and so does a lid let fall or
  a cube dropped before the call. ⚠ A FALL ENDS THE JOB THERE (#701,
  `_fall_step`): the fall is its call, the hold (and the get-up: it ends
  once the body stands again, alive) and the grader's words as after a `done`
  ("you fell, and a fall fails the try -- the drawer 20 cm
  out in 30 s, and let go"), settled once, its prop free for the next offer;
  a `done` after it is one on a job not held (#648's line), and one whose
  `done` is holding is that grade's. Its readings ride a restart with the
  world they were read off (`kept_state`'s `jobWatches`): a lid opened
  before one is still a lid that was opened, and a fall's call in its
  hold rides one too (`kept_state`'s `fallen`).
- *in the job's MINUTES.* The time limit is the job's own term
  (`TaskKind.minutes`, `tasks.HAND_MINUTES`; a world's cadence may give
  another), counted from the claim: 16, three times the slowest pass of the
  references over a tour of the house (313 s, from the station), rounded
  up (TaskPattern.md §4 has why it is the kind's, #580) -- and the cube's
  9, three times its own from the dearest station, the mall's, its area
  remembered (180 s; `tasks.CUBE_MINUTES`), offered later on the table's
  terms: three times its slowest over the tour, 159 s on a fresh map, gave
  8, and left a claim at the mall about 300 s to write the procedure in,
  where one answer could take 300 (Ben's call, 2026-11-11; one may take
  600 since 11-22, and the minutes were not moved with it). Held past them
  with no `done` waiting on its grade, the job is failed at its holder's
  next pass of the day loop, between what the robot does, or at once on a
  charge trip ("not graded within the 960 s the job allows -- the drawer
  was never measured", `HubLifecycle._run_out_held`, #602), and its prop is
  free to be offered again. While it holds one, the robot is shown it with
  the time left (`heldTasks`, `leftS`) as it is asked, and told the clock
  runs on while it thinks (#689).

**The offer says where by the area's terms** (#419): the facility's
address, and directions that name the storeroom, the counter, the row's
four tags and the handle's own -- never a position. **Each offer draws its
prop's hidden dynamics afresh** (`TaskKind.draws`: the board's own
sequence number, `Task.secret["draw"]`), set into the compiled world as the
offer lands with the prop set back out (`HubLifecycle._set_out_job`,
`storeroom.set_out`; the counter is one of `home.jobs`' areas, §12's table
the other), its activity begun again over the draw's truth (`renew`), and
put back after a restart (`restore_jobs`, the prop's newest offer on the
board's own count, never
by its stamp: TaskPattern.md §1, "The lifecycle", #610; and set out again
where the world came back from before its offer, `set_out_unseen`:
Webserver.md): a skill over a kind of drawer, never one drawer. The job's
sentence says when its prop was put back (#659; TaskPattern.md §2), and
nothing of its draw. ⚠ No
offer lands on a prop a robot is touching (`_worked_props`, the
producer's `busy`): set out from under a hand, a door was clamped shut
round it, and a drawer left out was a job paid for nothing.

**Rows of their own.** Each job is paid on a row of its own in
challenges.json (`open_drawer` and the rest), graded by its check's
evaluator, while the check's row stays the practice's, unpaid. The served
rows are `shown: false` too, so a table that names no world's jobs never
carries them; a mind is shown the rows its own world's jobs name
(`RewardTable.as_context(kinds=)`, `overseer.world_kinds`), so the
humanoids see theirs.

**Each has its hand-written solution** (`challenge/solutions.py`, Evaluation.md
§7), two procedures in the robot's own vocabulary, written when one would
have passed the language's 1,500 characters (3,000 since #560, and its defs
may call each other: the two are 1,524-2,943 together, the cube's place
alone 2,275): the walk there, then the check's own procedure -- unchanged
for the door and the chest; the drawer's pulls 4 cm
further and lets go of the knob before its arm goes home. A job is offered
once its reference passes 6 of 8 over a tour of the house, the bar written
before they flew (`solve.py --from tour`; SimNotes, "The humanoids' first
jobs"): the drawer 8, the door 8, the chest 7. Each job's energy is its
reference flown from the station (`energy.json`). The cube's reference set
it down 2-7 cm off its mat's middle all 8 times (why: SimNotes, "Setting a
table"), so `place_cube` was not offered until its procedure read the mat
and the cube again after a try that failed: then it placed 28 of 32 draws
over the tour, its bar 24 written before it flew, a fall failing its try,
and joined the rotation on the table's terms (Ben, 2026-11-10): 9 minutes,
paying 51 (SimNotes, "The cube from the tour").

## 12. Lay a place at a table (issue #560, its first task)

The restaurant's first job, easy mode: a plate, a fork and a cup laid at a
place card on one of the dining room's tables (`challenge/table.py`, the
dishware `activity/dishware.py`, the set-out `counter.table_set_out`),
practiced offline as the checks are (`practice.py --job table`).

**The criteria**, written before any procedure flew them, in the PLACE's
frame -- from the foot of the card's face, toward the diner and to the
diner's left: (1) 5 s after the call each piece rests at its spot (the
plate's middle on the place's line, the fork beside it on the left, the cup
to the right and further in: `SPOTS`) within 2.5 cm, on the table and never
on another piece, the plate and the fork flat and the cup upright within 10
deg, and the fork along the line, its head toward the card, within 15 deg;
(2) no piece nothing of the robot touched ever came down faster than 0.5
m/s -- let go over the table, or knocked over; (3) nothing of the robot
touches a piece during the hold; (4) in time; (5) no fall, the lid's (6).
Said beside, gating nothing: whether each piece was lifted, how far each
was off at the call, the fork's turn and the body's worst tilt.

**Its reason names every piece at fault** (#687), once, by its first fault
in the criteria's order -- its drop, else where it ended, how it lies or
the fork's turn -- in the words it gets alone, a rule said once over the
pieces it names: "the plate ended 22 cm from its place and the cup ended 4
cm from its place: each must rest on the table within 2.5 cm of where it
goes". Named the first piece alone, it left a practicing robot's cup 3-6
cm off unsaid behind the plate, and the robot noted it laid. ⚠ A served
robot reads it in History, whose line holds 400 characters and says where
it was cut, so each rule is said once: said whole for each piece, a fall
with all three dropped ran a settled job's line to 438, and D5's 30 tries
to 393 at most; said once, 275 and 340. Of the 599 mixes of faults one can
name, 58 still run past it, all but 4 with a call past the job's time (the
4: a fall, one piece dropped, one away and the fork turned); the
practice's report and the board carry the reason whole.

**A drop is a FREE piece's fall, never a held one's carry**, the cube's
line too since (§10, Ben's call): read at every step, it failed two cubes
held fast while the carry's posture swung the hand down at 0.6-1.0 m/s
(SimNotes, "Setting a table").

**The practice's row: none departs** -- `table` is `shown: false`, paying
0, as the checks' rows are.

**Served: `set_table`** -- one more kind in the humanoids' rotation since
its reference laid 24 of the 32 draws its bar asks 24 of (below). It is the
counter's jobs' shape, through the same seams, generalised over the counter's props and the table
(`home.jobs`: each area's members, `HubLifecycle._set_out_job`,
`restore_jobs`, `_worked_props`): a procedure job, its target the dining
room's table 0 (`dining_table_0`, the table's own body), graded by this
check's evaluator under a row of its own, from the claim to the hold after
`done`. Its departures are §11's -- the watch from the claim (a fall
anywhere fails it, and so does a free piece's drop), the job's own minutes
from the claim (`tasks.TABLE_MINUTES`: three times its reference's slowest
pass over the tour, rounded up), failed when held past them -- and two of
its own:

- *Its place is the set-out's, and its things are put away between jobs.*
  The dining room's four tables are a top on legs and table 0's south chair
  is away (`home.world`), so the set-out's table is the served one. The
  dishware is compiled into the house PUT AWAY (`home.restaurant`): a metre
  under the floor, its contacts off, its weight held, in the group no
  sensor casts against. An offer sets it out where the set-out of its draw
  lays it -- the board's own count, `Task.secret["draw"]`, its weights and
  friction `dishware.draw(k)`'s -- and once no task naming the table is
  open (lapsed, settled, failed) the next sweep puts it away, never from
  under a robot's hand (`_put_away_step`).
- *It is paid for its time* (Ben's call, 2026-11-07): the counter's 90 for
  their 16 minutes, times its minutes over 16, rounded, so a robot choosing
  by the minute is not steered off it.

The offer says where by the area's terms (#419): the mall's address and the
restaurant's directions, naming the table, the card's tag (93) and the
pieces' (90-92), that the card faces south, and that an offer there sets
the pieces out on the table near the card, none where it goes -- never a
position (the kinds laid from the pass and from the kitchen's shelf, below,
carry directions of their own). Its sentence states this check's criteria and when the place was
set out (#659), within a description's 500 characters
(`tasks.MAX_DESCRIPTION`); its row's detail carries all of them. Each says
a piece's side as the robot's own as it faces the card ("16 cm to your
left"; the row's "16 cm to the line's left (your left as you face the
card)"), which is the diner's, the grader's (#723; why: its period in
Observatory.md).

**Its hand-written solution** (`challenge/solutions.py`, `TABLE`): the walk
to the place, then this check's procedure from its one stance, its first
step aside taken from where the card reads across the robot
(`TABLE_LAY_STEP`) -- the check's procedure reads the pieces and the card
from its stance, and holds only in a patch of stances a couple of
centimetres wide, so the walk lands it there: an oblique look at the card,
its one turn asked a little wide and squared by its own reckoning, what it
leaves across the card's line stepped out, its last step straight ahead
(SimNotes, "The table set served" and "The lay from the tour", which have
what flying took). Offered once it passes the bar written before it flew --
24 of 32 draws over the tour, a fall failing its try, each draw its own
noise, on one pod -- and it laid 24 (12 on the tree before it). On two sets
of draws nothing was tuned on, 46 of 64: it is at the bar's edge.

**Laid from the pass: `set_table_pass`** (#682's stage C, easy mode of
carrying; Ben's call of 11-12). The same place, graded by this check's
evaluator under a row of its own, its pieces set out instead on the
restaurant's pass, the expo counter in the dining room's east wall, between
its two tags (68, 69): a row near the counter's dining edge
(`counter.pass_set_out`; a carried piece hangs under the pass's top, so the
walk's hand-over clears the counter only from about 0.37 m off it), the card
at table 0 as `table_set_out` stands it. Each piece is a trip: gripped at the
pass, carried 4-5 m by the walk's own hand-over, put down at the place. Its
set-out is the kind's (`restaurant.SET_OUTS`): the dishware and the house are
the served ones, nothing added. Unoffered and unpaid until it met its bar
(`shown: false`): its reference (`solutions.PASS`, three runs
over the procedures they call, `solutions.LIBRARY`) flew against a bar
written before it, on the table's terms -- 24 of 32 draws over the tour, a
fall failing its try, on walk2 and on the carry walker, one pod -- and did
NOT meet it: 0 of 32 on each walker at first; then, its cup gripped at its
middle and its put-downs moved, 10 of 32 on walk2 and 0 on the carry walker
(held out, 6 and 0); a third time, on walk2 alone (round 3: the cup brought
down to its grip by a position move and set down from a stance turned 4 deg
right, the plate taken from further off, brought back by a position move and
eased before it is let go), 15 of 32 (held out, 11 of 32); a fourth (round
4: the fork brought back off the pass in two pulls, the cup's pick tried
again where its descent is held back on the lid), 16 of 32 (held out,
19 of 32); a fifth (round 5: the plate brought back in two moves, the last
to no nearer the body's middle than 0.25 m), 15 of 32 (held out, 15 of 32;
SimNotes has round 4's reference read beside it). The lever each of
rounds 6, 7 and 8 froze was read on the bar and taken back out (the rest
were read on dev draws only): the reference is round 5's (SimNotes, "The
place laid from the pass", rounds 6-8). With walk2 shown its arms at rest
while it carries (#751's cure), its put-downs, tuned on a settle the seeing
walker's carried turns left, landed a constant 2-3.5 cm off: 4 of 32. Aimed
again by where dev flights on the cure set each piece down (the loop of
11-26b's round 1), it lays 12 of 32 where that base laid 4, and 16 of 32
held out where 1, no fall, one pod. With the walk's hand-over judging a thin
piece's way by where its hand comes down, the plate's card stepped ahead where
its put-down would come near the body's middle and the fork pulled back once
(rounds 2 and 3), it lays 17 of 32 where round 1's laid 12, and 20 of 32 held
out where 17, no fall. With the cup's and the fork's cards stepped toward,
sideways, where their put-down would go far enough to the side that its reach
changed posture under it (round 4), it lays 20 of 32 where 17, and 20 of 32
held out where 18, no fall. With the cup looked at again once set down and
moved where the stance turned under it, and the plate's trip squared to the
pass before its pick (round 5), it lays 26 of 32 where 20, and 27 of 32 held
out where 21, no fall: the bar, 24 of 32, is met (SimNotes, "The place
laid from the pass", has what flying took and what it read). Ben's word
of 2026-11-30 offered it, its bar read again on the release tree first:
there (`loop-offer` e23c208e, island sleeping re-rolling every flight) it
laid 22 of 32 over the tour and 28 of 32 sealed, no fall, so it was left out
of the house's rotation (loop-1130's A3; over the 128 flights of both trees
it lays 103, 80.5 %). With the plate read again once laid, the fork's
put-down stepped toward the middle past 17 cm and the cup's re-set slid on
the table (loop-1130's B8, four dev rounds; SimNotes, round 14), on the
release tree (`loop-staging` 84dfebdd) it lays 27 of 32 over the tour and
25 of 32 sealed by 90a6453e, no fall: its bar is met again, and it is
OFFERED on Ben's word of 2026-11-30, in the house's rotation: 26 minutes (three times its
slowest pass, 502 s), 146 points (90 for 16 minutes, pro rata), its row
20.593 Wh from the dearest station, and directions of its own, saying its
pieces wait on the pass's counter (`places.json`'s `byKind`).

**Laid from the kitchen's shelf: `set_table_shelf`** (#682's stage C, its
full task; Ben, 2026-11-26). The same place, graded by this check's evaluator
under a row of its own, its pieces set out on the restaurant kitchen's shelf
instead -- against the kitchen's east wall, across from the pass -- on its
third board (its top 0.96 m, the board above 0.38 m over it): the pass's row,
near the board's front edge, for the pass's reasons (`counter.shelf_set_out`).
Each piece is a trip through the staff door, 10-13 m each way. Its set-out is
the kind's (`restaurant.SET_OUTS`); the dishware, the shelf and the house are
the served ones, and no tag was added: our reference (`solutions.SHELF`, the
pass's three runs, each piece fetched from the shelf and laid as the pass lays
it) finds the kitchen off the pass's pair. Unoffered and unpaid until it met
its bar (`shown: false`), graded under a generous 45 minutes; its bar
is the pass's, written before any reference flew -- 24 of 32 draws over the
tour, a fall failing its try, then 32 draws sealed by the frozen commit
(`scripts/solve.py --feature kitchen`; SimNotes, "The place laid from the
kitchen's shelf"): frozen at 2bf94b77, our reference laid 20 of 32 on the
bar's draws and 25 of 32 sealed, no fall -- not met. With round 9's two levers
and round 10's (the fork's put-down stepped first past 0.17 m), at bd7146f1
it laid 24 of 32 on the bar's draws and 20 of 32 on 32 draws sealed by that
commit, no fall, where round 9's reference beside it laid 22 and 18 (on its
own sealed draws 24: 32 draws are that noisy): the bar was met on its draws,
not on the sealed ones. With round 11's three (the fork's look after its
pre-pose turned toward it where it missed, its put-down held to its line after
its step, and `near`'s misses turned further), at bd98064e it laid 24 of 32 on
the bar's draws and 27 of 32 on 32 draws sealed by that commit, no fall, where
round 10's reference beside it laid the same 24 and 27 -- the bar's 24 its own
flights replayed, the sealed 27 on a kind pool -- and on fresh draws 172 of
256 against 164 (+8 -0): the bar is met, both halves. Ben's word of
2026-11-30 offered it as the pass's, and on the release tree it laid 26 of
32 over the tour but 20 of 32 sealed, no fall (five of the twelve misses a
plate let go carried, #771), so it was left out at first (A3; over 128 flights
it laid 97, 75.8 %). With the pass's two levers of the loop of 11-30 (its round
12: the plate read again once laid and re-taken past 2 cm, the cup's re-set
slid on the table), on fresh draws it laid 25 of 32 where the reference beside
it laid 16 (+11 -2), no fall either way, and frozen at 11240b13 on the release
tree it laid 25 of 32 over the tour and 25 of 32 on 32 draws sealed by that
commit, no fall: its bar is met again, both halves, and it is OFFERED on Ben's
word of 2026-11-30, in the house's rotation. Its plate is what is left: let go
from a pinch its own weight turns on the 16-box wall, which the reference
cannot steer, and #771's wall takes away (SimNotes, "The place laid from the
kitchen's shelf", round 12). Its offer: 29 minutes (three times its slowest
sealed pass, 578 s, before its round 12; its slowest pass since, 603 s, would
give 31 -- Ben's call), 163 points (90 for 16 minutes, pro rata), its row
25.164 Wh from the dearest station -- the dearest job until two tables
cleared (§15), and the one that grew the tests' pack to 50 Wh -- and
directions of its own, saying its pieces wait in the
kitchen on its shelf's third board (`places.json`'s `byKind`). The table's
three kinds share its one target and its one set of dishware, so one stands or
is held at a time.

**What it cannot grade**, beyond §6: whether the place is pleasing -- a
plate 2 cm off its spot passes -- and anything but its three pieces.

## 13. Stock a shelf (issue #736, #560's first store task)

The store's first job, easy mode (#736's nine calls, Ben's defaults of
2026-11-22): a pillar candle and a desk frame taken off a cart standing at
the shop's back shelf beside its slots, and each set down over the label its
job names (`challenge/shelf.py`; the stock `activity/stock.py`; where the
labels and the cart stand `home/store.py`; the set-out
`counter.stock_set_out`). Its slots are three on each of the shelf's second
and third boards (tops 0.56 and 0.96 m: the two whose fronts the body
reaches), each marked by a 40 mm label on the board's front edge, 79-81 and
82-84 left to right as one faces it; the products wear 76 (the candle's top)
and 77 (the frame's face); the lamp (78) is a round of its own.

**The criteria**, written before any procedure flew them, in the SHELF's
frame off its boards' true poses -- along it to the right as one faces it,
out of its front edge, and up: (1) 5 s after the call each product rests on
its label's board (its bottom within 4 mm of the board's top), its middle
within 4 cm of its label's middle along the board, its front no more than
10 cm behind the board's front edge and not over it, upright within 10 deg
(the frame as its strut stands it), and the frame's face toward the aisle
within 20 deg; (2) no product nothing of the robot touched ever came down
faster than 0.5 m/s (the table's line and its watch); (3) nothing of the
robot touches a product during the hold; (4) in time; (5) no fall, the
lid's (6). Said beside, gating nothing: how high each was lifted, how far
each was from its label at the call, each one's tilt and the frame's turn,
and the body's worst tilt.

**Which label is the job's word**, never the world's: the measurement reads
each label and each product off the world, and pairs them by the job's
`slots` ({product: label}), which an offer states. **Its reason names every
product at fault** as the table's does (§12): once, by its first fault in
the criteria's order -- its drop, where it ended (which side of its label,
and how far over or under its board), its front, how it stands, the
frame's turn -- each rule said once over the products it names, and each
reading against its line as the five graders say theirs (`lid.against`,
#737): "4.01 cm" against "within 4 cm", never the line's own number.

**Our reference** (`hands_check.SHELF`, the check's procedure from the
check's start, and `solutions.STOCK_APPROACH`, the walk there from the
shop's address; Evaluation.md §7): the frame, then the candle, each read off
its tag, taken from above, carried by sidesteps to its label, squared off
the label's face, set down from in front of the board and let go of, then
backed out before the arm goes home (never from over an edge, #736's item
9). Its bar, written before it flew: 24 of 32 draws over the tour, a fall
failing its try, each draw its own noise, on one pod, then 32 held out
sealed by the frozen commit. **It is met** by round 23's reference (frozen
at 64a1c201: round 22b's, with the upper set-down's pre-pose at most 0.35 m
ahead and a lower set-down aimed no nearer the robot's middle than 0.19 m,
on the rules of rounds 5-20 the SHELF's comment lists): beside round 20's
kept reference (6b6a1bf8) on one pod, a Xeon E5-2699 v4, 24 of 32 over the
tour (its 21) and 31 at the check (30); held out, on 32 draws sealed by
64a1c20, 25 over the tour (22) and 29 at the check (29) -- 109 passes of 128
against 102, no fall (one of round 20's). The bar's draws were read at every
keep since round 9, and the 0.19 was read off rows that hold them, so only
the sealed draws are independent; round 20's own held out 29 and 26 on two
earlier pools. SimNotes, "Stocking the shop's shelf", has what flying took.
Offered with round 23's reference on Ben's word of 2026-11-30, the stock put
into the served house with it: 37 minutes (three times the bar's slowest
pass, 723.5 s), 208 points, its row 11.928 Wh from the dearest station.

**Where its offer says it is** (#419; drafts for Ben, #736's stage 1 made
ready): the `shop_shelf` area (`places.json`), the mall's address and
directions that give the `shop` area's paragraph word for word, then the
labels by number on the back shelf's second and third boards, the cart
beside them on their left with the candle and the frame on it, and each
product's tag; the offer's sentence and its row name the back shelf, the
store's other shelf being the gondola down its middle (`test_shelf_job`).

**The practice's row: none departs** -- `shelf` is `shown: false`, paying 0,
as the checks' rows are; the job's row, `stock_shelf`, pays for its time and
is shown where the house offers it (`home.store`'s docstring has what
bringing the stock in moved).

**What it cannot grade**, beyond §6: whether the shelf looks right, and
anything but its two products: stock already on the shelf and "nothing
else moved" are facing's, #560's next store task.

**Stocked from the loading zone** (#761's stage 1, the full task's easy
mode; Ben's defaults of 2026-11-30): the same products and labels, the cart
standing in the loading zone 1.2 m in front of the rack on its south wall
(`counter.loading_set_out`, `store.set_outs` by kind), each product carried
about 11 m through the staff door. `stock_shelf_far` is graded by this
section's grader, unchanged -- it reads the products and the labels off the
world wherever the products began, pinned so (`test_loading.py`) -- and
OFFERED on Ben's word of 2026-12-07 (before the practice arms #761's
acceptance put first), last in the house's rotation. The rack's pair of
tags (85 on the left, 86 on the right as one faces them, on its back
between its two highest boards at the areas' 1.15 m) is in the served
house with it (`store.LOADING`), which moved the geometry's fingerprint at
that deploy. Its own directions (`places.json`'s `byKind`) and its
sentence (#761's) are drafts for Ben; it pays 248 for its 44 minutes
(`tasks.FAR_MINUTES`: three times its bar's slowest pass, 869 s), and the
shop's one shelf takes one of its two kinds' jobs at a time. Our reference
(`solutions.FAR`, `FAR_LIBRARY`): #736's walk to the cart, the rack's tag
found there after the shop's (each find round the job's address), then
#736's own trip but the frame gripped 2.5 cm above its middle, a pick's
unread tag stepped back from and each set-down aimed across its measured
drift, its carry a walk off tag 85 -- first to a point clear
of the shelf's north-west corner, then to 0.75 m out of the shelf in front
of the label -- and the walk back, the candle brought across by #736's
`side`. SimNotes, "Stocking the shop's shelf from the loading zone", has
what flying took; its bar, written before it flew: 24 of 32 over the tour,
a fall failing the try, on one pod, then 32 sealed by its frozen commit --
read on 37c227d0 (a Xeon E7-8890 v4): 25 and 27 of 32, no fall (met).

## 14. Clear a table (issue #757, #560's bussing task)

The restaurant's bussing task, easy mode (#757's nine calls, Ben's defaults
of 2026-11-30): table 0's place after a meal -- two plates, the cup and the
fork used, a drink can and a crumpled napkin among them -- cleared into a
tray on the table to the place's left (the dishes) and a bin on the floor
beyond the table's south-east corner (the trash) (`challenge/clear.py`; what
the meal leaves, the tray and the bin `activity/clearing.py`, put away and
set out by `home/restaurant.py`; the set-out `counter.clear_set_out`). Tags
first (the perception ladder's first rung): the second plate wears 94, the
can 95 and the napkin 96 on their tops, the tray 98 on its floor and the bin
99 on the side facing the place; 97 is kept for the folded napkin, a round
of its own, and clearing several tables starts at 100.

**The criteria**, #757's as drafted, written before any procedure flew
them, in the TRAY's frame and the BIN's, off their true poses: (1) 5 s after
the call every piece of trash rests in the bin (its middle inside the bin's
walls, its lowest point under the bin's rim, any way up) and every dish in
the tray (its middle inside the tray's walls, its lowest point under its
30 mm rim); the plates stacked, one flat on the tray's floor (within 4 mm
and 10 deg) and the other flat on its rim, their middles within 3 cm; the
cup upright within 10 deg; (2) no dish nothing of the robot touched ever
came down faster than 0.5 m/s -- the table's line and its watch -- while
trash may be let fall into its bin; (3) nothing of the robot touches a
piece, the tray or the bin during the hold; (4) in time; (5) no fall, the
lid's (6). Said beside, gating nothing: each piece's distance from its
container's middle at the call and after the hold, how high each was
lifted, the stack's offset and the body's worst tilt.

**Its reason names every piece at fault** as the table's does (§12): once,
by its first fault in the criteria's order -- a dish's drop, where it ended
("the can ended 44 cm from the bin's middle, 24.8 cm past its walls"), how
far over its container's rim, the stack, the cup's tilt -- each rule said
once over the pieces it names, each reading against its line as
`lid.against` prints it (#737).

**A dish on the stacked plates is over the rim** -- the upper plate's floor
is 33 mm up, the rim 30 -- so the tray is 0.34 m deep and 0.28 across
inside, the stack and the cup and the fork on its floor beside it. Whether a
dish resting on the stack counts as in the tray is Ben's question (#757's
stage 1); the criterion stands as drafted until he answers.

**The layout is a draft for Ben** (#757's stage 1): #757's own does not
fit. The tray stands in the band C2a measured (its middle 0.46 m ahead of
the soles and 0.18-0.24 m left, where the left hand set a plate taken 6 cm
right of the line into it 12 of 12), and there the fork's laid spot, its
head toward the card, reaches 0.295 m into the table under the tray's near
wall, and a plate on the place's line put the outer jaw of its wall's grip
on the tray's wall (28 N). So the used plate lies 6 cm right of the line, as
C2a's did, and the rest on the right half, apart at a draw's worst
(`test_clear.py` reads 32 draws): the second plate beside the first, the
crumpled napkin left in its well, the fork beyond the plates, the cup beyond
the second plate and the can at the table's right edge. ⚠ The tray was then
moved to fit what our reference can do (stage 1's round 4): 0.28 m across,
not 0.30, and its middle 1 cm further left, where its right wall stands 2 cm
further from the plate's rim -- the plate's wall grip pinched the tray's wall
there. That change is a draft for Ben beside the layout before it, never the
task's own.

**Our reference** (`solutions.CLEAR`: the table's walk to the place, its
last step taken in two past 0.45 m, then `clear_table`) and **its bar**,
written before any reference flight (#757, "The offline bar"): 24 of 32
draws over the tour, a fall failing the try, each draw its own noise,
masses, frictions and places, on one pod; then 32 draws sealed by the frozen
commit, read once. **Met** (A14's four rounds, the loop of 11-30), by
round 11's reference with C2's second close of the napkin (its arm N) and
three levers more: each offset it reads against the card turned by the
stance's turn since that look, the napkin aimed 1.1 cm to the robot's left
of where it reads (C2's 2.5 cm further in taken off), and every step aside
first turned back square to the run's first look. On fresh dev draws round 11's passed 8 of 32 (A14's round 1) and this
one 28, no fall (round 3). Frozen as b63e47e1 and read once: 27 of 32 over
the tour and 25 of 32 sealed by b63e47e, no fall in the 64 -- the version
before its last lever, f1f1bf06, read 18 and 18 with a fall -- and 25 of 32
fresh draws more (round 4). The rounds, and what each miss was traced to
(10 of its 19 there the withdraw after plate 94's put), are SimNotes,
"Clearing a table".

**Under its bar on the release's code** (A20, loop-1207: the four fixes and
the offering composed, on one pod with `loop-staging` beside it): 23 of 32
over the tour (27 beside it) and 25 of 32 sealed by b63e47e (25), no fall.
Every pair that parts parts at the take's correction after the hover's look
reads nothing (#803: a planted reach's reckoned move is read as none, so the
aim is turned by the stance's turn alone, under 1 cm, which `go` does not
make). Two levers on that correction, each flown on 32 fresh draws against
the release's code, were no better (21 to 22, then 30 to 30).

**Met again with the can taken again** (the loop of 12-07's A23 and A24):
the can's descent from its hover, refused out of reach on 8 of the release's
code's 128 flights, lost the can in all 8; drawn back, stepped 7 cm right
and taken again from a fresh look (`solutions.CLEAR`'s `trash`; SimNotes,
"Clearing a table"), it passed 50 of 64 fresh draws where the release's
code passed 48, acting on 4, and frozen as ee75d20c and read once on one
pod: 26 of 32 over the tour and 26 of 32 sealed by ee75d20c, no fall, the
can taken again on 6 of the 64 and 3 of those passing. So its kind is
offered.

**The practice's row: none departs** -- `clear` is `shown: false`, paying 0,
as the checks' rows are; the job's row, `clear_table`, is paid for its time
as `set_table` is -- 169 for its 30 minutes (`tasks.CLEAR_MINUTES`: three
times its reference's slowest pass over the tour, 600 s) -- and shown where
the house offers it.

**Served** since its offering (Ben's word of 2026-12-07, before the practice
arms #757's acceptance put first): `restaurant.CLEAR_SERVED` is True, so the
served house has the second plate, the trash, the tray and the bin, put away
until its offer sets them out -- which moved the world's geometry
fingerprint, both robots' maps dropped at that deploy (Observatory.md, "One
job offered and one job's things served"). The table's offered kinds (five, §15's
the fifth) share its one target, so one stands at a time. ⚠ The bin's box, on the floor beyond
the table's south-east corner, is one more place no table offer is set down
into: a robot whose leg stands within 5 cm of it -- 0.1-1.0 m to the right
of where a lay begins, up to 0.3 m back -- holds every table kind's offer,
`set_table`'s too, until it moves (`restaurant.in_the_way`, asked before a
kind is picked; a hold that asks only the kind it offers is Ben's call).

**What it cannot grade**, beyond §6: the table's cleanliness beyond its
pieces (no crumbs or spills are modelled), and how neatly the tray is packed
beyond the stack.

## 15. Clear two tables (issue #758, #560's bussing task, its second rung)

#758's stage 1 (Ben's defaults of 2026-11-30, "all nine"): two places after a
meal -- table 0's at card 93 and table 1's at card 100, each a plate, a fork
and a drink can -- cleared into one bus tray on table 1 (the dishes) and one
bin on the floor in the aisle behind table 1's place (the trash)
(`challenge/clears.py`; table 1's place, the bus tray and the bin
`activity/clearing.py`, put away and set out by `home/restaurant.py`; the
set-out `counter.tables_set_out`, table 0's place #757's own draw and table 1's
a stream of its own). Tags first: table 1's card wears 100 and its plate,
fork and can 102, 104 and 105; the bus tray 98 on a flag past its far side
(on its floor, a plate stacked over it would hide it) and the bin 99, #757's
tray and bin numbers, never set out with #757's. The cups are a round of
their own (Ben's call 7): 103 is kept for table 1's, and 101 for a third
table's card.

**The criteria**, written before any procedure flew them, in the BUS TRAY's
frame and the BIN's, off their true poses, as §14's: (1) 5 s after the call
every can rests in the bin and every dish in the bus tray, its middle inside
the walls and its lowest point under the rim; (2) the plates one stack, the
lowest flat on the tray's floor (4 mm, 10 deg) and the other flat on its
rim, their middles within 3 cm; (3) no dish nothing of the robot touched
ever came down faster than 0.5 m/s, while a can may be let fall into the
bin; (4) nothing of the robot touches a piece, the tray or the bin during the
hold; (5) in time; (6) no fall. The reason names every piece at fault once,
by its place's card and its own tag ("the plate at card 100 (tag 102)"), as
§14's does.

**The layout is a draft for Ben** (#758's stage 1): table 1's south chair
goes at load (a robot clearing table 1's place stands where it was), the bus
tray stands on table 1's corner nearer table 0, put to from the 1.40 m
between the two tables, and the bin in the aisle behind table 1's place,
about (23.1, -12.9), where a walk from either place reaches it without
passing the other robot's way to the pass.

**Our reference** (`solutions.TABLES`: #757's walk to card 93's place, then
`clear_table_0` and `clear_table_1`, which call `go`, `take`, `can`, `put` and
`back` from its library -- eight entries in all, each under the
3,000-character cap) clears the places one piece a trip, table 0's then table
1's -- the can into the bin, then the fork and the plate into the bus tray,
the second plate onto the first -- each take aimed off looks at the card and
the piece, each put off a look at the tray's flag or the bin's tag. **Its
bar**, written before any reference flight (#758's stage 1): 24 of 32 draws
over the tour, a fall failing the try, each draw its own noise, masses,
frictions and places, on one pod; then 32 draws sealed by the frozen commit,
read once. **Met on loop-1207's candidate** (C15, before #796's find
order): frozen on it (d8645991) as 5c0b96f8 and read once, 26 of 32 over the
tour and 27 of 32 sealed by 5c0b96f, no fall in the 64 -- with one change
from the reference first frozen (fbd2c412, A16's five rounds: 24 and 23, the
sealed half one short; on the candidate's code 23 and 24): a can whose
descent is refused nearer than 0.45 m is taken once more, the hand withdrawn,
a step back to 0.45 m (6 cm at least) and a look again (`TABLES_CAN`; it took
five of the 64's cans). Its 11 failed flights: table 1's fork in 8 (dropped
in 5, never lifted in 3), table 0's fork never lifted 1, table 1's plate
never lifted 2 (one beside a fork dropped), the stack 4.1 cm off 1. Table 1's
fork turns where its head drags along table 1's north chair in the tray's
steps and the put's reach (C18's break test); a put moved off the chair lost
more than it saved. The rounds, and what each miss was traced to, are
SimNotes, "Clearing two tables".

**The practice's row: none departs** -- `clears` is `shown: false`, paying 0;
the job's row, `clear_tables`, is paid for its time as `set_table` is -- 203
for its 36 minutes (`tasks.TABLES_MINUTES`: three times its first bar's
slowest pass, 701.74 s, rounded up; 686.03 s on loop-1207's candidate, 35
by that rule: Ben's to round) -- and shown where a house offers it; its energy is
25.235 Wh, the dearest of eighteen honest readings (each station at six
draws, at 0c94a270): the house's, draw 15 (`estimate_wh` 25.24) -- the
dearest job, past the kitchen shelf's 25.164, and still inside the tests' 50
Wh pack with the reserve (44.735 of the 45.0 it charges to).

**Served and offered** (on Ben's word, at the release that offers it):
`restaurant.TABLES_SERVED` is True, so the served house has table 1's place
-- its card, plate, fork and can -- and the bus tray, put away while no offer
sets them out, and table 1's south chair is taken away, which moved the
world's geometry fingerprint (987ea35b to ce20088c, the pair's 8c54979b to
ac8154de), both robots' maps dropped at that deploy (Observatory.md, "Two
tables cleared offered"). The bin and table 0's can are #757's, served with
its things (§14, `restaurant.CLEAR_SERVED`). `clear_tables` stands before
the shop's shelf in the house's rotation, and the table's kinds share its one
target, so one stands at a time. ⚠ Its things hold the table's offers as
§14's bin does (`restaurant.in_the_way`): a robot with a part within 5 cm of
table 1's place, of the bus tray's box on table 1's north-west corner or of
the bin's in the aisle -- about (23.1, -12.9), 0.34 m square, up to 0.45 m --
holds every table kind's offer until it moves.

**What it cannot grade**, beyond §6: the tables' cleanliness beyond their
pieces, and how the tray is packed beyond the stack.

## 16. A checkout at the store (issue #764, #560's checkout task)

Ben's task of 2026-11-26 ("a checkout, where a robot scans the items being
bought"), easy mode, on his ten defaults of 2026-11-30: the store's candle
and desk frame -- bodies of the checkout's own, #736's drawings
(`stock.CHECKOUT_BODIES`) -- waiting on the shop's checkout counter's near
edge at its left end as one faces it; each taken, its barcode held to the
scanner's window until the scanner reads it, and set upright on the bagging
mat at the counter's right end (`challenge/checkout.py`; the scanner
`activity/scanner.py`; the counter's things `home/checkout.py`; the set-out
`counter.checkout_set_out`). Tags: 87 and 88 a pair on the counter's face,
89 under the scanner's window, 200 on the mat's far right corner (face-up
and put away between jobs, so no place a `find` names: `spot` reads it),
and the products' own, 201 on the candle's top and 202 on the frame's face
-- where and as large as the shelf's stock wears its 76 and 77, ids of
their own so that a look beside a stocking job's set-out tells the two
jobs' things apart (#764's review).

**The scanner is a part, read as the part reads**: a Zebra DS9308-SR
presentation imager, its sheet's numbers (a 52 x 33 deg field, a 13 mil
UPC-A read out to 22.4 cm, skew and pitch +-60 deg, the same symbol again
only once out of view 0.5 s, a different one 0.1 s after the last decode)
and two of ours (checked 30 times a second; the field's apex at the
window's middle). A code -- a UPC-A label printed as DATA on the product's
face (`stock.codes`: four times round the candle's side, once on the
frame's back over its strut), no geom -- is read once every point of a copy
is in the field and in reach, its face within 60 deg of the window, and
every point seen by one `mj_ray` from the window, held two checks running.
A product's copies are ONE symbol: turned in view it is read once.

**The criteria**, written before any procedure flew them, in the mat's frame
off its true pose: (1) READ ONCE -- from the attempt's start to the hold's
end, the scanner read each product's code exactly once, a code never read
failing and one read twice failing too (a real register charges twice);
(2) BAGGED -- 5 s after the call each product rests on the mat, its middle
at least 2 cm inside the mat's edges, its bottom within 4 mm of the mat's
top, upright within 10 deg (the frame as its strut stands it); (3) set
down, never dropped (the table's 0.5 m/s line and its watch); (4) let go;
(5) in time; (6) no fall, the lid's. Said beside, gating nothing: each
product's reads and their times, how far each was lifted, where it ended on
the mat and its tilt, and the body's worst tilt. **Its reason names every
product at fault**, once, by its first fault in the criteria's order -- its
reads, its drop, where it ended, how it stands -- as the shelf's does.

**How the robot knows a read** (#764's call 3a): the store's register tells
it over the network, `register.lines` -- the lines this sale holds, one a
read -- a reading its procedures read where a world has the checkout, never
where anything is. Its words are a draft for Ben, in the served prompt since
the job is offered. Its sale begins when an offer sets the items out, the
grade's count at the claim, as every hand job's measure does: a code read
between the two is on the register and not in the grade (#764's review,
left for its next stage).

**Offered** on Ben's word of 2026-12-13, once its reference met both
halves of its bar at d290c68e (the loop of 12-12's A36): 25 of 32 over the
tour (2 falls) and 25 of 32 on 32 draws sealed by that head (4 falls), each
half needing 24. Its things are in the served house (`checkout.SERVED`),
which moved the geometry's fingerprint, and its counter is a target of its
own. Its sentence and its directions (`places.json`'s `shop_checkout`) are
drafts for Ben.

**The practice's row: none departs** -- `checkout` is `shown: false`, paying
0, as the checks' rows are; the job's row, `check_out`, is paid for its time
as `set_table` is -- 225 for its 40 minutes (`tasks.CHECKOUT_MINUTES`: three
times its reference's slowest pass over the tour, 789.3 s) -- and shown where
the house offers it. A job never shares its check's row: one row cannot be
paid and unpaid at once (`tests/test_hand_jobs.py`).

**What it cannot grade**, beyond §6: whether a read came from the robot's
presentation or from a product passed through the window's field (a read is
a read, as at a real register) -- so no set-out reads anything where its
products wait or where they go (a test) -- and whether a bag is packed well.
