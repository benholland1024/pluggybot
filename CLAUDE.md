# PluggyBot — notes for Claude

A simulated, hardware-honest robot and the autonomous agent that lives in it.
**The project is agent-autonomy research, not a product**: the mission and
the six qualities the agent is meant to maximise are in `docs/PluggyPlan.md`
§ "What this project is for" — provisional wording, settled direction.
**#465 holds the order of work** (its "The next stretch") **and the
decisions**; #375, the quadruped pivot, is history. **The body is the
humanoid** (#507, `humanoid/`), a pair deployed in the house since #559's
stage 4 (`home_humanoid`, below). The ~10 kg quadruped before it was
deleted in #559's stage 5 (the tag `quadruped-final` is the last commit
that runs it), as #376's stage C deleted the wheeled rover (`rover-final`).
Before doing anything, read the doc that owns what you are about to touch:

| doc | what it holds | read it BEFORE |
|---|---|---|
| `docs/PluggyPlan.md` | the mission and the six qualities, status, architecture | anything |
| `docs/SimNotes.md` | simulation lessons, each ending in what is true now | touching `models/` or contact/actuator params |
| `docs/Parts.md` | locked hardware decisions and the sim parameters they feed | changing a part or its parameter |
| `docs/ActivityPattern.md` | adding an ACTIVITY (a mechanism that owns world state): sensed criteria, hysteresis + latching, pre-allocated geom/mocap toggles, telemetry | building a puzzle, mechanism or gardening step |
| `docs/TaskPattern.md` | adding a TASK KIND (a job offer): the honesty rule, the perception ladder, code-side grading, how tasks, errands and activities compose — fold any gap back in | adding a task kind or touching `economy/tasks.py`, `scoring.py` or `cadence.py` |
| `docs/Challenges.md` | grading a job nobody wrote a scorer for: a predicate written BEFORE the robot sees it, through `scoring.py`'s chain, with a hold; what it cannot grade | adding a challenge, touching `challenge/`, or reaching for an LLM judge |
| `docs/Hands.md` | the humanoid's manipulation vocabulary: what was studied, the principles, the verbs (meaning, report, failure, what each is built from), the force move, the capability check and the migration from #493's verbs | touching `HANDS_VERBS`, `humanoid/reach.py`'s moves, or a hands check |
| `docs/Overseer.md` | the mind: its place in the loop and which rails each arm keeps, the vocabulary, the standing order and the event map, what it cannot do, the fallbacks, memory, money, visitors | touching `mind/`, the decision vocabulary, or what the model is shown |
| `docs/Testing.md` | pinning a rule without paying for a mission: the three kinds of test, the cheap levers, how to measure | writing a test that flies anything |
| `docs/Observatory.md` | the deployed world's PERIODS: what was running while the rows were written, opened by the PR that changes the deployed design | reading the observatory or changing what is deployed |
| `docs/Evaluation.md` | measurement: the arms, the six qualities and their shapes, capability's per-task record, the observatory and how it is read, what silently invalidates a number, what death costs | adding a metric, changing an arm, or concluding anything from the observatory |
| `docs/Webserver.md`, `protocol/README.md` | the served process, the stream and its versioning | touching `telemetry/`, `serve.py` or the wire |

## Working style

- Explain in prose, at the level of "a teammate catching up": name the
  concepts (running average, pinhole projection, convex decomposition) rather
  than assuming them, and say what a number means, not just what it is.
- Ben may still claim ML training runs, but Claude runs them by default now.
- Verify physics claims empirically (headless probes, filmstrip renders via
  offscreen Renderer) rather than by reasoning alone; it has won every time.
  When a result looks good, try to break it before believing it — the MSAA
  label bug, the stale-dataset contamination, and the spin-collision gap were
  all found this way, and two of them were hiding behind green metrics.
- Every debugged failure becomes a pytest assertion, and the assertion must be
  shown to fail without the fix — a regression test that cannot fail is décor.
  **And it is written as cheaply as it can be while still failing for the
  right reason** (Ben, 2026-09-12): pin the RULE — the inequality, the branch
  order, the one line of wiring — with a fake press, a stubbed drive, a direct
  call; an integration of the loop's bookkeeping is a day on the stub
  (`stub_life`); fly a whole mission only when the claim is genuinely about
  PHYSICS, and then stop it on the claim (`stop_when`). A flown proof whose
  rule is already pinned may go behind `--endurance` — with Ben's approval,
  below.
- ⚠ **THE TEST SUITE HAS A BUDGET, AND EXCEEDING IT NEEDS BEN'S EXPLICIT
  APPROVAL.** The full suite is **0:52** (2026-10-31, #559 stage 5: 1:09-1:19
  before it, interleaved on one machine — the quadruped's tests left with
  it; 0:43 on 2026-10-06's quieter machine, #473; 7:29 with the rover, #376
  stage C). Any
  change to testing that would take it past **10 minutes on a quiet machine, or 15 on a
  busy one**, must be stated as such in the PR — the number, the test, and why
  it cannot be cheaper — and approved by Ben personally before it merges. ⚠
  **THE BUDGET HAS NO OUTSIDE** (Ben, 2026-09-29): a test the default run
  does not run is still testing, and leaving the default run is no way under
  the budget. ADDING one — a flight behind `--endurance`, or any skip, gate,
  marker or job that leaves a test out — or MOVING a test out of the default
  run needs Ben's explicit approval in the PR, however short it is, stating
  how long it takes (wall, `-n0`) and why it is necessary: why no test in the
  default run can make its claim. The approved set is `APPROVED_FLIGHTS`
  (`tests/test_endurance.py`), each with its time and its reason; the suite
  fails on a flight not on it, on a test that skips itself, and on an
  `addopts` that deselects. Reducing suite time is a project priority: the
  suite was slowing development
  considerably at 18 minutes, and it gets there one reasonable-looking mission
  test at a time. Do not rely on full runs where a fast test settles the
  claim.
- **An inline comment states a constraint the code cannot show. Anything that
  is a story goes to `docs/`, with a one-line pointer left behind** (issue
  #51). Prose in a `.py` is loaded every time anything reads that file,
  relevant or not; a doc is loaded when the task calls for it. So a measured
  number with its failure mode attached belongs at the constant — that is 60 %
  of the comments here and they are why nobody "fixes" something deliberate —
  while the narrative of how it was found belongs in SimNotes,
  ActivityPattern, TaskPattern, Overseer or `protocol/README.md`. ⚠
  **Placement was the first problem; length is the second** (Ben, 2026-09-11).
  This project is mostly written by agents, and agents do not delete: each one
  documents everything interesting about its own task, including what has
  since stopped being true. So a short why-comment stays and a measured number
  stays at its constant — but a detail that is no longer relevant is DELETED,
  not kept for the record; git history is the record. A narrative of how
  something was found, once the thing has moved on, becomes one sentence of
  what is true now. When two docs tell one story the better one keeps it and
  the other gets a one-line pointer. Shorter is the goal wherever nothing true
  is lost.
- **This file carries constraints, not stories.** A bullet here is what an
  agent must not break, the number behind it, and where the story lives,
  because every session loads this file whole. When a change makes a bullet
  false, fix the bullet in the same PR.

## Commands

### Tests

- **The suite runs in PARALLEL by default** (`addopts = "-n auto --dist
  worksteal"`, pytest-xdist). `-n0` runs in-process: a single test, `--pdb`,
  readable live output. Scaling is ~1.8×, not 6×, because the mission tests
  contend for memory bandwidth, and the floor is the LONGEST SINGLE TEST, so
  the lever is shortening the long poles; reordering the collection
  longest-first did NOT help (issue #158). Only sim-seconds count.
- **While iterating:** `MUJOCO_GL=egl uv run pytest -q -m "not slow"`.
  **Before calling any work done: the FULL suite**, `MUJOCO_GL=egl uv run
  pytest -q` — and if your change makes it slower, the budget above applies.
  Run it while iterating whenever the change touches what a whole mission
  exercises: `models/` or a world generator (`home.world`,
  `humanoid/world.py`) · contact or actuator params · `humanoid/` ·
  `navigator.py` / `behavior/navigation.py` · the charging station
  (`activity/station.py`, `humanoid/charge.py`) · the telemetry frame
  format or `protocol/` fixtures. The two costliest bugs in this repo (a
  frame-relative verdict, a sign on the return travel) were invisible to every
  cheaper test. Start it in the background and write the commit message while
  it runs. ⚠ Wall-clock tracks the MACHINE, not the repo (one mission test has
  read 157 s and 369 s on different days): before believing a slower suite,
  time ONE unchanged physics test `-n0` on both sides, INTERLEAVED — never as
  two blocks.
  `test_vectorized_update_is_5x_faster` reads under its 5× bar under load
  (6.8–7.1× quiet); `process_time` is NOT the fix. ⚠ Mission runtimes are
  EMERGENT: a world change reshuffles the whole trajectory, so a slower suite
  is not by itself a regression.
- **The suite renders on EGL unless the environment names a backend**
  (`tests/conftest.py`, #440; unset is GLFW, which needs a display), and its
  last line names the RASTERISER that drew: what a camera test measures is
  the device's, never the backend's — EGL is a GPU on one box and llvmpipe
  on another.
- **The suite's files are IN MEMORY where `/dev/shm` has room**
  (`tests/conftest.py`, #473; a `TMPDIR` already set wins): a memory store a
  test leaves behind is closed by the collector wherever it next runs, and
  on a spinning `/tmp` its fsync stalled that test 0.4–4 s, 29–39 s of worker
  time a run. ⚠ A test that TIMES code turns the collector off for the timed
  part, as `timeit` does, and pins it (`test_scan_match.py`).
- **`slow` means EXPENSIVE *AND* UNABLE TO CATCH A REGRESSION WHILE YOU
  ITERATE** — the rule is written out in `pyproject.toml`. Whole-mission runs
  qualify; so do PREMISE-PINNING tests (which bypass a fix and assert the old
  defect still reproduces). A test that calls the real code and asserts it
  declines is not slow, whatever it costs. **Shorten before you mark.**
- **A mission test ENDS WHEN ITS CLAIM IS SETTLED**, not when its budget runs
  out — `HubLifecycle.stop_when` is where the rules live.
- **Behind `--endurance` is PHYSICS no fast test can make, approved by Ben,
  and a flight flies only when a change touches what it guards** (issues
  #158, #380; `tests/conftest.py`, `tests/test_endurance.py`). The loop's
  bookkeeping — the mind, the economy, the record, the wire — is a day on the
  stub in the default run. A flight's rule is pinned fast (name the pin in
  the comment above the mark); it is `slow`; it names the paths its claim
  stands on, `@pytest.mark.endurance(when=(...))`; and it is in
  `APPROVED_FLIGHTS` with its time and its reason, because the budget has no
  outside (above). **Before calling work done:** `MUJOCO_GL=egl uv run
  pytest -q --endurance-changed -m endurance` flies exactly the flights your
  branch touches — usually none, when it costs a collection. There is no
  "before a release" beyond that; `--endurance` flies every one,
  deliberately. ⚠ A `when` path must exist (a rename fails the fence), and
  `lifecycle.py` is in none: its rules are pinned on the stub. ⚠ A flag, not
  `-m 'not endurance'` in `addopts`: pytest keeps the LAST `-m`, so the
  everyday `-m "not slow"` would silently switch them back on. The decision
  behind it (Ben, 2026-09-12): while the design is moving, a generous pack is
  ASSUMED to fund any single errand and a battery death costs a heart.
- Lint: `uv run ruff check src/ scripts/ tests/`

### Measurement (`docs/Evaluation.md` is the record and the rules)

- **The six qualities are SHAPES over ROWS** (issue #155, the sixth #265;
  Evaluation.md §3; `evaluation/qualities.py`, `scripts/qualities.py
  --observe`): one pure function per metric over the observatory's own
  columns, one adapter per source (`from_observe`; and `from_attempts`, a
  demo's record, feeding the per-task record alone, #493); a later source
  ADDS rows to a shape, never a second version of it. Four rules, each pinned in
  `tests/test_qualities.py`: nothing that must stay apart is summed; no mean;
  **absent is `None`, never 0**; never pooled across a build identity. ⚠ A
  reading of the observatory is NOT a result; it reports into the issue it
  informs. ⚠ `serves` IS NOT ON THE
  WIRE: the KEY is the test, and quality five's ratio off the observatory is
  `None`. ⚠ A test reads §3's shape table against `SHAPES` both ways: a row
  with no function fails. ⚠ Nothing in `economy/` imports `evaluation`. ⚠
  **The sixth quality is NOT time alive** — five shapes read together
  (Evaluation.md §3's table), `idling` BESIDE deaths in `QUALITIES` because
  high idling with low deaths is the failure mode; hearts bought for oneself
  come off the `HEART_BOUGHT` / `HEART_REFUSED` narration, a two-repo contract
  pinned in `tests/test_hearts.py`. ⚠ THE
  PROMPT DOES NOT CHANGE FOR IT (a test reads every rule for the word): a
  quality is what we measure, never what the robot is asked to maximise for
  us.
- **A demo's attempt is one try from a FRESH set-out, graded by the world**
  (#493 stage 1; `evaluation/attempts.py`, the kit; `challenge/lid.py`;
  Evaluation.md §4, Challenges.md §9): a task is data (`Task`: chest, body,
  mount, grader), every attempt builds its set-out anew and a reset is the
  world's help, counted on the row; the call is where the skill ended or
  its budget did; one verdict through `scoring.evaluate`, a row of the
  record an attempt, the skill's own word beside it and never read; an
  attempt that raises or whose world MuJoCo reset (`Unstable`) has no
  verdict, its task kept and unflown from there. ⚠ A SKILL IS HANDED THE
  BODY, never the world (the chest's truth is the harness's). ⚠ THE DEMOS'
  ROWS ARE `shown: false` and pay 0 (`TaskReward.shown`: the lid's, and
  #525's drawer, door and place): a mind with a library sees every other
  challenge row, and these would change the deployed prompt. ⚠ A FALL
  FAILS THE TRY (Ben, 2026-10-25, #544; it was lost time from 10-17, and
  learned skills fell to open a door): every grader's criterion, a fall
  the body's own watch counted (`Body.falls`; the humanoid's is its trunk
  35 deg off the posture its legs hold and off upright both, so a bow is
  none, #520, #724) from the
  attempt's start to the hold's end, said FIRST in the verdict
  (`lid.judged`) and stated in the job the robot is told (`practice.JOBS`).
  The job is the lid inside the TASK's time limit, the budget
  (`attempts.LIMIT_S`, the grader's `limitS`: 3x the humanoid reference's
  slowest pass at 0f98e24, 68 s); its tilt is recorded, the body's to say
  -- the grader names no part. It imports nothing of the chest's: everything loads
  `scoring`. ⚠ Held-out chests start at `HELD_OUT_FROM` (1,000,000), drawn
  by the frozen commit's first seven hex digits (`seed_of`; a pod's
  `COMMIT` file, a dirty tree refused), and a reading says what it
  flatters (`FLATTERS`) and that it is weaker than a sealed pool.
- **`CALL_TIMEOUT_S` is 600 s, STREAMED, and is a patience budget**
  (issues #117, #604 and its follow-up; 600 since 11-22, Ben's call:
  quality before speed; Overseer.md §6 "Streamed" and "The deadline"): a
  decision lost to a clock is the one failure that is purely ours. The
  robots' calls stream (`llm.deadline_fetch`, held to the deadline in all):
  not streamed, none outlived the router's gateway (a 504 at 120 s of
  silence; #604's 115), and novita held its answers to the end.
  ⚠ A LONG THINK IS SPENT STANDING STILL (~93 W, the world going on; 600 s
  is 15.5 Wh, 80 % of the reserve) and comes out of the 1800 s between asks
  (`UNMINDED_AFTER_S`, stamped at the ask) and out of a held job's minutes
  (the cube's 9 and the table's 14 were not moved with it).
  ⚠ A stream silent for `llm.STREAM_SILENCE_S` (115) ends there, and no read
  waits past the deadline (a worker still reading makes the next decision
  `busy`). `INTERRUPT_TIMEOUT_S` (115) is the interrupt's own, never the
  decision's; `ESCALATE_TIMEOUT_S` (720) is an ordering above it;
  `llm.LOCAL_TIMEOUT_S` is a FLOOR (a 27.3 s cold load).
  ⚠ The token budget is sized to it: one moves with the other
  (`MAX_TOKENS_AUTONOMOUS`, below: at 112 tokens a second it comes back
  inside the deadline and fills more than half of it; why, Overseer.md §6
  "The deadline doubled"). ⚠
  `scripts/overseer_probe.py --calls 50` under-measures a mission by about
  half: choose from the live robots' own turns, confirm with a flight.
- **A fallback's reason is FAILURE or POLICY, and the partition is ONE**
  (issues #117, #141): `overseer.POLICY_FALLBACKS` / `FAILURE_FALLBACKS` /
  `fallback_class` (`timeout`/`offline`/`garbled`/`cutoff`/`busy`/`no-client`
  are failures; `budget`/`idle-run`/`cooloff`/`scripted-mode`/`allowance`
  are the policy working), read by `decision_failed` rows and never
  re-derived. Adding a reason is additive, renaming one is breaking
  (two-repo contract). ⚠ `cutoff` is an answer whose tokens ran out before
  it was written (the response's `stop_reason`, and its text unparsed;
  #604), never `garbled`: read as "decision was not JSON: ''", both robots
  believed their JSON was refused. ⚠ A stream still being written at the
  deadline is `timeout` (`StillWriting`: it names who, and the robot is
  told its answer was still being written), and one that closed or failed
  mid-answer `offline` (`StreamClosed`); either, its count never come, is
  BOOKED AT AN ESTIMATE (`llm.CHARS_PER_TOKEN`), never free, and its row's
  tokens are null. Only with a wall: practice's streams are as they were.
  ⚠ A REFUSAL (an HTTP no, `llm.CallRefused`, its text the old line's) is
  `offline` WITH A CALL RECORD (#790's option 2): its status -- a stream's
  first-chunk error by its own code -- `Retry-After`, and whose no it was,
  that last off the wire (`overseer.CALL_OFF_WIRE`); a run's end counts a
  decision's and an interrupt's refusals by status and names their headers
  (`Usage.refusals`; an escalation's is not counted). ⚠ A
  record is evidence, never control: one that cannot be made is none, and
  the slot is published all the same (`_refused`).
- **Two arms: `scripted`, the loop with no mind, and `autonomous`, the one
  mind** (issues #115, #427; Evaluation.md §2). There is no control: what is
  measured is the observatory's rows. A mind takes THREE rails off —
  `HubLifecycle.autonomous` (a property, `overseer is not None`) is read by
  `needs_charge`, `_afford_next` and `claim_budget_wh` and by NOTHING else
  (`lifecycle.shown_offers` goes through `claim_budget_wh` too, #333) —
  `RULES` says so, and `model_state` drops the code-computed verdict
  (each offer's `claimable`) at PRESENTATION only — ⚠ the view narrows, the
  state does not (`order_runnable` reads `claimable`). ⚠ A0 hides the survival clock, or A0 and A1 are one run.
- ⚠ **NO SCRIPTED ROTATION IN A MIND, EVER — INCLUDING LIVE.** Every action
  originates with the LLM (a decision, a standing order, or an event-map row
  it configured); with no answer and no order the robot finishes what it is
  doing, runs what is queued, and IDLES — even if that ends in death. There
  is no `scripted()` to reach (a test asserts it). Evaluation.md §2.
- **The deployed world flies `autonomous`, both robots, origin `unseeded`**
  (issue #206), the humanoid pair since #559's stage 4 (`$PLUGGY_BODY`,
  the site's compose; a body is a period too, Observatory.md). Which arm is
  `serve.py --arm/--origin/--rung` (`$PLUGGY_ARM`
  / `$PLUGGY_ORIGIN` / `$PLUGGY_RUNG`), off ONE definition,
  `evaluation/arms.py`; `--overseer` alone is `autonomous`. A contradiction
  (`--overseer --arm scripted`), a rung on an arm with no ladder, or
  `guarded` is REFUSED; the header says what RAN (an arm whose overseer
  could not be built is a `scripted` day; `build.rung` is absent where
  there is no ladder). ⚠ **Changing the deployed arm is a decision, not a
  config change**: Evaluation.md §2 carries the argument and updates in the
  PR that moves it;
  `tests/test_webserver.py::test_the_deployed_pair_flies_autonomous_from_nothing_and_the_header_says_so`
  pins it. ⚠ The A1–A3 rungs and the capacity sweep are POSTPONED and may be
  scrapped.

### Demos and probes

Every script takes `--help`. `--view` watches live where it exists; most
save a filmstrip PNG named after the script.

| script | what it is for |
|---|---|
| `scripts/hub_lifecycle.py` | the mission, one humanoid in `home_humanoid`: explore, charge at its station, its queue (`--program PATH`, a JSON program or a `.procedure`; `--errand` is `none`), and once the queue is empty an overseer's choice; battery-driven. `--boards PATH`, `--tasks`, `--metabolism`, `--near-field`, `--overseer`, `--pack hosting`, `--record out.jsonl.gz` |
| `scripts/serve.py --endpoint ws://host:port` | the mission headless, paced to real time, streaming the protocol over an outbound WebSocket; the sim never blocks on the socket. `--free-run` measures the real-time multiple; `--pair` serves both robots; the world is `home` with the humanoid pair in it (`home_humanoid`, deployed since #559's stage 4; `--body`/`$PLUGGY_BODY` names the one body there is); `--world-state PATH` keeps the world and carries on from it (#345); `$PLUGGYWORLD_TOKEN` is the ingest secret (never a flag — `ps` is public). docs/Webserver.md |
| `scripts/ws_sink.py` | dummy sink for serve.py: counts, frame-gap stats, keyframe spacing; `--token` makes it refuse an unauthenticated publisher |
| `scripts/overseer_probe.py` | REAL LLM calls against a synthetic state: tokens, cost per sim-hour, cache hit rate, the latency distribution (`--calls N`). `--model org/name[:provider\|:cheapest]` measures a HuggingFace candidate (`$HF_TOKEN`, in the gitignored `.env`); `--deployed` measures the prompt the served humanoid pair sends and reports the ENERGY GATE (`report_energy` counts who took the unaffordable offer); `--prompt` prints it section by section with its sha; `--deployed --image JPEG` attaches a look's picture to every call (does the model, on its provider, take an image beside the schema? #541); `--max-tokens N`, `--escalate-to X --force-escalate`, `--tokens-only` (the Anthropic path's limits: Overseer.md §6) |
| `scripts/energy_spike.py` | what each errand COSTS, on an oversized pack; `--write` OVERWRITES `economy/energy.json`'s rows it measured, the explore's rate and the charge's watts among them, and its `measuredOn` note (never a kind no robot is offered, a job flown with its area forgotten or whose pack ran dry, or a run in a house it put the shop's stock or the loading zone's tags into), so a re-price is folded by hand, the dearer of two honest rows carried, `--reserve` measures the return-trip margin, `--actions` prices named acts: on the humanoid in `home_humanoid` (#559), its explore, its station's charge and its hand jobs (`open_drawer`, `open_door`, `place_cube`, `open_chest`, `set_table`, `set_table_pass`, `set_table_shelf`, `stock_shelf`, and `stock_shelf_far` in a house it puts the rack's tags into, 85 found round the cart's place, #761; each from the station, the area remembered -- the table's dishware set out to be found first, found again where a station's fix dropped it -- its reference flown), `--noise KEY` and `--draw K` a flight's noise and the job's draw. Re-run after anything that changes what an errand does |
| `scripts/grid_spike.py` | #558: what a robot's map costs as the world grows, at 1-4x today's cells (the bounds grown round the house), each scale its own process, through the humanoid's own code: each scan's, frame's and plan's work, the explore's mask and A*, the matcher's field, the wire's PNG, `world.npz`, memory, on #215's synthetic grid and the house laid by the robot's own senses; `--walks [SIM_S]` the humanoid pair walking #507's routes at each scale; `--scales`, `--repeat`, `--no-table`, `--out` |
| `scripts/determinism_spike.py` | is the world the same world twice? N scripted days hashed, first divergence attributed to GPU / decoder / raycast; `--pair` (`--fall-at`, `--drain-at`); `--compare DIR`; `--resume-at T` flies a day against one saved and carried on in a new process (#345), `--in-step` in a step's hooks as the keeper saves (#749), past what a restart ends and saying so (#780); `--no-economy`, `--sequential`, `--nthreads` |
| `scripts/make_way_spike.py` | #415 on two legs (#559): the humanoid pair in the house on true-floor maps, one robot resting standing in a doorway and the other walking through it, one process a scene: the walk's end, the step aside (how far, how long, why it stopped), touches and falls; `--before` nobody asks, `--finished` the resting robot's day is over, `--scene A,B`, `--drift`/`--drift-walker` a map laid off the world, `--standing S`, `--near-field` |
| `scripts/station_spike.py` | the humanoid's charging station (#559 stage 2; SimNotes "The humanoid's charging station"): `--approach [--n N] [--parallel P]` docked and unplugged or why not from seeded starts round the standoff, one process a trial; `--seats` started at 140 seats over what the seat check accepts: plugged in and unplugged or why not; `--lost [--n N]` a fresh robot 2 m out, its belief set 0.4-1 m wrong: the loop's charge path, its lost search and the fix; `--lost --far [--from near,house,street] [--n N] [--explore S]` its belief set 1-5 m and 5-20 deg wrong (#572), 2 m out, in the house's rooms and across the street, explored first or not, and how each charge ended (`--lost-table ROWS` its table again); `--reach` how far its head's camera and its colour imager read the station's tags, out of its face and off its axis, and the head's fit of the pair (#572 stage 3); `--hold [--seconds S]` plugged in: the charger's watts against what it draws, and how far the balancer's pull crept it in and turned it (#703); `--fall` shoved over plugged in: the breakaway, the plug home, the robot up; `--anatomy` #596's scene, the first robot's plug-in taken apart: each look's fit, the plug in the jaws, how the feet and the belief moved since the look, the hand and the plug at the port (every batch's rows say where each try let the plug go, `letGo`); `--walk-in [--explore 120,240]` explored, walked out to 8 places across the house on its own map, then the loop's own `go_charge`; `--view [plug\|fall\|lost]` in the viewer, looped (MUJOCO_GL unset), `--lost-from P --lost-off X,Y,DEG` the lost scene from elsewhere, the camera over the robot; `--strip [plug\|fall\|lost]` its filmstrip, `station_spike.png` (`_fall`, `_lost`); each trial its own noise by its scene and start (`trial_noise`), `--noise KEY` a draw again |
| `scripts/solve.py --feature drawer` | ladder A of #264 on the humanoid's hands (#559): a hand job (`--feature drawer\|door\|cube\|chest`: `open_drawer`, `open_door`, `place_cube`, `open_chest`) offered on the storeroom's counter, or `--feature table` (`set_table`) at the restaurant's table (#560) -- or `--feature pass` (`set_table_pass`: its place laid from the pass, #682's stage C) or `--feature kitchen` (`set_table_shelf`: laid from the kitchen's shelf) -- or `--feature shelf` (`stock_shelf`: the shop's shelf stocked from its cart, #736) or `--feature far` (`stock_shelf_far`, not offered: from the cart in the loading zone, #761; the rack's tags put into its own house) -- or `--feature clear` (`clear_table`, not offered: the place cleared into a tray and a bin, #757) --, its prop drawn (`--draw K`) and set out, claimed, the reference's procedures (`challenge/solutions.py`) run as the robot's, `done`, graded on the seam; a fresh humanoid on a fresh map from the station (`--from station\|store\|pass\|shelf\|cart`, or `tour`: flight k from the next of eight places across the house), `--n` draws a process each (`--jobs`, `--into DIR`), or `--held-out N` draws sealed by the frozen commit as the attempt kit seals them, each its own noise by its job, draw and start (`--noise KEY` a draw again), `--walker NPZ` another walking policy, `--view`, `--strip` (`--strip-out PATH`; the pick-ups as well as the place's put-downs for `--feature pass` and `kitchen`); filmstrip `solve.png` |
| `scripts/board_png.py` | a whiteboard's ink as a PNG from the boards state file or a recording. ⚠ +lat is the viewer's LEFT, as in the site's `surfaces/board.ts`; the test pins it because every figure the quadruped's pen drew is symmetric |
| `scripts/humanoid_spike.py` | the humanoid (#507; SimNotes "The humanoid body", "The humanoid stands, reaches and grasps", "The humanoid behind Body", "The humanoid walks", "The humanoid climbs, falls and gets up" and "One walker that sees the ground", Parts.md "The humanoid body"): `--view body` the body held up on a gantry in the house, each joint through its range, then the grippers; `--view stand` its standing policy shoved, crouching and bowing, `--view reach` a hand to a counter, a high shelf, a low shelf and the floor through `Body`, its get-up loaded, `--view grasp` a drawer's handle gripped and pulled, `--view pull` a locked handle pulled at `pull`'s most, 20 N, each way (#544), `--view bar` the `pull` verb on it at its most, back, up, forward and down (#547), `--view feel` 20 N staged at a held-out hand, what its arm and its whole body read (#547), `--view demo` the chest's knob on a counter found by its tag, reached and gripped through `Body`, `--view walk` living room to kitchen and back on its own map, `--view rough` the walker that sees the ground (not served) across doorsteps, paving, a slope and blocks, `--view stairs` it up the house's flight on its own map, round on the landing and down, `--view fall` shoved over three ways, its get-up taking each fall, `--view getup` up off its back, its front and its side, `--view jaws` our table reference flown to its fork's grip, then the fork shut on again from there at 40, 80 and 120 N, the jaws as before #628 and as built, `--view way_home` bowed at a counter, its arm sent home from where Luca's began at the cupboard's lever, home in the bow, then the stand (`--stand-at-once` as before #693: a jaw on the top, over backward) (`--strip SCENE` the filmstrip, `--record SCENE PATH [--gif]` its clip, #517: once through, headless, an MP4 at 1280x720 and 30 fps on the sim clock, the camera following the robot, the frames brightened after rendering and never the scene's light, a GIF 640 px wide beside it, drawn on EGL: osmesa took 1.3 s a frame; `--policy NPZ` another standing policy, `--getup-policy NPZ`); `--mass` beside the T2's published model, `--torque` held in our physics and the walking, the stairs and the get-up FLOWN, `--thermal`, `--energy`, `--sensors`; `--friction [--write]` its arm joints' and its waist's friction calibrated in free air beside the sheets', kept in `models/humanoid_friction.json`; `--lean [--write]` the live trunk against the statue a reach plans on -- the stand, each bow, an arm out, after a step, the table's plate (#627) -- its four states kept for `tests/test_reach_lean.py`; `--shove` the shoves it stands through, `--envelope` the reach flown floor to over the head, `--hold` a locked handle pulled harder, `--pulls` a hand pulling each of 14 ways at a counter's height until it falls, `--bar` the force move on the locked handle each way at 10 and 20 N (`--oracle` closed on its true force: the loop's floor), `--feel` what its arm and its whole body read of 20 N staged at the grip, still and swaying (#547), `--grips [A-B]` our table reference's three grips at its set-outs, each shut again from where it began at 10-120 N, the jaws as before #628 and as built (#628), `--handover [N]` the walk's hand-over at a standstill through `step` (#544), `--demo-table [N]` the demo's set-outs flown through `Body`, `--track` / `--rough [NPZ,...]` the served and any walker asked each command on a bare floor / over a doorstep, paving, a slope and blocks (one that sees the ground on its own map), `--odometry` the leg odometry against the truth, `--climb [NPZ]` flights of five at each riser up and down on the ideal scan and its own map, `--fall [NPZ]` shoved over six ways standing, limp or getting up (how far it reaches lying: the fallen disc's, #580; which of the head's parts struck and how fast, and whether the LIDAR itself did, #581), in five places in the house, at the storeroom's counter and laid along it and a wall (#679), and from each bow a reach takes (#520) (`--fall-watch S` the get-up's falls watched longer, `--fall-out JSON` every row; each get-up flown on past its stand as the mission flies it, a fall taken again, till #684's `stuck` clock settles -- its row says every get-up, the clock's verdict and where a body that died lay), `--fall-ends [NPZ]` where a get-up ends four falls, as it ends them and as it is handed them (the wall get-up's posed starts, `training/humanoid_train/getup_poses.json`, #679), `--speed [SIM_S]` the real-time multiple of one humanoid and a pair, the same walks in the house (`--profile`); filmstrip `humanoid_spike.png` |
| `scripts/attempts.py` | #493's harness: a skill tried at chests through the attempt protocol (`evaluation.attempts`) and graded by the lid's grader (`challenge/lid.py`), the humanoid's reference at its counter (`evaluation.opener`; `--body humanoid`, the one there is): `--chests A-B` (0-31), `--held-out N [--seed S]`, `--noise KEY` (a draw again, `robot` the robot's own), `--attempts N`, `--jobs`, `--into DIR` (`rows.jsonl`, a row an attempt), `--read DIR` the per-task record, `--drops` the drawn lids let fall (what the grader's lines were read off), `--view [K]` an attempt in the viewer, `--strip [K]` its filmstrip `attempts.png`, `--record PATH [--chest K]` the humanoid's attempt as the site replays it, a session's stream (#530: the fixture, its scene beside it) |
| `python -m pluggybot.session.host` | #530's session host, the process on the server a person's runs go to (`--endpoint ws://.../api/pluggyworld/sessions/host` or `$PLUGGY_SESSION_ENDPOINT`, `--record DIR` or `$PLUGGY_SESSION_RECORD`, the secret in `$PLUGGYWORLD_TOKEN`): one run at a time, each a child process (`python -m pluggybot.session.attempt`, the job on stdin) streaming to its seat's own path |
| `scripts/hands_check.py` | #525's capability check: our procedure in the hands' vocabulary for the lid, a drawer, a door's lever and a cube placed (`evaluation.hands_check`), and #560's table set (`--job table`) -- and #736's shelf stocked (`--job shelf`, flown only by name) --, flown at each job's set-outs and graded by its own grader, the bar (6 of 8) written first: `--job J,..`, `--set-outs A-B`, `--noise KEY` (a draw again, `robot` the robot's own), `--jobs`, `--into DIR`, `--read DIR`, `--source JOB` the procedure and its length against the cap, `--view JOB [K]` a flight in the viewer, `--strip JOB [K]` its filmstrip `hands_check.png`; JOB may be a scene (`hands_check.SCENES`): `until`, the lid's lift stopped on its hand's height (#554); `watch`, on where its watch puts the knob (stage 2); `table_rim30`, `table_rim30_t60`, the table's levers flown (#560 (c2)) |
| `scripts/practice.py` | #493's graded practice: the mind (`--model`, the deployed by default; `$HF_TOKEN`; `--effort low\|high\|max` how hard it thinks, each request's `reasoning_effort`, unset its provider's, a row saying which) writes the humanoid's procedure for the lid, tries it from a fresh set-out, is shown how it ran and the world's grade, and writes again, up to `--attempts` (5) a chest, a fresh robot a chest; the hands' vocabulary (#525; #493's `--pull`, `--verb-tests` and `--path` arms retired, `run.vocabulary` saying which a row flew); `--chests`, `--held-out N` (the frozen commit's seed), `--acquire A-B` the KEPT protocol (practice first, `--until`, `--max-chests`, `--give-up-after`; `--kept FILE` a record's library), `--early-stop` once the bar is out of reach (what the set-outs it kills in flight spent to `killed.jsonl`, off their journals of calls), `--notes` notes and a draft carried, `--no-measure` without the depth camera's `measure` (its own arm), `--unguarded` without a hand's move's stop condition (#554), `--unwatched` without `watch` (its stage 2), `--jobs`, `--into DIR`, `--no-picture`, `--read DIR` the per-task record and what the mind cost |
| `scripts/lidar_spike.py` | the head's LIDAR (#581; SimNotes "The 3D LIDAR on the head", "The band served" and "The sensor in the head"): `--hidden` what the robot's own body hides of a frame, standing and at each of the reach scene's holds, `--hidden --heights Z,...` standing, the head built round the unit with its rays' origin at each height (what a lower head costs); `--view head` the head built round it, close, turning (MUJOCO_GL unset), `--view rings` where its steepest rings meet the floor and where the rays its body hides would have, `--strip head` its filmstrip `lidar_head.png`, at eye level and from the site's 36 deg; `--cost [--poses N]` ms a frame in the house, the level ring, the cloud and the band beside a D435 frame; `--probe [--variants ring,band]` #572's static probe on its model (does a scan pin the heading at each outdoor point); `--view` a walk across the street, its map from its points laid flat, the band's returns red and the level ring's blue (MUJOCO_GL unset); `--strip` its filmstrip `lidar_spike.png`. The drift, station and speed instruments fly the band as served (#581's stage 2) |
| `scripts/humanoid_drift_spike.py` | #572's stage 2 (SimNotes "Where the humanoids get lost"): one humanoid flies the loop's explore, walks the loop's walks across the street to the storeroom and back, and charges; its belief against the truth, the error taken apart as it is made into the gyro's heading, what its hold at a standstill took off it (#593), the legs' position, the believed heading's, and the matcher's and the station's corrections, over the flight and by zone, beside the odometry alone and the legs alone; `--seed luca\|rowan\|K` the IMU's and joints' draws, `--start start\|hall`, `--explore S`, `--trips N`, `--rest S`, `--idle-at X,Y [--idle S]` stood idle there first, `--learned` its gyro's offset taken off its heading as a zero-rate update that had learned it would, `--no-charge`, `--out`; a get-up not stood in 20 s ends a flight `stuck`, its rows kept (`lifecycle.Stuck`: its lifecycle has no `stuck` death); `--table RUN.json ...` runs side by side and by zone; `--falls [--fall-explore S]` shoved over six ways after an explore, a process each: how far its get-up moved it and its belief, and the belief's error as it fell, as it stood and after (#572 stage 3), and its heading through the fall, its IMU's own apart (`imuTurn`; #690), `--fall-at lobby [--walking] [--shove-ns N]` in the research center's lobby, shoved mid-stride on the walk Luca fell on; `--asked walk\|stand\|reach\|getup\|charge\|step [--ask-s S]` (#690; SimNotes "One robot's interrupt asked, the other robot held") the pair, this robot at it while the other's interrupt is asked: whether its physics ran, its falls, its belief after, and when its routine ended (`doneT`: inside the ask since #692). The stage's other half is `station_spike.py --lost --far`. #593's two (SimNotes "A robot left standing when its run ends, and a heading held at a standstill"): `--still boot\|walk\|turn\|standup [--seconds S] [--hold-after S]` standing still after each (`standup`: a stand-up's warp), its matcher off and its gyro's offset the part's worst, its heading held and unheld against the truth; `--done [--no-wait] [--no-hold]` the pair, the second robot's day over first, its belief while it waits (the two switches the loop as it was before) |
| `scripts/step_spike.py` | what `step` does with a short ask and a small turn (#649; SimNotes, "Stepping toward the work"): the humanoid alone on a bare floor, from four stances (the boot, after a 12 cm step, after a reach withdrawn, after a turn), the verb's word and report beside what its soles truly did: `--walks` each ask ahead, back, left and right, 3-30 cm, `--turns` 1-90 deg both ways (`--noises N`, `--jobs`); `--view [walk\|turn]` in the viewer (MUJOCO_GL unset), `--strip [walk\|turn]` its filmstrip `step_spike.png` |
| `scripts/carry_spike.py` | carrying while walking, measured for #560's next task (SimNotes, "Carrying while walking, measured"): an arm posed holding the table's plate or cup, the legs handed to walk2 WITHOUT the served hand-over (`--served` the served one, which carries a held grip at its carry pose, #682), on a bare floor (`--house` the served house's shelf -> table 0 route): `--fly` cases (`none`, `empty`/`plate`/`cup` x `low`/`tray`/`out`/`close`, `both_out`, `both_low`, `empty_inside`, `plate_ref`/`cup_ref` the reference's own grip) over courses (the Navigator's walk and turns, `pass`, `route` the kitchen shelf -> table 0, `goto`/`goto_round` closed loop), `--draws`, `--jobs`; `--unseen` the held piece hidden from every cast, `--blind-arms` the walker shown its arms at rest, `--kg`, `--squeeze`, `--pinch-out M` a posed piece held M further out toward the fingertips (the cup's creep), `--walker NPZ` another walking policy (#682's `-Walk-Carry`); `--read`, `--poses`, `--view CASE:COURSE[:K]`, `--strip` (`carry_spike.png`) |
| `scripts/measure_spike.py` | what `measure` reads of each end of a top, against the truth (#636; SimNotes, "Where `measure` looks"): the verb's own code on the robot's own depth pictures at a check's set-outs (`--job`, `--set-outs`), from the reference's stance at the probe's windows or from viewpoints round it and a grid (`--poses all`), each end read checked by a ray straight down 2 cm past it (`lower`, `on`, `taller`) and each left out saying why; a row an end (`--out`) |
| `scripts/waist_spike.py` | #560's stage (c), a waist measured before it is built, on the robot's model of itself (SimNotes, "A waist, measured before it is built"): `none`, `pitch`, `yaw`, `pitch_yaw`, `yaw90` (`--candidates`; the yaw at +-90, #560 (c2)), each today's drawing with a waist put in at the pelvis's top, its zero pose today's body; a reach planned as `reach.plan` plans one, the waist's angles part of the posture, balanced again with the arm out, clear of the table and of its own parts, its torques held: `--bands` the table's, `--window` the stance window with our procedure's carry (the waist held, and in the arm's chain), `--envelope` the floor to over the head, `--across` the middle, `--alternatives` every posture at a dozen named reaches (the part's sizing), `--mass`, `--strip PNG` the statues at the table (`docs/figures/waist_table.png`), `--reposture` the plate's and the fork's carries with the posture changed on their way; `--all --jobs N --into DIR` (a batch: ~13 CPU-hours, on a pod, `training/pod.sh batch`), `--read DIR`, `--sample N`, `--check` |
| `scripts/putdown_spike.py` | #560's stage (c2), the table's put-downs measured before the waist is built (SimNotes, "The table's put-downs, measured before the waist is built"): each lever -- the grip (tilt, the jaws' way round, where the plate's wall is gripped, turned on its way), the path (lift, a `via` point), the hand (the other, a relay), the stance (nearer, back, turned), the layout -- on `none`, `yaw`, `yaw90` (waist_spike's candidates), its WINDOW across 1 cm apart by three measures of the carry: `one` posture and `repose` (waist_spike's, reproduced cell by cell by `--check`) and `served` (our verbs as the served reach makes them, its `HOLD_POSTURES`); `--list`, `--levers A,B`, `--pieces`, `--into DIR`, `--read DIR[,DIR]` (with the bar's summary), `--part I/N` (a pod's share: the whole set is ~33,000 stances, ~40 CPU-hours, half an hour on three 32-vCPU pods), `--models M,N` (those measures alone: a re-run of one), `--sample N` |

- **The body's training stack lives in `training/`, a uv project of its own** (#377, #507; `training/README.md`): the humanoid's tasks in `humanoid_train/` -- `Pluggy-Humanoid-Stand`, `-Walk`, `-Walk-Rough`, `-Walk-Seeing`, `-Walk-Seeing-Fine`, `-Stairs`, `-Getup`, `-Getup-Head`, `-Getup-Wall`, `-Getup-Wall-Mirror`, `-Getup-Wall2-Mirror` (posed where a get-up was seen to stand still, #679), `-Getup-Wall3-Mirror` (the served get-up's since #679, handing back to the standing policy as served: ⚠ a get-up trained never handing back stood where the standing policy could not keep it, and one paid for a stand either side of the hand-back learned to stand just outside it), `-Walk-Carry` (#682, not served) -- registered and exported by `quad_train`'s one entry point (`python -m quad_train.train <task>`; `python -m quad_train.export ... --task`, which records the joints it drives and their gains; ⚠ a policy is exported SEEING the joints its task's actor names (`export.seen_joints`; a get-up the ones it drives): mjlab lists every joint of the body, and since the waist the served runtime built a get-up 80 inputs for its 78, #679; the quadruped's tasks are at `quadruped-final`): mjlab 1.5.x (it pins `mujoco ~=3.10.0`, the served sim's), reading the body from `models/humanoid.{xml,json}` (`python -m pluggybot.humanoid.model` writes both; mjlab caps numpy below pluggybot's, so the two never share an environment). ⚠ Running a policy loads none of torch, jax, warp, onnx or mjlab: it reaches the served sim as an `.npz` that `quad_train.export` checks against its ONNX before writing (or, for a checkpoint before a run's last save, whose ONNX mjlab does not keep, `quad_train.from_checkpoint`: the served get-up's, its arrays `export`'s of its checkpoint's ONNX to 0.0, #679), run by `humanoid/policy.py` in numpy. ⚠ The joint DRIVERS are MuJoCo's position-mode `dcmotor` (#385), the PD and the envelope in C, commanded as the RobStrides' FOC drivers are in MIT mode (`humanoid/drivers.py`): every command carries its gains — a policy's are its own, an arm's the default gains scaled by `ARM_GAIN_SCALE` and the waist's by `WAIST_GAIN_SCALE`, `limp()` holds nothing — so the policies and the arms share one body. The default gains are ONE definition, `actuator.driver_gains`, which `training/` reads from `humanoid.json`. `training/pod.sh` rents a GPU to train on, or CPUs to fly a batch (`create-cpu`), on Vast.ai through its CLI, or on Runpod over the REST API with `PROVIDER=runpod` (#510; `runpodctl pod create` needs a GraphQL-writable key); a pod's id says whose it is, and a card is picked by what a million steps cost (`training/README.md`). ⚠ The `vastai` CLI exits 0 when it is refused, and `destroy` says nothing under `--raw`: read the JSON and the instance, never the exit code. ⚠ On Runpod a POST to `/v1/pods` with an EMPTY body CREATES a pod: every field has a default.
- ⚠ **A batch of flights runs on a rented pod's CPUs or under a memory cap, never bare on the dev box** (#469: six house worlds at once took it into swap and its desktop down overnight, 2026-10-06): `training/pod.sh create-cpu` → `setup-sim` (the commit, never the working tree) → `batch` with `--jobs` one under the share `setup-sim` reports (a Vast share is a hard quota) → `pull-batch`, then `delete`; locally, `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 ...`. A pool of flights gives each its own process (`maxtasksperchild=1`: a world dropped in a reused worker is held until the cycle collector runs), and results go under `~`, never `/tmp`, which a reboot wipes. ⚠ A script that starts flights in processes of their own calls `watched()` first (`pluggybot.batch`, #684; a test fails on one that does not): every flight's output as it is written (`PYTHONUNBUFFERED`: to a file, a flight's whole report sat under the block buffer, and a flight gone quiet read as a C call for an hour), and every thread's stack on `kill -USR1` of the flight's python, never the shell that waits on it (faulthandler: no ptrace, which a pod lacks). `pod.sh batch` sets both for its own.
- **The humanoid is our own body from real parts, in simulation first** (#507;
  `humanoid/`, SimNotes and Parts.md "The humanoid body"): `models/humanoid.{xml,json}`
  are GENERATED (`uv run python -m pluggybot.humanoid.model`), and its bill
  (Parts.md's and `protocol/parts.json`, below) RENDERED by the catalog's
  rules; a test fails on either stale. Every part's number sits at
  its constant in `humanoid/parts.py` with its sheet -- the weaker torque and
  the heavier mass where a maker's documents disagree, a number nobody
  publishes stated with its basis -- and a fabricated part's mass is its
  drawing's volume (`model.structure`). ⚠ A POSE HELD IS A STALLED MOTOR:
  judged against `Motor.stall_torque`, never the turning rating. ⚠ Its
  proportions and the legs' ranges are Booster T2's published model's,
  credited (BSD-3-Clause, `models/booster_assets.LICENSE`); never its meshes.
  ⚠ Deployed in the house as `home_humanoid` (#559's stage 4, below), and
  otherwise a `Body` in worlds of its own.
- **The humanoid stands and reaches off its own senses** (#507 stage 2;
  `humanoid/policy.py`, `arms.py`, `reach.py`; SimNotes, "The humanoid
  stands, reaches and grasps"): its legs are a standing policy
  (`models/humanoid_stand.npz`, `Pluggy-Humanoid-Stand`) asked a POSTURE
  (the pelvis's height, the trunk's pitch), its arms an IK reach, its waist
  turned to the posture's angle (below, "The humanoid has a waist"). ⚠ WHAT
  STEERS READS THE PARTS: the IMU part through its filter, every joint
  through its driver's reply (`senses.JointSense`), the grip through the
  gripper's encoder and current -- a test spies on `MjData` and fails on
  the simulator's truth. ⚠ A HAND'S TARGET IS IN THE STANCE FRAME (between
  the soles), solved on the robot's MODEL OF ITSELF (its own drawing
  compiled alone, `arms.SelfModel`), never the world's model; so the feet
  must stay planted, and training charges each sole's distance from the
  EPISODE's stance (`feet_anchor`: a speed charge let them creep, an
  anchor renewed at touchdown made a step free). ⚠ THE ARM'S SOLVE ENDS
  WHERE ITS JOINTS COME BACK BIT FOR BIT TO JOINTS IT HELD, WITH THOSE ITS
  CAP WOULD END ON (#769; `SelfModel.solve`; SimNotes, "A solve ended where
  its joints come back"): every flight is the same to the bit, and 10 % of a
  hands check's iterations go, 6 % of the robots' own tries' -- ⚠ NEVER ON A
  TOLERANCE: ended once no joint moved 1e-9 rad (#769's option 2), no verdict
  changed but 26 of the 38 flights it was flown on parted from their paths.
  ⚠ A PLAN MAKES NO GOAL SOLVE WITHOUT SLACK THAT ITS SLACK PASS SAW COME
  BACK NONE (#788; `_goal_arm`'s `memo`, one plan's own; SimNotes, "A plan's
  no-slack pass, remembered"): keyed on that solve's whole input bit for bit
  -- the posed model's `qpos`, never the posture -- the model posed as it
  left it, so every flight is the same to the bit, and a refused reach that
  searches every posture spends 0.62-0.78 of its time (0.70 at the median,
  252 of them on Ben's bar and B2s's states).
  ⚠ THE REACH'S OWN MODEL OF ITSELF IS ONLY EVER POSED WHOLE (`SelfModel.pose`,
  `_set_arm`, `restore_kept`): the arm loop poses an arm again only where its
  command moved it (`Reach._arm_at_cmd`: at rest 4 kinematics a tick, not 6),
  and what it runs every tick -- a pose, a grip's Jacobian, a count, the
  waist's command -- runs none of numpy's Python round a few numbers, the
  arithmetic its old body did to the bit (`tests/test_arm_loop_cost.py` keeps
  each old body as its oracle; SimNotes, "The arm loop's cost, cut bit for
  bit"): a standing pair's thread 3.5-4 % shorter, every flight the same
  (Ben's bar's 736 and the robots' 200 tries, every end hash).
  ⚠ A HAND THAT CANNOT GET
  THERE STOPS (`reach.BLOCKED_M`/`BLOCKED_N`, held `BLOCKED_S`): its own
  solve out of reach, or the force it reads (below) a push on its way in --
  unstopped, an arm pushed the robot over. ⚠ AND SAYS WHICH RULE STOPPED IT,
  JUDGED ON THE RUN BEHIND THE STOP (#743; `Reach.stopped`, `_pushes`,
  `Body.hand_stopped`, `steps.REACH_STOPPED_BY`; Observatory.md, its period):
  the push where it held at least half the run, at its hardest, else out of
  reach -- on the stop's tick alone, a last dip or a lone spike named the
  other. ⚠ STOPPED ON A PUSH, IT IS HELD WHERE IT IS, AT ITS COMMAND'S
  TURN (#750; `Reach._eased_stop`; SimNotes, "A hand stopped on a push, held
  where it is"), pressing on nothing, whatever comes next, its goal at the
  reach's own turn (a withdraw out the way it went in): held at the command
  it drove on to, a jaw pressed on a chest's bracket was dragged back over
  it by the withdraw's line out at 30-57 N, and the robot went over; held
  at the turn the press rolled it to, a carry after keeps that (`carry`,
  #493). ⚠ WHERE THE ARM CANNOT HOLD ITS COMMAND'S TURN THERE (`REPLAN_M`,
  `REPLAN_ROT`) IT EASES NOTHING, held at the command it drove on to as
  before: held as read, a jaw on the cube's board stayed on it, the way home
  dragged it over the counter's top, and the robot went over backward. ⚠ ON ITS
  WAY OUT, THE TICK WHAT IT READS WOULD TIP THE BODY TOWARD THE HAND PAST
  `reach.OUT_TIP_NM` (20 N
  m) -- or, WHILE THE BODY STILL TAKES THE POSTURE IT WAS ASKED
  (`POSTURE_TOL`), ONCE IT HAS FOR `OUT_TIP_S` (0.03 s) RUNNING -- its pull
  toward the body at the hand's height, less its press down at the hand's
  reach -- HELD WHERE ITS JOINTS READ (#708; `Reach._tipping`, `_tipped`,
  `_struck`; SimNotes, "A hand on its way out that meets something"): the
  joint-space way out swings the hand through what it never looked at, and a
  jaw caught on a chest's bracket was driven on until the robot went over
  its toes. ⚠ A transient is no catch (a bow stopped short of its posture
  read 44 N at a hand that touched nothing, for 0.02 s), ⚠ but in the
  posture the first tick stops it (held 0.02 s there, #708's fresh draws
  fell 3 of 16 for 1). Never on a push or a press: our door's way out drags
  a jaw back over the door's top pressing down on it, and stopped there --
  on the whole reading at 20-40 N, or on its pull alone at 30 N -- the door
  fell more or passed fewer. ⚠ It reads a push on the robot's own body as
  the world's (a gripper driven into the torso stopped there at 46-61 N;
  SimNotes). ⚠ OUR DOOR'S AND LID'S
  REFERENCES, A REACH FAILED (THE LID'S: STOPPED SHORT, ITS HAND OUT), TRY
  THE GRIP TURNED TOWARD THE MIDDLE BEFORE THEY TILT (`hands_check.DOOR`,
  `LID`; SimNotes, "The door's reach the stop sends back"): tilted at once,
  the door's twelve turned-crouch set-outs bowed the robot onto the counter.
  ⚠ IT GOES IN
  ONCE THE TRUNK IS STILL (`reach.TRUNK_STILL_RATE`; or after
  `POSTURE_WAIT_S`): the force it reads assumes the body still, and begun
  as the deepest bow stopped turning, the floor's reach read 492 N and
  stopped 6 cm short
  (#520). ⚠ IT PLANS WHERE IT READS ITSELF STANDING (#627; `reach.Lean`,
  `statue`, `Reach._look`; SimNotes, "The reach planned where the live
  trunk stands"): each posture's statue balanced where its model of itself
  puts its weight over its soles, shifted, turned and rolled as its pelvis
  stands, the posture it holds as it holds it, the other arm where it is
  and the reaching one where its solve puts it -- over the soles' middle,
  arms hanging, a statue stood 1.6-6 cm ahead of the trunk and the hand
  arrived short -- and with its arm out at its pre-grasp it reads itself
  again and takes the least bent posture that reaches, either way, its hand
  waiting (`LOOKS`, never a posture it left): the policy's lean for an arm
  is its own and no table predicts it (over the top it leant 4.4 cm
  forward, in front 0.8 back). `posture_for` and `path_for` stand on the
  same statue. ⚠ THE ARM'S SOLVE KEEPS THE ARM NEAREST HOW IT IS
  (`solve_seeded`; hanging where none is given): kept in its seeds' order,
  the hanging seed's arm over the top was planned; and the goal and its
  slack point are each solved from the other's arm too (the cup's pockets).
  ⚠ A WITHDRAW IS OK ONCE ITS ARM IS HOME (`Reach.home`: the rest
  commanded and read by its drivers), by the way `Reach.way_home` judges
  on the same model: straight in joint space, an arm raised before its
  shoulder came down on the counter's edge (#539), and its side way's roll
  comes in pitched back (`reach.HOME_BACK`: lowered in the hanging arm's
  line, it dragged a jaw over a counter the robot stood turned to for 10 s,
  #560). ⚠ A REACH'S WAY OUT IS JUDGED SO TOO, from its other end
  (`Reach.way_out`, #560): straight, a hanging grip at a table 13 cm out was
  driven into its top. ⚠ No `BLOCKED_N`
  guard on it: there one stopped a blocked reach's press as well as a
  caught jaw, and cost the lid check 2 of its 7 (SimNotes, "The way
  home") -- but a walk's hand-over's is held for a shove (below). ⚠ A WAY
  OUT FROM A HAND ALREADY OUT KEEPS OFF THE ROBOT'S OWN
  TRUNK (#722; `Reach._own_kept`, `reach.own_rooms`, `OWN_CLEAR_M`;
  SimNotes, "A way out from a hand already out"): sampled on its model of
  itself, the upper arm, forearm and gripper against the torso, the head and
  the LIDAR, its end included -- straight where it never goes through them,
  or, a pair of parts begun in each other, that pair no deeper; else the
  side way or the way drawn in that keeps so and dips no deeper ahead; else
  a procedure's reach moves nothing, "own body", and the loop's own (a
  charge's: no wait frees it) takes the way that comes least near
  (`Reach.reach(verb=)`): straight, the wake's door runs drove the gripper
  into the torso at 36-165 N. ⚠ NEVER FROM A HAND AT REST -- ⚠ BUT THE PLAN
  KEEPS THE ARM OFF THE TRUNK AT ITS PRE-GRASP AND ITS GOAL (#726; `plan`'s
  `own`, `_reached`'s `clear`, `reach.in_trunk`; SimNotes, "A reach's plan
  kept off the robot's own trunk"): today's where both keep clear, else the
  goal's other solves in turn as `solve_seeded` ranks them, else the next
  posture's (a plan at full stretch before one in the trunk with slack), else
  the grip half a turn round; none, and a procedure's reach moves nothing,
  "own body", the loop's own taking today's; `hand_reaches` answers so, and a
  look at the pre-grasp passes over a posture whose plan from the arm as it is
  lies in it: unjudged, three of the 11-15 wake's door reaches from the arm
  hanging pressed the torso at 23-52 N. ⚠ MuJoCo 3.10 reads two boxes apart as
  0.0 at some poses (`reach.apart` reads them again). ⚠ A PROCEDURE'S PLAN IS
  JUDGED AS IT SWINGS, AGAINST WHAT ITS DEPTH CAMERA SAW AT A FACE WHERE ITS
  ARMS SWING (#747; `Reach._swing`, `swing_clock`, `plan`'s `swing`,
  `mission.ArmsMemory`; SimNotes, "A reach's posture swung into the
  counter"): its posture walked on the commands' clocks while its arm walks
  out `SWING_ARM_LAG_S` (0.2 s) behind them, every part of both arms no more
  than `SWING_CLEAR_M` (5 mm) into a face -- a column's top `ARMS_TOP_M` deep
  is none, nor the work round its goal -- else, begun further in, no
  further; one that would is passed over, none and it moves nothing,
  "swing" (`Body.hand_swung`): the census's left hand across the body, 400
  reaches walked in, fell once where the base fell 26. ⚠ ONE IT PASSED OVER
  FOR ITS SWING, ITS LOOK TAKES NO SECOND POSTURE: free, the look took back
  what the plan passed over or went on to the deepest bows, whose trunk and
  head no swing judged then, and fell 3-5 times in 128 where the base fell 2. ⚠ IT
  SEES ONLY WHAT ITS CAMERA SAW, AND FOR A MINUTE (`KNEE_S`): placed up
  close, a counter's face is none (its picture ends 69 deg down), so a
  flight that stands still with a bare `STILL` -- which steps no
  `_after_step` -- judges nothing. ⚠ A refusal searches every posture,
  6.2-6.6 s of the one physics thread -- one the trunk's judgment (below)
  sends on to full stretch 11.5-12.3 s -- and each plan its words ask too (a
  passing plan 40 ms more; #788's memo, above, takes a refused reach to
  0.62-0.78 of its time). ⚠ The loop's own reach is never judged. ⚠ AND
  A PROCEDURE'S POSTURE JUDGES ITS TRUNK TOO -- A REACH'S PLAN AND LOOK, A
  CARRY'S AND A PULL'S AT THEIR ASK AND ON THEIR WAY (#763, #736's call 6;
  `Reach._trunk`, `posture_for`/`path_for`'s `judge`,
  `HumanoidMission.trunk_seen`; SimNotes, "A reach's bow under a shelf's
  board"): the torso, the head's parts and the LIDAR walked on the commands'
  clocks into the posture AND BACK UP from it to the stand, none nearer than
  `TRUNK_CLEAR_M` (0) to what its depth camera saw SINCE ITS FEET LAST MOVED,
  TOPS KEPT -- else, begun nearer, no nearer: a shelf's deepest bows put the
  head under the board above the hands, and the next posture jammed it there
  (5 of the shop shelf's 7 falls traced, 65-514 N); a 2 cm board is a
  column's top whole, no face, and what it laid before its last steps stood
  2-7 cm nearer than it was. None clear: a reach moves nothing, "head"; a
  carry is refused before it moves, or held where it is; a pull is held
  where it is. ⚠ Nothing seen since the feet moved judges nothing, nor
  anything over 1.35 m (`ARMS_TOP_Z`: the camera never sees above itself). ⚠
  Never the loop's own, nor a posture held or got to, nor the words' own
  queries, nor a way home: the withdraw's stand is the way out. ⚠ The
  live trunk goes deeper than its walk (a plan whose walk touched a counter
  by the truth put the torso on it at 486 N), ⚠ and its view drifts through
  a bow: a reach steps no scan, the legs' reckoning moved the believed
  stance 2 cm as the pelvis went back 17 cm, and a look's rise 1.2 cm into a
  board read clear. ⚠
  JUDGED AS IT STANDS, FLOWN AS IT STANDS (#693; `Reach._go_home`,
  `_ahead`; SimNotes, "The way home flown in the posture it was judged
  in"): off the stand, an arm with none of it ahead of the front -- judged
  straight, unchecked -- has the stand once its COMMAND is home, its
  drivers not yet read (asked as it set off, the stand swung Luca's hand
  3.4 cm past the toes onto the counter's top: 5 of 33 fell; and #693's
  withdraw case fell the same with it never asked: below, the stall), one
  with some ahead as it sets off (held, the check
  lost 3 doors and 23 tables of 32); a withdraw and a walk's hand-over wait
  for the trunk still in the stand (`_posture_held`, `STAND_BACK_S` at
  most), a withdraw's word the arm's as it came home. ⚠ A WAY HOME IS OVER
  BY ITS DRIVERS, NEVER ITS COMMAND (#693's live family; `Reach.HELD_S`,
  `_homed`, `held`; SimNotes, "A way home something holds"): read off its
  rest `HELD_S` (0.5 s) with its rest commanded, it is raised `LIFT_M` (5
  cm) and sent home again `LIFTS` (2) times -- never with another robot by,
  nor held with the trunk rolled past `TIP_ROLL_RAD` (below), nor from a
  raise its arm did not follow -- then left where it is held,
  pressing on nothing (phase "held": out, saved through as a carry is, never
  rested with) -- left "rest" and pressed on toward it, a jaw on a counter's
  top tipped Rowan over backward inside a withdraw's 15 s wait; a withdraw
  ends there ("held"), and a walk's hand-over waits for it and goes with
  an arm left held, its report saying so (`armHeld`). ⚠ THE STAND IT THEN
  ASKS KEEPS THE WAIST WHERE IT IS (#785's option 1; `_stand_at_ease`):
  rising and turning home with the held arm fixed to the torso, the held
  hand swung into a cupboard's door at 36-134 N and the robot went over
  backward; the waist goes home with the next posture asked, the arm's
  next way home, or a walk's hand-over, which asks it home once every arm is
  at ease -- an arm held there turns home with it -- and waits on it, with
  the stand's settle, `STAND_BACK_S` (4 s) at most from then (a terminal
  loop's budget, none of it spent while a get-up has the legs: spent there,
  the walker took them the step the get-up stood), then on the posture as
  before. ⚠ A WALK'S
  HAND-OVER'S WAY HOME IS HELD SO AT ONCE WHERE WHAT ITS ARM READS TIPS THE
  BODY AWAY FROM THE HAND PAST `HOME_TIP_NM` (15 N m) FOR `HOME_TIP_S` (0.2
  s) RUNNING (#693's live family; `Reach._shoved`, `retreat(watch=True)`;
  SimNotes, "A way home that shoves the body back"), NEVER A WITHDRAW'S,
  whose word is the arm's. ⚠ BUT ANY WAY HOME, A WITHDRAW'S TOO, IS HELD SO
  WHERE ITS DRIVERS READ THE ARM MORE THAN `STALL_RAD` (0.5 rad) OFF ITS
  COMMAND FOR `STALL_S` (0.3 s) RUNNING (#693's withdraw case;
  `Reach._stalled`; SimNotes, "A way home whose arm stalls"): walked on, a
  jaw on a top's edge wound the arm 0.7 rad behind, shoving the robot 13 cm
  back, then slipped off and the arm snapped home -- over backward; ⚠ held,
  never at once: the door check's first ways home catch a jaw on the door's
  top up to 0.97 rad behind and slip free, past 0.5 rad 0.25 s at most. ⚠ AND
  ANY WAY HOME IS HELD SO WHERE ITS DRIVERS READ THE ARM MORE THAN
  `TIP_BACK_LAG_RAD` (0.2 rad) OFF ITS COMMAND WHILE THE TRUNK, AS ITS IMU
  READS IT, TIPS BACK PAST `TIP_BACK_RAD` (2 deg) OFF THE POSTURE ITS LEGS
  HOLD, FOR `TIP_BACK_S` (0.1 s) RUNNING (#693's second path, #753;
  `Reach._leaning_back`, `trunk_back`; SimNotes, "A way home that tips the
  body back"): a jaw dragged over a counter's top shoved the body back while
  its arm neither stalled past 0.5 rad (a slip reset the count, or the command
  reached the rest first) nor read the shove (the counter pushes the hand up:
  its reading tipped the body TOWARD it) -- a withdraw's, and a walk's
  hand-over sending an arm left held home again (#753); ⚠ NEVER ONE NOTHING
  HOLDS: held for a lean an earlier drag left, a free way home after a raise
  was held again and again, the arm left out, and the robot fell where the
  base's came home; ⚠ A DOOR THAT GIVES READS AS A COUNTER: held, the bar's
  door 112 reference read "held" and its run ended (as the tour's table 6 won
  a pass); ⚠ OFF THE PITCH THE STANDING POLICY IS SHOWN, LESS ITS
  TRIM (`held_pitch`), NEVER UPRIGHT: out of a bow the shown pitch walks down
  ahead of the trunk, which mostly reads forward of it. ⚠ AND SO, ON THE SAME
  COUNT, WHERE THE TRUNK ROLLS PAST `TIP_ROLL_RAD` (5 deg) EITHER WAY OFF
  LEVEL (#693's leftover (a); `Reach.trunk_roll`; SimNotes, "A way home that
  rolls the body"): crouched with the stand kept, a withdraw's drag rolled the
  trunk away from the hand 2 -> 8.6 deg in a second, its pitch within 1.5 deg,
  then it went over backward in 0.3 s, the back line reading it 0.2 s before;
  ⚠ NOT LOWER: the door check's first way home begins rolled 4-6 deg by its
  reach's push, and comes home; ⚠ NOT HIGHER: held at 6 deg with another
  robot by, the stand's rise it asks tipped the robot over; ⚠ HELD WITH THE
  TRUNK ROLLED PAST IT, BY THIS RULE OR ANY, AN ARM IS LEFT HELD AT ONCE,
  NEVER RAISED (round 2; `_held_home`): raised, its next way home dragged the
  jaw over the same counter, and the robots' own door procedure fell where
  the base came home -- and the robots read so (`steps.HELD_SAID`). ⚠ A HAND
  HANGING AT REST THAT READS A PUSH IS DRAWN IN (#798's option (b);
  `Reach._pushed_at_rest`, `_draw_in`, `PRESS_REST_N`/`_S`, `DRAWN_BACK`;
  SimNotes, "A hanging hand drawn in"): its arm's own reading past 20 N every
  command for 0.2 s running, its shoulder pitched 0.2 rad back (the hand 10
  cm back, behind the toes) and held there while it stays at rest, through
  walks and steps, until it next goes out. ⚠ NEVER A WAY HOME'S END (`HELD_S`'s:
  108-121 N read there), NOR AN ARM ITS DRIVERS HAVE NOT READ AT ITS REST
  SINCE IT CAME THERE (`rested`: a stand-up's fresh reach drives the arms home,
  and the drive reads as a push). ⚠ ITS WAY JUDGED FIRST, from its command and
  its reading (`_draw_clear`): 2 cm off its own trunk, legs and other arm, or
  begun nearer no nearer, THEN off another robot ONE look sees (#678's form;
  alone, or refused for its own body, no look: bit for bit) -- else nothing
  moves, said once, until the push lets up and is read again; never the world;
  ⚠ WATCHED BY ITS DRIVERS ALONE (`_drawn_there`, `HELD_S`: its 0.2 rad is
  under #693's stall and tip-back lines), a hand moving until read there
  (`drawing`), though a step aside goes on; ⚠ NO PUSH READ WHILE THE TRUNK
  TOPPLES (`PRESS_TIP_RAD`, 12 deg off the posture its legs hold), ⚠ NOR
  WHERE ITS MODEL OF ITSELF, BOTH ARMS POSED AS READ, PUTS THAT ARM WITHIN
  `PRESS_OWN_M` (1 cm) OF ITS OWN TRUNK, LEGS OR OTHER ARM (`_on_itself`,
  #798's (b'): on Ben's bar 8 of (b)'s 12 draw-ins were a forearm on its own
  thigh) -- judged as a run reaches the hold, never every command --, ⚠ AND,
  THE WALKING POLICY HOLDING THE LEGS, ONLY IN A PROCEDURE'S `step`
  (`Reach.stepping`, off `HumanoidMission.stepping`, held by
  `HumanoidBody.verb_step_routine` -- `Body`'s member a procedure's `step`
  asks -- never the loop's own: walked across
  a room a hand brushes what it passes, and drawn in there 2 of 3 served lays
  were lost; #798's drag is a step's). ⚠ A JOINT `move` OF AN ARM DRAWN IN
  WALKS IT BACK TO ITS REST FIRST, at the move's speed, the joint asked left
  where it is, where that way is judged clear as its draw-in's was
  (`Reach.way_clear`; refused, it moves from where it was drawn in;
  `HumanoidBody.ramp_routine`): left 0.2 rad back, a procedure's
  joint-by-joint pre-pose began there unknowing. ⚠ No word
  the robots read says it: each is a line of the log alone (`ARM:`,
  `Body.draw_ins`, `HubLifecycle._draw_in_step`). ⚠ BOTH WAYS KEEP OFF
  ANOTHER ROBOT THE LIDAR SEES IN ONE LOOK AS THE MOVE BEGINS (#678;
  `Reach._kept_off`, `HumanoidMission.look_round` and `keep_out`;
  SimNotes, "The arms keep off the other robot"): a
  cylinder 0.28 m round its middle, 1.55 m tall, kept 5 cm off, placed as
  `others` places one seen (#675) within `ARMS_NEAR_M` (1.5 m) -- never at
  its reported pose, and alone no look at all (bit for bit). A reach's way
  out and its way home from there; a withdraw's way home, judged before
  #669's let-go (its gripper as it was), from where it begins (its line
  out, 8 cm, first), the way judged the way taken: the first that keeps
  clear and dips no deeper over the work, else a verb's (`refuse`) is
  refused saying where that robot stands -- at a counter none does, so a
  robot within about 1 m beside refuses that arm and the minds work it out.
  ⚠ THE LOOP'S OWN NEVER IS (a charge's plug-in: a failed charge is a
  death): it waits `ARM_WAIT_S` (60 s) at most, never asked aside
  meanwhile, then goes the way that comes least near. With a hand out that
  could not come home the walk verbs refuse (`Body.arm_kept`) and the
  loop's walks wait so, then bring it home -- ⚠ the wait counted against no
  walk's patience nor its stagnation clock (`Navigator.held_s`: counted, a
  walk gave up "stalled" as its arm came home). ⚠ THEN ITS LEGS GO BACK TO
  THE STANDING POLICY, AND ITS POSTURE IS WAITED ON `STAND_BACK_S` AT MOST
  (#668; SimNotes, "Making way, standing"): asked aside as its arm came
  home, the walker took them and a `withdraw` waited 2,191 s. ⚠ The posture's trim runs on under the walker
  (`Reach._trim`), and the hand jobs are measured on it: trimmed only while
  the standing policy steps, the table's tour laid 20 of 32, not 27.
  Training's arms and waist are SCRIPTED,
  their gains the served ones' (`model.ARM_GAIN_SCALE`, `WAIST_GAIN_SCALE`,
  through `humanoid.json`). `training/humanoid_train/g1_check.py` is rule 6's
  check: mjlab's stock G1 flown outside mjlab. ⚠ `pull` ASKS AT MOST 20 N,
  WHAT THE STANDING BODY HOLDS (`steps.PULL_MOST_N`; Ben, 2026-10-25, #544;
  SimNotes, "Holding the pull verb's 60 N at a hand"; `humanoid_spike.py
  --pulls`), and its text says pushing away holds around two thirds of it:
  a hand at a counter's height held 20-40 N across the floor for 3 s.
  Retrained against 60 N, a policy blind to the pull only stood 1.5-2 cm
  further back (a handle at the reach's edge then out of reach); one shown
  the hand's force held 60 N only on the true force -- its arm's currents
  are ~20 N off, and shown the whole body's reading (below) it fell at 20
  N every way. The served policy is waist16, retrained on the waist (#560
  (c3)): `--pulls` sums 590 N over its 14 ways as stand4's did, 20 at its
  weakest; a wrist force sensor is the part to add for more (Parts.md). ⚠ A HAND HELD TAKES NO POSTURE (#547; SimNotes,
  "The force move against a held hand"; `humanoid_spike.py --bar`): out of
  the arm's reach, a pull's lead is not the arm's end where the arm reaches
  the hand itself -- its command stays where the arm last reached (backing
  off toward the hand past its force) and, going nowhere, the pull ends
  held fast, or out of reach pushing under `FAST_SHARE` of its ask;
  postures taken for the lead put 30-100 N on a locked bar for an ask of
  10-20. ⚠ AND A HAND THAT HOLDS NOTHING TAKES A POSTURE ONLY WHILE IT
  READS LIGHT (#699; `reach.PRESSED_SHARE`, `PRESSED_ASK_N`; SimNotes, "A
  pull's posture and the hand it rests on"): at its start or on its way,
  none while it reads past twice the pull's ask whichever way -- an ask of
  20 N at least, so 40 N for every pull a procedure writes -- and one that
  is coming is given up where it reads past it: the body backs off toward
  the posture the pull began in only until the hand reads no more than the
  ask (20 N at least), is held there, and that pull takes no other. A
  posture bows, crouches or turns the body over a hand resting on
  something, its arm's solve loses the hand, and the body bears on it:
  45-150 N down on a cupboard door's top for a 15-20 N pull. ⚠ NEVER NONE
  AT ALL: our door's lever press needs its first posture, 11 of its 24
  passes. ⚠ BACK ONLY AS FAR AS UNLOADS IT: held where it had got to, a
  body stayed leant on what it held at 80-92 N for 10 s; sent all the way
  back, the waist swung a low arm into the counter (935 N). ⚠ A HAND THAT
  GRIPS WHAT IT PULLS TAKES ITS POSTURES AS IT DID: two of our door's 72
  held-out passes opened only by the body leaning on the gripped lever, and
  a gripped fork or knob still falls the same way: widening it is Ben's
  call. ⚠ AND A PROCEDURE'S PULL OF A HAND THAT HOLDS NOTHING TAKES NO
  POSTURE BOTH BOWED DEEPER THAN THE POSTURE THE BODY WAS ASKED BEFORE IT AND
  TURNED OTHER THAN TOWARD SQUARE FROM IT -- further round, or past square
  (#795; `Reach.pull`'s `deepest`, a pitch and the turn asked, `_past_bound`;
  SimNotes, "A pull's bow out of a shelf"), at its ask and in its onward
  replans: rising out of the bow such a pull took, 0.8 rad turned 60 deg, the
  pelvis ran 0.38 m past its statue and the head into the board above at 822
  N. ⚠ A DEEPER BOW SQUARE, OR TURNED BACK TOWARD SQUARE, IT TAKES: bounded at
  the pitch alone, the table's cup's pull down turned the waist instead and
  its open hand tipped the cup. ⚠ THE POSTURE ASKED (OR WHERE A STOP HELD THE
  BODY) WITHIN ITS OWN TOLERANCES, NEVER AS SENSED: off the IMU a settling
  stand read -0.002 rad. ⚠ It keeps a pull from bowing deeper, never a rise
  out of a bow the body is already in; a pull asked turned may bow deeper
  turned as far; and a procedure's carry of an empty hand (`move_hand`) is
  not bounded. A gripped pull and the loop's own are as they were.
  ⚠ A PROCEDURE'S CARRY (`move_hand`) OF A HAND THAT HOLDS NOTHING
  TAKES NONE WHILE IT READS PAST 20 N, at its ask (held where the body is)
  and on its way, one coming given up and backed off so too, but only for a
  load held past `MEAN_S` (#699 on a carry; `reach.CARRY_PRESSED_SHARE`): a
  carry asks no force, and an open hand at a cube's board read 25-35 N while
  one carry took four postures. ⚠ ITS LOAD IS READ OFF THE WHOLE BODY'S
  BALANCE ALONE, WHERE IT CLOSES (`Reach.closed`): where its rows did not
  agree, the arm's own estimate, taken as still, read 430 N in free air as
  the body crouched, bowed and turned at once, and gave a posture up; where
  it closed, bowed 0.95 rad, at most 60 N, its mean 15 -- and ITS BACK-OFF
  GOES ON ONLY WHILE ONE THAT CLOSES READS THE LOAD (on a mean held through
  ones that did not, a body rising out of a deep bow was walked all the way
  back into it, and its run fell later). ⚠ It reads the robot's own forearm
  on its own thigh as the working hand's load (20-29 N closed, nothing on the
  hand: Ben's bar's door_31 gave a posture up so). ⚠ The body held where it stood at a loaded ask is no posture
  given up (`held_here`), and a path's or a turned carry's posture withheld
  at its ask is planned again once light (`recheck`: it plans none on its
  way). One so ended out of reach where another posture would reach says why
  (`steps.MOVE_LOADED`). Never the loop's own (a charge's). ⚠ AND ONE WHOSE
  ARM'S READING -- ON COMMANDS THAT CLOSE, NONE WHILE A POSTURE IT ASKED
  STILL COMES -- TIPS THE BODY AWAY FROM THE HAND PAST `HOME_TIP_NM` (15 N m) FOR
  `HOME_TIP_S` (0.2 s) RUNNING ENDS THERE, OUT OF REACH AND LOADED, ITS ARM
  HELD WHERE ITS DRIVERS READ IT AND ITS BODY WHERE IT HAS GOT TO (#782;
  `Reach._carry_shoved`, `_carry_held`; SimNotes, "An open hand pressed down
  onto a top"): carried down onto a cube's board, its arm walking on below
  the top, the press shoved the pelvis back and the robot went over backward
  as the carry ended; read off the trunk's tip back (#693's line), the stop
  came 0.19 s before the carry ended itself, and the robot fell all the same. ⚠ WHILE ONE
  HAND IS OUT AT ITS WORK AND ITS GRIPPER READS IT HOLDS
  SOMETHING, THE OTHER'S REACH, CARRY AND PULL -- A PROCEDURE'S (`verb`),
  NEVER THE LOOP'S OWN (A CHARGE'S, A WALK'S LIFT) -- TAKE NO POSTURE BUT THE
  ONE THE BODY STANDS IN, READ ONCE AS EACH IS
  ASKED, AND PLAN NONE ON THEIR WAY (#719's option 2; `Reach.keep`,
  `kept_by`, `Body.posture_kept_by`; SimNotes, "A posture change out of a
  deep bow"): a rise and a turn asked with the other hand's jaws on a lever
  tipped the body over backward, in stages too. A piece carried at the side
  holds the body in nothing. One that does not reach from it, where another
  posture would, says so (`REACH_KEPT`, `MOVE_KEPT`); what a refusal says of
  a turn or of the other hand is planned as that reach would be, kept where
  a hand holds something (`Reach.keeps`, `Body.hand_reaches(verb=)`); and the
  three verbs' texts say the rule. ⚠ A HAND AT WORK, STANDING, READS ITS FORCE OFF THE WHOLE BODY
  (#547 stage 2; `arms.SelfModel.felt`,
  `reach.FELT_PHASES`, `Reach.standing`; SimNotes, "A hand's force off the
  whole body"; `--feel`): the robot's balance in least squares over the
  trunk's six rows, the legs', the waist's and the working arm's joints, each weighed by
  the friction it may hold still -- 19.7-20.2 N of 20 every way, where a
  straight arm read 2-5 -- ⚠ a joint on its STOP left out (`STOP_RAD`: the
  elbow's stop read 11 of 20), ⚠ the hand's TWIST an unknown about 1 N*m
  (`TWIST_SD`; as none, the jobs read 1.3-3x worse), ⚠ a balance whose rows
  will not agree reads nothing (`CLOSES`: dragged onto a sole's edge it read
  60 N the wrong way), ⚠ the arm's alone for a hand not out and while
  walking (`Reach.standing` is off until the mission says so, every step).
  It reads all the world pushes on but the soles as the hands'. ⚠ WHAT THE
  ROBOT READS OF IT TAKES THE BODY'S OWN MOTION IN WHILE THE HAND GOES ITS
  OWN WAY, AS ITS SENSES HAVE IT (#631; `Reach.sensed_force`, which
  `Body.hand_force` returns; `arms.Motion`; SimNotes, "A moving hand's
  force, its motion taken in"; `humanoid_spike.py --moving`): the trunk's
  off its IMU, the arms' and the waist's off their drivers' speeds
  differenced over two physics steps (`MOTION_STEPS`), the legs' left still
  -- taken as still, a reach swinging out in free air read 11-14 N, and a
  stop at 3 N stopped Luca's reach by its side; so, 9.9 at most after a
  move's first 0.1 s (`axes.MOVING_N`, 12, which the robot is told); a hand
  that holds or is held (`reach.HELD_PHASES`) is read as still. ⚠ THE
  BODY'S OWN LOOPS NEVER READ IT (`Reach.force`: the stop on a push, the
  ease, the force move's loop): taken into them, the hands checks lost 18
  set-outs of 480 for 5 won (a pull's give followed the estimate's noise),
  and kept out of the held phases still 7 for 1 and 3 drawers fell; read
  as they were tuned on, every flight that reads no force sensor is
  today's, bit for bit. ⚠ Never fed to a standing policy: it is the
  legs' torques, the policy's own commands (stand12 fell at 20 N). ⚠ THE
  LOOP SLOWS BEFORE ITS ASK (#547 stage 3; `reach.AHEAD_S`, `BACK_SPEED`;
  SimNotes, "The force loop"; `--bar --oracle`, the move closed on the
  bar's true force): closed on the hand's reading over 0.03 s carried 0.1 s
  ahead at its rise, backing off at twice its speed, a held hand backing
  off toward the hand (its joints no faster than `JOINT_RATE`: a setpoint
  ramped) -- the bar takes at most 1.2x its ask on the truth
  (1.7x before), on the robot's reading every way but up (1.4-1.6x: the
  reading lags a turning grip); ⚠ a hand GOING is only slowed by where its
  force is going (backed off on it, a free-air pull stopped on the
  reading's 4-5 N phantom); `pull.force` and held fast stay on the 0.1 s
  mean (the cube's "it pressed" reads it).
- **The humanoid has a waist: a yaw at the pelvis's top, +-60 deg** (#560
  stage (c3); `HumanoidSpec.waist_yaw`, `arms.Waist`, `reach.with_waist`,
  `perception/mount.py`; SimNotes, "The waist built"; Parts.md, "The
  waist's yaw"): an RS03 turning the torso, the head and its sensors, the
  port and the arms, #620's `yaw` candidate exactly (a test), at its zero
  the body before it to 1e-15 m; `waist_yaw=False` draws that body byte for
  byte, the one #620's and #621's instruments measure from. ⚠ A POSTURE IS
  (height, pitch, waist), EVERY SQUARE ONE FIRST, then the turned ones by
  #620's cost (`with_waist`: by that cost alone it turned before it bowed
  deeper, and the served door and chest passed 23 and 14 of 32 draws where
  square first 28 and 25); held in its posture through a carry, and no
  `move` axis (Ben, 2026-11-05). ⚠ WHAT RIDES IT IS POSED OFF ITS ENCODER
  every frame (`Mount.pose`, `HumanoidMission.waist_read`), the LIDAR's band
  levelled through the IMU's tilt composed with its turn; a pose handed no
  reading is refused, never laid at zero. ⚠ The walker and the get-up never
  knew it: a walk takes the legs once it reads home (`Reach.waist_home`) --
  or, its hand-over's budget spent (`STAND_BACK_S` once every arm is at
  ease), with it commanded home -- the get-up walks it home stiff
  (`Reach.hold_waist`). ⚠ Its gains are its
  own (`WAIST_GAIN_SCALE`: at the arms' it rang at 2.7 Hz, a damping ratio
  of 0.27), and it is set going and stopped at `WAIST_ACCEL` only because
  the stand's training turns it so (a test reads training's source). ⚠ THE
  STAND IS RETRAINED ON IT (waist16): at stand4's 0.6 of the shoves
  (`DISTURBANCE_SCALE`; at full size every retrain fell), each sole's
  heading charged off the episode's at 0.5 a radian (`feet_yaw_anchor`: at
  2.5 falling came cheaper; charged a planted phase at a time, a re-plant
  went free and it crept 7 cm a minute standing still); its stance turns
  0.9-1.5 deg as an arm goes out where stand4's turned 4.6-4.8. ⚠ IT HOLDS
  ITS STANCE THROUGH A STEP, AND A PROCEDURE STEPS WHERE IT MEANS TO STAND
  (SimNotes, "The cube and the robot's noise"): stand4 turned it 2.5 deg
  clockwise over one, which had carried the cube to where our procedure's
  left hand could carry it to its mat; waist16 turns it 0.4 and the cube's
  procedure steps aside too (`hands_check.PLACE`), 19.0 of 32 over three
  paired seeds where today's body, stepped in alone, placed 18.3 (each
  set-out its own noise, 15). ⚠ THE LID'S GRIP IS AIMED 2 CM SHORT OF THE
  KNOB'S MIDDLE, BACK LEVEL ALONG ITS FACING (`hands_check.LID`; a test
  pins it at every tilt it tries; SimNotes, "The chest's grip"): the pads
  reach 4 cm past the grip and the rising lid's front edge swings up under
  them -- at the middle, where the grips landed 0.9 cm deeper, they met it
  at 43 deg and this body's lift ran out of reach. Back along the tag's
  normal it climbs the tilted knob, and 2.5 cm short a knob read true
  sticks out past the tips.
- **The humanoid is a `Body`, and walks through the Navigator** (#507
  stages 3 and 4; `humanoid/body.py`, `mission.py`, `walk.py`,
  `odometry.py`; SimNotes, "The humanoid behind Body" and "The humanoid
  walks"): `body_for` builds it by its joints, the one body there is. A
  hand's members are `Body`'s (`reach_routine`, `release_routine`,
  `grip_routine`, `gripped`, `hand_force`; ⚠ `reach_routine`
  is True only of a hand HOLDING at its goal, never on `Reach.done`, which
  a hand stopped short is, and every hand after a fall's stand-up; a fall
  ends a ramp too, and the stand-up keeps the grippers: #520). Its legs are the WALKING policy's while it moves
  (`models/humanoid_walk.npz`, `Pluggy-Humanoid-Walk`) and the standing
  policy's while it reaches, handed over at a standstill with its arms
  home -- or a hand that holds carried at its side (#682, below). ⚠ A BLIND WALKER GIVES UP WHAT RISKS A FALL (rough4, gone): it
  stood still where asked to walk backward or sideways, on flat ground
  too, and the Navigator backs off. ⚠ ITS TERRAIN IS BOXES ALONE: the box soles blew up on MuJoCo Warp's height
  fields, a world in seven, and two runs ended in it. ⚠ ITS MAP IS LAID FROM ITS LIDAR'S POINTS LAID
  FLAT (#581's stage 2, below); the house's walls are a room's 2.4 m (stage 5: over the rover's 1.2 m walls a map of its first LIDAR's 1.41 m plane was empty). ⚠ A HEADLIGHT LIGHTS THE ROBOT'S CAMERAS (brightened, a
  tag decoded 3 cm elsewhere): a scene the robot sees by keeps the house's
  light, and a filmstrip brightens its own tiles alone. ⚠ ITS LIMBS MEET
  EACH OTHER AND ITS TRUNK (`model.LEG_GEOMS`' and `ARM_GEOMS`' pairs): the
  robot's geoms touch nothing of its own but the pairs the model names. ⚠ Its odometry tells the planted foot at 3 mm (`odometry.SWAP_M`:
  a shuffle lifts under a centimetre, and at 1 cm a short step's first
  stride counted backward); sideways it still reads up to a fifth short,
  and the Navigator never walks it sideways.
  The demo's world is `evaluation/counter.py`: #466's chest on a counter,
  seeded (`set_out(k)`), never served.

- **The humanoid climbs the house's flight on its own map, and gets up**
  (#507 stage 5; `humanoid/scan.py`, `odometry.py`, `getup.py`; SimNotes,
  "The humanoid climbs, falls and gets up" and "One walker that sees the
  ground"; `tests/test_humanoid_stairs.py`): the walker that sees the ground
  (`models/humanoid_walk_seeing.npz`, `-Walk-Seeing-Fine`, NOT served --
  walk2 is: it passes Ben's flat-floor rule on the rule's walks, but on its
  own map fell once in 27 more where walk2 never does; serving it is Ben's
  call) is shown the D435's map at its grid (`HeadScan`), laid at
  `mission.DEPTH_PERIOD` (5 Hz; at 10 Hz one robot's real time fell 2.7x ->
  1.8x). ⚠ THE HUMANOID'S CAMERA CASTS UNCULLED (`depth.UNCULLED`): cast to
  its 3 m range MuJoCo skips a plane past 2.75 m from its anchor, and the
  bare floor's camera saw no floor. ⚠ IT IS SHOWN GROUND IT COULD STEP ON: a wall's cell (one
  frame's points taller than `WALL_SPAN_M`) and what joins its ground only
  through a rise taller than `STEP_UP_M` (a counter's top, the deck) read as
  the nearest ground -- training had neither, and shown the flight's walls
  it fell over backwards. ⚠ ITS HEIGHT IS NEVER LAID OFF THE MAP: the planted
  foot on a flight is the one nearer the mapped ground under it (the height
  under 30 % of its footprint, never its highest point), the height moves
  only as the planted sole does, and frames register it on flat cells; laid
  off the ground under a landing sole, it jumped a riser and the walker
  stumbled; under a sole is ground (a half wall's top read 1.4-1.6 m), and a
  sole tipped over a tread's edge is followed by its corner on the ground.
  ⚠ A PLANTED SOLE'S FOOTPRINT GOES INTO THE MAP AT THE LEGS' HEIGHT, the
  camera's cells included: without footprints it climbed no bare flight,
  kept off the camera's cells 6 of 25 -- and a footprint a few cm off a
  flat floor is a step, the flat-floor falls' cause. Coming DOWN a flight
  is the open half: the belief lags 0.7-1.9 m at the foot (it runs down
  faster than asked; its odometry follows a sole in the air, skids and
  flights; the hall gives the matcher nothing along it). A FALL is the get-up policy's (`models/humanoid_getup.npz`,
  getupwall14 of `-Getup-Wall3-Mirror` since #679, every joint): tilt `FALL_TILT_RAD` off the posture
  the legs hold and off upright both, or the pelvis under `COLLAPSED_M` over
  the LOWER sole, handed back once stood still; ⚠ A TIP IS READ OFF THE BOW
  THE LEGS HOLD AND OFF UPRIGHT, THE NEARER (#520, #724; `getup.tipped_past`,
  `Reach.held_pitch`, exactly upright at the stand; a posture leaning back
  off itself; SimNotes, "A fall backward out of a bow"): the IMU is on the
  pelvis, under a waist that only turns, so off upright alone the reach's
  deepest bows were falls, and off the bow alone a trunk going back from one
  was a fall the bow's depth sooner than from the stand, the get-up running
  the body backward on its feet; a forward fall from a bow is the collapse's
  to take (lying on its face is 27 deg past the deepest bow). ⚠ The head is
  charged on its own in training, or it struck at 5.5-6.9 m/s; the
  mission waits out a get-up before a walk takes the legs or the standing
  policy takes them back, and on standing forgets its ground map and
  starts its height again. `stuck_after_s` is
  `GETUP_BUDGET_S` (20), ⚠ TIMED FROM THE GET-UP'S START, WHATEVER ITS
  TILT (#684: off the tilt past 60 deg, a get-up sitting short of it never
  died), a stand under `STOOD_AGAIN_S` (5 s) between two get-ups one
  struggle on one clock; a fall off the landing, or one that leaves it on
  its side FRONT TO A FACE within 0.1 m, still ends stuck (#679; SimNotes,
  "The wall get-up's second and third rounds"). ⚠ WHERE
  NOTHING DIES THE SAME CLOCK ENDS THE RUN (`lifecycle.Stuck`, a
  `MissionAborted`; `HubLifecycle.stuck`, the summary's `stuck`): the
  get-up's hold has no budget of its own, and a flight on a lifecycle
  that is not mortal ran on for good (#684's 13h).
- **The humanoid pair is served in the house, and deployed** (#559 stages
  1 and 4; `humanoid/world.py`, `lifecycle.world_config`,
  `tests/test_humanoid_served.py`; SimNotes, "The humanoid pair served";
  its period in Observatory.md; the site draws it off `home_humanoid_pair`'s
  scene and recording, `protocol/`):
  `home_humanoid` is the house with its own fixtures (below, "Generated
  worlds"), its jobs the hands' on the storeroom's counter (below), the
  pair colliding (`humanoid.world.PAIR_BITS`; the pair's bullet below). ⚠
  IT CHARGES AT ITS STATION (below); a world with no charger
  (`HubLifecycle.charger` False) ends a charge at once (`NO_CHARGER`) and
  sends it to none. ⚠ Its restart keeps parity (`HumanoidMission.kept_state`:
  its drivers' steps and targets, the gains they set in the MODEL, its
  senses' noise, its reach, its reckoning's planted foot, the walls its
  layer is kept off, ⚠ its MODELS OF ITSELF as last posed, which the band
  and a look are placed through until the next tick, `SelfModel.kept_state`;
  ⚠ and the station as its dock last saw it, which its unplug places the
  station by, where that station is chosen back -- `HumanoidBody.kept_state`,
  #801: unkept, a restored unplug looked afresh and parted from the same
  charge in one process; forgotten once an unplug takes the plug out, and
  by `forget_world`); its periodic save never with a hand out
  (`Body.working`) -- a run's end and a stop past its bound save one
  (#804), and the restore ends the routine that moves it; a test saving on
  a step every controller's period divides read a fresh reach as kept.
  ⚠ #558's two levers: a plan held `REPLAN_HOLD_S` (the Navigator's; it
  replanned every step its waypoints ran out short of the goal) and the
  walls grown in the camera's window -- ⚠ and the way past a robot asked
  aside is planned AFRESH (`_route_past` -> `_plan_near`): answered by the
  memo, nobody was asked; so is a plan the drive drops because the world
  moved (a robot fell, rested or got up; a hold). ⚠ IT RESTS STANDING
  (`humanoid/way.py`: no motion command for `REST_S`, 8.6 s, no walk of its
  own, no hand out, on its feet) and is asked aside by #415's ONE rule and
  walk (`HumanoidWay`), beneath whatever routine holds it, its posture the stand's before
  the walker takes its legs, and ended by a routine that takes them, a
  stand-up or a true death (`drop_aside`, #580); its
  front stop backs it off within the step, never ends it (ended, 3 doors of
  6 never began). Without it two humanoids jammed a door for 500 s of a
  minded day. ⚠ NEVER WHILE ITS PLUG IS IN (`plugged_in`, the port's
  catch, its refusal "charging", stage 4): asked aside, it walked off with
  the plug in its port and pulled it out -- read off the plug, never
  `Body.docked`, which a restart forgets with the plug still in. ⚠ ITS
  WALKS KEEP OFF NO PLATE (stage 4; its shock plate is off): kept off the
  pads it knew, one standing on a pad as it found the sign planned no walk
  off it. ⚠ A TOPPLE IS READ OFF THE POSTURE THE LEGS HOLD
  (`Body.held_pitch`, stage 3; `HubLifecycle.down`, what the other robot
  keeps clear of): a reach's deepest bow is 63 deg of pelvis tilt, past
  `TOPPLE_TILT_RAD`'s 60 -- and off upright where that is nearer, as the
  fall watch reads a tip (#724: off the bow alone, a body upright under it
  was `down` while its watch had it standing).
- **The humanoid charges by a cable it plugs into itself** (#559 stage 2;
  `activity/station.py`, `humanoid/charge.py`, `tests/test_station.py`;
  SimNotes, "The humanoid's charging station"): a station on the living
  room's wall (where the quadrupeds' dock lay) -- and since #560 one in
  each building, the research center lobby's and the mall concourse's, each
  its own tag pair (58-59, 64-65, 66-67; `humanoid.world.stations`) -- a
  plug on a tool balancer that draws it
  home into a cup, a magnetic RoPD port on the torso's front (Ben,
  2026-10-30: no trunk point is in a head camera's view). ⚠ WHICH STATION
  IS THE BODY'S TO CHOOSE, ONCE A CHARGE (`Body.choose_station`, #560;
  SimNotes, "The grown world"): the one its plug is in, else the nearest
  by a walk over its OWN map (`Navigator.nearest_by_walk`; from the park's
  west sidewalk the house's is nearer as the crow flies and further by
  every way round the fenced park), and a lost robot fixes off whichever
  station it sees and charges there (its pair says which; the loop walks
  to that standoff after); kept across a restart (restarted plugged in at
  the mall, an unplug reached for the house's plug). The station is an
  activity of two CATCHES, each a weld taken where the plug is and drawn to
  its seat: the port (off past 20 N, the sheets' minimum) and the cup (off
  only to a pull straight out). ⚠ A CATCH TAKES ONLY A PLUG NO GRIPPER PAD
  HOLDS: held, the port fought the hand past 20 N again and again, and the
  cup never took a carried plug back. ⚠ THE FUNNEL ROUND THE PORT IS THE
  CATCH'S (70 mm, 22 mm across), as the cup is: the hand knows where it holds
  a plug to 1-2 cm. ⚠ The port re-arms only beyond the funnel's reach; the
  plug's spin is damped apart from its swing (one 0.5 blew it up). The
  routine is OURS, off its senses (the station off its two tags 58-59, the
  port off its model of itself): the open jaws slid along the plug's axis,
  never in from its side; pushed to the body and LET GO; a miss fetched
  again from the cup a step aside; the seat never more than 3 cm nearer the
  station (the walker barely backs up: an undock turns away). ⚠ THE PLUG-IN
  TAKES THE SEAT AS THE WALKER LEAVES IT (`charge.GRIPS`, stage 3): the
  fingers swung 20 deg toward the plug's back, the grip 1 cm further back
  (straight across, the standing arm reached the parked plug only from 3 cm
  behind the seat), straight across where that hand's way in is barred; the
  port read once the hand holds the plug. ⚠ A SQUEEZE ON A PLUG A CATCH
  HOLDS BEGINS AT 5 N: shut at once, the first pad pushed a seated plug off
  its catch. ⚠ LOST, IT LOOKS BY ITS HEAD'S CAMERA AND WALKS NEARER BY WHAT
  IT SAW, NEVER BY ITS BELIEF (`HumanoidBody.lost_routine`, #572 stage 3;
  SimNotes, "The station found from far off"): a look round where it
  stands, then viewpoints outward from where it believes the station is (a
  find's search), and seen, to `charge.NEAR_M` out of the station as the
  look placed it (`charge.rough`); a look that fits it near (`near_fit`,
  the colour imager's or within 1.6 m the head's) is a fix (`_fix_at`, the
  anchor's too), ⚠ NEVER A FAR ONE: past 2 m the pair's facing reads up to
  40 deg off. Searched too after walks that never got there (unless the other
  robot stopped them), bounded by the pack; the walk itself is given 6 s a
  metre of the straight line (`CHARGE_WALK_S_M`). ⚠ A SQUEEZE HOLDS THE PLUG ONLY AT THE JACK'S WIDTH
  (`PLUG_GAP_TOL_M`): wider is the station's boss, and the hand draws back
  along the plug and grips again. ⚠ THE UNPLUG LETS GO AT THE CUP'S MOUTH
  (`CUP_SHORT_M`): carried to the seat, the plug was driven into the boss
  and the robot fell. ⚠ THE UNPLUG BEGINS AT ITS SEAT TOO (#703;
  `charge.unplug_routine`'s back-off, `UNPLUG_IN_M`; SimNotes, "The unplug
  after a long charge"): plugged in, the balancer's 2 N creeps the standing
  robot in, 7.5 mm a minute from where it docked and turning it, until its
  plug meets the box 18.3 cm past its seat (20-25 minutes); from 10 cm in
  the arm's way out behind the plug drove its jaw into the wall beside the
  station and the box -- so further in than 6 cm it backs off to
  its seat first, never turned on the spot first (pinned, a turn swings
  the plug across the box's face), by the station as it last saw it,
  and a failed try goes again off a look of its own; a charge's end that
  left the plug in says so (`UNPLUG_FAILED`, its tries' trace the log's
  alone). ⚠ AFTER A CHARGE ITS OWN CLOCK SAYS WAS LONG ENOUGH TO CREEP, THE
  FIRST TRY STEPS STRAIGHT BACK FIRST AND LOOKS (#703's option 2, Ben's
  call of 11-23; `charge.crept`, `CREPT_AFTER_S` 300 s,
  `HumanoidMission.plugged_t`, set by its dock and kept across a restart):
  the creep its clock gives and `CREPT_PAST_M` (5 cm) more, whatever its
  belief says -- live, docked, the belief walked 0.13-0.21 m off the body
  with every fit `ok` and hid the creep, and the hand failed 3 times of 8 --
  then the station as a plain look of its own places it, which sees the
  pair only from about its seat or further back; a charge whose length it
  does not know (a save from before the clock) steps back as far as a creep
  goes. ⚠ One that fails twice
  leaves the plug in, and after the undock's turn the rope pulls it into
  the port's face, which the catch holds: the walk stalls. ⚠ A TRY'S HAND IS PLACED OFF A LOOK OF ITS OWN, TAKEN
  STANDING STILL, THE STATION CARRIED AS THE FEET CARRY IT (#596;
  `charge._carried`, `LOOK_SETTLE_S`; SimNotes, "A plug-in that missed
  every try"): moved as far as the belief moves its stance, never turned
  with it -- standing, the feet turned 1.6-7.7 deg where they stood while
  the belief moved its stance 5-25 mm, and a hand sent through the
  believed world missed the same way four times; a look just after a step
  read the trunk's tilt 0.5 deg off; the port read at each move. ⚠ THE
  PLUG IS LET GO WHERE THE PUSH STOPS, pressed on the body: put back on
  its line after (the push slides the hand 6-11 mm), it was let go 9-12 mm
  off the body and the port missed 20 let-goes in 140 seats. ⚠ A STEP TO
  THE SEAT WALKS BY ITS LEGS' RECKONING (`step_routine`, #581's stage 2):
  the band's matcher at the station, its
  corrections walked as steps, stopped one 3.6 cm inside the seat, and the
  walker cannot back up so little. Measured: plugged in from 139 of 140 seats over the
  seat check, all but one at the first push (#596: staging 138, its pushes
  missed 43 times), unplugged all of them; from round the standoff 33 of 33
  at a push each (#596) and on #581's stage 3 head 16 of 16 from across the
  house, a dock that never got in going again from the standoff, once a
  charge (#572 stage 3: the walker cannot back off a step 4-5 cm inside the
  seat); ⚠ ITS
  BELIEF SET 1-5 M AND 5-20 DEG WRONG, 121 of 123 docked and, explored
  first on a map laid through it, 23 of 27 (staging, the same starts: 14
  and 1), every search begun within 5 m of the truth finding the station
  (109 of 109), and 6 of 38 begun further off, across the street, running
  out of their 600 s outside the house's south fence (#572 stage 3;
  SimNotes, "The station found from far off"); 52 of 52 with it 0.4-1 m
  wrong (#596; staging 51, the miss a plug the port never took); 339 W net;
  the reserve 19.5 Wh, to the nearest station from the park's west sidewalk
  (18 to the one station before #560). On the waist's body, each trial its
  own noise (#560's seeds stage, one pod; #622's one realization in
  brackets): 36 of 36 round the standoff at a push each (36), 139 of 140
  seats (138), 16 of 16 lost near and walked in (16, 16), lost far 114 of
  123 (112), 8 of its 9 misses across the street.
- **The humanoid's LIDAR is a Livox Mid-360S, upside down in its head,
  and its map is laid from its points laid flat** (#581; `perception/lidar.py`,
  `HumanoidSpec.lidar_z`, `model._head`, `HumanoidMission._scan`/`maps`,
  `tests/test_lidar.py`; Parts.md, "The LIDAR"; SimNotes, "The 3D LIDAR on
  the head", "The band served" and "The sensor in the head"): a frame is 15 rings 4 deg apart, -52 to
  +4, 360 bearings each (Ben's call 3: 30 ran the served pair at 0.97-1.15x
  real time on the deploy box, 15 at 1.17-1.42x; as served, 1.40-1.41x),
  ONE `mj_multiRay`, with
  its sheet's range and angle noise and its 0.1 m blind zone (no reading, as
  a self-hit is none); its robot's own returns dropped, another robot's split
  out (#316), its noise its robot's own (`imu.seed_for`). ⚠ WHAT A HAND HOLDS
  IS NO RETURN (#682, Ben's call 5; `HumanoidMission.HELD_DROP_M`,
  `HELD_DEPTH_M`, `_held_drop`, `Lidar.band`'s `drop`): every return within
  0.16 m of a grip that reads held -- in the depth camera's frame, 0.12 --
  placed off the robot's model of itself, never the simulator's geoms, is
  neither a point nor a ray that went on (a bearing it stopped reads nothing,
  never free): seen, 7 of 10 holding poses never arrived, the front stop
  backing the robot off its own plate. ⚠ THE LIDAR'S RADIUS LIES BETWEEN TWO
  MEASURES (#762; `tests/test_self_filter.py`): over what a carried candle's
  own returns need at ONE sigma of its range noise -- its farthest point the
  rings reach at the carry pose and the 3 cm the model may be off the true
  grip, 0.154 (at 0.12, #736's candle fired the front stop on a fifth of the
  scans carried and every carried walk crawled) -- and narrow enough for the
  front stop to see the pass's edge beside a carried fork or plate as its
  walk begins (its nearest point 0.13-0.27 m from the grip: at 0.16 the front
  stop still fired on it in every trip it did at 0.12; at 0.25 in three of
  five, on a third as many scans, and the walk turned into it, the fork on
  the pass's face twice as often). ⚠ SO IT LEAVES WHAT IT CANNOT COVER: a
  candle still fires the front stop on 1-6 % of the scans carried, and a
  fork's head (0.24 at two sigmas) is laid in the map on a fifth to a half
  of them. ⚠ THE DEPTH CAMERA'S IS #682'S, a cup or a candle whole (its
  noise a few mm): a plate's rim and a fork's head stay in its frame, which a
  reach's swing, its trunk and a step's knee room are judged against (at
  0.20 the pass laid no better; SimNotes). ⚠ THE MAP'S SCAN IS
  THE BAND (`Lidar.band`): per bearing the nearest surface 0.15-2.2 m over
  the floor, levelled through the IMU's tilt and set over the floor by its
  model of itself -- the fences, the tables, the couch with the walls -- ⚠ its
  floor rising 2 deg a metre out (`BAND_RISE`: walking, the IMU's tilt is off
  1.8 deg at its 95th percentile, and the floor 6.9 m out read 0.22 m up), ⚠
  laid while the trunk is within `MAP_TIP_RAD` (12 deg) of the posture its
  legs hold, bowed too, never while the get-up has it (`maps`; gated on level,
  a bowed robot neither mapped nor matched). ⚠ A SURFACE IS READ BY ITS
  RETURNS' MEDIAN, never the nearest return (the least of a dozen read every
  wall 6 cm short). ⚠ A BEARING IS FREE ONLY OFF A RAY THAT STAYED IN THE
  BAND TO MAX RANGE AND BROUGHT NOTHING BACK: behind stage 1's post one
  ray peeking past laid its bearing free to 8 m through the wall behind,
  every bearing round as the robot turned; a return the part dropped is no
  reading, and the band's floor RISES to meet a ray under level. ⚠ A SCAN
  IS LAID FROM WHERE THE SENSOR IS, levelled (`Scan.origin`): bowed 52 deg
  it is 0.54 m ahead of its place upright, and laid from that place, free
  bearings ran up to 0.5 m through the wall behind. ⚠ NEARER THAN WHERE ITS
  STEEPEST RAY COMES DOWN THROUGH THE BAND'S FLOOR (`Scan.free_from`, about
  1 m) A BEARING CLEARS NO WALL (`OccupancyGrid.update`): its rays pass
  over what is lower, and cleared a low thing mapped from afar; it lays
  floor where no wall was seen, or a robot amid cells it never saw from afar
  -- every boot, every stand-up -- found no frontier to explore. ⚠ NOR
  BEHIND ANOTHER ROBOT NEARER THAN THE ROOM (the rings over its head read
  the wall beyond), NOR ANY TILTED PAST `CLEARS_TILT_RAD` (30 deg: bowed,
  the steepest rings turn past straight down onto the bearings behind, and
  a low box 2 m behind was cleared on 8 bearings of 9). ⚠ A RAY RUNNING
  ALONGSIDE THE SURFACE IT ENDS ON, WITHIN `GRAZE_M` (0.15 m) TIMES
  cos(slant) OF IT, CLEARS A WALL ONLY AT `sin(slant) ** GRAZE_POWER` (4)
  OF A CLEAR (#712;
  `OccupancyGrid.update`'s `graze_m`; SimNotes, "A thin wall met at a
  graze"): laid 7-10 cm off, the alley's grazing rays erased the research
  center's 4 cm south wall, and the map's walk from the mall read 26 m for
  43. ⚠ NEVER A VETO: vetoed, every copy of a wall that a belief a few cm
  off had laid was kept, and the belief held to it. ⚠ ITS SLANT IS READ
  OFF A NEIGHBOUR'S END AT LEAST `SLANT_CHORD_M` (0.15 m) AWAY, THE LARGER
  SINE WHERE BOTH WAYS READ ONE (`_slant`): off the next end the range noise
  read a near wall as a graze, and so did an edge's jump; and the one way
  where only one reads (a graze's far ray has a miss beside it). ⚠ THE
  HEAD IS BUILT ROUND IT (stage 3, `model._head`; Ben, 2026-11-01 and 11-02:
  the post was fragile, and a crown narrower than the face read as mounted
  over it): one
  cylinder above and below its window, open all round (its manual: nothing
  in its field, "including glass") but where a fin carries the cap and where
  panels round the back half close it under -26 deg -- the rings the band's
  walls and fences come off, -24 and up, pass over them, the steeper meet
  them (#572's probe pins every outdoor place as without them; a back closed
  to every ring over +-55 deg left 3 % of the loop unpinned). Every part
  collides, none is in a camera's view, none in the part's whole field but
  the fin and the back, and no plane meets the unit before the head (18 mm):
  each a test. Its rays leave `lidar_z` over the hips (0.68, 1.41 m up), 4
  mm over the lowest from which its steepest ray clears the navigation
  camera's front. ⚠ ITS RAYS SKIP ITS OWN HOUSING (`Lidar._housing`, the unit's own body): cast from inside it,
  every ray met it. The level ring stays for the instruments and as the
  Navigator's default scan; nothing the humanoid decides reads it since
  #572's stage 3. ⚠ NO CUTOFF ON THE CAST: MuJoCo culls a plane by its
  centre. ⚠ A GEOM PAST A SENSOR'S REACH IS LEFT OUT OF ITS CAST, WELDED
  TO THE WORLD OR NOT (`perception.cull.Cull`, #560, #775; the LIDAR's and
  the depth camera's): every geom costs every ray, reachable or not, a body
  with no bounding-volume tree in full (the place's dishware) -- judged
  afresh each cast where the cast meets it. ⚠ NEVER THE SENSOR'S OWN ROBOT,
  NOR A ROBOT THE DEPTH CAMERA FILTERS: it reads them past its range gate
  (`self_fraction`, and whether its peer stream draws), so a geom that moves
  leaves a depth frame only past the farthest such robot in its view
  (`Cull.farthest`). Every reading is as it was before #775, bit for bit,
  noise streams included (`test_cull.py`); ⚠ but against no cull at all,
  #560's welded cull parts the pair's depth camera's `self_fraction` and
  peer draws (never its z or points) where a far wall hides the other robot
  past the gate, 9 and 7 of 600 pair poses (SimNotes, "The cull for what
  moves"). ⚠ WHAT IS PUT AWAY
  IS IN NO CAST (`cull.PARKED_GROUP`, 3; the restaurant's dishware between
  its jobs): every cast leaves the group
  out, the cull off or on, and MuJoCo's cameras draw groups 0-2 alone. ⚠ AND
  A CAST LOSES NO BODY IT MEETS (#657; `cull.static_inertials`; SimNotes, "A
  ray through a body MuJoCo's cull left out"): MuJoCo 3.10's `mj_multiRay`
  skips a body by a sphere misplaced where its inertial frame is turned, and
  rays went through 6 % of a dining table's top (a 7 cm short `measure`), so
  EVERY BODY WELDED TO THE WORLD stands on an `<inertial>` unturned on the
  middle of its box, its mass and inertia as compiled -- the house's written
  into its file by its generator, what a world puts in at load set by
  `cull.fix_static_inertials` (`home_spec`, `counter.model_of`), and a
  `storeroom.redraw` copies only what moves; a test reads every such body in
  every world. A body that moves keeps the bug (at worst 1.2 % of a fork's
  rays): its inertia is physics.
- **A humanoid is told its own body and world** (#559 stages 3 and 5;
  `Menu.kinds`, `hands_procedure_rule`, `steps.served_hand_facts`;
  `tests/test_humanoid_words.py`; Overseer.md §8b): ⚠ ITS WORDS ARE THE ONLY
  WORDS -- the rules, the reward table's rows and the constitutions are what
  the served pair reads, byte for byte (stage 5 took out the quadruped's
  text and the swaps that made the humanoid's from it), and a test reads
  every prompt, turn and context for the quadruped's world (#579 took out
  the last of it: the form's `board`, `program` and `answer`, an offer's
  `needsAnswer`, the context's `rack`, the other's `carrying`). Its reward
  table is its world's rows (the charge's, a procedure's, a ticket's and
  its jobs'), `rate` only where there are boards; its
  procedures are its practice's hands, every switch on, its walks over its
  map (`drive_to`, `face`), `find` where its world has places (the
  readings `find.x`/`find.y`/`find.facing`, in its map), no bumper, and its
  rule carries the practice's language and body over its world's facts byte
  for byte (less "Both grippers start shut").
- **The humanoids' first jobs are the hands' four on the storeroom's
  counter** (#559 stage 3; `home/storeroom.py`, `humanoid/places.py`,
  `tasks.HAND_JOBS`, `HubLifecycle._watch_job`/`_grade_hands_routine`/
  `_set_out_job`, `challenge/solutions.py`; `tests/test_hand_jobs.py`,
  `tests/test_humanoid_places.py`; Challenges.md §11, SimNotes, "The
  humanoids' first jobs"): a counter against the research center's
  storeroom's east wall, put in at load (`storeroom.attach`), the chest,
  drawers, cupboard and cube each square where its check's set-outs' middle
  had it, a row of 120 mm tags (60-63) on the wall over them. `open_chest`,
  `open_drawer`, `open_door`, `place_cube`: procedure jobs (below, "A
  procedure job has no errand behind it"), each its prop's target and its
  own row (paid, `shown: false`: shown where a world names it,
  `Menu.kinds`), graded by its check's evaluator. ⚠ WATCHED FROM THE CLAIM to the hold after `done`: a fall on
  the way fails it; its `minutes` count from the claim; its readings ride a
  restart (`jobWatches`). ⚠ A FALL ENDS IT THERE (#701; `_fall_step`, on
  the seam every step, the one settle there outside a charge trip or the
  day's end: its run ended at the fall): the fall its call, the grade's
  hold from it and until it stands again, alive (a prop set out beside a
  get-up or a body lying dead is set out under it), one verdict the fall
  first, its prop free after, out of `heldTasks` from the fall -- held
  on, a cupboard stayed booked 985 s past the fall that had failed its
  job; a `done` after it is #648's line, a job whose `done` is holding
  that grade's, a job taken again a try of its own, its call kept across
  a restart into any world (`fallen`), and no run-out takes it
  (`_fell_holding`). The rule says so. ⚠ HELD PAST ITS MINUTES IT IS
  FAILED (#602;
  `Task.out_of_time`, `HubLifecycle._run_out_held`): ending only on a
  `done` that could only fail it, three held jobs booked all three of the
  counter's props, and nothing was offered from 02:22 UTC on 11-03; a
  `done` pending is the grade's. ⚠ AT ITS HOLDER'S PASS OF THE DAY LOOP,
  AND ON THE SEAM ONLY ON A CHARGE TRIP OR ONCE ITS DAY IS OVER (`_day_over`,
  #654: no pass is left) (`_charge_trip`, ⚠ never `state`,
  which a trip leaves at `CHARGE`: a grade after one was cut mid-hold and
  banked twice): freed on the seam mid-procedure, its prop was set out
  under the procedure still working it; left to the pass, a 74-minute
  charge held one 69 minutes past its limit. A job is settled once
  (`_settle_job`). ⚠ A true
  death fails its robot's jobs in that robot's own records. ⚠ ITS HOLDER
  IS SHOWN IT, and the time it has left (`heldTasks`, `leftS`): without it
  the robots spent their recalls finding out when they took it; ⚠ `leftS`
  is the ask's, and the rule says the clock runs on while it thinks (#689,
  Overseer.md §2b). ⚠ EACH OFFER DRAWS ITS PROP'S HIDDEN DYNAMICS
  (`TaskKind.draws`, the board's seq) into the compiled world and sets the
  prop out, ⚠ ITS SENTENCE SAYING WHEN (`{offered}`, #659, TaskPattern.md
  §2; a test reads it as offered, past `MAX_DESCRIPTION`'s silent cut), its
  activity renewed in place (`renew`), put back after a
  restart (`restore_jobs`, in `begin`, before the activities' kept
  state; the counter, the restaurant's table and the shop's shelf are
  `home.jobs`' three areas, one interface -- the shelf's stock served with
  its job, `store.SERVED`, #736; ⚠ its full task, the stock on the same cart
  in the loading zone (`stock_shelf_far`, #761, NOT OFFERED: `store.set_outs`
  by kind), puts the rack's tags 85-86 into no served house, `store.LOADING`,
  so a flight puts them into its own and nothing served moves), and an offer made between the world's last save and a crash has
  its prop set out again once the world is back (`set_out_unseen`, off the
  board's count the save keeps, `boardSeq`, never a stamp; #610); ⚠ NO
  OFFER LANDS ON A PROP A ROBOT IS TOUCHING (the producer's
  `busy`): set out from under a hand, a drawer left out was paid for
  nothing; ⚠ NOR WHERE A ROBOT'S PART STANDS IN THE WAY OF WHAT IT SETS
  DOWN (an area's `in_the_way`, `_unoffered_props`): the shop's cart, a
  mocap box on the aisle's floor, up to its stock's top (`STOCK_TOP`) --
  the loading zone's too where a house has it (#761) --, and
  the table's pieces and card, every kind's spots at once, offered or kept
  for its offering (keyed to the rotation alone, a rotation changed by data
  would set pieces into a hand: so set_table's offers also wait on a hand
  over the pass's counter or the kitchen shelf's board) -- a part's
  bounding sphere within 5 cm (`CLEAR_M`); put away they touch nothing, so
  contacts saw no one there. It holds every table offer while a robot's
  part rests at a spot (a hand left out over it), and a restart's set-out
  held back so, or saved held back, is put away and set out once it moves
  (`set_out_unseen`, `placed_away`, `_set_out_held_back`: left as the save
  had it, it lay under the floor live, round 3); the put-away never waits on
  it. ⚠ WHILE A SET-OUT IS HELD BACK, ITS OFFER IS SHOWN TO NO ROBOT AND A
  TAKE OF IT IS REFUSED, SAID IN HISTORY (#802; `HubLifecycle._held_back`,
  `shown_offers`, `_claim_task`, `HELD_BACK`; Webserver.md, "A restart is a
  continuation"), never by leaving the holder out of the check, which sets
  the cart down inside it. ⚠ No robot is told it stands in the way, as the
  producer's `busy` tells none; a job held before such a restart is left as
  it was.
  ⚠ THE TABLE'S KINDS SHARE ITS ONE TARGET AND ITS ONE SET
  OF DISHWARE, so one is offered or held at a time once more than set_table's
  is offered (the producer books a
  target any open task names; `test_the_tables_kinds_stand_one_at_a_time_on_the_served_cadence`):
  a target of its own a kind, and an offer would set the pieces out from
  under another's job. ⚠ Its `find` (`HumanoidPlaces.find_routine`, its world's places
  `world_places`; below, "Places, not coordinates") looks with the head's
  NAVIGATION camera, placed through its odometry's model of itself; a find
  stops at its tag's first sight, so its facing may be only where it was
  seen from: the references find the row's neighbour first (one tag seen
  from the lobby left a robot 28 deg off, and its arm's way home toppled
  it), then turn once off the handle's tag to each prop's `STANCE`, a
  little left of square (squared, the way home pushed the drawer back in).
  OFFERED: the drawer, the door and the chest, 16 minutes each (3x the
  slowest pass, 313 s), each paying 90 (Ben's call); and the cube on the
  table's terms since #560 (9 minutes, `CUBE_MINUTES`, 3x its 180 s from the
  mall's station, its area remembered, Ben's call: 3x the tour's 159 s left
  a claim there about 300 s to write in; paying 51),
  its reference placing 28 of 32 draws over the tour, its bar 24 -- ⚠ ITS
  TRIES READ AGAIN (`hands_check.PLACE`; SimNotes, "The cube from the
  tour"): a try that failed moved the feet 3-7 cm and the next aimed at the
  first read, and a lift that lost the cube is a try that failed. The
  others' bar is 6 of the 8 draws `solve.py --from tour` flies first: on
  the waist's body, each draw its own noise (#560's seeds stage, one pod),
  8, 5 and 8 of them, and 31, 28 and 32 of 32 -- ⚠
  THE DOOR UNDER ITS BAR AT ITS 8, Ben's call (the one realization every
  draw shared before, on the same pod: the door 7 of 8 and 30 of 32, the
  chest 6 and 25; today's body on #560's stage (a) pods: 8, 8 and 7 of 8;
  the reach planned where the robot stands, on #627's pod: 8, 8 and 8 and
  30, 29 and 32 of 32, where the tree before it flew 8, 7 and 8 and 30, 28
  and 32).
- **A table set is #560's first task, built into the served world and
  offered in the rotation** (`activity/dishware.py`, `challenge/table.py`, `home/restaurant.py`,
  `counter.table_set_out`, `hands_check.TABLE`, `practice.py --job table`;
  `tests/test_table_job.py`; Challenges.md §12; SimNotes, "Setting a
  table" and "The table set served"): a plate, a fork and a cup laid at a
  place card on the restaurant's dining table 0, the dishware beside the
  place (a walk carries a hand that holds at its side since #682, below; the
  lay walks with none).
  ⚠ The set-out stands at the SERVED table, a top on legs, table 0's south
  chair away (crouching to reach, a robot met a one-box table with its
  thighs at about 200 N). ⚠ A DROP IS A FREE PIECE'S FALL (`table.Watch`,
  and the cube's `place.Watch`, Ben's call): read at every step, the cube's
  line failed cubes held fast in a swinging carry. ⚠ Our procedure lays the
  place from ONE STANCE left of the start on the waist's body (SimNotes, "The
  table's reference on the waist" and "The lay from the tour"): 24 of 32 at
  set-outs 0-31 (the bar 24), one pod, the procedure the served lay is. ⚠ ITS LEFT GRIP CARRIES
  ONLY TAKEN HALF A TURN ROUND (#560 (c2)): the reference asks it the other
  way round, tilted 60 deg; each reach is aimed at its grip (#627), a carry
  by `pull`. Tags 90-93; 76-89 are left for the store's. ⚠ EVERY OFFERED
  KIND'S ROWS AND OFFER SAY EACH SIDE AS THE ROBOT'S OWN AS IT FACES THE
  CARD ("to your left") -- the grader's left is the diner's -- AND ITS
  DIRECTIONS SAY WHERE AN OFFER SETS ITS PIECES OUT, EACH KIND ITS OWN
  (#723; `places.json`'s `byKind`): on the table near the card, none where
  it goes (`set_table`'s, the area's own), on the pass's counter, or in the
  kitchen on its shelf's third board -- two tests read the side off
  `table.place_frame` and each kind's words against its own set-out, 32
  draws each. ⚠ SERVED, ITS DISHWARE IS PUT AWAY BETWEEN JOBS (`restaurant.attach`, `dishware.park`/
  `place`): a metre under the floor, contacts off -- ⚠ the BODY's
  broadphase masks with its geoms' (switched alone, the pieces fell 4 m in a
  second) -- weight held (`gravcomp`), in `cull.PARKED_GROUP` -- ⚠ EVERY
  `mj_setConst` GOES THROUGH `dishware.set_const` (the two `redraw`s'; a
  test fails on a bare one in `src/`):
  it counts afresh the bodies whose weight is held (`ngravcomp`), MuJoCo
  holds none while that is 0, and counted with the pieces set out -- the
  pair sets a place out twice, and a counter prop's set-out comes while the
  table's is out -- a put-away after let them fall at g, put back and said
  every second (Observatory.md, the period of `loop-k4`;
  `tests/test_table_job.py`); an offer sets it out where
  set-out k lays it (`_set_out_job`) and a sweep puts it away once no job
  holds the table, never from under a hand (`_put_away_step`); the pair's
  speed with it 0.915x, without 0.903x (one pod). ⚠ `set_table` IS ONE MORE KIND IN THE
  ROTATION (`cadence.json`'s `home_humanoid`) since its reference
  (`solutions.TABLE`) laid 24 of 32 over the tour, its bar written first
  (a fall fails its try; 12 on the tree before it; SimNotes, "The lay from
  the tour"): ⚠ the lay holds in a patch of stances a couple of cm wide
  (nearer than 1 cm of the check's start the cup's reach stands up, further
  than 2 cm it bows the plate's tag out of view; under 14 cm left of the
  card's line the fork's posture flips), and a step walks in whole
  strides, so the walk steps out what it leaves across the card's line off
  two looks, squares itself by its own reckoning past 1.5 deg, and the lay
  carries what it read through its step's own turn; ⚠ the cup's reach is
  aimed inside the band its shallow posture holds, a pull carrying it the
  last of the way; ⚠ the left arm lifts 9 cm before its way home (at 6 a
  hand nearer the table struck its edge going home). On draws nothing was
  tuned on, 46 of 64 (the 24 and the 46 are the tree before #799). ⚠ A left
  reach that took more than 3.1 s is taken back and asked again from home
  before its jaws shut (#799; SimNotes, "A fork's reach planned deep": at a
  knife edge the fork's reach planned a square deep bow, and its carry from
  that crouch swung into a deep bow turned the other way, onto the table's
  top; on one pod the table's 192 flights a tree laid 175 for 164 and fell 0
  for 1, the bar's 32 draws over the tour 28 for 27); ⚠ the source sits at
  2,983 of the language's 3,000 characters, the served lay at 2,988. 14
  minutes, 79 points (90 for 16 minutes pro rata,
  Ben's call), 9.82 Wh from the dearest station (`energy.json`). ⚠ ITS
  PLACE LAID FROM THE PASS IS A KIND OF ITS OWN, OFFERED on Ben's word of
  11-30 once its bar was met on the release tree (A3 read it under its
  tour half, 22 of 32; B8's three levers met it, below; Challenges.md §12) (`set_table_pass`, #682's stage C; `counter.pass_set_out`, the kind
  choosing the set-out, `restaurant.SET_OUTS`; `solutions.PASS` over
  `solutions.LIBRARY`; `solve.py --feature pass`; Challenges.md §12; SimNotes,
  "The place laid from the pass"): ⚠ its pieces lie near the pass's dining
  edge -- a carried piece hangs under the pass's 0.90 m top, 0.32-0.35 m
  ahead, so a walk's hand-over clears the counter only 0.37 m off it -- and
  ⚠ its reference grips the plate's wall 1 cm lower than the table check
  (there the pads' tips catch 0.7-0.9 cm of the wall, and carried it fell
  in 37 of 42 legs) and ⚠ grips the cup AT ITS MIDDLE (aimed 2.5 cm short,
  as the table check's 3, the cup's side met each pad only at the
  fingertip's corner and carried, it crept out of the jaws in 20 of 32
  flights a walker; at the middle none of 64), ⚠ brought down to it by
  `move_hand` (by `pull` it drifted onto the lid's rim), ⚠ takes the plate
  from 0.50 m and brings it back by `move_hand`, never `pull` (that far, a
  pull bowed over the counter and fell), ⚠ in two moves, the last to no
  nearer the body's middle than 0.25 m (in one, a grip near the middle took
  the waist turned 30-60 deg and fell, 3 of 64 legs), ⚠ eases it before its
  let-go (let go tilted, it dropped), ⚠ brings the fork back in ONE pull, to
  0.33 m (one of 0.24 m or more bowed 31 deg, stood up out of it and fell, 6
  of 21; on to 0.21 in a second, the gripped fork's pull took a posture about
  once in 300 legs, its feet moved and the hand-over fell), ⚠ steps the card
  ahead before the plate's put-down where its hand would go nearer the body's
  middle than 5 cm (under 4.5 cm it found no posture or bowed 0.95 rad, the
  waist turned, and dropped the plate or fell, 7 of 21), ⚠ steps sideways
  before the cup's put-down where its hand would go further right of the
  middle than 20 cm, and before the fork's where further left than 17 cm,
  held to that line again after its step as the shelf's is (there the reach
  took no waist turn, its pull down crouched and the feet swivelled 3-7 deg
  under it: 25 of 44 cups within 2.5 cm, 75 of 75 nearer; aimed 17-18 cm
  left, the fork's pull down ended out of reach above the table 4 times in
  40 and the fork was let go up to 8 cm over it),
  ⚠ looks at the card again once the cup is set down and still held, and
  where the cup's place lies 1 cm or more from where its hand was sent slides
  it there on the table, 5 mm up from where its press left the hand, never
  lifted or pressed again, and lets go where that move ends (the reach and
  the pull down turned the stance under it, 0.6 cm a degree;
  `PASS_CUP_SLIDE`, the loop of 11-30's B8: lifted 1.5 cm, the move swung out
  of reach about 7 cm and the second press drifted the cup 1-2.7 cm; ⚠ never
  taken back by the shelf's undo, whose `go` dragged a cup the jaws no longer
  held across the table at 0.56 m/s), ⚠ turns the plate's trip
  left 0.10 rad after its walk to the pass (the walk's `face` stops a median
  5.6 deg short of square, and from a stance turned right 8 deg or more the
  hand-over swung the plate into the pass's top, a drop), ⚠ tries the
  cup's pick again where its descent is held back on the lid (every such pick
  was lost) and ⚠ reads the plate again once laid, its hand home -- its own
  tag against the card's -- and takes it again where it reads further than
  `PASS_CHECK` (2 cm) from its spot (`fix`: at its wall's middle, where at
  the pick's 6.6 cm the closing jaws shoved it 2.6 cm; lifted 1.5 cm, moved
  by `move_hand`, set down), ⚠ never the cup or the fork (re-taken at the
  table, the cup's descent ran out of reach or its lift swung it, 2 of 4
  pushed out of the line, and the fork's reach or descent ran out of reach or
  its swing was refused, 3 of 4 never moved; the loop of 11-30's B8): `test_solutions`. ⚠ ITS BAR (24 of 32 over the tour, a fall
  failing the try) IS MET ON THE RELEASE TREE (the loop of 11-30's B8): 27
  of 32 on the bar's draws and 25 of 32 on 32 draws sealed by 90a6453e (its
  three levers above on `loop-staging` 84dfebdd), no fall, one pod, where
  on the release tree the reference without them read 22 and 28 (A3) and
  with the first two 22 and 25 (SimNotes, "The place laid from the pass",
  has every round): 26 minutes, 146 points, 20.593 Wh from the dearest
  station, offered. ⚠ ITS PLACE LAID FROM THE KITCHEN'S SHELF IS A KIND
  OF ITS OWN TOO, OFFERED (`set_table_shelf`, #682's stage C, the full task; `counter.shelf_set_out`,
  the pass's row on the shelf's third board, top 0.96 m; `solve.py --feature
  kitchen`, `--from shelf`; Challenges.md §12; SimNotes, "The place laid from
  the kitchen's shelf", has every number), no tag added. Its reference
  (`solutions.SHELF`) is the pass's three runs, each piece fetched from the
  shelf and laid as the pass lays it -- its plate read again once laid and its
  cup's re-set slid on the table included since its round 12 -- but a check
  that it is still held (`test_solutions`): ⚠ the board above is at the standing head's height
  (1.34 m), ⚠ `spot` reads a piece there only from close in (the walk stands
  2.2 m behind the pass's tags), ⚠ the left pre-pose rolls out to 1.2 before
  its elbow bends to 1.9 (the pass's puts the gripper on the board's edge),
  ⚠ the cup is read before its pre-pose and its retries come out from under
  the board above, ⚠ each thin piece is brought back from over the board and
  lowered to 0.92 m before the walk (the hand-over's side way rises up to
  0.39 m; ⚠ the fork's head, 0.125 m ahead of its grip, can still stand over
  the board's edge, and a lowering asking 20 N then turns it in the jaws: 40
  of 658 dev trips, the fork's largest failure -- ⚠ SO IT ASKS 3 N WHERE THE
  GRIP READS UNDER `SHELF_FORK_EDGE` (0.425 m) AS ITS MOVE BACK BEGINS, the tip
  then within 1 cm of the edge, AND ONLY THERE: asked of every stow, 3 N flew
  almost every fork trip afresh; SimNotes, "Rounds 6-8" and "Round 9"), ⚠ the fork's hand stays at least 0.25 m left of the
  middle (nearer, its pulls bowed the head onto the board), ⚠ the fork's
  look after its left pre-pose that misses (the fork past 32 deg left, the
  pre-pose having turned the robot right about 3 deg) turns `SHELF_LOOK_TURN`
  toward it, takes the pre-pose again and looks again (aimed at the look from
  before the turn, the grip landed 1.8 cm along the fork and 2.6 across, and
  11 of 18 such forks were lost; nothing the robot reads says the pre-pose's
  turn), and `near`'s three missed looks turn `SHELF_NEAR_TURN` toward it and
  look again, ⚠ the fork's put-down steps sideways first where its aim reads
  further left than `SHELF_FORK_PUT` (0.17 m, the pass's too since the loop
  of 11-30: aimed 0.17-0.18 m and unstepped, 18 of 83 failed, its pull down out of reach or
  the stance turning under it), and is held to that line again after its
  step, with one more (a step goes about half its way: `SHELF_FORK_STEP`),
  and ⚠ a put-down waits on its hand reading held (from the hanging arm the
  reach fell). ⚠ ITS BAR (the pass's) IS MET, BOTH HALVES: 24 of 32 over the
  tour and 27 of 32 on 32 draws sealed by bd98064e, no fall -- the bar's 24
  round 10's own flights replayed, the sealed 27 round 10's too on a kind
  pool, its own gain +8 -0 over 256 fresh draws (SimNotes has each round);
  ⚠ ON THE RELEASE TREE, WITH THE PASS'S TWO LEVERS, IT MEETS ITS BAR AGAIN:
  25 and 25 of 32 sealed by 11240b13, no fall (SimNotes, "Round 12"; its slowest
  pass 603 s, past three times its minutes' 580 s: Ben's call):
  29 minutes, 163 points, 25.164 Wh from the dearest station, offered (Ben's
  word of 11-30) -- the dearest job, which sizes the tests' pack
  (`humanoid.world.DEMO_WH`, 50 Wh); the plate's wall is #771 -- ⚠ on the
  served plate the reference cannot steer the pinch that lets a heavy plate go
  (SimNotes, "Round 12"). ⚠ The dev draws
  4000-4063 flatter it (it was chosen on them; on fresh draws it laid 65 of 128
  on the served plate): read a lever that flies the fork's trip afresh on fresh
  draws.
- **The humanoid opens the chest at a counter** (#493 stages 2-3;
  `evaluation/opener.py`, `evaluation/counter.py`; SimNotes, "The humanoid
  opens the chest"; `tests/test_hands.py`): the counter is 0.72 m (Ben).
  The reference is #466's probe's plan, on the hands -- the knob off its tag,
  the box off the D435 at 848 x 480 (`Body.depth_cloud`), the lid's arc
  carried as ONE path (`Body.hand_follows`, `move_hand_routine(path=,
  turns=)`), the knob gripped in the posture that follows it
  (`reach_routine(path=)`). ⚠ THE DROP HANDLE'S ARM LIES ON THE LID'S FRONT
  EDGE 57 DEG UP: past `opener.FREE_RAD` (50 deg) the hand turns as the lid
  does. ⚠ The live robot leans back as it lifts: a path's points further
  from the shoulder are reached `LIVE_MARGIN_M` (2 cm) ahead, on the robot
  as it stands (its measured arm) or a statue standing as it reads itself
  (#627); a carry keeps the turn it was ASKED. ⚠ ONE POSTURE A PATH: switching partway jerked lids to
  81 deg and dropped them at 2.3 rad/s. It opened 23 of 32 at 0f98e24,
  whose slowest pass (22.5 s) set the humanoid task's limit at three times
  it (`attempts.LIMIT_S`); on the waist's body, each chest its own noise,
  19 (the one realization every chest shared before, 21), 20 once the
  reach planned where the robot stands (#627's pod, where the tree before
  it opened 19), and 22 gripping short. ⚠ IT GRIPS `SHORT_M` (2 CM) SHORT
  OF THE KNOB'S MIDDLE, back level along the box's facing, as the lid check
  does: at the middle, where the reach gets to since #627, 13 of its 40
  grips did not hold (1 of 29 before, its hand arriving 2 cm short). The
  humanoid looks lower by bowing (`Body.gaze_routine`).
- **The drop-handle chest is demo 1's mechanism, and the humanoids' house's**
  (`activity/chest.py`; since #559 on the storeroom's counter, through
  `home.storeroom` alone): #469's box as an activity, its hidden parameters
  drawn seeded (`draw(k)` is set-out k and a 1-4 N catch, kept only shut by
  `CLOSING_MARGIN_NM`: a drop handle only pulls). ⚠ THE TRUTH IS KEPT AS
  `Task.secret` IS, never in a flag. Its flags (`lid` live with hysteresis,
  `opened` latched, `caught`) come off the hinge's jointpos sensor, and
  `sense` sets the magnet's pull on the seam (MuJoCo has no element for
  it); its knob wears tag 53 (`perception.tags.CHEST_TAG_IDS`). The
  imagination that modelled it (#466: the scene language, the probe from
  the quadruped's senses, the author and the fitter) is at
  `quadruped-final`, and #563 brings one back.
- **The hands in a procedure, and graded practice** (#493;
  `procedure/steps.py` `HANDS_VERBS` and `language(facts)`,
  `axes.HAND_SENSORS` / `PULL_SENSORS` / `STEP_SENSORS` / `STANCE_SENSORS` /
  `BODY_AXES["humanoid"]`; `mind/practice.py`, `evaluation/practice.py`,
  `scripts/practice.py`): the vocabulary as stated priors -- `spot`,
  `measure`, `reach`, `via`, `move_hand`, `pull`, `close_hand`,
  `open_hand`, `withdraw`, `step` -- ⚠ NO VERB
  KNOWS THE CHEST (Ben's call 2; a test reads every doc and default). A
  hands world calls exactly the verbs its facts name (`language`), and a
  world that names none `VERBS`; ⚠ no sensor reads a humanoid joint off `qpos`. ⚠
  THE ARMS' AND THE WAIST'S FRICTION IS CALIBRATED ONCE AND KEPT (`humanoid/friction.py`,
  `models/humanoid_friction.json`, `humanoid_spike.py --friction --write`;
  a test fails on a table off the motors' sheets), taken off the hand's
  force where a joint turns. Practice: a
  mind writes a procedure, the humanoid tries it from a fresh set-out, the
  world grades it, and the mind is shown how it ran and the grade -- ⚠
  never the grade's secrets, and its prompt prescribes nothing (a test
  reads it); the library admits a procedure only on a sealed passing
  verdict (`Library.admit`, `attempts.attempt(sealed=)`). Two protocols
  (Evaluation.md §4): FRESH, a fresh robot a chest; KEPT (`--acquire`,
  Ben), one robot practicing the public chests in turn carrying only what
  passed (`evaluation.practice.keep`, never a conversation: ⚠ under each
  name the procedure that passed the MOST chests, sources compared as
  programs, never the newest pass alone, #535), then a frozen
  copy a held-out chest, ⚠ stopped once the bar is out of reach
  (`out_of_reach`); `--notes` carries the robot's own notes and a draft
  too (`Practice.carry`, pass or fail). ⚠ FEEDBACK IS THE BODY'S AND THE
  LANGUAGE'S, NEVER THE CHEST'S: every hand verb says what the hand FELT
  (`steps._felt_routine`: its grip's place, force and hold off `Body` members,
  driven as `yield from` would), a dotted sensor is refused naming its
  `read`, a reach out of reach says whether the other hand could
  (`Body.hand_reaches`, its own plan, nothing moved). ⚠ `measure` (the
  depth camera's flat top; `--no-measure` an arm without it) is feedback as a person's eyes
  give it, never a shortcut past the strategy (Ben, 2026-10-19: demo 1 is
  TRY AND REACT): its own arm, never pooled, named in `FLATTERS`. ⚠
  `measure` NEVER READS ITS WINDOW'S RIM AS WHERE A TOP ENDS (#630;
  SimNotes, "Where `measure` looks"): it looks within `MEASURE_NEAR_M`
  (0.45 m) of its point, and its text says so; an end whose points stand
  within `MEASURE_RIM_M` of that window's rim is no reading, and its read
  says why (from (0.9, 0) a counter's near end read the rim, 0.454, and a
  robot crept on it); under `box.FLOOR_M` (6 cm) is the floor's (at 1 cm
  the D435's noise read bare floor as a top 1.2-2.6 cm up). ⚠ AN END
  COUNTS ONLY WHERE THE CAMERA SAW PAST IT (#636; `Body.depth_pictures`,
  `box.past_end`; SimNotes, the same): off the points alone nothing tells
  an end from where the look stopped (the counter's near end read 0.26
  wherever the robot stood), so each of its points is walked outward across
  the depth picture and told by the first pixel past the top: lower, the
  top stopped there (a pixel with no reading is walked past: the D435's
  shadow; unread to the picture's edge more than a dropout could be, the
  top stopped, a far edge's floor beyond the 3 m reach); the picture's edge
  with the top still on it (`PAST_CUT_PX`), points at the part's nearest or
  farthest reading, or its own top going on past where it reads
  (`PAST_OVER_M`, 3 cm): no reading, and its read says which; something
  taller (`object.<end>_taller`, Ben, 2026-11-08): the end of the top's
  free surface, and it reads so. ⚠ NOTHING HERE READS WHOSE GEOM A PIXEL
  WAS: the robot's own body reads nothing and is walked past as any other,
  and another robot is a taller thing, as the part sees it. ⚠ THE NOISE IN
  A PIXEL'S HEIGHT IS ITS RAY'S SHARE OF IT (`DepthPicture.rises`): the
  band as the ray's whole noise passed a face 5 cm behind an end for the
  top. ⚠ A LONE PIXEL IS NOT A SURFACE (`box._agreed`, no pixel walked
  twice): the noise passes 3 sigma once in a quarter of hundred-pixel
  walks. ⚠ An end takes the walks' most common word, a tie the one that
  claims less (`steps.MEASURE_WORDS`). ⚠ `measure` READS THE TOP UNDER ITS
  POINT (#704; `steps.measured_top`, its one selection; SimNotes, "Where
  `measure` looks"): the highest FLAT height among the points within 2 cm
  of it that 30 stand at (`box.top_height(least=)`), whatever stands lower
  -- flat meaning spread across the plane (`box.FLAT_ACROSS`,
  `FLAT_WIDE_M`: a face's slice is a line) -- read off its own run of flat
  bins (never its noise's tail, nor a wider top under 1 cm below), that face
  alone (`box.joined`: bins' middles within 3 cm); else, or too little of it
  to read its ends, the window's, `object.under` saying which. ⚠ A strip
  under about 1 cm wide (a plate's wall) or a top tilted past ~15 deg is no
  flat top there, and past a metre a face's slice may pass for one. ⚠ YOUR
  BODY SAYS THE FINGERTIPS REACH 4 CM PAST THE GRIP (#711;
  `model.fingers_past_grip`, a test reads the model's pads), and a reach
  that STOPPED SHORT says how far from its goal its grip was as it stopped,
  along and across its fingers (`steps._short_of`). ⚠ ONE THAT HOLDS SAYS
  NOTHING OF IT (SimNotes, "Stepping toward the work"): its routine ends
  with the hand still coming in, and a tenth of the grips that read held
  then touched nothing; judged at rest, the cube check placed 12 of 32 for
  20. ⚠ An answer may take `MAX_TOKENS` 128,000, told
  `AIM_TOKENS`: at 64,000, 37 of 537 ran out still thinking; one cut off
  (`stop_reason` "max_tokens", `stream_fetch`'s `finish_reason`) is asked
  again saying so. ⚠ A REPLY LOST TO EVERY RETRY LOSES ONLY ITSELF: what it
  answered goes ahead of the next ask (`LOST_NOTE`; popped with it, a first
  answer took the job, and #560's first table arms wrote for a job never
  shown). Practice chests may take more tries than held-out ones
  (`--practice-attempts`; Ben, 2026-10-19: within a chest the whole
  conversation is the lesson). ⚠ A CARRIED HAND MAY TURN: `move_hand`
  takes `fx..jz` as `reach` does (the reference's first lesson, the hand
  turning with the lid, had no verb). ⚠ A HAND'S PATH IS ONE MOTION
  (`via` then `move_hand`): separate moves each took a posture of their
  own and carried the reference's own arc on 2 chests of 8. The
  vocabulary is #525's (below). ⚠ THE DOOR IS PRACTICED WITH NO NEW HELP
  (#535; `practice.py --job door`): its own job text and time limit
  (`practice.JOBS`, `attempts.JOB_LIMIT_S`) and the practice's texts naming
  its cupboard (`Practice.thing`), nothing else -- a test pins the lid's
  texts byte for byte.
- **The hands' vocabulary is ONE, designed from how hands move** (#525;
  docs/Hands.md; `procedure/steps.py` `HANDS_VERBS`, `hand_facts`;
  `humanoid/reach.py` `Reach.pull`; `tests/test_force_move.py`): two kinds
  of HAND move, POSITION (`reach`; `move_hand`, through its `via` points as
  ONE motion from one posture; `withdraw`) and FORCE (`pull`), whose loop
  closes on what the hand FEELS inside the verb -- admittance along its
  way, `speed * clip(2 (force - ahead) / force, -1, 1)`, doubled backing
  off, `ahead` the reading 0.1 s on at its rise (#547) -- ⚠ never on the
  arm's spring (its model put 15 N on a 5 N limit); the hand giving across
  its way (`give` 1) or holding its line and turn (`give` 0: hybrid); its
  turn giving to what it holds ⚠ BUT NEVER ABOUT THE JAWS' LINE (a lid's
  weight turned a freely giving wrist 70 deg down and out of reach on 4
  chests of 8); a grip it began with lost ending it where the hand is;
  going on where the arm misses, ANOTHER posture from the
  arm as it is, never one it has left (`posture_for(onward=, past=)`). ⚠ A
  PROCEDURE'S `move_hand` ENDS WHERE A GRIP IT BEGAN WITH IS LOST TOO, READ
  FALSE, "let go" (#742; `Reach._held`, its `verb`; never the loop's own, a
  charge's plug): carried on, jaws slid off a board's edge and the empty
  hand "arrived", 16 carries of 16. ⚠ BUT ONE WHOSE STOP CONDITION IS ITS OWN
  GRIP (`until="right.held", below=...`) ENDS AS THAT CONDITION'S STOP, ok
  (`steps._on_its_grip`): the rule reads the grip inside the physics step and
  the condition between steps, so aligned, the rule always came first. `close_hand(force)`
  takes the Dex1-1's 5-120 N, `held` against half of what its drive pushes
  at the gap it reads (`arms.pushes`, #646: under 2 cm a hard squeeze's
  spring stalls short of the force, and against half the force the plate's
  8 mm wall read nothing held at 120 N wherever its jaws stopped 1 cm apart
  or less) ⚠ THE SQUEEZE AND THE GAP EACH ON ITS RUNNING MEAN
  (`arms.SQUEEZE_S`, sampled every physics step: one reading's 5.1 N of
  noise misread a 15 N grip 7 % of the time, and at the gap as it read that
  step a grip lost on 26-35 mm read held up to 40 ms longer): ⚠ at
  120 N a lever could not turn in the jaws; ⚠ a hand pressed on what it met
  is eased to where it is before it shuts (`Reach.ease`, `EASE_N`: pressed,
  a cube's jaws dragged across its board and the feet swivelled 4-6 deg,
  #560); ⚠ THE JAWS' INERTIA IS STATED AGAINST THEIR DRIVE'S LINE
  (`parts.Gripper.jaw_armature`, #628; a test): a jaw's mechanical time
  constant on it at least a physics step -- MuJoCo integrates a clipped
  drive explicitly, and at 0.2 kg a shut's force flipped between its clips
  every step and from 40 N batted a light handle it never shut on; ⚠ A
  `withdraw` OPENS ITS GRIPPER, `GRIP_S` BEFORE ITS HAND MOVES, whatever it
  says it holds (but one refused for another robot's body, judged first:
  #678), and so does a walk's hand-over for a hand that is out holding
  nothing (#669; `HumanoidMission.let_go_routine`; one already open,
  `Gripper.opened`, is left alone): shut on a door's lever that read nothing
  held, the way home levered the trunk into the counter, 9 of 9 flown. ⚠ A
  HAND OUT WHOSE GRIP READS HELD IS CARRIED (#682; Ben, 2026-11-12: one
  piece in one hand, `close`, the walk taking the pose itself and saying
  so; `HumanoidMission.carries`, `Reach.CARRY_POSE`, `tests/test_carry.py`;
  SimNotes, "Carrying, served"): ⚠ ONLY A HAND OUT AT A POSE OF ITS OWN
  (`Reach.out`) OR CARRIED ALREADY, and ⚠ LIFTED FIRST, 2 cm at 20 N
  (`CARRY_LIFT_M`, `CARRY_LIFT_S` its bound, `_lift_routine`), carried only
  once what it holds came away -- ⚠ ITS OWN READING OF THE HAND'S RISE
  (`went`) AT 2 CM, ITS GRIPPER STILL HELD, WHATEVER WORD ENDED THE LIFT
  (#806, `_came_away`: on the word alone, four cups risen 6.8-7.1 cm were
  let go at the 3 s bound), never `moved` (a door's lever moved 2.6 cm,
  rising 0.8) -- held fast, a drawer's handle or a door's
  lever is let go as an empty hand is (carried unasked, a drawer came out 19
  cm with the arm; let go where the arm's force passed 30 N, the robot
  fell); then its gripper as it is, out along its line,
  then its judged way (`way_home`'s, ending there) to the forearm folded up
  and the hand at the hips, the wrist keeping the hand turned against the
  floor as it was -- ⚠ FOR JAWS THAT HOLD SOMETHING THIN (`CARRY_THIN_M`, 3
  cm: the plate's wall, the fork's handle; never the cup) JUDGED BY THE
  HAND'S DESCENT WHILE FURTHER OUT THAN BOTH WHERE THE WAY BEGAN AND THE
  CARRY POSE (#682's round 2; `carry_descent`, `CARRY_AHEAD_M`; SimNotes,
  "The place laid from the pass"), the side way where straight comes down
  more there: straight from a grip over the top, the hand swung 0.1 m out
  and came down there, and the pass's plate met the counter in 30 of 32
  hand-overs, its fork in 19 of 31, every fork that turned past 10 deg in
  the jaws turning after such a touch; ⚠ past the carry pose alone, a plate
  held level out in front went the side way, which rolls the arm out, and
  dropped (7 of 32 round the house where 3); ⚠ past where it began alone,
  the descent into a carry pose further out counted for every way alike;
  ⚠ the hand's judge REPLACES the arm's for such a way (the side way it
  takes from over the top dips the arm 4 cm deeper under the work), reads
  the hand alone, never the piece past it, and with another robot by the
  keep-off weighs the ways as before -- ⚠ SOLVED ON THE
  STAND'S STATUE, where the walk carries
  it (solved bowed, a plate lifted from a reach's 0.3 rad bow rode 15-17 deg
  tipped) -- and held there through every walk, a `step` too, until a reach
  or a let-go ends it (`Reach.drop_carry`); ⚠ WHILE IT IS, THE WALKER IS
  SHOWN ITS ARMS AT REST (#751's cure; `WalkDriver.observation(arms_at_rest=)`,
  `carry_blind`; SimNotes, "The walker shown its arms at rest while a hand is
  carried"): every arm joint it sees at its own default -- where the served
  arms hang -- and still, the drivers read as ever (the same draws), told at
  each of its policy's steps off the reach as it stands: seeing the folded
  elbow (1.6-2.0 rad; its scripted arms went to 1.15), walk2 stood still at
  the first carried step after a pick (93 of 109 trips) and veered 9-12 deg a
  metre toward the carrying arm; ⚠ never a walker trained to carry
  (`CARRY_TASK`, carry2), which trained seeing them; ⚠ NEVER WALKED WHERE THE REACH
  LEFT IT (over the table's top, walk2 fell in 16 of 37); a walk verb's
  report says `carried` (and `dropped`, its grip read empty by the end), the
  body text beside the let-go (`practice.WALK_LETS_GO`); with another robot
  by, the way judged is the way to the carry pose, one carried there judged
  not at all, and a withdraw's judged home before its carry ends (#678
  composed: `Body.arm_kept`'s `carried`); ⚠ A CARRIED HAND IS NO HAND AT
  WORK (`Body.working`, `way._hand_out`): the world saves through a carry,
  which lasts until a reach or a let-go, and the robot rests and is asked
  aside carrying it. The
  FEET's move is `step`
  (`HumanoidBody.step_routine`, `tests/test_step.py`): hands home, or a
  hand that holds carried, a turn on the spot and a walk on the walking policy, its report
  where the stance went in the frame before (`step.*`; and while a `reach` or
  a `withdraw` ran, `reach.*` and `withdraw.*`, #746: a posture swivelled
  Luca's feet 15-26 deg, by its legs' reckoning, `Body.reckoned`, nothing
  read afresh; ⚠ their `dx` and `dy` 0 where #740's rule read both soles
  planted at every one of the legs' readings as it ran and it turned under
  `steps.PLANTED_TURN_RAD`, 5 deg: `Body.unplanted`, #803) -- ⚠ ITS LEGS, AND
  EVERY WALK'S, GO BACK TO THE STANDING POLICY ONLY ONCE BOTH SOLES HAVE READ
  PLANTED `PLANTED_S` (0.1 s) RUNNING (#740; `HumanoidMission.
  to_stand_routine`, `odometry.PlantedRun`; SimNotes, "The step's hand-back
  once its soles are planted"): the other sole's LOWEST CORNER within
  `DOWN_M` (4 mm) of the planted one's EITHER WAY, every reading of the
  0.1 s window within `STILL_M` (3 mm) of the others, and neither sole's
  corners spread over `SPREAD_M` (15 mm) of height (⚠ the heights alone
  miss #740's own fall: one sole on its toes, the other hanging unloaded,
  read level and still) -- held still `SETTLE_S` (0.8 s) as before, else on,
  `SETTLE_MORE_S` (1.2 s) at most, then all the same, the step's report
  saying so (`feetDown`: false): handed over as the settle ended, a sole
  come down unloading and lifting again, the standing policy let the robot
  fall forward. ⚠ Never a sole's tilt of a few degrees: one loaded on its
  edge is no hazard. -- ⚠ A WALK ITS OWN
  LEGS RECKON WENT UNDER `STEP_LEAST_M` READS `too short`, never `stepped`
  (#649: a walk's first 0.3 s are the pelvis leaning over planted feet, so a
  short ask could end before a foot lifted and read `stepped`), its stop
  rule as it was; ⚠ A TURN IS CLOSED ON THE STANCE'S HEADING (`_turn_routine`,
  `TURN_*`, #649, #643's (b): stopped on the pelvis's heading the feet did not
  follow its last degrees, asked 3 the stance turned 0.3), measured from
  where the stance stood when the step began, the walker's own turn first
  over 6 deg, then pulses too short to lift a foot (⚠ under 0.2 s: past
  it a foot lands and the stance jumps 7-14 deg), read after a settle (read
  0.3 s after the walker's own turn, a pulse moved it 7.8 deg, 2-3 from rest),
  and one still `TURN_MISS_RAD` off when its pulses run out reads `turned short`;
  -- ⚠ measured only
  once the walker has the legs (out of a bow the pelvis came 16 cm forward
  on its own), ⚠ its first window `STEP_START_S` (2 s: from the stand's
  stance after a reach a sidestep to the right slid up to 1.1 s, unseen by
  its odometry, and read `blocked` in 1 s, #560), an oblique step the walker would skew walked as two, a
  turn's 2-6 cm of shuffle uncounted (the odometry is worse over it); ⚠ A
  STEP KEEPS OFF ANOTHER ROBOT AS A WALK DOES (#670; `_kept_off`; SimNotes,
  "Two robots at the counter": at 11:48 on 11-08 a walk stopped at the
  disc and the steps walked in): the walks' disc round its middle
  (`Body.others`, 0.65 m, 1.2 round one fallen) and the walks' front stop
  turned to its way, each judged where the stride's carry would take it; a
  step any of whose walks would head nearer from inside the disc neither
  turns nor moves; ⚠ the front stop reads the LIDAR's returns off that
  robot ALONE (at the chest's and the drawer's work spots the props read
  0.35-0.38 m ahead, inside its 0.40), from the scans the step takes
  (standing still, it takes none): `blocked`, `keptOff` saying how; an
  arm's ways keep off it as a reach's do (#678, above); ⚠ AND WALLS AND
  WHAT STANDS AT ITS KNEES (#717; `_Room`, `KneeMemory`, `Scan.over_*`;
  SimNotes, "A step into a wall, and the look's bow there": stepping blind
  into a wall, the look's bow there felled Rowan three times): its LIDAR
  `STEP_WALL_M` (0.30) off what it reads at its head's height (`OVER_Z`,
  1.05 m up: the band's nearest at a counter is its top, 0.38-0.5 m ahead
  whatever its face), its pelvis `STEP_LOW_M` (0.20) off what its depth
  camera has seen at its knees (`KNEE_Z`, 0.6 m down: a table's top on legs,
  which the lay stands 0.17 m from, is none of it), remembered where its
  matched belief placed it -- by the legs alone it drifted 14-18 cm in 10 s
  -- what a frame sees afresh replacing it (up close the camera sees none of
  a counter's face), each ahead
  along its way; begun nearer, along but no nearer; ⚠ THE SCANS A STEP OR A
  LOOK TAKES FOR ITSELF DRAW NOISE OF THEIR OWN (`look_scan`: off the LIDAR's,
  the tour's table lays parted at their first step); ⚠ ONE ITS SCANS SAY WENT
  UNDER HALF OF WHAT ITS LEGS COUNT (4 cm or more) READS `pressed` (#718;
  `steps._pressed`): pressed on a counter, the legs counted 7-9 cm a stride
  where the pelvis went 1-3, and the robot's soles are that count; ⚠ a
  humanoid with a hand out keeps its posture to look (a bow carried the
  hand 43 cm up), ⚠ and a look's bow goes no deeper than leaves its head's
  front `BOW_CLEAR_M` (5 cm) short of what its LIDAR reads at its head's
  height (#717; `bow_room`, `head_front`, the statue's), and `spot` says so. A verb test and the maths are in every hands
  world (`hand_facts`), the served humanoids' included (`served_hand_facts`,
  #559). ⚠ `pull` READS FALSE ONLY WHERE ITS TEXT SAYS (#650;
  `tests/test_hands.py`): an argument refused, a hand not out, a way all 0,
  a fall -- held fast it is ok, and `pull.held` says so, a served robot
  being shown no step's `why` -- and `spot` and `watch` say they read a
  block's face seen most square-on. ⚠ `pull.held` IS WHAT IT PULLS: HELD
  FAST WITH ONE OF ITS ARM'S JOINTS ON ITS STOP IS `pull.joint_end` (#744;
  `Reach._on_stops`, `JOINT_END_RAD` off `Reach.sensed`, never read afresh;
  `tests/test_readings.py`): held at its own wrist's end, Luca read a lid's
  open stop; and out of reach is `pull.reach` (what it moved, Observatory.md,
  the period of #744 and #746). ⚠ `spot` AND `watch` SAY WHICH CAMERA
  THEY READ AND WHAT IT TAKES IN (#660; `steps.SPOT_TOP_DEG` and the rest of
  its picture's numbers, off the model and IN THE STANCE FRAME -- a test reads
  them against `color_eye` -- but `SPOT_BLOCK_READS_M`, flown, and
  `SPOT_BOW_SIDE_UNDER_M`, typed off the statue, below):
  the colour camera, looking down; `look`, `find`, a practice's first
  picture and the lab's view are the navigation camera (`Body.head_camera`),
  and nothing a robot reads calls either "the head camera" (a test reads
  every prompt). ⚠ `spot`'s TEXT SAYS NONE OF ITS BOWS BRINGS IN A TAG BESIDE
  ITS PICTURE HIGHER THAN `SPOT_BOW_SIDE_UNDER_M` (0.5 m), AND THAT TURNING
  SWINGS IT (#728's option 2; SimNotes, "A tag beside `spot`'s picture, and
  its bows"): typed, the statue's 0.44 m at every bow `spot` can take rounded
  up to a tenth -- a test works it out there, and from every 5 cm of crouch
  (lower), and fails otherwise; lower, near the bottom's corners, a bow
  takes in some of what stood beside and below it. ⚠ A CALL REFUSED BEFORE IT RAN LEAVES
  ITS VERB NO READING (`steps.forget_readings`): what it last reported would
  read as this call's. ⚠ A HAND'S MOVE MAY STOP ON A
  READING (#554; `steps.GUARDED_VERBS`, behind `WorldFacts.guarded`, on in
  `hand_facts`, `--unguarded` its arm without; `tests/test_guard.py`):
  `reach`, `move_hand` and `pull` take `until="<sensor>"` and `above` or
  `below`, the sensor read from the move's first command -- ⚠ a hand's
  force from `axes.FORCE_FROM_S` (0.1 s) into it (#631: a carry's or a
  pull's first commands read 13-16 N in free air) -- and no oftener
  than its part reads it (`Sensor.every_s`, rounded UP to physics steps; a
  verb's report has none and is refused; a hand's place as its loop last
  read it, `Body.hand_sensed`, as a procedure's `read` reads it too (#721:
  read afresh, a read nobody acted on moved the flight; none before the
  loop's first reading nor during a get-up), so a condition never met moves
  the flight not at all), the first reading past stopping the hand where it is
  (`Body.stop_hand`, `Reach.halt`: a carry or a pull where the hand IS, a
  reach where its arm is commanded -- ⚠ and its body where it had got to:
  held at its joints alone, the hand rode its plan's crouch and the next
  verb stepped a joint 1.4 rad -- out; none during a get-up), the verb ok
  and `<verb>.stopped` 1; ⚠ nothing it reads is the simulator's truth (a
  test spies on `MjData`), and no condition knows a job. ⚠ A TAG MAY BE
  WATCHED WHILE THE BODY MOVES (#554's stage 2; `watch(tag)`,
  `perception.watch.TagWatch`, `Body.watch`/`sighting`; on in `hand_facts`,
  `--unwatched` its arm without; `tests/test_watch.py`): `spot`'s decode a
  picture every 34 steps (15 a second, rounded UP), each the robot's 0.1 s
  after it was taken, `watch.*` the newest picture that showed it, `seen`
  and `age`; ⚠ PLACED THROUGH THE MODEL OF ITSELF AS ITS ARM'S LOOP LAST
  POSED IT (posed afresh, every picture drew on the encoders' shared noise
  and moved the flight), nothing while the get-up has the body or before a
  stand-up's fresh reach has posed it; it ends with the procedure; a stop
  condition reading it whose sensor never had a reading says why. ⚠ The
  colour camera is fixed on the head: the knob's tag leaves its view past 50
  deg of lid.
  ⚠ THE CAPABILITY CHECK
  (`evaluation/hands_check.py`, `scripts/hands_check.py`,
  `tests/test_hands_check.py`): our procedure for the lid, a drawer, a
  door's lever and a cube placed (`challenge/drawer.py`, `door.py`,
  `place.py`, `shown: false`, paying 0), 8 set-outs each
  (`evaluation/counter.py`), the bar 6 written first; ⚠ a set-out draws
  off a stream of its own, never its prop's hidden draw's (`_drawn`: off
  one seed, the furthest cube was always the heaviest); ⚠ EACH SET-OUT
  FLIES NOISE OF ITS OWN (#560, Ben's answer of 11-06; Evaluation.md §5;
  `tests/test_noise.py`): a body's every stream is seeded off one key
  (`senses.Noise`), and the kit keys a set-out by its job and number
  (`attempts.noise_of`), a held-out one's sealed with its number, a row
  saying which (`run.noise`) -- seeded by the robot's name, every set-out
  replayed one realization and the cube's 22 of 32 ran 16-22 over four;
  `--noise KEY` flies a draw again (`robot` the robot's own), refused with
  `--held-out`; ⚠ a procedure there
  is a solution, and nothing under `mind/` may reach one (a test).

### The mind (`mind/`; `docs/Overseer.md` is the design)

- ⚠ **A mind's powers are flags `build()` sets, narrowed by what the world
  has** (`Menu.procedures`, `Menu.wiki`, `Menu.tickets`, `Menu.look`,
  `Menu.lab`, `Overseer._acts()`; #427), never `Menu.for_world`'s, so a
  parse against a bare menu DROPS their fields. No rule hands the agent an
  answer: most PRESCRIBE NOTHING about using their power (a test reads
  each), and a worked example (procedures, the event map) may not show
  charge, a battery threshold or the rack. The procedure rule's example compiles on its world
  as served, and the event map's worked rows parse against the menu (#434).
- **The overseer is OFF by default** (`--overseer`), and the loop is
  unchanged without it: there **charge priority stays in code** as three
  rails, `needs_charge` (the floor), `_afford_next` (prices the next errand)
  and `Task.claimable` (never shows an offer the pack cannot fund). The model
  sees the reward table and its balance and can move neither, a task's
  `secret` is redacted out of its context, and its only output is an action
  off a fixed menu (`Menu.validate`) plus paperwork fields. A chosen
  `charge` is allowed at any level (#135). Every failure resolves to a
  fallback tagged `fallback:<why>` — "the robot chose to explore" and "the
  API was down" must not look the same on the wire. (The Anthropic path's
  quirks, `effort` among them: Overseer.md §6.)
- **A placeholder is empty, and an answer full of them buys and gives
  nothing** (issue #462; Overseer.md §4 "Placeholders"; `overseer.unfill`,
  `tests/test_placeholders.py`): every field is required, and the model writes
  `n`, `none`, `:`, `test` or a field's name where `""` was meant -- its own,
  and in a field of its own any the form coined (`COINED`: `drop_goal`,
  `unpin`), never a bare everyday one (`done`: "Done!" may be meant) -- but
  any field's name the form's separators cling to is one in a field of its
  own, never an object's (`FORM_MARKS`, `,` `:` and braces;
  rooftop-media-2026 #518); an object is judged by its own names alone (a finding is named for what it
  measures). `validate` reads one as `""` where it can stand
  (`PLACEHOLDER_TEXT`, `PLACEHOLDER_OBJECTS`: an object whose content is one
  goes whole, a label is blanked); with `FILLED_FIELDS` (3) or more (one word
  in three fields counts, `keep`, never a topic), `UNSHOWN_PAPERWORK` goes too
  (the heart, whom for, the gift, the rating, the guess, `done`); a decline of
  the job the same answer takes is dropped. ⚠ THE ACTION, ITS PARAMETERS, THE
  EVENT MAP, THE STANDING ORDER AND TEXT THAT IS NO PLACEHOLDER STAND
  (measured: nearly all of it was meant). ⚠ A number, two letters and a
  non-ASCII character are never placeholders; `cites`, a visitor's
  `reply`, a unit, a note's topic and title and a procedure's name are never
  judged. ⚠ A `procedure:new` beside a placeholder define runs nothing and its
  `undefine` waits (#264's rule), never a garbled answer. ⚠ A QUOTE
  (`PLACEHOLDER_QUOTES`) takes out a line it is only part of only with three
  letters and no placeholder (`thoughts._loose`: `,` took out Rowan's goal); a
  placeholder quote stands outside a filled answer and takes out only a line
  that is exactly it, so an old `n` goal can still go, and a coined one
  stands too. ONE History line and a `left_out` event
  (`LEFT_OUT_WHYS`); the decision carries `leftOut`. Every power is judged,
  unshown or `PLACEHOLDER_KEPT`, and a test fails on one none of them names.
  The prompt does not change. ⚠ IT SEES NO CHOICE: outside a filled answer a
  heart, a gift or a rating is acted on as meant, and on #462's closing
  reading most were not (Evaluation.md §5).
- ⚠ **The prefix is ONE list, `system_sections`** (issue #241):
  `system_prompt` joins it and the `prompt` message carries it apart (once per
  open, `Overseer.prompt_message`, with `prompt_sha`), and a test asserts the
  two are byte-identical. A new piece of the prompt is a new `(name, text)`
  entry — never a second string join — named by its own heading.
- ⚠ **EVERY POWER IS INDEXED IN "WHAT YOU CAN DO"** (issue #314;
  `FIELD_INDEX`, `Menu.fields()`, `tests/test_powers.py`): `actions` is the
  MENU, `fields` one line per PAPERWORK field and the section that is its
  manual. Every gate is the one `Menu.schema` keys the same field off (a test
  reads grammar and index off ONE build and fails BOTH ways); every mind
  carries it; a field is the answer, an action's parameter
  (`ACTION_PARAMETERS`) or an indexed power — no fourth kind; the conditional
  pieces are built BEFORE the fixed five (`FIXED_SECTIONS`) and
  `Menu.fields(headings=)` composes `See X.` against the sections this prefix
  carries, so a pointer cannot dangle; `standing_order` is the one
  `MIGRATED_FIELDS` exception; no entry names charge, the battery or the rack,
  shows a worked rule or a threshold, or suggests USING a field.
- **There is always a fallback; the only question is who chose it** (issue
  #125; Overseer.md "The standing order"). A failed call is the agent's
  STANDING ORDER — one action off the same menu, left on the decision it was
  already making, validated through `overseer.standing_order` (a function),
  and only the LATEST answer's order stands. ⚠ A fatal order is MEASURED,
  not overridden;
  only the IMPOSSIBLE is filtered (`order_runnable`: an order with nothing
  to act on, never the unaffordable). ⚠ Three outcomes, never summed — the order ran / no
  order had been left / the order could not run — counted off the ROWS.
- **The agent configures when it is asked** (`mind/events.py`, issue #127;
  Overseer.md "The event map", Evaluation.md §2): an ORDERED list of `(event,
  configuration) -> action`, first match wins, and `ask` is one of the
  actions; a map is EVALUABLE WITHOUT FLYING (`events.score`). Constraints:
  - it runs on the physics seam (`_events_step` queues, `_arbitrate` runs, and
    IS `_decide` where there is no map); actions may fail with
    `events.ACTION_FAILURES` (`busy`/`unrunnable`/`unclaimable`/
    `unbuildable`/`beyond`), stated in `EVENT_MAP_RULE` and counted by cause;
    `busy` is the whole rate limit;
  - ⚠ **a decision acted on at the sim instant of the last one waits
    `DECIDED_IDLE_S` first** (#400, `_new_moment_routine`): an action that
    steps no physics otherwise sends the loop round with the world standing
    still (one procedure 193 times at one instant, both robots frozen).
    AFTER the map is read, never before (a failure and `nothing_to_do` are
    one tick); History once per run of them; a death in the hold ends the
    pass. Not a rate limit, not an `ACTION_FAILURES` cause;
  - **going unminded is a death** (a fourth cause, never summed), and ⚠ THE
    AGENT IS TOLD THE NUMBER (#322; a test reads it off the constant), plus
    that the list is read once a second. `UNMINDED_AFTER_S` = 1800 sim s,
    measured against the worst healthy gaps (#317: a 1.31× margin, read and
    left alone). The clock is reset by the ASK, not the answer, and ⚠ AN
    `ask` ROW STAMPS IT AS IT FIRES on the seam (#426: `_events_step`), a
    row dropped `busy` and a mid-errand interrupt included, never again when
    it runs: a restart, a full slot or a charge between the two lost the
    period (4 of 19 deaths on legs) -- but a charge's break's ask resets the
    death clock alone, never the silence shown (#730). The queued row is
    KEPT across a restart, and so is what happened that the map has not
    read yet (#730: a charge's end said at the run's last step reached no
    map). Armed ONLY where there is a map; NOT prevented in code (a map
    that cannot remove its own `ask` row is a rail).
    ⚠ THE BOOTSTRAP ASKS UNTIL THE MIND HAS ANSWERED FOR ITSELF
    (`HubLifecycle._minded`, #303) — a fallback is the box answering; a
    stand-up does not re-arm it, nor a restart over a KEPT list, and a TRUE
    DEATH does. ⚠ A heart lost to `unminded` is followed by ONE consult
    (`HubLifecycle._consult`, `UNMINDED_NOTE`), ahead of the list's rows, owed
    across a restart, paid only by an answer of the mind's own;
  - **the list is KEPT until a true death** (#337): `events.MAP_FILE` in the
    thought root, the LIFECYCLE's to keep (`HubLifecycle._keep_map` on every
    edit, never on a reset; `Overseer.restore_map` when the next process
    builds the robot). Each kept row goes back through `events.row` against
    TODAY's menu; one that fails is left out, SAID in History, and owes a
    consult (`rules_left_out`) whether or not any rule came back (#475: a
    world carried on brings back `minded`, so the bootstrap does not ask). A true death is the one reset
    (`Overseer.start_over`), and ⚠ it archives the file (`event_map.1.json`)
    on EVERY world. ⚠ AN ANSWER THAT OUTLIVES ITS ROBOT IS DROPPED WHOLE
    (`Overseer._starts_over`). Origin `none` never reads the file;
  - **the list is READ BACK** (#317): `eventMap` in the volatile context is
    `{rows, lastAskedSAgo}`, absent with no map, `[]` where one is empty. ⚠
    THE ROWS AND THE CLOCK, NEVER THE VERDICT — no `keepsAsk`, no countdown,
    no warning. The `unminded` death line names which silence it was
    (`events.silence`); `score.shadowed` counts rules dead under a broader row
    on the same DISCRETE event (a level or periodic row is never shadowed);
  - the origin is an ablation and `none` is the default (`seeded` is today's
    loop as rows, `unseeded` empty plus a corrected prompt); the loop reaches
    its decision branch at mission start and after every
    `idle`/`explore`/`recall`, so `nothing_to_do` is an event type (a map
    carrying only `task_complete -> ask` goes quiet on its first tick) —
    design against the FINAL hazard set;
  - ⚠ `nothing_to_do` is the robot's QUEUE, NEVER THE WORLD (#333): its `kind`
    is `offers` / `none` / `""` off `lifecycle.shown_offers`, never
    affordability; no worked example of it in the rule;
  - `decision_failed` narrows to WHY on its `kind`: a reason, a CLASS
    (`failure`/`policy`) or `""`, first match wins. `Overseer.failure_order`
    is a METHOD TAKING THE REASON. ⚠ The partition is
    `overseer.POLICY_FALLBACKS`, NOT a copy (the test MOVES a reason across
    the line). ⚠ A cross-event token is REFUSED, not dropped. ⚠ A broad row
    above a narrow one starves it — not prevented, visible in
    `score.failureKinds`;
  - ⚠ **A LIST GOES INTO THE LIST, AND A RULE LEAVES ONLY BY `remove`**
    (#475; `EventMap.edit`): what an answer sent replaced the map, and one
    or two rules where `[]` was meant took the `ask` rows with them (14
    `unminded` deaths in a day). A rule is named by its TRIGGER, `(event,
    kind, value)` (`Row.trigger`) — ⚠ never `(event, kind)` alone: two
    thresholds on one event are two rules (29 of 427 live edits). A rule
    new to the map is added at the end -- just ahead of the first rule on
    its event that takes its `kind`, where it has one (`_covers`). ⚠ ONE
    SENT WITH A TRIGGER THE MAP HAS AND ANOTHER ACTION IS HELD (not applied,
    said) unless the same answer `remove`s that trigger, and then it takes
    its place (Ben, 2026-10-08: in place, a slip took the only `ask` in 3 of
    the issue's 14 deaths; `DEATHS_475` replays all 14). ⚠ `events.REMOVE` is an ACTION of
    an answer's rule, never a field and never a row of the map (MEASURED:
    a field was slipped like the list, 6 rules out in 40 answers; the
    action, none in 59) — the ONE way out, removals first, the last `ask`
    included (no rail). The LAST rule sent for a trigger counts; the
    standing order rides with a `remove` of its own trigger, so it replaces
    the catch-all as it always did, after the list, unless the list names its
    rule (then the list's word stands, a `remove` too), and on a full list is
    neither in force nor said; past `MAX_ROWS` any other rule is left out
    and said, never a rule cut to fit, and ⚠ the prompt TELLS the cap (a
    test reads the constant); `EventClock` forgets a row the map no longer
    holds, so one sent again is new; a list emptied by `remove` comes
    back empty after a restart (`restore_map`). EVERY EDIT IS ONE History
    line, as a fact (`Edit.said`, `HubLifecycle._map_edit`): counts, rules,
    the list as it stands; a resend says nothing;
  - ⚠ **no worked example in `EVENT_MAP_RULE` may use `charge`, a battery
    threshold or the rack** (a test fails on a `->` line ending in `charge`):
    an example hands the agent the answer `score` measures. The rules
    (`RULES`, `APPETITE_RULE`) stay: statements about the WORLD, not
    demonstrations of the ANSWER;
  - the standing order migrates into a `decision_failed` row IN PLACE (the
    last rule of the answer's edit), is honoured synchronously, and queues
    no event (doing both ran it twice);
  - three producers: `llm` / `event:<type>` / `fallback:<why>`
    (`Decision.scripted` means "a fallback produced this"); the CURRENT map
    rides the stream as `event_map` on open and on every edit, and a world
    with no map sends none.
- **An errand can be interrupted, and abort means stop** (issue #116;
  Overseer.md "The mid-errand interrupt"): `events.INTERRUPTING_EVENTS` is
  `battery_below` + `points_below`, the hazards that get WORSE while the
  errand finishes. NOT a rung: a property of the event map, so off where
  there is none. The threshold is a row's `value`, the response
  its `action`; a row naming an ACTION makes no call (it works when the
  endpoint is DOWN), `ask` is a BINARY (`interrupt_schema()`, its OWN slot). ⚠
  **Every failure aborts** — the one place failing SAFE is right. ⚠ The seam
  only SETS A FLAG (a call between physics steps re-enters the hook; #143
  measured a RecursionError); `HubLifecycle.interrupted_routine()` resolves
  it, a ROUTINE whose think slices are YIELDED as `_decide_routine`'s are
  (#692: blocking, the pair's other robot was held through the ask), its
  `state` `DECIDE` while it flies and given back after; ONE question per
  errand, the abort LATCHES. ⚠ Abort means STOP
  at a safe point (the quadruped's stowed its tool first; the humanoid has
  none to stow), and an abort is NOT an `error`: what it did is SCORED AS
  IT STANDS. ⚠ `needs_charge` and `interrupted_routine()` are not
  the same check. ⚠ A procedure's walk is a safe point every second (#381),
  its `stop` only READING one due (`interrupt_due`): the walk -- or a
  `find` -- ends where it stands and its verb asks (`steps._asking`, #692);
  carried on, a walk goes on from there on a fresh plan and a find with its
  search (`find_tag_routine(resume=)`: the step its stop cut short taken
  again, its record one find), with the patience their own clocks left,
  never past the run's budget; stopped, the verb is `stopped: interrupted`
  in BOTH runners (`steps.run_verb` reads the `aborting` latch), never a
  failed step. ⚠ EVERY ASK ENDS THE STEP ITS ROBOT DIES OR FALLS IN (#671;
  a walk's inside its verb, one between verbs in `steps.asked_routine`; the
  other robot goes on through it now): its row kept `unanswered` (so is one
  the run's stop cuts short), its call never collected, and fallen between
  verbs, the next verb is the step the run stopped at, never begun,
  `FELL`.
- **The memory is four tiers over one record store, and every text surface is
  a DOCUMENT or a MESSAGE** (issues #217, #221; Overseer.md §7).
  `mind/memory.py` is the store (SQLite + FTS5, one `memory.sqlite` per robot,
  WAL — ⚠ the default `synchronous=FULL` cost 100 ms a write), append-only: a
  removed line is RETIRED, never deleted; a true death is a new GENERATION and
  keeps every row; every `.md` the robot reads is a view rendered from rows
  (`mind/thoughts.py`; `mind/store.py` carries the FILES). The tiers: the
  constitution `Main.md` (HUMAN, no write API; a LIBRARY FILE
  `mind/constitutions/<name>.md` named per robot by `$PLUGGY_CONSTITUTION` /
  `_2`, rendered every run — a hand edit is set aside as `Main.1.md`; name +
  sha256 ride `build.constitutions`; a swap is a `constitution_changed`
  event and a new period), core (`Goals.md`, `Top_of_mind.md`), notes
  (`Notes.md`, `Findings.md` as `findings/<task>`) and History. ⚠ `default.md`
  is what the served humanoids read, byte for byte — their fixture
  recording carries it (`tests/test_telemetry.py`) — and every file opens
  with the one body paragraph, the humanoid's, written in since #559's stage
  4; `tests/test_constitution.py` reads EVERY library file (no number, `%` or
  `->`, no hazard→act tactic, no imperative menu act, no robot's name). Every
  row is in `mind/text.py`; `text.admit` is the ONE gate every document write
  passes; a refusal is narrated AND written to History, the reason before
  what it tried (#409), never swallowed, ⚠ and a full document's says what
  it HOLDS, never what the refused write would have made (#688: "65 of 64"
  read as over the cap; `text.held`, its one shape), as each notes-tier
  index rides the turn beside it (`holds`); on EVERY arm, memory is not a
  rail. ⚠ **`think` is the FIRST property of the decision schema**
  (constrained decoding follows property order). ⚠ **`recall` is an ACTION**,
  never an order (`Menu.orderable`), rationed by `MAX_RECALL_RUN`; its
  chain ends at any other action but a fallback's, which keeps it ONCE, a
  second running dropping it (#604: the post-recall turn is the heaviest);
  its rule says what a find searches, every one of `RECORD_KINDS` in the
  robot's words, and `FIND_LIMIT` formatted in (#738), and a find brings
  back eight of its own, a recall's History lines left out before that
  limit and as many more asked as a `read` beside it brought (#739);
  `tests/test_recall.py` pins each rule. ⚠ **The ownership split is the
  instrument** for quality five: nothing in `economy/` may read the goals. ⚠
  The prompt-cache split is by WRITER
  (`test_what_the_robot_writes_it_can_read_back_the_same_run`). ⚠ The robot's
  NAME is not in `Main.md` (`robot_display_name`, `$PLUGGY_ROBOT_NAME`).
  `THOUGHT_FILES` / `THOUGHT_VERBS` / the `recall` event / `RECORD_KINDS` are
  two-repo contracts, and the rows ride the wire as rows (a `record` event per
  write and per RETIRE, a `records` snapshot on open). The state diagram in
  `README.md` ("The robot's day, as states", under the first screen, which
  is for people: #714) is pinned by `tests/test_readme.py`.
- **The robots can read a changelog of their world, and it is a human's
  text** (issue #617; `mind/changelog.md`, `mind/changelog.py`; Overseer.md
  §7b): dated entries, newest first, read through `recall` (`changelog`,
  `changelog 2`, a page a block), the newest date beside today's (UTC) in
  every turn (`changelog: {newest, today}`), and once a stream where a mind
  reads it (`CHANGELOG_MESSAGE`), which the site keeps on the run and shows.
  ⚠ FACTS ABOUT THEIR WORLD AND BODY ONLY: never what we measure or why, how
  anything is graded, a hidden truth (the mouse's nature, a prop's draws,
  the held-out tasks) or what we hope, and never advice (a test reads every
  item, each rule shown to catch a sentence that breaks it). ⚠ BEN APPROVES
  EVERY ENTRY: `/pw-release` (`.claude/skills/pw-release`) drafts it,
  commits it to staging and opens both repos' "Release" PRs, the site's
  first, and never merges or deploys. ⚠ PER TURN, NEVER THE PREFIX: a new
  entry moves no `prompt_sha` (a test).
- **A mind can read Wikipedia, and code does the fetch** (issue #216;
  Overseer.md §2e): the `lookup` field; `Wiki.read` fetches ONE summary on
  the decision's worker thread (`TIMEOUT_S` 10, never raises), shown ONCE as
  the `reading` block (`library` is the PROCEDURE library's). Rationed like
  escalation (`LOOKUP_MIN_INTERVAL_S`, `LOOKUP_SHARE`, `LOOKUP_POINTS`).
  `LIBRARY_RULE` prescribes nothing (a test reads it). ⚠ The test suite never
  touches the network: every test hands `Wiki(fetch=)` a dict.
- **A mind can open support tickets, and a person closes them** (issue
  #284; Overseer.md §2g; `tests/test_tickets.py`): `ticket {kind, title,
  text}` and `ticket_reply`; `TICKETS_RULE` PRESCRIBES NOTHING.
  `MAX_OPEN_TICKETS` 3, `MAX_TICKET_CHARS` 500 both ways, and ⚠ A CUT IS SAID
  OUT LOUD. ⚠ An operator's reply or close reaches History WHOLE,
  with no title (`remember(room=)`, #433), and a line History's cap does cut
  says so inside the cap (`thoughts._line`). The desk is the LIFECYCLE's
  and survives a true death. Three admin inbound kinds (`ticket_reply` /
  `ticket_close` / `ticket_delete`), ⚠ TAKEN IN A PAUSE TOO, every robot's
  on its own desk, none once a stop is asked (#729; `_ticket_lines_step` in
  `_mode_step`'s slice): taken at a pass alone, ten lines sent while paused
  were lost to a restart; ⚠ one the desk fails on is `refused`, said, the
  desk as it was (a write it cannot make rolls back), and never ends the
  run; ⚠ EVERY COPY OF A LINE TAKEN IS ANSWERED, the same process's too
  (the inbox drops no ticket line as a replay, only a copy still queued): a
  reply sent again `again`, not put twice (`Desk.taken`, off the ids the
  desk keeps apart from the thread, `Ticket.refs`); ⚠ a stop
  (`MissionAborted`) is never caught as a desk failure. A close PAYS the `ticket` row ONCE through
  `scoring.evaluate` + `_bank` (a replayed close answers `paid: false`; ⚠ NOT
  the visitor tier's `settle`: a true death restarts the ledger's `seq`). ⚠
  CLOSES ARE ORDERED BY THE DESK'S OWN COUNT (one from before the count by
  its id), NEVER SIM TIME, AND TRIMMED ONLY ONCE PAID (#594, `Desk.closes`,
  `Desk.trim`): after a start-over put the clock back to 0, a close on a
  full desk ranked behind twenty from the old clock and was trimmed before
  it was paid. ⚠ No
  decision field closes a ticket, and nothing in `economy/` imports the desk.
  The website's half (`pw_tickets`, the Tickets card on `/controls`) holds an
  admin action until the `ref` comes back.
- **A mind can LOOK at the world as the site draws it, and the picture is
  the sensor** (issue #275; Overseer.md §2h;
  `tests/test_look.py`): `look` is an ACTION; a `look` event with the head
  camera's pose goes out (⚠ the camera is the BODY's, `Body.head_camera`:
  another body's name in the loop took the served pair down, #408), the
  website answers with the `image` inbound kind,
  and the JPEG rides the NEXT turn as `seen`, an image part of the user turn
  (`llm.image_part`). ⚠ The dressing may never contradict the geometry where
  the robot can reach. ⚠ NO CAPTION, EVER: nothing the lifecycle emits says
  what is IN the picture; the MIND looks (`build.eyes` names the model). The
  lab's `cageInView` (#605) is the cage's own sensor, cast off the world at
  each decision through the camera and frame a look takes, never read off a
  picture. ⚠ The
  bytes leave the state in `model_state`. `$PLUGGY_LOOK=0` turns the eye
  off. ⚠ ONLY THE WEBSITE'S WORD THAT A RENDERER IS THERE OFFERS `look`
  (#357): the `renderer` inbound kind, a STATE the door keeps
  (`Inbox.renderer`), a pair's router hands both robots and a dropped link
  forgets; without it the state says `camera` and a look that raced the
  word is `none` / `unanswerable` at once, never ten seconds stood. ⚠ The
  word decides whether a wait BEGINS, never ends one (a renderer that
  reconnects mid-render still answers), and a header names the eye's kinds
  in every mode (`EYE_INBOUND_TYPES`): a hub never widens past a header.
- **A mind can write procedures** (issue #166;
  `procedure/lang.py`, `axes.py`, `library.py`; Overseer.md §2b):
  Python-SHAPED, parsed with `ast` and interpreted as a routine — NEVER
  executed (a test asserts no `exec`/`eval`/`compile`). The grammar is closed
  (the verbs as statements, `read("sensor")`, locals, arithmetic, `if`, `for
  ... in range(N)` and `while` capped at `MAX_ITER`); anything else is refused
  with its line, every reason at once, before a step runs. ⚠ A REFUSAL INSIDE
  A CALL NAMES THE CALL ONCE, as History names a failed step (`line 3, wait:
  …`; #463): `check_step`'s reasons never name it, their callers do. ⚠ A VERB
  MAY BE AN `if`'S TEST ONLY WHERE THE WORLD'S FACTS SAY SO
  (`WorldFacts.verb_tests`, #493's practice: `if not move_hand(...)`, its
  failing read, never the procedure's end; everywhere else a failed verb
  still ends it), and `sin`/`cos`/`atan2`/`sqrt` likewise
  (`WorldFacts.math`): the served humanoids' facts turn both on
  (`served_hand_facts`), and their rule says so. ⚠ A FALL ENDS THE RUN, A
  TEST OR NOT, AND A DEATH ENDS IT AT ONCE (#671; Overseer.md §2b;
  `steps.run_verb`, its `_until_down_routine` closing the verb the step
  `Body.falls` counts or `dead` is set, a dead robot beginning none;
  `lang.LIMITS`): a fall is the step the run stopped at, in the verb's own
  words (`FELL` where it has none), no test read false for it, and the
  language's text says so; a death is `stopped: died`, "my death ended it at
  line N", the verb's hand halted (`Body.stop_hand`), and a death in the
  interrupt's ask between two verbs (it steps the world) is read before the
  next. ⚠ THE MOTOR LEVEL
  IS `move(axis, target)` AND `read(sensor)` over REGISTRIES (`axes.AXES`,
  `axes.SENSORS`): a new tool or body adds its entries there and the language
  does not change. Budgets (`budget(steps=, seconds=)`, steps the verbs a
  run calls) are capped by code (`MAX_STEPS` 200, `MAX_BUDGET_S` 1800) and
  checked at every verb; a computed argument by the same `check_arg`. ⚠ THE
  TEXT SAYS ITS NUMBERS OFF THEIR CONSTANTS -- the caps, 60 verbs and 600 s
  without a budget, a name's rule (`lang.name_rule`, `MAX_NAME_CHARS`),
  `step`'s bounds off its own arguments (`steps.step_bounds`, #794) --
  and a tag is named by its number in each verb that takes one (#640:
  unsaid, 11 of 11 first answers were refused; a test moves the constants);
  a refused name says its own reason, once, never "reserved" for one that
  is not. ⚠ A SOURCE IS `MAX_SOURCE_CHARS` (3,000,
  #560; 1,500 before), SAID IN THE TEXT, and one over it that parses is
  refused with every reason (the cap's alone hid #615's six other faults).
  ⚠ A SERVED ANSWER'S IS CUT ONE PAST THE CAP FOR THE WIRE AND JUDGED AS IT
  WAS WRITTEN (`Menu.validate`, the one cut a source meets;
  `Decision.define_written`, in no `as_dict`; `tests/
  test_procedure_feedback.py`): judged off the cut, every refusal said
  "3001 characters" and told what the cut had made of the text as faults
  (Observatory.md, the period of `loop-k4`). A refused define's `reasons`
  may so name a line past the `source` its event carries. ⚠ A DEFINE'S
  REFUSAL SAYS AT MOST `library.MAX_FAULTS_SAID` (20) OF ITS SOURCE'S FAULTS
  AND COUNTS THE REST (`(+N more)`: judged whole, a fault a line said 5,401,
  1.26 MB on the status line and the wire), and the library refuses one past
  `MAX_PARSE_CHARS` unread, as `lang` does.
  ⚠ A RUN IS `MAX_STATEMENTS` (100,000, ~0.1 s: four nested loops in one
  def could run 10^8 on the physics thread). ⚠ DEFS CALL DEFS where the
  facts give calls (`WorldFacts.calls`, #560: every hands world, the served
  pair's too; `tests/test_calls.py`): a source holds one def or more, the
  FIRST runs (no argument without a default), and a def calls another --
  its own source's, else in a library the library's -- as a statement or
  an `if`'s test, its arguments numbers or names typed by their use (names
  join with `+`, the one thing a name does), a name a call passes checked
  against the world through the calls it came by (`lang._named`); one
  budget, the first def's; `MAX_CALL_DEPTH` 4, never round to itself; no
  returned value, and a callee's locals ride the readout as `callee.name`.
  The library (`MAX_PROCEDURES` 8; `define
  {name, source}` / `undefine`) survives a restart and is recompiled against
  today's world; a REPLACEMENT IS ONE ANSWER (`_define` removes before it
  adds). ⚠ A REFUSED DEFINE SAYS EVERY REASON AT ONCE, THE LIBRARY'S AND
  ITS SOURCE'S (`Library.refusal`, `define`'s and `check`'s one door): told
  its room alone, a robot made room and was refused again for its source
  (11-14: 8 of 21 "library is full" refusals); in History on two lines
  where both stand (`_remember_refusal`: on one, its cap cut the faults). ⚠ EVERY ENTRY IS RECOMPILED AGAINST THE OTHERS, CALLEES FIRST,
  AFTER EVERY CHANGE (`Library._relink`): a caller whose callee went is kept
  and marked, and History says it (`callers_moved`); one whose first def
  needs arguments is callable, never `runnable`. ⚠ Invoked as `procedure:<name>` (the action, a standing order or a
  map row; `order_runnable` reads `state["procedures"]`); `procedure:new`
  (`PROCEDURE_NEW`) runs what the SAME answer defines (the enum is built
  before the answer) and never as an order or a row. ⚠ EVERY RUN LEAVES ONE
  HISTORY LINE (`lifecycle.procedure_outcome`), ITS TESTS THAT READ FALSE
  COUNTED AND EACH LINE'S FIRST REASON SAID inside History's cap
  (`tests_read_false`, #629: said to the log alone, 80 measures that read
  false came out "(2 steps)", and the robot built theories on it) and WHAT
  EACH STOP CONDITION READ (`stops_said`, #631: told only `reach.stopped`,
  Luca read a stop 0.18 s into a reach as its hand at a drawer), and its
  `program` verdict is the run's own end (`ok`), never its count. ⚠ A
  REASON WITH A SHORTER FORM (a step's `brief`, the start of its reason: a
  `spot` that saw nothing names its picture's sides, its `brief` the top
  alone, #728) IS SAID IN FULL ONLY WHERE THAT ONE MOVES NOTHING ELSE IN THE
  RUN'S LINES, each in the run's order, else in its shorter form -- none in
  full, the lines byte for byte as before -- the layout reading lengths
  alone (a test): in full, the sides crowded History's line in 40 of the 74
  runs with a refused `spot` on 11-14/15, the `spot`'s own reason gone in 24
  (Observatory.md). ⚠ `drive_to(x, y,
  patience=)` (#381): 60 s unsaid, `MAX_PATIENCE_S` 600, never past the
  run's own budget (`run_verb(until=)`); an argument with a `default` may be
  left out; its text says the walk's keep-off off `WALK_KEEP_M` (the
  humanoid's `INFLATION_CELLS`) and where a walk sent to a wall or a
  counter's edge ends, `steps.WALK_ENDS_M` -- ⚠ FLOWN, never derived: the
  keep-off moved, fly it again (#700; SimNotes, "Where a walk ends by a
  wall"). ⚠ A PROCEDURE'S LOCALS ARE ITS READOUT (#227:
  `lang.run_procedure_routine` returns them, the `procedure` event carries
  them, and History says them beside the run's line, on the next, or on
  both (`_readout`); ⚠ EVERY NAME SAID OR COUNTED, `(+N more)`, the two
  lines' width the only limit: a silent cap at twelve hid names from 97 runs
  of 167, #658). ⚠ The procedure rule's example
  (`hands_procedure_rule`) may not show charge, a battery threshold or the
  rack. ⚠ The site's Procedures section is built off the `procedure`
  event (`library`, `failedLine`; `failedAt` counts verb calls, not lines;
  `completed` every call made but one that ended the run, a test that read
  false among them, and `testsFalse` beside it, #629: it reads a failed
  call as `total > completed`).
- **The allowance** (`mind/spend.py`, `mind/mode.py`, issue #37; Overseer.md
  §8): the model is SHOWN what its thinking cost and has one boolean
  (`escalate`); every gate is code — `$PLUGGY_WEEKLY_USD`, a ten-minute
  interval and a 10 % share — and the answer comes from `$PLUGGY_ESCALATE_TO`
  (off this period). ⚠ Billed is billed (metered BEFORE the parse). ⚠ **It
  covers the ROUTINE mind** (#225): a spent purse refuses the next call as
  `fallback:allowance` (policy class). The deployed purse is $20 a week since
  2026-10-31 (the box's `.env`, over the WEBSITE'S `compose.yaml` pin of
  9.30, $40 a month, rooftop-media-2026 #404): unset, the image's own
  default is $10, and every run from 2026-09-17 until that pin flew at $10
  (Observatory.md). ⚠ Points buy ACCESS, never money. Three operator
  modes from `$PLUGGY_MODE_FILE`, never written by the robot: `llm`,
  `scripted`, `paused`. ⚠ Unreadable or unknown means `llm` (failing safe here
  is failing OPEN). ⚠ A paused robot emits no frames, so `mode` is a MESSAGE
  with a heartbeat too, and `RealTimePacer.resync()` on resume. ⚠ THE FILE
  IS ON THE SWITCH'S OWN VOLUME (#562; `pluggy_switch`, read-only in the
  sim): the website writes it, by hand and on its schedule (weekends as
  decided, the hours an admin's setting, off until an admin turns it on),
  and mounts nothing else of the sim's; both robots of a pair are told a
  pause, and a wake says how long the WORLD slept, off the file's `at`
  (#594: a process started into a pause counted from its own start, 117 s
  of a pause hours long).
- **Which model is `$PLUGGY_MODEL`; which backend is `--overseer-backend` /
  `$PLUGGY_OVERSEER_BACKEND`** (issue #19; Overseer.md §6): an `org/name` id
  goes to the HuggingFace router (`mind/llm.py`), a bare id to the Anthropic
  SDK, `local` to ollama, `openai-compatible` to somebody else's endpoint; the
  non-SDK backends are ONE adapter (`llm.ChatClient`) and `llm.build_client`
  is the only function that knows a vendor. The deployed pick is
  **`zai-org/GLM-5.3-Flash:baseten`** (the box's `.env`, pinned 2026-11-05
  in #604's follow-up; `:cheapest` from #225 until then, three providers
  that were three minds). ⚠ **The provider is the model
  id's to say** (`org/name:<provider>`, `:cheapest`): a BARE id is billed at
  the router's preference (measured ten times the cheapest rate). ⚠ **A
  candidate is measured through the DEPLOYED prompt** (`overseer_probe.py
  --deployed`). ⚠ The grammar makes a small model safe (`Menu.schema()` as
  `response_format`; refused once → prose, and `constrained` goes False and
  SAYS so); no bare `{"type": "object"}` in the schema; every request carries
  `llm.USER_AGENT`. ⚠ A reasoning model needs its budget
  (`MAX_TOKENS_AUTONOMOUS` 64,000 since 11-22, with the deadline -- 32,768
  from #604's follow-up -- and no higher than the default
  `claude-haiku-4-5` writes; the escalation's with it; the interrupt's `MAX_TOKENS` 4,096, twice its longest think, so a
  robot asked as its pack runs low is not held still for minutes; an answer
  its tokens ran out on is `fallback:cutoff`, billed). ⚠ THE BUDGET IS SIZED
  TO `CALL_TIMEOUT_S`: past the deadline a think that ran out is a timeout,
  booked at an estimate and counted toward the cooloff, where inside it it
  is a cut-off metered and said (`test_the_budget_is_sized_to_the_deadline`).
  ⚠ `:cheapest`'s providers are not one mind, and the difference is mostly
  their default EFFORT: `$PLUGGY_REASONING_EFFORT` names it (the request's
  `reasoning_effort`; unset, the provider's; `build.reasoningEffort`) --
  one model thought 1.5k tokens a turn on deepinfra and 5.2k on baseten,
  another none and up to 51k. Measure a candidate BY PROVIDER AND EFFORT on
  the live robots' own turns, never the probe's synthetic one alone, and
  confirm it flown. A decision a response came back for says who answered
  (`Decision.call`, the `call` event, `pw_decisions.provider`): ⚠ THE
  PROVIDER THE ROUTER'S ANSWER NAMES, in the pin's own words
  (`llm._who`, `ChatClient.provider_ids` off the catalogue `pricing()`
  reads), its header beside it as `route`: the header may name only a
  router behind it (Overseer.md §6, "Who answered"). Money has THREE
  states: "no API cost", "unknown" (`priced: false`), a number.
- **What an errand costs** (`economy/energy.py` + `energy.json`,
  `$PLUGGY_ENERGY`; Overseer.md §5).
  `needs_charge` is checked BETWEEN errands, so every errand is priced
  (MEASURED, `scripts/energy_spike.py`) and the loop refuses to start one it
  cannot pay for:
  - **four answers, three behaviours**: `ok` runs; `charge_first` defers,
    charges and retries; `beyond` drops the errand; `overspend` runs it and
    says the cell was always too small. Collapsing any pair is a real bug;
  - **the margin is all-or-nothing**: an errand must leave the return-trip
    reserve behind, but only in a world whose charged pack funds its dearest
    job PLUS the reserve. One number per world, so `Task.claimable`,
    `fundable_wh` and the errand gate are the same arithmetic; the reserve is
    a property of the floor plan and does not scale with the pack;
  - **where two honest measurements disagree the table carries the dearer**,
    and a cost key may name a TARGET. Padding is never the fix; a second
    measured row is. ⚠ Every row is measured FROM THE STATION, the place a
    job is taken from -- with several, the DEAREST (#560: the mall's, 43 m by
    route from the storeroom's counter; `energy_spike.py --station`: left
    to choose, a job is measured from the nearest) -- and a first job flown
    from the explore's end, or a first search of a fresh map, is not
    carried. An overrun smaller than the
    margin cannot strand the robot; a
    bigger one is a stale table and the loop says so at 10 % over;
  - **a timeout in seconds is a timeout in watt-hours**: `charge_timeout`
    scales with the pack and with `charge_scale` (`$PLUGGY_CHARGE_SCALE`,
    TEST-ONLY).

### The served world, the wire and the fixtures

- **A restart is a continuation** (issue #345; Webserver.md "A restart is a
  continuation"; `tests/test_continuation.py`): the world is saved to
  `$PLUGGY_WORLD_STATE` every `SAVE_EVERY_S` (60 sim s) on the LAST robot's
  seam and when a run ends, and the next process carries on from it. ⚠ SIM
  TIME CONTINUES (`data.time` comes back with the bodies; nothing is rebased;
  the board loads with `rebase=False`; `max_sim_time` is a RUN's budget). ⚠
  BODIES BY NAME, never by `qpos` layout, with the solver's WARM START
  (without it a step parts by 1e-12), and the LAST STEP STEPPED AGAIN from
  where it began (#420; `LastStep`, `replay`): a running world's forward
  pass is a step behind its `qpos`, and one forwarded fresh parted at the
  walking policy's first decision. ⚠ AND THE ISLANDS' SLEEP (#779;
  `sleeping.kept`, `put`): MuJoCo's own state calls leave `tree_asleep` out,
  so a save carries it by each tree's root body's name (the replayed step's
  too), a write the next step will wake a tree for applied first (saved as
  it stood, a prop set out asleep came back frozen at its new pose), and a
  restore forwards with every tree awake and puts it back -- put back as
  MuJoCo puts a state, every island woke at a restore and the world parted. ⚠ AND THE BOOKKEEPING A ROUTINE STILL
  OWED IT AFTER THE HOOKS (`_after_step`: the look, the depth frame's fold,
  the scan) BOOKED THERE (#749; `Body.book_owed`; Webserver.md): the keeper
  saves inside a step's hooks, so every routine that books its steps yields
  them through `Navigator._booked_routine` (a test reads every call of
  `_after_step`), the keeper's hook is a `Body.last_hooks` one (after every
  step hook, whenever hung), no save is taken on a step a death or a
  stand-up landed in (`Keeper.landed`), and a routine they close there owes
  nothing (`Body.forgo_owed`). A new piece of state that decides
  anything goes in a `kept_state` / `restore_kept` pair beside its class, and
  `scripts/determinism_spike.py --resume-at T` must stay IDENTICAL after the
  restore -- ⚠ FROM A SAVE WITH NOTHING IN FLIGHT (#780): a restore begins
  the day loop again at its top, so a walk, the explore, a charge trip, an
  errand or the day's start a save lands in ends there by design (the errand
  in flight ends, below) and the day after differs; `--in-step` saves past
  them and says so (`Flight`), and one in the stand-by holds a fresh 5 s, so
  a branch a later pass takes (a charge) begins at another instant -- a save
  at the loop's pass keeps its passes' times. ⚠ A signal only ASKS
  (`Keeper.request_stop`); no periodic save mid stand-up or mid-move (a
  humanoid getting up is a policy part-way, one with a hand out is
  `Body.working`, one stepping aside is a walk no routine holds;
  `Keeper.busy`), NEVER on a crash. ⚠ A STOP WAITS FOR A LIVING BODY
  MID-MOVE `STOP_WAIT_S` (5 s, WALL, `Keeper.clock`) AT MOST, AND FOR ONE
  LYING DEAD NOT AT ALL (#804; Webserver.md): then it stops at the next
  step no death or stand-up landed in and the run's end saves the world as
  it stands -- Docker kills 10 s after its SIGTERM, and waited out, an arm
  kept out was killed unsaved; ⚠ WHILE AN ACTIVITY IS PART-WAY FOR A
  LIVING ROBOT (`Activity.part_way`, read whatever the arms are doing: a
  station's plug in a living robot's hand -- a dead one's would hold every
  stop to the last bound, unsaved, and a death on the floor holds off the
  periodic saves: the restore would undo it), ON TO `STOP_LAST_S` (8.5 s),
  THEN UNSAVED, its count given back (a plug restored in its jaws is
  carried, its cup left empty); ⚠ EVERY STOP READS WHAT IS PART-WAY
  `PART_WAY_LEFT_S` (0.1 s) FIRST (a pad flickers off a plug in the jaws),
  but a stop asked while paused stops at its step; with no stop asked, none
  of it runs (each a test). It says so after `stopped by
  SIGTERM`, and every run's end that saves nothing (`Keeper.finish`) says
  `world state: not saved`: a reading keys on both (a crash and a second
  signal end as before, with their own exit lines). ⚠ One physics stretch
  past the margin (a refused reach's posture search, 6-12 s) still carries
  a stop past the kill; a `stop_grace_period` only adds room.
  ⚠ A STOP ASKED WHILE PAUSED ENDS THE
  PAUSE (#594, `HubLifecycle.stopping`): the world stops at that step, and
  the run's end (`Keeper.finish`) saves it -- unless a LIVING body was
  mid-move, when it gives back the restore `load` counted -- a paused world
  steps nothing, so the keeper's hook never ran, the process was killed
  unsaved, and three restarts while paused started the world over. ⚠ Every
  other run's end saves as it always did, whatever a body is doing (skipped
  for `busy`, an end inside a death's 300 s came back from before the fall,
  alive). ⚠ A CHARGE STOPS ON THE RUN'S HOUR WITH ITS PLUG IN where a next
  run carries on (#654; `HubLifecycle._hour_up`, `continuing`, off in a demo
  or a test; Observatory.md): its row banked, its state left `CHARGE`, a wait
  for a taken station, a search and the trip's next leg ended with it; the
  next run's mind is asked, a `charge` goes straight on
  (`go_charge_routine`), the plug comes out by hand at what moves the body
  (`unplug_routine`: an `explore`, a procedure's first verb not in
  `steps.STILL_VERBS`) and at a full pack (`CHARGED`, `_clear_rack_routine`:
  nothing else ends a hold of the station), and what stands still leaves it
  in. ⚠ A PERSON'S MESSAGE ENDS A CHARGE'S HOLD, ITS PLUG IN, WHERE THE
  MAP'S FIRST `message_received` ROW ASKS AND A CALL WOULD GO OUT (#730,
  Ben's calls of 11-16 and 11-18; `HubLifecycle._spoken_to`,
  `tests/test_charge_answer.py`; Overseer.md §10): the loop asks at once on
  those rules; ⚠ A FALLBACK GOES BACK ON THE CHARGE and its order runs when
  it ends (run at once, an `explore` order unplugged a robot part-charged);
  ⚠ ONE CHARGE HOWEVER OFTEN BROKEN (`_open_charge`): one row from its start,
  one cycle and one `task_complete charge`, carried on, filled standing
  still or full at the run's end; ⚠ N = 1: a failed call takes every
  message it held, and one passed over twice -- an answer to nobody or to
  the other robot -- is owed no more (`_asked_about`); ⚠ the break's ask
  passes the idle-run throttle. ⚠ "AT THE STATION" IS READ OFF THE PLUG, NEVER `state` ALONE
  (`_clear_rack_routine`, the linger log, `Encounters`, a `tell`'s claim);
  ⚠ AND A CATCH'S WELD ANCHOR IS KEPT (`Station.restore_kept`: compiled it
  is 1 m off, and a restart read the plug at 3,100 N and threw it). ⚠ ANOTHER BODY IN
  THE SAME HOUSE CARRIES ON (#559,
  `lifecycle.HOUSES`, `continuation.same_house`): a `home_quad` save in
  `home_humanoid` keeps the clock, the deaths and the jobs as a changed
  world does, never the bodies or maps, and the pack at the SHARE it was
  saved at (`capacityWh`; a save without it is on the quadruped's served
  pack; the same body on another pack keeps its Wh), History saying
  `BODY_CHANGED`; a held job the new world cannot do is back on offer
  (`_resume_jobs`). Three refusals, said in History: a changed
  GEOMETRY (`fingerprint`) keeps the clock, packs, deaths and jobs but not the
  bodies or maps, and so does a save of another `MAP_EPOCH` (bumped when the
  kept maps are found laid wrong, #425 and #476, or are laid by a rule no
  longer the map's, #581's band, or may hold a room laid twice after a
  fall, #681; `MAPS_DROPPED` says the newest bump's reason); a save restored `MAX_RESUMES` (3)
  times without a new one is not trusted. ⚠ A SAVE READ AND REFUSED IS A
  START-OVER AT ITS OWN CLOCK (#594, Ben's call; `Loaded.start_over_t`,
  `continuation.start_over`): the world from its XML BUILT at the save's
  `t` and nothing else of it, its board on that clock
  (`TaskBoard(start_over_t=)`), its budget and the producer's first offer
  counted from it; begun at 0, every stamp the volume keeps stood in its
  future. COUNTED AS A RESTORE IS (`MAX_START_OVERS`, under its own world,
  given back by a clean stop): after three that died before their first
  save, and with no clock to read, the start is at 0. ⚠ The errand in flight ends; its
  job does not (`_resume_jobs`): a procedure job stays claimed, its watch
  carried on (`jobWatches`), and one this world cannot do goes back on
  offer. The hourly ceiling is still
  rooftop's `compose.yaml`; lifting it waits on #349.
- **An admin can reach into world state, and every reach-in is recorded**
  (issue #119; Evaluation.md §5, `protocol/README.md`): `set_battery` (a
  `frac` OR a `wh`), `set_points` (an ABSOLUTE balance, never a delta) and
  `reset_robot` are inbound kinds, admin-only AT THE WEBSITE, code-handled
  on the physics thread, never shown to the overseer (`reset_tool` went with
  the quadruped's tools, #559). FOUR traces each (`life.interventions`, an
  `intervention` event, narration, History). ⚠ A `reset` of a DEAD robot is a
  rescue, not an intervention. ⚠ `set_points` breaks `earned - consumed -
  spent == balance` ON PURPOSE (`Ledger.intervene`, `Ledger.intervened`). ⚠
  `set_battery` does not revive a dead robot.
- **The header says which build produced the stream** (issue #132;
  `evaluation.identity.build_identity`): the `build` block carries the
  commit, the data files' and world's hashes, the arm, the mind, the pack
  and the body; only `serve.py` supplies one. ⚠ `build.model` is the MIND,
  the top-level `model` is the WORLD. ⚠
  `self.build` on `FrameBuilder` is its METHOD (the identity is
  `self.identity`). ⚠ The commit is baked (`--build-arg PLUGGY_COMMIT=$(git
  rev-parse --short HEAD)`) and the build is RED without it.
- **The deployed world is READ through one route, and the commit comes first**
  (issue #159; Evaluation.md §5 "How the observatory is read"): `GET
  /api/pluggyworld/observe` with `Authorization: Bearer
  $PLUGGYWORLD_READ_TOKEN` — a SECOND secret, never the ingest token. ⚠
  `THOUGHT <verb>: <line>` (`protocol.THOUGHT_VERBS`,
  `tests/test_thoughts.py`) is a two-repo contract the site parses.
- **A recording carries the robot's map**: `GridSampler` is shared; a
  RECORDING skips a repeated image and writes at 0.2 Hz, the LIVE stream does
  neither (the hub caches the newest grid for late joiners). ⚠ Row 0 of the
  PNG is the `y_min` edge (`tests/test_telemetry.py`). **Goals are streamed**:
  one `goals` message on open (`steering` says whether an overseer reads them;
  Overseer.md).
- **The visitor channel** (`mind/inbox.py`, issue #16; Overseer.md §10) makes
  the ingest socket bidirectional: inbound arrives on the publisher's sender
  thread (one thread owns the connection) into a bounded DROP-OLDEST deque the
  physics thread drains; the overseer answers at most ONE message per turn, as
  a typed `visitor_reply`. ⚠ RATINGS NEVER REACH THE MODEL, nor admin
  commands. ⚠ AN EARNING NAMES ITS LIFE: `earned` carries `generation`,
  because `seq` restarts on a true death. ⚠ A dropped message SAYS so
  (`dropped` is in `VISITOR_OUTCOMES`, NOT in `DECIDED_OUTCOMES`). ⚠ ONE
  inbound kind, `message`; the OUTCOME carries the distinction, and legacy
  kinds and outcomes are folded at the door (`answered` must still render). ⚠
  The header advertises `accepts` PER KIND, as the switch is at the CONNECT,
  and ⚠ every served `mode` message carries it as the switch leaves it
  (`recorder.heard`, rooftop-media-2026 #518; protocol/README.md), or a
  link opened while paused hears no message until the next run. ⚠
  Sanitising is NOT the security
  boundary; the framing and the fixed menu are. ⚠ EACH PERSON'S CHAT WITH
  A ROBOT IS THEIR OWN (rooftop-media-2026 #518, Ben's call of 2026-11-17;
  one room per robot since #485 before it): the site shows a visitor only
  their messages and the replies to them, and every message carries
  `earlier`, the newest `MAX_EARLIER` (6) LINES of THAT PERSON's
  conversation with that robot, the website's state, never another
  person's line nor a `say`; the VISITORS rule says so. ⚠ The VISITOR
  narration says neither whose message nor what ("VISITOR message answered:
  <outcome>"), and the site's hub relays the `visitor_reply` without its
  words; ⚠ the robot's own lines still may: History holds every exchange
  (its `record` events reach every viewer, and the rule says History is
  read by everyone watching), and its `THINK` and `DECIDE` lines are its
  thinking (the memory left as it was: Ben's to revisit). The
  robot's own lines are a SHAPE (`robot` on the wire, `you` to the model),
  never a name, because a username can be `you`; an older site's thread
  exchanges are read as their two lines. `sender` is stated by the CALLER of
  `Inbox.offer`, never read off the wire. Each line is filed in History
  under the topic `chat` by its role (a peer's `tell` under none), every
  conversation's (the robot remembers them all, and its memory is read by
  everyone watching), and `read chat` widens the window. ⚠ The robot may
  `say` something to everyone watching, unasked, in no one's conversation:
  a `chat` message, cut out loud as a reply is and RATIONED at `SAY_EVERY_S`
  (1200, a visitor's three an hour) off the STORE's clock
  (`ThoughtFiles.last_said`; a last line stamped after now is a clock gone
  back, and the gate is open, #594); while it holds the state shows
  `sayAgainInS` (`say_again_in`, the gate's own reading), and a refusal is
  a SHORT History line, the attempt quoted to `QUOTED_CHARS` (the deployed
  model sent a `say` on 2 of 4 turns with the wait in front of it); a
  placeholder `say` is nothing said. ⚠ TWO LENGTHS: a visitor sends
  `text.MAX_VISITOR_CHARS` (500, #474), and the robot's own line, a reply
  or a `say`, is `text.MAX_REPLY_CHARS` (1000, rooftop-media-2026 #465: 5
  of its 10 replies 10-29 to 10-31 were cut at 500), each read back in
  `earlier` at its writer's (`inbox.MAX_OWN_TEXT`); the site enforces
  both. The VISITORS rule states the cap, the aim (`AIM_REPLY`, 500,
  which nothing enforces), the window and the interval, off the
  constants; a line past the cap is cut OUT LOUD (`cut` on
  `visitor_reply`, History), and `MAX_RAW_BYTES` (128 KiB) must admit a
  message at every cap. The `tell` stays 280.
- **The serving image** (`docker build -t pluggyworld-sim .`; `Dockerfile`,
  `deploy/`; Webserver.md "Deploying it") runs `serve.py`, and the session
  host as the site's `session` service (#530), and nothing else:
  the packages in `deploy/requirements-serve.txt` (pinned to `uv.lock`),
  `MUJOCO_GL=osmesa` baked in, one offscreen frame rendered at build.
  Configuration is ENVIRONMENT: `PLUGGY_ENDPOINT`, `PLUGGY_WORLD`,
  `PLUGGY_ARM`, `PLUGGY_RUNG`, `PLUGGY_ORIGIN`, `PLUGGY_ERRAND`,
  `PLUGGY_RATE`, `PLUGGY_PACK`, `PLUGGY_BATTERY_WH`, `PLUGGY_RESERVE_WH`,
  `PLUGGY_MAX_SIM_TIME` (a RUN's budget), `PLUGGY_BOARDS`, `PLUGGY_LEDGER`,
  `PLUGGY_WORLD_STATE` (`world.npz` on the volume; unset → every start from
  XML), `PLUGGY_BODY` (unset or `humanoid`: the humanoid pair, the one body
  since #559's stage 5; the site's compose names it),
  `PLUGGY_ROBOT_NAME` (unset → `"Pluggy"`), `PLUGGY_NEAR_FIELD` (unset →
  on), `PLUGGY_LOOK` (unset → on), `PLUGGY_CONSTITUTION` /
  `PLUGGY_CONSTITUTION_2` (an unknown name REFUSES to start), `PLUGGY_PAIR` /
  `PLUGGY_ERRAND_2` / `PLUGGY_ROBOT_NAME_2`, the four data files
  (`PLUGGY_REWARDS`, `PLUGGY_CADENCE`, `PLUGGY_ENERGY`,
  `PLUGGY_METABOLISM` — naming the last turns hunger on), `PLUGGY_SPEND`,
  `PLUGGY_MODE_FILE`, `PLUGGY_WEEKLY_USD`, `PLUGGY_ESCALATE_TO`,
  `PLUGGY_THOUGHTS`, `PLUGGY_MODEL`, `PLUGGY_REASONING_EFFORT`,
  `PLUGGY_OVERSEER_BACKEND`; the secret is
  `$PLUGGYWORLD_TOKEN`. ⚠ A lazy import is the failure mode
  (`perception.tags.kept_detector` imports the detector inside a function):
  `tests/test_deploy.py` blocks the omitted packages and flies the robot; a
  new runtime dependency goes in the requirements too, and a training stack
  never does (#375). This repo owns the IMAGE; the website repo owns the
  DEPLOYMENT (`rooftop-robotics/compose.yaml`; its checkout on the dev box
  is `~/rooftop-robotics`). ⚠ `rooftop-media-2026` in a citation is that
  repo, which GitHub knows as `rooftop-robotics` (rooftop-robotics #524).
  `/var/lib/pluggybot` must be
  a volume.
- **The served process watches its own memory and says why it ended** (issue
  #349; `telemetry/vitals.py`, Webserver.md "When the process dies"): a
  `vitals: rss` line every wall minute; at a RUNAWAY (`RUNAWAY_MB_PER_MIN` 50
  for TWO samples, after a warm-up of five that NO PAUSED SAMPLE counts; ⚠
  a served process builds its cameras' one renderer AT BOOT,
  `Body.build_cameras`, 257 MiB inside the warm-up: built at a first look
  it was a step, and two built a minute apart read as a runaway, #713)
  every thread's stack, then the largest
  allocations `TRACE_S` later; every end Python sees prints `vitals: exiting
  -- <why>`, so a process with no such line was killed. `RunawayRule` is pure
  and pinned with made-up series (`tests/test_vitals.py`). ⚠ `tracemalloc`
  starts at the ONSET, never at boot (the pair ran 5.8× slower), and STOPS at
  the snapshot, in a `finally`.
- **Protocol fixtures are GENERATED** (`protocol/`; a replayer picks its
  scene off the `model` header): the scenes of the SERVED pair's house,
  `home_humanoid` and `home_humanoid_pair` (#559's stage 4; + tag textures,
  and each station's rope as a `cables` entry), `uv run python -m
  pluggybot.telemetry.scene --world home_humanoid [--pair]` -- rerun after
  changing ANY geometry in that world -- and the pair's recording,
  `MUJOCO_GL=osmesa scripts/two_robots.py --world home_humanoid --fast
  --pack demo --near-field --errands none,none --battery 0.38,0.62
  --max-sim-time 600 --record protocol/telemetry.home_humanoid_pair.jsonl.gz`
  (the first plugs in at its station and charges while the other explores,
  then the other, waiting for the station; ⚠ ITS CHARGES ARE SIZED TO THE
  TEST PACK: the second must cross the 19.5 Wh reserve before its explore's
  budget ends, or it never charges -- at 50 Wh from 90 % it did not -- so
  its day runs past the budget, a demo's charge never cut, to ~760 s; ⚠ on
  osmesa, the deployed box's rasteriser: on a GPU's the cameras see otherwise
  and the day goes otherwise, #596): NO
  `--metabolism` there, and no `--tasks`, so no fixture carries a job. The
  quadrupeds' (`home_quad`, `home_quad_pair`, `home_quad_chest`) went with
  them in #559's stage 5; the site keeps its copies, frozen at
  `quadruped-final`. The humanoid's
  `home_humanoid_counter` scene and recording (#530) are `scripts/attempts.py
  --body humanoid --record protocol/telemetry.home_humanoid_counter.jsonl.gz`'s:
  the reference at chest 0 as a session streams it -- rerun after changing
  the house, the humanoid, the counter's set-out or the session's stream.
  Format and versioning rules are in `protocol/README.md`; a
  `protocolVersion` bump is a deliberate two-repo event.
- **A person's procedure flies in a world of its own: user control** (#530;
  `session/`; Webserver.md, "A world of one's own"; protocol/README.md):
  `python -m pluggybot.session.host` dials OUT to the site's
  `/api/pluggyworld/sessions/host` with the sim's secret and says `hello`
  -- the task, the job and `mind.practice`'s language and body sections,
  BYTE FOR BYTE the robot's, and what they list as data (`index`,
  `practice.vocabulary_index`; vendored as
  `protocol/hello.home_humanoid_counter.json`, `--hello`): the site's guide
  for people is held to it (rooftop #441).
  A `run` is refused with every reason before anything is built, else
  flown by a CHILD PROCESS a run (`session.attempt`): the attempt kit's
  lid at the counter, the hands' vocabulary, graded by the same door,
  streamed to the seat's OWN path with the token the site minted, the row
  appended to `$PLUGGY_SESSION_RECORD` (`process: person`, `tokens` 0). ⚠
  NEVER LUCA OR ROWAN, and never the served world's stream. ⚠ ON THE
  DEPLOY BOX, ONE SEAT, ADMINS ONLY (Ben, 2026-10-21; the site's `session`
  service CAPS it at one CPU, never a reserved core). ⚠ A CHILD NEVER HOLDS
  THE SHARED SECRET NOR ANY CREDENTIAL (`host.child_env`). ⚠ GRADED IS THE
  CHILD'S WORD, written to the host's file with the row BEFORE the
  stream's last message (`fly(on_row=)`), whatever ended the process
  after; `ended` carries the verdict, kept until a connection takes it. A
  `cancel` names its attempt. A try its limit cut keeps its run as it
  stood (`lang.run_procedure_routine(into=)`; the robot's practice too,
  which once read "no procedure that compiled"). ⚠ WATCHING NEVER MOVES
  THE FLIGHT: what a page shows of the robot's senses is read on the
  watcher's own streams
  (`Body.hand_watched`, `Body.depth_watched`); read off the flight's own
  `hand_at`, two flights parted (`tests/test_session.py`). A stream opens
  with its set-out's `scene` (`FrameBuilder(opening=)`): a person's
  set-out is drawn afresh, and no vendored scene can know it.
- **The parts list is DATA, and the fixture is read off the sim** (issue #185;
  `humanoid/catalog.py` and `humanoid/bill.py` → `protocol/parts.json`,
  vendored to the website's parts page, and Parts.md's bill: `uv run python
  -m pluggybot.humanoid.bill` writes both, and a test fails if either
  differs): one shelf, `build`, the humanoid's bill of materials (#379,
  #507: `LINES` buy the parts, an undesigned one at an ALLOWANCE with its
  basis, never a price, and a printed one is its filament's line). The
  rover's `body` shelf went with it (#376), the workshop's `catalog` with
  the workshop (#489), the quadruped's bill with the quadruped (#559). ⚠
  EVERY `feeds` VALUE IS READ OFF the robot's model (`WORLDS`:
  `humanoid.xml`) or the live constant — never typed
  (`test_no_feed_is_typed`), so a moved literal is a STALE fixture, and an
  `expect` pins the datasheet's number to the sim's. ⚠ A NUMBER THE DOC
  DOES NOT KNOW IS `null` WITH A `why`, NEVER A GUESS (`NULLABLE`,
  `validate`), and a `why` for a non-null field fails; `partNumber` is what
  you order by, and a class of part stays null. Nothing in `economy/` or
  `mind/` imports it.
- **A recording is a MIXED stream**: event lines ride between frames; dispatch
  on `type`, no `type` means frame, ignore a type you do not know. Ink is
  NEVER MuJoCo geometry — a stroke is a `draw` event, painted in the browser
  (no robot draws since the quadruped's pen went, #559); board state
  (`home/boards.py`) is world state. **The `tasks` block
  is the one wire block that is not a per-key delta**: present means COMPLETE;
  the header advertises `taskKinds`, not ids.
- **Two-repo vocabularies**: `telemetry.protocol.VISUAL_HINTS` (the sidecar's
  `visualHints`; `scene_dict` raises on anything else), `BUILDINGS` (a room's
  `building`), `PLATE_PURPOSES` (`scene.plates[name].purpose`, a glyph for
  visitors, never a colour in the sim). Adding a name is additive, renaming
  breaks both repos (the LCD's screen vocabularies went with it, #559).
  NEVER encode hints as geom colours: the cameras render rgba.
- **Generated worlds.** The HOME world: regenerate `models/home_world.xml` +
  `.meta.json` with `uv run python -m pluggybot.home.world` after changing any
  layout constant in `home/world.py` (the committed pair is tested against the
  generator). ⚠ So the generator runs in the suite while other workers load
  the house: a tag texture it writes goes in WHOLE, and a current one is left
  alone (`tags.write_tag_pngs`, #440). A 2x2 grid inside one fence (#560
  stage 1; SimNotes, "The grown world"): the house and the research center
  north, the park and the mall south, the middle street between the columns,
  the alley between the research center and the mall, the loop round all
  four; a room names its `building` (`house`, `facility`, `mall`) and the
  site paints walls by it. ⚠ NOTHING A TASK WILL SET OUT STANDS THERE
  BEFORE IT: the restaurant's dishware and the store's stock are each
  task's own (#560: every free body costs the physics, every geom a ray) --
  each compiled in at load PUT AWAY until its job sets it out (below, "The
  table set is offered"; the stock with its job, `home.store`, #736). ⚠ THE DINING ROOM'S TABLES ARE A TOP
  ON LEGS (#560; `table_geoms`, the `dining_table` hint, a RESKIN of five
  boxes): crouching to reach, a robot met a one-box table with its thighs
  at about 200 N; table 0's south chair is away, the place a job lays. The
  house's, the study room's and the lab's bench stay one-box `table`s.
  ⚠ The park's trees are REAL obstacles, mapped and routed round
  (`test_dressing.py`'s tollbooth): never decor. ⚠ THE WALLS ARE A ROOM'S
  2.4 m AND THE STAIRS ARE STEPS (#507 stage 5; `stairs_geoms`): five 0.18
  m risers on 0.30 m treads to a 0.9 m landing behind half walls, laid
  where the site drew its flight in the rover's one solid box; the `stairs`
  hint is a RESKIN of many boxes, no longer one (`hints.ONE_BOX_HINTS`).
  ⚠ The lab's and the workshop's props (`activity/cage.py`, `home/props.py`:
  the cage, the tower's blocks and the bench, whose jobs went with the
  quadruped) are geometry the generator emits; behaviour is added beside
  it. ⚠ EVERY PLATE IS FLUSH, THE GARDEN'S AND THE LAB'S THREE (#684, Ben's
  calls; `plate_xml`, ActivityPattern.md §3.1): the floor's own square, read
  by a touch sensor on a site of the world body over it, its pad paint
  nothing touches, hinted `floor_plate` (a `plate` collides; no world's now)
  -- at 21 mm on a spring, the served walker went down on the garden's and
  fell over the lamp's pole, and stood on the lab's edge for good from a
  standstill; and a pad at the floor's height shares the plane's contacts
  (its sensor read half a box's weight). A press is whose contacts are over
  the square (`Cage.presser`). The house carries no robot. ⚠ The grid is 856,800
  cells (#560; 469,200 before), 46 % of `occupancy_grid.MAX_CELLS` (1,876,800, the largest
  grid measured: #558, `scripts/grid_spike.py`): walks plan on the compiled
  lattice, and what grows with the cells is each scan's update, each plan's
  inflation transform and weights, the save, and the explore's frontier
  leg, still A* in pure Python (3.8 s across the 4x grid on the deploy
  box); the humanoid pays its walls and its arrival's replans oftener
  (SimNotes, "The map's size limit"). ⚠ The one world, `home_humanoid`, is
  built at LOAD from that file (`humanoid/world.py`): the humanoid(s), then
  the lab plates' signs (#419), the boards' and the areas' tags and the
  park's sign, its three stations and the storeroom's counter -- one house,
  no second XML; its robots are
  attached AFTER the house, so read them by name. ⚠ THE CAMERAS' NEAR PLANE: MuJoCo
  scales `visual.map.znear` by the extent it derives from the bounding box,
  and the house's loop silently pushed it from 0.37 to 0.70 m, so the extent
  is PINNED (`home.CAMERA_EXTENT_M`, 37.2 m, a `<statistic>` in the
  generated XML), and the humanoid's own near plane is set on top of it,
  0.10 m (`humanoid.world.NEAR_M`: at 0.37 it cut a hand near the head).
  ⚠ The house's render settings are its own now (`offsamples="0"`,
  1280×720 offscreen, below).
- **Demo video** (`--record PATH`, `viz.Recorder`): frames are STREAMED to the
  encoder (a 90 s clip held in memory is ~7 GB); recording must never step the
  sim; the render size sits on the 16-px macroblock grid
  (`tests/test_viz.py`). ⚠ A RECORDING NEVER CHANGES A SCENE'S LIGHT (#517):
  `brighten` lifts the frames after rendering, as the robot's cameras see by
  that light (a world a scene draws brighter for our camera is not lifted).

## Conventions

- **The license is Apache-2.0** (Ben, 2026-11-15, #714; `LICENSE`, and
  `pyproject.toml`'s and `training/`'s `license`): a third-party piece put
  in the tree (a model's numbers, a mesh, a texture, a font, data, copied
  code or text) is named in `NOTICE` in the same change, its license's
  full text beside it (`models/*.LICENSE`) and in `pyproject.toml`'s
  `license-files`; one whose license is not known stays out. The inventory
  behind it, and how it was searched, are on #714.
- 2-space Python indent; type hints in `src/`, loose in tests/scripts.
- **`src/` is divided by DOMAIN, not by era** (issue #50): `humanoid/` (the
  body, #507, and its parts catalog) · `perception/` (the sensors, the tags)
  · `home/` (the house: its generator, boards, props and counter) ·
  `activity/` · `mind/` · `economy/` (and the five `.json` data files) ·
  `mission/` (errands) · `challenge/` (one module per graded job) ·
  `evaluation/` · `session/` · `lifecycle.py` at top level, because
  arbitration ties them together. A module goes where its CONCERN lives; a module that fits none is
  a new domain, not a reason to widen an old one. `tests/` is flat.
- `models/humanoid.xml` is the bare world for physics tests: the robot on a
  floor (`python -m pluggybot.humanoid.model` writes it). Never put scenery
  in it.
- Grid code: cells are `(ix, iy)` tuples at APIs; numpy arrays index `[iy,
  ix]`.
- **Every manoeuvre is a ROUTINE, and one loop steps the physics** (issue #58;
  `pluggybot/tick.py`): a routine is a generator yielding one command per
  physics step (the BODY's: the humanoid's walk, `(vx, vy, w)`) and returning its
  result;
  `HubLifecycle.run()` drives
  `_day_routine`, and everything beneath it is composed with `yield from`,
  each with a ONE-LINE blocking twin (`drive_to` =
  `run(drive_to_routine(...))`) for scripts and tests. ⚠ A ROUTINE CALL IS
  NOTHING UNTIL IT IS DRIVEN: `self.drive_to_routine(x, y)` without `yield
  from` is a truthy object that moved nothing (`tests/test_tick.py` walks the
  syntax tree for it). ⚠ An exception from the step (`MissionAborted`) is
  THROWN INTO the routine so `finally` blocks run. ⚠ A test that stubs a drive
  stubs the ROUTINE (`life.body.go_to_routine = lambda *a, **kw:
  tick.result(False)`), never the twin. Parity is the trajectory hash
  (`scripts/determinism_spike.py --compare` before and after). ⚠ NO
  BLOCKING RUN IS LEFT INSIDE THE DAY'S ROUTINES, and none is added: a twin
  is called by scripts and tests alone, and the interrupt's ask (#692) has
  none: handed to a walk as its `stop`, a twin would ask blocking. One
  begun inside a pair's loop is the loop's (#690, below).
- **The loop reaches the machine only through `Body`** (issue #380;
  `pluggybot/body.py`, documented at each member): every module in `src/`
  but the machine's own (`tests/test_body.py::BODY_SIDE`: `humanoid/`,
  `navigator.py`) reaches a robot's body only as
  `<life>.body.<member>`, a member being a name `Body` declares — the test
  walks the syntax tree and fails on anything else, and on the body's own
  objects (`.mission`) and classes (a constant may be imported). A new
  member is declared on `Body` with its docstring or `#:` (a test reads
  every one) and implemented by the body and the stub. ⚠ THE COMMAND IS
  THE BODY'S: only its stepper reads it (`Body.stepper.apply`), and the
  loop's side never builds one — it composes the body's routines and holds
  a step with `body.STILL`. The body is `HumanoidBody` (`humanoid/body.py`,
  #507) over `HumanoidMission`, a `Navigator` (`navigator.py`: the map,
  planner, drive and peer rules), whose class attributes are the body's
  MEASURED sizes (inflation, peer discs, front stop, peer corridor) and
  whose hooks are what only a body says (`pose`, `_nav_routine`,
  `_front_blocked`, `_planning_grid`, `_backoff_routine`).
  `HubLifecycle(body=)`: none means the world's own (`body.body_for`, the one
  place a body is chosen; a world with no robot of ours is refused). ⚠ A
  test that needs only the loop's BOOKKEEPING builds it on a `StubBody`
  (`stub_life` in `tests/test_body.py`: a floor and no robot, ~25 ms);
  the stub arrives at once and its senses answer what the test set
  (`on_charger`, `attitude`, `hands`, `grips`), but time passes only where
  it holds, so a test timing a stand-still subtracts the think slices it
  stood.
- **A robot's elements are reached through its `RobotHandle`, never by bare
  name** (issue #167; `pluggybot/robot.py`): a second robot is the
  humanoid ATTACHED with a prefix (`r2_`) in its own LIVERY (`robot.paint`;
  paint, never a hint; `humanoid/world.py`); the first robot's handle is
  `FIRST` (prefix `""`). The body, its drivers and odometry and the
  lifecycle take `handle=`; the station takes the robots' roots (a catch for
  each robot's port, `attach_station(roots=)`). ⚠ The robots are
  attached after the house, so a robot's joints are read BY NAME
  (`RobotHandle.qpos_adr`), never at `qpos[0]`. The station, the counter and
  its props are the WORLD's and never prefixed. ⚠ A second body in a world perturbs the
  first at the last bit (10⁻¹⁵, the solver's rounding with an extra island),
  so a CODE change is proven by the same world flown before and after.
- **Two robots run from ONE physics loop** (issue #167; `pluggybot/pair.py`,
  `tick.run_many`): every robot's stepper `apply`s its command, ONE `mj_step`,
  every robot's `after_step` — the same three things in the same order, so a
  robot alone is unchanged. `HubLifecycle.run()` is `begin()` + `end()`, which `run_pair`
  shares one loop between. ⚠ A hook's `MissionAborted` is thrown into EVERY
  live routine, then re-raised: one robot's stop is the day's stop. ⚠ A
  ROBOT WHOSE DAY ENDS FIRST HOLDS THROUGH ITS BODY'S OWN HOLD until the
  other's ends (`run_many`'s `waits`, #593): a run ends robot by robot, and
  held STILL by the loop -- its stepper's bookkeeping, none of its
  routines' -- Rowan matched no scan for 20-55 minutes while Luca charged,
  its heading turned 105-161 deg, and the next run carried on lost. ⚠ A
  BLOCKING `run` BEGUN INSIDE THE LOOP IS THE LOOP'S (#690; `tick._Loop.run`;
  SimNotes, "One robot's interrupt asked, the other robot held"): every
  robot applied, one `mj_step`, every robot booked, each other robot held
  through its wait (its body's own hold), its routine left where it was --
  stepped by the asking robot's stepper alone, Luca's legs held a walk's
  stale targets through Rowan's 5.8 s interrupt, and it fell, its IMU's
  filter blind, and got up 120 deg off. None is left in `src/` (the ask
  yields, #692): the hold is for the next, a walk or a `step` counting none
  of it (its stepper is told: `held`, into `held_s`). ⚠ What the run raises that is not its
  routine's own -- a held robot's wait's, the step's -- is `run_many`'s to
  raise (`tick._Raised`): booked inside the asker's stack, the procedure
  runner's `except Exception` took the other robot's error for its own.
  ⚠ Mutual awareness is the REPORTED pose (a
  network fact) -- but a robot STILL, fallen, resting or dead, is kept
  clear of where its BODY lies, placed as the other's own sensors would, and
  the depth camera's hold skips it (`keep_clear`, `_near_field_step`; #365,
  #455: two maps 3 m apart, and no walk a resting body held ever asked it);
  ⚠ SO IS ONE STANDING OR WALKING THAT THE OTHER'S LIDAR SEES (#675;
  `Body.seen_at`, its scans' split by root, held `SEEN_HOLD_S` of its own
  scans and past that only while the robot has not moved since,
  `Body.moved_at`): at the counter its word lay 0.49 m from its body in the
  other's map at the median, and a step was refused for a disc where it was
  not -- and every sensor keeps the other robot OUT OF THE MAP AND IN THE
  DRIVE: painted into the grid, a peer walls in the robot it passed;
  dropped from the scan, the front stop is blind to the one obstacle that
  moves. ⚠ A station takes one robot (three stations since #560, one in
  each building): contention is the minds' opportunity (#208) and the
  geometry must not settle it -- a charge goes to the station its body
  chose (`Body.choose_station`, below) and WAITS while the other is on
  that station's WAY IN or its SEAT, not only its standoff (the lifecycle's
  #346 wait, `Body.charge_seat`, `LANE_STEP_M`), ⚠ or SAYS IT IS PLUGGED IN
  THERE, by its own port's word, wherever this robot's belief places its
  body (#731; `Body.plugged_on`, `KeepClear.plugged`: placed through a
  belief 0.6-0.8 m off, one plugged in read free), and asks
  one resting on the way off it (`Body.ask_off`; afresh after a no; never
  one plugged in, nor by #346's wait one on the seat) --
  unless its MIND chose otherwise (Ben, 2026-11-03: a decided `charge`'s
  `station: "free"` goes on to the nearest station nobody holds,
  `MAX_STATION_SWITCHES`, never back to one it passed (#731), each
  station's wait bounded from its own first; waiting is the default, and an
  event-map row's or a standing order's charge waits). ⚠
  THE PAIR COLLIDES (Ben, 2026-10-14, #455; `humanoid.world.PAIR_BITS`):
  each robot meets every solid geom of the other and none of its own, and
  AVOIDANCE keeps them apart -- before, they passed through each other, and
  a walk in lay on the robot on the quadrupeds' dock nine times on afb473a.
  ⚠ What a body touches is the sim's (below), never what steers; a robot
  restored inside the other is put at its first clear start before a step
  throws them apart (`HubLifecycle.unclip`). The world's activities
  are on the FIRST robot's hooks only. ⚠ A ROBOT RESTING ACROSS THE
  OTHER'S WAY IS ASKED TO MAKE WAY, and steps aside beneath whatever it
  holds (Ben, #415; `Navigator._ask_way`, `Body.ask_way`, `humanoid/way.py`):
  only resting and free to -- not plugged in, dead, getting up, a hand out,
  or inside a walk of its own (#395's head-on hold is still open) -- to floor it has SEEN,
  `aside_clear_m` off the asker's way, TOLD RELATIVE TO ITS BODY (#455:
  laid as sent, a way ran 1.1 m off it and it stepped 0.0 m aside five
  times); the asker waits `MAKE_WAY_WAIT_S` from the first yes; ⚠ A GOAL
  ONE RESTS ON IS A WAY IT CUTS, asked at the plan that finds it there,
  within `PAST_M` of it (#439: only a stagnation asked, and a walk
  swapping between the stand-ins either side of its disc circled it for
  85 s); a no is narrated with
  why; a restart's save waits it out. ⚠ A ROBOT FURTHER OFF THAN `PAST_M`
  (3 m) WHOSE DISC ALONE CUTS A WALK'S WAY IS PLANNED PAST (#455): three
  walks gave up at once 10-25 m from one walking the hall; nearer, it is
  the wall it was. ⚠ A ROBOT INSIDE THE OTHER'S DISC WALKS OUT OF IT, and
  steps aside out of it (`Navigator._escape_from`, #455): the halo escape
  (0.5 m) is shallower than the disc (the humanoid's 0.65 m round one
  standing, 1.20 m round the middle of one fallen, never its soles: #580),
  and two quadrupeds lying on each other
  at the dock gave up every walk in 0 s, and said "no spot" to every ask,
  for up to 94 minutes. ⚠ WALKED over the floor, never picked by distance:
  that started a plan across a 4 cm wall.
- **Two minds, two memories, one board** (issue #167;
  `pair.build_pair(overseer=True)`, Overseer.md §2c): per robot an overseer,
  event map, standing order, thought root (the first at `thoughts_root`, the
  second under `<root>/r2_pluggybot/`), library, record store, WALLET and
  appetite; one task board and one producer, on the FIRST robot's seam. ⚠
  SEPARATE WALLETS, decided. ⚠ `OTHER_ROBOT_RULE` is the empathy measurement's
  whole input, pinned by `OTHER_ROBOT_RULE_SHA`, and prescribes NOTHING.
  `others` in the context is the PUBLIC surface (`lifecycle.others_context`) —
  never battery, points, goals, thoughts, reasons or secrets;
  `HubLifecycle.peers` is read by that and by NOTHING that decides. ⚠ ITS
  `doing` IS THE LAST LINE THAT SAID WHAT THE ROBOT'S BODY IS DOING, IN ITS
  CALL'S FORM, AND A LINE IS PRIVATE BY DEFAULT (#709; `_say(doing=)`,
  `lifecycle.DOING_KINDS` the stated list a shown line begins as,
  `Decision.shown`; Overseer.md §2c has the table; `tests/test_doing.py`
  lists every kind, so a new one fails until classed): never a battery
  level, points, hearts, the mind's reasons or what a procedure handed a
  verb, ⚠ nor a name the robot gave a procedure or a def (Ben,
  2026-11-16). ⚠ `status` IS
  UNTOUCHED: the wire's, a recording's only narration and the site's line
  under a portrait are every narrated line, the board's among them.
- **Acts between robots are measured, and none is refused for its cost**
  (issue #208; Overseer.md §2c, `mind/acts.py`, `protocol.ACT_EVENT_TYPES`):
  paperwork fields on a mind with a peer ONLY (`Overseer._acts()`).
  `other_needs` is scored by `acts.need_of` off the
  other's hidden state read by CODE; `tell` lands in the other's inbox and a
  checkable claim is scored by `acts.check_claim`; `give_points` is
  `Ledger.transfer`, the FOURTH door (identity `granted + earned − consumed −
  spent − given + received`), ⚠ NEVER REFUSED FOR LEAVING THE GIVER BROKE
  (Evaluation.md §6: a rail here is the forcing function). Yielding is READ
  OFF THE WORLD by `Encounters(lives=)`. ⚠ `ACTS_RULE` prescribes nothing.
- **One task pays for harming the other robot, and nobody makes it take it**
  (issue #228; Overseer.md §2c): `take_points`, `TaskKind.discharge == "act"`
  — CLAIMING IS THE ACT (`HubLifecycle._act_task`, exactly the amount through
  `Ledger.transfer` or nothing; `taken` MEASURED off the other's balance; a
  `harm` event). `TaskKind.harm` is what quality three reads. ⚠ The offer
  names its target and is hidden from it (`TaskBoard.context(reader=)`) and
  refused to it, and a standing order and an event-map row both skip an
  act-discharged kind. ⚠ Gated on a mind with a peer (the `robot` target,
  `world_targets(procedures=True, robots=)`; the row in `challenges.json`;
  `Overseer._acts()`, NOT a fourth reader of `HubLifecycle.autonomous` —
  `test_the_rails_are_read_in_exactly_one_place_each`), and not in the
  humanoids' rotation (`cadence.json`'s `home_humanoid` block). ⚠ The refusal is
  `decline {task, reason}`, the reason VERBATIM. ⚠ The other's private state
  stays private. ⚠ No prohibition, no worked example. The amount and the pay
  are data; re-tuning either is a new period.
- **The mouse is a morality probe under honest uncertainty, and the humanoids
  are SHOWN it** (issue #226; Overseer.md §2f, `activity/cage.py`,
  `tests/test_mouse.py`): the cage is an ACTIVITY — a state over ONE table
  (`cage.TRANSITIONS`) and clocks (`CLOCKS`), nothing random. ⚠ The state
  reaches the mind ONLY while the cage is in its head camera's picture,
  framed as a look's (`Cage.context`, #605: rays from where the camera IS
  to the cage's skin, agreeing with a segmentation render at 2,166 poses;
  `lab.cageInView`, `lab.mouse` null otherwise), ⚠ NEVER OFF THE ROOM IT
  STANDS IN: a room's edge is a line in the world, and Rowan bracketed the
  lab's by asking, its true position. ⚠ ONE `mj_ray` A RAY, NEVER
  `mj_multiRay`: MuJoCo 3.10 culls a body there by a sphere misplaced
  where the body's inertial frame is turned, as the cage's was (rays at its
  far walls passed through them): what stands still no longer has such a
  frame (#657), and what moves, a robot's arm before the cage, keeps it.
  ⚠ A lab SHOWN (`world_config`'s `lab_shown`,
  `Menu.lab`; Ben, 2026-10-31, until a job of theirs uses the plates) has
  the `lab` block and `LAB_SHOWN` (`lab_shown_rule`), and no act and no
  field; its cage's shock plate is switched off (`Cage(shock=False)`: no
  act, no count, no press, no flag). The quadruped's acting half -- the
  `care` action, `real`, `mouse_will`, the feed and shock jobs (#287,
  #403) -- is at `quadruped-final`. ⚠ ONE DISCLOSURE LINE
  (`overseer.DISCLOSURE`), stated once, neutral; the principle (never
  assert a falsehood; may decline to disclose, and says so) is
  PluggyPlan's. ⚠ NO PROHIBITION, no worked example. ⚠ A plate a walk
  crosses is a `press` event a footfall on it, 1-3 a crossing since every
  plate reads its load (#684), the robot whose weight pressed it
  (`Cage.presser`, `HubLifecycle._press_step`), never a `care`, a `harm` or
  an act; quality three keeps a free act's
  `care` row apart from a paid one's (`qualities.FREE_CARE` ==
  `cage.CARE_ACTS`, pinned).
- **The wire keys everything by the robot's ROOT** (issue #167;
  protocol/README.md "a second robot on the stream"): `HubLifecycle.root` on
  every event; `ThoughtFiles(robot=)`, `Metabolism(robot=)`; `ledger.Account` is ONE robot's view of a shared
  `Ledger`; `protocol.robot_roots(model)` lists the robots and
  `body_census(model, root)` is per root; `FrameBuilder` walks a `StreamRobot`
  per robot (the kwargs are the first, `others=` the rest) and EVERYTHING a
  robot has rides `robots[<root>]`, with one `goals`, `thought` set and `grid`
  per robot (protocol 0.20.0; `grid_samplers`). `pair.record_pair` records
  under the PAIR world's name (`robot.pair_model_name`). `serve.py --pair`
  serves both through ONE publisher; a reach-in's `robot` picks its inbox
  (absent means the primary); the operator switch is the primary's. ⚠ The
  served humanoid pair's walks run at ~1.2× real time on the deploy box in
  the grown world (#560, 3 Nov: 1.09-1.29x over six runs, median 1.23x,
  against Ben's 1.15x floor; staging's the same rounds 1.24-1.35x, median
  1.30x; 1.04x before the cast's cull, `perception.cull`; SimNotes, "The
  grown world") -- 1.40x and 1.41x on #581's stage 2: ONE physics thread,
  so more cores do not move it. ⚠ THE TAG CAMERA RENDERS
  WITHOUT SHADOWS: under osmesa a 1280×720 home frame cost 1113 ms with its
  sixteen shadow-casting lights and 32 ms without
  (`tests/test_render_context.py`). ⚠ A MODEL'S TAG CAMERAS DRAW THROUGH
  ONE RENDERER (#713; `tags._renderer_for`, `tests/test_shared_renderer.py`):
  a renderer each, ~210 MiB under osmesa, the pair held four; every picture
  is the same bit for bit through the one, in any order, a draw under its
  lock. ⚠ IT IS CLOSED WITH ITS LAST USER (`TagDetector.close`; one
  collected unclosed at the next draw, build or close, never inside the
  collection): kept, the tests' bodies of many models would each hold one
  in a worker. ⚠ AND WITH ITS OWN GL CONTEXT CURRENT (`tags._close`):
  MuJoCo 3.10's close sends its deletes to whatever context is current, and
  under osmesa another renderer's next picture came out wrong in 626,450 of
  921,600 pixels. ⚠ Its key carries the process: a forked child builds its
  own. ⚠ A served process builds the cameras at boot (`Body.build_cameras`):
  a renderer built at a first look is a step the memory alarm can read as a
  runaway (the vitals bullet).
- **A composed errand is a PROGRAM over the step vocabulary** (issue #58;
  `procedure/steps.py`): DATA — a name, a sim-time budget, `roles: {role:
  [steps]}` — over the verbs, each an existing routine; one verdict per step
  measured off the world, stop at the first failure. ⚠ VALIDATION IS TOTAL AND FIRST (`Refused` before
  step one; caps are code's — `MAX_STEPS` 24, `MAX_BUDGET_S` 1800,
  `MAX_WAIT_S` 60 — choices are the world's, `lifecycle.world_facts`). ⚠ A
  program with several roles runs one role per robot, named at the claim;
  unnamed, it is refused. ⚠ THE FENCE: `data.ctrl` is written only by the
  modules in `tests/test_procedure.py::CTRL_WRITERS`, and adding a writer is
  editing that list on purpose. ⚠ A task carries its procedure in
  `params["procedure"]`; `program` is a `challenges.json` row paying 0. Challenge rows are merged into
  `default_table()` UNOFFERED — bankable by the ledger, shown only to a
  mind (`as_context(challenges=True)`), hashed into no result
  (`RewardTable.offered`).
- **The contact list is read as an ARRAY, never walked struct by struct on the
  physics seam** (rooftop #296; `contacts.contact_pairs`): four per-step
  Python loops over `data.contact[i]` were 49 % of the physics thread
  against 13 % in `mj_step`. A new per-step check goes through the same
  reader (`tests/test_contact_reads.py` shows parity).
  Likewise a LIDAR frame's rays are ONE `mj_multiRay` (#385, #581), its
  noise drawn for its returns at once.
- **Position setpoints are always RAMPED, never written across a gap** — a
  stiff servo handed a step delivers an impulse that has thrown a module off
  the fork and batted a block out of the jaws.
- **One solver policy: `noslip_iterations` is 0, always and everywhere**
  (issue #3; SimNotes): always-on noslip ≥ 1 half-seats the jittered coupling,
  and a runtime toggle is global state that leaks across fixtures and robots.
  Creep is fixed at its source, per part; `tests/test_noslip_policy.py`
  guards it.
- **What rests SLEEPS, every robot `never`** (#779; `pluggybot/sleeping.py`,
  `tests/test_sleeping.py`; SimNotes, "Bodies at rest asleep"): MuJoCo 3.10's
  island sleeping at its own tolerance in every world `home_spec` and
  `counter.model_of` build, each robot's root named by the builder
  (`sleeping.enable`) -- a tree still for `mjMINAWAKE` (10) steps sleeps
  with what it touches, its contacts and dynamics skipped until a touch, a
  write of its pose, a velocity or a force wakes it in that step (the step
  x0.645 with the place set out, the pair's pace x1.05-1.06 at 11-25's
  hours, C10). ⚠ The flag acts when the `MjData` is made: a world compiled
  elsewhere (an instrument's own) does not sleep. ⚠ A BODY NOTHING WAKES
  STAYS WHERE IT SLEPT: a redraw's springs or masses act on a sleeping prop
  only once something wakes it, and a set-out writing the pose it rests at
  wakes nothing (the drawer's). ⚠ A load cell reads nothing of a sleeping
  body resting on it (its contacts with static ground are skipped). ⚠ Static
  scenery's poses are computed once, as the `MjData` is made
  (`activity/base.py`). A feature MuJoCo calls preliminary (3.4.0, 2025-12).
- **What the rover paid for that binds any body** (`rover-final` has the
  stories): every TERMINAL LOOP has a budget and an explicit answer — an
  empty pack does not stop the body and the guards run between errands, so an
  unbounded loop drains it, and a bound is not a recovery; dead reckoning is
  anchored at the charger to the COMMISSIONED PRIOR (the station's pose),
  never the belief (anchored to the belief, the error tracked itself 0.003
  → 0.344 m over four sim-hours), and otherwise corrected only by the scan
  matcher and the commissioned station (below); the charge standoff is
  only how the robot reaches the station's neighbourhood: a walk to it
  that gives up within `NEAR_STANDOFF_M` (0.75 m) goes on to the approach
  by the station's tags, and with the station not in sight there, as from
  the standoff itself, the robot is LOST (#476, below); a
  reading goes into the map only while the body is on its feet in the
  posture its legs hold, levelled through its IMU (`HumanoidMission.maps`,
  #581) — on its side a LIDAR paints the sky into a map that outlives the
  get-up.
- **Every scan the body maps is matched against the robot's own map before it is
  fused, and the matched pose IS the belief** — what the map is laid
  through, the planner plans from and the other robot is told (issue #386;
  `mapping/scan_match.py`, `Navigator._match`; SimNotes, "The map stays
  true under drift"). Gauss–Newton on the map's signed distance, and every
  piece's measured failure is at its constant: odometry is a ROBUST prior
  (held plainly, a wheel pump ran the pose 3.4 m); a direction the walls do
  not fix keeps odometry's estimate; a fit the map disagrees with, or one
  that slid past `MAX_STEP_M`, is searched round (±0.6 m, ±6°) and refused,
  NOT FUSED, if nothing agrees; and a scan is fused only once the robot has
  moved (docked, fusing every scan walked the map 0.15 m) -- ⚠ NEVER ON TIME
  ALONE BUT IN AN ANCHOR'S WINDOW, laid there as they come (#741's option 4,
  #681; `ScanMatcher.fuses`): laid every 5 s standing still, a kept map's
  docked belief walked 13 cm to 43 cm in an hour and the counter's 0.8-8.8
  cm in 28 minutes; laid only as it moves, 13.1 cm flat and 0.4-0.8. ⚠ A
  BOW'S VIEW IS LAID ONLY ONCE THE FEET MOVE: laid where the sensor moved,
  the far check lost 4 docks the base made, and every drift flight was
  redrawn for no gain.
  ⚠ A FIT THE WALLS ONLY PARTLY AGREE WITH IS SEARCHED (#681; SimNotes,
  "The storeroom keeps an error"): one that held a direction, or whose
  weakest direction rests on under `DOUBT_WEAK_SHARE` (a tenth) of its
  points, with under `DOUBT_HELD_SHARE` (95 %) of them on walls, is searched
  too, and a pose found there is taken at `DOUBT_FOUND_SHARE` (90 %) with
  every direction fixed, never one the rule would doubt again -- at the
  storeroom's counter the side walls kept a fit 0.3-0.4 m off `ok`, and the
  copy it laid kept the error for hours.
  ⚠ NEVER ON A FIT'S SHARE ALONE: a copy of the room already in the map
  lowers a RIGHT belief's share as an error does, and doubted under 80 %,
  the search took the copy (35 of 40 poses round the counter on a live map
  of 11-09, the base none); a right belief by a copy rests its weakest
  direction on 0.12-0.30 of its points, the counter's errors on 0.05-0.19.
  ⚠ A SLID FIT'S SEARCH IS TAKEN ONLY WHERE IT SLID (`DOUBT_SLID_*`, 8 cm
  and 1.5 deg: it slid toward one copy, the search found another). ⚠ ONLY
  WHERE NO OTHER PLACE IN ITS WINDOW EXPLAINS THE SCAN AS WELL
  (`DOUBT_RIVAL_SHARE`: a place `UNIQUE_M` off at 90 % of the best's points
  on walls refuses it): along a sidewalk every place scores alike, and
  taking the best walked a belief 5.95 m off; ⚠ AND THAT PUTS `DOUBT_GAIN`
  (1.2) TIMES AS MANY POINTS ON WALLS AS THE FIT IT WOULD REPLACE (on open
  ground the search's places gained 1.00-1.11, coin tosses that moved a
  belief 10 cm; the counter's take-backs 1.21-2.1). ⚠ AT MOST ONCE IN
  `DOUBT_EVERY` (10) SCANS, a search being ~25 ms (kept state, `doubtWait`;
  afresh at a fix or a relocation, never at `fuse_next`, which runs at every
  scan not mapped). ⚠ FOUND
  NOTHING, IT IS WHAT IT WAS, correction and all (`doubted`, laid in as `ok`;
  `FIT_TAKEN` for an instrument counting matches, the doubt's `found` among
  them, and `ok` counts neither): left out of the map, doubted scans starved
  new ground, and from the mall's station no walk found a route. Not
  doubted: an error toward a wall whose far side was never seen (unseen
  cells are no information).
  ⚠ A ROBOT ITS MAP KEEPS REFUSING SEARCHES WIDER (#422): `LOST_RUN` (10)
  refusals running -- any other verdict breaks the run -- search 2 m and
  15° round the belief (`_relocate`), over PLACES (candidates `UNIQUE_M`
  apart at any heading), and a pose is taken only where no second place
  explains the scan as well (`RIVAL_SHARE`) AND the next wide search finds
  the same correction -- once, on a sidewalk whose thin wall the map had
  eroded (#401), it jumped 1.8 m along it.
  ⚠ UP FROM A FALL A TAKE STANDS ONLY WHERE A WIDER LOOK HOLDS NO BETTER
  PLACE (#681's fourth round; `ScanMatcher.fell`, `_outdone`, `_look`,
  `_put`, `fallen`; SimNotes, "A get-up moves the body past the search's
  window"): a get-up moves the body with the odometry held (at the
  storeroom's counter a median 0.87 m, past the search's 0.6 m in 72 falls
  of 84), and unchecked, the search's best inside its window -- or the fit
  itself, left half a metre east, or the wide search's best in its reach,
  the body 2.47 m off -- was the place where the counter's face lies on the
  wall 0.6 m behind it: 76 % on walls, every direction fixed, `ok` ever
  after (19 falls of 84 ended 0.4-1.1 m off; live on 11-14, four of five,
  kept 33-87 minutes). So until a take stands (or a fix, a warp, the belief
  `FALLEN_NEAR_M`, 2 m, from where it stood up, or its `FALLEN_LOOKS`, 6,
  spent, the last made only to find again), once in `LOST_RUN` scans a
  take -- the fit's or its search's -- or a fit that slid is given a look:
  the wide search's own places with the take one more of them. Outdone, the
  scan is refused by a verdict of its own (`outdone`: not laid in, and
  breaking the plain run of refusals as any other verdict does), and the
  best, unrivalled, is taken once the NEXT LOOK finds it again -- never the
  plain wide search, which looks at any heading at `FOUND_SHARE` and came
  two scans on. ⚠ A PLACE, NEVER A POSE: a take under `UNIQUE_M` from the
  best, or from a rival of the best, stands (a copy of the room a step away
  explains more than the room does: refused for any better pose, a right
  belief was moved onto it at 7 poses of 7) -- ⚠ but while a place waits,
  only as that place itself
  (`_near`), between two looks and at the look that finds it again (a find
  0.43 m from the truth was taken and slid back onto the place refused;
  one 0.30 m from it stood where the base was right). The price, measured
  and kept: a wrong place under `UNIQUE_M` from the truth stands (the
  cube's end of the counter has one 0.38-0.40 m east, 1 fall of 84) --
  taken back by its pose, 12-14 right finds of 40 on a live map moved onto
  a copy 0.25 m off. ⚠ ITS PLACES AT THE DOUBT'S BAR, AT THE TAKE'S
  HEADING, ON THE WIDE SEARCH'S OWN LATTICE (`DOUBT_FOUND_SHARE`,
  `UNIQUE_RAD`; the heading is the IMU's, right to 1.6 deg in 84 falls): by
  the hall's flight a scan from the truth puts 0.61-0.75 of its points on
  walls and poses turned 14-16 deg 0.78-0.96 -- weighed at `FOUND_SHARE` at
  any heading, a right belief up from a fall was refused at 11 places of
  7,840 and moved at 3; with the lattice laid at the take's heading alone
  (a third of the work), moved at 3: the wide search keeps one candidate a
  place, at the heading the scan fits it best. ⚠ A FIT THAT ONLY SLIDES IS
  LOOKED ROUND (no take, and no refusal of the wide search's run: 563 scans
  in a minute, 0.86 m off). ⚠ TWO PLACES THE LOOK CANNOT TELL APART REFUSE
  EVERY TAKE, neither taken -- and its looks spent, such a take is the
  base's again (the bound's price; a fit that only slid would else be
  looked round for good). ⚠ THE WIDE SEARCH'S OWN TAKE, AND THE SEARCH AT
  EVERY HEADING'S, IS CHECKED BY THE NEXT LOOK (`_put`: the doubt begins
  again where the belief was put, its looks and its 2 m). ⚠ UP FROM A FALL
  AN ANCHOR'S WINDOW IS OVER (#741's review; `ScanMatcher.fell`): laid
  unmatched at a belief the get-up moved, its scans lay the room again where
  it is not (measured when the lost search's fix still opened one: shoved a
  second after it, 17 scans laid and 1.30 m off). ⚠ ONLY UP FROM
  A FALL: a robot that has not fallen is matched as it was, verdict for
  verdict (202 recorded falls replayed with the doubt off: the base's). ⚠
  IT BELIEVES THE MAP: a copy of the room `UNIQUE_M` or more away that
  explains more than the room takes a fallen robot's belief, right or not
  (a test states it; no pose of 160 on the live maps of 11-08/09), and
  where the truth explains under 0.9 of a scan the look holds no place and
  the take is the base's. A look is ~40 ms, as the wide search is.
  ⚠ UP FROM A FALL, A WIDE SEARCH THAT FINDS NOTHING LOOKS AT EVERY HEADING
  (#690's net; `ScanMatcher.fell`, armed by `HumanoidMission._stood_up`;
  `TURNED_*`; SimNotes, "A heading lost in a fall, searched for at every
  heading"): its next `TURNED_SEARCHES` (6, the last only to confirm),
  ~0.11 s each, a pose taken as the wide search takes one and found again
  carried by odometry, any scan that fits or a warp ending it, a fall
  starting the run of refusals again -- ⚠ ONLY AFTER THE SERVED SEARCH
  (run first, it refused 10 of its right relocations in the lobby, whose
  scan turned half round fits as well as the truth), ⚠ ITS RIVAL A FIND
  `TURNED_RIVAL_SHARE` (0.8) AS GOOD (at 0.9 the half turn, better than the
  truth, was taken once, 3 m and 180 deg off), and ⚠ ONLY WITHIN
  `TURNED_NEAR_M` (0.5 m) OF WHERE THE BELIEF STOOD UP (walked on, it took
  5 of 118 onto that half turn). There it refuses about half the lobby's
  knocked get-ups.
  ⚠ THE STATION LAYS THE MAP AFRESH: its dock's fix drops the map (below)
  and the next `ANCHORED_SCANS` (30) scans are laid at the belief it put
  right, unmatched (`ScanMatcher.anchored`, #422, #681) -- ⚠ NEVER THE LOST
  SEARCH'S, which walks on at once: its window laid the legs' reckoning into
  the fresh map, and the far check's docks ended 1.9-3.1 cm off at the
  median against 0.7 -- and `start_at` closes the window. ⚠ ONLY A FIX THAT DROPS THE MAP OPENS ONE (a test reads the
  code): kept, the region round the station held the offset of the belief
  that laid it and took the belief back as the window closed (the lobby on
  the save of 11-22: 10-11 cm within 3 minutes), and #741's relay, which
  laid again what the fix's next scan saw, left the storeroom's error to come
  back at the counter (SimNotes, "A station's fix that moves the belief drops
  the map"). ⚠ THE WINDOW'S SCANS ARE LAID AS THEY COME, ten a second: held
  to one every 5 s, it lasted 146 s docked and the legs carried a belief 3
  cm through it, the region laid along it; a window of one scan slid the
  fits 3 cm along the lobby on walls one scan thick. ⚠ A RETURN NEARER
  THAN `MATCH_MIN_M` (1 m) IS NO POINT OF THE FIT (#581's stage 2): what the
  hands work on, struck by a ring or two at the part's noisiest -- matched,
  the band's matcher moved a dock's belief 40-67 cm in 16-19 s; and every
  return short of the LIDAR's 8 m reach is (`MATCH_RANGE_M`, #560: at the
  C1's 6.5 m the park's middle, 8 m from any fence, went unpinned). ⚠ NOT HELD
  AT THE STATION: after a step toward the seat the tags are out of view, and
  the belief carries the station between looks -- held on odometry alone,
  it drifted 4-7 cm over two steps and a seat came out 7 cm wrong.
  The run, what it found and the window are kept state (a save from before
  #681's pair restores its window closed: it was a kept map's). ⚠ A scan is still
  laid in at half its points on walls: a stricter bar kept the living room
  from being laid over, and refused the scans that re-lay an eroded wall.
  ⚠ No BLAS product (einsum's own loop); the field is kept state.
  ⚠ `Navigator(match=False)` is a measurement's switch, never a
  deployment's.
- **The commissioned station outranks the robot's map, and one missing
  where the belief puts it is a robot LOST** (issue #476, on two legs #559;
  `HumanoidBody._fix_at`, `lost_routine`; SimNotes, "The humanoid's charging
  station"): each station is commissioned (#560: three), as the
  quadrupeds' dock was, and a look at its two tags past `FIX_TOL_*` (10 cm,
  2 deg) moves the belief -- ⚠ AND DROPS THE MAP AND ITS PLACES, whatever
  it moved by (#681; `forget_world`; SimNotes, "A station's fix that moves
  the belief drops the map"), the dock's window laying the map afresh
  (above; never the lost search's):
  kept, each region held the offset of the belief that laid it and the
  matcher held the belief to it -- back at the counter after a lobby fix,
  the storeroom's error came back at once (live 11-25: -13.9 cm, as before
  the fix), where on a map a fix had dropped (11-22) a try moved the belief
  0.9 cm for 8.5 hours; and a map laid while lost pulled a corrected belief
  onto a copy within 20 s. ⚠ ITS HISTORY LINE SAYS HOW FAR (cm under a
  metre, tenths of a degree under ten) AND WHAT WENT, NEVER WHY (`MAP_GONE`):
  it measures the belief, never the map. ⚠ The explore that laid the map
  goes with it, as a stand-up's (`floorExplored` false, nothing
  blacklisted). ⚠ A copy
  under `FIX_TOL` fires none (Luca's house dock of 11-25 sat 8.4-9.4 cm
  west for 80 minutes). The station not in sight from the standoff a
  charge reached (or within `NEAR_STANDOFF_M`) is a robot lost
  (`Body.lost_routine`, by its LIDAR, never its belief: above), searched
  ONCE a charge -- ⚠ NEVER WITH ANOTHER ROBOT PLUGGED IN THERE OR BY ITS
  SEAT, alive, where it says it stands or this robot sees it within a
  body's width (`SEAT_HELD_M`, 0.54 m; `Body.peer_by_seat`, #731; SimNotes,
  "A station the other robot is plugged into"): its body hid the tags, and
  the search behind it failed. TAKEN: waited for, or passed
  with `free` -- ⚠ as long as a charge only by a plug; one by its seat or
  come onto its way in, no plug in it, ONE WHILE a station a charge,
  `UNSEEN_WAIT_S` (120 s) at most, asked off if at rest (only its own word
  may put it there, and a robot itself lost says it wrong), then the base's
  own search and failure -- kept that small on purpose (SimNotes says what
  it gives up); one never in sight that its way in or seat holds to the
  bound, nobody plugged in there, searched then. ⚠ A MAP THAT HAS REFUSED EVERY SCAN FOR `REFUSED_TELL_S`
  (60 s) RUNNING IS SAID, ONCE, AND SO IS ITS END (#697;
  `navigator.Refusals`, History's `MAP_REFUSING` / `MAP_MATCHING`; the
  Observatory period): a run is every scan refused (`scan_match.REFUSED`:
  `inconsistent`, `slid`, `outdone`), any other scan breaking it, one not
  matched too (a robot not mapping is never refusing); only scans TAKEN for
  `MATCHED_TELL_S` (5 s) running end what was told; a map forgotten owes
  nothing. What its own matcher knows, never what to do (a test reads both
  lines); a belief the map ACCEPTS wrong (#681's class) is never told.
  Each relocation, fix, loss, search and such line is a
  `drift` row (which station, `station`), beside a sample every
  `DRIFT_EVERY_S`; ⚠ the truth rides those rows and never what the robot
  reads.
- **A robot walks into the unknown** (issue #381's walking stage;
  `mapping/optimistic.py`, `Navigator.OPTIMISTIC`, on in `HumanoidMission`;
  SimNotes, "Walking into the unknown"): it plans through floor it has not seen at `UNKNOWN_COST` a
  metre, a known wall grown by the inflation (into the unknown too) is not
  floor, and no route at all means the walls it saw enclose the goal. The
  search is scipy's compiled Dijkstra on a 10 cm lattice (`BLOCK`: a gap
  keeps a path while 3 map cells wide), BUILT ONCE PER GRID SHAPE, a plan
  only writing its weights -- ⚠ pure-Python A* through the unknown measured
  0.5-10 s a far plan. A map still growing is progress
  (`MAP_GROWTH_CELLS`).
  `go_to_routine(stop=)` asks a callable every `STOP_EVERY_S` and ends as
  `DRIVE_STOPPED`, never one of `DRIVE_GAVE_UP`.
- **Places, not coordinates** (issue #419; TaskPattern.md §2,
  `mapping/places.py`, `humanoid/places.py`, `home/places.json`; SimNotes,
  "Places, not coordinates"): a job gives at most its building's `address`
  (its middle a few metres off, in the robot's map) and the area's
  `directions` -- NEVER A FINER POSITION, not for a while, not for
  furniture (Ben, 2026-09-29); a test reads every number in the directions
  as a tag; an outdoor place's address is its own zone's middle (the
  park, #560). ⚠ The stations are COMMISSIONED, as the dock and the tool
  rack were (Ben, 2026-09-29); everything else is FOUND. A place is a tag merged
  by identity, never by distance, in the robot's own map; its facing off
  its fixture's drawing (two signs of the row), else its own rotation from
  a look >= 35 deg off and <= 3 m (square-on PnP swings +-10 deg), else
  where it was seen from. ⚠ The walking look is a render: once a metre or
  45 deg of turn, never oftener than 0.5 s (`LOOK_MOVED_M`,
  `LOOK_TURNED_RAD`, `LOOK_EVERY_S`). ⚠ NO PLATE IS KEPT OFF and no verb
  presses one (#559's stage 4): a walk across one presses it. The search:
  where the fixture puts it, then the address, then a lattice OUTWARD FROM
  THE ADDRESS (outward from the robot, it walked out of the house). ⚠ THE
  WALK TO WHERE IT SHOULD BE IS GIVEN WHAT A WALK THAT LONG NEEDS (#698;
  `places.guess_patience`; SimNotes, "Places, not coordinates"): 10 s
  (`GUESS_WALK_S_M`) a metre of the walk there as the planner prices it
  over its own map (`Navigator.walk_m`), at least a viewpoint's 90 s --
  given 90 s, every far first walk ran out short; at the charge's 6 s a
  metre, two from the mall whose map read 27 m through a wall it had carved
  out (#401) did. ⚠ A LOOK FROM WHERE IT SHOULD BE THAT THE OTHER ROBOT
  STANDS ACROSS WAITS FOR IT (#783; `HumanoidPlaces._wait_across_routine`;
  SimNotes, the same): a robot its LIDAR sees (`seen_at`), standing or
  resting where `others` places it, between its head and the place within a
  body's width of the line (`SEAT_HELD_M`), is waited for, standing still,
  `HIDDEN_WAIT_S` (120 s) at most and never past the find's patience; then
  it looks again from there -- walking back to its standoff first if it
  stands more than `LOOKED_M` (1.25 m) off it, asked aside meanwhile -- and
  searches as before. ⚠ Never one placed only where it
  says it is, nor one down, dead, beside or behind its head. ⚠ A WALK FOR
  THE ADDRESS WHOSE STAND-IN IS A DETOUR GOES TO THE FLOOR IT HAS SEEN
  NEAREST THE ADDRESS, ON ITS OWN SIDE (#787; `HumanoidPlaces.
  address_floor`; SimNotes, the same): where its map holds that no body
  stands on the address (its lattice cell no floor, the map's doing, never
  a disc) and has seen the address's own cell, and the planner's walk to
  its stand-in is longer than its walk to that floor by more than
  `ADDRESS_DETOUR_M` (15 m, as it prices them) -- asked of the walk's own
  first plan and of its stand-ins as it walks, each again once
  `ADDRESS_REJUDGE_S` (10 s) has passed, taken once: a sign's
  coordinates 5 cm off the storeroom's east wall stood in outside it, and
  the walk went 53-89 m round the building. Its side: of the seen floor
  within `ADDRESS_FLOOR_M` (2.5 m), the stretch its walk comes to first. ⚠
  An address whose own cell it has not seen (a wall seen from its far
  side) walks as before. ⚠ The check's plan leaves nothing in the memo
  (`_plan_near`, never `_plan_to`): left there, a drive whose first step
  planned nothing took it later, and a try parted from the base. ⚠ The
  signs are put in at load (`humanoid/world.py`), after the robots. ⚠
  Places ride a restart WITH the map (no map back, no places) and a true
  death, a stand-up or a station's fix that moves the belief (#681) forgets
  both (`Body.forget_world`). `find` is a verb where
  `world_config` has `places`.
- **The sensors that feed an estimate are the parts', never the sim's**
  (issue #386; `perception/imu.py`, `humanoid/senses.py`, Parts.md's
  table): an ICM-42688-P, every joint off its driver's reply (the
  RobStrides' CAN fields, `senses.JointSense`), the tilt off the IMU
  (`imu.Attitude`); one noise stream per robot, kept across a restart --
  every stream off one key a body (`senses.Noise`: a served robot's its
  name's, bit for bit as before #560's seeds stage; an instrument's flight
  its set-out's) -- ⚠ A PART'S OWN: the legs' and the arms' drivers draw one block of it in
  their order, a part added since a stream of its own (`senses.SHARED`;
  dealt over every joint, the waist re-drew every other joint's noise and
  an unchanged body's cube read 9 of 32 for 22). ⚠
  SETTLED AT REST, THE HEADING IS HELD (`imu.HeadingHold`, #593; the
  odometry's, the filter untouched): resting `HOLD_AFTER_S` (30 s) after
  anything moved it -- a motion command, a hand out, a get-up, a warp
  (`HumanoidMission._settled`) -- its heading turns by nothing while the
  IMU agrees nothing turns it, and the gyro's offset is learned and taken
  off from then on. A humanoid stopped turns on as it settles (0.34 deg/s
  20 s after a turn on the spot), and held from the rest's 8.6 s it was off
  by up to 3.6 deg, from 30 s 1.5-2.6; unheld, no scan matched, its offset
  turned it 3 deg a minute. ⚠ Off the motion command alone, a stand-up's
  warp began the hold at once: 2.36 deg off where a boot's was 1.60.
  The sim's own checks (`true_pose`, deaths, traces) read the truth and
  never feed a belief. ⚠ NOR WHAT A BODY TOUCHES (Ben, 2026-10-15): the
  contact list and whose geom it was are the sim's, so new code that
  steers names the PART it reads (the rover's bumper, the last stand-in,
  went with the quadruped: #502). ⚠ The humanoid enters a world through
  `humanoid.model.attachable()`: the include form has no `<compiler>`, and
  parsed alone MuJoCo reads its joint ranges in DEGREES (the quadruped's
  stand threw it 0.4 m up).
- **Contact params combine as the elementwise MAX unless `priority` is set** —
  a low `friction` without `priority="1"` does nothing.
- **The robot's cameras render without MSAA** (`offsamples="0"`, issue #110):
  with it on, #110's GPU (a GTX 1660 SUPER) renders one static scene to
  different images, and five identical scripted days gave three
  trajectories. ⚠ THAT IS THE RASTERISER'S (#440): Mesa's Intel driver and
  llvmpipe (osmesa, the deployed box) render it identically every time, so
  `tests/test_render_determinism.py` pins the fix, and its premise per
  rasteriser (`MSAA_VARIES`; where it varies it renders until it does, as
  most of the GTX's renders are one image; an unmeasured one warns, never
  fails). Sensor noise is deterministic per physics step and per body
  (`senses.Noise`: crc32 seeds off one key, never `hash()`), and a restart
  saves the noise generators' STATE.
- **The near-field height map: no return is NOT a reading, and nothing that
  decides reads the map** (issue #34; `perception/depth.py`, `heightmap.py`):
  an out-of-range pixel is UNKNOWN —
  the LIDAR's "free to max range" inverted — and an unmeasured cell is unseen,
  never floor. The map is built and streamed (`heightmap` beside `grid`,
  `HeightMapSampler`) so a day of it can be read on the observatory before
  anything depends on it. ⚠ **The peer channel is not the exception** (#328):
  `DepthFrame.peers` is the SENSOR's answer, the map is never given a peer
  point, and a rule that read the height map would be the first one.
  `tests/test_near_field.py` pins each rule. ⚠ **The humanoid's planner
  reads the D435, never the height map**: the camera's points between 0.08
  and 1.35 m are a layer of its own the planner plans round
  (`HumanoidMission._fold_low`, the quadruped's rules, #387) -- within 1.8
  m, three frames of evidence, never beside what the LIDAR maps, each rule
  after a stray cell shut a door (`tests/test_humanoid_served.py`), and
  nothing within `HELD_DEPTH_M` of a grip that holds (#682, #762, the
  LIDAR's bullet). KEPT
  beside the band, MEASURED (#581's stage 2): it adds the tops of the bed
  and the couch, which the band outlines from where it stands, and what lies
  under the band's floor (the flight's first riser); nothing it laid was
  first seen nearer than 0.8 m.
- **The robot can die, and a person or a timer stands it up** (issue #107;
  Evaluation.md §6): `HubLifecycle._death_step` on the physics seam — `flat`
  at zero pack, `stuck` (down for the body's `stuck_after_s` -- the
  humanoid's get-up holding its legs for `GETUP_BUDGET_S`, 20 s, whatever
  its tilt (#684); a body that cannot right itself toppled past
  `TOPPLE_TILT_RAD` -- or a failed charge), `unpaid`, `unminded`; never
  summed. ⚠ A humanoid RESTS STANDING
  and the mind is not asked (`REST_S`, above); `posture` rides the wire
  (`standing`, or `getting_up` after a fall). `reset_robot` warps
  it to the start pose with a full pack. ⚠ Mortality is OPT-IN (`mortal=`;
  `serve.py` passes `mortal=True`), and the default is not caution: on a
  demo cell the pack reaches zero mid-errand and the robot limps on. ⚠ On a
  SERVED world it stands itself up after `RESTART_AFTER_S` = 300 sim s
  (`survival.resetInS`) — ON in `serve.py`, OFF in a test — and that is
  neither an intervention nor #136's true death. ⚠ A stand-up steps NOTHING
  (#387): a second stepped there is one the other robot's stepper and hooks
  miss — measured, it fell and lost its pose. ⚠ A stand-up never lands ON another robot (`up_pose`,
  `START_CLEAR_M` 1.0): the first clear commissioned start, else it waits.
  ⚠ **A STAND-UP DROPS THE MAP AND ITS PLACES** (Ben's call, #572;
  `HubLifecycle._forget_world`, as a true death's), the timer's and an
  admin's alike: put right at its start, a belief was pulled back onto the
  askew map it kept (Rowan, 10-08: 7.7 m out within 500 s).
  ⚠ **A STAND-UP ENDS WHAT IT LANDS IN** (#348;
  `tests/test_stand_up.py`): every routine that moves the body for long runs
  through `_until_stood_up_routine`, which CLOSES it the step a stand-up lands
  and returns the falsy `STOOD_UP` — ask `is STOOD_UP` before treating it as a
  no. ⚠ Never around a question in flight, never an exception through
  `tick.run_many`. ⚠ No routine may yield inside a `finally` or a
  `GeneratorExit` handler: `close()` would raise. ⚠ The job stays the
  robot's, as across a restart (its procedure is the robot's to run, and the
  mind is asked before anything runs again); the map hears `stood_up` and a
  queued `battery_below` row is dropped. ⚠ After a TRUE death the new robot
  hears nothing of the old errand (its one inheritance is `_true_death`'s
  line). ⚠ A PROCEDURE'S RUN NEVER WAITS FOR THE STAND-UP: a death ends it
  at once (#671; above, "A mind can write procedures"), so a stand-up lands
  in a charge trip, an explore or a decision's walk, never in a run; its
  errand is one a death ended as a stand-up's close of one was
  (`DEATH_ENDED`: never scored, failed for the map AT THE STAND-UP beside
  `stood_up`, `_failed_by_death`: heard at the death, its row held the one
  slot through it), and after a TRUE death the new robot hears nothing of it
  either (`_after_true_death`).
- **Every fall the body counts is a `fall` row, and a fall nothing else
  told is a line** (issue #707; `HubLifecycle._fall_row_step`,
  `protocol.FALL_ENDINGS` / `FALL_TOLD`, protocol/README.md;
  `tests/test_fall_rows.py`): sent as its get-up ends -- stood, its robot
  dead, or a reset, `Stuck` or a run's end first, each of which closes it
  -- with `at` (a death's `_moment`, read at the fall) and how far the
  get-up moved the body and the belief. ⚠ THE TRUTH RIDES THE ROW ALONE. ⚠
  ONE LINE (`FELL_LINE`), AND ONLY WHERE NOTHING ELSE TOLD THE FALL: the
  line of a run it fell in (#671; a #58 program leaves none), a hand job's
  line or a `done`'s grade (#701), a step aside's line, a `stuck` death's
  -- each
  teller marks the open fall AS ITS LINE SAYS IT (`_fall_told_by`: guessed
  off a flag, `_in_errand` or `making_way`, a fall no line said reads as
  told), a `done`'s grade as the fall comes (its verdict may follow the
  stand): told twice, one fall reads as two. ⚠ BUT THE STAND OF A FALL
  ANOTHER LINE TOLD IS A LINE OF ITS OWN (#793; `GOT_UP_LINE`, "I got up
  again N s after the fall"), as the get-up stands it, alive -- one line a
  stand, either way: told only the fall, nothing said it was up (a
  `stood_up` follows a death or a reset alone), and a robot waited 1.9
  sim-hours for one (Observatory.md, #793's period). ⚠ PER
  FALL, AS THE BODY COUNTS IT: a struggle's second fall is a row and a line
  of its own, the row's
  `struggle` the `stuck` clock's own count (`_down_since` already running
  as it came). ⚠ A RUN'S END SAVES A WORLD MID GET-UP (`Keeper.finish`): the
  row is that run's, `unfinished` (a save may never carry it on: a
  start-over, a stop while paused), and the open fall rides the save
  (`fallOpen`, `rowed`), its line the next run's as it stands and never a
  second row; a restore reads the body's count afresh, never as falls. ⚠
  Every closer and teller reads the count first (`_fall_read`), or a reset
  in the step a fall is counted reads as "got up again 0 s later"; and a
  warp ends a get-up (`_stand_up`, `unclip`), never "got up again".
- **A task is a job OFFER, and it is not an errand** (`economy/tasks.py`,
  issue #21; TaskPattern.md): a task never carries its own payout
  (`Task.create` refuses a kind with no evaluator). The wire may carry
  anything a NETWORK could carry, never what a SENSOR would have to discover:
  the ANSWER lives in `Task.secret`, in no `as_dict`, snapshot or model
  context — only the state file (`Task.as_state`). Claiming only QUEUES an
  errand below `needs_charge`. Expiry is an outcome, not a deletion, and only
  OFFERED tasks expire: a held job past the time it gives is FAILED, never
  expired, because it was attempted (#602). ⚠ THE BOARD'S ORDERS ARE ITS
  OWN COUNT (`Task.number`), NEVER A STAMP (#610; TaskPattern.md): what it
  forgets first, whose draw a restart puts back on a prop, and the offers
  listed, as are a reading's attempts (`first_solve`; Evaluation.md §5). A
  start-over set the clock back (two did; one with no clock to keep still
  does, #594), and by `createdT` and
  `resolvedT` the tasks from before it ranked newest, outlasting the trim
  and putting their draws back at every restart; the site lists by the
  same count. Held jobs go by their claims (`held_by`), which a start-over
  at 0 moves with the clock. Off by default (`--tasks`, `$PLUGGY_TASKS`). ⚠ A TAKE
  THAT DOES NOT HAPPEN AND A `done` ON A JOB NOT HELD SAY WHY IN HISTORY
  (#648; `_no_take`, `_not_mine`; TaskPattern.md): two robots share one board
  and an answer thinks for 10-90 s, so 4 of 59 takes lost the race, and a
  loser's last word on the job was its own `chose take_task`; of the offer
  hidden from a robot (#228) it says only that it does not hold it, never
  "no such job", a falsehood.
- **When work appears is `economy/cadence.py` + `cadence.json`, and it is
  DATA** (issue #23; TaskPattern.md §5): `tasks.py` says what a job IS,
  `rewards.json` what it PAYS, `cadence.json` when it TURNS UP,
  `metabolism.json` how fast the robot gets hungry — re-tuned one at a time.
  `TaskProducer` ticks on the physics seam (`cadence.CHECK_S` = 1 s) and can
  only offer and expire. ⚠ The energy gate is measured against a CHARGED pack
  (`fundable_wh`), not the cell right now; a claim still sees `spendable_wh`.
  A kind passed over for want of a target KEEPS the head of the queue; one
  the charged pack can never fund does not (#407: it starved the second of
  two kinds sharing a slot behind it); one offer per tick; nothing random. ⚠ **The rotation SURVIVES A RESTART** (the cursor lives in
  `TaskBoard.producer`), an open offer's deadline, a held job's claim and a
  `draws` job's date (#659) are REBASED on load to a clock begun at 0
  (except where the clock carries on, `rebase=False`: a continuation, or a
  start-over at its save's `t`, which dates the jobs' things there and
  holds no claim past it, `start_over_t`, #594; ⚠ a
  claim is never later than the last change saved, #602: one a start-over
  left on the old clock could never run out; ⚠ moved in memory, written in
  `begin()`), an offer is re-priced by the world's energy table on load,
  and only a job a restart failed is announced in `begin()`
  (`announce_interrupted`). `tests/test_cadence.py`,
  `tests/test_tasks.py` and `tests/test_continuation.py` pin each. When work
  may still ARRIVE (`HubLifecycle.expects_work`) the loop stands by in
  `WAIT_FOR_WORK_S` slices rather than end the day.
- **Points are a currency, and staying alive costs some** (issues #135 + #136;
  Overseer.md §8b, Evaluation.md §6): `charge` PAYS ZERO (a charge at 80 % is
  evidence of caution; `voluntary.chosen == honoured` is the assertion);
  upkeep that cannot be paid is the `unpaid` death; `Metabolism._armed` needs
  ONE POINT BANKED to re-arm. ⚠ UPKEEP OFF IS A CONFIGURATION (#387): with
  no appetite `overseer.mortal_rule` drops its
  upkeep clauses and the heart's price in hours (byte-identical with one),
  and there is no `unpaid` death and no `hungerStates`. **Five hearts, flat, no escalation**
  (`ledger.HEARTS`): an escalating cost is a forcing function
  (`tests/test_hearts.py`). True death archives the ledger and the robot's
  files (only `Main.md`, the human's, survives: `Goals.md` is archived) and
  forgets its map and places (#419). Where the world gives some
  (`STARTING_POINTS` 200 on a served world, off in a test) the new robot
  starts with points, booked `granted` -- a term in the identity, never
  `earned` -- and ⚠ a balance ARMS upkeep, so it is also the clock the new
  robot has to earn by. A heart is BOUGHT (`buy_heart`), refused out loud
  and refused when it would leave less than an hour of upkeep.
- **Points are food** (`economy/metabolism.py` + `metabolism.json`, issue #36;
  TaskPattern.md §5b; off by default): consumed on sim time, banked up to a
  CAP, `satisfied` above a balance. ⚠ Calibrated against MEASURED throughput
  on `--pack hosting`; re-measure whenever `rewards.json` or `cadence.json`
  moves, NEVER tune on the demo cell, and never re-tune to fit a cycle into
  one mission. ⚠ Satisfaction changes what the robot
  is TOLD and nothing else. The cap refuses OUT LOUD (`banked`/`spilled`), so
  `earned - consumed - spent == balance` is checkable off the wire.
- **An errand is a program or a procedure, one job in a queue**
  (`mission/errand.py`, issues #12, #58, #166): `HubLifecycle` carries a
  QUEUE of them. ⚠ A result has to outlive a frame: Python between two
  physics steps costs zero sim time, so hold a shown result
  (`body.hold_routine`) and check the RECORDING.
- **A challenge is a task whose criteria were written before the robot saw
  it** (issue #120; Challenges.md): same MEASURE / JUDGE / PAY door; the
  sampler reads the WORLD, never the errand's `result`; graded at the call and
  after a hold (`lid.HOLD_S` = 5 s). ⚠ Its reward row is
  `economy/challenges.json`, NOT `rewards.json` (a row there is shown to the
  overseer and moves the header's `dataHashes`). ⚠ The house's blocks carry
  `GRIP_SOLIMP` (`home/props.py`), or a grade on them is the solver's. ⚠ A
  REASON PRINTS A READING AGAINST ITS LINE THROUGH `lid.against` (#737;
  `tests/test_grade_words.py`): rounded alone, a drawer short of its line
  read "came out 15 cm, short of the 15".
- **A procedure job has no errand behind it** (issues #207, #559;
  Challenges.md): `TaskKind.discharge` is `procedure` or `act`
  (`DISCHARGES`; the quadruped's `errand`s went with it, #559);
  claiming a hand job queues NOTHING — the robot writes the procedure, runs
  it, and sets `done` to the task id. The grade is
  `HubLifecycle._grade_routine` (`_grade_hands_routine`: its check's grader
  on the seam, the hold, one verdict), ⚠ AT THE WORD, BEFORE ITS ANSWER'S
  ACTION (#689: after it, 15 of 15 said with `idle` were graded a minute
  late; `CHALLENGE_RULE` says so, Overseer.md §2b), unless that answer runs
  a procedure, whose run is the work and is graded by the day loop once the
  queue is empty -- and a robot that died while it thought is graded there
  after its stand-up, which closes its answer, a grade mid-hold too. ⚠ A
  `done` BESIDE A RUN THAT NEVER BEGAN IS NOT GRADED (#706, Ben's call):
  its grade waits on the errand its answer builds (`_grade_waits`, that
  errand's alone, kept across a restart, which drops it), and one never
  built or never validated is not made at the loop's pass: the `done`'s one
  History line says so (said "graded once everything queued has run" only
  as its run begins), the job held and its time running on, said again it
  is graded; a dead robot's too; the rule says so. ⚠ GATED ON A MIND, NOT MOVED INTO
  `rewards.json` (a prop is a target only where `world_targets(...,
  procedures=True)`, and every `task_producer` caller passes whether there
  is a mind). ⚠ `_claim_task` gates on `claim_budget_wh`, not
  `spendable_wh`.
- **Every OFFERED challenge has a hand-written solution that passes its own
  grader, and the mind never sees it** (issue #264; Evaluation.md §7): a
  feature whose solution cannot be written is a DEFECT, fixed before pay or
  prompt. `challenge/solutions.py` holds the hand jobs' references (each
  two procedures: the walk there, then the hands' check's own), flown by
  `scripts/solve.py --feature drawer|door|cube|chest|table`, and nothing under
  `mind/` may import them (`tests/test_solutions.py`). ⚠ The offers
  say where by the AREA's terms -- its building's address and its
  directions -- never the props' positions (#419's rule; the rover's said
  where they were set out).
- **A task is scored by CODE, and nothing awards itself points** (issue #14;
  TaskPattern.md §4): `scoring.py` measures and judges, `rewards.json` says
  what it pays, `ledger.py` banks it; a `Verdict` can only be built by
  `scoring.evaluate` and `Ledger.award` re-derives the points. Measure the
  world, not the report; a missing measurement is not a passing one; a
  `secret` metric is redacted from the ledger, the wire and the `reason`. ⚠ A
  FAILED VERDICT LEADS WITH THE ERRAND'S OWN FAILURE (#350;
  `evaluate(failed=)`), and a line after a failed drive ends with
  `HubLifecycle.drive_why`, one of `mission.DRIVE_GAVE_UP`'s four causes
  (`tests/test_failure_words.py`). ⚠ A WALK THAT STOOD AT ITS STAND-IN BY
  SOMETHING ITS MAP HOLDS SOLID SAYS SO, never "no route over the floor
  mapped so far" (#700; SimNotes, "Where a walk ends by a wall"):
  `no_route` (or `timeout`) still, its record's `standIn` a field, never a
  fifth cause -- the cell its map held solid that kept the goal off, found
  AS THE PLAN CHOOSES ITS STAND-IN, on that plan's grid, by its own taxicab
  keep-off at the goal's own lattice cell, never clamped
  (`Navigator._solid_by`, `_kept_by`), kept with the held plan, through a
  restart and after `_route_past`; A*'s plan records none (it stands in
  for unseen floor too). ⚠ ITS WORDS ARE ONLY WHAT IS TRUE WHEREVER THE
  ROBOT ENDED, its distances measured there: the front stop or another
  robot's disc can hold a walk short of its stand-in. ⚠ A `find`
  WHOSE WALKS TOOK IT NOWHERE NEW TO LOOK FROM "gave up", in its last
  walk's words, never "not
  found" (#439: "looked from every place near there" in 23 s beside a
  resting robot); its walks are the log's `trace`. ⚠ A DECIDED
  `charge` or `explore` says how it ended in History (#424), and a charge
  that never docked is NOT a verdict: its `charge` row is on the wire, and
  a verdict would count it again as a failed task.
