# PluggyBot — notes for Claude

A simulated, hardware-honest robot and the autonomous agent that lives in it.
**The project is agent-autonomy research, not a product**: the mission and the
six qualities the agent is meant to maximise are in `docs/PluggyPlan.md` §
"What this project is for" — provisional wording, settled direction. **#465
holds the order of work** (its "The next stretch") **and the decisions**; #375,
the quadruped pivot, is history. **The body is the humanoid** (#507,
`humanoid/`), a pair deployed in the house since #559's stage 4
(`home_humanoid`). #559's stage 5 deleted the quadruped (the tag
`quadruped-final` is the last commit that runs it), as #376's stage C deleted
the wheeled rover (`rover-final`). Before doing anything, read the doc that
owns what you are about to touch:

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

## Each area's rules live beside its code

This file holds what every session needs; a directory's own `CLAUDE.md` holds
the rules for the code under it (#807). Claude Code loads one by itself the
first time a session reads or writes a file under its directory — the Read and
Write tools, or a Bash command naming the file (`cat`, `sed -n`, `head`, `grep
PATTERN FILE`) — with every `CLAUDE.md` between the session's cwd and the file,
a subagent's own reads included. ⚠ **It loads none for a recursive `grep`, for
a path read after a `cd` in the same command, or for any file outside the
session's cwd**: a loop's subagent starts in `~/pluggybot`, so in a worktree
under `~/pluggybot-worktrees/` read the directory's `CLAUDE.md` yourself before
changing code under it (a worktree under the checkout, as the Agent tool's
`isolation: "worktree"` makes, loads them). ⚠ An Explore subagent is given no
root `CLAUDE.md`, only the nested ones its own reads load.

| file | the rules for |
|---|---|
| `src/pluggybot/humanoid/CLAUDE.md` | the body: its parts and model, the drivers, the stand, the reach and the arm's ways, the grip, carrying, the step, the force a hand reads, the waist, walking, climbing, the get-up, the pair served, charging, the station's fix, finding places |
| `src/pluggybot/procedure/CLAUDE.md` | the procedure language and library, the hands' verbs and what they report, `measure`, composed programs; and `lifecycle.py`'s History lines about a run |
| `src/pluggybot/mind/CLAUDE.md` | the overseer: a call's deadline and fallbacks, the prompt and powers, the event map and the interrupt (and their parts in `lifecycle.py` and `steps.py`), memory, the changelog, tickets, the eye, models and money, visitors, two minds and their acts, practice's mind, a person's message during a charge |
| `src/pluggybot/economy/CLAUDE.md` | tasks and cadence, points and food, scoring, what an errand costs; and the served jobs' watch, set-out and run-out that `lifecycle.py` carries out |
| `src/pluggybot/challenge/CLAUDE.md` | challenges and procedure jobs, the references, the hand jobs' and the table's kinds |
| `src/pluggybot/evaluation/CLAUDE.md` | the six qualities, the attempt kit, practice's protocols, the capability check, the opener |
| `src/pluggybot/mapping/CLAUDE.md` | the occupancy grid's update, the scan matcher, walking into the unknown, a place's merge |
| `src/pluggybot/perception/CLAUDE.md` | the LIDAR and its band, the cast's cull, the IMU, the depth camera and the near field, the cameras |
| `src/pluggybot/activity/CLAUDE.md` | the station's catches, the chest, the dishware, the plates, the mouse's cage |
| `src/pluggybot/home/CLAUDE.md` | the generated worlds and the storeroom's counter |
| `src/pluggybot/telemetry/CLAUDE.md` | the stream, its header and recordings, the protocol fixtures, the served process's vitals |
| `src/pluggybot/session/CLAUDE.md` | a person's procedure in a world of its own |
| `scripts/CLAUDE.md` | what each script is for |
| `training/CLAUDE.md` | training and exporting the policies, and renting pods |

The top-level modules (`lifecycle.py`, `navigator.py`, `body.py`, `pair.py`,
`tick.py`, `continuation.py` and the rest) are this file's, but a rule about
their part in one area's work is kept with that area: `lifecycle.py`'s in
`procedure/`, `mind/` and `economy/`, as the rows say, and a few in
`challenge/`, `activity/`, `humanoid/` and `telemetry/`; `navigator.py`'s in
`mapping/` and `humanoid/`. ⚠ **Changing a top-level module loads none of
them**: before you do, run `grep -n NAME src/pluggybot/*/CLAUDE.md` for each
name you change, and read the rules it finds.

## Working style

- Explain in prose, at the level of "a teammate catching up": name the concepts
  (running average, pinhole projection, convex decomposition) rather than
  assuming them, and say what a number means, not just what it is.
- Ben may still claim ML training runs, but Claude runs them by default now.
- Verify physics claims empirically (headless probes, filmstrip renders via
  offscreen Renderer) rather than by reasoning alone; it has won every time.
  When a result looks good, try to break it before believing it — the MSAA
  label bug, the stale-dataset contamination, and the spin-collision gap were
  all found this way, and two of them were hiding behind green metrics.
- Every debugged failure becomes a pytest assertion, and the assertion must be
  shown to fail without the fix — a regression test that cannot fail is décor.
  **And it is written as cheaply as it can be while still failing for the right
  reason** (Ben, 2026-09-12): pin the RULE — the inequality, the branch order,
  the one line of wiring — with a fake press, a stubbed drive, a direct call;
  an integration of the loop's bookkeeping is a day on the stub (`stub_life`);
  fly a whole mission only when the claim is genuinely about PHYSICS, and then
  stop it on the claim (`stop_when`). A flown proof whose rule is already
  pinned may go behind `--endurance` — with Ben's approval, below.
- ⚠ **THE TEST SUITE HAS A BUDGET, AND EXCEEDING IT NEEDS BEN'S EXPLICIT
  APPROVAL.** The full suite was **0:52** (2026-10-31, #559 stage 5; 7:29 with
  the rover). Any change to testing that would take it past **10 minutes on a
  quiet machine, or 15 on a busy one**, must be stated as such in the PR — the
  number, the test, and why it cannot be cheaper — and approved by Ben
  personally before it merges. ⚠ **THE BUDGET HAS NO OUTSIDE** (Ben,
  2026-09-29): a test the default run does not run is still testing. ADDING one
  — a flight behind `--endurance`, or any skip, gate, marker or job that leaves
  a test out — or MOVING a test out of the default run needs Ben's explicit
  approval in the PR, however short it is, stating how long it takes (wall,
  `-n0`) and why no test in the default run can make its claim. The approved
  set is `APPROVED_FLIGHTS` (`tests/test_endurance.py`), each with its time and
  its reason; the suite fails on a flight not on it, on a test that skips
  itself, and on an `addopts` that deselects. Reducing suite time is a project
  priority: at 18 minutes the suite was slowing development, and it gets there
  one reasonable-looking mission test at a time. Do not rely on full runs where
  a fast test settles the claim.
- **An inline comment states a constraint the code cannot show. Anything that
  is a story goes to `docs/`, with a one-line pointer left behind** (#51):
  prose in a `.py` is loaded every time anything reads that file, a doc when
  the task calls for it. A measured number with its failure mode attached
  belongs at the constant — that is 60 % of the comments here, and why nobody
  "fixes" something deliberate — while the narrative of how it was found
  belongs in SimNotes, ActivityPattern, TaskPattern, Overseer or
  `protocol/README.md`. ⚠ **Placement was the first problem; length is the
  second** (Ben, 2026-09-11): agents do not delete, so a detail that is no
  longer relevant is DELETED, not kept for the record (git history is the
  record); a narrative, once the thing has moved on, becomes one sentence of
  what is true now; when two docs tell one story the better one keeps it and
  the other gets a one-line pointer. Shorter is the goal wherever nothing true
  is lost.
- **This file and each directory's `CLAUDE.md` carry constraints, not
  stories.** A bullet is what an agent must not break, the number behind it,
  and where the story lives: every turn of every agent re-reads them (#807). A
  rule goes in the `CLAUDE.md` of the deepest directory whose code it binds,
  here only what every session needs. When a change makes a bullet false, fix
  the bullet in the same PR.

## Commands

### Tests

- **The suite runs in PARALLEL by default** (`addopts = "-n auto --dist
  worksteal"`, pytest-xdist). `-n0` runs in-process: a single test, `--pdb`,
  readable live output. Scaling is ~1.8×, not 6×, because the mission tests
  contend for memory bandwidth, and the floor is the LONGEST SINGLE TEST, so
  the lever is shortening the long poles; reordering the collection
  longest-first did NOT help (#158). Only sim-seconds count.
- **While iterating:** `MUJOCO_GL=egl uv run pytest -q -m "not slow"`. **Before
  calling any work done: the FULL suite**, `MUJOCO_GL=egl uv run pytest -q` —
  and if your change makes it slower, the budget above applies. Run it while
  iterating whenever the change touches what a whole mission exercises:
  `models/` or a world generator (`home.world`, `humanoid/world.py`) · contact
  or actuator params · `humanoid/` · `navigator.py` / `behavior/navigation.py`
  · the charging station (`activity/station.py`, `humanoid/charge.py`) · the
  telemetry frame format or `protocol/` fixtures: the two costliest bugs here
  (a frame-relative verdict, a sign on the return travel) were invisible to
  every cheaper test. Start it in the background and write the commit message
  while it runs. ⚠ Wall-clock tracks the MACHINE, not the repo (one mission
  test has read 157 s and 369 s on different days): before believing a slower
  suite, time ONE unchanged physics test `-n0` on both sides, INTERLEAVED —
  never as two blocks. `test_vectorized_update_is_5x_faster` reads under its 5×
  bar under load (6.8–7.1× quiet); `process_time` is NOT the fix. ⚠ Mission
  runtimes are EMERGENT: a world change reshuffles the whole trajectory, so a
  slower suite is not by itself a regression.
- **The suite renders on EGL unless the environment names a backend**
  (`tests/conftest.py`, #440; unset is GLFW, which needs a display), and its
  last line names the RASTERISER that drew: what a camera test measures is the
  device's, never the backend's — EGL is a GPU on one box and llvmpipe on
  another.
- **The suite's files are IN MEMORY where `/dev/shm` has room**
  (`tests/conftest.py`, #473; a `TMPDIR` already set wins): a memory store a
  test leaves behind is closed by the collector wherever it next runs, and on a
  spinning `/tmp` its fsync stalled that test 0.4–4 s, 29–39 s of worker time a
  run. ⚠ A test that TIMES code turns the collector off for the timed part, as
  `timeit` does, and pins it (`test_scan_match.py`).
- **`slow` means EXPENSIVE *AND* UNABLE TO CATCH A REGRESSION WHILE YOU
  ITERATE** — the rule is written out in `pyproject.toml`. Whole-mission runs
  qualify; so do PREMISE-PINNING tests (which bypass a fix and assert the old
  defect still reproduces). A test that calls the real code and asserts it
  declines is not slow, whatever it costs. **Shorten before you mark.**
- **A mission test ENDS WHEN ITS CLAIM IS SETTLED**, not when its budget runs
  out — `HubLifecycle.stop_when` is where the rules live.
- **Behind `--endurance` is PHYSICS no fast test can make, approved by Ben, and
  a flight flies only when a change touches what it guards** (#158, #380;
  `tests/conftest.py`, `tests/test_endurance.py`). The loop's bookkeeping — the
  mind, the economy, the record, the wire — is a day on the stub in the default
  run. A flight's rule is pinned fast (name the pin in the comment above the
  mark); it is `slow`; it names the paths its claim stands on,
  `@pytest.mark.endurance(when=(...))`; and it is in `APPROVED_FLIGHTS` with
  its time and its reason. **Before calling work done:** `MUJOCO_GL=egl uv run
  pytest -q --endurance-changed -m endurance` flies exactly the flights your
  branch touches (usually none, when it costs a collection). There is no
  "before a release" beyond that; `--endurance` flies every one, deliberately.
  ⚠ A `when` path must exist (a rename fails the fence), and `lifecycle.py` is
  in none: its rules are pinned on the stub. ⚠ A flag, not `-m 'not endurance'`
  in `addopts`: pytest keeps the LAST `-m`, so the everyday `-m "not slow"`
  would silently switch them back on. The decision behind it (Ben, 2026-09-12):
  while the design is moving, a generous pack is ASSUMED to fund any single
  errand and a battery death costs a heart.
- Lint: `uv run ruff check src/ scripts/ tests/`

### Measurement (`docs/Evaluation.md` is the record and the rules; `src/pluggybot/evaluation/CLAUDE.md` the qualities' and the attempts' rules)

- **Two arms: `scripted`, the loop with no mind, and `autonomous`, the one
  mind** (#115, #427; Evaluation.md §2). There is no control: what is measured
  is the observatory's rows. A mind takes THREE rails off —
  `HubLifecycle.autonomous` (a property, `overseer is not None`) is read by
  `needs_charge`, `_afford_next` and `claim_budget_wh` and by NOTHING else
  (`lifecycle.shown_offers` goes through `claim_budget_wh` too, #333) — `RULES`
  says so, and `model_state` drops the code-computed verdict (each offer's
  `claimable`) at PRESENTATION only — ⚠ the view narrows, the state does not
  (`order_runnable` reads `claimable`). ⚠ A0 hides the survival clock, or A0
  and A1 are one run.
- ⚠ **NO SCRIPTED ROTATION IN A MIND, EVER — INCLUDING LIVE.** Every action
  originates with the LLM (a decision, a standing order, or an event-map row it
  configured); with no answer and no order the robot finishes what it is doing,
  runs what is queued, and IDLES — even if that ends in death. There is no
  `scripted()` to reach (a test asserts it). Evaluation.md §2.
- **The deployed world flies `autonomous`, both robots, origin `unseeded`**
  (#206), the humanoid pair since #559's stage 4 (`$PLUGGY_BODY`, the site's
  compose; a body is a period too, Observatory.md). Which arm is `serve.py
  --arm/--origin/--rung` (`$PLUGGY_ARM` / `$PLUGGY_ORIGIN` / `$PLUGGY_RUNG`),
  off ONE definition, `evaluation/arms.py`; `--overseer` alone is `autonomous`.
  A contradiction (`--overseer --arm scripted`), a rung on an arm with no
  ladder, or `guarded` is REFUSED; the header says what RAN (an arm whose
  overseer could not be built is a `scripted` day; `build.rung` is absent where
  there is no ladder). ⚠ **Changing the deployed arm is a decision, not a
  config change**: Evaluation.md §2 carries the argument and updates in the PR
  that moves it;
  `tests/test_webserver.py::test_the_deployed_pair_flies_autonomous_from_nothing_and_the_header_says_so`
  pins it. ⚠ The A1–A3 rungs and the capacity sweep are POSTPONED and may be
  scrapped.
- **The deployed world is READ through one route, and the commit comes first**
  (#159; Evaluation.md §5 "How the observatory is read"): `GET
  /api/pluggyworld/observe` with `Authorization: Bearer
  $PLUGGYWORLD_READ_TOKEN` — a SECOND secret, never the ingest token. ⚠
  `THOUGHT <verb>: <line>` (`protocol.THOUGHT_VERBS`, `tests/test_thoughts.py`)
  is a two-repo contract the site parses.

### Scripts, flights and pods

- Every script takes `--help`; `--view` watches live where it exists; most save
  a filmstrip PNG named after the script. `scripts/CLAUDE.md` says what each is
  for.
- ⚠ **A batch of flights runs on a rented pod's CPUs or under a memory cap,
  never bare on the dev box** (#469: six house worlds at once took it into swap
  and its desktop down overnight): `training/pod.sh create-cpu` → `setup-sim`
  (the commit, never the working tree) → `batch` with `--jobs` one under the
  share `setup-sim` reports (a Vast share is a hard quota) → `pull-batch`, then
  `delete`; locally, `systemd-run --user --scope -p MemoryMax=12G -p
  MemorySwapMax=0 ...`. A pool of flights gives each its own process
  (`maxtasksperchild=1`: a world dropped in a reused worker is held until the
  cycle collector runs), and results go under `~`, never `/tmp`, which a reboot
  wipes. ⚠ A script that starts flights in processes of their own calls
  `watched()` first (`pluggybot.batch`, #684; a test fails on one that does
  not): every flight's output as it is written (`PYTHONUNBUFFERED`:
  block-buffered, a flight gone quiet read as a C call for an hour), and every
  thread's stack on `kill -USR1` of the flight's python, never the shell that
  waits on it (faulthandler: no ptrace, which a pod lacks). `pod.sh batch` sets
  both for its own.
- **Demo video** (`--record PATH`, `viz.Recorder`): frames are STREAMED to the
  encoder (a 90 s clip held in memory is ~7 GB); recording must never step the
  sim; the render size sits on the 16-px macroblock grid (`tests/test_viz.py`).
  ⚠ A recording never changes a scene's light (#517): `brighten` lifts the
  frames after rendering, as the robot's cameras see by that light (a world a
  scene draws brighter for our camera is not lifted).

## The design every change keeps

- **Every manoeuvre is a routine, and one loop steps the physics** (#58;
  `pluggybot/tick.py`): a generator yielding one command per physics step (the
  body's: the humanoid's walk, `(vx, vy, w)`) and returning its result;
  `HubLifecycle.run()` drives `_day_routine`, and everything beneath it is
  composed with `yield from`, each with a ONE-LINE blocking twin (`drive_to` =
  `run(drive_to_routine(...))`) for scripts and tests. ⚠ A routine call is
  nothing until it is driven: `self.drive_to_routine(x, y)` without `yield
  from` is a truthy object that moved nothing (`tests/test_tick.py` walks the
  syntax tree for it). ⚠ An exception from the step (`MissionAborted`) is
  THROWN INTO the routine so `finally` blocks run. ⚠ A test that stubs a drive
  stubs the ROUTINE (`life.body.go_to_routine = lambda *a, **kw:
  tick.result(False)`), never the twin. Parity is the trajectory hash
  (`scripts/determinism_spike.py --compare` before and after). ⚠ No blocking
  run is left inside the day's routines, and none is added: a twin is for
  scripts and tests alone, and the interrupt's ask (#692) has none (handed to a
  walk as its `stop`, a twin would ask blocking).
- **The loop reaches the machine only through `Body`** (#380;
  `pluggybot/body.py`, documented at each member): every module in `src/`
  but the machine's own (`tests/test_body.py::BODY_SIDE`: `humanoid/`,
  `navigator.py`) reaches a robot's body only as `<life>.body.<member>`, a
  member being a name `Body` declares — the test walks the syntax tree and
  fails on anything else, and on the body's own objects (`.mission`) and
  classes (a constant may be imported). A new member is declared on `Body`
  with its docstring or `#:` (a test reads every one) and implemented by
  the body and the stub. ⚠ The command is the body's: only its stepper
  reads it (`Body.stepper.apply`); the loop's side never builds one — it
  composes the body's routines and holds a step with `body.STILL`. The body
  is `HumanoidBody` (`humanoid/body.py`) over `HumanoidMission`, a
  `Navigator` (`navigator.py`: the map, planner, drive and peer rules),
  whose class attributes are the body's MEASURED sizes (inflation, peer
  discs, front stop, peer corridor) and whose hooks are what only a body
  says (`pose`, `_nav_routine`, `_front_blocked`, `_planning_grid`,
  `_backoff_routine`). ⚠ #558's two levers: a plan held `REPLAN_HOLD_S` (it
  replanned every step its waypoints ran out short of the goal) and the
  walls grown in the camera's window. ⚠ The way past a robot asked aside is
  planned afresh (`_route_past` → `_plan_near`: answered by the memo,
  nobody was asked), and so is a plan the drive drops because the world
  moved (a robot fell, rested or got up; a hold). `HubLifecycle(body=)`:
  none means the world's own (`body.body_for`, the one place a body is
  chosen; a world with no robot of ours is refused). ⚠ A test that needs
  only the loop's BOOKKEEPING builds it on a `StubBody` (`stub_life` in
  `tests/test_body.py`: a floor and no robot, ~25 ms); the stub arrives at
  once and its senses answer what the test set (`on_charger`, `attitude`,
  `hands`, `grips`), but time passes only where it holds, so a test timing
  a stand-still subtracts the think slices it stood.
- **A robot's elements are reached through its `RobotHandle`, never by bare
  name** (#167; `pluggybot/robot.py`): a second robot is the humanoid ATTACHED
  with a prefix (`r2_`) in its own livery (`robot.paint`: paint, never a hint;
  `humanoid/world.py`); the first robot's handle is `FIRST` (prefix `""`). The
  body, its drivers and odometry and the lifecycle take `handle=`; the station
  takes the robots' roots (a catch for each robot's port,
  `attach_station(roots=)`). ⚠ The robots are attached after the house, so a
  robot's joints are read BY NAME (`RobotHandle.qpos_adr`), never at `qpos[0]`;
  the station, the counter and its props are the WORLD's and never prefixed. ⚠
  A second body in a world perturbs the first at the last bit (10⁻¹⁵, the
  solver's rounding with an extra island), so a CODE change is proven by the
  same world flown before and after.
- **Two robots run from ONE physics loop** (#167; `pluggybot/pair.py`,
  `tick.run_many`): every robot's stepper `apply`s its command, ONE `mj_step`,
  every robot's `after_step` — the same three things in the same order, so a
  robot alone is unchanged. `HubLifecycle.run()` is `begin()` + `end()`, which
  `run_pair` shares one loop between. ⚠ A hook's `MissionAborted` is thrown
  into EVERY live routine, then re-raised: one robot's stop is the day's stop.
  ⚠ A robot whose day ends first holds through its body's own hold until the
  other's ends (`run_many`'s `waits`, #593): held still by the loop, a robot
  matched no scan for 20-55 minutes and the next run carried on lost. ⚠ A
  blocking `run` begun inside the loop is the loop's (#690; `tick._Loop.run`;
  SimNotes, "One robot's interrupt asked, the other robot held"): every robot
  applied, one `mj_step`, every robot booked, each other robot held through
  its body's own hold, its routine left where it was (stepped by the asker's
  stepper alone, a robot fell); none is left in `src/` (the ask yields, #692),
  and a walk or a `step` counts none of the hold (its stepper is told: `held`,
  into `held_s`). ⚠ What the run raises that is not its routine's own — a held
  robot's wait's, the step's — is `run_many`'s to raise (`tick._Raised`),
  never the asker's: the procedure runner's `except Exception` took the other
  robot's error for its own. ⚠ Mutual awareness is the REPORTED pose (a
  network fact) — but a robot still, fallen, resting or dead is kept clear of
  where its BODY lies, placed as the other's own sensors would, and the depth
  camera's hold skips it (`keep_clear`, `_near_field_step`; #365, #455). ⚠ So
  is one standing or walking that the other's LIDAR sees (#675;
  `Body.seen_at`, its scans' split by root, held `SEEN_HOLD_S` of its own
  scans and past that only while the robot has not moved since,
  `Body.moved_at`): its word lay half a metre off its body. ⚠ With no
  LIDAR (`sensors="cameras"`, #837) neither holds: every posture is placed
  where the observer's D435 found it, carried by its word (`Body.placed`;
  `perception/CLAUDE.md`), never its body. ⚠ Every sensor
  keeps the other robot OUT OF THE MAP AND IN THE DRIVE: painted into the
  grid, a peer walls in the robot it passed; dropped from the scan, the front
  stop is blind to the one obstacle that moves. ⚠ A station takes one robot
  (three, one in each building): the contention is the minds' opportunity
  (#208) and the geometry must not settle it — a charge goes to the station
  its body chose (`Body.choose_station`) and WAITS while the other is on that
  station's WAY IN or its SEAT, not only its standoff (#346's wait,
  `Body.charge_seat`, `LANE_STEP_M`), ⚠ or says by its own port's word that it
  is plugged in there, wherever this robot's belief places its body (#731;
  `Body.plugged_on`, `KeepClear.plugged`), ⚠ or, with no LIDAR, stands, alive
  and up, where a seat step from the standoff would be refused for it, or was
  refused for it by a dock's last step, not lined up there, and has not moved
  since (B49; `Body.seat_kept`, `Body.seat_refused`), and asks one resting on
  the way off it (`Body.ask_off`; afresh after a no; never one plugged in, nor
  by #346's wait one on the seat) — unless its MIND chose otherwise (Ben,
  2026-11-03: a decided `charge`'s `station: "free"` goes on to the nearest
  station nobody holds, `MAX_STATION_SWITCHES`, never back to one it passed,
  each station's wait bounded from its own first; an event-map row's or a
  standing order's charge waits). ⚠ THE PAIR COLLIDES (Ben, 2026-10-14, #455;
  `humanoid.world.PAIR_BITS`): each robot meets every solid geom of the other
  and none of its own, and AVOIDANCE keeps them apart. ⚠ What a body touches
  is the sim's, never what steers; a robot restored inside the other is put at
  its first clear start before a step throws them apart
  (`HubLifecycle.unclip`). The world's activities are on the FIRST robot's
  hooks only. ⚠ A ROBOT RESTING ACROSS THE OTHER'S WAY IS ASKED TO MAKE WAY,
  and steps aside beneath whatever it holds (Ben, #415; `Navigator._ask_way`,
  `Body.ask_way`, `humanoid/way.py`): only resting and free to — not plugged
  in, dead, getting up, a hand out, or inside a walk of its own (#395's
  head-on hold is still open) — to floor it has SEEN, `aside_clear_m` off the
  asker's way, told relative to its body (#455); the asker waits
  `MAKE_WAY_WAIT_S` from the first yes; a no is narrated with why; a restart's
  save waits it out. ⚠ A goal one rests on is a way it cuts, asked at the plan
  that finds it there, within `PAST_M` of it (#439: else a walk circled its
  disc). ⚠ A robot further off than `PAST_M` (3 m) whose disc alone cuts a
  walk's way is planned past (#455); nearer, it is the wall it was -- ⚠ but
  with no LIDAR a way round one resting through floor never measured,
  `ROUND_M` (1.5 m) longer than the way past, is asked first (#837,
  `Navigator._round_unseen`). ⚠ A robot
  inside the other's disc walks out of it, and steps aside out of it
  (`Navigator._escape_from`, #455): the halo escape (0.5 m) is shallower than
  the disc (0.65 m round one standing, 1.20 m round the middle of one fallen,
  never its soles: #580), ⚠ walked over the floor, never picked by distance
  (that started a plan across a 4 cm wall).
- **A restart is a continuation** (#345; Webserver.md "A restart is a
  continuation"; `tests/test_continuation.py`): the world is saved to
  `$PLUGGY_WORLD_STATE` every `SAVE_EVERY_S` (60 sim s) on the LAST robot's
  seam and when a run ends, and the next process carries on from it. ⚠ Sim
  time continues (`data.time` comes back with the bodies; nothing is rebased;
  the board loads with `rebase=False`; `max_sim_time` is a RUN's budget). ⚠
  Bodies by name, never by `qpos` layout, with the solver's warm start
  (without it a step parts by 1e-12), and the last step stepped again from
  where it began (#420; `LastStep`, `replay`): a running world's forward pass
  is a step behind its `qpos`. ⚠ And the islands' sleep (#779;
  `sleeping.kept`, `put`): MuJoCo's own state calls leave `tree_asleep` out,
  so a save carries it by each tree's root body's name (the replayed step's
  too), a write the next step will wake a tree for applied first (saved as it
  stood, a prop set out asleep came back frozen at its new pose), and a
  restore forwards with every tree awake and puts it back (put back as MuJoCo
  puts a state, every island woke and the world parted). ⚠ And the
  bookkeeping a routine still owed after the hooks (`_after_step`: the look,
  the depth frame's fold, the scan) booked there (#749; `Body.book_owed`):
  the keeper saves inside a step's hooks, so every routine that books its
  steps yields them through `Navigator._booked_routine` (a test reads every
  call of `_after_step`), the keeper's hook is a `Body.last_hooks` one, no
  save is taken on a step a death or a stand-up landed in (`Keeper.landed`),
  and a routine they close there owes nothing (`Body.forgo_owed`). A new
  piece of state that decides anything goes in a `kept_state` /
  `restore_kept` pair beside its class, and `scripts/determinism_spike.py
  --resume-at T` must stay IDENTICAL after the restore — ⚠ from a save with
  nothing in flight (#780): a restore begins the day loop again at its top,
  so a walk, the explore, a charge trip, an errand or the day's start a save
  lands in ends there by design and the day after differs; `--in-step` saves
  past them and says so (`Flight`), and one in the stand-by holds a fresh 5
  s, so a branch a later pass takes (a charge) begins at another instant; a
  save at the loop's pass keeps its passes' times. ⚠ A signal only ASKS
  (`Keeper.request_stop`); no periodic save mid stand-up or mid-move (a
  humanoid getting up is a policy part-way, one with a hand out is
  `Body.working`, one stepping aside is a walk no routine holds:
  `Keeper.busy`; ⚠ a hand LEFT OUT once its program is over holds it off
  `HAND_OUT_S`, 120 s, at most: `Keeper._left_out`), NEVER on a crash.
  ⚠ A stop waits for a LIVING body mid-move
  `STOP_WAIT_S` (5 s, wall, `Keeper.clock`) at most, and for one lying dead
  not at all (#804; Webserver.md): then it stops at the next step no death or
  stand-up landed in and the run's end saves the world as it stands — Docker
  kills 10 s after its SIGTERM, and waited out, an arm kept out was killed
  unsaved; ⚠ while an activity is part-way for a living robot
  (`Activity.part_way`, read whatever the arms are doing: a station's plug in
  a living robot's hand — a dead one's would hold every stop to the last
  bound, unsaved, and a death on the floor holds off the periodic saves: the
  restore would undo it), on to `STOP_LAST_S` (8.5 s), then unsaved, its
  count given back (a plug restored in its jaws is carried, its cup left
  empty); ⚠ every stop reads what is part-way `PART_WAY_LEFT_S` (0.1 s) first
  (a pad flickers off a plug in the jaws), but a stop asked while paused
  stops at its step; with no stop asked, none of it runs but that read, for a
  save due with a hand left out (each a test). It
  says so after `stopped by SIGTERM`, and every run's end that saves nothing
  (`Keeper.finish`) says `world state: not saved`: a reading keys on both (a
  crash and a second signal end as before, with their own exit lines). ⚠ One
  physics stretch past the margin (a refused reach's posture search, 6-12 s)
  still carries a stop past the kill; a `stop_grace_period` only adds room.
  ⚠ A stop asked while paused ends the pause (#594,
  `HubLifecycle.stopping`): the world stops at that step and the run's end
  (`Keeper.finish`) saves it — unless a LIVING body was mid-move, when it
  gives back the restore `load` counted (paused, the keeper's hook never ran
  and restarts started the world over). ⚠ Every other run's end saves as it
  always did, whatever a body is doing (skipped for `busy`, an end inside a
  death's 300 s came back from before the fall, alive). ⚠ A charge stops on
  the run's hour with its plug in where a next run carries on (#654;
  `HubLifecycle._hour_up`, `continuing`, off in a demo or a test): its row
  banked, its state left `CHARGE`, a wait for a taken station, a search and
  the trip's next leg ended with it; the next run's mind is asked, a `charge`
  goes straight on (`go_charge_routine`), the plug comes out by hand at what
  moves the body (`unplug_routine`: an `explore`, a procedure's first verb
  not in `steps.STILL_VERBS`) and at a full pack (`CHARGED`,
  `_clear_rack_routine`: nothing else ends a hold of the station), and what
  stands still leaves it in. ⚠ "At the station" is read off the plug, never
  `state` alone (`_clear_rack_routine`, the linger log, `Encounters`, a
  `tell`'s claim). ⚠ Another body in the same house carries on (#559,
  `lifecycle.HOUSES`, `continuation.same_house`): a `home_quad` save in
  `home_humanoid` keeps the clock, the deaths and the jobs as a changed world
  does, never the bodies or maps, and the pack at the SHARE it was saved at
  (`capacityWh`; a save without it is on the quadruped's served pack; the
  same body on another pack keeps its Wh), History saying `BODY_CHANGED`. ⚠ So
  does a robot of other SENSES or with another D435 unit (#837;
  `Body.sensors`, `Body.d435`, `SENSES_CHANGED`: the map and the depth bias
  its walls taught are that unit's; a save naming no unit is the part's).
  Three refusals, said in History: a changed GEOMETRY (`fingerprint`) keeps
  the clock, packs, deaths and jobs but not the bodies or maps, and so does a
  save of another `MAP_EPOCH` (bumped when the kept maps are found laid wrong
  or laid by a rule no longer the map's; `MAPS_DROPPED` says the newest
  bump's reason); a save restored `MAX_RESUMES` (3) times without a new one
  is not trusted. ⚠ What a day says, its clocks, its jobs and its errands come
  before its first look round: a stop in the look saves the world, and what
  was not said by then never is. ⚠ A save read and refused is a start-over at its own clock
  (#594, Ben's call; `Loaded.start_over_t`, `continuation.start_over`): the
  world from its XML built at the save's `t` and nothing else of it, its
  board on that clock (`TaskBoard(start_over_t=)`), its budget and the
  producer's first offer counted from it (begun at 0, every stamp the volume
  keeps stood in its future); counted as a restore is (`MAX_START_OVERS`,
  under its own world, given back by a clean stop): after three that died
  before their first save, and with no clock to read, the start is at 0. ⚠
  The errand in flight ends; its job does not (`_resume_jobs`): a procedure
  job stays claimed, its watch carried on (`jobWatches`), and one this world
  cannot do goes back on offer. The hourly ceiling is still rooftop's
  `compose.yaml`; lifting it waits on #349.
- **The robot can die, and a person or a timer stands it up** (#107;
  Evaluation.md §6): `HubLifecycle._death_step` on the physics seam — `flat`
  at zero pack, `stuck` (down for the body's `stuck_after_s` — the humanoid's
  get-up holding its legs for `GETUP_BUDGET_S`, 20 s, whatever its tilt
  (#684); a body that cannot right itself toppled past `TOPPLE_TILT_RAD` — or
  a failed charge), `unpaid`, `unminded`; never summed. ⚠ Where nothing dies,
  the get-up's clock ends the run (`lifecycle.Stuck`, a `MissionAborted`;
  `HubLifecycle.stuck`, the summary's `stuck`): the get-up's hold has no
  budget of its own, and a flight on a lifecycle that is not mortal ran on for
  good (#684's 13 h). ⚠ A topple is read off the posture the legs hold
  (`Body.held_pitch`; `HubLifecycle.down`, what the other robot keeps clear
  of): a reach's deepest bow is 63 deg of pelvis tilt, past
  `TOPPLE_TILT_RAD`'s 60, and off upright where that is nearer, as the fall
  watch reads a tip (#724: off the bow alone, a body upright under it was
  `down` while its watch had it standing). ⚠ A world with no charger
  (`HubLifecycle.charger` False) ends a charge at once (`NO_CHARGER`) and
  sends it to none. ⚠ A humanoid RESTS STANDING and the mind is not asked
  (`REST_S`); `posture` rides the wire (`standing`, or `getting_up` after a
  fall). `reset_robot` warps it to the start pose with a full pack. ⚠
  Mortality is OPT-IN (`mortal=`; `serve.py` passes `mortal=True`), and the
  default is not caution: on a demo cell the pack reaches zero mid-errand and
  the robot limps on. ⚠ On a SERVED world it stands itself up after
  `RESTART_AFTER_S` = 300 sim s (`survival.resetInS`) — ON in `serve.py`, OFF
  in a test — and that is neither an intervention nor #136's true death. ⚠ A
  stand-up steps NOTHING (#387): a second stepped there is one the other
  robot's stepper and hooks miss (measured, it fell and lost its pose). ⚠ A
  stand-up never lands ON another robot (`up_pose`, `START_CLEAR_M` 1.0): the
  first clear commissioned start, else it waits. ⚠ **A stand-up drops the map
  and its places** (Ben's call, #572; `HubLifecycle._forget_world`, as a true
  death's), the timer's and an admin's alike: kept, a belief put right at its
  start was pulled back onto the askew map. ⚠ **A stand-up ends what it lands
  in** (#348; `tests/test_stand_up.py`): every routine that moves the body for
  long runs through `_until_stood_up_routine`, which CLOSES it the step a
  stand-up lands and returns the falsy `STOOD_UP` — ask `is STOOD_UP` before
  treating it as a no. ⚠ Never around a question in flight, never an exception
  through `tick.run_many`. ⚠ No routine may yield inside a `finally` or a
  `GeneratorExit` handler: `close()` would raise. ⚠ The job stays the robot's,
  as across a restart (the mind is asked before anything runs again); the map
  hears `stood_up` and a queued `battery_below` row is dropped. ⚠ After a TRUE
  death the new robot hears nothing of the old errand (its one inheritance is
  `_true_death`'s line). ⚠ A procedure's run never waits for the stand-up: a
  death ends it at once (#671), so a stand-up lands in a charge trip, an
  explore or a decision's walk, never in a run; its errand is one a death
  ended (`DEATH_ENDED`: never scored, failed for the map AT THE STAND-UP
  beside `stood_up`, `_failed_by_death`), and after a true death the new robot
  hears nothing of it either (`_after_true_death`).
- **Every fall the body counts is a `fall` row, and a fall nothing else told is
  a line** (#707; `HubLifecycle._fall_row_step`, `protocol.FALL_ENDINGS` /
  `FALL_TOLD`, protocol/README.md; `tests/test_fall_rows.py`): sent as its
  get-up ends — stood, its robot dead, or a reset, `Stuck` or a run's end
  first, each of which closes it — with `at` (a death's `_moment`, read at the
  fall) and how far the get-up moved the body and the belief. ⚠ The truth rides
  the row alone. ⚠ One line (`FELL_LINE`), and only where nothing else told the
  fall: a run's line (#671), a hand job's line or a `done`'s grade (#701), a
  step aside's line, a `stuck` death's — each teller marks the open fall as its
  line says it (`_fall_told_by`, never guessed off a flag such as `_in_errand`
  or `making_way`: a fall no line said read as told), a `done`'s grade as the
  fall comes (its verdict may follow the stand): told twice, one fall reads as
  two. ⚠ But the stand of a fall another line told is a line of its own (#793;
  `GOT_UP_LINE`, "I got up again N s after the fall"), as the get-up stands it,
  alive — one line a stand either way: told only the fall, a robot waited 1.9
  sim-hours to hear it was up. ⚠ Per fall, as the body counts it: a struggle's
  second fall is a row and a line of its own, the row's `struggle` the `stuck`
  clock's own count (`_down_since` already running as it came). ⚠ A run's end
  saves a world mid get-up (`Keeper.finish`): the row is that run's,
  `unfinished`, and the open fall rides the save (`fallOpen`, `rowed`), its
  line the next run's and never a second row; a restore reads the body's count
  afresh, never as falls. ⚠ Every closer and teller reads the count first
  (`_fall_read`), or a reset in the step a fall is counted reads as "got up
  again 0 s later"; and a warp ends a get-up (`_stand_up`, `unclip`), never
  "got up again".
- **An errand is a program or a procedure, one job in a queue**
  (`mission/errand.py`; #12, #58, #166): `HubLifecycle` carries a QUEUE of
  them. ⚠ A result has to outlive a frame: Python between two physics steps
  costs zero sim time, so hold a shown result (`body.hold_routine`) and check
  the RECORDING.
- **A failure says what is true where it ended**
  (`tests/test_failure_words.py`; a failed verdict's lead is
  `economy/CLAUDE.md`'s, a `find`'s `humanoid/CLAUDE.md`'s): ⚠ A WALK THAT
  STOOD AT ITS STAND-IN BY SOMETHING ITS MAP HOLDS SOLID SAYS SO, never "no
  route over the floor mapped so far" (#700; SimNotes, "Where a walk ends by a
  wall"): `no_route` (or `timeout`) still, its record's `standIn` a field,
  never a fifth cause -- the cell its map held solid that kept the goal off,
  found AS THE PLAN CHOOSES ITS STAND-IN, on that plan's grid, by its own
  taxicab keep-off at the goal's own lattice cell, never clamped
  (`Navigator._solid_by`, `_kept_by`), kept with the held plan, through a
  restart and after `_route_past`; A*'s plan records none (it stands in for
  unseen floor too). ⚠ ITS WORDS ARE ONLY WHAT IS TRUE WHEREVER THE ROBOT
  ENDED, its distances measured there: the front stop or another robot's disc
  can hold a walk short of its stand-in. ⚠ A DECIDED `charge` or `explore` says
  how it ended in History (#424), and a charge that never docked is NOT a
  verdict: its `charge` row is on the wire, and a verdict would count it again
  as a failed task.
- **An admin can reach into world state, and every reach-in is recorded**
  (#119; Evaluation.md §5, `protocol/README.md`): `set_battery` (a `frac` OR a
  `wh`), `set_points` (an ABSOLUTE balance, never a delta) and `reset_robot`
  are inbound kinds, admin-only AT THE WEBSITE, code-handled on the physics
  thread, never shown to the overseer; FOUR traces each (`life.interventions`,
  an `intervention` event, narration, History). ⚠ A `reset` of a DEAD robot is
  a rescue, not an intervention. ⚠ `set_points` breaks `earned - consumed -
  spent == balance` ON PURPOSE (`Ledger.intervene`, `Ledger.intervened`). ⚠
  `set_battery` does not revive a dead robot.
- **The sensors that feed an estimate are the parts', never the sim's** (#386;
  Parts.md's table; each part's rules are in `perception/CLAUDE.md` and
  `humanoid/CLAUDE.md`): the IMU, every joint off its driver's reply, the tilt
  off the IMU; one noise stream per robot, kept across a restart. The sim's own
  checks (`true_pose`, deaths, traces) read the truth and never feed a belief.
  ⚠ **Nor what a body touches** (Ben, 2026-10-15): the contact list and whose
  geom it was are the sim's, so new code that steers names the PART it reads.
- **Places, not coordinates** (#419; TaskPattern.md §2; the rules in `mapping/`
  and `humanoid/`): a job gives at most its building's `address` and the area's
  `directions` — NEVER A FINER POSITION, not for a while, not for furniture
  (Ben, 2026-09-29); a test reads every number in the directions as a tag; an
  outdoor place's address is its own zone's middle (the park, #560). ⚠ The
  stations are COMMISSIONED, as the dock and the tool rack were (Ben,
  2026-09-29); everything else is FOUND.
- **What the rover paid for that binds any body** (`rover-final` has the
  stories): every TERMINAL LOOP has a budget and an explicit answer — an empty
  pack does not stop the body and the guards run between errands, so an
  unbounded loop drains it, and a bound is not a recovery; dead reckoning is
  anchored at the charger to the COMMISSIONED PRIOR (the station's pose), never
  the belief (anchored to the belief, the error tracked itself), and otherwise
  corrected only by the scan matcher and the commissioned station; the charge
  standoff is only how the robot reaches the station's neighbourhood: a walk to
  it that gives up within `NEAR_STANDOFF_M` (0.75 m) goes on to the approach by
  the station's tags, and with the station not in sight there, as from the
  standoff itself, the robot is LOST (below); a reading goes into the map only
  while the body is on its feet in the posture its legs hold, levelled through
  its IMU (`HumanoidMission.maps`, #581) — on its side a LIDAR paints the sky
  into a map that outlives the get-up.
- **The commissioned station outranks the robot's map, and one missing where
  the belief puts it is a robot LOST** (#476, on two legs #559; the fix and the
  search are the body's, `humanoid/CLAUDE.md`): ⚠ a fix that drops the map says
  in History how far it moved the belief (cm under a metre, tenths of a degree
  under ten) and what went, never why (`MAP_GONE`): it measures the belief,
  never the map. ⚠ The explore that laid the map goes with it, as a stand-up's
  (`floorExplored` false, nothing blacklisted). ⚠ Under "cameras" a switch
  lets the dock's fix keep the map as it lies (`fix_keeps`, `drop` by
  default; `humanoid/CLAUDE.md`): said in no History line, the explore kept
  and its blacklist cleared. A robot lost is searched for
  ONCE a charge (`Body.lost_routine`), ⚠ never with another robot plugged in
  there or by its seat, alive, where it says it stands or this robot sees it
  within a body's width (`SEAT_HELD_M`, 0.54 m; `Body.peer_by_seat`, #731;
  SimNotes, "A station the other robot is plugged into": its body hid the tags,
  and the search behind it failed). Taken: waited for, or passed with `free`; ⚠
  as long as a charge only by a plug: one by its seat or come onto its way in,
  no plug in it, ONE WHILE a station a charge, `UNSEEN_WAIT_S` (120 s) at most,
  asked off if at rest (only its own word may put it there; a robot itself lost
  says it wrong), then the base's own search and failure, kept that small on
  purpose; one never in sight that its way in or seat holds to the bound,
  nobody plugged in there, is searched then. ⚠ A map that has refused every
  scan for `REFUSED_TELL_S` (60 s) running is said, once, and so is its end
  (#697; `navigator.Refusals`, History's `MAP_REFUSING` / `MAP_MATCHING`; its
  Observatory period): a run is every scan refused (`scan_match.REFUSED`:
  `inconsistent`, `slid`, `outdone`), any other scan breaking it, one not
  matched too (a robot not mapping is never refusing); only scans TAKEN for
  `MATCHED_TELL_S` (5 s) running end what was told; a map forgotten owes
  nothing. What its own matcher knows, never what to do (a test reads both
  lines); a belief the map accepts wrong (#681's class) is never told. Each
  relocation, fix, loss, search and such line is a `drift` row (which station,
  `station`), beside a sample every `DRIFT_EVERY_S`; ⚠ the truth rides those
  rows and never what the robot reads.
- **What rests SLEEPS, every robot `never`** (#779; `pluggybot/sleeping.py`,
  `tests/test_sleeping.py`; SimNotes, "Bodies at rest asleep"): MuJoCo 3.10's
  island sleeping at its own tolerance in every world `home_spec` and
  `counter.model_of` build, each robot's root named by the builder
  (`sleeping.enable`) — a tree still for `mjMINAWAKE` (10) steps sleeps with
  what it touches until a touch, a write of its pose, a velocity or a force
  wakes it in that step. ⚠ The flag acts when the `MjData` is made: a world
  compiled elsewhere (an instrument's own) does not sleep. ⚠ A body nothing
  wakes stays where it slept: a redraw's springs or masses act on a sleeping
  prop only once something wakes it, and a set-out writing the pose it rests at
  wakes nothing. ⚠ A load cell reads nothing of a sleeping body resting on it
  (its contacts with static ground are skipped). ⚠ Static scenery's poses are
  computed once, as the `MjData` is made (`activity/base.py`). A feature MuJoCo
  calls preliminary.
- **The contact list is read as an ARRAY, never walked struct by struct on the
  physics seam** (rooftop #296; `contacts.contact_pairs`): per-step Python
  loops over `data.contact[i]` were half the physics thread. A new per-step
  check goes through the same reader (`tests/test_contact_reads.py` shows
  parity); a LIDAR frame's rays are ONE `mj_multiRay`, its noise drawn for its
  returns at once.
- ⚠ **The fence: `data.ctrl` is written only by the modules in
  `tests/test_procedure.py::CTRL_WRITERS`**, and adding a writer is editing
  that list on purpose (#58).
- **Position setpoints are always RAMPED, never written across a gap** — a
  stiff servo handed a step delivers an impulse that has thrown a module off
  the fork and batted a block out of the jaws.
- **One solver policy: `noslip_iterations` is 0, always and everywhere** (#3;
  SimNotes): always-on noslip ≥ 1 half-seats the jittered coupling, and a
  runtime toggle is global state that leaks across fixtures and robots. Creep
  is fixed at its source, per part; `tests/test_noslip_policy.py` guards it.
- **Contact params combine as the elementwise MAX unless `priority` is set** —
  a low `friction` without `priority="1"` does nothing.

## Deploying, and the other repo

- **The serving image** (`docker build -t pluggyworld-sim .`; `Dockerfile`,
  `deploy/`; Webserver.md "Deploying it") runs `serve.py`, and the session host
  as the site's `session` service (#530), and nothing else: the packages in
  `deploy/requirements-serve.txt` (pinned to `uv.lock`), `MUJOCO_GL=osmesa`
  baked in, one offscreen frame rendered at build. Configuration is
  ENVIRONMENT: `PLUGGY_ENDPOINT`, `PLUGGY_WORLD`, `PLUGGY_ARM`, `PLUGGY_RUNG`,
  `PLUGGY_ORIGIN`, `PLUGGY_ERRAND`, `PLUGGY_RATE`, `PLUGGY_PACK`,
  `PLUGGY_BATTERY_WH`, `PLUGGY_RESERVE_WH`, `PLUGGY_MAX_SIM_TIME` (a RUN's
  budget), `PLUGGY_BOARDS`, `PLUGGY_LEDGER`, `PLUGGY_WORLD_STATE` (`world.npz`
  on the volume; unset → every start from XML), `PLUGGY_BODY` (unset or
  `humanoid`, the one body; the site's compose names it), `PLUGGY_SENSORS` /
  `PLUGGY_HEAD` (#837; unset → the LIDAR's stack on the LIDAR's head, the
  header saying nothing; either naming the cameras alone → the whole camera
  stack; a camera head fed by the LIDAR or an unknown name REFUSES to start),
  `PLUGGY_D435`
  (the depth cameras' error: unset → the part as built, the header saying
  nothing; `datasheet` / `datasheet-` under the cameras' senses; any other name,
  or either on the LIDAR's senses, REFUSES to start), `PLUGGY_ROBOT_NAME`
  (unset → `"Pluggy"`), `PLUGGY_NEAR_FIELD` (unset → on), `PLUGGY_LOOK` (unset
  → on), `PLUGGY_CONSTITUTION` / `PLUGGY_CONSTITUTION_2` (an unknown name
  REFUSES to start), `PLUGGY_PAIR` / `PLUGGY_ERRAND_2` / `PLUGGY_ROBOT_NAME_2`,
  the four data files (`PLUGGY_REWARDS`, `PLUGGY_CADENCE`, `PLUGGY_ENERGY`,
  `PLUGGY_METABOLISM` — naming the last turns hunger on), `PLUGGY_SPEND`,
  `PLUGGY_MODE_FILE`, `PLUGGY_WEEKLY_USD`, `PLUGGY_ESCALATE_TO`,
  `PLUGGY_THOUGHTS`, `PLUGGY_MODEL`, `PLUGGY_REASONING_EFFORT`,
  `PLUGGY_OVERSEER_BACKEND`; the secret is `$PLUGGYWORLD_TOKEN`, never a flag
  (`ps` is public). ⚠ The commit is baked (`--build-arg PLUGGY_COMMIT=$(git
  rev-parse --short HEAD)`) and the build is RED without it. ⚠ A lazy import is
  the failure mode (`perception.tags.kept_detector` imports the detector inside
  a function): `tests/test_deploy.py` blocks the omitted packages and flies the
  robot; a new runtime dependency goes in the requirements too, and a training
  stack never does (#375). This repo owns the IMAGE; the website repo owns the
  DEPLOYMENT (`rooftop-robotics/compose.yaml`; its checkout on the dev box is
  `~/rooftop-robotics`). ⚠ `rooftop-media-2026` in a citation is that repo,
  which GitHub knows as `rooftop-robotics`. `/var/lib/pluggybot` must be a
  volume.
- ⚠ The served humanoid pair's walks run at ~1.2× real time on the deploy box
  in the grown world (#560, 3 Nov: 1.09-1.29x over six runs, median 1.23x,
  against Ben's 1.15x floor; staging's the same rounds 1.24-1.35x, median
  1.30x; 1.04x before the cast's cull, `perception.cull`; SimNotes, "The grown
  world") -- 1.40x and 1.41x on #581's stage 2: ONE physics thread, so more
  cores do not move it. ⚠ A robot working beside a table cleared's set-out
  things costs the pair ~10 % (projected 1.12x), and beside the far cart's
  ~4 % (1.18x; SimNotes, "Clearing a table").
- **What the site reads is a two-repo contract** (`telemetry/CLAUDE.md`,
  `protocol/README.md`): a `protocolVersion` bump is a deliberate two-repo
  event, a name added to a shared vocabulary is additive and a renamed one
  breaks both repos, and the protocol fixtures are GENERATED — again after any
  geometry change in the served house.

## Conventions

- **The license is Apache-2.0** (Ben, 2026-11-15, #714; `LICENSE`, and
  `pyproject.toml`'s and `training/`'s `license`): a third-party piece put in
  the tree (a model's numbers, a mesh, a texture, a font, data, copied code or
  text) is named in `NOTICE` in the same change, its license's full text beside
  it (`models/*.LICENSE`) and in `pyproject.toml`'s `license-files`; one whose
  license is not known stays out. The inventory behind it, and how it was
  searched, are on #714.
- 2-space Python indent; type hints in `src/`, loose in tests/scripts.
- **`src/` is divided by DOMAIN, not by era** (#50): `humanoid/` (the
  body, #507, and its parts catalog) · `perception/` (the sensors, the
  tags) · `home/` (the house: its generator, boards, props and counter) ·
  `activity/` · `mind/` · `economy/` (and the five `.json` data files) ·
  `mission/` (errands) · `challenge/` (one module per graded job) ·
  `evaluation/` · `session/` · `lifecycle.py` at top level, because
  arbitration ties them together. A module goes where its CONCERN lives; a
  module that fits none is a new domain, not a reason to widen an old one.
  `tests/` is flat.
- `models/humanoid.xml` is the bare world for physics tests: the robot on a
  floor (`python -m pluggybot.humanoid.model` writes it). Never put scenery in
  it.
- Grid code: cells are `(ix, iy)` tuples at APIs; numpy arrays index `[iy,
  ix]`.
