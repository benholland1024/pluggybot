# The webserver feature — telemetry out of the sim

How PluggyBot's world leaves the process: a recording on disk (v0) or a
live WebSocket stream (v1). Both speak the PluggyWorld wire protocol —
shapes, fixtures and the per-version changelog are `protocol/README.md`,
and nothing here restates them; the consumer side is
`rooftop-robotics/docs/pluggyworld.md`. The stream exists so the deployed
world can be an observatory and so a visitor can witness, and talk to, the
robot (PluggyPlan.md "What this project is for"; Evaluation.md §5).

## The one seam, and the one rule

Every physics step bottoms out in the body's stepper (`Body.stepper`; the
humanoid's is `HumanoidStepper`, `humanoid/mission.py`), which fires `Body.step_hooks`
— the same per-step
callback list the battery drains through. Everything here is another hook on that list, so it
works regardless of who owns the loop.

The rule all hooks obey: **no I/O inside the physics step**. A hook may
compare floats, build a dict, snapshot a small numpy array, and
`put_nowait` on a queue — serialization, PNG encoding, disk writes and
sockets all live on their own threads. The sim never waits for a consumer,
and a consumer that cannot keep up gets dropped messages, never a stalled
robot. Frames are due on SIM time, so a paused sim emits none (which is why
`mode` is also a heartbeat message — Overseer.md).

## The pieces (`src/pluggybot/telemetry/`)

- **`protocol.py`** — `PROTOCOL_VERSION`, the dynamic-body census both
  emitters share, and the two-repo vocabularies (visual hints, message and
  inbound kinds).
- **`scene.py`** — MJCF→JSON scene transpiler: the static world, shipped
  once per world. `uv run python -m pluggybot.telemetry.scene --world
  home_humanoid [--pair]` regenerates the fixture.
- **`recorder.py`** — `FrameBuilder`: decimation to `FRAME_HZ` = 20 Hz of
  sim time, sparse frames (a body ships only when it has moved more than
  `POS_EPS` = 0.5 mm since it was last *emitted*), a full keyframe every
  `KEYFRAME_S` = 5 sim-seconds marked `"key": true`; the sparse per-key
  blocks (activities, boards, ledger, …) follow the same rule and
  re-ship on every keyframe. `TelemetryRecorder` is the builder plus a JSONL
  writer thread (`--record out.jsonl.gz` on `two_robots.py` / `serve.py`).
  `GridSampler` is the one grid implementation both sinks share: live at
  `GRID_HZ` = 1 Hz and never deduplicated (the relay hub caches the newest
  grid for late joiners, so silence would look like a broken path); a
  recording at 0.2 Hz, skipping an unchanged image, because those bytes are
  vendored into the website's bundle.
- **`pacer.py`** — `RealTimePacer`: a step hook that sleeps the headless
  loop so sim time tracks wall time at `--rate`. It only ever sleeps — when
  the sim falls behind (an osmesa render burst) it
  stops sleeping until the sim catches up, so lag is transient drift, never
  a stall or a skip. `stats()` reports the drift; `resync()` after a pause
  stops a long pause becoming a sprint to catch up.
- **`publisher.py`** — `WsPublisher`: an outbound WebSocket **client** (the
  sim owns no public surface; if the endpoint is down the robot keeps
  living). Its own `FrameBuilder` instance, so live and recorded frames are
  identical. A bounded queue (`QUEUE_MAX` = 256, ~13 s of frames) feeds one
  sender thread, which also polls the socket for inbound visitor messages
  between sends (`mind/inbox.py`) and tells `on_disconnect` when a
  connection goes (what the website said about its renderer goes with it,
  #357); every failure — endpoint down, socket death, slow consumer —
  degrades to dropped messages.
- **`vitals.py`** — `Watchdog`: the process's memory once a minute, and a
  runaway's stacks and allocations. Not on the wire; it writes to the log
  ("When the process dies", below).

**Two re-keying rules.** A sparse frame is deltas against what was last
*emitted*, so any gap leaves a consumer holding stale poses forever. (1) When
continuity breaks in our socket — a reconnect, a dropped frame — the
publisher resets the builder, re-sends the header and the next frame is a
keyframe (`test_reconnect_resends_header_and_keyframe`). (2) The far end is
the website's relay hub with browsers behind it; a browser joining
mid-mission never touches our socket, so keyframes also recur every
`KEYFRAME_S`, which bounds a joiner's wait to one interval and lets the hub
cache "last keyframe plus the frames since" without knowing anything about
bodies. Cost: 1 frame in 100.

**Not everything is a pose.** Ink, verdicts, deaths, narration and the map
are not per-tick quantities, so they ride the socket as typed messages
between frames (`draw`, `board_cleared`, `board_snapshot`, `earned`,
`grid`, `event`, `goals`, `death`, …); ink is never MuJoCo geometry — the
browser paints the polyline the pen actually inked (no robot draws since
the quadruped's pen went, #559). Three rules for a
consumer: dispatch on `type`, and no `type` means frame; a dropped typed
message is not superseded by a later one (a lost `draw` line is missing
until the board is next erased — the accepted price of never blocking
physics, and why recordings, not the live stream, are the lossless
artifact); and the `tasks` block is the one block that is not a delta —
present means complete, because a task can cease to exist. The full list,
each with its reason, is `protocol/README.md`.

**Everything on the socket is a readout.** Points are awarded by code, priced
by a data table and banked by a ledger that re-derives the payout; nothing
on the socket can move a balance, and a hidden-truth task's answer is
redacted from its `earned` message because the stream reaches the robot's
own context as well as the site (TaskPattern.md §2, §4).

**The ingest socket is authenticated.** `--token` (or `$PLUGGYWORLD_TOKEN`)
sends `Authorization: Bearer <token>` at the handshake. A refusal looks
exactly like a server that is down — a 1 s retry loop — so the publisher
keeps `last_error` and `serve.py` prints it when it never connected once;
a mis-deployed secret must not be a silent black hole.

## Running it

```
# terminal 1: any sink (the website's ingest socket in production)
uv run python scripts/ws_sink.py --port 8765

# terminal 2: the mission, live at 1x, in the house the site serves
MUJOCO_GL=osmesa uv run python scripts/serve.py --endpoint ws://localhost:8765

# …both robots, as deployed: the humanoid pair (#559), charging at its
# station on the living room's wall
MUJOCO_GL=osmesa uv run python scripts/serve.py --pair --pack hosting \
  --endpoint ws://localhost:8765

# …or rehearse the authenticated production path
uv run python scripts/ws_sink.py --port 8765 --token s3cret
PLUGGYWORLD_TOKEN=s3cret MUJOCO_GL=osmesa uv run python scripts/serve.py \
  --endpoint ws://localhost:8765/api/pluggyworld/ingest
```

The world is the humanoids' house, `home_humanoid` (`home_humanoid_pair`
with `--pair`; `--world home` and `$PLUGGY_BODY=humanoid` name it too, as
the site's compose does), the house built at load from the same file
(`humanoid/world.py`) with the house's own fixtures -- the lab's signs, the
boards' and the areas' tags. It charges at its station on the living
room's wall, plugging itself in by a cable (#559's stage 2; SimNotes, "The
humanoid's charging station"), and its jobs are its hands', on the
storeroom's counter: the drawer, the cupboard's door and the chest's lid
(stage 3), on a board of their own (`tasks_humanoid.json`), with no
upkeep; Observatory.md has what is running. SimNotes, "The humanoid pair
served", has what was measured, its speed on the deploy box among it. Its
errand is `none`. The quadruped's `home_quad` went with it in #559's stage
5 (the tag `quadruped-final` serves it).

`serve.py --pair` serves BOTH robots from one loop (issue #181; M12) under
`<world>_pair`: `--errand2` is the second robot's errand (default `none` —
it explores, then stands by for the shared board's work), `--robot-name-2`
its display name (default `Rowan`), and the documents live under
`--thoughts` (`<root>/` and `<root>/r2_pluggybot/`; `--goals`/`--journal`
are refused, they name one robot's files). One publisher, one board, one
ledger file with an account each, one operator switch on the primary (a
pause stops the one loop, and both robots' History hear it, #562).

`serve.py --rate 2.0` runs faster than life; `--free-run` disables pacing to
measure the machine's real-time multiple; `--record` keeps a v0 recording of
the same run; `--keyframe-s` tunes the keyframe cadence (0 disables, and
late joiners then wait forever). The world is picked *whole* — model, scene
name, the station's pose, grid extent, battery, start pose and explore
budget all come from `lifecycle.world_config()`, since a half-applied world
fails silently (a short explore budget just stops filling the map). The arm,
the pack, the mind and the state files are flags too (`--help`; CLAUDE.md).
`ws_sink.py` measures received frame *gaps* — the wall-clock spacing between
frames — which is the consumer-side proof the stream is smooth, reports
keyframe spacing, which is the proof a late joiner converges, and talks back
(type a line: it goes down the socket as a visitor message).

## Deploying it (rooftop-media-2026 #20)

```
docker build --build-arg PLUGGY_COMMIT=$(git rev-parse --short HEAD) \
  -t pluggyworld-sim .                     # from the repo root
docker run --rm -e PLUGGY_ENDPOINT=ws://host.docker.internal:8765 \
  pluggyworld-sim                          # against a local ws_sink.py
```

The image (`Dockerfile`, `deploy/`) runs `serve.py` -- and, as the site's
`session` service, the session host ("A world of one's own", below) -- and
nothing else. Five things about it are decisions rather than boilerplate:

- **It is not the dev environment.** The serve path imports mujoco, numpy,
  scipy, pillow, websockets, the apriltag detector and the overseer's client
  — not the video encoder or the tag GENERATOR, and never a training stack
  (#375). The image installs `deploy/requirements-serve.txt`,
  pinned to `uv.lock`, and `tests/test_deploy.py` fails if the pins drift
  from the lock or the mission stack grows an import the image omits — it
  blocks the omitted packages and actually flies the robot, because the
  detector is a lazy import no import scan can see. Both failure modes are
  otherwise *silent*: green suite here, dead container there.
- **osmesa, and only osmesa.** `libosmesa6` is the whole GL story;
  `MUJOCO_GL=osmesa` is baked in, and the Dockerfile renders one offscreen
  frame at BUILD time, so "headless GL works on this machine" is answered by
  `docker build` rather than by a mission that falls over ten minutes in.
- **The commit is baked, and the build is red without it.** `.git` is
  dockerignored, so `PLUGGY_COMMIT` is a required build arg and the stream's
  header carries it (Evaluation.md §5: observatory data without a build
  identity is unusable data). Reading it back — the commit, the documents,
  every decision, event and memory write — is one `curl` against the site's
  `GET /api/pluggyworld/observe` with a read token; Evaluation.md §5 "How the
  observatory is read" is the record and the worked example.
- **No ports, no `depends_on`.** The sim is an outbound client that retries
  every second, so it needs no inbound rule and no place in the reverse
  proxy, and it survives the website being restarted underneath it.
- **Config is environment, not a command line.** `deploy/entrypoint.sh`
  turns `PLUGGY_*` variables into flags and is the list; the data files
  (`$PLUGGY_REWARDS`, `$PLUGGY_CADENCE`, …) and the mind's settings are read
  by the sim directly. The ingest secret stays `$PLUGGYWORLD_TOKEN` and the
  API keys stay in the environment, never flags, because a flag is visible in
  `ps`. Anything passed to the container is appended after the derived
  flags, so `docker run <image> --rate 2.0` still wins.

**This repo owns the image; the website repo owns the deployment.** The
`sim:` service lives in `rooftop-robotics/compose.yaml` — one copy, not a
snippet here that drifts from it. It builds from `context: ../pluggybot`
(the two repos side by side) behind a `sim` compose profile, so `docker
compose up` still works for someone who only has the website. What it
encodes that matters from this side: `/var/lib/pluggybot` is a named volume
because boards, the ledger, the task board, the journal and the thought
files are **world** state, and `restart: unless-stopped` starts the next
process when one ends — which since #345 carries on from where the last one
stopped (below) rather than from the start pose. The operator's switch is
NOT on it (#562): `mode.json` is on a volume of its own, `pluggy_switch`,
the website's to write, mounted read-only here at `/var/lib/pluggy-switch`
(`$PLUGGY_MODE_FILE`), and the website mounts nothing else of the sim's. It
writes the switch on a schedule too, the hours an admin's setting on the
site's controls page: weekends as decided, paused in between, from when an
admin turns it on (Observatory.md's period says since when). It serves the
humanoid
pair (`$PLUGGY_BODY`, #559's stage 4) on `--pack hosting` (the humanoid's
real pack, `humanoid.world.PACK_WH`, 777.6 Wh) rather than the demo cell,
which flattens fast; the low-battery reserve is deliberately *not* scaled
with the pack — it is the absolute energy needed to reach the station, a
property of the floor plan (`humanoid.world.RESERVE_WH`, 19.5 Wh). Which
arm the served world flies is `$PLUGGY_ARM` / `$PLUGGY_ORIGIN`:
`autonomous`, both robots, `unseeded` (issue #206; the argument is
Evaluation.md §2). Which senses feed the robots and which head they wear is
`$PLUGGY_SENSORS` / `$PLUGGY_HEAD` (`--sensors` / `--head`, #837), read by
`serve.py` itself as `$PLUGGY_BODY` is: unset, the LIDAR's stack on the
LIDAR's head, as served; either one naming the cameras alone is the whole
camera stack (the cameras' senses on the LIDAR's head are an instrument's mix,
had only by naming both), and a camera head fed by the LIDAR or a name nobody
built is refused at start. The header's `build`
says `sensors` and `head` only off the LIDAR's, and under the camera head
the stream names that head's scene (`home_humanoid_cameras_pair`, a fixture
in `protocol/`), which the site draws only from a copy of its own. A save of the other stack restores as a
changed world does (`continuation.SENSES_CHANGED`); one of the other head,
by its fingerprint.

The error their depth cameras are simulated with is `$PLUGGY_D435` (`--d435`,
#837): unset, the part as built, as served; `datasheet`, our setting off the
D435's datasheet, the first robot's camera reading long and the second's
short; `datasheet-`, the reverse. An instrument's preset is refused at start,
and so is either datasheet name on the LIDAR's senses (going back to the
LIDAR takes `$PLUGGY_D435` out with the other two, or the sim does not
start). The header's `build`
says `d435` only off the part. A save names each robot's unit where it is not
the part's, and one met by another unit restores as a save of other senses
does (`SENSES_CHANGED` again): the depth bias a robot learnt from the walls is
that unit's, and `datasheet` changed to `datasheet-` would start it with the
wrong sign, held as sure.

## A restart is a continuation (issue #345)

The served process ends for four reasons: a deploy, a crash, an out-of-memory
kill, and the `PLUGGY_MAX_SIM_TIME` ceiling (3600 sim s in compose, so every
hour). The ceiling ends each robot's day between its errands, and a charge
where it stands, its plug left in (#654: run to full, up to 85 minutes, one
stood the other `DONE` for 13-23 % of the pair's time). The next process's
robot is told its charge was cut and that its plug is still in, and its mind
decides (`charging` true at its first turn, the pack filling meanwhile): a
`charge` goes straight on with no walk, anything else that moves the body
takes the plug out by hand first, and nothing that stands still touches it
until the pack is full. A robot
whose day ends first holds as one waiting for work does, its senses on (#593).
Until #345 each new process built the world from its XML: both robots
at their spawn poses on a full pack, both maps empty, every module back on
its bay, and the job in hand failed. The volume kept what the robots had
WRITTEN and nothing they had done, so the sixth quality's buffer was refilled
for free every hour, and the robots planned round it ("woke up in home with
the pack at 100%").

`$PLUGGY_WORLD_STATE` (`/var/lib/pluggybot/world.npz` in the image) holds the
rest, and `src/pluggybot/continuation.py` keeps it:

- **What is saved.** For the physics: every joint's position and velocity,
  the solver's warm start and every actuator's control, matched by NAME, plus
  the mocap mouse, the sim clock, which islands sleep (#779: each tree by its
  root body's name, `sleeping.kept`; a restore forwards with every tree awake
  and puts the sleep back) and where the last step began
  (`continuation.LastStep`). Per robot: its pack, its believed pose
  (its legs' reckoning, with its planted foot), its posture and its
  clocks, its policies' drivers (their steps and targets, and the gains
  they set in the model) and its reach, the station as its dock last saw
  it (#801: forgotten, a restored unplug looked afresh where the same
  charge in one process did not, and parted from it), the places it has
  found, the occupancy grid, the depth camera's layer and the walls it is
  kept off, and the sensors' noise generators. Also whether it is
  dead and since when, its survival and unminded clocks, its explore state,
  the errand it was in, and what it had queued. For the world: its
  activities (the mouse, the plates, the station, the counter's props, the
  pair's encounters) and the producer's schedule. The ledger, boards, task
  board, thoughts and tickets were already files and are not saved twice.
- **When.** Every `SAVE_EVERY_S` (60 sim s) on the last robot's step
  hooks, so a pair is saved after both robots' step, and once more when the
  run ends. A run ends at its budget or on
  SIGTERM/SIGINT; a signal only asks, and the next step boundary ends the
  day before the save. A crash is never saved: the next process carries on
  from the last minute's save. The ledger, the boards and the task board
  are written on every event and are not rewound, so a job paid in that
  minute stays paid.
- **What holds a save off** (`Keeper.busy`): a robot getting up, stood up on
  that step, stepping aside, or with a hand out: what no file holds. ⚠ A hand
  LEFT OUT holds it off `HAND_OUT_S` (120 s) at most (`Keeper._left_out`). A
  program that ends at a failed step leaves its hand where it was until its
  robot's next walk or `withdraw`: 15 of 350 did in eight two-hour test runs
  of the pair, for 35 s to 55 minutes, with no save of either robot's world,
  so a crash, or a deploy's stop in a pause, would have brought both back
  from before it. Such a save is one a run's end always took. Flown through
  its file, a hand left out empty and one with the table's cup in it, the
  restored world went on as the one that ran on did, to the bit, the next
  walk bringing the hand home. ⚠ The cup comes back in the hand while its job
  is open; one whose offer lapsed in the hand is put away at the board's next
  sweep, as it would be once the hand let go. A program still running, the
  other robot part-way through anything but a hand left out, and a station's
  plug in a hand hold every save off as long as they last, the plug read for
  `PART_WAY_LEFT_S` running first, for a pad flickers off it.
- **A stop while paused** (#594). A paused world blocks inside its step
  hook and steps nothing, so the keeper's hook never ran: a deploy's
  SIGTERM was never honoured, Docker killed the process unsaved, and its
  restore counted as one that died. On 2026-11-01 three restarts while
  paused each restored t=401,163, and the fourth start began the world
  again at t=0. Now a stop ends the pause within a slice, no pause begins
  after one, and the world stops at that step, without stepping on to wait
  out a body mid-move. The run's end (`Keeper.finish`) saves it, unless a
  living body was mid-move: then it saves nothing, the last save stands,
  and the restore `load` counted for this process is given back
  (`continuation.uncount`), for a clean stop is no crash. Every other end
  saves as it always did, whatever a body is doing: skipped for `busy`, an
  end inside a death -- mid get-up until the stand-up, 300 s -- brought the
  robot back from before its fall, alive.
- **A stop waits for a living body mid-move 5 s at most** (#804). Docker
  kills the process 10 s (wall) after its SIGTERM (the site's compose sets
  no `stop_grace_period`), and a stop waited for a body mid-move however
  long it took: an arm kept out beside the other robot (#678) held one
  1,028 sim s, the process was killed unsaved, and the world came back from
  a save 540 s old. Now it waits `STOP_WAIT_S` (5 s) at most on the wall
  clock from the first ask (`Keeper.clock`), then stops at the next step no
  death or stand-up landed in (#749), and the run's end saves the world as
  it stands, as an end by the budget does. A robot lying dead is not waited
  for at all, as in a pause: its legs are the get-up's until its stand-up,
  and nothing comes of the wait. Flown from such saves: a hand out
  mid-unplug came home as the next walk took the legs (from the bound's own
  save, both arms at rest 3.6-3.8 s after the restore), a get-up part-way
  went on as it would have (the same `stuck` death at the same instant),
  and a step aside 4.3 s in, saved by the bound, came back a robot
  standing where the save left it, the aside not kept and its walker asked
  nothing, as after a periodic save taken mid-walk -- no fall, and it went
  on to explore. The end after the stop took 0.19-0.50 s on the dev box (up to
  0.25 s of it the publisher's close, its sender polling every 0.25 s) and
  0.26 s on the deploy box, the save included; the rest of the 10 s is
  margin.
  ⚠ While an activity is part-way through what only a living robot's own
  routine finishes (`Activity.part_way`: a station's plug in a living
  robot's hand, off its pads), it waits on to `STOP_LAST_S` (8.5 s) and
  then stops UNSAVED, its count given back, as a paused world's stop
  mid-move does: restored with their plugs in their jaws, both robots
  carried them as a held piece (#682) for 440 s, both stations' cups
  empty. A plug is in a hand 6.3-6.7 s of an unplug or a plug-in. A dead
  robot's hand is not read, as its body is not waited for: a death on the
  floor holds off the periodic saves (its body mid get-up until its
  stand-up), so a stop it held unsaved would bring the world back from
  before the fall; saved, its plug comes back in its jaws, as a living
  robot's would. It is read at every step once a stop is asked, whatever
  the robots' arms are doing (a plug held by a hand the body read at ease
  would else be saved in its jaws), counted until `PART_WAY_LEFT_S` (0.1 s)
  after it last read so, for a pad flickers off the plug 2-18 ms at a time,
  and no stop is decided before it has read them that long, whatever it
  waits for: a first read in a flicker, at the ask or past the bound after
  a long stretch of the physics thread, would else be a let-go. A stop
  asked while paused reads none of it, and stops at its step. Said in the
  log as the signal lands: `world state: SIGTERM -- stopping at the next
  step with no living body mid-move, after 0.1 s and within 5 s (8.5 s
  while a plug is in a hand, then unsaved)`; as it stops waiting: `world
  state: SIGTERM -- stopping after 5.0 s mid-move (r2_pluggybot: a hand
  out)` (`, unsaved` after it, and each such activity's words in it, where
  it stopped unsaved), the exit line the same after `stopped by SIGTERM`,
  and every run's end that saves nothing (`Keeper.finish`), a failed save's
  too, `world state: not saved at the end -- <why>`; a crash and a second
  signal end as before, with their own exit lines (`vitals: exiting --
  KeyboardInterrupt` for a second signal). ⚠ The residual: a stop is read
  between physics steps, so one stretch of the physics thread longer than
  the margin -- a refused reach's search of every posture, 6-12 s -- still
  carries it past the kill, the last minute's save standing. A
  `stop_grace_period` in the site's compose would only add room (a longer
  bound, or margin over such a stretch); alone it cures nothing, for a wait
  held 1,028 s outlasts any grace period.
- **Put back.** `continuation.load` finds the save before the task board is
  built. Each lifecycle's `begin()` puts back the hand jobs' hidden draws --
  the counter's props', and the table's dishware and the shop's stock, set
  out again where its newest offer is still open (compiled put away; #560,
  #736) --
  (`restore_jobs`), then `continuation.restore` puts the bodies back, and
  last sets out a job's things whose newest offer the save never saw
  (below). The day routine opens without
  moving: no start pose, no spin. History says "the world restarted; I
  carried on from (x, y) with the pack at N%".
- **What a day says comes before its first step.** Where a robot is not put
  back (the three refusals below, a fresh start), the day opens with a look
  round, one turn of 6.3 s. Its History lines, its survival and unminded
  clocks, its jobs and its errands come BEFORE that look (`_day_routine`). A
  stop inside the look saves the world, and the next start carries on from
  it: said after the look, "could not put me back where I was" was never
  said, and the robot read "I carried on" over a map that was gone; and a
  start-over's clocks, 0 until the look was over, had its first death check
  kill a robot `unminded` in it. ⚠ So the served process waits for the site's
  first connection before the day (`serve.await_site`, 6 s at most, a stop
  ending it): what is queued before the stream opens is drained.
- **The last step is stepped again** (`continuation.replay`, #420). A running
  world's forward pass (its contacts, positions and sensors) is the one its
  last step began with, a step behind its `qpos`, and everything between two
  steps reads it. A restore that forwarded the saved instant instead parted
  wherever the walking policy decided on the first step back (one save in
  ten), and read a different contact list off the fork. The restore steps
  from where that step began and keeps the result only if it lands on the
  saved state bit for bit; otherwise (no step kept, an input changed after
  it) it forwards the saved instant, as before.
- **...and that step's bookkeeping done on it** (`Body.book_owed`, #749).
  The keeper saves inside a step's hooks, and a routine books the step
  after them when it resumes (`Navigator._after_step`: the walking look, the
  depth frame's fold, the scan). Saved on a step whose scan was due, the
  world came back with that scan untaken; the restored process took it a
  step late, and every scan after it, each scheduled off the last, so the
  belief, the map and the camera's layer parted from the world flown
  straight through -- about one keeper save in 50, and every one that fell
  on a charge's first step, the plug-in having taken no scan for 1.7 s.
  Every routine that books its steps now yields them through one door
  (`Navigator._booked_routine`), which says so; from the step's hooks until
  it is booked the step is owed, a stop thrown in at the yield leaving it
  owed (a run's end, a stop while paused), and the save keeps that per
  robot. The restore books it once the step is stepped again. A save from
  before it owes nothing and comes back as it always did. And no save is
  taken on a step a death or a stand-up landed in (`Keeper.landed`): a
  routine it lands in may be closed there, unbooked, once the hooks are
  done -- a procedure's verb on a death, a long routine on a stand-up --
  and saved, the restore would book a step the world never did; the keeper
  saves, or stops, a step later, and the routine closed there owes nothing
  (`Body.forgo_owed`), so a run's end right after it -- `Keeper.finish`
  saves whatever a body is doing, and is never deferred -- does not book it
  either. The keeper's own
  hook runs after every step hook, whenever one was hung
  (`Body.last_hooks`): hung among them, it saved before a hand job's watch,
  hung at the job's claim, had read the step.
- **Sim time continues.** Every absolute stamp keeps its meaning: the
  survival clock, the unminded clock, a dead robot's stand-up timer, an
  offer's deadline (the board loads without rebasing). `max_sim_time` is
  the RUN's budget from where it starts. The wire's `t` grows past 3600,
  which the site handles, since every new header resets its view.
- **The errand in flight ends**, because it was a generator. Its job stays
  the robot's: a procedure job stays claimed, its watch carried on from the
  readings the save kept (`jobWatches`). A claim held by a robot not in the
  new world goes back on offer, as does a job this world cannot do. And
  whatever else the day loop was inside ends too, a walk or the explore: the
  restore begins the loop again at its top, so a world saved mid-walk
  carries on into another day than the one flown straight through (#780;
  SimNotes, "A save in the middle of a walk").
- **An offer sets its prop out.** A hand job's prop goes back to rest on
  the counter, and the table's dishware out where its draw lays it, its
  hidden dynamics drawn afresh, when its job is offered (`_set_out_job`),
  except one a robot is touching; the dishware is put away again once no
  job holds the table (`_put_away_step`). With the world
  carried on, a failed attempt would otherwise leave it wherever it was
  dropped, for good. ⚠ So is one offered between the world's last save and
  a crash, as the world comes back (`set_out_unseen`, #610): the board saves
  at every change and the world every 60 sim s, so the world comes back from
  before the offer, and a drawer the last job left out stood out under it,
  a job paid for nothing. The save keeps the board's count (`boardSeq`),
  and a prop whose newest offer is numbered past it is the one set out. By
  the count, never the stamp: an offer stamped on the clock before a
  start-over reads as later than every save since. Where a robot stands in
  the way of what it sets down (the table's and the shop's, `in_the_way`)
  it is put away instead, and set out once the robot moves
  (`_set_out_held_back`); and so is an open offer's whose things the save
  had put away so (`placed_away`): `restore_jobs` sets them out live before the
  bodies come back, and left so they lay under the floor live, never put
  away nor set out (the offering's review, round 3). While it waits, its
  offer is shown to no robot and a take of it is refused, in History's
  words "its things are not set out while a robot stands where they go,
  and it cannot be taken until they are" (#802): left takeable, its
  sentence said its things were set out, and a robot that took it and
  walked to where they go held its own job's things away for as long as it
  stood there. No robot is told an offer is held back, nor that it is the
  one standing where its things go, as none is told the producer holds an
  offer back for it (`busy`): the offer can lapse unseen. A job a robot
  already held when the world stopped (taken between the last save and an
  end that saved nothing) stays its holder's, and its holder is told (#802's
  held half): as its day takes the job up again, History says "the things of
  the job t_N (kind) are not set out while a robot stands where they go";
  while they wait, its `heldTasks` entry says so (`heldBack`), its sentence
  saying they were set out at its offer; once they are set out, by the
  sweep, a later restore or a start-over, History says they "are set out
  now". Its own History, whichever robot's sweep set them out; never for a
  job its fall or its minutes ended. Its time runs on meanwhile, and it is
  not told whether the robot standing there is itself. What it was told is
  read back off its History (`_told_held_back`), which outlives a start-over
  where the save's kept state does not: "set out now" follows only a "not
  set out" that is the last of the two it heard, so a robot the sweep beat
  to it hears neither, and a word of either line changed at a release while
  its things wait reads the old line as never said: that holder is not told
  they are out. A true death, the one thing that makes a History row
  unread, fails the job first.
- **Another body in the same house** (#559: Luca and Rowan keep who they are
  in new bodies). A save of one body's world carries on in another body's
  world of the same house (`lifecycle.HOUSES`) as a changed world does,
  below: the clock, the deaths and the jobs, never the bodies or the maps --
  and the pack at the SHARE it was saved at, its size saved beside it
  (`capacityWh`): a quadruped at 40 % of 194 Wh wakes a humanoid at 40 % of
  778, never at 78 Wh -- the change of body's alone: the same body on
  another pack keeps its watt-hours. A save from before the size was kept is
  on the quadruped's served pack, the one world ever served. A job a robot
  held that the new world cannot do is back on offer, said in History
  (`_resume_jobs`). History says "the world restarted and could not put me
  back where I was (I have a new body since then)". Another house's save is
  refused.
- **Three refusals.** A world whose geometry changed (the `fingerprint` over
  bodies, joints and geoms) gets its
  clock, packs, deaths and jobs, but not its bodies or maps: the robots
  start from their start poses and are told why. A save of another
  `MAP_EPOCH` is refused the same way: the epoch is bumped by a change that
  finds the kept maps laid wrong (1, #425: the heading walked while the
  quadrupeds lay; 2, #476: both maps found askew again; 3, #476's fix, on
  maps laid askew without it) or laid by a rule that is no longer the map's
  (4, #581's stage 2: laid from one plane over the fences, they held every
  fence as floor), and the places found in them go with them. And a save
  restored `MAX_RESUMES` (3) times with no new save in between is not
  trusted again: the next start is a start-over (next bullet), and History
  says why. A file that cannot be read at all (empty, torn) is a fresh
  start too, at 0, never a crash. A grid that does not fit the build's is
  left empty and the robot explores again, where it stands.
- **A start-over keeps the clock** (#594; Ben's call, 2026-11-08). A save
  read and refused (put back `MAX_RESUMES` times, or another house's) begins
  the world again from its XML at the save's own `t`, and takes nothing else
  from it: the bodies, the maps, the activities, the producer's schedule and
  the robots' clocks start fresh (`continuation.start_over`), the world
  built on that clock (a fresh body rests only from it). Begun at 0, as
  on 10-27 (t=2,375,322) and 11-01 (t=401,163), every stamp the volume keeps
  stood in the clock's future: the desks' closes and the last line said
  (#594's items 1-2, fixed on their own). The board loads on that clock, its
  deadlines and claims as written but a claim never past it (one made in a
  run that died after the save), and its open jobs' things dated at it,
  where they were set out at rest (#659). The run's budget counts from it,
  the producer's first offer comes `firstAtS` after it, and History says
  "...; it started over, and its clock carried on". ⚠ COUNTED AS A RESTORE
  IS (`MAX_START_OVERS`, 3): a start-over counts itself into the file under
  its own world, and after three that died before their first save the next
  begins at 0: what killed them may be the clock itself, and only a save
  replaces the file. A clean stop that saves nothing gives its count back,
  as a restore's (`Keeper.finish`). A save whose clock cannot be read
  begins at 0 too, and History says "its clock went back to 0".
- **Parity.** `scripts/determinism_spike.py --resume-at T` flies a scripted
  day straight through, then the same day saved at the first idle pass of
  the loop past T and carried on in a new process. After the restore the two
  are IDENTICAL, in the state and in every look and scan: a look one day
  took and the other did not moves no joint, and at `--resume-at 300` the
  state was IDENTICAL while the restored robot looked at its first step
  (2026-11-11, below). The first check caught two defects. The sensors' noise
  generators were re-seeded, so the first scan painted a different map and
  the route parted 3 s later. And `Task.from_json` re-priced an open offer
  at its kind's generic figure, too dear for a pack at 88 % after every
  restart. On legs it caught two more (#420): the fresh forward pass above,
  and a robot saved between two failed returns of one tool made two returns
  the straight day never made. On the humanoid (#559), saved at the loop's
  first pass (t = 6.284 s, `--resume-at 1`) and carried on through its
  whole explore, IDENTICAL over 509 samples to t = 260 s; what it keeps is
  its drivers' steps and targets, the gains they set in the model, its
  senses' noise, its reach, its reckoning's planted foot and the walls its
  layer is kept off (`HumanoidMission.kept_state`), and never with a hand
  out (`Body.working`). ⚠ Its models of itself are state too
  (`SelfModel.kept_state`): the LIDAR's band (#581) is laid at the height
  and the waist's turn its odometry's model last read, and a look is placed
  through that model and a spot through the reach's, each posed again only
  at its loop's next tick. Built fresh, that save parted 18 ms after the
  restore from #581's band until 2026-11-11: the first band came before the
  odometry's tick, laid off the drawing's zero pose. So are its last look
  (unkept, a restored robot looked at its first step), the watch's camera
  clock and the IMU's last reading.
- **Cost.** About 50 ms of the physics thread per save on the rover's pair
  with both maps built, 1.3 MB on disk (zlib level 1; the default level 6
  cost 175 ms).

Not kept: a decision in flight, the mind's in-process context (it reads
History), a visitor message still in the inbox, an open `look`, and the
website's word on its renderer (the hub says it again on the next
connection, #357).

## When the process dies (issue #349)

A process can end without a word. A SIGKILL leaves no traceback and no
summary: the kernel's OOM killer sends one at the container's 2 GiB
`mem_limit`. So does a fatal signal inside MuJoCo or osmesa. Between
2026-09-24 11:47 and 2026-09-25 04:00 UTC seven served processes stopped
that way: every run on the observatory's `runs` list that ended before its
hour, three on `42f4a11` and four on `a803c83`. Two of them were sampled
once a minute (`docker stats`). Each ran away at 115–120 MiB a minute from
about 1 GiB, with neither robot deciding anything, and died at 1.89 and
1.95 GiB. One of them had grown ~2.7 MiB a minute at rest for 39 minutes
before that.

So `serve.py`'s `main()` runs a watchdog (`telemetry/vitals.py`), and the
log carries:

- **`vitals: rss 843 MiB (+0.3 MiB/min), peak 843 MiB, t=1234.5 s`** once a
  wall minute: resident memory, its rate, and the sim clock. A runaway
  that has stopped the world shows as `t` standing still.
- **`vitals: RUNAWAY -- ...`** when the rate has run over 50 MiB a minute
  for two samples in a row. The first five samples of the world being
  built or running are a warm-up (the build and the carry-on: the grown
  world took a fresh process from 173 MiB to 1.3 GB over four minutes). A
  sample whose `t` stood still, its memory no faster than the rate, is a
  paused world's, and the warm-up does not count it. `tracemalloc` starts, and every thread's
  stack follows
  (`faulthandler`; Python 3.13+ names the threads, and the image's 3.12
  prints their ids). 20 s later tracing stops and the allocations made
  since and still held are listed: the twelve largest, eight frames each,
  newest frame first. Then the stacks again. This happens **once per
  episode**: another report needs two calm minutes first. A process that
  ends inside those 20 s builds the report on its way out.
- **`Fatal Python error: ...`** and every thread's stack on a segfault or
  an abort.
- **`vitals: exiting -- <why>`** when the process ends by any path Python
  sees: the run ended, `stopped by SIGTERM` (a deploy) -- `stopped by
  SIGTERM after 5.0 s mid-move (r2_pluggybot: a hand out)` where the stop
  stopped waiting for a living body mid-move (#804, "A restart is a
  continuation"), an exception
  (named, with its traceback after the line), a second signal. **A process
  with no such line was killed.** If its last `vitals: rss` lines were
  climbing, the kill was at the memory cap.

Read it off the box: `ssh netcup docker logs rooftop-prod-sim-1 2>&1 | grep
-A250 'vitals: RUNAWAY'`. The log covers the current container only, and
a deploy (a push to pluggybot's `main`) replaces the container: read it
before the next one.

Why the numbers are what they are:

- **50 MiB a minute, not 30.** At rest, the busiest minutes on record read
  +23 and +20 back to back (`3518953`, 2026-09-25). A threshold of 30
  clears them by 1.3×. 50 sits about 2× from them and 2× from the
  runaway's 115.
- **A warm-up of five samples.** The house before #560 took the
  process from 212 to 788 MiB in its first minute, and three samples
  covered a slower box. The deployed process of 2026-11-12 19:17 UTC grew
  from 173 MiB to 1.3 GB over four minutes, its world running from its
  second sample on, most of the rest its cameras' four renderers built at
  their first looks (before #713), and a warm-up of three set the alarm off
  with 4.6 MiB new at the onset. Five judges nothing until the sixth
  sample: a load of up to five minutes passes, the world and the cameras'
  renderer built once it is, a runaway that begins once the world is
  loaded is reported at its second minute, and one from boot six minutes in
  at the earliest.
- **A paused world's samples are not counted.** A process started into a
  pause builds its world, stops at its first step, and builds at the wake
  what a fresh process builds in its first minutes. That made three false
  alarms (2026-11-12 17:01, 11-14 16:01 and 11-15 08:46 UTC). Each process
  had sat at 280-320 MiB with its clock standing, then grown 540-640 MiB in
  its first full minute awake. A pause mid-run keeps what was built (1450
  MiB for 13.6 hours from 2026-11-12 21:00 UTC), so a wake is no warm-up.
  A pause is told by its memory as well as its clock: the paused process
  still grew by up to +10 MiB a minute, and a clock standing with memory
  over the rate is no pause, so a runaway that stops the world is still
  judged.
- **Two samples.** A runaway is reported at its second minute over the
  rate: at the 115 MiB a minute of the deaths of 2026-09-24, about 230 MiB
  in, where those died 7-9 minutes in. One faster than about 250 MiB a
  minute from the pair's ~1.5 GB of 2026-11-14 reached the 2 GiB cap
  before its second sample; with #713's 640 MiB off it (measured off the
  box, its steady state there not yet read), about 570. A step is one
  minute over the rate, and the steps a served process made after its
  warm-up were its cameras' renderers: each of a robot's two cameras (the
  colour imager and the navigation camera) built one of its own at its
  first look, about 210 MiB under osmesa, and a robot that began a process
  charging built both on its first walk, a minute apart (2026-11-14
  17:32-17:33 UTC: +207 and +239, then flat), which two samples read as a
  runaway. Its trace held 4.0 MiB: `tracemalloc` sees only the renderer's
  own arrays. Since #713 the four cameras draw through one renderer, and
  `serve.py` builds it at boot, once the world is built
  (`Body.build_cameras`): measured on the served pair under osmesa, +257
  MiB there in 0.3 s (the renderer, the AprilTag detector and the
  process's first GL context), then a camera's first look +22 at most (its
  first picture; a navigation camera's +10, all four's +42), where the
  first camera's first look had cost 278.
- **Tracing starts at the onset, never at boot.** MEASURED on 2026-09-25,
  with the pair free-running on the dev machine (EGL, Python 3.14; the
  image runs 3.12), four interleaved runs, per wall minute after start-up:
  45 sim-seconds untraced, and 7.8 traced from boot with eight frames.
  That is 5.8× slower. On a box where the pair only just holds 1×, tracing
  from boot would leave no served world. A runaway that is still growing
  grows in whatever it traces from the onset on.
- **20 s of tracing, stopped before the report is built.** The pair runs
  ~6× slower while anything is traced, and the pacer catches up
  afterwards. Built with tracing still on, the report traced itself: 3 s
  per million live traces against 0.14–0.22 s off (3.14 and 3.12,
  MEASURED). A small-object leak's report took 3.9 s the first way and
  0.3 s the second.
- **The meter.** The thresholds were read off `docker stats` (the
  container's cgroup) and the watchdog reads the process's resident
  memory. In a local flight of the served image they rose together, +60
  and +61 MiB over five minutes, a constant ~100 MiB apart (shared
  libraries count in one and not the other).

What it cannot see: memory that C allocates for itself (MuJoCo, osmesa, a
C extension's own `malloc`) is not traced; numpy's arrays are. A report
whose traced total is small against the `rss` growth is that answer, and
the stacks still say what every thread was doing.

The hourly ceiling (`PLUGGY_MAX_SIM_TIME`, #345) is decided afterwards,
off these lines, once the fix for what they find is deployed.

## A world of one's own (user control, issue #530)

A person writes a procedure in the robot's own language on the site
(`/experiments/pluggyworld/attempts`), and the humanoid flies it as ONE attempt
of the attempt kit's task -- chest k's lid at the counter
(`evaluation.attempts`, `evaluation.counter`) -- graded by the same door as
the robot's attempts, and watched live. Never Luca or Rowan: every action
of a mind comes from its LLM, and the served world's stream (and so the
observatory) carries none of it. Shapes are protocol/README.md's ("a world
of one's own").

- **`session/host.py`** -- the SESSION HOST, a second process of the
  serving image (`python -m pluggybot.session.host`; the site's compose
  runs it as `session`). It dials OUT to `/api/pluggyworld/sessions/host`
  with the sim's secret, as the sim and the eye do, and says `hello` on
  every connect: its build, the task, the job as the robot is told it, and
  `mind.practice`'s language and body sections byte for byte -- the site's
  reference is generated from them, so a person and the robot read one
  text -- with what they list as data (`index`), which the site's guide for
  people is checked against (rooftop #441). A `run` is checked against the
  language first: refused, every reason at once, and nothing built; else
  handed to a child. A person's source is the language's as the robot's
  is (since #560: up to 3,000 characters, `sourceChars`, its defs calling
  each other, the first the one that runs), and a session has no library:
  a call names a def of the same source. ONE RUN AT A
  TIME: a second is `busy`; a `cancel` stops a run only when it names its
  session AND attempt (a late one for the run before stops nothing); a
  child past `CHILD_S` (600 wall s) is stopped, and a child that would not
  start is the run's `failed`, never a dropped connection. A run is
  `graded` when its child wrote its verdict to the file the host named,
  whatever ended the process after; `ended` carries that verdict too, the
  backstop for a stream that lost its last message. A dropped connection
  drops nothing in flight, and a refused handshake (the site answering 503
  while it restarts, or 401) is only "no connection now": the child streams
  on its own path and is watched meanwhile (`CHILD_S` too), the next
  `hello` says what is running, and an ending not yet said follows it.
- **`session/attempt.py`** -- a run's CHILD PROCESS (`python -m
  pluggybot.session.attempt`, a fresh one a run: a world dropped in a
  reused process is held until the cycle collector runs, #469). The job
  comes on stdin and the seat's OWN token in its environment
  (`PLUGGY_SESSION_TOKEN`) -- ⚠ never the shared secret, nor any variable
  named like a credential, which the host leaves out of a child's
  environment. It builds the set-out, opens the stream to the seat's own
  path (`/api/pluggyworld/sessions/<id>/ingest`) and waits for it to open
  -- its drain behind it, so nothing the run says is drained -- before it
  flies, flies the procedure at real time and grades it. Then, BEFORE the
  stream's last word: its word to the host (the verdict, in the file the
  host named; never stdout, which the container's log shares with MuJoCo's
  warnings) and the row to `$PLUGGY_SESSION_RECORD/rows.jsonl` (`process:
  person`, `tokens` a measured 0, the source and the seat beside it), so a
  cancel or a kill as its stream closes keeps both. The verdict waits for
  room in the stream's queue, and one dropped all the same is said on
  stderr. A try its limit cut keeps its run as it stood
  (`lang.run_procedure_routine(into=)`). The same `fly` writes the fixture
  recording (`scripts/attempts.py --record`).
- **`session/wire.py`** -- every message the stream and the host say,
  pure, and the depth picture's sampler.

What a page shows of the robot's senses is read on STREAMS OF THE
WATCHER'S OWN: a hand's place off a joint sense and a model of itself that
are the watcher's (`Body.hand_watched`), the depth off a camera of its own
(`Body.depth_watched`); everything else a procedure can `read` is what the
body has already measured -- a force, a gripper's word, a verb's report.
⚠ The flight's own `hand_at` draws on its joints' noise stream, and a
watched flight read through it ended 1.9 mm from the unwatched one;
through the watcher's own, bit for bit the same, its own depth camera
having drawn the same noise (`tests/test_session.py`).

**Where it runs (Ben, 2026-10-21): on the deploy box, admins only, one
seat.** The site's session hub holds one seat; a seat with nothing run for
fifteen minutes frees itself. The compose service CAPS the host and its
child at one CPU's worth (`cpus: "1.0"`) -- a cap, never a pinned or a
reserved core: a run competes with the served pair for the box's cores and
can still eat into the pair's margin over real time (~1.6x, below).
MEASURED on the dev box, one pinned core, osmesa, a watched attempt of 15
verbs (5 tag sightings) flew 13.6 sim s in 11.2 wall s, **1.22x real
time**, so a run
paced at 1x keeps up there with a little margin; a slower core, or a
procedure heavy in `measure` (an 848 x 480 cloud a frame), plays slower
than real time rather than breaking -- the grade is on sim time.
Re-measure on the box with the pair running before more than one person
may hold a seat.

## Measured

The constraint the Dockerfile relies on: **osmesa software rendering carries
the served world near 1× real time, and one physics thread is the ceiling**
— a pair is one loop, so more cores do not move it, and the site's
pace-following clock plays a slow world slow rather than breaking.
Re-measure with `--free-run` on the box that will serve, with nothing else
running: a full-suite `pytest` on the same box once turned a paced 1× run
into 0.71×. Two lessons from the rover's served pair (rooftop-media-2026
#296; SimNotes has both) bind any body: the tag camera renders WITHOUT
SHADOWS (a home frame cost 1113 ms with its sixteen shadow-casting lights
and 32 ms without), and the contact list is read as an array, never walked
struct by struct (half the physics thread, once).

**A served day, and the core that would carry it** (issue #385, 2026-09-27;
SimNotes, "The served sim's speed"). `--pair --free-run` on the deploy box
over a scripted day, streaming to `ws_sink.py`: the rover's pair ran
**1.14×** after #385, and the quadruped pair ~1.1× (~1.78× on a rented
**AMD EPYC 4564P** core). #377 had asked for 1.3× over a day; **Ben decided
(2026-09-27) to stay on this box**. The humanoid pair serves there at
**1.62× and 1.65×** (#559; SimNotes, "The humanoid pair served"). The
measuring kit is the throwaway container the box runs beside the live
world: `docker run --rm
--cpus 2 --memory 3g -e MUJOCO_GL=osmesa -e OPENBLAS_NUM_THREADS=1 -e
PYTHONPATH=/w/src -v <tree>:/w -w /w --entrypoint sh rooftop-prod-sim`, a
`ws_sink.py` in the background, then `serve.py` as above.
