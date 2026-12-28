# The wire (`src/pluggybot/telemetry/`; docs/Webserver.md and `protocol/README.md`)

The rules for the stream, its header and recordings, the generated protocol
fixtures and the served process's vitals (#807; the root `CLAUDE.md` says how
this file loads). The site reads all of it: a change here is a two-repo event.

## The stream

- **The header says which build produced the stream** (issue #132;
  `evaluation.identity.build_identity`): the `build` block carries the commit,
  the data files' and world's hashes, the arm, the mind, the pack and the body;
  only `serve.py` supplies one. ⚠ `build.model` is the MIND, the top-level
  `model` is the WORLD. ⚠ `self.build` on `FrameBuilder` is its METHOD (the
  identity is `self.identity`). The commit is baked (the root's serving image).
- **A recording carries the robot's map**: `GridSampler` is shared; a RECORDING
  skips a repeated image and writes at 0.2 Hz, the LIVE stream does neither
  (the hub caches the newest grid for late joiners). ⚠ Row 0 of the PNG is the
  `y_min` edge (`tests/test_telemetry.py`). **Goals are streamed**: one `goals`
  message on open (`steering` says whether an overseer reads them;
  Overseer.md).
- **A recording is a MIXED stream**: event lines ride between frames; dispatch
  on `type`, no `type` means frame, ignore a type you do not know. Ink is NEVER
  MuJoCo geometry — a stroke is a `draw` event, painted in the browser (no
  robot draws since the quadruped's pen went, #559); board state
  (`home/boards.py`) is world state. **The `tasks` block is the one wire block
  that is not a per-key delta**: present means COMPLETE; the header advertises
  `taskKinds`, not ids.
- **Two-repo vocabularies**: `telemetry.protocol.VISUAL_HINTS` (the sidecar's
  `visualHints`; `scene_dict` raises on anything else), `BUILDINGS` (a room's
  `building`), `PLATE_PURPOSES` (`scene.plates[name].purpose`, a glyph for
  visitors, never a colour in the sim). Adding a name is additive, renaming
  breaks both repos (the LCD's screen vocabularies went with it, #559). NEVER
  encode hints as geom colours: the cameras render rgba.
- **The wire keys everything by the robot's ROOT** (issue #167;
  protocol/README.md "a second robot on the stream"): `HubLifecycle.root` on
  every event; `ThoughtFiles(robot=)`, `Metabolism(robot=)`; `ledger.Account`
  is ONE robot's view of a shared `Ledger`; `protocol.robot_roots(model)` lists
  the robots and `body_census(model, root)` is per root; `FrameBuilder` walks a
  `StreamRobot` per robot (the kwargs are the first, `others=` the rest) and
  EVERYTHING a robot has rides `robots[<root>]`, with one `goals`, `thought`
  set and `grid` per robot (protocol 0.20.0; `grid_samplers`).
  `pair.record_pair` records under the PAIR world's name
  (`robot.pair_model_name`). `serve.py --pair` serves both through ONE
  publisher; a reach-in's `robot` picks its inbox (absent means the primary);
  the operator switch is the primary's.

## Protocol fixtures

- **Protocol fixtures are GENERATED** (`protocol/`; a replayer picks its
  scene off the `model` header): the scenes of the SERVED pair's house,
  `home_humanoid` and `home_humanoid_pair` (#559's stage 4; + tag textures,
  and each station's rope as a `cables` entry), and the same two with the
  camera head on (`home_humanoid_cameras`, `home_humanoid_cameras_pair`,
  #837), `uv run python -m pluggybot.telemetry.scene --world home_humanoid
  [--pair] [--head cameras]` -- all four rerun after changing ANY geometry in
  that world -- and the pair's recording,
  `MUJOCO_GL=osmesa scripts/two_robots.py --world home_humanoid --fast --pack
  demo --near-field --errands none,none --battery 0.38,0.62 --max-sim-time
  600 --record protocol/telemetry.home_humanoid_pair.jsonl.gz` (the first
  plugs in at its station and charges while the other explores, then the
  other, waiting for the station; ⚠ ITS CHARGES ARE SIZED TO THE TEST PACK:
  the second must cross the 19.5 Wh reserve before its explore's budget ends,
  or it never charges -- at 50 Wh from 90 % it did not -- so its day runs
  past the budget, a demo's charge never cut, to ~760 s; ⚠ on osmesa, the
  deployed box's rasteriser: on a GPU's the cameras see otherwise and the day
  goes otherwise, #596): NO `--metabolism` there, and no `--tasks`, so no
  fixture carries a job. The quadrupeds' (`home_quad`, `home_quad_pair`,
  `home_quad_chest`) went with them in #559's stage 5; the site keeps its
  copies, frozen at `quadruped-final`. The humanoid's `home_humanoid_counter`
  scene and recording (#530) are `scripts/attempts.py --body humanoid
  --record protocol/telemetry.home_humanoid_counter.jsonl.gz`'s: the
  reference at chest 0 as a session streams it -- rerun after changing the
  house, the humanoid, the counter's set-out or the session's stream. Format
  and versioning rules are in `protocol/README.md`; a `protocolVersion` bump
  is a deliberate two-repo event.

## The served process's vitals

- **The served process watches its own memory and says why it ended**
  (issue #349; `telemetry/vitals.py`, Webserver.md "When the process
  dies"): a `vitals: rss` line every wall minute; at a RUNAWAY
  (`RUNAWAY_MB_PER_MIN` 50 for TWO samples, after a warm-up of five that
  NO PAUSED SAMPLE counts; ⚠ a served process builds its cameras' one
  renderer AT BOOT, `Body.build_cameras`, 257 MiB inside the warm-up:
  built at a first look it was a step, and two built a minute apart read
  as a runaway, #713) every thread's stack, then the largest allocations
  `TRACE_S` later; every end Python sees prints `vitals: exiting --
  <why>`, so a process with no such line was killed. `RunawayRule` is pure
  and pinned with made-up series (`tests/test_vitals.py`). ⚠ `tracemalloc`
  starts at the ONSET, never at boot (the pair ran 5.8× slower), and STOPS
  at the snapshot, in a `finally`.
