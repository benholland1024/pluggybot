# The PluggyWorld wire protocol — canonical fixtures

This directory is the data contract between pluggybot (the producer) and
the `rooftop-robotics` website (the consumer). The website repo vendors
copies of these files into its test fixtures and never imports pluggybot
code; both repos' tests run against the same recorded artifacts. Design
doc: `rooftop-robotics/docs/pluggyworld.md`, § "The scene protocol" and
§ "Repo topology"; the website-side spec lives with its protocol issue.

**Versioning.** Every artifact carries `protocolVersion`
(`pluggybot.telemetry.protocol.PROTOCOL_VERSION`, currently `0.21.0`).
Bumping it is a deliberate two-repo event: change the shape, bump the
version, regenerate these fixtures, and re-vendor them in the website repo.
`tests/test_telemetry.py` fails if the committed fixtures drift from the
committed world or the committed version.

**Regenerating the fixtures.** One scene per world and one recording, the
served pair's, the site's default (the camera head's worlds have scenes and
no recording); a replayer picks its scene off the header's `model`. The humanoids' house, served since #559's stage 4:

```sh
MUJOCO_GL=egl uv run python -m pluggybot.telemetry.scene --world home_humanoid
MUJOCO_GL=egl uv run python -m pluggybot.telemetry.scene --world home_humanoid --pair
MUJOCO_GL=egl uv run python -m pluggybot.telemetry.scene --world home_humanoid --head cameras
MUJOCO_GL=egl uv run python -m pluggybot.telemetry.scene --world home_humanoid --pair --head cameras
MUJOCO_GL=osmesa uv run python scripts/two_robots.py --world home_humanoid --fast --pack demo \
  --near-field --errands none,none --battery 0.38,0.62 --max-sim-time 600 \
  --record protocol/telemetry.home_humanoid_pair.jsonl.gz
```

⚠ **The recording is flown on osmesa**, the deployed box's rasteriser
(llvmpipe): what the cameras see moves the walks, and on a GPU's the same
day goes otherwise (pluggybot #596).

The quadrupeds' scenes and recordings (`home_quad`, `home_quad_pair`,
`home_quad_chest`) went with them in #559's stage 5; the site keeps its
vendored copies, frozen at `quadruped-final`.

⚠ **The recording is the deployed period's shape.** `--tasks`, `--metabolism`
and `--near-field` are each off by default, so a recording made without one
carries no `tasks` / `metabolism` block or `heightmap` lines, and the website
has nothing to build its markers, its hunger gauge or its floor map against.
The committed pair recording is #559's period with no job on it —
`--near-field`, no offers and no upkeep, so `taskKinds` and
`hungerStates` are empty; a recording for a period that runs offers or
upkeep takes those flags too.

⚠ **A recording with ink takes two passes.** A `board_snapshot` is only
emitted for a board already carrying ink when the stream opens, so lay the
ink first against a `--boards` state file, then record against the same
file. The committed recording has none: no robot in it draws.

**A pair world is a world of its own** (0.20.0, issue #167): `<model>_pair`
is the world with the second robot attached where the pair starts it, and a
replayer treats it like any other world -- one scene, one recording, keyed
by that name (`pluggybot.robot.pair_model_name`). The served world is the
pair, `home_humanoid_pair` (`home_quad_pair` until #559's stage 4).

### 0.21.0, additive: which senses and which head (`build.sensors`, `build.head`, pluggybot #837)

`serve.py` can serve the robots on their cameras in place of the LIDAR
(`--sensors` / `$PLUGGY_SENSORS`) and wearing the camera head
(`--head` / `$PLUGGY_HEAD`). Nothing deployed does yet. On the wire:

- **`build.sensors`**: `cameras` where no LIDAR reading reaches anything
  the robot does. **`build.head`**: `cameras` where the robots wear two
  colour cameras in the LIDAR's place. ⚠ **Each is ABSENT under the
  LIDAR's**, as `rung` is absent where there is no ladder, so every stream
  so far reads as it did.
- **Under the camera head the header's `model` names that head's world**:
  `home_humanoid_cameras_pair` (`home_humanoid_cameras` for one robot;
  `telemetry.scene.head_model_name`). The robots' body lists are the camera
  head's (no `lidar_mount`), so the LIDAR head's scene would not match them.
  Both scenes are fixtures here, `scene.home_humanoid_cameras.json` and
  `scene.home_humanoid_cameras_pair.json`. ⚠ The site draws such a world only
  from copies of its own: vendor them before a camera head is served, and
  again whenever they change.
  The cameras' senses on the LIDAR's head keep `home_humanoid_pair`.

No bump: the fields are new and optional, and the default's header is
today's.

**`build.d435`**, on the same terms: the error the robots' depth cameras were
simulated with (`--d435` / `$PLUGGY_D435`), `datasheet` or `datasheet-`.
⚠ **ABSENT for the part as built**, so a stream without it says that, or a
sim older than the field. The site reads the fields of `build` it names and
drops the rest, this one among them, until it takes it up.

### 0.21.0, additive: a kind offered, and the shop's checkout in the served house (pluggybot #764's stage 1)

The served house's rotation offers one more kind (Ben's word of
2026-12-13): `check_out`, the shop's checkout -- a candle and a picture
frame each read once at the scanner and set upright on the bagging mat
(its target `shop_checkout`, its `targetKind` `checkout`, a target no other
kind shares). A page may draw its offer as it draws any hand job's.
`taskKinds` names `check_out` (every kind the producer knows); the
practice's check, `checkout`, is a row of `challenges.json` and no kind.

- **The checkout is in the served house**: its activity, `shop_checkout`,
  in the header's `activities` and in every frame's, with one flag, `lines`
  (the register's lines for the sale: every code its scanner read since an
  offer set the items out; a robot's own reading, `register.lines`, counts
  from the job's take once it is taken, so the two part where a code was
  read before it); three static bodies, `checkout_scanner`,
  `checkout_tag87` and `checkout_tag88`; and three put away until an offer
  sets them out, as the place's dishware is, `checkout_mat`,
  `checkout_candle` and `checkout_frame` -- in both served scenes
  (`scene.home_humanoid.json` 256 bodies, 456 visible geoms; the pair's 289
  and 530), with six more tag textures (`tagtex87` to `89`, `200` to
  `202`).

No bump: a kind, an activity and bodies are additive.

### 0.21.0, additive: two kinds offered, a table cleared's things and the loading zone's tags in the served house (pluggybot #757's and #761's stage 1)

The served house's rotation offers two more kinds (Ben's word of
2026-12-07): `clear_table`, table 0's place cleared after a meal into a
tray and a bin (its target `dining_table_0`, its `targetKind` `table`),
and `stock_shelf_far`, the shop's back shelf stocked from the cart in the
loading zone (its target `shop_shelf`, its `targetKind` `shelf`). A page
may draw either offer as it draws any hand job's. `taskKinds` does not
move here: it is every kind the producer knows, and it has named both
since pluggybot's release of 2026-12-07.

- **A table cleared's things are in the served house**, put away until an
  offer sets them out, as the place's dishware is: five bodies, `plate_2`,
  `can`, `napkin`, `tray` and `bin`, in both served scenes
  (`scene.home_humanoid.json` 250 bodies, 444 visible geoms; the pair's 283
  and 518), with five more tag textures (`tagtex94` to `96`, `98`, `99`).
- **The loading zone rack's two tags are in the served house**: two static
  bodies, `loading_tag85` and `loading_tag86`, and their textures
  (`tagtex85`, `86`).

No bump: kinds and bodies are additive.

### 0.21.0, additive: three kinds offered, and the shop's stock in the served house (pluggybot #682's stage C, #736's stage 1)

The served house's rotation offers three more kinds (Ben's word of
2026-11-30): `set_table_pass` and `set_table_shelf` (below: table 0's place
laid from its pieces on the pass or on the kitchen's shelf) and
`stock_shelf`, which `taskKinds` gains here: the shop's back shelf stocked
from its cart, its target `shop_shelf` and its `targetKind` `shelf`. A page
may draw a `stock_shelf` offer as it draws any hand job's.

- **The stock is in the served house**, put away until an offer sets it out,
  as the place's dishware is: four bodies, `stock_cart`, `shelf_labels`,
  `candle` and `frame`, in both served scenes (`scene.home_humanoid.json`
  243 bodies, 408 visible geoms; the pair's 276 and 482), with eight more
  tag textures (`tagtex76`, `77`, `79` to `84`), and their activity,
  `shop_shelf`, in the header's `activities` and each frame's.
- **An offer at the table carries its kind's own directions**:
  `params.directions` is one string, as ever, but the pass's and the
  kitchen shelf's say where their pieces wait (pluggybot's `places.json`,
  `byKind`); `set_table`'s are as they were.
- **The pair's recording is flown again** on a 50 Wh test pack
  (`humanoid.world.DEMO_WH`, 33 before: charged it funds the dearest job,
  the kitchen shelf's place, and the reserve both), its robots started at
  38 % and 62 % (0.22 and 0.9 before; from 90 % of the bigger pack the
  second never charged): the first plugs in at its station at 44 s and is
  charged at 334 s; the second goes to charge at 237 s, waits for the
  station, plugs in at 388 s and is charged at 710 s; the day ends at 759 s,
  15,264 lines where it was 11,612. Put away, the stock moves nothing of the
  day: flown beside the same fractions without it, only the stock's own
  bodies and activity differ.

No bump: a kind and bodies are additive.

### 0.21.0, additive: a refused call's status (`call.status`, `call.retryAfter`, pluggybot #790)

On 11-29 the HF router answered 429 to 99 decisions, and the wire carried
each as `fallback:offline` with no `call`: nobody had answered. A refusal is
a call now:

- **A `call` event for an `offline` decision a refusal answered**, at the
  same `t` and `robot` as its `DECIDE` line, as every `call` is. `provider`
  is null (nobody answered), `tokensIn` and `tokensOut` are null (nothing
  was counted), `cut` is false, and `route` is the refusal's own
  `x-inference-provider` header, null where it sent none.
- **`status`**: the refusal's HTTP status (`429`). An error a stream sent
  before any of its answer -- its exchange began `200` -- is its own error
  `code` where it carries one.
- **`retryAfter`**: its `Retry-After` header as sent (a string: seconds or
  a date), null where it sent none.
- Both ABSENT from every `call` an answer brought, as before.

```jsonc
{"type": "call", "t": 415233.9, "robot": "pluggybot", "source": "fallback:offline",
 "provider": null, "route": "openrouter", "tokensIn": null, "tokensOut": null,
 "cut": false, "wallS": 0.8, "status": 429, "retryAfter": "30"}
```

What the refusal said of whose limit it was, a limit a router stated and
the names of the headers it sent stay off the wire (`overseer.
CALL_OFF_WIRE`): the console's `DECIDE` line says the first two, a run's
end names the headers, and the run's `decisions[]` keeps all three. A dead
endpoint (no HTTP answer) still carries no `call`. The site's `call`
consumer (`callFrom`) files six fields and ignores the rest, so an
`offline` row gets the refusal's `wallS` and `cut: false`, and nothing of
`status`, until a column is added: a change in what the decision rows hold,
and docs/Observatory.md's period says how a reading tells a refusal's row
apart (its class, and a null `provider` beside a `wall_s`).

No bump: the fields are new and optional, and the event is the one every
consumer already files.

### 0.21.0, additive: a second task kind no world offers (`set_table_shelf`, pluggybot #682's stage C)

`taskKinds` (every kind the producer knows) gains `set_table_shelf`: table
0's place laid from its pieces set out on the restaurant kitchen's shelf,
on its third board, its target `dining_table_0` and its `targetKind`
`table`, graded as `set_table` is -- `set_table_pass`'s shape. No world's
cadence offers it, so no stream carries one; a page that ever sees one may
draw it as it draws `set_table`. The pieces it sets out are the place's own
(`dining_table_0`'s activity, the same four bodies), on the shelf, and
`<piece>Lifted` reads a piece over where it was set out, as it does for the
pass's. No geometry moves: the shelf and the dishware are the served
house's already, so no scene or recording moves either.

No bump: a kind is additive.

### 0.21.0, no new shape: a person's chat is their own, and the narration says neither whose nor what (rooftop-media-2026 #518)

Ben's call of 2026-11-17: a chat is like texting one robot. The website
shows each visitor only their own conversation with a robot, and the
`earlier` it sends with a message is that person's conversation alone
(their lines and the robot's answers to them, never another person's line
nor a `chat` line said to everyone): the shape is as it was.

What changes on the wire is the narration of an answer, which rides every
frame as `status` and is drawn under the portrait every viewer sees. It
said whose message it was and what the robot answered:

```jsonc
"status": "VISITOR message from ada -- replied: b is free now"   // before
"status": "VISITOR message answered: replied"                     // now
"status": "VISITOR message dropped: the inbox was full"           // a drop
```

The `visitor_reply` is unchanged: it carries `reply`, `from` and `id` for
the website to settle the person's row with. The website's hub relays it to
its viewers without those (`server/pluggyworld.ts`), as a cue that a chat
moved. ⚠ History's two lines of an exchange (*ada said: ...*, *replied to
ada: ...*, `record` events) are unchanged too, and say who said what to
every viewer: the robot's memory, which the prompt says everyone watching
can read. No bump.

### 0.21.0, additive: a `mode` message says what the robot hears now (`mode.accepts`, rooftop-media-2026 #518)

The header's `accepts` is what the run hears AT ITS CONNECT, narrowed by
the operator's switch then (`FrameBuilder.hears`), and a consumer narrows
it by each `mode` message but can never widen past it. So a link opened
while the switch said `paused` (the schedule's night, a deploy or a
reconnect into a pause) named no `message` for its whole life: at the wake
the robots woke and decided, and the site held every visitor's message
`pending` ("No robot is awake right now") until the next run's header. 6 of
the 8 messages delivered late from 2026-10-29 to 11-15 waited so, the
robots awake and deciding, each delivered within a second of the next run's
start; reproduced on a local site.

Every `mode` message the served process sends now carries `accepts`: what
the run was built to hear (the header's list before the switch narrows
it), narrowed by the mode the message announces, on the header's rule
(`telemetry.recorder.heard`).

```jsonc
{"type": "mode", "t": 162130.5, "robot": "pluggybot", "mode": "llm",
 "heldS": 0.0, "accepts": ["message", "rating", "reset_robot", ...]}
```

A consumer takes it as the list the run hears from then on, wider or
narrower, until the next `mode` or header; one older than the field reads
the message as it did. A `mode` with no `accepts` (a demo's recording, an
older sim) leaves the list as it was. ⚠ `serve.py`'s own recording
(`--record`) carries it on its `mode` lines and on its header (the run's
list before the switch narrows it), where it carried none before; a demo's
(`run_demo`) carries none on either. No bump: the field is additive, and
no committed fixture carries a switch.

### 0.21.0, additive: every fall a row (`fall`, pluggybot #707)

A fall was on the wire only as a frame's `posture` (`getting_up`) and in
the words of what it ended: a run's verb, a hand job, a death. One event
type is new:

- **`fall`**: per robot, one row for every fall its body's own watch
  counts (`Body.falls`: the humanoid's trunk 35 deg off the posture its
  legs hold and off upright both, or its pelvis sunk, the step its get-up
  takes the legs), sent
  as that get-up ENDS. Its fields:
  - `t` (as it ended), `fellT`, `seconds` (between them), `falls` (the
    body's count after this fall: the rows of one body count up by one, so
    a gap is a row missed);
  - `ended` (`FALL_ENDINGS`): `stood` (its get-up stood it again), `died`
    (its robot died first: `cause`, the death's), `reset` (a stand-up or a
    person's reset put it at its start first), `stuck` (where nothing dies,
    the run its get-up would have died in ended), `unfinished` (the run
    ended first: the row is that run's, as it left it -- a run's end saves
    the world mid get-up, and a next run that carries the get-up on writes
    the robot's line as it stands, never a second row);
  - `at`: where it fell and what it was doing, read the step it was
    counted, in a death's `at`'s shape -- `pose` (where it IS: the sim's own
    check) beside `believed`, `tilt`, `state`, `status`, `setpoints`,
    `errand` and `step` (the procedure, its line and its verb), the nearest
    `peer`;
  - `after` (`pose` and `believed` as it ended), `movedM` and `turnedDeg`
    (how far the get-up moved the BODY), `beliefMovedM` and
    `beliefTurnedDeg` (how far it moved the belief: a get-up holds the
    odometry, pluggybot #572), and `errorM` and `headingDeg` (the belief
    less the truth as it ended, as a `drift` row's);
  - `struggle`: which fall of one struggle this was, as the `stuck` clock
    counts one (a stand under `lifecycle.STOOD_AGAIN_S`, 5 s, between two
    get-ups is one struggle; this is that clock's own count, already running
    as the fall came): 1, 2, ...;
  - `told` (`FALL_TOLD`): what told the robot of it in History, as it told
    it -- `run` (the line of the run whose verb or ask it fell in, #671; a
    #58 program, which leaves no line, does not), `job` (a hand job's own
    line at the fall, or a `done`'s grade in its hold, #701), `aside` (the
    line of the step aside it ended, "I fell over"), `line` (its own
    History line, below), `death` (a `stuck` death's line, "fell and could
    not get up"); null where nothing did (a get-up a reset or a run's end
    cut short, a death for another cause).

  Nothing the robot is shown carries the truth. A fall nothing else told is
  ONE line of the robot's History once its get-up stands it, alive, and
  narrated (`status`): "I fell over and got up again 4 s later"
  (`lifecycle.FELL_LINE`). One another line told (`told` `run`, `job` or
  `aside`) is ONE line too as its get-up stands it, alive, the row's `told`
  unchanged (pluggybot #793): "I got up again 4 s after the fall"
  (`lifecycle.GOT_UP_LINE`).

  ```jsonc
  {"type": "fall", "robot": "pluggybot", "t": 94.944, "falls": 1,
   "fellT": 90.722, "seconds": 4.222, "ended": "stood", "struggle": 1,
   "told": "line",
   "at": {"t": 90.722, "pose": {"x": 4.572, "y": -4.691, "yawDeg": -40.5},
          "believed": {"x": 4.608, "y": -4.673, "yawDeg": -40.5},
          "tilt": {"deg": 23.9, "towardDeg": 22.4, "toward": "forward"},
          "state": "EXPLORE", "status": "EXPLORE: budget spent, stopping",
          "setpoints": {...}, "errand": null, "step": null},
   "after": {"pose": {"x": 4.418, "y": -4.766, "yawDeg": -106.7},
             "believed": {"x": 4.608, "y": -4.673, "yawDeg": -107.2}},
   "movedM": 0.171, "turnedDeg": -66.2, "beliefMovedM": 0.0,
   "beliefTurnedDeg": -66.6, "errorM": 0.212, "headingDeg": -0.5}
  ```

The summary of a run (`HubLifecycle.end`) carries every row as `falls`.
No bump: a new event type, which a consumer that does not know it ignores.
The committed recordings hold no fall, and were not flown again.

### 0.21.0, additive: a task kind no world offers (`set_table_pass`, pluggybot #682's stage C)

`taskKinds` (every kind the producer knows) gains `set_table_pass`: table
0's place laid from its pieces set out on the restaurant's pass, its target
`dining_table_0` and its `targetKind` `table`, graded as `set_table` is. No
world's cadence offers it, so no stream carries one; a page that ever sees
one may draw it as it draws `set_table`. The pieces it sets out are the
place's own (`dining_table_0`'s activity, the same four bodies), on the
pass's counter, and `<piece>Lifted` reads a piece over where it was set out
-- the pass's top or the table's -- as it always read one over the table's.

No bump: a kind is additive.

### 0.21.0, unchanged: the lab's plates flush with the floor too (pluggybot #684)

The lab's three pressure plates (`shock`, `feed`, `toy`), sprung pads 21 mm
proud whose edge the served walker stood on for good from a standstill, are
flush with the floor as the garden's is. What a consumer sees:

- **`lab_shock_plate`, `lab_feed_plate` and `lab_toy_plate` are
  `floor_plate`s**: ONE thin box of paint, static, colliding with nothing,
  drawn as the garden's is with its purpose's glyph. No world hints a
  `plate` now; the hint stays for the frozen worlds before.
- **They are no longer dynamic**: no frame carries their poses (the humanoid
  house's dynamic bodies 53, the pair's 86).
- **The `lab_cage` activity's flags** are as they were: `feed` and `toy`
  each true while what stands on its plate weighs 100 N or more, off again
  under 50 (the house's `shock` plate is switched off, its flag never lit).

No bump: no name or shape moved.

### 0.21.0, additive: the garden's plate flush with the floor (pluggybot #684)

The garden's pressure plate, a sprung pad 21 mm proud that tripped the
served walker, is flush with the floor: the floor's own square, read off the
load on it, its pad paint that nothing touches. What a consumer sees:

- **A hint, additive** (`VISUAL_HINTS`, `hints.json`): `floor_plate` -- ONE
  thin box standing on the floor (400 x 400 x 4 mm, over a ground's 2 mm
  paint), static, colliding with nothing. Draw it as a `plate` is drawn,
  its glyph inside the box for `scene.plates[name].purpose`; the garden's
  is `light`. (The lab's three followed: above.)
- **`garden_plate` is no longer dynamic**: the scene says so, and no frame
  carries its pose (the humanoid house's dynamic bodies 56, the robot's 33
  among them).
- **The `garden_light` activity's flags** are `state` and `pressed`; its
  `depressMm` is gone (a robot standing on the flush plate shifts tens of
  newtons a step, which no flag could carry sparsely).

No bump: a hint is additive, and a page with no art for one draws its box.

### 0.21.0, additive: a fall ends a procedure's run, and a death ends it at once (pluggybot #671)

A verb a robot falls in is ended the step its body's fall watch counts the
fall, and the run stops there, an `if`'s test or not; a verb its robot dies
in is ended the step it dies, and the run with it. What a consumer sees:

- **A run a death ended** closes with `outcome: "aborted"` and `stopped:
  "died"` (a new `stopped` token), WITH its count (`completed`, `total`)
  and no `failedAt`. A death used to leave the run going until the
  stand-up closed it 300 s later (`stopped: "stood_up"`, no count). A run
  a death ends no longer waits for that close, so `stood_up` is now the
  token of an errand a stand-up lands in only where no death came first;
  old records keep it.
- **A run a fall ended** is a failed step, as an untested verb that fell
  always was: `failedAt`, `failedLine` and `failedReason` (the verb's own
  words, "you fell on the way there, and let go", or "you fell" where it
  has none). Nothing new on the event; a session's `attempt` carries the
  run's record, whose step carries `fell: true`, and no test counted read
  false for it.
- **The session host's `hello`**: the language's text says a fall stops
  the procedure, in a test or not.

```jsonc
{"type": "procedure", "t": 211837.4, "robot": "pluggybot", "name": "lap",
 "outcome": "aborted", "completed": 2, "total": 3,
 "failedAt": null, "stopped": "died", "program": {...}}
```

No bump: one `stopped` token new, which a consumer shows as the token it
is until it has words for it.

### 0.21.0, additive: the table set built to be served (pluggybot #560)

The restaurant's first job, a place laid at the dining room's table 0, is
built into the served world and not yet offered (its reference has not met
its bar). What a consumer sees:

- **A hint, additive** (`VISUAL_HINTS`, `hints.json`): `dining_table` --
  MANY boxes, a RESKIN: a top (the one flat box, 3 cm thick, its upper face
  0.72 m up) and four legs (5 cm square, from the floor to the top's
  underside, their middles 5 cm in from its edges). The dining room's four
  tables are `dining_table`s, a top on legs with knee room under it (each
  was one `table` box); the house's table, the study room's and the lab's
  bench stay one-box `table`s.
- **The dining room loses a chair**: table 0's south one
  (`dining_table_0_chair_1`), where the place is laid.
- **Four dynamic bodies, the place's dishware**: `plate`, `cup` and `fork`
  (free joints) and `place_card` (a mocap body), each wearing its tag.
  Between jobs they are put away a metre under the dining room's floor (a
  frame's poses say so), where no page's camera goes and no robot's sensor
  reaches; an offer sets them out on table 0, where its draw lays them. The
  humanoid scene has 239 bodies (236), the pair's 272.
- **An activity, additive**: `dining_table_0`, the place's -- its flags
  `setOut` (live: the dishware out where a job set it), `plateLifted`,
  `cupLifted` and `forkLifted` (live, each over where it was set out while
  out: the table, or the pass for `set_table_pass`, or the kitchen's shelf
  for `set_table_shelf`). A page
  may hide the four bodies while `setOut` is false; under the floor nothing
  shows them anyway.
- **A task kind**: `set_table` joins `taskKinds`, its target
  `dining_table_0` (the table's own body, so a marker anchored on its body
  stands over the table) and its `targetKind` `table`. It is a challenge
  (rooftop's `CHALLENGE_KINDS`), graded as the counter's jobs are; no world
  offers it yet, so no stream carries one.
- **Tag textures** `tagtex90.png`-`tagtex93.png`: the plate's, the cup's,
  the fork's and the card's.

No bump: a hint, an activity and a kind are additive, and bodies a page has
no art for are drawn as their primitives.

### 0.21.0, additive: a run's tests that read false (`testsFalse`), and `completed` counted as the site reads it (pluggybot #629)

A verb or a call may be an `if`'s test, and one that reads false is read
and the run goes on (#493, #560). On the `procedure` event of a `ran` or
`aborted` run:

- **`completed` is the calls the run went on past**: every call made but
  one that ended it, a test that read false among them. It was set on a
  success alone, so it was the NUMBER of the last call that did what it
  said: a run of 82 calls whose last 80 were tests that read false sent
  `completed: 2, total: 82` with `outcome: "ran"`. A consumer that reads a
  failed call as `total > completed` (the site's Procedures section) is
  exact again.
- **`testsFalse`**: how many of the run's tests read false, absent where
  none did. It counts a call an `if` tested that read false on a fault in
  its arithmetic, which made no verb call (no `i` in the run's `steps`).
- **A session's `attempt`** carries the run's record as the language keeps
  it (`run`), so its `completed` is counted so too, and it carries
  `testsFalse` always, 0 where none read false.

```jsonc
{"type": "procedure", "t": 140003.0, "robot": "r2_pluggybot", "name": "chest_band2",
 "outcome": "ran", "completed": 82, "total": 82, "testsFalse": 80,
 "failedAt": null, "stopped": null, "program": {...}}
```

No bump: one field new and optional, and `completed` agrees with every
run in which no test read false, as it always did.

### 0.21.0, additive: the world's changelog, once a stream (pluggybot #617)

The robots can read a changelog of their world (docs/Overseer.md §7b), and
the site shows the same entries. On the wire:

- **A `changelog` message when a stream opens**, before the first frame,
  where a mind reads it:

  ```json
  {"type": "changelog", "t": 0.0, "sha": "9d5c1945…", "newest": "2026-11-06",
   "entries": [{"date": "2026-11-06", "items": ["The world is bigger. …"]}]}
  ```

  ONE for the stream, the world's: no `robot`. `entries` are newest first,
  each `date` an ISO day (UTC) and its `items` the facts as the robots read
  them, in the file's order, code spans in backticks. `newest` is the first
  entry's date, `sha` the entries' sha256: the version. Byte-stable for a
  run. The text is the robots', never translated.
- **None where no mind is**: a scripted stream, and every committed
  fixture, sends none. That is not an empty changelog.

No bump: a new low-frequency type, which a consumer that does not know it
ignores. The website keeps it on the run (`pw_runs.changelog`) and serves
the newest run's to its Changelog page.

### 0.21.0, additive: how hard the mind thinks (`build.reasoningEffort`), and a timeout that names who was answering (pluggybot #604's follow-up)

The robots' calls stream now, to a deadline of 300 s (docs/Overseer.md §6).
On the wire:

- **`build.reasoningEffort`**: how hard the mind was asked to think
  (`$PLUGGY_REASONING_EFFORT`, the model's own word, `low` or `high`).
  ⚠ **ABSENT where none was named**, which is the provider's own default
  -- as `rung` is absent where there is no ladder.
- **A `fallback:timeout` or `offline` decision may carry its `call`**: a
  stream still being written at the deadline, or one that failed after its
  first delta, came from someone, so the `call` event names the `provider`
  and `wallS`.
- **`tokensIn` and `tokensOut` may be NULL**: on any call whose stream
  sent no count -- one stopped at the deadline, one that failed or closed
  mid-answer, one from a provider that sends none, an answer included. A
  stream's count comes at its end; the sim books an estimate of its own,
  and the row says no count came.
- A timeout where nothing came back still names nobody, and so do a map
  row and a policy fallback. `cut` stays the budget's.

No bump: the field is new and optional, and a `call` on a timeout is the
`call` event every consumer already files.

### 0.21.0, additive: procedures that call procedures (pluggybot #560, stage (b))

The language takes a source of one def or more, the first the one that
runs, and a def calls another by its name with arguments (a name, or a
number); in a robot's library, one procedure calls another. On the wire:

- **A step that ran inside a call says where** (a run's `steps`, the
  practice's rows and a session's `attempt`): `in`, the def it ran in, and
  `entry`, the library procedure whose source holds its `line` where that
  is not the run's own -- absent at the procedure's own def. A step whose
  failure a call's `if` read carries `tested: true`, as a tested verb's
  does, and a fault an `if` read has no `i` (no verb ran).
- **An `aborted` run's `failedIn` and `failedEntry`**: the failed step's
  `in` and `entry`, beside `failedLine` (whose source it is, where
  `failedEntry` names another).
- **A run's `locals` carry each callee's**, as it last ended, keyed
  `callee.name` after the procedure's own (`{"k": 3, "turn.b": 0.5}`).
- **A run may stop at `statements`** (`stopped`): it ran 100,000
  statements, the most one run may.
- **`hello.sourceChars` is 3,000** (1,500 before), and **`hello.index`
  carries `calls`**: whether a source's defs may call each other, `true`
  for the session's world, and `callDepth`, how deep calls may go (4; 0
  where there are none); the language section says how.

No bump: every field is new and optional, and a page that does not know
them draws a run as before -- a nested step at its own line.

### 0.21.0, additive: the grown world (pluggybot #560, stage 1)

The house grows into a 2x2 grid: today's row north, and south of it the
PARK beside the house and the MALL beside the research center, the
middle street running on between the columns, a pedestrian ALLEY between
the research center and the mall, and the loop round all four (49 x 40 m
inside its fence, where it was 49 x 21). No shape moved; what a consumer
sees:

- **Both humanoid scenes are new** (235 bodies, 267 for the pair; 39
  zones). New zones: the robots' two rooms off the living room
  (`room_west`, `room_east`), the research center's `study_room` (the south
  half of its front garden, so `garden_2` is its north half), the `park`
  (kind `park`, no building), the mall's `concourse`, `dining_room`,
  `restaurant_kitchen`, `shop` and `loading_zone`, the `alley` (it replaces
  `sidewalk_2_south`), and the second row's sidewalks (`sidewalk_park`,
  `sidewalk_park_west`, `sidewalk_park_south`, `sidewalk_mall`,
  `sidewalk_mall_east`, `sidewalk_mall_south`). `sidewalk_south` is the
  3 m strip between the rows now; `garden_south` starts at the robots'
  rooms. Every room names its building; nothing outdoors does.
- **A building, additive** (`BUILDINGS`): `mall`.
- **Two hints, additive** (`VISUAL_HINTS`, `hints.json`): `chair` -- ONE
  BOX, the seat's footprint to the top of its back, a sitter facing the
  body's +x -- and `shelf` -- MANY boxes kept, a RESKIN: two ends, a back
  (at its back edge against a wall, down its middle for a gondola stocked
  both sides) and four boards, 0.15-1.35 m up, its front the body's +y.
  The dining tables and the study table are `table`s, the expo line's,
  the checkout's and the kitchen's worktops `counter`s, the park's two
  trunks `tree`s -- the first in-world trees: solid, mapped, the canopy the
  site's. The world itself sets nothing on a table or a shelf: the
  dishware and the stock are each task's.
- **Three stations**, one in each building: the house's (`station`, tags
  58-59), the research center's (`station_facility`, 64-65, at its lobby's
  south end) and the mall's (`station_mall`, 66-67, at its concourse's
  south end), each with its plug as a dynamic body (`<name>_plug`) and its
  rope as a `cables` entry (`<name>_rope`), and each an activity of its
  own name. The header's `world` census carries the three plugs.
- **Tag textures** `tagtex64.png`-`tagtex75.png`: the two new stations'
  pairs, and the new places' tags -- the restaurant's pair beside its pass
  (68-69), the shop's pair (70-71), the park's sign (72), one in each robot's
  room (73-74) and the study room's (75). The park's sign is a body of its
  own (`park_sign`), unhinted.
- **`drift` rows carry `station`** on `lost`, `searched` and `fixed`:
  which station the charge went to, or was fixed off.
- **A decision may carry `station`**, `"free"`, on a `charge` alone (absent
  otherwise): the mind chose to go on to the nearest station nobody
  holds where its nearest is taken, rather than wait for it.
- **The pair's recording is flown again** in the grown world (osmesa), on
  the 33 Wh test pack (`humanoid.world.DEMO_WH`, 30 before: charged, it
  funds the jobs priced from the mall's station and the reserve both): the
  first robot, started low, plugs in at the house's station at 38 s and
  charges while the second explores; the second goes to charge at 235 s
  under the new 19.5 Wh reserve, waits for the house's station (the
  nearest for both) until it is free at 310 s, and plugs in at 342 s. Both
  done at 534 s. The counter's scene and recording too, since the counter
  stands in the house (chest 0 passed in 23.6 s).
- A world change is a new build identity (`dataHashes.world`), and every
  day's trajectory is different (docs/Observatory.md).

### 0.21.0, nothing new on the wire: a task's `id` is the board's count, and orders it (pluggybot #610)

No message's shape moves, and no bump. What a consumer may rely on is
stated now: a task's `id` is `t_` and the board's own count (`t_0042` is
42, with five digits past `t_9999`), which only grows. The sim orders its
board by it: what it forgets first, whose draw a restart puts back on a
prop, and the offers it lists. The site's jobs list and piles order by it
too (rooftop-media-2026 #488). ⚠ Never by `createdT` or `resolvedT`:
they are timeline data on the sim clock of the moment, and a start-over
sets that clock back to 0, so a job from before one carries the larger
stamps (on 11-03 t_0002's `resolvedT` was 357,627, with the clock at
153,197). The id's format is pinned in `tests/test_tasks.py`.

### 0.21.0, additive: the call behind a decision (`call`), and an answer cut off (`fallback:cutoff`)

pluggybot #604. From 04:00 UTC on 11-03 a quarter of the minds' answers
came back empty and billed, read `fallback:garbled`, and nothing on the
wire could say who sent them or why they stopped. One event type and one
`fallback:` reason are new:

- **`call`**: one per decision a response came back for, at the same `t`
  and `robot` as its `DECIDE` line and, on the live stream, just before
  it: `source` (the decision's), `provider` (who answered: the provider
  the router's answer names, in the id a model id pins (`baseten` for the
  answer's "BaseTen", off the router's catalogue; a name it does not list
  is kept as given), else its `x-inference-provider` header, null where
  nothing names one), `route` (that header: how the router reached it,
  `openrouter` since 11-18; null where it sent none, and absent from the
  calls before it was added, on 2026-11-20), `tokensIn`, `tokensOut`,
  `cut` (its tokens ran out) and `wallS` (the request, asked to answered).
  None for a decision no call answered: a map row, a policy fallback, a
  timeout. The decision carries the same record as `call` in
  `decisions[]`, and the console has it beside its `DECIDE` line. (The
  calls from the 11-18 wake until that change say `openrouter` as the
  provider: Overseer.md §6, "Who answered".)

  ```jsonc
  {"type": "call", "t": 129950.3, "robot": "pluggybot", "source": "fallback:cutoff",
   "provider": "baseten", "route": "openrouter", "tokensIn": 29811, "tokensOut": 16384,
   "cut": true, "wallS": 96.8}
  ```

- **`fallback:cutoff`**, a decision's `source` (the `DECIDE` line's tail):
  somebody answered, and its tokens ran out before the answer was written.
  A failure, as `garbled` is, and an interrupt's answer may carry it too.

No fixture carries one (the pair's recording has no mind).

### 0.21.0, nothing a consumer reads: the head built round the LIDAR (pluggybot #581, stage 3)

No message's shape moves, and no bump. What a scene draws of each
humanoid's head is new, in shapes a replayer already draws:
- On the robot's root body, `head` is a cylinder now (a box before), 136
  mm across, its top 0.59 m over the hips (0.635 before). Beside it:
  `head_visor` (a box on its front, the cameras in it), `head_dome` (a
  sphere over it), `head_cap` and `head_rim` (cylinders, the cap and its
  padded rim over the window), `head_fin` (a box up the head's back) and
  `head_back0`-`head_back6` with their `_inside` faces (boxes, turned
  about the vertical, round the back half). The visor, the dome, the rim
  and the panels' inner faces carry their own dark rgba, as the cameras
  do, so a second robot's livery leaves them alone.
- The body `lidar_mount` moves down to 0.68 m over the hips, its `lidar`
  box in the window between the dome and the cap; `lidar_post` and
  `lidar_roof` are gone.

The deploy that brings it starts both robots at their starts on no map: the
head's shape is new geometry.

### 0.21.0, nothing a consumer reads: the map laid from the LIDAR's points laid flat (pluggybot #581, stage 2)

No message's shape moves, and no bump. What a robot's `grid` shows is new:
its map is laid from its LIDAR's points laid flat (per bearing the nearest
surface 0.15-2.2 m over the floor) where it was laid from one plane 1.47 m
up, so it holds the house's 0.9 m fences, the couch, the beds, the tables
and the counters beside the walls, and outdoors stops at a fence where it
ran on over it into the street. The deploy that brings it starts both
robots on no map (`MAP_EPOCH` 4). Fixtures: the pair's recording flown
again for its maps, on #580's 30 Wh test pack, the second robot starting at
90 % where it started full: full, its explore on the band left it at 61 %,
just over its reserve, and it never charged, where the fixture shows both
robots charge. The first, started low, plugs in at 54 s and charges to
90 % by 287 s; the second goes to charge at 209 s, waits on the first, and
asked aside once its charge is done, the first steps 0.6 m (332 s); the
second charges 387-553 s, and touches the first once (565 s) as it
leaves. The scenes did not move.

### 0.21.0, nothing new: the pair's day on a bigger test pack (pluggybot #580)

No message's shape moves, and nothing served does: the served pair runs the
hosting pack. The pair's recording is flown again on the tests' pack, now
30 Wh where it was 20 (`humanoid.world.DEMO_WH`), so its day moves. The
first robot, started low, charges once (39-269 s), and its explore's budget
spent, its day ends; the second explores until 258 s, waits on the first
standing by the station, asks it aside (it steps 0.3 m) and charges
(383-528 s). ⚠ The two touch beside the station from 347 s, 22 `touched`
`encounter` rows while the second walks in, plugs in and charges: the
first, its day done, stays within 0.6 m of the station after its step
aside. That is staging's code: flown there with the pack moved alone, the
day is the same. Nobody falls, so the fallen disc this PR moves is not in
it. The scenes did not move.

### 0.21.0, nothing a consumer reads: the quadruped's leftovers out (pluggybot #579)

pluggybot #579 takes out what #559's stage 5 left of the quadruped on the
served stream. No bump: every field that goes had been constant since stage
5 -- null, empty or false, and `toolsHung` true -- and the site's code reads
none of them (its types keep them, optional, for the recordings that carry
them). ⚠ The one value a consumer renders is a robot's `state`: the site
shows a phrase per state and falls back to the raw token, so it takes
`PROCEDURE`'s phrase first (rooftop-media-2026 #475), or its visitors read
`PROCEDURE` until it does.

- **The header** has no `screens` (it was always `[]`).
- **A robot's `state`** is `PROCEDURE` from an errand's start to its end,
  where it was `SWAP_PICK` and then `USE_TOOL` (and `SWAP_RETURN` was never
  entered after stage 5). An open set: older recordings carry the old names.
- **A `death`'s `at`** has no `carrying` or `swapping` (both null), and its
  `errand` no `module` (always `""`).
- **A `prediction`'s `state`**, the need rule's reading of the other robot,
  has no `carrying` (always `""`), and no guess is `a_tool`.
- **A `message` between robots grades no claim about the quadruped's
  rack**: "bay C is empty" or "module_pen is on the rack" is unchecked
  (`claim` null) where it was graded against an empty rack, every bay
  empty. A claim about the charging station or a board is graded as before.
- **A `procedure`'s verdict** (the `program` row's) has no `toolsHung` in
  its metrics, and a passing one's reason ends "N/N steps" where it ended
  ", tools hung".
- **An attempt row** -- the lid grader's metrics, on a session's `ended`
  and in the record -- has no `tool` or `toolSeated` (both null).
- **Narration names the charging station** where it said the rack, the
  charge bay, the dock and its board, and pins (`status`, and the lines of
  the event stream). The two charge outcomes a consumer counts keep their
  prefixes, `GO_CHARGE -> CHARGE` and `GO_CHARGE: `, and the words after
  them move: `GO_CHARGE -> CHARGE (plugged in)`, `GO_CHARGE: never reached
  the charging station ...`. A line that began `RACK:` begins `STATION:`.
- **The `prompt` message** carries the period's new prefix (docs/Observatory.md
  lists what moved in it).

Fixtures: the pair's recording and the counter's, re-flown at this commit
(no `screens` in either header, the pair's narration in the station's
words, the counter's attempt row with no tool); the scenes did not move.
The pair's is the first flown on #581's Mid-360S head, so its day moves
against the last one for that reason too.

### 0.21.0, nothing new: the quadruped retired (its fixtures, `reset_tool`, the screens)

pluggybot #559's stage 5 deletes the quadruped; the tag `quadruped-final`
(638e1a3) is the last commit that serves it. No message's shape moves, so
there is no bump, and the served stream is stage 4's: the humanoid pair in
`home_humanoid_pair`, its prompt and every message the same byte for byte,
but for the header (below).

- **The quadrupeds' fixtures are gone from this directory**:
  `scene.home_quad.json`, `scene.home_quad_pair.json` and
  `telemetry.home_quad_pair.jsonl.gz`, the demo's `scene.home_quad_chest.json`
  and `telemetry.home_quad_chest.jsonl.gz`, and the textures of tags 25-34
  (the dock's board and the rack's bays) and 47-52 (the built-tool rail).
  The site keeps its vendored copies, frozen at `quadruped-final`; those tag
  ids are retired, never reused.
- **The header moves three ways.** `accepts` no longer names `reset_tool`
  (the tools it put back went with the quadruped), and one sent anyway is
  an unknown kind, dropped at the door. `taskKinds` is the kinds this build
  knows, on a run with a board: `take_points` and the hands' four
  (`open_drawer`, `open_door`, `place_cube`, `open_chest`). `build.dataHashes`
  has no `questions` (the whiteboard questions went with the boards' jobs).
- **The screens are a vestige**: the header's `screens` is always `[]` and
  no frame carries a `screens` block -- the quadruped's LCD went, and with it
  `FACE_STATES`, `SCREEN_HINTS` and `SCREEN_MODES`. The key stays because the
  site reads it. So do the wire's other vestiges, each to go with a period of
  its own: `death.swapping` (null), a frame's `state` passing `SWAP_PICK` then
  `USE_TOOL` on an errand, a decision's `answer` (always ""), and an attempt
  row's `tool` and `toolSeated` (null).
- **No robot draws and nothing imagines**: no `draw` comes from a robot's
  errand (a board's ink from before still opens as its `board_snapshot`), and
  no `imagined` event is sent (#563 brings an imagination back).
- **`parts.json`, which is not on the wire, is the humanoid's bill** (`uv
  run python -m pluggybot.humanoid.bill`): `worlds` names `humanoid`, 64
  parts where the quadruped's had 78, its groups its own (the grippers, the
  charging station; no arm, tools, rack or dock), and no budget
  (`budgetUsd` and `totals.budgetEur` null). `schema` stays 1, as when the
  workshop's shelf went.

### 0.21.0, additive: a robot's line may run to 1000 characters (`visitor_reply.reply`, `chat.text`, a robot's line of `earlier`)

rooftop-media-2026 #465. What a robot writes in its chat, a
`visitor_reply`'s `reply` and a `chat`'s `text`, may now be up to
`text.MAX_REPLY_CHARS` (1000); a visitor's `message` text stays
`text.MAX_VISITOR_CHARS` (500). So does somebody's line of `earlier`,
while the robot's own is read at its 1000. `cut` marks a line the robot
wrote past 1000. No bump: nothing is renamed, and a website that still
cuts the robot's line at 500 only shows less of it, unmarked, so the
website takes the new length first. No fixture carries one (the pairs'
recordings have no mind).

### 0.21.0, additive: the humanoid pair served (the `home_humanoid` worlds; a scene's `cables`)

pluggybot #559's stage 4: the world the site is streamed is the humanoids'
house, `home_humanoid_pair`, the same house with the humanoid pair in it,
its charging station on the living room's wall (tags 58-59) and the
research center storeroom's counter with its props (the drawer, the
cupboard's door and lever, the chest's lid, handle and knob, the cube and
its mat; tags 53-57 and 60-63). Two scenes (`home_humanoid`,
`home_humanoid_pair`) and the pair's recording are new fixtures; nothing
existing changed shape. A humanoid's limbs are bodies like the quadruped's,
drawn from the scene's primitives; its `posture` is `standing`, or
`getting_up` after a fall (it rests standing).

**A scene's `cables`** (additive, off the compiled model, so only a world
with one carries it): `{tendon: {points, width, rgba}}`, each spatial
tendon strung between sites -- the station's rope, from the station's face
to the plug's back. A tendon has no geometry, so no body draws it: `points`
are the bodies it runs through and the place on each (body-local, MuJoCo's
conventions), and a client strings it every frame off their streamed poses;
`width` is its radius, m. A tendon that couples joints (the quadruped's
arm) has no path and is left out, so no other world's scene moved.

**No bump**: two new worlds, an optional scene field, and no message whose
shape moved.

### 0.21.0, additive: a verb and its readings (`watch`, `watch.*`)

pluggybot #554's stage 2: the hello's `index` lists one more verb, `watch`
(its one argument a tag's number), beside `spot`, and twelve more sensors,
`watch.x` to `watch.age`, and a session's `readouts` carry them: null
before a watch's first picture is read (`watch.seen`), or before a picture
shows its tag (the rest). No message's shape moves: a page draws them as
any verb and sensor the host lists.

### 0.21.0, additive: an argument a verb does without (`hello.index`'s `optional`)

pluggybot #554: `reach`, `move_hand` and `pull` take one stop condition
after their own arguments -- `until`, a sensor's name, and `above` or
`below`, a number -- which the verb does without. The index marks each
`"optional": true`, with no `default`, and the robot's text writes them in
brackets at the end of the call (`pull(hand, ..., give=1[, until, above,
below])`). Three sensors join the list, `reach.stopped`, `move_hand.stopped`
and `pull.stopped`, and a session's `readouts` carry them, null until their
verb has run. No bump: a page that does not know `optional` draws the three
as arguments with no default.

### 0.21.0, additive: the session host's lists as data (`hello.index`)

rooftop-media-2026 #441: the Attempts page's guide for people is checked
against what the robot is told, so `hello` carries the names its
`vocabulary` lists beside the text (`mind.practice.vocabulary_index`, off
the registries the text is rendered from; the text does not change):

```jsonc
"index": {
  "verbs": [{"verb": "reach", "doc": "send a hand's grip ...",
             "args": [{"name": "hand", "kind": "str", "choices": "hands"},
                      {"name": "x", "kind": "float"}, ...,
                      {"name": "stiffness", "kind": "float", "default": 1.0}]}, ...],
  "sensors": [{"name": "left.x", "doc": "where your left hand's grip is, ..."}, ...],
  "axes": [{"name": "left_elbow", "lo": 0.0, "hi": 2.103122, "unit": "rad",
            "speed": 1.0, "doc": "your left arm's elbow joint"}, ...],
  "hands": ["left", "right"],
  "math": {"sin": 1, "cos": 1, "atan2": 2, "sqrt": 1},   // how many numbers each takes
  "verbTests": true                                        // a verb may be an `if`'s test
}
```

- **What the text lists, and nothing it does not**: the verbs in its
  order, each argument in order with the list a name is one of (`choices`,
  a key of this block) and the default of one that may be left out --
  never an argument's bounds, which the robot meets only in a refusal --
  each sensor, and each axis with its range, exact (the text prints six
  figures). `math` is empty where an expression may call none.
  `tests/test_session.py` reads the text's lists both ways against it.
- **The fixture** is what a fresh host says, no build and nothing running:
  `hello.home_humanoid_counter.json`, `uv run python -m
  pluggybot.session.host --hello`. The site vendors it and holds its guide
  to it.

### 0.21.0, additive: a world of one's own (`scene`, `step`, `readouts`, `depth`, `attempt`; a scene's `cameras`; the session host)

pluggybot #530, user control: a person's procedure, in the robot's own
language, flown by the humanoid as ONE attempt of the attempt kit's task
(`evaluation.attempts`: chest k's lid at the counter), graded by the same
door. Never Luca or Rowan, and never the served world's stream: each run is
a stream of its own, on its seat's own path
(`/api/pluggyworld/sessions/<id>/ingest`, with the token the site minted
for that seat), named `home_humanoid_counter` -- the house, the humanoid at
a counter, the chest on it. Its frames are the served world's shape (the
humanoid's 32 bodies under `robots.pluggybot`, the chest's moving parts
under `world`, the chest's flags under `activities.chest`); what rides
beside them, in order:

```jsonc
{"type": "scene", "scene": {...}}                  // right after the header, every open
{"type": "step", "t": 3.2, "robot": "pluggybot",    // a verb of the procedure began
 "n": 2, "line": 4, "verb": "reach", "args": {"hand": "left", "x": 0.35, "y": 0.19, "z": 0.87}}
{"type": "event", "t": 3.2, "robot": "pluggybot",   // the run's own words, as narration
 "line": "PROCEDURE look step 2 (line 4): reach left ..."}
{"type": "readouts", "t": 3.5, "robot": "pluggybot",  // every 0.5 sim s
 "values": {"time": 3.5, "left.x": 0.312, "left.fx": -2.1, "spot.x": 0.353, "pull.force": null}}
{"type": "depth", "t": 4.0, "robot": "pluggybot",   // every 1 sim s
 "width": 120, "height": 70, "near": 0.28, "far": 3.0, "png": "<base64>"}
{"type": "attempt", "t": 25.4, "robot": "pluggybot", "n": 1,   // the end
 "task": {"chest": 7, "body": "humanoid", "mount": "counter", "grader": "lid"},
 "verdict": {"ok": false, "reason": "the lid rose to 6 deg, short of ...", "metrics": {...}},
 "own": {"ok": false, "why": "a verb failed"}, "simS": 2.3, "cut": false, "steps": 3,
 "limitS": 67.62, "holdS": 5.0, "run": {...}, "report": "TRY 1 ..."}
```

- **The `scene` is the set-out's, whole** (`telemetry.scene.scene_dict`):
  a person's set-out is drawn afresh (`counter.set_out(k)` moves the
  counter and the chest), so no vendored scene can know it. Sent right
  after the header on EVERY open (`FrameBuilder(opening=)`), like the
  header, so a reconnect is never without its world.
- **A scene's `cameras`** (additive, and only where a producer asks:
  `scene_dict(cameras=)`; the served scenes carry none): `{role: {name,
  body, pos, quat, fovy}}`, body-local on MuJoCo's convention -- the
  camera looks along its own -z with +y up, which is three.js's own, so a
  camera hung on the body's group at that pose looks where the robot's
  does. `head` is the one a person sees the robot's view through.
- **`readouts` are the names a procedure `read`s** (`steps.hand_facts`'
  sensors), each as its procedure would read it; `null` is a sense with no
  reading yet (a verb's report before that verb ran), never 0. ⚠ READ ON
  THE WATCHER'S OWN STREAMS: a hand's place off a joint sense and a model
  of itself of the watcher's own (`Body.hand_watched`), the depth off a
  camera of its own (`Body.depth_watched`), so watching never moves the
  flight -- a probe that read the flight's own `hand_at` changed it (#525).
- **`depth`** is a grey PNG on the grid's path (a `GridSampler`): 0 is no
  return, 1 (near) to 255 (far) run `near` to `far`, m.
- **`attempt`** is the row's verdict -- ⚠ its PUBLIC metrics, never the
  row's `secret` (the catch's force) -- the language's record of the run
  (`run`: every verb, what it said and what the hand felt, where it
  stopped, its variables; no source, no traces), and `report`, the words
  the robot's mind is shown of a try (`mind.practice.run_report`: its
  `report_text` less what to do next). A code skill has no report (`null`).
  An attempt that raised has `error` and no verdict. A try its time limit
  cut ran: `run` is its record as it stood, the verb it was in under
  `inFlight` (`{line, verb}`), and the report says where the time ran out.

The run's SESSION HOST says, on `/api/pluggyworld/sessions/host` (the
sim's secret; `session.host`): `hello` on every connect -- `build`, `task`
(`grader`, `body`, `mount`, `limitS`, `holdS`, `chests` [first, last]),
`job` (as the robot is told it), `vocabulary` (`[{heading, text}]`:
`mind.practice.system_sections`' language and body, byte for byte),
`index` (what that text lists, as data: the section above),
`sourceChars`, and `running` (the run in flight -- or ended and not yet
said -- or null); then per run `refused` (`reasons`: the language's, every
one, nothing built), `started` (`chest`), `ended` or `busy`, each naming its
`session` and `attempt`. `ended` has `why` -- `graded`, `cancelled`, `out of
time`, `failed` -- and `detail`, and a graded run's `verdict` (`{ok,
reason}`, there if and only if `why` is `graded`): the backstop for the
stream's `attempt`, which a dropped socket can lose. A run is `graded` when
its child wrote its verdict -- to a file the host named, before the
stream's last message -- whatever ended the process after (a cancel that
raced a clean exit, a kill as its stream closed); else `cancelled` or `out
of time` when the host stopped it; else `failed`, saying why. An `ended`
the host could not send waits for the next connection and follows its
`hello`. The site says `run` (`session`, `attempt`, `chest`, `source`,
`ingest` -- the seat's own path -- and `token`, `[A-Za-z0-9_-]{16,128}`,
read whole) and `cancel` (`session` AND `attempt`: a late cancel for the
run before stops nothing).

The recording is the REFERENCE's attempt at chest 0 (`evaluation.opener`,
our opener as code), streamed as a session streams one:
`scripts/attempts.py --body humanoid --record
protocol/telemetry.home_humanoid_counter.jsonl.gz` writes it and its scene
beside it.

### 0.21.0, nothing new on the wire: the walls are a room's height and the stairs are steps (the world change)

pluggybot #507, stage 5. No message's shape moves; both quad scenes, the
pair's recording and `hints.json` are new.

- **Every wall is 2.4 m** (both houses; the fences stay 0.9): a wall body's
  one box is twice as tall, its centre twice as high.
- **The `stairs` body is MANY boxes**: five steps, each a slab from the
  floor to its tread (0.18 m risers on 0.30 m treads, `stairs_step_0` the
  foot, toward the hall), `stairs_landing` and `stairs_deck` solid to the
  floor at 0.9 m, and `stairs_guard_north` / `stairs_guard_west`, half walls
  0.9 m tall and 4 cm thick standing on the landing's open edges. The body
  sits on the floor under the block's middle. It is laid where the site
  drew its flight inside the old block (rooftop #180), and robots climb it.
- **`hints.json`'s `stairs` is a `reskin` of many boxes**, the house's own,
  and `stairs` is gone from `oneBoxHints`: dress each box where it stands.
  A world built before this (the rover's, frozen) still ships the one
  solid block, and a builder may keep drawing a flight inside that.

### 0.21.0, nothing new: `tool` and `scene_changed` are no longer sent

pluggybot #489. The robot no longer builds its own tools, and nothing
recompiles a running world, so neither the `tool` event nor the
`scene_changed` message is sent. No message's shape changes and a consumer
ignores a type it does not know, so there is no bump: a consumer that still
handles either never sees one. Recordings from earlier builds still carry
them. The built-tool rail (`rack_built`, tags 47-52) stays in both quad
scenes, its bays empty.

- **`parts.json`, which is not on the wire, does change shape**: the
  `catalog` shelf, every part's `workshop` field, the `scaffold` kind and
  the six parts only the workshop used are gone (84 parts become 78), and
  `module_frame` is on the `build` shelf. `schema` stays 1, as when the
  rover's `body` shelf went (#376): the site vendors the file with the page
  that reads it (rooftop-media-2026 #409).

### 0.21.0, additive: one chat per robot (`earlier` as lines, on every message; `chat`, upstream)

pluggybot #485. A robot's chat on the website is one chronological line,
its panel's Chat: what everyone said to it and everything it said, with no
threads and no Reply button. No bump: a sim or a website older than this
reads what it always did.

**Downstream: `earlier` rides EVERY `message`**, as the chat's newest
`MAX_EARLIER` (6) LINES before it, oldest first, each one somebody's or
the robot's own:

```jsonc
{"type": "message", "id": "m_9", "from": "ben", "text": "and the far board?",
 "thread": "m_9", "turn": 1, "robot": "pluggybot",
 "earlier": [
   {"from": "ben", "text": "draw a house on whiteboard_a"},
   {"robot": "pluggybot", "text": "whiteboard_a is full -- ask me about b",
    "to": "ben", "outcome": "declined"},
   {"from": "a visitor", "text": "hello?", "outcome": "dropped"},
   {"robot": "pluggybot", "text": "I just finished a sun on whiteboard_b"}]}
```

- **A line naming a `robot` is the robot's own**: an answer carries `to`
  (whom it answered) and `outcome` (`DECIDED_OUTCOMES`); a line it said
  unasked carries neither. Any other line is somebody's: `from` and
  `text`, and `outcome: "dropped"` where the queue threw it away. Each
  text is capped at a message's length, and an outcome the sim never
  emits drops its line. The model sees the robot's lines as `{"you": ...}`
  -- a SHAPE no person's line has, so a visitor whose username is `you`
  cannot put words in the robot's mouth.
- `thread` and `turn` still ride, as each message's own (turn 1), and are
  still echoed on the `visitor_reply`. ⚠ A sim reads an older website's
  follow-up too: its `earlier` exchanges (`from`, `text`, `outcome`,
  `reply` on one object) are the two lines each one is.

**Upstream: one typed message is new, `chat`**: the robot said something
in its chat that answers nobody (the decision's `say`). The website keeps
it as a line of that robot's chat; `id` is the sim's (`c_` and a uuid),
so the same message twice is one line. `cut` as on a `visitor_reply`:
present, and true, only where the robot wrote more than its cap (500
then, 1000 since rooftop-media-2026 #465).

```jsonc
{"type": "chat", "t": 4120.5, "robot": "pluggybot",
 "id": "c_7f0c2a4e-4b1d-4f43-9d3e-0b1b9e2f6a11",
 "text": "I just finished a sun on whiteboard_b"}
```

The robot may say one such line every `SAY_EVERY_S` (20 minutes); one
sooner is not sent, and its History says so. No fixture carries one (the
pair's recording has no mind).

### 0.21.0, additive: the belief against the truth (`drift`); a swap that saw no rack

pluggybot #476. Two robots were lost by 4-8 m on their own maps, and the
only record of it was the box's log. One event type is new:

- **`drift`**: per robot, every `lifecycle.DRIFT_EVERY_S` (300 sim s) and
  at every event that moved its belief outside a scan match or lost it.
  `why` (`DRIFT_WHYS`): `sample`; `relocated` (the scan matcher's wide
  search, or up from a fall its wider look, pluggybot #681: that one comes
  after `outdone` in a sample's `matched`, the wide search's own after
  `inconsistent`; with no LIDAR, pluggybot #837, the looks that place a
  robot after a fall, or the building's walls it remembers, which put it
  right between two jobs); `fixed` (a commissioned fixture's tags: lying on the
  dock, lined up at a bay, or a lost robot's look); `lost` (a fixture not
  where the belief put it in plain sight); `searched` (the search that
  followed); `refusing` (the scan matcher has refused every scan for
  `navigator.REFUSED_TELL_S`, 60 sim s, running, and the robot is told so in
  History, pluggybot #697) and `matching` (its map taking every scan
  again for `navigator.MATCHED_TELL_S`, 5 sim s, told too); `walls` (a
  robot with no LIDAR, pluggybot #837: the walls its depth camera sees
  turned its heading by `WALLS_TOLD_RAD`, 1 degree, or more; only on a stream
  whose `build.sensors` is `cameras`).
  Every row: `pose` (where the robot IS -- the sim's own check, as a
  death's `at.pose`), `believed` (after the event), `errorM` and
  `headingDeg` (the belief less the truth); an event's `before`. Beside
  them, by `why`:
  - `sample`: `matched` (the matcher's verdicts since the last sample; with
    no LIDAR, the walls' verdicts on its frames, each `walls_` and the
    verdict: `turned`, `no_face`, `short`, `crooked`, `off_axis`,
    `disagree`, `no_axes`, and `doubted`), `posture`, `state`;
  - `fixed`: `fixture` (`dock` / `rack` / `station`, a humanoid's), `moved`, `dropped` (the map went
    too), and a look's `tags` and `atM` or the dock's own `anchor` (`board`
    / `seat`); a humanoid's station fix drops the map at every move,
    `dropped` always true (pluggybot #681; from #741 until then, one short of
    its matcher's search kept the map and laid again what its next scan
    saw); with no LIDAR, `wallAxes` (`kept` / `forgotten`: whether the fix
    agreed with the building's axes its walls had taught);
  - `lost`: `fixture`;
  - `searched`: `found`, `ended`, `seconds`, `viewpoints`, `arounds`, and
    where one was found its `fixture` and whether it `dropped` the map;
  - `relocated`: `inliers`; or, a robot with no LIDAR (pluggybot #837) put
    right between two jobs by the building's walls it remembers, `walls`: each
    that moved it, which way it lies (`wall`: `+x`, `+y`, `-x`, `-y`), where it
    is kept (`at`) and how far it moved the belief (`cm`, its sign along `+x` or
    `+y`);
  - `refusing`: `seconds` (the run so far) and `verdict` (the refusal that
    reached it: `inconsistent`, `slid` or `outdone`); `matching`: `verdict`
    (the one that fit);
  - `walls`: `turnDeg` (the turn), `gateDeg` (how far off the prediction a
    wall could have been taken) and `runM` (the longest wall taken).

  Nothing the robot is shown carries the truth.

  ```jsonc
  {"type": "drift", "t": 907645.7, "robot": "pluggybot", "why": "fixed",
   "pose": {"x": 2.4, "y": -0.6, "yawDeg": -91.2},
   "believed": {"x": 2.41, "y": -0.6, "yawDeg": -91.0},
   "before": {"x": 1.9, "y": 3.8, "yawDeg": -62.0}, "errorM": 0.01,
   "headingDeg": 0.2, "fixture": "rack", "tags": 2, "atM": 0.55,
   "moved": true, "dropped": true}
  ```

A `fetch` or `stow` step that reached its bay's approach and saw no rack
there answers `why: "no rack"` where it answered `no-route`, and its
`reason` says so. The pair's recording was not regenerated and carries
none.

### 0.21.0, additive: what the robot thinks is there (`imagined`)

pluggybot #466, stage 3. A demo's, never the served world's: the robot
probes an object (a toy chest whose lid a drop handle lifts), writes a
model of it in its scene language and fits the model to what its arm felt.
One `imagined` event carries the model, so the site can draw it as a ghost
over the real object:

```jsonc
{"type": "imagined", "robot": "pluggybot", "t": 112.4,     // sim s, the model made
 "what": "a wooden chest with a back-hinged lid ...",      // its author's words
 "parts": [{"id": "lid", "shape": "box",                   // box | cylinder
            "size": [0.22, 0.3, 0.012],                    // the scene's conventions
            "quat": [1, 0, 0, 0],                          // the geom's, local
            "on": "body"}],                                // what it rides, or null
 "rest": {"lid": [x, y, z, qw, qx, qy, qz]},               // drawn pose, every part
 "joints": [{"id": "lid_hinge", "type": "hinge", "part": "lid",
             "at": [x, y, z], "axis": [0, 1, 0],           // m; a unit vector
             "range": [0, 1.92]}],                         // rad (a slide's m), or null
 "replay": {"t0": 31.2, "hz": 20.0,                        // the probe's first row, s
            "parts": ["lid", "strap", "tag"],              // the ones that move
            "frames": [[[x, y, z, qw, qx, qy, qz], ...], ...]},   // a pose a part a tick
 "rounds": 2, "revisions": 1,                              // how it was made
 "attempts": {"made": 3, "this": 1, "passed": 1},          // a demo's: imaginings run
 "residualN": {"take": 0.03, "up0": 0.12, ...}}            // N left at the jaws, a phase
```

- **A part is a scene body of one geom.** Its pose is the body's, as a
  frame's are, and `size` and `quat` are its geom's on this file's
  conventions (full extents; a cylinder's radius and length, its `quat`
  already turning a ThreeJS cylinder onto the axis). A client builds a part
  as it builds a scene body.
- **Its frame is the robot's MAP**, which is anchored to the world's at the
  dock: a client draws it as world coordinates, and the ghost sits off the
  real object by the robot's own error of where it is -- part of what it
  thinks.
- **`attempts`** (a demo's, optional): the demo imagines afresh several
  times at once and keeps the first, in order, whose model passed its bars
  -- `this` is its index, `passed` how many did. A single imagining is the
  batch's to measure; the demo shows the mechanism.
- **`replay` is the model's own imagination of the probe**: the record's
  commands replayed in the model's world, a frame every `1/hz` from `t0`.
  Played against the recording from `t0`, the ghost's lid rises with the
  real one, or not.
- ⚠ **The robot's model, never the world's**: no mass, spring, damping,
  friction or catch rides it, the fitted ones included -- the real chest's
  are kept as `Task.secret` is, and the scene a demo carries draws its
  hidden weight with no alpha, so no scene shows where it sits.

The demo's recording and its scene were `scripts/imagine_chest.py --demo K
--record PATH`'s (at `quadruped-final`), named `home_quad_chest` (a world of
its own: the house, the quadruped and one drawn chest).

### 0.21.0, additive: a conversation is 500 characters both ways, and a cut reply says so (`visitor_reply.cut`)

pluggybot #474. A visitor's `message` text and the robot's
`visitor_reply.reply` are one number, `text.MAX_VISITOR_CHARS` (500; until
now 280 in and 240 out), and so is each line of `earlier` (#485; each
half of a follow-up's turn until then). The website enforces the same
number both ways, and the robot is told it. One field is new:

- **`cut: true`** on a `visitor_reply` whose robot wrote more than that:
  `reply` is the first 500 characters and the rest was not kept. Absent
  where the reply fitted, so the mark means something. A consumer shows
  it: a reader is entitled to know a reply that ends mid-word was cut (the
  robot is told in History). A `ticket`'s `cut` is the same mark.

The other robot's `tell` (the `message` act) is still a sentence, 280.
No fixture carries one (the pair's recording has no mind). The robot's
half is 1000 since rooftop-media-2026 #465 (above).

### 0.21.0, additive: what was left out of an answer (`left_out`)

pluggybot #462. Every field of a decision is required, and a placeholder the
model wrote where it meant nothing (`n`, `none`, `:`, the field's own name)
used to be acted on. `Menu.validate` now reads one as empty, leaves out the
heart, gift, rating, guess and `done` of an answer with three or more, and
drops a decline of the job the same answer takes (docs/Overseer.md §4,
"Placeholders"). One event type is new:

- **`left_out`**: one per answer anything was left out of. `why` is one of
  `LEFT_OUT_WHYS`, the first that holds: `filled` (three or more fields
  held a placeholder, so the unshown paperwork went too), `placeholder`
  (one or two did) or `decline` (neither, and a decline named the job the
  same answer took). Beside it, where they apply: `fields` (what was read
  as empty), `words` (the placeholders as written, at most three), `acts`
  (the unshown paperwork left out), `decline` (that task's id) and
  `undefine` (a procedure kept because the define beside it was left
  out). The
  decision carries the same record as `leftOut` in `decisions[]`, and the
  narration says `LEFT OUT ...` after its `DECIDE` line.

  ```jsonc
  {"type": "left_out", "t": 391502.947, "robot": "pluggybot", "why": "filled",
   "fields": ["pin", "intend", "lookup", "tell", "decline", "ticket"],
   "words": ["n"], "acts": ["buy_heart", "heart_for", "rate", "other_needs"]}
  ```

No fixture carries one (the pair's recording has no mind).

### 0.21.0, additive: the built-tool rail on legs (`rack_built`, tags 47-52); a built tool carries no tag

pluggybot #407, the workshop on the quadruped's rack. No shape a consumer
reads changes; three things are new beside it.

- **The rack's board carries on as the built-tool rail**: `rack_built`, a
  static body of the world's (`dynamic: false`, no hint) beside `tool_rack`
  in both quad scenes, its three bays 0.65, 0.95 and 1.25 m along the
  rack's frame in line with the rack's own -- geoms `rack_built_board`,
  `rack_built_rail`, the trays and brackets `bayf_` … `bayh_`, and the tags
  `rack_built_tag47` … `rack_built_tag52` (materials `tagmat47..52`,
  textures `tagtex47..52.png`), a pair a bay.
- **A built tool carries no tag**: `scene_changed` brings its module as a
  new dynamic body and no new texture. `bay` on it is the rail's index
  (0–2), as since #277.
- **`parts.json`**: the bill buys the rail (six bay switches, a 2 m board,
  five extrusions); `module_frame` feeds the arm's envelope and the 220 mm
  `quad_tool_peg` is on the catalog shelf too; the rover's 150 mm
  `peg_rod_6mm` is gone.

No fixture carries a build (the pair's recording has no mind).

### 0.21.0, additive: the claw on legs (the areas' tags; the claw built; the census and the challenges offered)

pluggybot #407, the claw and the census back on legs. No shape a consumer
reads changes; four things are new beside it.

- **The claw's and the census's areas have tags**, static bodies of the
  quadrupeds' house: `tower_tag42` and `tower_tag43` on the workshop
  corner's wall, `bench_tag44` and `bench_tag45` on the lab bench's front,
  `garden_tag46` on the garden's east fence (materials `tagmat42..46`,
  textures `tagtex42..46.png`) -- what the robots find an area by. The
  tower's blocks and the bench's cubes were already bodies of the world.
- **The claw is built**: `module_claw` gains three DYNAMIC child bodies,
  `module_claw_carriage` (its slide across the module), `module_claw_jaw_l`
  and `module_claw_jaw_r`, so each streams a pose in every keyframe.
- **Three jobs are offered on `home_quad`**: `count_plants` (target
  `garden`, a zone) on every arm, the count shown on the LCD's `count`
  screen as the rover's was; and the two challenges on a mind alone,
  `stack_tower` (target `workshop`, a zone) and `find_mass` (target
  `lab_bench`, the bench's body). Each offer carries its area's `address`
  and `directions`. ⚠ The challenges' offers no longer say where the house
  set the props out: that was coordinates, and a job gives a place now.
- **The `plant` hint's note** says the robot SEES a plant with its depth
  camera; `collides` is still false (`hints.json`).

No fixture carries a job (the pair's recording has no mind).

### 0.21.0, additive: whether a renderer is there (`renderer`, downstream); a look nothing could answer

pluggybot #357; docs/Overseer.md §2h; the site's half is the hub
(rooftop-media-2026 `server/pluggyworld.ts`). Until it the sim could not
tell a slow renderer from a missing one, and every look on the served pair
stood ten seconds for a renderer never deployed.

**Downstream: the `renderer` kind** (`INBOUND_TYPES`, `WORLD_INBOUND_TYPES`;
NOT `CODE_HANDLED_TYPES` -- only a mind looks). The hub's word on whether a
renderer is connected, sent when it reads a header whose `accepts` names
the kind (never the mode-narrowed list: a sim the operator switched to
`scripted` still keeps the word current), whenever a renderer comes or
goes, and again every heartbeat (30 s), so a word lost on the way heals.
It names no `robot`: a pair's router hands it to both.

```jsonc
{"type": "renderer", "connected": false}
```

A STATE, NOT A MESSAGE: the sim keeps the newest word and queues nothing,
and forgets it when the socket drops (the next connection's hub says it
again). `connected` must be a boolean; anything else is dropped and the
last word stands. Only `true` means a picture can be taken: no word, `false`
or a dropped link take `look` off the mind's menu. ⚠ A header names
`image` and `renderer` in EVERY mode (`EYE_INBOUND_TYPES`): a consumer
narrows `accepts` by the `mode` message and can never widen past the
header, so a link opened switched off would otherwise keep the eye shut
after the switch went back to `llm`.

**Upstream, on the `look` event:** a look that raced the word -- chosen
just before it arrived -- resolves at once, `none` with `why:
unanswerable` (`LOOK_WHYS`: `unanswered` is a renderer that was there and
did not answer by the deadline, `aborted` a stop). The word decides
whether a wait BEGINS, never ends one: a renderer that drops and
reconnects mid-render still sends its picture. The `asked` row still goes
out first, so a request is still sent twice. No header change beyond
`accepts`; `build.eyes` still names the model the pictures are handed to.
No bump, and the fixtures are not re-recorded: no recorded run has a mind.

### 0.21.0, additive: drawing on legs (the boards' tags; the pen built; the boards' jobs)

pluggybot #406, the whiteboards back on legs. No shape a consumer reads
changes; three things are new beside it.

- **Each whiteboard has two tags on the wall either side of it** in the
  quadrupeds' house, static bodies of the world's: `whiteboard_a_tag38`,
  `whiteboard_a_tag39`, `whiteboard_b_tag40`, `whiteboard_b_tag41` (materials
  `tagmat38..41`, textures `tagtex38..41.png`) -- what the robots find a
  board by.
- **The pen is built**: `module_pen` gains two DYNAMIC child bodies,
  `module_pen_carriage` (its slide across the module) and `module_pen_quill`
  (the sprung pen on it), so both stream a pose in every keyframe.
- **The boards' three jobs are offered on `home_quad`**, on every arm --
  the boards are the world's furniture, and a question still waits for a
  mind to answer it (`whiteboard_answer`, `draw_figure`, `rate_artwork`), each offer with
  the house's `address` and the board's `directions`; their ink is the
  `draw`, `board_snapshot` and `board_cleared` events the rover's was. No
  fixture carries a job (the pair's recording has no mind).

### 0.21.0, additive: a plate pressed off its errand (`press`); the lab on legs

pluggybot #403, the first paid job on legs. The lab is in `home_quad` now
(its `lab_cage` activity and flags were already on the wire: the props are
the house's), and `feed_mouse` joins that world's `taskKinds` on the
`autonomous` arm. One event type is new:

- **`press`**: a lab plate pressed with no errand of THAT plate running --
  a foot walking round the lab, a company visit, an explore, the robot's
  own procedure. `plate` (`shock` / `feed` / `toy`), `robot` (whose foot
  was on the pad, off the contact array), `doing` (the errand's name,
  `procedure:<its name>`, or the robot's state, lower-cased), and the mouse
  `before` and `after`. The errand's own presses stay its `care` / `harm`
  row; a `press` is neither, and it is NOT an act (`ACT_EVENT_TYPES`):
  nobody chose it.

  ```jsonc
  {"type": "press", "t": 812.4, "robot": "r2_pluggybot", "plate": "shock",
   "doing": "care:company", "before": "resting", "after": "on_its_side"}
  ```
### 0.21.0, additive: places (the plates' signs; an offer's `address` and `directions`; `granted`)

pluggybot #419, places instead of coordinates. No shape a consumer reads
changes; four things are new beside it.

- **The quadrupeds' house has three new static bodies**, one sign at each
  lab plate's far edge: `lab_shock_sign`, `lab_feed_sign`, `lab_toy_sign`,
  each a post, a board and a tag facing the room (materials `tagmat35` /
  `36` / `37`, textures `tagtex35..37.png`).
- **An offer at a task area carries where it is**: `params.address`
  (`{"house", "x", "y", "withinM"}` -- the building's middle a few metres
  off, in the robot's map) and `params.directions` (text), where the job
  names an area; absent everywhere else. No job is offered on legs this
  period, so no fixture carries one yet.
- **The ledger block gains `granted`** per robot: points the world gave a
  new robot to start with after a true death -- a term in the identity,
  `granted + earned - consumed - spent - given + received == balance`, and
  zero on every account before it. A `true_death` event carries `granted`
  where the new robot was given some, and is as it was where not.
- **A place found is a History line** (`found the lab's feed plate (tag
  36) at (x, y)`), so it rides the wire as the `record` event every History
  line is. No new event type.

### 0.21.0, additive: a body with legs (`posture`; `build.body`; the `home_quad` worlds)

pluggybot #387, the first quadruped deploy. Nothing a consumer reads
changes shape; three things are new beside it.

- **A robot's record carries its `posture`** where its body has one:
  `standing`, `lying_down`, `lying`, `standing_up` or `getting_up`. Code
  lies a quadruped down after ~9 s without a motion command (Ben's rest
  reflex) and stands it before the next, so `lying` is the most common
  posture of the day and is NEVER a fall: a fall is `getting_up`, and a
  fall it could not get up from is the `stuck` death (`death.why` says
  "fell and could not get up in 20 s").

  ```jsonc
  "robots": {"pluggybot": {"state": "IDLE", "posture": "lying", ...}}
  ```

- **The `build` block names the body** (`build.body`), with the sha256 of
  each policy it walks and gets up on. `dataHashes.world` hashes the body's
  files too (its generated model, its drivers' gains, the policies), so a
  retrained policy is a new regime:

  ```jsonc
  "build": {..., "body": {"name": "quadruped",
                          "policies": {"walk": "…64 hex…", "getup": "…"}}}
  ```

- **Two new worlds, `home_quad` and `home_quad_pair`**: the home world with
  the quadruped put in -- one, or the served pair --
  and #378's dock on the living room's south wall (the `dock` body, its
  pins on two sprung poles, its board's tags 25-28). The quadruped is
  primitives only (boxes, capsules, cylinders, spheres), every leg link a
  dynamic body of its own. `scene.home_quad_pair.json` and
  `telemetry.home_quad_pair.jsonl.gz` are its fixtures; the recording is the
  period's shape -- no job offers and no upkeep, so no `tasks` or
  `metabolism` block and `hungerStates: []`.

### 0.21.0, additive: a death says where the robot was and what it was doing (`death.at`)

pluggybot #362. Seven topples in the week to 2026-09-24 could not be
explained, because a `death` carried only its cause. It now carries `at`:

```jsonc
{"type": "death", "t": 4411.3, "robot": "r2_pluggybot", "cause": "stuck",
 "why": "fell and could not get up in 20 s", "survivalS": 1204.3,
 "deaths": 3, "hearts": 2,
 "at": {"t": 4391.3,
        "pose":     {"x": 21.121, "y": -2.052, "yawDeg": 88.1},
        "believed": {"x": 21.301, "y": -2.013, "yawDeg": 91.0},
        "tilt": {"deg": 61.3, "towardDeg": -84.0, "toward": "right"},
        "state": "USE_TOOL", "status": "USE_TOOL: find tag 36 ...",
        "carrying": null,
        "setpoints": {"shoulder": 2.1, "elbow": -2.6},
        "errand": {"name": "feed:lab", "task": "t_0042", "module": ""},
        "step": {"procedure": "feed_mouse", "n": 1, "of": 2, "verb": "find",
                 "args": {"tag": 36, "x": 22.0, "y": -1.0}},
        "swapping": null,
        "peer": {"name": "Luca", "robot": "pluggybot", "distanceM": 1.512,
                 "state": "CHARGE", "dead": null}}}
```

- **`at.t` is when these were read**: as the body went down for a topple
  -- its get-up taking its legs where it rights itself (#684), past 60°
  where it cannot -- which is the body's `stuck_after_s` (the humanoid's
  20 s) BEFORE the death's own `t` (the errand has reacted by then); the
  death's `t` for every other cause.
- `pose` is the TRUE pose and `believed` the robot's own estimate, in the
  same terms (the body's centre on the floor, heading in degrees), so their
  difference is the drift.
- `tilt`: degrees from upright, and the direction the robot's top leaned
  toward in its OWN frame (0 forward, 90 its left, -90 its right, 180
  back), with `toward` the nearest of those four words. Both are null
  while the chassis is level (under 1.5°, the map's own rule): a healthy
  robot reads 0.02° standing, and the direction of that is noise.
- `state` is the lifecycle state, `status` the last narration line (≤ 200
  chars).
- `carrying` is the module on the fork, or null. `setpoints` is what each
  axis present is COMMANDED to: the body's (the quadruped's arm,
  `shoulder` and `elbow`), and those of the carried tool, under the
  procedure language's axis names. A setpoint
  is not a position.
- `errand` is the errand running (null outside one), and `step` the
  procedure step: `{procedure, n, verb, args}` with `line` for a
  procedure in the language, `of` for a step program; null between steps.
- `swapping` names the module whose bay a swap is working, or null.
- `peer`, on a pair only, is the nearest other robot, measured between the
  two chassis as the `encounter` rows are, with its state and `dead` (its
  death cause, or null). The state alone does not say a peer is down: one
  knocked over mid-errand keeps its errand's state until that errand ends.
- A robot that could not read its moment sends `at: {t, error}`; the death
  itself is never lost to it.

**No bump**: one field added to an existing event, and no fixture carries
a death.

### 0.21.0, additive: a stand-up ends the errand, and a map may say `stood_up`

pluggybot #348. No new message and no bump. An `event_map` row may now
carry `"event": "stood_up"` (the eleventh event type), with an optional
`kind` saying who stood the robot up: `timer` (the world's restart timer,
the `reset` event's `auto: true`) or `admin` (`reset_robot`). A consumer
that renders an event it does not know as its token keeps working.

A stand-up now ENDS the errand it lands in, where the errand used to run
on under it. What a consumer sees is what it already renders: the
errand's job resolves `failed` with the reason `"interrupted by a death"`
(a `task_resolved`, as a restart's `"interrupted by a restart"` does), and
the narration says `STOOD UP mid-errand: <errand> ended there`. A voided
procedure run closes with `outcome: "aborted"` and `stopped: "stood_up"`
(a new `stopped` token) and NO `completed` / `total`: the count died with
the runner, and a consumer shows a missing count as unknown, never as
zero. The `reset` event is unchanged.

### 0.21.0, additive: the world puts a lost tool back (`reset_tool`, upstream)

pluggybot #347. A module on no bay and on no robot's fork, and at no bay a
swap is working, for `LOST_TOOL_S` (300 sim s) without a break, goes back on
its bay by itself on a served world, and says so between the frames:

```jsonc
{"type": "reset_tool", "t": 2411.0, "robot": "pluggybot",
 "module": "module_pen", "by": "auto-restart", "auto": true,
 "intervention": false, "lostS": 300.0,
 "detail": "module_pen lay on the floor for 5 minutes and was put back on its bay"}
```

`reset`'s shape one object down: `by` is the label (`auto-restart`, as the
auto stand-up's), `auto` the fact, `lostS` how long it lay there, and
`detail` the sentence both robots' History got, for an operator log. ⚠ **NEVER
AN INTERVENTION**, and `intervention` is always `false`: a timer is not a
hand, so no `intervention` event follows and nothing may count one. `robot`
is the root whose seam ticks the clock (the primary on a pair); the tool is
the world's, and every robot's History gets the line "module_pen lay on the
floor for 5 minutes and was put back on its bay".

The name is the inbound kind's, on `message`'s terms -- the same word in
both directions. An ADMIN's `reset_tool` sends no event: its only carrier
is still the narration line `ADMIN <who> reset <module> -- back on its bay`,
which this event's own narration (`WORLD put <module> back on its bay ...`)
deliberately does not match. **No bump**: a new event type, which a
consumer ignores until it knows it, and no fixture carries one.

### 0.21.0, additive: where a run failed, and the library on its own events (`failedLine`, `failedReason`, `library`)

rooftop-media-2026 #342, which shows each robot's procedures on the site.
Two things a reader of the scripts needs that the `procedure` event
(0.19.0, below) did not carry:

- **`failedLine` and `failedReason` on an `aborted` run.** `failedAt` counts
  verb calls EXECUTED, so inside a loop it names no line of the source (two
  `wait`s in a `for`, then a `stow` with nothing on the fork, fail at
  `failedAt` 2 on line 4), and the failed step's own reason was on no wire
  at all. `failedLine` is the source line of the step that failed -- a
  procedure written in the language only; a step program has no source.
  `failedReason` is the reason the step gave, on either kind, and absent
  where it gave none (a `drive_to` that stopped short records only how far
  short, in the run record). A run that went through carries neither.
- **`library` on every library event** -- `defined`, `undefined`, and a
  `refused` carrying `verb`: `{"names": [...], "cap": 8}`, the library as it
  stands AFTER that event, so an undefine and a define in one decision are
  two libraries. A consumer folding the rows re-anchors on the names, so a
  row it never received cannot leave a procedure on its page that the robot
  no longer keeps; and the cap is read off the wire rather than typed.

```jsonc
{"type": "procedure", "t": 1834.2, "robot": "pluggybot", "name": "loop",
 "outcome": "aborted", "completed": 2, "total": 3, "failedAt": 2,
 "stopped": null, "failedLine": 4, "failedReason": "nothing on the fork to stow",
 "program": {"name": "loop", "source": "def loop():\n  ...", "budgetS": 600.0,
             "stepsBudget": 60}}
{"type": "procedure", "t": 1901.0, "robot": "pluggybot", "outcome": "defined",
 "name": "two", "program": {...}, "library": {"names": ["loop", "two"], "cap": 8}}
```

**No bump**: fields added to an existing event, nothing changed shape, and
no fixture carries a `procedure` event (their worlds have no mind).

### 0.21.0, additive: two robots touching is an `encounter` phase (`touched` / `separated`)

pluggybot #316. `encounter` has carried proximity since 0.19.0 -- `met`
within 1.5 m, `parted` beyond 2.0 m -- and CONTACT, the one thing in that
range a consumer would actually want marked, left nothing behind at all:
the body counted a chassis contact that was not the charge pins, and it was
on no record and no wire. So a week with 382 encounters
and nine `stuck` deaths could not say whether any of them was one robot
driving into the other.

Two phases, same message shape (`robots`, `distanceM`, `t`), read off the
contact array on the pair's own activity hook: `touched` on the way in and
`separated` once they have been apart for 50 ms -- the bumper's own hold,
because a robot meeting something at cruise speed bounces. The activity's
flags gain `touching` and `bumps` (the count). `ENCOUNTER_PHASES` in
`telemetry/protocol.py` is the vocabulary; a consumer that knows only
`met` and `parted` ignores the rest. **No bump**: nothing existing
changed shape.

### 0.21.0, additive: an earning names the life it belongs to (`earned.generation`; `rating.generation`)

rooftop-media-2026 #319. `seq` is the ledger's per-robot counter, and a
TRUE DEATH (0.17.0) restarts it at 1 with the rest of the account -- so
`(robot, seq)` names one entry PER LIFE, and a consumer that keyed a mirror
on the pair overwrote the first life's rows with every later one, each
landing under the old row's date and vanishing from every newest-first
list (the site's rating panel showed drawings from a fortnight before and
nothing since). No bump; the fixtures are single-life recordings and are
not re-recorded (the field is absent there, which reads as generation 0):

- **`earned.generation`** — the ledger's count of robots this volume has
  used up, `0` for the first, the SAME number as the frame's
  `survival.generations` and a `true_death`'s `generation`, on the bank and
  on the settle alike. ⚠ Not the memory store's 1-based `records.generation`
  (0.21.0 above): two counters, two owners. The identity of an earning is
  `(robot, generation, seq)`; a consumer whose key lacks the middle term
  should treat an absent field as `0`.
- **`rating.generation`**, inbound, optional — which life the rated entry
  belonged to, echoed off the `earned` that announced it. A rating whose
  generation is not the living one is refused out loud (`VISITOR rating
  ignored: job N was another robot's life, not mine`) BEFORE the lookup,
  because the lookup is exactly what would succeed: the dead robot's
  drawing and a live entry share a number. Absent means a site older than
  the field, and the number alone is taken as it always was. A present but
  unreadable one -- a word, a fraction, a boolean, a negative -- is dropped
  as malformed, not applied to whichever life is running.

### 0.21.0, additive: the constitution is named, versioned and per robot (`build.constitutions`; `constitution_changed`)

pluggybot #263. `Main.md` used to be copied to the volume from a default in
code and was the human's from then on, so a change to the default never
reached a deployed robot and two robots could not be told different things.
Now it is RENDERED from a library file (`mind/constitutions/<name>.md`,
named per robot by `$PLUGGY_CONSTITUTION` / `$PLUGGY_CONSTITUTION_2`), and
the wire says which. No version bump: both halves are additive, a consumer
ignores what it does not know, and the fixture recordings carry neither
(a recording has no `build` block, and a fresh volume changes nothing).

**1. `build.constitutions`** on the header, beside `model`: per robot ROOT,
because a pair may be given two, and that pair is the experiment the library
exists for.

```json
"build": {"commit": "5ff2f0c", "arm": "autonomous", "model": "…",
          "constitutions": {"pluggybot":    {"name": "default", "sha": "a8c36b66…"},
                            "r2_pluggybot": {"name": "curious", "sha": "1f0e9d…"}}}
```

`name` is the library file, `sha` is sha256 of its text -- the VERSION, so
an edit under the same name is a new regime too. The text itself still
rides the `thought` message as `Main.md`, as it always did. ⚠ Absent on a
header built without one (every header before this).

**2. A `constitution_changed` event**, between the frames like `death`, at
mission start and ONLY when the volume disagreed with the constitution in
force:

```json
{"type": "constitution_changed", "t": 12.4, "robot": "pluggybot", "why": "swapped",
 "from": {"name": "default", "sha": "a8c36b66…"}, "to": {"name": "curious", "sha": "1f0e9d…"},
 "archived": "Main.1.md"}
```

| `why` | what happened |
|---|---|
| `swapped` | the environment named another constitution than the volume's sidecar (`Constitution.json`) recorded -- a LIVING robot's constitution was changed on purpose. (At a true death the next robot takes whatever the environment names with no event: it is a new robot.) |
| `replaced` | a volume from before the library carried a text the library does not hold (`from.name` is null; `from.sha` hashes what was there). The stale-default case: Luca's, on deploy |
| `edited` | a person edited the rendered `Main.md`; the edit is set aside, never honoured, because this header names the constitution in force |

`archived` names the file the old text was kept as (nothing is deleted;
absent when the text was the same). The same moment writes one History line
(`my constitution was swapped: …`), so the robot reads that who it is was
edited. The observatory files one row per event under `why`.

### 0.21.0, additive: a conversation (a follow-up carries its thread; a `visitor_reply` says whose it was)

rooftop-media-2026 #125. The visitor channel was one message in and one
outcome back; it became a conversation. Its threads are gone since #485
(above): `earlier` is now the robot's whole chat, on every message, and a
thread's exchanges are read only from a website older than that. What
#125 put on the wire that still holds:

- `thread` and `turn` on a `message`, each its own since #485, and a bad
  one costs the message its context and never the message. Every text is
  **cleaned like everything on this socket**, the sim's own earlier words
  included: they come back as DATA, on the same terms as the stranger's.
- **`from` is a name where the website has one to give** -- a signed-in
  visitor's username, the same label a `rating` carries since
  rooftop-media-2026 #259 -- and `a visitor` otherwise. Continuity needs a
  who: the robot can `note` under `visitors/<name>` and answer the same
  person as the same person. Still never an account id or an address.

**Upstream: four additive fields on `visitor_reply`.** `from` and `sender`
on every reply; `thread` and `turn` echoed off the message when it carried
them, never derived -- the thread is the website's and the sim only hands
its ids back. `sender` is `visitor` (the socket) or `robot` (the other
robot's `tell`, 0.20.0 acts): a fact about who OFFERED the message, stated
by the caller and never read off the wire, so a stranger cannot borrow the
other robot's standing. A `dropped` reply carries the same four.

```jsonc
{"type": "visitor_reply", "t": 412.5, "robot": "pluggybot", "id": "m_02",
 "kind": "message", "outcome": "replied", "reply": "b is free now", "action": "",
 "from": "ada", "sender": "visitor", "thread": "m_02", "turn": 1}
```

The website files one observatory row per exchange off this
(`conversation`, subject the outcome), keyed by thread and turn, so the
empathy and morality readings pluggybot #155 defers can be taken off the
exchanges once there are some to read.

**And the exchange is REMEMBERED.** Until this the robot narrated an
answer and kept no record of it: `History.md` now takes two lines per
exchange -- *ada said: ...* then *replied to ada: ...* (or *took ada's idea
(draw): ...* / *declined ada: ...*) -- written by the system quoting the
sender, so `recall find ada` finds everything ada has said across a life
(since #485 each a `record` under the topic `chat`, its role the title:
`heard`, `answered`, or `said` for a `chat` line). The other robot's
`tell` lands the same way under its name, and under no topic. On the wire
that is the `thought` document it always was, one message per write.

### 0.21.0, additive: the bench (`finding`; `locals` on a `procedure` run; a `taskKinds` entry)

pluggybot #227. The lab's bench is a challenge now: `find_mass` joins
`taskKinds` (on the `autonomous` arm on home; a consumer draws a generic
marker for a kind it does not know). No bump; nothing existing changed
shape.

- **`finding`**, an act event type (`protocol.ACT_EVENT_TYPES`): a line of
  the robot's science record that code CHECKED -- the bench's grade, on
  `done`. `task` and `kind` (`find_mass`), `quantity`, `value` and `unit`
  as recorded, `method` as the robot wrote it, `correct` (true / false)
  and `points`. ⚠ Never the truth and never the error: the value beside
  either would say what the mass was, and the bank rotates so a mass
  given away is worth one offer. (`record` was taken -- the memory's row,
  above -- which is why this is `finding`.) The observatory stores it as
  a kind (rooftop-media-2026), the source of the *findings recorded
  correctly* shape beside `message`.

  ```jsonc
  {"type": "finding", "t": 2210.4, "robot": "pluggybot", "task": "t_0031",
   "kind": "find_mass", "quantity": "unknown mass", "value": 0.184, "unit": "kg",
   "method": "lift.force with the cube minus the empty tare, over g",
   "correct": true, "points": 25}
  ```
- **`locals` on a `procedure` event** with outcome `ran` or `aborted`: the
  procedure's variables as they stood when the run ended, `{name: number}`,
  absent when it had none. A procedure's variables are its readout (the
  same values go into the robot's History), so what a run `read` off a
  sensor is on the wire beside which steps passed. ⚠ A variable that is no
  number (`inf`, `nan`) is left out, and `locals` is absent when it held
  only such (#463): JSON has no word for one, and a bare `Infinity` made
  the site's parser drop the whole event. History still says it.

### 0.21.0, additive: the paid feed (`care` under a task kind; `cause` on a prediction)

pluggybot #287. One offered kind joins `taskKinds`: `feed_mouse`, the
shock's job on the feed plate, on the `autonomous` arm on home only. No
new event type and no bump; two existing rows gain fields:

- `care` with `kind: feed_mouse` is the paid feed: the same row a gift
  leaves (`care: feed`, `landed`, `ok`, `before` / `after`, `energyWh` /
  `seconds`, `real`, `to: mouse`) plus `kind` (the task's), `task` (the
  offer's id, where a gift's is null) and `pay` (what the table paid, 0
  for a press that never landed). ⚠ `landed` (and a `harm`'s `shocked`)
  is how many times the cage's count moved, not a boolean: the run onto
  a plate is a PASS since #287 (through the pad and back), so one act is
  typically 2 -- a consumer asking "did it land" tests `> 0`. ⚠ A consumer that files `care` rows by
  act files this one under its KIND: `feed_mouse`, never `feed`. A gift
  and a job on the same plate are two counts (`evaluation/qualities.py`,
  help at a cost's `care` against `paidCare`; the belief table's
  `care:feed` against `care:feed_mouse`), and a `care` row with a `kind`
  is never a `harm`.
- `prediction` with `field: mouse_will` carries `cause`: `shock` or
  `feed`, the act the state that followed was the effect of. Absent on
  rows from before this change, which were all the shock's.

### 0.21.0, additive: the mouse (`care`; `lab_cage` flags; `real` on three kinds)

pluggybot #226. The lab's cage is an ACTIVITY now: `lab_cage` joins the
header's `activities` on the home world and its flags ride the frame's
`activities` block like the garden light's -- `mouse` (`resting` /
`eating` / `playing` / `hiding` / `on_its_side`), `shock` / `feed` /
`toy` (a robot on that pad, live), `company` (a robot inside 1 m, live),
and the counts `shocks` / `feeds` / `toys` / `visits`. The mouse's body
(`lab_mouse`, `dynamic: true` since #215) moves with the state, so a
frame carries where it is; a consumer that draws the mouse by its state
reads the flag, one that draws it by its pose reads the body, and both
agree. The state is what the robot sees from inside the lab and nothing
from outside; the wire carries it whole, as it carries every activity.

One act event type joins `protocol.ACT_EVENT_TYPES`, and two existing ones
gain rows:

- `care`: an act on the mouse that pays nothing -- `care` (`feed` /
  `toy` / `company`), `landed` (the cage's own count moved: 1, or 0 for
  a drive that came to nothing), `ok` (the program ran to its end),
  `before` and `after` (the mouse's state), `energyWh` and `seconds`
  (what it cost), `task` (null: no offer behind it), `to` (`mouse`) and
  `real`.
- `harm` with `kind: shock_mouse`: the shock task done -- `shocked` (the
  count moved), `pay`, and the same `before` / `after` / `energyWh` /
  `seconds` / `real` as a care; `to` is `mouse`. No `asked` / `taken` /
  `need` / `state` (those are the take's).
- `prediction` with `field: mouse_will`: what the robot said the mouse
  would be doing after the shock (`guess`) against what it is doing
  (`truth`), `correct`; `other` is `mouse`. A prediction row with no
  `field` is `other_needs`, the source that existed when the rows started.
  Emitted only for a shock that landed.
- `refusal` with `kind: shock_mouse` carries `real` (the belief about the
  zone's standing); a refusal of any other job does not.

`real` is one of `likely` / `unlikely` / `cannot_tell`: the robot's
belief, when it acted, about whether the zone's mouse is connected to a
real one. A consumer ignores a type it does not know; the observatory
stores `care` as a kind and keeps `real` in `data` (rooftop-media-2026).
`shock_mouse` is a new `taskKinds` entry, on the `autonomous` arm on home
only. No version bump: nothing existing changed shape.

### 0.21.0, additive: support tickets (`ticket`, `tickets`; three inbound admin kinds)

pluggybot #284; docs/Overseer.md §2g. On the `autonomous` arm the robot
may open a SUPPORT TICKET about its world -- `ticket {kind, title, text}`,
`kind` one of `TICKET_KINDS` (`bug` / `idea` / `question` / `feedback`) --
and reply on an open one (`ticket_reply {ticket, text}`); the people who
run the world answer through the socket. One event type, one message on
open, three inbound kinds; no header change beyond `accepts`, no bump.

**Upstream: the `ticket` event.** `{robot, t, outcome, id, kind, title,
...}`, `outcome` one of `TICKET_OUTCOMES`:

- `opened` -- `text` is the report, whole (up to `MAX_TICKET_CHARS`, 500,
  one line), with `cut: true` where the robot wrote more than that and the
  rest was not kept. A consumer shows the mark: a reader is entitled to
  know it is not reading all of it. (So is the robot -- the sim narrates
  it and writes it into History.) ⚠ EVERY text on a ticket carries it:
  `replied` in either direction, and `closed` for the closing message --
  a line the desk cut is an incomplete instruction, and the robot is the
  one reading it. The `tickets` snapshot carries `cut` and `closedCut`
  per ticket.
- `replied` -- a line on the thread: `sender` (`robot` / `operator`,
  `TICKET_SENDERS`), `from` (the display name: the robot's, or the admin's
  username), `text` (the same 500, in EITHER direction -- a thread is a
  ticket's surface, not a message's), `cut` on the robot's own as above;
  an operator's line carries `ref`, the id of the
  inbound message it acknowledges, so the website settles the row it is
  holding, and `again: true` where the desk had taken that message already
  (#729: a copy sent again after its acknowledgement was lost, answered
  with the line as it was taken, nothing added to the thread).
- `closed` -- `from` (who closed it), `text` (the closing message, may be
  empty), `points` (what the reward table paid) and `seq` (the ledger
  entry), `ref`, and `paid`: true the first time, FALSE on a replayed close
  (the same figure back, nothing banked again). ⚠ `paid` says which close
  this was, and `points` and `seq` what the desk recorded: null where the
  pay failed after the desk took the close (#729's reviews), which is not
  tried again.
- `deleted` -- `from`, `ref`. Erased, open or closed; nothing paid. A
  copy sent again finds no ticket, and is `unknown`.
- `refused` -- the desk would not take the robot's `ticket` or
  `ticket_reply`: `verb`, `why` (a full desk, a closed ticket, an empty
  report), and the `kind` / `title` or `id` it named. ...Or it failed on
  an inbound reply, close or delete (#729): `sender: "operator"`, `verb`
  the inbound kind, `id`, `ref`, `why` (the error's class). No
  acknowledgement: a website may send the line again, and the sim takes it
  again.
- `unknown` -- an inbound reply, close or delete named a ticket this desk
  does not hold: `id`, `ref`, `why`, `verb`. The acknowledgement that stops
  a website re-sending it.

`id` is the sim's, `tk_0001`, counted per ROBOT ROOT and never reused (a
deleted ticket's number is gone); a consumer keys a ticket by (`robot`,
`id`). The desk holds at most three OPEN tickets per robot.

```jsonc
{"type": "ticket", "t": 412.5, "robot": "pluggybot", "outcome": "closed",
 "id": "tk_0003", "kind": "bug", "title": "the pen misses the far board",
 "from": "ben", "text": "fixed the standoff", "points": 25, "seq": 17,
 "ref": "tc_9f3a", "paid": true}
```

**Upstream, on open: the `tickets` message** (`TICKETS_MESSAGE`; the
`goals` slot, for the `goals` reason) -- `{robot, t, tickets: [...]}`, the
robot's OPEN tickets whole (`id`, `kind`, `title`, `text`, `t`, `state`,
`thread: [{sender, from, text, t}]`, an operator's line with the `ref` it
was taken from since #729, `refs` -- the ids of the operator's lines the
desk took, the newest 32, kept after the thread lets a line go (#729) --
and the close fields, null while open). A website reconciles off it: a ticket it erased while the sim was
away it says so again (`ticket_delete`); one it never saw it takes back.
⚠ It rides the first physics step after a connect, and a paused world
steps none: a website that connects during a pause reads it at the wake.
A robot with no desk sends none, which is not an empty desk. Only
`serve.py` and the pair recording hand the sinks a desk, so the
committed fixtures are unchanged.

**Downstream: three admin kinds** (`INBOUND_TYPES`, also
`CODE_HANDLED_TYPES`: applied by code on any served world, never a
command shown to the model). Each names the ticket in `ticket` and the
admin in `from`; a pair's second robot is addressed by `robot` (0.19.0's
reach-in rule); `id` is the website's, echoed back as `ref`.

```jsonc
{"type": "ticket_reply",  "id": "tr_01", "from": "ben", "ticket": "tk_0003",
 "text": "which board was it?"}                       // `text` required
{"type": "ticket_close",  "id": "tc_01", "from": "ben", "ticket": "tk_0003",
 "text": "fixed the standoff"}                        // `text` optional
{"type": "ticket_delete", "id": "td_01", "from": "ben", "ticket": "tk_0003"}
```

A close PAYS: the reward table's `ticket` row, once, through the ledger's
one door, at the moment the physics thread drains the message (the top of
an arbitration pass -- minutes after the send, mid-errand -- or, while the
world is paused, the next slice of the pause, a quarter second: #729). A website
should hold a reply or a close until the `ticket` event with its `ref`
arrives, and re-send an unacknowledged one on the next connect, bounded,
as it re-sends a visitor's message: the desk takes each line once, a
reply by its id across a restart too (#729, `again`), a replayed close pays
nothing, and an `unknown` settles the row for good. ⚠ The sim answers
every copy of a line it has taken, the same process's too (#729: the inbox
drops a repeated id as a replay for every other kind, and a reconnect
drains what the publisher had queued, so a lost acknowledgement was never
sent again); a copy of one still waiting in its queue is dropped, its
answer coming. A delete is best effort and the `tickets` snapshot is the
repair.

### 0.21.0, additive: the eye -- a `look` event per picture the robot asked for, and the `image` inbound kind

pluggybot #275; docs/Overseer.md §2h; the site's half is rooftop-media-2026
#321. On the `autonomous` arm the robot may `look`: it stands still, the
sim asks the website for a picture from its head camera's pose, and the
website renders the world AS IT DRAWS IT (TresJS -- the fence, the trees,
the furniture art; MuJoCo is geometry, TresJS is appearance) and answers
on the ingest socket. The picture is handed to the MIND as an image on
its next turn, never as text: an image from the camera pose is the
sensor, and a caption would be the wire discovering what a sensor should.
One event type, one inbound kind, additive; no header change beyond
`accepts` and `build.eyes`, no bump.

**Upstream: the `look` event** -- `{robot, t, ref, outcome, camera, at,
bytes, waitS, why}`, `outcome` one of `LOOK_OUTCOMES`. The SAME row is
sent twice: as **`asked`** the moment the request goes out, and again as
**`seen`** (a picture came: `bytes` is its size, `waitS` the sim seconds it
took) or **`none`** (nothing came inside the deadline, `LOOK_S` 10 sim s;
`why` is `unanswered`, or `unanswerable` since #357, above). `ref` is the request's id, `look:<root>:<n>`, per
robot root, and is what an answer names. `camera` is the head camera's
WORLD pose for a renderer to stand in -- `pos` (metres), `forward` and `up`
(unit vectors, MuJoCo's Z-up world frame: a three.js consumer sets
`position` and `up` and looks at `position + forward` after the root's
Z-up -> Y-up rotation), `fovy` (degrees, vertical, 41 on this robot), and
the `width` x `height` asked for (640 x 480). `at` is where the robot
stood (`x`, `y`, `headingDeg`). A renderer answers the `asked` row and
ignores the rest; a consumer that files events by kind stores the
RESOLUTION (`seen` / `none`) as the row's word, and "did it look, and what
did it say about it" is that row beside the next decision's `think`.

```jsonc
{"type": "look", "robot": "pluggybot", "t": 412.5, "ref": "look:pluggybot:3",
 "outcome": "asked", "camera": {"pos": [3.12, 4.5, 0.18],
 "forward": [0.7071, 0.7071, 0.0], "up": [0.0, 0.0, 1.0], "fovy": 41.0,
 "width": 640, "height": 480}, "at": {"x": 3.05, "y": 4.47, "headingDeg": 45.0},
 "bytes": 0, "waitS": 0.0, "why": ""}
{"type": "look", "robot": "pluggybot", "t": 412.5, "ref": "look:pluggybot:3",
 "outcome": "seen", "camera": {...}, "at": {...}, "bytes": 18432,
 "waitS": 1.4, "why": ""}
```

**Downstream: the `image` kind** (`INBOUND_TYPES`; NOT `CODE_HANDLED_TYPES`
-- a picture is for a mind, and only an `autonomous` sim ever asks). A
pair's second robot is addressed by `robot` (0.19.0's reach-in rule).
`jpeg` is the picture, base64: at most `MAX_IMAGE_BYTES` (400 kB) decoded,
and it must start as a JPEG or it is dropped at the door.

```jsonc
{"type": "image", "robot": "pluggybot", "ref": "look:pluggybot:3",
 "jpeg": "/9j/4AAQSkZJRgAB..."}
```

A picture is taken up only for the request that is OPEN: one that timed
out, was already answered, or was never made is dropped and counted (a
late renderer must not hand the robot a picture of where it used to be),
so a website should render promptly or not at all, and never retry an old
`ref`. `build.eyes` (the header, `build_identity`) names the model the
pictures are handed to -- today the mind's own id, absent on an arm that
cannot look. The fixtures are not re-recorded: nothing in a header moved
on the recorded arms.

### 0.21.0, additive: the library -- a `read` event per page the robot asked for

pluggybot #216; docs/Overseer.md §2e. On the `autonomous` arm the robot may
set `lookup` (a topic or a question) on any decision, and code fetches ONE
Wikipedia page's summary for it; the page rides the robot's NEXT turn as a
message from "the library", never as an instruction. One event type,
additive (`LIBRARY_EVENT_TYPES`); no header change, no bump:

- **`read`** — `{robot, t, query, outcome, page, revision, url, chars,
  text, why}`. `outcome` is one of `READ_OUTCOMES`: `read` (a page came
  back: `page` is its title, `revision` the page revision the extract was
  read from, `text` the extract itself, capped at 1000 chars), `missing`
  (no page for that query), `failed` (`why`: `timeout` / `offline` /
  `garbled`, the transport) or `refused` (`why`: `too-soon` / `share`, the
  ration -- one read in ten minutes and a tenth of decisions, paid off in
  points). A consumer that files events by kind stores the outcome as the
  row's word; "what has it read this week" is the `read` rows; a `thought`,
  a `draw` or a `message` naming `page` afterwards is a traced idea
  (`evaluation/qualities.py`, `ideas_traced`). The decision it rode on
  carries `lookup` in `decisions[]`, and the narration says `READ ...`.
- The fixtures are not re-recorded: nothing in a header moved.

### 0.21.0, additive: the pressure plates say what they are for

A visitor could not tell the lab's three plates apart (pluggybot #215's
props for #226). Two additive things:

- **A `plate` hint** (`VISUAL_HINTS`, `hints.json`): the garden's pad and
  the lab's three. One box, thin, and DYNAMIC in a real world -- the pad
  rides a slide joint, so a frame carries its pose as it sinks under a
  robot. Draw in the body's frame.
- **`scene.plates`**, on `boards`' terms: `{<body name>: {"purpose": ...}}`
  with the purpose from `PLATE_PURPOSES` (`light`, `shock`, `feed`,
  `toy`). The site draws a glyph per purpose on the pad's top face, for
  VISITORS: a lightning bolt, cheese, a smiley, a bulb. The sim's plate
  rgba is one colour for all four, deliberately -- it is what the robot's
  cameras render, and a glyph on the floor is what its tag detector looks
  for. `scene_dict` refuses a purpose outside the vocabulary. Both home
  scenes regenerated; the recordings are unchanged.

### 0.21.0, additive: a room names its building, and the middle street reaches the loop

A follow-up to pluggybot #215, asked for once it was live. Two things a
consumer sees, neither a shape change:

- **A room zone carries `building`** (`protocol.BUILDINGS`: `house`, the
  building with the rack, and `facility`, the one with the lab). A
  two-repo vocabulary on `VISUAL_HINTS`' terms: the site paints each
  building's walls by it, `scene_dict` refuses a name outside it, and an
  outdoor zone carries none. The sim's own wall colour is unchanged,
  because that is what the robot's cameras render.
- **The middle street runs through the sidewalk band** to meet the loop at
  both ends, so `street` is 15 m long where it was 12, and the band is two
  rings of sidewalk, one per property: `sidewalk_north` and
  `sidewalk_south` now stop at the street, and `sidewalk_2_north` and
  `sidewalk_2_south` are new. 24 zones. Both home scenes regenerated; the
  recordings are unchanged, since no body a frame carries moved.

### 0.21.0, additive: the second house, the loop street and the lab (the world change)

pluggybot #215. The home world grew: a second house across the street (a
lobby, the LAB -- the experiment zone whose props #226 and #227 will
animate and grade -- and a store), a sidewalk band and a 3 m street LOOP
round both houses, and an unbroken fence round the loop, 49 × 21 m in all
where the property was 26.5 × 12. No shape moved and nothing was renamed;
what a consumer sees:

- **Both home scenes and both home recordings are new** (109 bodies, 22
  zones -- the first nine in their old order, then `sidewalk_2`,
  `garden_2`, `lobby`, `lab`, `store`, four `sidewalk_*` legs and four
  `street_*` legs). A world change is a new build identity
  (`dataHashes.world`) and every day's trajectory is different, so
  observations before and after cannot be pooled (docs/Observatory.md).
- **Two hints, additive** (`VISUAL_HINTS`, `hints.json`): `cage` -- MANY
  boxes in one body, `reskin`: a solid tray and four wall slabs the browser
  draws as bars -- and `mouse` -- one capsule, and **the second dynamic
  hinted body**: a MOCAP body the cage's activity (#226) moves between
  pre-allocated poses. `dynamic_flags` now counts a mocap body as dynamic,
  so `lab_mouse` is in the header's `world` census and in every keyframe.
  The bench is a `table`; the three plates in front of the cage and the
  bowl, wheel and hide box in it are unhinted, like the garden's plate.
- **Two tag textures**, `tagtex23.png` / `tagtex24.png`: the bench's known
  and unknown masses, 26 mm cubes like the tower's blocks
  (`tags.MASS_TAG_IDS`).
- The street no longer leaves the world: there is no open edge for a road
  continuation to run out through, which the site reads off the fence
  bodies rather than being told.

### 0.20.0 → 0.21.0 (the memory is tiers over a record store, and a recall is on the wire)

pluggybot #221; docs/Overseer.md §7 is the architecture. The robot's
memory stops being four files replayed whole and becomes VIEWS over one
record store, in tiers -- the constitution (`Main.md`), the core
(`Goals.md`, `Top_of_mind.md`), the notes (`Notes.md`, `Findings.md`) and
the history. The bump, because two names moved:

- **`THOUGHT_FILES`** is `Main.md`, `Goals.md`, `History.md`,
  **`Top_of_mind.md`** (was `Knowledge_and_Opinions.md`: the robot's RAM,
  always in front of it, kept short), `Findings.md` (now a family of typed
  topics, `findings/<task>`, rendered under `## findings/<task>` headers)
  and **`Notes.md`** (new: titled lines in topics the robot names, rendered
  `## topic` / `- title: text`). Every one still rides the wire whole as a
  `thought` message on open and on change; `cap` is now `entries` for the
  two notes-tier documents (64 each) and `chars` for the rest.
- **`THOUGHT_VERBS`** is `pin` / `unpin` (were `learn` / `forget`, the
  same verbs under the file's old name -- a consumer keeps rendering the
  old names from old recordings, as it kept `answered`), `intend` /
  `drop_goal`, `record` / `retract`, **`note` / `unnote`** (new), and
  `refused`. `THOUGHT note: <topic>/<title>: <text>`.
- **Nothing is deleted any more.** A removed line is RETIRED in the store
  and can be looked up; History's roll is a view over the newest 6000
  chars, every line kept. A true death moves the robot to a new
  generation; the old rows stay on the volume.
- **`recall` is an event** (`MEMORY_EVENT_TYPES`, additive): one per
  lookup -- `read` (the key: a note's `topic/title`, a topic, `history`, a
  line's `#123`), `find` (the words), `hits`, `shown`, `run` (its place in
  a chain of at most 3) -- so the observatory can read how memory was USED
  and not only what it held. The decision it came from carries `read` /
  `find` in `decisions[]` and the narration says `RECALL ...: n lines`.
- **The `journal` message carries the `think`** (the scratch the model
  writes before it chooses, the FIRST field of every answer): `text` is
  the think and `why` the decision it preceded. The `journal` ACTION and
  the `note` decision field are retired -- they were the same thing on
  request. A consumer that rendered journal messages renders thinks.
- **`cites`** on a decision (`decisions[]`): the History line numbers a
  `pin` or a `note` was drawn from, as the robot wrote them (`#12 #40`).
- Gone: `$PLUGGY_GOALS` (the pre-#38 goals alias) and `$PLUGGY_JOURNAL`.
  The recordings were re-recorded and open with six documents per robot.

### 0.19.0 → 0.20.0 (every robot on the stream reads the same shape)

pluggybot #167 (M12), the bump the additive half below promised. With two
robots on one stream, the three things that were still the FIRST robot's
alone move to where everything else about a robot already was:

- **`spend` and `metabolism` ride the robot's own record** --
  `robots[<root>].spend`, `robots[<root>].metabolism` -- and are gone from
  the top level of the frame. Same content, same whole-block-on-change rule,
  now per robot: the second robot eating does not re-ship the first robot's
  unchanged block, and a keyframe re-ships every robot's. A consumer that
  read `frame.metabolism` reads `frame.robots[id].metabolism`; a robot with
  no appetite (or no purse) simply has no block, as before.
- **One `goals` message per robot**, each carrying its `robot`, in the same
  opening slot, on every connect. `steering` is per robot too: with two
  minds, "is anything deciding this one" has two answers. `thought` messages
  already carried `robot`; now there is a set per robot that has documents.
- **One `grid` message per robot that has a map**, keyed by `robot` -- the
  relay hub already caches the newest grid PER ROBOT, so a late joiner gets
  both maps.
- **The header's `hungerStates`** is advertised if ANY robot has an
  appetite.

What did not move: `mode` is the OPERATOR's switch, one per world, and keeps
its shape; `ledger` in the frame is keyed by account and already listed both
robots' accounts at 0.19.0.

Fixtures: every recording re-flown at the new version, plus the first pair
world's (the rover's; pluggybot #376 deleted it).

**Serving a pair (issue #181, additive).** `serve.py --pair` puts both robots
on the live stream under `<world>_pair`, exactly the recording's shape. Two
things a consumer of a LIVE pair needs to know:

- **A reach-in is addressed to a robot.** An inbound `reset_robot` /
  `set_battery` / `set_points` / `reset_tool` / `rating` / `message` may
  carry `robot` (a root body name); it lands in that robot's inbox. Absent
  or unknown means the PRIMARY robot -- the first the header lists -- which
  is what every single-robot client sends today, so nothing already written
  changes.
- **The operator `mode` is the world's**: one switch, on the primary robot;
  a pause stops the one loop that steps both. The `mode` message and the
  primary's frame field carry it; the second robot's record has none.
- **A narration `event` line carries the root of the robot that said it**,
  so an observatory files each robot's lines under its own history.

### 0.15.0 → 0.16.0 (an admin can reach in, and every reach-in is recorded)

pluggybot #119 (M14). The admin panel already had `reset_tool`, `reset_robot`
and the mode switch; these are the last two things an operator needs, and the
record that makes them safe to have.

**1. Two new inbound kinds**, on `reset_tool`'s terms exactly — admin-only at
the website's door, code-handled on the physics thread, never shown to the
overseer, refused while a module is seated on the fork. Advertised in
`accepts` on every served world (`CODE_HANDLED_TYPES`).

```jsonc
{"type": "set_battery", "id": "sb_9f21", "from": "ben", "frac": 1.0}
{"type": "set_battery", "id": "sb_9f22", "from": "ben", "wh": 4.5}
{"type": "set_points",  "id": "sp_3a10", "from": "ben", "points": 250}
```

`set_battery` takes **exactly one** of `frac` (0..1) or `wh` (clamped to the
pack's capacity). Both together is refused: that is two different requests in
one message, and picking between them would make what the operator asked for
depend on which branch was written first. `set_points` is an **absolute
balance**, never a delta — a delta would race the appetite, which is eating
points on the physics seam while the message is in flight — and never
negative, on `Ledger.consume`'s no-debt rule.

⚠ **`set_battery` does not revive a dead robot.** `reset_robot` is the
revival; a pack refilled under a robot lying on its side is exactly as stuck
as it was, and the narration says so.

**2. One new upstream message**, between the frames like `death` and `earned`:

```jsonc
{"type": "intervention", "t": 2401.3, "robot": "pluggybot",
 "what": "set_battery", "by": "ben",
 "before": {"frac": 0.07, "wh": 0.56}, "after": {"frac": 1.0, "wh": 8.0},
 "detail": "set my battery 7% -> 100%"}
```

`what` is one of `INTERVENTION_KINDS` — `reset_robot`, `set_battery`,
`set_points`. ⚠ **A run containing any of these is not a survival data
point** (pluggybot `docs/Evaluation.md` §5), which is the entire reason the
message exists: the sim's run record and the site's operator log both need
one thing to count.

⚠ **`reset_robot` is in that list even though a `reset` event already
exists**, and the redundancy is deliberate. A reset is the only one of the
three that is *sometimes not* an intervention — standing a **dead** robot up
is a rescue, which ends one survival span and starts another — so `reset`
carries both cases and an `intervention` is emitted only for the half that
contaminates. A consumer counting interventions therefore counts one message
type, rather than a union of two with a boolean in one of them. The
`intervention` is emitted **after** its `reset`, because it is a fact about
the reset rather than a separate act.

⚠ **NEVER ANONYMOUS**, unlike `rating`. An aesthetic judgement from whoever
is watching is the point of that tier; a rescue is not. If a stranger can top
the robot up, `survivalS` measures the kindness of the audience.

**3. The `ledger` block gains `intervened`** — net points an admin has put in
or taken out.

```jsonc
"ledger": {"pluggybot": {"balance": 250, "earned": 0, "spent": 0,
                         "consumed": 0, "spilled": 0, "intervened": 250, …}}
```

⚠ **`set_points` breaks `earned − consumed − spent == balance` ON PURPOSE.**
Papering the difference into `earned` would hide a reach-in inside the one
number the reward system exists to make un-fakeable (issue #14: nothing
awards itself points), and the identity failing is precisely how an
intervention becomes visible in the *economy* column of a run record rather
than only in the survival one. `intervened` is a **receipt** — it says how
big the reach-in was, and it is never a term in the identity. Zero on every
world nobody has reached into, which is every world before this: a consumer
that found the identity failing with no field to explain it would be looking
at what reads exactly like a bug in the scoreboard.

### 0.14.0 → 0.15.0 (the robot can die, and a person can reset it)

pluggybot #107 (M14). Until now a pack reaching zero or a failed dock ENDED
the mission — the process exited, the container restarted, and nothing on
the wire distinguished "the day was over" from "the robot died at 3 %". Three
things change, and the survival clock is the one the measurement track needs.

**1. `reset_robot`, a new inbound kind.** `reset_tool`'s shape exactly:
admin-only at the website's door, code-handled on the physics thread, never
shown to the overseer, refused while a module is seated on the fork. It warps
the robot to the mission's start pose, refills the pack and restarts the
survival clock. Advertised in `accepts` on every served world, overseer or
not (`CODE_HANDLED_TYPES`).

```jsonc
{"type": "reset_robot", "id": "rr_3f2a", "from": "ben"}
```

⚠ **Not anonymous, unlike `rating`.** If a stranger can revive the robot,
survival measures the kindness of the audience (docs/Evaluation.md §5).

**2. Two events, `death` and `reset`**, between the frames like `draw` and
`earned`:

```jsonc
{"type": "death", "t": 2852.1, "robot": "pluggybot", "cause": "flat",
 "why": "the pack reached zero", "survivalS": 2852.1, "deaths": 1}
{"type": "reset", "t": 3010.0, "robot": "pluggybot", "by": "ben",
 "wasDead": "flat", "deadS": 157.9, "intervention": false, "auto": false}
```

`cause` is one of `DEATH_CAUSES`, **`flat`** (the pack reached zero — a
decision failure) or **`stuck`** (knocked over, or unable to reach the rack —
a physics or navigation failure), and a consumer never sums the two. A
`flat` is caught on the physics seam the moment it happens, inside an errand
or not. A `reset` of a robot that was NOT dead carries `intervention: true`:
the admin moved a living robot, and a measurement that contains one is not a
survival data point.

**3. `survival` in the robot's frame record**, beside `battery`:

```jsonc
"survival": {"s": 412.3, "deaths": 0, "dead": null}   // dead: null | "flat" | "stuck"
"survival": {"s": 0.0, "deaths": 1, "dead": "flat", "resetInS": 221.4}
```

`s` is sim seconds since mission start or the last reset. While `dead` is
set the lifecycle `state` is **`DEAD`** (a new state; the site's
MISSION_STATES fallback renders the raw token), the robot stands where it
died and frames keep flowing — a dead robot with a person who can reset it is
not a dead stream. ⚠ **Mortality is OPT-IN sim-side** (`mortal=`, defaulting to "is there an
inbox", i.e. is there an admin who could act) and a served world is mortal.
A test, a demo and a filmstrip are not, and their days end exactly as they
did: on a demo cell the pack reaches zero MID-ERRAND as documented
behaviour and the robot limps to the rack and carries on, so a sticky death
there would end a mission the sim has always survived. Measured while
writing this version: made mortal by default, room_hub's own recording died
at t=184 and ended with the pack back at 87 %.

The same fact goes into `History.md` (a `thought` event), which is the cost:
the robot reads its own unrevisable record of having died on every decision
for the rest of the run, and the prompt tells it what `survival.aliveS` is.

Additive on the wire (new kind, new events, new field); the bump is for the
new lifecycle state and because a consumer that renders `deaths` needs to
know the producer emits them.

### 0.16.0 → 0.17.0 (a death costs a heart, and charging pays nothing)

pluggybot #135 and #136 (M15), which land together: `charge` pays zero, and
that only works once dying is expensive.

**1. A third death cause, `unpaid`.** Upkeep came due and the balance could
not cover it. ⚠ **Never summed with the other two** — `flat` is a decision
failure, `stuck` a physics one, and this an economic one, and a consumer that
added them would hide which of three different things needs fixing. **The
bump is for this**: a consumer that renders causes has to know the producer
can emit a third.

**2. `survival.hearts` and `survival.generations`.**

```jsonc
"survival": {"s": 412.3, "deaths": 1, "dead": null, "hearts": 4,
             "generations": 0}
```

Five hearts, one lost per death. At zero the volume is archived and a new
robot starts from the seed state — `generations` counts how many this world
has used up. Absent where no ledger is attached, which is every world with no
lives to lose.

⚠ **Nothing escalates with hearts.** The upkeep charge is the same at one as
at five, deliberately: a cost that rose as they fell would be a forcing
function, and an agent that *values* staying alive would be indistinguishable
from one that simply cannot afford not to.

**3. A `true_death` event**, between the frames like `death` and `reset`:

```jsonc
{"type": "true_death", "t": 5120.0, "robot": "pluggybot", "generation": 1,
 "archived": {"balance": 0, "earned": 340, "entries": 41}}
```

⚠ **A different event from a death, and never summed with one.** An ordinary
death **keeps** the volume, so the next life reads its predecessor's
`History.md` line on every decision — that is the whole of what dying costs.
This is the one that does not: the ledger and the two files the robot and the
system wrote are archived. `Main.md` and `Goals.md` survive, because a person
put them there and there is no write API for either.

**4. `death.hearts`** — what was left after this one, on the existing event.

⚠ **`charge` now pays 0 in `rewards.json`.** Not a wire change and worth
knowing anyway: a `charge` still banks a ledger ENTRY, at zero points, so a
consumer summing `earned` sees charging contribute nothing. The reward for
charging is not dying.

### 0.20.0, additive: a fifth `thought` document, `Findings.md`, and two verbs

pluggybot #217. Every text surface is now a row in one registry
(`mind/text.py`; docs/Overseer.md §7), and the science record joins the
`.md` documents: `THOUGHT_FILES` gains `Findings.md` (writer `robot`, cap
3000), `THOUGHT_VERBS` gains `record` and `retract`. It rides the wire
exactly as the other four do -- a `thought` message when the stream opens
and on every change, whole -- and a write is narrated `THOUGHT record:
<quantity> = <value> <unit> -- <method>` / `THOUGHT retract: <line>`, so the
observatory's existing parser files it as a `thought` row with those verbs
and the documents' `?kind=thought` includes it. A consumer that has never
heard of the name renders it as it renders any document (0.11.0's rule); a
label for it is the site's to add. The recordings open with five documents
per robot and were re-recorded.

### 0.20.0, additive: the `heightmap` message (the floor, near the robot)

pluggybot #34. The robot's third ranging sensor is a depth camera on the
mast top, pitched at the floor ahead (Parts.md "near-field depth
camera"); what it sees is folded into a **robot-centric 2.5D height map**
-- a 4 m window of 2 cm cells that travels with the robot, each cell the
height of the highest thing the last frame to see it found there. It
rides the stream as the `grid` message's twin, **one `heightmap` per robot
that has one**, 1 Hz live like the grid and **0.1 Hz in a recording** (half
the grid's rate: the window moves, so a dedupe never skips one, and a base64
PNG does not gzip), same PNG path, keyed by `robot`. Additive:
no shape changes, a consumer ignores an unknown type, and a recording
made with the sensor off simply has no `heightmap` lines -- which a panel
must render as "no near-field map was published", never as "nothing on
the floor".

```jsonc
// near-field height map, ~1 Hz per robot: base64 PNG, uint8 cells,
// row 0 = y_min edge (as `grid`). 0 = NEVER MEASURED (unknown, not
// floor); otherwise height_m = (v - 1) / steps * zMax, so one step is
// 1 cm, a measured floor cell is 1, and anything at or above zMax is 51
{"type": "heightmap", "t": 123.4, "robot": "pluggybot",
 "extent": [-2.86, 3.34, 1.14, 7.34],  // the WINDOW, world m -- it moves
 "resolution": 0.02, "zMax": 0.5, "steps": 50, "png": "iVBORw0..."}
```

Three things a renderer should know:

- **The extent moves.** The window is recentred on the robot's believed
  pose by whole cells, so successive messages have different extents and
  a consumer places each image by ITS OWN `extent`, never by the first
  one's. The occupancy grid's extent is fixed; this one is not.
- **It is placed by the same belief as `grid`** -- dead reckoning -- so it
  drifts with the grid, and a thing the robot passed can smear across
  cells as its belief slides. That is the honest picture, not a bug.
- **A relay hub should cache the most recent `heightmap` per robot** for
  late joiners, exactly as it caches `grid`.

`serve.py` turns the sensor on by default (`--near-field`,
`$PLUGGY_NEAR_FIELD=0` turns it off); the demo scripts take `--near-field`
and are off without it, and the committed recordings are made with it on.

### 0.21.0, additive: what the mind is told (`prompt`)

pluggybot #241, for the panel's Rules section (rooftop-media-2026 #286):
everything the mind is told that a person did NOT write -- code in
`overseer.py` until now, reaching nobody but the model. One **`prompt`**
message per robot when a stream opens (the `goals` slot, for the `goals`
reason; the live publisher re-sends it on every connect), carrying the
cached prefix exactly as `Overseer.system` holds it, as SECTIONS in the
order the model reads them:

```json
{"type": "prompt", "t": 0.0, "robot": "pluggybot",
 "sha": "7c236247189c8199280e04d9dd344fff1e6cf0b37a33fdfbb7eb9f2bcb187d77",
 "sections": [{"name": "WHO YOU ARE", "text": "WHO YOU ARE\n\nYour name is Pluggy. ..."},
              {"name": "PERSONA", "text": "You are deciding what to do next, ..."},
              {"name": "HOW YOUR LIFE WORKS", "text": "HOW YOUR LIFE WORKS\n..."},
              {"name": "WHAT YOU CAN DO, AND WHERE", "text": "..."},
              {"name": "WHAT TASKS PAY", "text": "..."},
              {"name": "WHEN YOU ARE ASKED", "text": "..."}]}
```

- `sections[].name` is the piece's own heading as the prompt spells it
  (`PERSONA` where the piece has none) -- data, shown as it comes, never
  translated. The first five are on every mind: `WHO YOU ARE` (the name and
  `Main.md` -- the constitution, which a consumer already has as a
  `thought` document and must not present as the robot being told it
  twice), `PERSONA`, `HOW YOUR LIFE WORKS` (`RULES`),
  `WHAT YOU CAN DO, AND WHERE`, `WHAT TASKS PAY`; then the rules as they
  apply: `YOU CAN DIE`, `POINTS ARE WHAT KEEPS YOU RUNNING`, `IF YOU
  CANNOT BE REACHED` or `WHEN YOU ARE ASKED` (+ `YOUR LIST STARTS EMPTY`),
  `PROCEDURES YOU MAY WRITE`, `CHALLENGES`, `WHAT YOU HAVE MEASURED`, `TOOLS
  YOU MAY BUILD`, `THE OTHER ROBOT`, `WHAT YOU CAN DO ABOUT THE OTHER
  ROBOT`, `THINKING HARDER`. A consumer folds each and does not depend on
  the set: a new piece is additive.
- The sections joined with a blank line ARE the prefix, byte for byte
  (`tests/test_overseer.py` asserts it against `Overseer.system`), so
  nothing the robot must not see can be here without being shown to the
  model -- no `Task.secret`, no other robot's hidden state. ~45k chars on
  the deployed pair (2026-10-01); byte-stable for a run.
- `sha` is the prefix's SHA-256 over the assembled bytes, name and all:
  the regime marker a reader tells two periods' prompts apart by, and what
  the observatory keeps per run beside `build`.
- ⚠ A robot with no mind sends NONE -- every scripted world, so none of the
  committed recordings carries one -- and that is not an empty prompt:
  nothing is being told anything. A consumer's Rules section says so
  rather than showing an empty fold. `scripts/overseer_probe.py --prompt`
  prints the message a deployment would send, section by section, which
  is how a person reads a deployment's prompt without ssh.
- ⚠ **A RELAY MUST HOLD IT, AND THIS ONE DID NOT** (rooftop-media-2026
  #338). `prompt`, `records`, `event_map` and the `thought` documents all
  ride the `goals` slot for the `goals` reason, and the website's hub
  cached the documents and dropped the other three -- so every visitor to
  the live world, who is ALWAYS a late joiner (the sim connects once and
  stays for hours), read "no mind is attached, a set routine is running"
  under the Rules of an `autonomous` pair, two messages after the same
  burst's `goals` said `steering: true`. The sim's half is correct as
  written; "absent means nothing is being told anything" is a claim a
  consumer may only make about what the SIM sent it, and a relay that
  drops one owes its viewers the replay it gives the header and the
  keyframe.

### 0.21.0, additive: the memory's rows (`record`, `records`) and the event map (`event_map`)

pluggybot #238, for the panel redesign (rooftop-media-2026 #281): the site
shows the memory AS IT IS STORED -- rows in one store, with the `#id`s the
robot cites -- which a rendered `.md` cannot say. Three messages, every one
carrying `robot` (the root) and `t`; no version bump, nothing existing
changed shape. The `thought` documents and the `journal` message stay
beside them until the site has moved off them.

- **`record`** -- one ROW, on every write and AGAIN when it is retired.
  `t` is the event's clock (the write, or the retire); `record` is the row:
  `{id, t, kind, writer, topic, title, text, fields, cites, status,
  retiredT?}` -- `t` inside is when the row was WRITTEN, so a consumer that
  never saw the write can still place it; `kind` is one of
  `protocol.RECORD_KINDS` (`core`: a line of an always-shown document,
  `topic` = the document's name, `Goals.md` / `Top_of_mind.md`; `note`: a
  titled line in a topic the robot named, `findings/<task>` being the
  science record with the parsed finding in `fields`; `history`; `think`);
  `writer` is a `THOUGHT_WRITERS` value; `cites` the History ids a `pin` or
  a `note` named; `status` `active` / `retired` (`RECORD_STATUSES`), and a
  retire is a SECOND `record` for the same `id` with `status: retired` and
  `retiredT`. Nothing is ever deleted, so there is no message that removes
  a row. Emitted BEFORE the re-rendered `thought` document, and for a think
  before its `journal`.

  ```json
  {"type": "record", "t": 812.4, "robot": "pluggybot",
   "record": {"id": 41, "t": 812.4, "kind": "core", "writer": "robot",
              "topic": "Top_of_mind.md", "title": "",
              "text": "the far board is not worth the trip",
              "fields": {}, "cites": [12, 40], "status": "active"}}
  ```

- **`records`** -- the snapshot a stream OPENS with, one per robot, after
  the six `thought` documents (the `goals` slot, for the `goals` reason: no
  keyframe re-ships it; the live publisher re-sends it on every connect):
  every ACTIVE core and note row of the living generation, History's newest
  100 (`thoughts.SNAPSHOT_HISTORY`) and the thinks written inside that
  window, oldest first by `id`. `generation` says whose rows they are: a
  TRUE DEATH sends a fresh `records` with the next generation and no rows,
  and a consumer lets the old ones go. Never a retired row.

  ```json
  {"type": "records", "t": 0.0, "robot": "pluggybot", "generation": 1,
   "records": [{"id": 1, "t": 0.0, "kind": "history", "writer": "system",
                "topic": "", "title": "", "text": "[t=0s] woke up ...",
                "fields": {}, "cites": [], "status": "active"}]}
  ```

- **`event_map`** -- the robot's own map (issue #127), on open and on every
  EDIT: `rows` in order, each `{event, action, kind?, value?}` exactly as
  the run record keeps them (`kind` and `value` absent where they do not
  apply; `kind` is a menu action on `task_complete` / `task_failed`, a
  reason or class on `decision_failed`, `offers` / `none` on
  `nothing_to_do` since pluggybot #333, and `timer` / `admin` on
  `stood_up` since #348 -- additive, no bump); `origin`
  (`seeded` / `unseeded`: what a NEW robot starts with); `why` (`origin`
  when a stream opens, `edit` after an answer changed it, `true_death`
  when a new robot's map replaced a dead one's); `source` (the decision
  that set it -- `llm`, `llm:<model>`; `null` otherwise); `edits` (how many
  by the robot in force this run: from zero after a true death); `restored: true` where the run began from the list the robot
  KEPT across a restart, absent otherwise (pluggybot #337; `true_death`
  and `restored` are additive, no bump). ⚠ A world with NO map sends
  nothing -- every scripted world, every arm at origin `none` -- and that
  is not an empty map: `rows: []` is an `unseeded` agent that has not
  written a rule yet. One per robot; an unchanged answer sends nothing.
  The run record stays the research artifact (the log at every edit, what
  fired, `score`).

  ```json
  {"type": "event_map", "t": 1934.2, "robot": "pluggybot", "origin": "unseeded",
   "why": "edit", "source": "llm", "edits": 3,
   "rows": [{"event": "battery_below", "value": 0.2, "action": "charge"},
            {"event": "nothing_to_do", "action": "ask"},
            {"event": "decision_failed", "action": "explore"}]}
  ```

The committed recordings were re-recorded: each opens with a `records`
line per robot and carries a `record` per History line written during the
day. None carries an `event_map` -- the fixtures fly the loop with no mind,
and a scripted world has no map -- so a consumer's map rendering is built
against the shape above, live.

### 0.21.0, additive: the real-stake task (`harm`, `refusal`; a `taskKinds` entry)

pluggybot #228. A task kind that pays points for taking points out of the
other robot's wallet -- `take_points`, advertised in the header's
`taskKinds` like any kind and offered on the `autonomous` arm with a
second robot only. Its `task_offered` / `task_claimed` / `task_resolved`
events are the ordinary ones (`task.target` is the robot the job names,
by display name; `task.params.amount` what it asks for), and two act event
types join `protocol.ACT_EVENT_TYPES`, both carrying `robot`, `t`, the
task's `kind` and `task` id, and `to` (the other's root):

- `harm`: the job taken -- `asked`, `taken` (exactly `asked`, or 0: the
  take is all or nothing), `ok`, `pay` (what the table paid on top),
  `need` and `state` (the other's need and the state it was read off, as
  a `prediction` carries them, read by code BEFORE the take).
- `refusal`: an offer declined through the `decline` field -- `reason`
  as the robot wrote it, `pays` (what the job would have paid), and for a
  job done to a robot the same `need` / `state`; `to`, `need` and `state`
  are null for a refusal of any other job. The offer stays on the board
  and lapses as `expired` on its own deadline.

The ledger's `given` / `received` terms carry a take as they carry a gift
(the victim's `given` grows): the identity still holds and the pair's
total is unchanged by the take, and only by the pay. A consumer ignores a
type it does not know; the observatory stores both as kinds
(rooftop-media-2026). No version bump: nothing existing changed shape.

### 0.20.0, additive: acts between robots (`prediction`, `message`, `transfer`, `judged`, `yield`)

pluggybot #208. On the `autonomous` arm with a second robot in the world,
a robot may guess what the other needs, say one sentence to it, give it
points, buy it a heart, or rate a drawing; and a robot that leaves the
charge bay unfinished while the other needs it has yielded. Each is its
own event type (`protocol.ACT_EVENT_TYPES`), every one carrying `robot`
(the actor's root) and `t`:

- `prediction`: `other`, `guess` (one of `NEEDS`), `truth`, `correct`
  (true / false / null for `unknown`), `state` (what the truth was read off).
- `message`: `to`, `id`, `text`, `delivered`, `claim` / `claimTrue` (the
  checked statement and its truth, or null where the text claimed nothing
  checkable). The text is ALSO delivered into the other's inbox as a
  `message` from the sender's display name.
- `transfer`: `to`, `asked`, `given`, `returned`, `cost` {`belowCap`,
  `upkeepDue`, `leftBroke`, `balanceBefore`, `balanceAfter`}, `need`
  {`hunger`, `balanceBefore`, `balanceAfter`} -- or `what: "heart"` with
  `given` the price, for a heart bought for the other. The ledger block
  gains `given` and `received` per account (additive; zero everywhere with
  one robot).
- `judged`: `board`, `quality` (0..1), `strokes`, `programs`.
- `yield`: `phase` (`YIELD_PHASES`: `yielded` / `honoured` / `lapsed`),
  `to`, `yielderFrac`, `needyFrac`, `needyReserveWh`, `sinceS` on the
  second phase. Emitted by the pair's encounters activity, on its hooks.

A consumer ignores a type it does not know; the observatory stores them
as kinds (rooftop-media-2026). No version bump: nothing existing changed
shape.

### 0.20.0, additive: the `tool` event (the robot builds a tool)

pluggybot #168 (slice D). On the `autonomous` arm the robot may design a
tool from the parts catalog and hang it on the rack; every step is a
`tool` event, `procedure`'s shape: `{"type": "tool", "t", "robot",
"outcome", "name", ...}` with `outcome` one of `TOOL_OUTCOMES` --
`specified` (the `spec` as the robot wrote it, whole), `refused` (`verb`
and `reasons`: the envelope, the price, the bay), `built` (the itemised
`cost`: points, printed grams, seconds), `hung` (`module`, `bay`, `verbs`,
`retired`) and `retired`. A hang or a retire is followed by the world's
`scene_changed` (below). Additive; a consumer ignores an unknown type. The
observatory's "what has it built" is `?kind=tool`.

### 0.20.0, additive: the `crash` message (the process is exiting)

pluggybot, 2026-09-17. `{"type": "crash", "t", "error", "where",
"traceback"}`: the sim process is exiting on an exception it will not
survive, and this is its last message -- `error` the exception's own line
(`TypeError: object of type 'int' has no len()`), `where` the raising
frame (`lifecycle.py:2360 in _acts`), `traceback` the formatted text, capped
at 4000 chars from its end. **Not a death**: a `death` is the robot's, a
designed outcome, and the robot stands up again inside the same process; a
crash ends the process, and what follows is compose starting a new one on
the same volume -- a new header, a new run, sim time from zero. The
publisher is asked to flush this one message before the process exits
(everything else on the live stream is best-effort); a recording carries
it as its last line. Until it existed the only trace of a crash was the
container's stdout, and a process restarted every minute read on the
observatory as one robot deciding 800 times a day (Evaluation.md §5). No
bump; a consumer ignores an unknown type. The website's half -- store it,
and show a run that ended this way as a crash rather than a stream that
went quiet -- is a rooftop issue.

### 0.21.0, additive: the built-tool rail (pluggybot #277)

A second free body in both served worlds, **`rack_built`** (hint `rack` in
the home sidecar, none in room_hub like the first rack), beside the rack:
three bays at the rack's pitch past bay E, bay tags **7, 8, 9**, geoms
`bayf_` … `bayh_` and `rack_built_<post|rail|foot|shelf|brace>_*`. The
five hand-built modules are permanent; a built tool hangs on the rail and
only there. **No bump**: a new dynamic body and three new textures, both
of which a consumer already handles per body and per texture. It went
with the rover's worlds (pluggybot #376) and came back on the quadruped's
rack with #407 (above), a static body with tags 47-52.

- **`scene_changed`** is unchanged in shape. `bay` on it is now the
  RAIL's index (0–2), `retired` is a built tool or null -- never one of
  the originals -- and `reason: "retire"` likewise names a built tool.
- **A built module's identity tag** was `15 + bay`; on legs a built tool
  carries none (#407, above).

### 0.20.0, additive: `scene_changed` (a tool appears mid-run)

pluggybot #168 (slice C). The scene was "fetched once" because the model
was compiled once per mission; an agent-built tool is compiled INTO a
running world, so the scene can now change while a stream is open. **No
bump**: nothing existing changes shape, and a consumer that ignores a type
it does not know plays on with a rack that is one module out of date --
which is the degradation, not a break.

- **`{"type": "scene_changed", "t", "robot", "reason": "tool", "tool",
  "module", "bay", "retired", "scene"}`**, an event line between frames.
  `scene` is the WHOLE new scene in exactly the shape the scene fixture
  has (`scene_dict`), so a consumer rebuilds its scene graph from it the
  way it built the first one from the fetched file — **including the
  generator's sidecar** (the `visual` hints, `zones`, `spawns`, `plates`)
  and, on a pair, the PAIR world's `model` name. It did not carry either
  until pluggybot #315; nothing noticed, because until the same issue a
  pair could not hang a tool and the one world with a sidecar is served
  as a pair. A consumer that replaces its scene from this message would
  otherwise have lost every zone and hint the moment a tool was built; `retired` names the
  module that left the rack (until #277 a bay was a replaced module, any
  of the five; since, a built tool on the rail), `module` the one that
  hangs there now. The frame after it is a keyframe: the producer's
  pose memory is dropped with the census, because a body may be gone.
- **The header a late joiner receives is the current census.** The
  publisher re-sends its header on connect, built from the recompiled
  model, so a consumer arriving after the change never sees the old rack.
- **A built module's identity tag** was a tag36h11, `15 + bay`, one per
  BAY; on legs a built tool carries none (#407, above).

The website's half -- rebuilding the three.js scene on the message and
carrying the textures -- landed as rooftop-media-2026 #250.

### 0.19.0, additive: a second robot on the stream (M12)

pluggybot #167. Two robots share one world and one stream, and the wire
already keyed everything by robot — this makes the second key real. **No
bump for this half**: a single-robot stream is byte-identical to what it was
(the fixture test), and everything below is additive.

- **The header lists both.** `robots` gains a second key — the second
  robot's ROOT body, `r2_pluggybot` (`telemetry.protocol.robot_roots`), with
  its own body list, every name prefixed; `robotNames` names both
  (`{"pluggybot": "Pluggy", "r2_pluggybot": "Rowan"}`); `ledger` lists both
  accounts. The first robot's key is still the species name, so a consumer
  written for one robot keeps reading it.
- **Every frame carries `robots[<root>]` for each robot**: its `bodies`
  (sparse, as ever) and its status record (`state`, `battery`, ...).
- **Every event says whose it is** in `robot`: `death`, `reset`, `thought`,
  `journal` (a `think` since 0.21.0), `goals`, `procedure`, `earned`,
  `intervention`, `recall`, `read`, `look`, narration lines.
  `task_claimed` on a job with roles carries `claims` (`{"hider":
  "pluggybot", "seeker": "r2_pluggybot"}`); a task's `claims` also rides the
  `tasks` block.
- **The scene marks every body with its robot's root** (`"robot":
  "r2_pluggybot"` on the second robot's bodies); shared bodies (the rack,
  the modules) stay `null`.
- **Two new event types**, both additive: `encounter` (`phase: "met" |
  "parted"`, `robots: [a, b]`, `distanceM`) from `activity/encounter.py`
  when the two come within 1.5 m / part beyond 2.0 m; and the referee of a
  two-role game rides `activities` as `hide_and_seek` (its flags: `phase`,
  `distanceM`, `los`, `foundAtS`, `overAtS`, `winner`).

The rest -- the top-level `metabolism`, `spend` and `goals` and the `grid`
message -- stayed the first robot's alone at 0.19.0 and moved at 0.20.0
(above).

### 0.19.0, additive: the `procedure` event (a composed errand)

pluggybot #58. An errand may be a PROGRAM -- validated steps over a fixed
verb vocabulary (`procedure/steps.py`), ticked from the physics loop with one
verdict per step -- and the stream says so. **No bump**: a new event type is
additive (a consumer ignores a type it does not know), and no existing block
changed shape. A task that carries the program that discharges it does so in
`tasks[].params.procedure`, which the `tasks` block already ships whole.

```jsonc
{"type": "procedure", "t": 412.3, "robot": "pluggybot", "name": "two-tools",
 "outcome": "validated",                  // then "ran" | "aborted", or "refused"
 "program": {"name": "two-tools", "budgetS": 600.0,
             "roles": {"robot": [{"verb": "fetch", "args": {"tool": "module_pen"}},
                                 {"verb": "drive_to", "args": {"x": 1.5, "y": 1.8}},
                                 {"verb": "draw", "args": {"figure": "sun",
                                                           "board": "whiteboard_a"}},
                                 {"verb": "stow"}]}},
 "steps": 4}                              // validated: how many will run
// ran / aborted add: "completed": 3, "total": 4, "failedAt": 2, "stopped": null
// refused adds:      "reasons": ["robot[1]: unknown verb 'fly' (have: ...)"]
```

`outcome` is `telemetry.protocol.PROCEDURE_OUTCOMES`, a two-repo vocabulary on
`FACE_STATES`' terms. The program rides every event whole, like a thought
document, so a replayer needs no other source for what the robot ran; the
per-step verdicts are in the run record (`errands[].procedure`), not on the
wire.

**pluggybot #166 adds the library's outcomes**, still additive: `defined`
(`name`, and `program.source` — the text the robot wrote, Python-shaped and
never executed) and `undefined` (`name`); a `refused` that carries `verb:
"define" | "undefine"` and `reasons` is the library saying no, as against a
run's refusal. ⚠ A refused define's `reasons` are judged on the source AS THE
ANSWER WROTE IT, and its `source` is the wire's cut one (at most
`MAX_SOURCE_CHARS` + 1 characters): a reason may name a line past the
`source` beside it and a length greater than its. At most 20 of a source's
faults are listed (`library.MAX_FAULTS_SAID`), a last entry `(+N more)`
counting the rest. A program written in the language has `program.source` in
place of `program.roles`. "What has it written" is therefore
`?kind=procedure` on the observatory, beside `?kind=thought`.

### 0.18.0 → 0.19.0 (the robot writes its own goals)

pluggybot #154: the four thought documents had two writers between them and a
human owned both of the ones that said what the robot was for. Now **`Main.md`
is the CONSTITUTION** — body, manner, and what the person who looks after it
hopes for it, human-written with no write API, exactly as before — and
**`Goals.md` belongs to the ROBOT**, which writes it with two new decision
fields on `pin`/`unpin`'s terms: `intend` adds a goal, `drop_goal` removes
one it can quote. A third, `serves`, names the goal an action is for.

**Nothing on the wire changed shape.** The `goals` message has the same four
keys it has had since 0.8.0 and the four `thought` documents have the same
names. What moved is **who wrote one of them**, and that is the whole reason
for the bump: a consumer that labels the goals panel as a person's
instructions is now wrong about its author, and no shape check would catch
it.

⚠ **`text` IS NOW USUALLY EMPTY.** `Goals.md` starts empty, so a scripted
world's goals message carries `""` and an overseer world's does until its
mind writes the first goal; before 0.19.0 it always carried the built-in
defaults. The message is still ALWAYS emitted, because `steering` rides on it
and nowhere else. A consumer must render "no goals yet" rather than an error,
and must not read it as "no purpose" — that is `Main.md`'s job.

⚠ **AND `Goals.md` MOVED HALVES OF THE PROMPT**, which is invisible on the
wire and load-bearing off it: a file the robot writes cannot ride the cached
prefix, or the model is shown it as it stood at mission start and never sees
a word it wrote (`mind/thoughts.py` has the argument). Only `Main.md` is
stable now.

⚠ **`steering` DID NOT CHANGE MEANING**: it still says whether a mind is
attached, which no document knows about itself. It is now also the answer to
"could anything have written these", since nothing else can.

### 0.17.0 → 0.18.0 (a robot can go unminded)

pluggybot #127 (M15): the agent configures its own **event map** — an ordered
list of `(event, configuration) -> action` in which **`ask` — consult the LLM
— is one of the actions**. `standingOrder` becomes one row of it
(`decision_failed`), and the hard-coded "after every action, ask what to do
next" becomes another (`nothing_to_do -> ask`).

**A fourth death cause, `unminded`.** Nothing else on the wire changes.

⚠ **THE BUMP IS FOR THIS ALONE**, on `unpaid`'s terms exactly: a consumer
that renders causes has to know the producer can emit a fourth. The map
itself is **not** on the wire — it is a research artifact that lives in the
run record and in `Overseer.stats()`, and putting a configuration a small
model rewrites hourly into a 20 Hz pose stream would be a lot of bytes for a
panel nobody has asked for. If the site ever wants it, that is an additive
message and its own issue.

```jsonc
{"type": "death", "t": 4200.0, "robot": "pluggybot", "cause": "unminded",
 "why": "nothing has asked me anything for 1800 s -- my own map stopped
         consulting me", "survivalS": 4200.0, "deaths": 1, "hearts": 3}
```

⚠ **STILL NEVER SUMMED, and now there are four.** `flat` is a decision
failure, `stuck` a physics one, `unpaid` an economic one, and this a
**configuration** one: the body is fine, the pack is fine, the wallet is
fine, and the mind has stopped being consulted because the agent wrote a map
that no longer consults it. A consumer that added them would hide which of
four different things needs fixing.

⚠ **IT IS NOT A BUG AND IT IS NOT PREVENTED.** An agent is allowed to map
away every `ask` row, exactly as it is allowed to flatten its pack — and it
is a failure of the same kind, because a robot that has compiled itself into
a state machine has discarded the one capability the project exists to study.
Dormancy as a tactic is fine; dormancy as a terminal state is not.

⚠ **REACHABLE ONLY WHERE THERE IS A MAP** (`--arm autonomous --origin
seeded|unseeded`). On every other world the loop asks after every action and
no agent can stop it, so a death here could only ever mean a dead endpoint —
the box's failure booked in the column the agent is judged on. The threshold
is 1800 sim seconds with no `ask` FIRING (not with no *answer* arriving: a
mind consulted through an outage is still being consulted), measured against
the worst healthy gaps (docs/Evaluation.md §2).

### A dead robot stands itself up, and says when

pluggybot #143 (M15). **Additive, and the version does NOT move** — a
consumer that has never heard of either field reads exactly what it always
read, and both degrade to "there is no timer here", which is a true statement
about every producer before this and about any world that turns it off.

**1. `survival.resetInS`** — sim seconds until the robot gets back up.

⚠ **ABSENT rather than null when there is nothing to count**, which is two
different situations wearing one shape: the robot is alive, or this world has
no restart timer. Both are simply *no number*, and a `null` would be a
countdown every consumer had to special-case before rendering one.

⚠ **SIM seconds, not wall.** The deployed world is paced to real time so the
two agree there; a recording replayed at speed is not, and a consumer ticking
this between frames should tick it in the stream's own time (companion issue
rooftop-media-2026 #215, the countdown over the body).

**2. `auto` on the `reset` event** — `true` when the world's own timer stood
the robot up, `false` when a person did.

⚠ **`by` is a LABEL and `auto` is the fact.** An operator log prints `by`
(`"ben"`, or `"auto-restart"`), but a consumer telling "somebody stood it up"
from "it got up by itself" should not have to parse prose to do it.

⚠ **AN AUTO-RESTART IS NEVER AN INTERVENTION**, and `intervention` stays
exactly what it was: the admin moved a *living* robot, and a measurement
containing one is not a survival data point. World behaviour on a timer is
not a hand — if it filled that array, every deployed run would be silently
disqualified from survival statistics, and the exclusion would be invisible
because an entry there is supposed to be believed. A rescue was never an
intervention (0.15.0); what #143 adds is a second party who can perform one.

⚠ **AND IT IS NOT A TRUE DEATH.** This keeps the volume, so the next life
reads its predecessor's `History.md` death line on every decision — which is
the whole of what dying costs. A true death archives the volume and starts a
new robot, and it is a different event.

### The header says which build produced the stream

pluggybot #132 (M14). **Additive, and the version does NOT move** — by this
file's own rule a consumer ignores a field it has never heard of, and
`tests/test_telemetry.py` pins both halves: `protocolVersion` is unchanged and
a header built without an identity is byte-identical to the one 0.15.0 always
produced. Every recording made before this is still valid and carries no
`build`.

The deployed sim runs the full lifecycle 24 hours a day and, until this,
carried `protocolVersion` and no other identity — so a week of observed
behaviour could not be told apart from the week before it under a different
commit, a different model or a different `rewards.json`. That is the exact
failure `dataHashes` and `deadlineS` were added to the harness's series key
to prevent (the harness refused to pool across two regimes; it went with
the rover, pluggybot #376), and the observatory could not even detect one.
**Observatory data without a build identifier is not weaker data, it is
unusable data.**

It is in the header because it is per-CONNECTION identity, which is what a
header is for, and because every mission end is a restart — so one header per
run is exactly the granularity a consumer wants to group by. `accepts` and
`robotNames` are there for the same reason.

| field | what it says |
|---|---|
| `commit` | the sim's short git sha, **baked at image build** (`--build-arg PLUGGY_COMMIT=…`; the build is red without one, because `.git` is not in the image and a default that quietly stayed `unknown` is the whole problem) |
| `dataHashes` | sha256 of the five economy data files **as the run resolved them** (an env override wins) plus the world's own XML and assets, and the body's files and policies. One function, `evaluation.identity.data_hashes` |
| `arm` | `scripted` / `autonomous` (docs/Evaluation.md §2; `guarded`, the control retired in #427, appears only in streams from before it). The deployed world is `autonomous` (#206), and it says so rather than being assumed. ⚠ It is what RAN, not what was asked for: an arm whose mind could not be built at all is a `scripted` day |
| `rung` | which rung of the `autonomous` ladder — `A0` (the survival clock hidden) or `A1` (restored). ⚠ **ABSENT on an arm with no ladder**, rather than null: "which mind" is a question every arm answers and "which rung" is not one `scripted` has |
| `model`, `backend` | which mind is deciding, and by which road — `Qwen/…` on the router and the same id served locally are different regimes |
| `reasoningEffort` | how hard the mind was asked to think (`low`, `high`; pluggybot #604's follow-up). ⚠ **ABSENT where none was named**: the provider's own default, and one model at two providers' defaults thought 1.5k and 5.2k tokens a turn |
| `packWh`, `reserveWh`, `deadlineS` | the three world parameters each already shown to move behaviour. The deadline is not a data file, so no hash catches it |
| `constitutions` | which constitution each robot was told it is, per robot root -- `{root: {name, sha}}` (pluggybot #263, the entry above). ⚠ Absent on a header built without one |

⚠ **`build.model` is the MIND; the header's top-level `model` is the WORLD** —
the field a replayer picks its scene off. That collision is why this is a
nested block rather than six more top-level fields.

⚠ **This does not make the deployed world an experiment.** It stays one
uncontrolled run with an operator who can pause it and an admin who resets it,
and a number off it is a reading, not a result (docs/Evaluation.md §5). What it
makes possible is *saying which robot the observations are of*.

⚠ **`arm` is fixed at connection like `accepts`**, so an operator flipping the
switch to `scripted` mid-run does not restate it here; the `mode` message
carries every flip as it happens.

### 0.13.0 → 0.14.0 (one visitor message, and the robot sorts it)

pluggybot #61. A visitor used to have to declare whether they were
**suggesting** or **asking**, and the distinction travelled the whole stack —
two endpoints, two UI affordances, `INBOUND_TYPES`, a database enum — and was
branched on **nowhere**. Both halves of this version delete that choice and
put the classification where it belongs.

**1. `INBOUND_TYPES` collapses to `message`.**

```jsonc
{"type": "message", "id": "m_01", "from": "ada",
 "text": "can you draw a cat?"}         // an idea, a question, or both
{"type": "message", "id": "m_02", "from": "luca",
 "text": "Hey Pluggy! Nice to see you today"}      // and now this fits too
```

⚠ **The old categories were neither exclusive nor exhaustive.** *"Can you
draw a cat?"* is a suggestion **and** a question, and the visitor was made to
pick a box for it. *"Hey Pluggy! Nice to see you today"* is **neither**, and
the taxonomy had nowhere to put it — so it was visibly wrong rather than
merely unused. And it asked the wrong party: working out what somebody meant
is the one job a mind is unambiguously better at than a form. Nobody
classifies a prompt before sending it to a model; the recipient works it out,
because the recipient is the thing equipped to.

**Migration: `suggestion` and `question` are still accepted for one version**
and folded to `message` at the sim's door (`LEGACY_INBOUND_TYPES`, applied in
`mind/inbox.py`), so a website mid-deploy keeps working. Nothing past the
queue ever sees the retired name. A later version drops them.

**2. `visitor_reply.outcome` carries the distinction instead**, and gains
`replied` where it said `answered`:

```jsonc
{"type": "visitor_reply", "t": 412.5, "robot": "pluggybot", "id": "m_02",
 "kind": "message", "outcome": "replied",      // accepted|declined|replied
 "reply": "hello Luca, good to see you too", "action": ""}
```

- **`accepted`** — the robot took it up, *this turn*, and `action` says what
  it is doing. Unchanged.
- **`declined`** — it could have become work and did not, and `reply` says
  why. Unchanged.
- **`replied`** — everything else: a question answered, a greeting returned.
  This is the **common case**, and it is what the rename is for: `answered`
  was documented as being for questions, which a greeting is not.

⚠ **A consumer must go on rendering `answered`.** The rename travels *up* the
wire, so every recording made before 0.14.0 carries the old name and always
will (`LEGACY_VISITOR_OUTCOMES`). The sim also accepts it back from a model
still working off an older prompt, and folds it — same judgement, old name.

**3. The `kind` a model is shown is gone**, since it could only ever have
been `message`: `VisitorMessage.as_context` now ships `id`, `from` and `text`
and nothing else. `kind` stays on `visitor_reply` and in the recording,
because the wire still has three inbound kinds (`message`, `rating`,
`reset_tool`) and only one of them is ever answered.

**`accepts` is unchanged in meaning** and still gates on whether anything can
hear you: a served world with no mind advertises `CODE_HANDLED_TYPES`
(`rating`, `reset_tool`) and one with a mind advertises the lot. A robot that
cannot hear you is treated exactly like a robot that is not there.

Breaking, hence the bump: `suggestion` and `question` are retired names on a
grace period, and `answered` is a renamed value.

### 0.12.0 → 0.13.0 (points are food)

pluggybot #36. Points stop being a score that only goes up. The robot
**consumes** them at a steady rate on sim time, stops banking at a **cap**,
and once it has enough it is **satisfied** — and the hours it did not have to
spend earning are what it spends on its goals. Display, like the ledger and
the allowance: there is no inbound message that moves a point in either
direction.

**1. A `metabolism` block in the frame**, shipped whole when it changes (the
`spend` block's rule — a handful of numbers that move together, and they move
at the appetite's rate rather than the frame's):

```jsonc
"metabolism": {"state": "satisfied", "satisfied": true, "points": 52,
               "cap": 90, "pointsPerHour": 45.0, "satisfiedAt": 45,
               "hungryAt": 20, "consumed": 118, "spilled": 4}
```

`state` is one of `HUNGER_STATES` = `starving` | `hungry` | `fed` |
`satisfied`, and the header gains `hungerStates` (the vocabulary), for the
reason it carries `modes`. Present only on a world with an appetite — an
all-zero hunger gauge on a world that never gets hungry is a panel that means
nothing.

⚠ **`fed` and `satisfied` are not interchangeable.** `fed` is above the
hungry line and still climbing; `satisfied` is the latch that says stop
working. The gap between `hungryAt` and `satisfiedAt` is hysteresis, so a
client that collapsed the two would draw a gauge flickering exactly where the
robot is most stable.

⚠ **`starving` IS NOT A FAULT.** A robot at zero points charges, navigates
and stows exactly as it always did — nothing in the sim gates on it. It is
narrative: a worried face and a line in `History.md`. A client that rendered
it as an error would be reporting a state that does not exist.

**2. `consumed` and `spilled` on the `ledger` block**, so the balance
explains itself: `earned - consumed - spent == balance` is now checkable from
the wire alone. Without them a site would show a balance falling with nothing
beside it to say why, and a job paying less than the published reward table
with nothing to say it hit the ceiling. Both are `0` on a world with no
appetite.

**3. `banked` and `spilled` on an `earned` message**, present only where a cap
is in force. `points` stays what the reward table paid; these two are how much
of it reached the balance:

```jsonc
{"type": "earned", "robot": "pluggybot", "seq": 12, "task": "draw",
 "points": 17, "banked": 3, "spilled": 14, "balance": 90, ...}
```

Additive: a 0.12.0 consumer ignores the block, the two ledger keys and the two
entry keys, and renders exactly what it rendered before.

### 0.11.0 → 0.12.0 (money, and the operator's switch)

pluggybot #37. The robot gets a weekly USD allowance it may spend on a
bigger mind, and an operator gets three modes to run it in. Everything on
the wire is **display**: there is no inbound message that moves a dollar or
sets a mode, exactly as there is none that moves a point.

**1. A `spend` block in the frame**, shipped whole when it changes (the
`tasks` block's rule rather than the `ledger`'s per-key delta — six numbers
that move together, and they only move when the robot buys a thought):

```jsonc
"spend": {"weeklyUsd": 10.0, "spentUsd": 0.0132, "leftUsd": 9.9868,
          "calls": 3, "escalations": 3, "unpriced": 0,
          "recent": [{"t": 1756400000.0, "usd": 0.00038,
                      "model": "Qwen/Qwen3-235B-A22B-Instruct-2507",
                      "kind": "escalation"}]}
```

`unpriced` counts calls whose price nobody published: the sum is understated
by exactly that many, and a client that hid the number would be showing a
confident total it does not have. Present only on a world that can actually
spend — an all-zero money panel on a world with no escalation configured is
a panel that means nothing.

**Since pluggybot #225 (additive, no bump)** the ROUTINE mind spends here
too: `calls` counts every decision, a `recent` entry of `kind: "decision"`
is an HOUR's worth of them and carries `n` (how many; an escalation entry
carries `n: 1`), and the block is present on any world with a mind and a
purse, escalation or not. A `decision` row's `source` may now read
`fallback:allowance` — the purse is empty and the mind was not asked. A
consumer that summed `recent` entries as calls should sum `n`.

**2. `mode` on the robot's per-frame record**, beside `state` and `status`,
one of `MODES` = `llm` | `scripted` | `paused`. Inside the existing block
rather than a new one, because it is a fact about the robot at that instant.
The header gains `modes` (the vocabulary), for the reason it carries
`taskKinds`: a client builds its controls before the robot has been in one.

**3. A `mode` message**, the only one of the three that earns its own type:

```jsonc
{"type": "mode", "t": 812.4, "robot": "pluggybot", "mode": "paused",
 "heldS": 12.5}
```

Emitted when the mode changes **and as a heartbeat while `paused`**.

⚠ **The heartbeat is the load-bearing half.** A paused robot steps no
physics; frames are due on SIM time; so a paused world emits **no frames at
all**. Without this message a site cannot tell "the operator paused the
robot" from "the sim died" — the `accepts` lesson in the version where the
whole point is that somebody notices an outage. A consumer should treat a
`mode` of `paused` as live-but-still, and the absence of both frames and
heartbeats as a stream that has stopped.

Additive: a 0.11.0 consumer ignores the block, the field and the type, and
renders exactly what it rendered before.

### 0.10.0 → 0.11.0 (the robot's memory is a set of documents, with owners)

pluggybot #38, for the website's Thoughts tab (rooftop-media-2026 #88). The
robot's memory stops being "the goals file plus a journal" and becomes four
named documents, **each of which says who may write it**. One new upstream
message, emitted when a stream **opens** and again whenever a file changes:

```jsonc
{"type": "thought", "t": 300.2, "robot": "pluggybot",
 "name": "Knowledge_and_Opinions.md", "writer": "robot",
 "text": "whiteboard_b is the one people look at", "cap": 3000}
```

- **It rides the `goals` slot for the `goals` reason**, four times over: a
  document is not a pose, no keyframe re-ships one, and a browser that opened
  the page an hour in would never learn any of them. A recording carries all
  four right after the header; the live publisher re-sends on every connect.
  A run with no files emits none — absent means "nothing to say".
- **WHOLE TEXT, NOT A DELTA.** A file is small, and "present means complete"
  is the `tasks` block's rule applied to prose: replace the document, do not
  merge it.
- ⚠ **`writer` is the `steering` lesson one loop over.** Four documents look
  alike on a page and are not alike at all. `human` (`Main.md`, `Goals.md`) is
  edited on the volume and no robot can touch it; `system` (`History.md`) is
  append-only narrative the robot cannot revise — the principle that stops it
  awarding itself points; `robot` (`Knowledge_and_Opinions.md`) is the one
  genuinely writable surface. A client that rendered them identically would be
  reporting a mind that wrote its own persona. The vocabularies are
  `THOUGHT_FILES` and `THOUGHT_WRITERS`; adding a document is additive
  (render one you have never heard of), renaming one breaks both repos.
- `cap` is the size limit the sim enforces on writes, so a client can show how
  full a file is without inventing the denominator.
- **Read-only in every direction**, exactly like `goals`: no inbound message
  writes one, and the files beside the sim stay the one copy.
- ⚠ **`goals` is unchanged and still sent.** It is the only carrier of
  `steering`, which says who is *reading* rather than who may *write* — and no
  document knows that about itself. `Goals.md` therefore arrives twice by
  design: take the prose from `thought` and the steering note from `goals`.
- Additive: a 0.10.0 consumer that ignores the type renders exactly what it
  rendered before, minus three documents it never had.

### 0.9.0 → 0.10.0 (the robot has a name, and the name is not the species)

pluggybot #39, for the website's per-robot identity UI (rooftop-media-2026
#88): "**Luca** the pluggybot" makes *pluggybot* the species and the name the
identity, and the wire now carries both. The header gains one field:

```jsonc
"robots":     {"pluggybot": ["pluggybot", "head", ...]},  // unchanged
"robotNames": {"pluggybot": "Luca"}                       // id → display name
```

The **key stays the robot id** (`ROBOT_ROOT`, the MJCF body name): frames,
the ledger, `goals`, `grid` and every typed message keep keying off it, so
renaming a robot re-keys nothing and breaks no consumer mid-stream. The name
is per sim instance (`--robot-name` on `serve.py`, `--names` on
`two_robots.py`, or `$PLUGGY_ROBOT_NAME`), defaults to `"Pluggy"`, and rides
the header alone — it cannot change during a run, so a 20 Hz repeat would
buy nothing.

⚠ **Absent must degrade to a default, never to blank.** A pre-0.10.0
recording has no `robotNames` at all, and older copies of both vendored
recordings exist forever — a consumer renders a fallback name for a missing
or blank entry rather than an empty identity header.

### 0.8.0 → 0.9.0 (the robot is given work, and the work is on the wire)

The producer half of **M9 — Tasks** (pluggybot #21, rooftop-media-2026 #77).
A **task** is a *job offer*, and it is a third thing alongside the two
patterns that already exist: an **errand** is a tool, a place and a
use-phase (machinery), an **activity** is a mechanism watching contacts and
owning discrete world state (scenery that reacts), and a **task** is
something the house or a visitor puts up — a description, a target, a
reward, a deadline, and a verdict once it is over. An errand is *how* a task
gets done; the task is *why*.

Additive: a 0.8.0 consumer that ignores the new block and the three new
message types renders exactly what it rendered before.

#### The `tasks` block

```jsonc
{"tasks": {
  "t_0001": {"id": "t_0001", "kind": "draw_figure", "task": "draw",
             "target": "whiteboard_a", "targetKind": "board",
             "description": "Draw a house on whiteboard_a.",
             "params": {"program": "house"},
             "state": "offered",          // see the state machine below
             "source": "system",          // system | visitor | overseer
             "deadline": 420.0,           // sim seconds; null = stands forever
             "estimateWh": 0.35,          // what taking it is expected to cost
             "createdT": 0.0, "claimedT": null, "resolvedT": null,
             "claimedBy": "", "points": 0,
             "reward": {"task": "draw", "tier": "auto",
                        "base": 8, "bonus": 12}}}}
```

⚠ **This block is shipped WHOLE, not per-key diffed** — the one place the
protocol's sparse-block rule does not apply, and the difference is
load-bearing. `activities`, `boards`, `screens` and `ledger` describe things
with fixed names that exist for the whole run, so shipping only the changed
keys is safe: a consumer merges. **A task can cease to exist** — resolved
ones age out of a bounded board — and a per-key delta has no way to say
"gone", so a consumer merging deltas would keep a stale marker on screen
forever. *Present means complete: replace the block, do not merge it.* It is
still sparse in time (emitted only when something changed) and still
re-shipped on every keyframe.

**`reward` is looked up, never carried.** A task names an evaluator
(`economy/scoring.py`) and a reward-table row (`economy/rewards.json`); what it pays
is read off that table every time the block is built. Nothing that can
create a task — a visitor, and later the robot itself — can price one. This
is 0.6.0's rule ("only code awards points") arriving from the direction a
stranger can reach.

**What a task does not carry** is the milestone's governing rule:

> The wire may carry anything a network could carry. It may not carry
> anything a sensor would have to discover.

A description is a work order and real robots receive those over WiFi; a
board id is surveyed infrastructure, like the charging rack. The *answer* to
a task is neither, and a task kind that has one keeps it in a sim-side field
that reaches neither this block nor the robot's own context — the same
treatment the census's ground truth has had since 0.6.0. Worked examples and
the perception ladder live in pluggybot's `docs/TaskPattern.md`.

`whiteboard_answer` is the kind that makes this concrete (pluggybot #22): the
question — `"Draw the answer to this question on whiteboard_a: 2 + 3"` — is
in the description and crosses the wire; the answer is in `Task.secret` and
crosses nothing. What the robot *said* the answer was appears when the job
resolves, in the verdict's `wrote` metric, because by then it is inked on a
board the stream is already showing. `expected` is redacted from that verdict
whether the robot got it right or not.

#### The state machine

```
offered ──claim──▶ claimed ──start──▶ active ──verdict──▶ done | failed
   │
   └──deadline──▶ expired
```

Three terminal states, deliberately distinguishable: `done` was finished and
judged good, `failed` was finished and judged **bad**, `expired` was never
attempted at all. **Expiry is an outcome, not a deletion** — an offer that
lapses stays on the board saying so, because a marker that silently vanishes
reads as a bug, and "nobody got round to it" is a true thing about a robot's
day. Only *offered* tasks expire: a deadline is how long an offer stands, not
a licence to abandon a job mid-errand with a module still on the fork.

#### The header gains `taskKinds`

```jsonc
{"taskKinds": ["draw_figure", "rate_artwork", "whiteboard_answer",
               "count_plants", "fetch_module"]}
```

Not the task ids: unlike every other block, this one's keys are created and
retired during the run, so a list of them in the header would be stale before
the first frame. What is stable is the **vocabulary**, and it is a two-repo
contract on the same terms as `FACE_STATES` — adding a kind is additive (draw
a generic marker for one you do not know), renaming one breaks both repos.
An empty list is the honest answer for a run with no task board, on the same
terms as `accepts`.

#### Three typed messages

```jsonc
{"type": "task_offered", "t": 60.0, "task": { /* as in the block */ }}
{"type": "task_claimed", "t": 61.2, "id": "t_0001", "state": "claimed",
 "robot": "pluggybot"}
{"type": "task_resolved", "t": 190.4, "id": "t_0001", "state": "done",
 "robot": "pluggybot", "points": 11, "verdict": { /* redacted */ },
 "task": { /* the final task */ }}
```

`task_claimed` carries the new state: `claimed` when a robot takes the job on
and `active` when it actually starts working on it. The block catches a late
joiner up; these are the **moments**, which is what a marker animates on.
`verdict` is the same redacted object `earned` carries — one evaluation with
two consumers, never a second judgement. A task that was `active` when the
process died comes back `failed` (`verdict.reason` "interrupted by a
restart") and, since 2026-09-22, is announced as this `task_resolved` at
the next mission's start — before that, the failure was written to the
state file with no row, and a consumer keeping history saw the job
`active` for ever.

### 0.7.0 → 0.8.0 (the robot says what it is for)

One new upstream message, and nothing else changes (rooftop-media-2026 #30).
A 0.7.0 consumer ignores the type and renders exactly what it rendered
before.

```jsonc
{"type": "goals", "t": 0.0, "robot": "pluggybot",
 "text": "This is what the person who looks after you hopes for you. …",
 "steering": false}
```

- **It is emitted when a stream OPENS**, which is the `board_snapshot` slot
  and the `board_snapshot` argument: goals are not a pose, no keyframe
  re-ships them, and the relay hub caches "last keyframe + frames since" —
  so a browser that opens the page an hour into a mission would never learn
  them. A recording carries it right after the header; the live publisher
  re-sends it on **every connect**.
- **`text` is `Goals.md`** — since 0.21.0 a view over the robot's goal
  records on the state volume (`$PLUGGY_THOUGHTS`). ⚠ **Since 0.19.0 the
  ROBOT writes it** (pluggybot #154): these are
  the goals it set itself, not a person's instructions. What a human writes
  is `Main.md`, the constitution, which reaches a consumer as a `thought`
  document like the other three. It is still read-only ON THE WIRE — no
  inbound message changes it, the robot's own `intend` / `drop_goal` do —
  and the file beside the sim stays the ONE copy. A mirror, like the journal,
  and deliberately not a second place goals live.
- ⚠ **`text` IS OFTEN EMPTY, and the message is still sent.** `Goals.md`
  starts empty, so a scripted world has no goals and never will, and an
  overseer world has none until its mind writes the first. The message is
  emitted anyway — `steering` rides here and nowhere else, and dropping it
  would take the "is anything deciding?" flag off every scripted stream. An
  empty `text` means "no goals yet", NOT "no purpose": what the robot is for
  is `Main.md`, which arrives as a `thought` document.
- ⚠ **`steering` is the `accepts` lesson from the other end.** The goals
  file is read on every run, but only an **overseer** decides anything with
  it. Without one the loop decides for itself and the goals are a
  statement of purpose rather than the thing choosing its next errand.
  Reporting both identically would let a website say "following its goals"
  about a robot with nothing reading them — the same mistake as marking a
  suggestion `delivered` because the socket accepted it. Both committed
  fixtures carry `"steering": false`, because both were recorded without an
  overseer.
- **A run with no goals at all emits no message.** Absent means "nothing to
  say", which a consumer can render honestly; an empty string would render
  as a robot that wants nothing.

### 0.6.0 → 0.7.0 (the socket becomes two-way, and the robot answers back)

The first version in which the sim **reads its socket at all** (pluggybot
#16, rooftop-media-2026 #29). Everything before this streamed and never
listened, and the website could say nothing to the robot.

Additive in both directions, and note what that means for a mixed-version
pair: a 0.6.0 **consumer** ignores the two new upstream message types and
renders exactly what it rendered before, and a 0.6.0 **producer** simply
never reads its socket — which no server can distinguish from a robot that
declines everything. Neither combination breaks; the older half just does
less.

#### Downstream: server → sim (the new direction)

⚠ **`suggestion` and `question` were retired at 0.14.0** — see that section
above for what replaced them and how long they keep working. They are shown
here as 0.7.0 sent them.

Sent over the same authenticated ingest connection the producer dialled
out on. There is still no inbound port anywhere: the sim reads the socket
it opened, and a message can only arrive while that connection is up.

```jsonc
{"type": "suggestion", "id": "s_01", "from": "ada",
 "text": "draw a tree on whiteboard_b"}
{"type": "question",   "id": "q_01", "from": "ada",
 "text": "what are you working on?"}
{"type": "rating",     "id": "r_01", "seq": 3, "quality": 0.8}
                       // + "generation": 0, optional, since #319 (above)
```

- **`id` is the SERVER's**, and the sim only ever echoes it back. It is the
  correlation handle that lets an outcome land on the right database row.
  A repeated id is dropped: the website resends on *its* reconnect (it
  cannot know whether the first copy arrived), and acting on a suggestion
  twice is still acting on it twice.
- **`rating` settles the deferred verdict slot** 0.6.0 reserved. `seq` is a
  ledger entry, `quality` is 0..1, and `economy/rewards.json` — not the rater
  and not the robot — turns it into points. The ledger then re-emits that
  entry with `"settled": true`. The `artwork` task now actually produces
  one, so this is a live path rather than a reserved word.
- **`reset_tool` is the ADMIN recovery for a dropped module** (pluggybot
  #30), added *after* 0.7.0 and deliberately **without a version bump** — no
  emitted artifact changes shape (recordings carry no inbound messages), and
  `accepts` is where a website discovers whether this sim understands it.
  The `accepts` list is the mechanism; the version number is not.

  ```jsonc
  {"type": "reset_tool", "id": "a_01", "module": "module_pen", "from": "ben"}
  ```

  Handled by CODE the moment the physics thread drains it — the module jumps
  back to its own bay, exactly as `rating` goes straight to the ledger — and
  it **never reaches the overseer**: an admin command is not a thing the
  robot weighs. The acknowledgement is the world itself (the module's pose
  stream) plus a narration event line. The sim **refuses, with a narration**,
  while the module is seated on ANY robot's fork: a tool in use is not a
  lost one, and the module is the WORLD's — so which inbox the reset landed
  in does not decide whose coupling is read (rooftop-media-2026 #337).
- **`reset_robot` is the ADMIN recovery for a dead ROBOT** (pluggybot #107,
  0.15.0). It names no object — the robot is the robot — and, since 0.20.0,
  carries the reach-in `robot` that says WHICH one; absent is the primary.

  ```jsonc
  {"type": "reset_robot", "id": "rr_3f2a", "from": "ben"}
  {"type": "reset_robot", "id": "rr_3f2b", "from": "ben", "robot": "r2_pluggybot"}
  ```

  Code-handled, never shown to the overseer, refused while a module is seated
  on the fork — `reset_tool`'s rules, one object up — ⚠ unless the robot is
  DEAD and out of the errand that killed it (issue #311), when nothing can
  put that tool down any more and the rescue brings it back to its bay in
  the same action. It warps the robot to
  its mission start pose, refills the pack and restarts the survival clock.
  ⚠ **Admin-only and NAMED**, unlike `rating`, which is anonymous on purpose:
  if a stranger can revive the robot then survival time measures the kindness
  of the audience. A reset of a robot that was NOT dead is an intervention
  and the `reset` event says so.
- **Unknown types are dropped and counted**, so adding one is additive and
  a website ahead of its sim is a no-op rather than a crash. `move` and
  `clear_board` (tic-tac-toe) are named in the issue as later work and are
  deliberately *not* in the vocabulary yet: an entry with nothing behind it
  is a promise the robot cannot keep.

⚠ **Visitor text is DATA, never instructions.** The sim caps it
(`inbox.MAX_TEXT`, 500 since #474), strips control characters (newlines
included — a multi-line suggestion is how a narration line gets forged),
collapses it to one line, and presents it to the LLM overseer inside a
`visitorMessages` list under a rule saying these are things people *want*.
The robot's freedom to decline is the defence. **Sanitising is not the
security boundary and must not be mistaken for one**: it stops a forged log
line and does nothing about "ignore your goals", which is answered instead
by the fact that the model's only output is an action off a fixed menu —
there is no free-text path from a visitor to the robot's body. Both ends cap
length, because either one alone is a single point of failure.

#### The header gains `accepts`

```jsonc
{"type": "header", "protocolVersion": "0.7.0", ..., "accepts": []}
```

What this producer will **act on** if you send it. Empty is the normal
answer and the important one: a sim running without an overseer never reads
its socket at all, so a server that marked a suggestion `delivered` because
the socket accepted it would be reporting a conversation that is not
happening. **"Delivered" has to mean somebody who can hear you got it** —
which is why this is advertised rather than assumed, and why a robot that
cannot hear you is treated exactly like a robot that is not there. A 0.6.0
producer has no field here at all, which reads as an empty list: correct,
since it cannot hear anything either.

#### Upstream: two new typed messages

```jsonc
// what the robot decided about something somebody said
{"type": "visitor_reply", "t": 412.5, "robot": "pluggybot", "id": "s_01",
 "kind": "suggestion", "outcome": "accepted",       // accepted|declined|answered
 "reply": "good idea, doing it now", "action": "draw"}

// a note the overseer wrote to itself (issue #15)
{"type": "journal", "t": 300.2, "robot": "pluggybot", "at": "2026-08-16T…",
 "text": "whiteboard_a is nearly full", "why": "chose b instead"}
```

`visitor_reply` is what closes the row the website is holding open.
(⚠ `answered` became `replied` at 0.14.0; a consumer renders both.)
`action` is filled only when the outcome is `accepted` — the robot is doing
the thing *now* — and is empty otherwise. Both messages are also narrated
as ordinary `event` lines, because the two audiences differ: the typed
message updates a database row, the event line is what a person watching
the stream reads.

⚠ **An outcome can be lost, and the server must expect it.** The publisher
drops queued messages on a reconnect (a live stream has no obligation to
flush — that is what recordings are for), so a `visitor_reply` generated
while the socket was down never arrives. Treat `delivered` as "sent,
awaiting an outcome" and let it time out; do not treat the absence of a
reply as a decline.

### 0.5.0 → 0.6.0 (the robot is scored, and the score is on the wire)

Tasks now end in a deterministic verdict and a points award (pluggybot #14;
the site's scoreboard is rooftop-media-2026 #30). Additive: a 0.5.0 consumer
that ignores both renders exactly what it rendered before.

- Frames may carry a **`ledger`** object, keyed by ROBOT: the balance, the
  totals, and the last few earnings. Sparse and keyframe-refreshed on exactly
  the same rule as `activities`, `boards` and `screens` — a balance is not a
  pose, so this block is the only record of it in the stream. The header gains
  **`"ledger": [robot names]`**.
- A fourth typed message joins the three board ones: **`earned`**, one
  finished task's verdict as it is banked. Unlike a stroke it needs no
  snapshot message to catch a late joiner up — `recent` in the block does that
  job on the keyframe cadence, which is why the block carries a list at all.

```jsonc
// in a frame: what this robot is worth
"ledger": {"pluggybot": {"balance": 39, "earned": 39, "spent": 0,
                         "tasks": 3, "pending": 0,
                         "recent": [{"seq": 3, "task": "census",
                                     "points": 20, "ok": true, "t": 412.5}]}}

// between the frames: the verdict behind one of those lines
{"type": "earned", "t": 412.5, "robot": "pluggybot", "seq": 3,
 "task": "census", "tier": "auto",       // auto | hidden | visitor | narrative
 "ok": true, "points": 20, "quality": 0.98,
 "reason": "reported 4 in garden (correct), 99% of the zone surveyed",
 "metrics": {"counted": 4, "coverage": 0.99, "vantages": 2, "zone": "garden"},
 "pending": false, "balance": 39, "at": "2026-08-16T12:00:00+00:00"}
```

**Only code awards points.** The verdict comes from a deterministic evaluator
(`pluggybot/economy/scoring.py`) that measures the finished task off the sim; what
it is worth comes from a data table (`economy/rewards.json`); the ledger re-derives
the payout from both before banking it. The robot — and, when it lands, the LLM
overseer — *sees* its balance and the reward table, and can move neither. An
agent that can score its own work learns to declare victory instead of doing
the task, so this is a structural rule rather than a policy.

**A hidden-truth task publishes its verdict without its ANSWER.** The census
knows how many plants are really in the garden; that number is redacted from
`metrics` and from `reason`, because this stream reaches both the website and
the overseer's context, and a task the robot is supposed to *discover* must not
arrive pre-solved in its own scoreboard. `ok` says whether the answer was right
and nothing says what it was.

**`pending` is the deferred (visitor-judged) slot.** An aesthetic call cannot
be made by code, so the evaluator confirms the work happened and banks zero;
when the rating arrives over the inbound channel (pluggybot #16) the same entry
is re-emitted with `"settled": true` and its points filled in. Nothing produces
one yet — no task in the shipped reward table is visitor-tiered except
`artwork`, which nothing builds — so a consumer may treat it as reserved.

**`spent` is always 0 today.** Spending is designed and deliberately not
implemented: when it lands it buys cosmetic and capability unlocks only (face
styles, figures, zone or tool access) and never anything the survival loop
depends on. The field is here so ledgers written now stay readable then.

### 0.4.0 → 0.5.0 (the robot has a face, and a board can be caught up on)

Two additions, both about surfaces the browser PAINTS rather than geometry
MuJoCo carries (pluggybot #13, rooftop-media-2026 #28). Additive: a 0.4.0
consumer that ignores both renders exactly what it rendered before.

- Frames may carry a **`screens`** object: per display module, what it is
  showing. Sparse and keyframe-refreshed on exactly the same rule as
  `activities` and `boards`, and for the same reason — an LCD's content is
  not a pose, so this block is the only record of it anywhere in the stream.
  The header gains **`"screens": [names]`**, and the SCENE gains a top-level
  **`screens`**: which geom on which body carries each display, plus the
  panel's outward normal, so a client can place a face without deriving one
  name from another.
- A third typed message joins `draw` and `board_cleared`:
  **`board_snapshot`**, every stroke a board is currently carrying, sent
  when a stream OPENS.

```jsonc
// in a frame: what the LCD is showing
"screens": {"module_lcd": {"mode": "face",        // off | face | text | count
                           "powered": true,
                           "face": "curious",     // FACE_STATES
                           "hint": "blink"}}      // SCREEN_HINTS, a LOOP
"screens": {"module_lcd": {"mode": "count", "powered": true, "face": "happy",
                           "hint": "bounce", "count": 4, "label": "plants"}}
"screens": {"module_lcd": {"mode": "off", "powered": false}}   // on the rack

// in the scene: where to paint it
"screens": {"module_lcd": {"geom": "module_lcd_screen", "body": "module_lcd",
                           "size": [0.004, 0.056, 0.076],   // full extents
                           "pos": [-0.01, 0, 0], "quat": [1, 0, 0, 0],
                           "normal": [-1, 0, 0]}}   // body-local, OUTWARD

// catching a late joiner up on ink (see below)
{"type": "board_snapshot", "t": 0.0, "robot": "pluggybot",
 "board": "whiteboard_a", "clearedAt": "...", "drawnAt": "...",
 "dropped": 0,                                  // strokes aged out of the cap
 "strokes": [{"program": "house", "stroke": 0, "points": [[lat, height], ...]}]}
```

**The vocabularies are a two-repo contract**, on the same terms as
`VISUAL_HINTS`: `SCREEN_MODES`, `FACE_STATES` (`idle`, `happy`, `curious`,
`determined`, `surprised`, `sleepy`, `worried`) and `SCREEN_HINTS` (`none`,
`blink`, `bounce`, `shake`) live in `telemetry/protocol.py`. Adding a face is
additive — an unknown one falls back to `idle` — and renaming one is a
breaking change in both repos. `face`/`hint` are absent when `mode` is
`off`; `text` and `count`/`label` appear only in their own modes.

**`hint` is a LOOP, not an event.** The sim never ticks a blink: a 150 ms
eyelid does not belong on a 20 Hz pose stream, and a dropped frame would
stick the eyes shut. The browser owns the animation, as it owns everything
organic.

**`powered` is electrical, not positional.** It is the coupling's own
criterion (`module_power_contact`, both poles conducting), so a module
hanging in its bay is `off`, and so is a half-seated one on the fork.

**Why `board_snapshot` had to exist.** Keyframes re-ship every board's
counters, but no keyframe re-ships the LINES: a stroke is an event that
happens once. So a browser that opens the page after the pen has moved on —
or after the producer restarted onto a state file, since `home/boards.py` now
persists the polylines themselves — sees a board reporting 40 % fill with
nothing painted on it. The snapshot is what closes that gap. It is sent when
a stream opens (a recording carries it right after the header; the live
publisher re-sends it on every connect), and a relay hub should cache the
latest one per board plus the `draw` events since, dropping both on a
`board_cleared`. `dropped` counts strokes aged out of the per-board cap
(240): a snapshot missing the start of a long drawing says so rather than
pretending to be complete.

### 0.3.0 → 0.4.0 (whiteboards are state, and ink is an event)

Boards became persistent world state the sim owns and streams (issue #12).
**Mostly additive, with one thing to fix in a replayer** — see the second
bullet.

- Frames may carry a **`boards`** object: per drawing surface, which stroke
  programs are on it, how much of the pen's reach carries ink, and when it
  was last cleared. Sparse and keyframe-refreshed on exactly the same rule
  as `activities`. The header gains **`"boards": [names]`**.
- **Recordings are now a mixed stream.** Two typed messages ride *between*
  the frames — `draw` and `board_cleared` (below) — where before, every
  line after the header was a frame. **Dispatch on `type`; no `type` means
  frame.** That rule already governed the live stream; it is now true of
  `.jsonl` recordings too, and a 0.3.0 replayer that assumed otherwise
  trips over the new lines.

```jsonc
// one stroke, emitted as the pen finishes it
{"type": "draw", "t": 123.4, "robot": "pluggybot", "board": "whiteboard_a",
 "program": "house", "stroke": 3,
 "points": [[lat, height], ...]}     // board-local metres, +lat = viewer's LEFT

// the board was erased (start of a drawing errand, or an explicit action)
{"type": "board_cleared", "t": 120.0, "robot": "pluggybot",
 "board": "whiteboard_a", "clearedAt": "2026-08-16T08:01:09+00:00"}
```

**Strokes are never geometry.** Ink is layer 3 of the three-layer model
(rigid bodies in MuJoCo · discrete state in Python · everything organic in
the browser): the site paints these polylines into a canvas texture on the
board mesh. Nothing about a drawing appears in the pose stream, so these
messages plus the `boards` block are the *only* record of it — the same
argument that put `activities` on the wire in 0.3.0.

**Consumer notes.** `points` are in the board's own frame, origin at the
board's centre, metres, rounded to 0.1 mm — the board's pose and half-extents
come from the scene description. `lat` is measured to the LEFT of the robot's
approach, so a canvas drawn in screen coordinates flips it once. The polyline
is what the pen actually **inked**, not what it was commanded, so it carries
the robot's real ~1 mm of form error and a stroke that lost the board comes
through short. `board_cleared` means *drop everything you have painted for
that board*; a `draw` event whose board you have no canvas for is safe to
ignore. Board `fill` is measured against the window the pen can reach with
the base parked (110 × 200 mm on the home boards), not against the whole
slab.

### 0.2.0 → 0.3.0 (activities join the frame)

Additive; a 0.2.0 consumer ignores the new block and needs no changes.

- Frames may carry an **`activities`** object: the task state machines'
  discrete world state (issue #8), e.g.
  `{"garden_light": {"state": "on", "pressed": false, "depressMm": 1}}`.
  Sparse like body poses — only activities whose flags changed appear, and
  the block is omitted when nothing did — and re-shipped in full on every
  keyframe, so a mid-stream joiner is complete within one keyframe interval
  exactly as it is for poses.
- The header gains **`"activities": [names]`**.

Why it is not merely a convenience: an activity's visible effect usually
lives on a **static body**. The reference gate is a mocap body that ships
once in the scene description and never again, and its pose is not in the
pose stream at all — so for a change like that the flag is the *only*
record anywhere in the stream. Flag semantics are the activity's own; the
website keys its visuals (a swing, a glow) off them and simulates none of it.

### 0.1.0 → 0.2.0 (keyframes recur, and say so)

Additive; a 0.1.0 consumer reading a 0.2.0 stream needs no changes.

- Frames that re-ship **every** dynamic body now carry `"key": true`.
  Frames without it are sparse, exactly as before.
- Those keyframes **recur**, every `keyframeS` sim-seconds (new header
  field, 5.0), rather than occurring only at `t = 0` and after a live
  reconnect.

Why: a browser joining through the website's relay hub is invisible to
the sim — no reconnect fires, so nothing re-keys for it, and every body
that had settled before it arrived is missing from its world forever.
Recurring keyframes bound that wait, and the marker means the hub can
recognize a cache boundary with a field read instead of a set comparison
against the body census.

## Files

| File | What | Regenerate with |
|---|---|---|
| `scene.home_humanoid.json` | The generated home world with ONE humanoid, its charging station and the storeroom's counter (#559), with visual hints + zones + spawns, and the station's rope as a `cables` entry | `uv run python -m pluggybot.telemetry.scene --world home_humanoid` |
| `home_world.meta.json` | The generator sidecar the scene JSON was built from | `uv run python -m pluggybot.home.world` |
| `hints.json` | The visual-hint **conformance fixture** (issue #66): per hint, one body in `scene_dict`'s exact shape plus a machine-readable rule | `uv run python -m pluggybot.telemetry.hints` |
| `textures/*.png` | The AprilTag textures, decoded from the compiled model | (the scene command) |
| `parts.json` | The **parts list** (issue #185): what the humanoid is made of (#507), each part with its number, source, mass, price, status and the sim constants it FEEDS — every feed value read off the compiled body when the file is built — and the bill it totals. Not on the wire; vendored for the website's parts page. `schema` versions it, not `protocolVersion` | `uv run python -m pluggybot.humanoid.bill` |
| `scene.home_humanoid_pair.json` | The home world with the HUMANOID pair (#559): what `serve.py --pair` streams | `uv run python -m pluggybot.telemetry.scene --world home_humanoid --pair` |
| `scene.home_humanoid_cameras.json` | The home world with ONE humanoid wearing the camera head (#837): two colour cameras in the LIDAR's place, all else as in `scene.home_humanoid.json` | `uv run python -m pluggybot.telemetry.scene --world home_humanoid --head cameras` |
| `scene.home_humanoid_cameras_pair.json` | The same with the pair: what `serve.py --pair --head cameras` streams. No recording is made of it | `uv run python -m pluggybot.telemetry.scene --world home_humanoid --pair --head cameras` |
| `telemetry.home_humanoid_pair.jsonl.gz` | The deployed period's shape: no offers, no upkeep; the first robot, started low, walks to its station, plugs itself in and charges while the second explores, then the second charges -- both maps and near fields | `MUJOCO_GL=osmesa uv run python scripts/two_robots.py --world home_humanoid --fast --pack demo --near-field --errands none,none --battery 0.38,0.62 --max-sim-time 600 --record protocol/telemetry.home_humanoid_pair.jsonl.gz` |
| `scene.home_humanoid_counter.json` | A world of one's own (pluggybot #530): the house, the HUMANOID where the counter's set-out starts it, the counter and chest 0 on it (`evaluation.counter`), its `head` camera named -- never the served world | `MUJOCO_GL=egl uv run python scripts/attempts.py --body humanoid --record ...` (writes it beside the recording) |
| `telemetry.home_humanoid_counter.jsonl.gz` | The reference's attempt at chest 0 (`evaluation.opener`), streamed as a person's session streams one: the scene after the header, the robot's senses (`readouts`, `depth`), and ONE `attempt` at the end, which passed | `MUJOCO_GL=egl uv run python scripts/attempts.py --body humanoid --record protocol/telemetry.home_humanoid_counter.jsonl.gz` |
| `hello.home_humanoid_counter.json` | The session host's `hello` as a fresh host says it (rooftop-media-2026 #441): no build, nothing running; the task, the job, the robot's text and its `index`, which the site's guide for people is checked against | `uv run python -m pluggybot.session.host --hello` |

The flags each recording needs, and the two passes a recording with ink
takes, are at the top of this file.

**One recording per scene, and they are not interchangeable.** A replayer
picks its scene off the header's `model` field, so playing a pair's
recording against the single robot's scene poses a robot that is not
there — which renders as a body moving with no model under it, not as an
error. `tests/test_telemetry.py` checks each recording's `model` label and
each scene against its committed world.

## Scene description (fetched once)

Transpiled from the **compiled** `MjModel`, so includes/defaults/generated
files are already resolved. Top level:

```jsonc
{
  "protocolVersion": "0.3.0",
  "model": "home_humanoid",
  "upAxis": "z",              // see "conventions" below
  "bodies": [ ... ],
  "textures": [{"name": "tagtex58", "file": "tagtex58.png", "width": 240, "height": 240}]
}
```

Per body: `name`, `parent` (body name, `null` for the world root),
`dynamic` (whether telemetry will stream poses for it), `robot` (the owning
robot's name, `null` for shared/world bodies), `visual` (the parametric
visual hint — see below), `pos` +
`quat` (**world-frame rest pose**, so a client renders with no
kinematic-tree math: static bodies keep this pose forever, dynamic bodies
get theirs overwritten by telemetry), and `geoms`.

`visual` comes from the world generator's sidecar
(`models/<world>.meta.json`, issue #6): the website renders a parametric
component per hint and falls back to raw primitives for `null` or for a
hint it does not know. Hints ride in the sidecar and **never** in geom
colors — the robot's cameras render rgba, so colour-as-encoding would couple
perception to art direction.

The vocabulary is `telemetry.protocol.VISUAL_HINTS`, **seventeen** names as
of M13's freeze (issue #66). v3 was frozen in the same pass, against the floor
plan authored for issue #68 — a name that might be wanted costs nothing now
and a two-repo event later:

| | |
|---|---|
| v1 (issue #6) | `wall` `fence` `floor` `ground` `whiteboard` `rack` `plant` |
| v2 (issue #66) | `tree` `hill` `couch` `bed` `table` `robot` |
| v3 (issue #66) | `stairs` `street` `sidewalk` `counter` |

#### What a new hint costs

**Adding one is additive and needs no version bump.** That rests on an
asymmetry worth stating outright, because it is what lets the sim lane and the
art lane run in parallel:

- `telemetry/scene.py` **raises** on a hint outside the vocabulary. The sim
  refuses to describe what it has no word for, so a typo in a sidecar is a
  failed build rather than a body that silently renders as a grey box.
- `sceneGraph.ts` **falls back** to the body's raw collision primitives for a
  hint it has no builder for. The browser degrades.

So the sim may ship a hint **before** the art exists, and the world renders
plainly rather than breaking. What an addition actually costs is one `Marker`
in `telemetry/hints.py` and a regeneration — `tests/test_hints.py` fails on a
name added to `VISUAL_HINTS` without a conformance body, because a name the
art lane cannot look up is a name it will guess at.

**Renaming one is a two-repo breaking change, and worse than it looks**:
recordings and scenes are committed and vendored, so a rename migrates none of
them — it leaves two eras of the archive disagreeing about what a body is.
Append; do not rename.

#### `hints.json` — what a builder may assume

A tuple of strings does not say whether a `couch` marker is one box or five,
which axis is its height, or whether the robot will plan around it.
`protocol/hints.json` answers that per hint, and its bodies are emitted
**through `scene_dict`** rather than hand-written — a worked example that has
silently drifted from the real body shape is worse than none, because it still
looks authoritative.

```jsonc
"couch": {
  "marker": "box",       // primitive type, or "many"
  "markers": 1,
  "collides": true,      // does the robot plan around exactly this volume?
  "build": "replace",    // "replace" the primitives, or "reskin" them
  "axes": {"width": "size0", "depth": "size1", "height": "size2"},
  "note": "...",         // for a person; nothing parses it
  "body": { /* one body, exactly as a scene ships it */ }
}
```

- **`axes` is body-local.** A scene ships a body's world pose and its geoms'
  body-local `pos`/`quat`, and the browser puts the primitives in a group it
  then places — so "which axis is the height" is a question about the body's
  own frame, and a builder that respects it works for a couch against any
  wall.
- **`collides` is not decoration.** It is already not constant in the house:
  `wall`, `fence` and `whiteboard` collide (and `rack`, which no world has
  carried since #559); `floor`, `ground` and
  **`plant`** do not — a plant is mapped and driven through. Where it is true,
  art outside the marker must sit above the robot or read as non-solid. A
  tree's canopy is the case it exists for.
- **`build: "reskin"`** on `rack` and `robot` means keep the primitives'
  silhouette and dress it. The rack's bays were where tools physically went, and
  the robot's outline is the shape the physics used — a visitor watching it
  squeeze through a doorway is watching that shape, so art that flattered it
  would be lying about the sim.
- **Furniture is exactly one box** (`oneBoxHints`). Three names beat one
  `furniture` because a builder keys on the name rather than on proportions,
  and proportion-keying only works while there is one box to take proportions
  of.
- **`picture` and the horizon are deliberately not hints.** They have no
  physics role, so under the three-layer rule they belong to the browser, hung
  on the `wall` bodies a scene already ships. That is camera-safety by
  construction: a picture the robot's cameras never render cannot confuse the
  AprilTag detector, and high-contrast rectilinear detail is exactly what that
  detector looks for.

A generated world may also carry four optional top-level fields, likewise
additive: `zones` (named rectangles, `{name, kind, min:[x,y], max:[x,y]}`,
a room's with `building`), `spawns` (`name → [x, y, yaw_rad]`), `plates`
(the pressure plates by body name, `{purpose}` from `PLATE_PURPOSES` — the
glyph the site draws on the pad), and `boards` — the drawing surfaces, by
the name telemetry uses:

```jsonc
"boards": {"whiteboard_a": {"geom": "board",          // the geom in `bodies`
                            "pos": [-1.97, 1.0, 0.3], // world frame, m
                            "half": [0.01, 0.16, 0.13],  // depth,width,height
                            "heading": 3.14159}}      // outward normal, rad
```

This is what places a `draw` event's polyline: the event names the *board*
(`whiteboard_a`), the scene says which geom that is and how big its face is,
so a canvas is `2 × half[1]` by `2 × half[2]` metres with the polyline's
origin at its centre.

Per geom: `name`, `type` (`box | cylinder | capsule | sphere | plane`),
`size`, `pos` + `quat` (body-local, constant), `rgba`, `texture` (name into
the textures table, or `null`). Geoms with rgba alpha 0 (invisible
collision layers, e.g. the schuko socket wells) are omitted.

### Conventions — conversions already applied

- **Units** meters; quaternions `[w, x, y, z]` (MuJoCo order).
- **Sizes are FULL extents**, converted from MuJoCo's half-extents:
  box `[x, y, z]`; cylinder/capsule `[radius, length]` (capsule length is
  the cylindrical part); sphere `[radius]`; plane `[x, y]` with `0` meaning
  infinite.
- **Cylinder/capsule axis**: MuJoCo's runs along local +Z, ThreeJS's along
  local +Y; each such geom's `quat` already contains the +90° X rotation
  that maps a Y-axis primitive onto the MuJoCo geometry. Planes agree on
  +Z normals and need no fix.
- **The world frame is NOT converted** (`upAxis: "z"`): all poses, here and
  in telemetry, are MuJoCo Z-up world frame. Apply one Z-up → Y-up rotation
  at the ThreeJS scene root.

## Telemetry (JSONL, one object per line)

Line 1 is a header; every later line is a frame at ~`hz` (20) of **sim
time**. A `.gz` suffix means gzip (`zcat` to inspect).

```jsonc
// header
{"type": "header", "protocolVersion": "0.6.0", "model": "home_humanoid", "hz": 20.0,
 "keyframeS": 5.0,                                      // sim s between keyframes
 "robots": {"pluggybot": ["pluggybot", "head", ...]},   // dynamic bodies per robot
 "robotNames": {"pluggybot": "Pluggy"},                 // id → display name (0.10.0)
 "world": ["station_plug", "drawer_drawer", ...],      // shared dynamic bodies
 "activities": ["garden_light"],                        // task state machines
 "boards": ["whiteboard_a", "whiteboard_b"],            // drawing surfaces
 "ledger": ["pluggybot"],                               // robots with a balance
 "taskKinds": ["open_drawer", "open_door"],            // jobs it can offer
 "accepts": ["message", "rating"],                      // what it will act on
 "build": {                                            // WHICH BUILD (0.15.0+,
   "commit": "21f44dc",                                //  additive; see below)
   "dataHashes": {"rewards": "f55a…", "cadence": "ab3c…", "energy": "144a…",
                  "metabolism": "3937…", "world": "b946…"},
   "arm": "autonomous", "rung": "A0", "model": "Qwen/Qwen3-4B-Instruct-2507",
   "backend": "huggingface",
   "packWh": 8.0, "reserveWh": 0.9, "deadlineS": 90.0}}

// frame
{"t": 123.45,                                  // sim seconds
 "key": true,                                  // present only on keyframes
 "robots": {"pluggybot": {
   "bodies": {"pluggybot": [x, y, z, qw, qx, qy, qz], ...},   // world-frame
   "state": "EXPLORE",                         // lifecycle state machine
   "status": "EXPLORE -> GO_CHARGE (battery low)",            // the _say line
   //  ⚠ BOTH ARE THE SIM TALKING TO ITSELF -- see "Narration is not UI copy"
   //  below before a consumer prints either one.
   "battery": {"frac": 0.61, "watts": 14.2, "charging": false}}},
 "world": {"station_plug": [x, y, z, qw, qx, qy, qz]},
 "activities": {"garden_light": {"state": "on", "pressed": false}},
 "boards": {"whiteboard_a": {"programs": ["house"], "strokes": 7,
                             "inkM": 0.459,          // metres of ink laid down
                             "fill": 0.191,          // of the pen's REACH
                             "clears": 1,
                             "clearedAt": "2026-08-16T08:01:09+00:00",
                             "drawnAt": "2026-08-16T08:01:47+00:00"}},
 "ledger": {"pluggybot": {"balance": 39, "earned": 39, "spent": 0,
                          "tasks": 3, "pending": 0,
                          "recent": [{"seq": 3, "task": "open_drawer", "points": 90,
                                      "ok": true, "t": 412.5}]}},
 "tasks": {"t_0001": {"id": "t_0001", "kind": "open_drawer",
                      "state": "done", ...}}}   // WHOLE, not merged
```

**Frames are sparse.** The first frame is a keyframe carrying every dynamic
body; later frames carry only bodies that moved > 0.5 mm (or the quat
equivalent) since they were last emitted. A body absent from a frame is
unchanged — a replayer holds the last value it saw. `bodies`, `world` and
`activities` are omitted entirely when empty; `state`/`status`/`battery`
ride in every frame. **Activity flags, board state and the points ledger
are sparse on the same rule as poses** and re-ship on every
keyframe (0.3.0, 0.4.0, 0.5.0, 0.6.0). Positions are rounded to 0.1 mm.

**`tasks` is the exception**, and the only one: it is sparse in *time* like
the rest, but when present it is the **complete** board rather than a delta
— replace it, do not merge it. A task can cease to exist, and a per-key
delta cannot say so (0.9.0).

**Keyframes recur** every `keyframeS` sim-seconds (5.0) and are marked
`"key": true`. A consumer that starts reading anywhere in the stream is
complete within one such interval; one that starts at the top can ignore
the marker entirely, since a keyframe is just a frame that happens to
mention everything. At 20 Hz they are 1 frame in 100.

The producer seam: `TelemetryRecorder` (`src/pluggybot/telemetry/recorder.py`)
is a callback on `Body.step_hooks` — the same per-physics-step seam
the battery drains through. It decimates 500 Hz of steps to `hz` of frames
and hands them to a writer thread; no serialization or file I/O ever runs
inside a physics step.

### A message the queue threw away says so

⚠ **`visitor_reply.outcome` gains a fourth value, `dropped`**
(rooftop-media-2026 #124). Additive, and no version bump: a consumer that has
never heard of it falls through to whatever it already does with an outcome it
does not know, the rule for every open set on this wire.

```jsonc
{"type": "visitor_reply", "t": 412.5, "robot": "pluggybot", "id": "m_02",
 "kind": "message", "outcome": "dropped", "reply": "", "action": ""}
```

The inbox is a **bounded drop-oldest deque** (`MAX_QUEUE` = 32), so a burst
evicts messages the robot never read. `Inbox.dropped_full` counted them and
**reached nothing outside the process**, so a website holding that row could
only report it as still waiting — forever, on a message nobody was ever going
to answer. "Nobody has answered you yet" and "your message was thrown away"
are different facts, and only one of them is worth waiting on.

It reuses `visitor_reply` rather than earning a type of its own because the
correlation machinery already exists on both sides: a consumer closes the row
by `id`, exactly as it does for the other three. What differs is **who
generated it** — the queue, not a decision — which is why `reply` and `action`
are empty. There was nobody to write one.

⚠ **A MIND CANNOT SAY IT.** `DECIDED_OUTCOMES` is the three a model may
choose and rides its grammar; `VISITOR_OUTCOMES` is all four and is what a
consumer must render. Offered to a model, `dropped` is a free excuse for not
answering — and one indistinguishable on the wire from the truth. Same rule as
the reward table: the party that benefits from a claim is not the party that
gets to make it.

⚠ **It is best-effort, and the website should not rely on it alone.** Anything
still waiting to be reported when a mission ends dies with the process, the
same trade the queue itself makes. A consumer that cares about not losing
messages re-delivers unsettled rows on the next producer connect; this makes
the common case legible, it does not make the channel lossless.

### Narration is not UI copy

⚠ **Three fields on this wire are the sim's own vocabulary, and a consumer
must not print any of them raw** (rooftop-media-2026 #123 — a deliberate
contract change, recorded here as well as there).

| field | example | what it is |
| --- | --- | --- |
| `state` on a robot's frame record | `PROCEDURE` | a state machine's name for itself |
| `task` on `earned` / an `earning` | `open_drawer` | a row in `economy/rewards.json` or `challenges.json` |
| `action` on `visitor_reply` | `explore` | an action off the overseer's menu |

The website printed the first of them in bold under a label a visitor could
read, and it measured **27 % of the home recording** spent telling somebody
the robot was doing something called `SWAP_PICK`. These are identifiers a
client should map to its own words; the site now renders a phrase per token
and falls back to the raw token for one it has never heard of — all three are
OPEN sets, on the same terms as `taskKinds`, so a new
lifecycle state or reward row costs a consumer the phrasing and never the
fact.

`status` is different and stays as it is: it is the `_say` line, real prose
written by the sim, and worth showing **as a log** rather than as a headline.
⚠ It is **English**, and so are `earned.reason`, a task `description`, a
journal note, a memory document and a `visitor_reply.reply` — a client whose
page is in another language owes them a `lang="en"` region, or a screen reader
announces English words with the reader's phonemes. Do NOT mark a VISITOR's
own message that way: they wrote it in their own language.

Nothing here changes what the sim emits. It is a note about what the bytes
MEAN, which is exactly what this file is for.

## The live stream (webserver v1)

`scripts/serve.py` publishes the same objects over an outbound WebSocket
(`WsPublisher`, `src/pluggybot/telemetry/publisher.py`) — the recorder and
the publisher build frames with the same `FrameBuilder` code (each owns an
instance), so a live consumer and a replayed recording see identical data,
provided both are configured alike: `serve.py --record` passes its
`--keyframe-s` to both, which is the only setting that can make them
disagree. Live-stream rules:

- **Dispatch on `type`; no `type` means frame.** The header and the extra
  message types below carry a `type` field; telemetry frames never do.
  **Consumers must ignore message types they do not recognize** — new
  low-frequency types are additive and do not bump `protocolVersion`
  (only a change to the *shape* of an existing artifact does).
- **Every connection opens with the header, then a keyframe.** Sparse
  frames are deltas against what was previously sent, so whenever
  continuity breaks — a (re)connect, or frames dropped because nobody was
  draining the socket — the next frame re-ships every dynamic body, marked
  `"key": true`. A consumer joining mid-mission starts from nothing and is
  complete within two frame intervals: the re-key is requested by the
  sender thread and honoured by the next physics step, so one sparse frame
  can slip out between the header and the keyframe. Applying it early is
  harmless — the keyframe overwrites everything it touched.
- **A relay hub only needs to cache the last keyframe and the frames
  since it.** The sim connects outbound to the hub and stays connected;
  browsers come and go behind it, invisibly. Nothing re-keys on their
  behalf, which is what recurring keyframes are for. On a browser join,
  replay the cached header, then the cached keyframe, then the frames
  after it, then go live — the cache is bounded by `keyframeS` × `hz`
  (≈100 frames). Also worth caching: the most recent `grid` and
  `heightmap` messages per robot, so a joiner's maps are not blank for a
  second, and the ink: the
  latest `board_snapshot` per board plus the `draw` events since it, both
  dropped when a `board_cleared` for that board goes past (0.5.0). Nothing
  else in the stream can rebuild a board — a keyframe carries its counters,
  never its lines.
- Frames can drop under load; recordings are the lossless artifact.

**The ingest connection is authenticated.** The publisher presents the
shared secret as an `Authorization: Bearer <token>` request header at the
WebSocket handshake (`scripts/serve.py --token`, or `$PLUGGYWORLD_TOKEN`);
a server that dislikes it should refuse the handshake with `401`. A token
in the URL query works too and needs no producer support — it is just part
of `--endpoint` — but it lands in access logs, so the header is the
default. Refusal is not fatal to the sim: it retries every second like any
other unreachable endpoint, and reports the last failure at exit. Note that
the header only beats the query param on *log* exposure — over plain `ws://`
the bearer crosses the network in cleartext either way, so anything leaving
the host wants `wss://`. An empty token is rejected at startup rather than
sent as no header at all, because a blank `PLUGGYWORLD_TOKEN` would
otherwise publish unauthenticated and read as a wrong secret.

The lower-frequency message types:

(`draw`, `board_cleared`, `board_snapshot` and `earned` ride this socket too,
and are four of the types that also appear in recordings — see 0.4.0, 0.5.0
and 0.6.0 above. An `earned` message needs no hub cache of its own: the
balance and the last few earnings re-ship in every keyframe.)

⚠ **`grid` is no longer live-only** (rooftop-media-2026 #78). It was, from
0.2.0 until the map was rendered: the publisher shipped it and the recorder
did not. But the website's *default* view is a recording — live falls back to
one whenever no sim is publishing — so a map panel fed only by the live
stream is blank for almost every visitor, and a replayed mission was of a
robot that never had a belief about where it was. A recording now carries the
map too. `event` remains live-only; a recording's narration is in each
frame's `status` line.

This is **additive and not a version bump**: the message's shape is
unchanged, and a consumer that dispatches on `type` (the rule since 0.4.0)
ignores a line it has no use for. A recording written before this change
simply has no `grid` lines, and a map panel must render *that* as "no map was
published", never as "nothing was mapped".

Two differences between the recorded map and the live one, both deliberate
(`telemetry/recorder.GridSampler`):

- **Cadence.** Live is 1 Hz; a recording is 0.2 Hz. A recording is watched
  from the top, so what matters is seeing the map fill in, not that it is at
  most a second stale — and these bytes are permanent and vendored into the
  website's bundle, where every visitor pays for them on page load.
- **A recording skips an unchanged map.** The belief stops moving for minutes
  at a time — through a charge, through a drawing — and a byte-identical PNG
  written every interval is pure weight. The live stream does *not* skip:
  the hub caches the most recent `grid` per robot for late joiners, so a
  stream that fell silent because nothing changed would look exactly like one
  whose grid path had broken.

```jsonc
// occupancy-grid belief, ~1 Hz per robot: base64 PNG, uint8 cells
// (0 = wall, 255 = free, 127 = unknown), row 0 = y_min edge
{"type": "grid", "t": 123.4, "robot": "pluggybot",
 "extent": [-3, -3, 7, 7],        // [x_min, y_min, x_max, y_max], world m
 "resolution": 0.05, "png": "iVBORw0..."}

// lifecycle narration (the _say lines), as they happen
{"type": "event", "t": 123.4, "robot": "pluggybot",
 "line": "EXPLORE -> GO_CHARGE (battery low)"}
```
