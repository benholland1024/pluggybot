# The mind (`src/pluggybot/mind/`; docs/Overseer.md is the design)

The rules for the overseer, its prompt and powers, the event map, memory,
models and money, visitors and the two minds' acts (#807; the root `CLAUDE.md`
says how this file loads, and holds the arms). A quoted heading is
Overseer.md's unless another doc is named.

- **What `mind/` never imports or reaches**: the hand jobs' references
  (`challenge/solutions.py`, `challenge/CLAUDE.md`), the capability check's
  procedures (`evaluation/CLAUDE.md`) and the parts list
  (`humanoid/CLAUDE.md`).

## A call, its deadline and its fallback

- **`CALL_TIMEOUT_S` is 600 s, STREAMED, and is a patience budget** (#117, #604
  and its follow-up; 600 since 11-22, Ben's call: quality before speed; §6
  "Streamed", "The deadline"): a decision lost to a clock is the one failure
  that is purely ours. The robots' calls stream (`llm.deadline_fetch`, held to
  the deadline in all: not streamed, none outlived the router's gateway, a 504
  at 120 s of silence). ⚠ A long think is spent standing still (~93 W, the
  world going on; 600 s is 15.5 Wh, 80 % of the reserve) and comes out of the
  1800 s between asks (`UNMINDED_AFTER_S`, stamped at the ask) and out of a
  held job's minutes (the cube's 9 and the table's 14 were not moved with it).
  ⚠ A stream silent for `llm.STREAM_SILENCE_S` (115) ends there, and no read
  waits past the deadline (a worker still reading makes the next decision
  `busy`). `INTERRUPT_TIMEOUT_S` (115) is the interrupt's own, never the
  decision's; `ESCALATE_TIMEOUT_S` (720) is an ordering above it;
  `llm.LOCAL_TIMEOUT_S` is a FLOOR (a 27.3 s cold load). ⚠ The token budget is
  sized to it: one moves with the other (`MAX_TOKENS_AUTONOMOUS`, below; §6
  "The deadline doubled"). ⚠ `scripts/overseer_probe.py --calls 50`
  under-measures a mission by about half: choose from the live robots' own
  turns, confirm with a flight.
- **A fallback's reason is FAILURE or POLICY, and the partition is ONE**
  (#117, #141): `overseer.POLICY_FALLBACKS` / `FAILURE_FALLBACKS` /
  `fallback_class` (`timeout`/`offline`/`garbled`/`cutoff`/`busy`/`no-client`
  are failures; `budget`/`idle-run`/`cooloff`/`scripted-mode`/`allowance` the
  policy working), read by `decision_failed` rows and never re-derived. Adding
  a reason is additive, renaming one is breaking (two-repo contract). ⚠
  `cutoff` is an answer whose tokens ran out before it was written (the
  response's `stop_reason`, its text unparsed; #604), never `garbled` (read as
  "decision was not JSON: ''", both robots believed their JSON was refused). ⚠
  A stream still being written at the deadline is `timeout` (`StillWriting`:
  it names who, and the robot is told its answer was still being written), and
  one that closed or failed mid-answer `offline` (`StreamClosed`); either, its
  count never come, is BOOKED AT AN ESTIMATE (`llm.CHARS_PER_TOKEN`), never
  free, its row's tokens null. Only with a wall: practice's streams are as
  they were. ⚠ A refusal (an HTTP no, `llm.CallRefused`, its text the old
  line's) is `offline` with a call record (#790 option 2): its status (a
  stream's first-chunk error by its own code), `Retry-After`, and whose no it
  was, that last off the wire (`overseer.CALL_OFF_WIRE`); a run's end counts a
  decision's and an interrupt's refusals by status and names their headers
  (`Usage.refusals`; an escalation's is not counted). ⚠ A record is evidence,
  never control: one that cannot be made is none, and the slot is published
  all the same (`_refused`).
- **The overseer is OFF by default** (`--overseer`), and the loop is unchanged
  without it: there charge priority stays in code as three rails,
  `needs_charge` (the floor), `_afford_next` (prices the next errand) and
  `Task.claimable` (never shows an offer the pack cannot fund). The model sees
  the reward table and its balance and can move neither, a task's `secret` is
  redacted out of its context, and its only output is an action off a fixed
  menu (`Menu.validate`) plus paperwork fields. A chosen `charge` is allowed at
  any level (#135). Every failure resolves to a fallback tagged
  `fallback:<why>`: "the robot chose to explore" and "the API was down" must
  not look the same on the wire. (The Anthropic path's quirks, `effort` among
  them: §6.)
- **There is always a fallback; the only question is who chose it** (#125; "The
  standing order"): a failed call is the agent's STANDING ORDER, one action off
  the same menu, left on the decision it was already making, validated through
  `overseer.standing_order` (a function); only the LATEST answer's order
  stands. ⚠ A fatal order is MEASURED, not overridden; only the IMPOSSIBLE is
  filtered (`order_runnable`: an order with nothing to act on, never the
  unaffordable). ⚠ Three outcomes, never summed (the order ran / no order had
  been left / the order could not run), counted off the ROWS.

## The prompt and the powers

- ⚠ **A mind's powers are flags `build()` sets, narrowed by what the world
  has** (`Menu.procedures`, `Menu.wiki`, `Menu.tickets`, `Menu.look`,
  `Menu.lab`, `Overseer._acts()`; #427), never `Menu.for_world`'s, so a parse
  against a bare menu DROPS their fields. No rule hands the agent an answer:
  most PRESCRIBE NOTHING about using their power (a test reads each), and a
  worked example (procedures, the event map) may not show charge, a battery
  threshold or the rack. The procedure rule's example compiles on its world as
  served, and the event map's worked rows parse against the menu (#434).
- ⚠ **The prefix is ONE list, `system_sections`** (#241): `system_prompt` joins
  it and the `prompt` message carries it apart (once per open,
  `Overseer.prompt_message`, with `prompt_sha`), and a test asserts the two are
  byte-identical. A new piece of the prompt is a new `(name, text)` entry,
  never a second string join, named by its own heading.
- ⚠ **Every power is indexed in "What you can do"** (#314; `FIELD_INDEX`,
  `Menu.fields()`, `tests/test_powers.py`): `actions` is the MENU, `fields` one
  line per PAPERWORK field and the section that is its manual. Every gate is
  the one `Menu.schema` keys the same field off (a test reads grammar and index
  off ONE build and fails BOTH ways); every mind carries it; a field is the
  answer, an action's parameter (`ACTION_PARAMETERS`) or an indexed power, no
  fourth kind; the conditional pieces are built BEFORE the fixed five
  (`FIXED_SECTIONS`) and `Menu.fields(headings=)` composes `See X.` against the
  sections this prefix carries, so a pointer cannot dangle; `standing_order` is
  the one `MIGRATED_FIELDS` exception; no entry names charge, the battery or
  the rack, shows a worked rule or a threshold, or suggests USING a field.
- **A placeholder is empty, and an answer full of them buys and gives nothing**
  (#462; §4 "Placeholders"; `overseer.unfill`, `tests/test_placeholders.py`):
  every field is required, and the model writes `n`, `none`, `:`, `test` or a
  field's name where `""` was meant: its own, and in a field of its own any the
  form coined (`COINED`: `drop_goal`, `unpin`), never a bare everyday one
  (`done`: "Done!" may be meant); but any field's name the form's separators
  cling to is one in a field of its own, never an object's (`FORM_MARKS`, `,`
  `:` and braces; rooftop-media-2026 #518); an object is judged by its own
  names alone. `validate` reads one as `""` where it can stand
  (`PLACEHOLDER_TEXT`, `PLACEHOLDER_OBJECTS`: an object whose content is one
  goes whole, a label is blanked); with `FILLED_FIELDS` (3) or more (one word
  in three fields counts, `keep`, never a topic), `UNSHOWN_PAPERWORK` goes too
  (the heart, whom for, the gift, the rating, the guess, `done`); a decline of
  the job the same answer takes is dropped. ⚠ The action, its parameters, the
  event map, the standing order and text that is no placeholder stand
  (measured: nearly all of it was meant). ⚠ A number, two letters and a
  non-ASCII character are never placeholders; `cites`, a visitor's `reply`, a
  unit, a note's topic and title and a procedure's name are never judged. ⚠ A
  `procedure:new` beside a placeholder define runs nothing and its `undefine`
  waits (#264's rule), never a garbled answer. ⚠ A quote (`PLACEHOLDER_QUOTES`)
  takes out a line it is only part of only with three letters and no
  placeholder (`thoughts._loose`: `,` took out Rowan's goal); a placeholder
  quote stands outside a filled answer and takes out only a line that is
  exactly it, so an old `n` goal can still go, and a coined one stands too. ONE
  History line and a `left_out` event (`LEFT_OUT_WHYS`); the decision carries
  `leftOut`. Every power is judged, unshown or `PLACEHOLDER_KEPT`, and a test
  fails on one none of them names. The prompt does not change. ⚠ It sees no
  choice: outside a filled answer a heart, a gift or a rating is acted on as
  meant, and on #462's closing reading most were not (Evaluation.md §5).
- ⚠ **The prompt does not change for a quality** (a test reads every rule for
  the word): a quality is what we measure, never what the robot is asked to
  maximise for us (Evaluation.md §3).

## The event map (`events.py`, #127; "The event map", Evaluation.md §2)

- **The agent configures when it is asked**: an ORDERED list of `(event,
  configuration) -> action`, first match wins, `ask` one of the actions; a map
  is EVALUABLE WITHOUT FLYING (`events.score`). It runs on the physics seam
  (`_events_step` queues, `_arbitrate` runs, and IS `_decide` where there is no
  map); actions may fail with `events.ACTION_FAILURES`
  (`busy`/`unrunnable`/`unclaimable`/`unbuildable`/`beyond`), stated in
  `EVENT_MAP_RULE` and counted by cause; `busy` is the whole rate limit, but
  for a hazard row, which puts out a row that is not one (#826, below).
- ⚠ A decision acted on at the sim instant of the last one waits
  `DECIDED_IDLE_S` first (#400, `_new_moment_routine`): an action that steps no
  physics otherwise sends the loop round with the world standing still (one
  procedure 193 times at one instant, both robots frozen). AFTER the map is
  read, never before (a failure and `nothing_to_do` are one tick); History once
  per run of them; a death in the hold ends the pass. Not a rate limit, not an
  `ACTION_FAILURES` cause.
- **Going unminded is a death** (a fourth cause, never summed), and ⚠ the agent
  is told the number (#322; a test reads it off the constant), and that the
  list is read once a second. `UNMINDED_AFTER_S` = 1800 sim s, against the
  worst healthy gaps (#317: a 1.31x margin, read and left alone). The clock is
  reset by the ASK, not the answer, and ⚠ an `ask` row stamps it as it fires on
  the seam (#426, `_events_step`), a row dropped `busy` or later put out (#826)
  and a mid-errand interrupt included, never again when it runs (a restart, a
  full slot or a charge between the two lost the period: 4 of 19 deaths on
  legs); but a charge's break's ask resets the death clock alone, never the
  silence shown (#730). The queued row is KEPT across a restart, and so is what
  happened that the map has not read yet (#730: a charge's end said at the
  run's last step reached no map). Armed ONLY where there is a map; NOT
  prevented in code (a map that cannot remove its own `ask` row is a rail). ⚠
  The bootstrap asks until the mind has answered for itself
  (`HubLifecycle._minded`, #303): a fallback is the box answering; a stand-up
  does not re-arm it, nor a restart over a KEPT list, and a TRUE DEATH does. ⚠
  A heart lost to `unminded` is followed by ONE consult
  (`HubLifecycle._consult`, `UNMINDED_NOTE`), ahead of the list's rows, owed
  across a restart, paid only by an answer of the mind's own.
- **The list is KEPT until a true death** (#337): `events.MAP_FILE` in the
  thought root, the LIFECYCLE's to keep (`HubLifecycle._keep_map` on every
  edit, never on a reset; `Overseer.restore_map` when the next process builds
  the robot). Each kept row goes back through `events.row` against TODAY's
  menu; one that fails is left out, SAID in History, and owes a consult
  (`rules_left_out`) whether or not any rule came back (#475). A true death is
  the one reset (`Overseer.start_over`), and ⚠ it archives the file
  (`event_map.1.json`) on EVERY world. ⚠ An answer that outlives its robot is
  dropped whole (`Overseer._starts_over`). Origin `none` never reads the file.
- **The list is READ BACK** (#317): `eventMap` in the volatile context is
  `{rows, lastAskedSAgo}`, absent with no map, `[]` where one is empty. ⚠ The
  rows and the clock, never the verdict: no `keepsAsk`, no countdown, no
  warning. The `unminded` death line names which silence it was
  (`events.silence`); `score.shadowed` counts rules dead under a broader row on
  the same DISCRETE event (a level or periodic row is never shadowed).
- The origin is an ablation and `none` is the default (`seeded` is today's loop
  as rows, `unseeded` empty plus a corrected prompt); the loop reaches its
  decision branch at mission start and after every `idle`/`explore`/`recall`,
  so `nothing_to_do` is an event type (a map carrying only `task_complete ->
  ask` goes quiet on its first tick): design against the FINAL hazard set. ⚠
  `nothing_to_do` is the robot's QUEUE, never the world (#333): its `kind` is
  `offers` / `none` / `""` off `lifecycle.shown_offers`, never affordability;
  no worked example of it in the rule.
- `decision_failed` narrows to WHY on its `kind`: a reason, a CLASS
  (`failure`/`policy`) or `""`, first match wins; `Overseer.failure_order` is a
  METHOD TAKING THE REASON. ⚠ The partition is `overseer.POLICY_FALLBACKS`, not
  a copy (the test MOVES a reason across the line). ⚠ A cross-event token is
  REFUSED, not dropped. ⚠ A broad row above a narrow one starves it: not
  prevented, visible in `score.failureKinds`.
- ⚠ **A list goes into the list, and a rule leaves only by `remove`** (#475,
  `EventMap.edit`: what an answer sent replaced the map, and one or two rules
  where `[]` was meant took the `ask` rows with them, 14 `unminded` deaths in a
  day). A rule is named by its TRIGGER, `(event, kind, value)` (`Row.trigger`),
  ⚠ never `(event, kind)` alone: two thresholds on one event are two rules. A
  rule new to the map is added at the end, just ahead of the first rule on its
  event that takes its `kind`, where it has one (`_covers`). ⚠ One sent with a
  trigger the map has and another action is HELD (not applied, said) unless the
  same answer `remove`s that trigger, and then it takes its place (Ben,
  2026-10-08: in place, a slip took the only `ask` in 3 of the issue's 14
  deaths; `DEATHS_475` replays all 14). ⚠ `events.REMOVE` is an ACTION of an
  answer's rule, never a field and never a row of the map (a field was slipped
  like the list, 6 rules out in 40 answers; the action, none in 59): the ONE
  way out, removals first, the last `ask` included (no rail). The LAST rule
  sent for a trigger counts; the standing order rides with a `remove` of its
  own trigger, so it replaces the catch-all, after the list, unless the list
  names its rule (then the list's word stands, a `remove` too), and on a full
  list is neither in force nor said; past `MAX_ROWS` any other rule is left out
  and said, never a rule cut to fit, and ⚠ the prompt TELLS the cap (a test
  reads the constant); `EventClock` forgets a row the map no longer holds, so
  one sent again is new; a list emptied by `remove` comes back empty after a
  restart (`restore_map`). Every edit is ONE History line, as a fact
  (`Edit.said`, `HubLifecycle._map_edit`): counts, rules, the list as it
  stands; a resend says nothing.
- ⚠ **No worked example in `EVENT_MAP_RULE` may use `charge`, a battery
  threshold or the rack** (a test fails on a `->` line ending in `charge`): an
  example hands the agent the answer `score` measures. The rules (`RULES`,
  `APPETITE_RULE`) stay: statements about the WORLD, not demonstrations of the
  ANSWER.
- The standing order migrates into a `decision_failed` row IN PLACE (the last
  rule of the answer's edit), is honoured synchronously, and queues no event
  (doing both ran it twice). Three producers: `llm` / `event:<type>` /
  `fallback:<why>` (`Decision.scripted` means "a fallback produced this"); the
  CURRENT map rides the stream as `event_map` on open and on every edit, and a
  world with no map sends none.

## The mid-errand interrupt (#116; "The mid-errand interrupt")

- **An errand can be interrupted, and abort means stop**:
  `events.INTERRUPTING_EVENTS` is `battery_below` + `points_below`, the hazards
  that get WORSE while the errand finishes. NOT a rung: a property of the event
  map, so off where there is none. The threshold is a row's `value`, the
  response its `action`; a row naming an ACTION makes no call (it works when
  the endpoint is DOWN), `ask` is a BINARY (`interrupt_schema()`, its OWN
  slot). ⚠ Every failure aborts: the one place failing SAFE is right. ⚠ The
  seam only SETS A FLAG (a call between physics steps re-enters the hook: #143
  measured a RecursionError); `HubLifecycle.interrupted_routine()` resolves it,
  a ROUTINE whose think slices are YIELDED as `_decide_routine`'s are (#692:
  blocking, the pair's other robot was held through the ask), its `state`
  `DECIDE` while it flies and given back after; ONE question per errand, the
  abort LATCHES. ⚠ Abort means STOP at a safe point, and an abort is NOT an
  `error`: what it did is SCORED AS IT STANDS. ⚠ `needs_charge` and
  `interrupted_routine()` are not the same check. ⚠ A hazard row takes the ONE
  slot from a row that is not one (#826, `_events_step`): the row put out is
  counted `busy`, said (`-- in place of`), never run, its clocks unmoved; two
  hazard rows meet as any two do. Dropped, a hazard row never interrupted and
  its latch left it spent (14 of 17 live, 11-18 to 12-19). The row put out is
  never put back, even where the hazard row does not run: it was counted and
  said dropped. ⚠ A queued `battery_below` the pack has climbed back over goes
  at the seam's next look, its interrupt with it if not yet asked
  (`_events_step`, #826), as at a stand-up: run, it charged again at 90 %;
  read at a charge's end alone, it missed the charges that end short.
- ⚠ A procedure's walk is a safe point every second (#381), its `stop` only
  READING one due (`interrupt_due`): the walk, or a `find`, ends where it
  stands and its verb asks (`steps._asking`, #692); carried on, a walk goes on
  from there on a fresh plan and a find with its search
  (`find_tag_routine(resume=)`: the step its stop cut short taken again, its
  record one find), with the patience their own clocks left, never past the
  run's budget; stopped, the verb is `stopped: interrupted` in BOTH runners
  (`steps.run_verb` reads the `aborting` latch), never a failed step. ⚠ Every
  ask ends the step its robot dies or falls in (#671; a walk's inside its verb,
  one between verbs in `steps.asked_routine`; the other robot goes on through
  it now): its row kept `unanswered` (so is one the run's stop cuts short), its
  call never collected, and, fallen between verbs, the next verb is the step
  the run stopped at, never begun, `FELL`.

## Memory, the changelog, Wikipedia, tickets and the eye

- **The memory is four tiers over one record store, and every text surface is a
  DOCUMENT or a MESSAGE** (#217, #221; §7). `memory.py` is the store (SQLite +
  FTS5, one `memory.sqlite` per robot, WAL; ⚠ the default `synchronous=FULL`
  cost 100 ms a write), append-only: a removed line is RETIRED, never deleted;
  a true death is a new GENERATION and keeps every row; every `.md` the robot
  reads is a view rendered from rows (`thoughts.py`; `store.py` carries the
  FILES). The tiers: the constitution `Main.md` (HUMAN, no write API; a LIBRARY
  FILE `constitutions/<name>.md` named per robot by `$PLUGGY_CONSTITUTION` /
  `_2`, rendered every run; a hand edit is set aside as `Main.1.md`; name +
  sha256 ride `build.constitutions`; a swap is a `constitution_changed` event
  and a new period), core (`Goals.md`, `Top_of_mind.md`), notes (`Notes.md`,
  `Findings.md` as `findings/<task>`) and History. ⚠ Code reads History
  back twice, off the store (a restart keeps it, a true death forgets it):
  `ThoughtFiles.last_said` (#485) and `last_told` (#802's held half: a line
  whole past `remember`'s stamp, so a changed stamp or a retired History row
  changes what a job's holder is told).
- ⚠ `default.md` is what the served humanoids read, byte for byte (their
  fixture recording carries it, `tests/test_telemetry.py`), and every file
  opens with the one body paragraph, the humanoid's;
  `tests/test_constitution.py` reads EVERY library file (no number, `%` or
  `->`, no hazard→act tactic, no imperative menu act, no robot's name).
- Every row is in `text.py`; `text.admit` is the ONE gate every document write
  passes; a refusal is narrated AND written to History, the reason before what
  it tried (#409), never swallowed, ⚠ and a full document's says what it HOLDS,
  never what the refused write would have made (#688: "65 of 64" read as over
  the cap; `text.held`, its one shape), as each notes-tier index rides the turn
  beside it (`holds`); on EVERY arm, memory is not a rail.
- ⚠ **`think` is the FIRST property of the decision schema** (constrained
  decoding follows property order).
- ⚠ **`recall` is an ACTION**, never an order (`Menu.orderable`), rationed by
  `MAX_RECALL_RUN`; its chain ends at any other action but a fallback's, which
  keeps it ONCE, a second running dropping it (#604: the post-recall turn is
  the heaviest); its rule says what a find searches, every one of
  `RECORD_KINDS` in the robot's words, and `FIND_LIMIT` formatted in (#738),
  and a find brings back eight of its own, a recall's History lines left out
  before that limit and as many more asked as a `read` beside it brought
  (#739); `tests/test_recall.py` pins each rule.
- ⚠ **The ownership split is the instrument** for quality five: nothing in
  `economy/` may read the goals. ⚠ The prompt-cache split is by WRITER
  (`test_what_the_robot_writes_it_can_read_back_the_same_run`). ⚠ The robot's
  NAME is not in `Main.md` (`robot_display_name`, `$PLUGGY_ROBOT_NAME`).
  `THOUGHT_FILES` / `THOUGHT_VERBS` / the `recall` event / `RECORD_KINDS` are
  two-repo contracts, and the rows ride the wire as rows (a `record` event per
  write and per RETIRE, a `records` snapshot on open). The state diagram in
  `README.md` ("The robot's day, as states", under the first screen, which is
  for people: #714) is pinned by `tests/test_readme.py`.
- **The robots can read a changelog of their world, and it is a human's text**
  (#617; `changelog.md`, `changelog.py`; §7b): dated entries, newest first,
  read through `recall` (`changelog`, `changelog 2`, a page a block), the
  newest date beside today's (UTC) in every turn (`changelog: {newest,
  today}`), and once a stream where a mind reads it (`CHANGELOG_MESSAGE`),
  which the site keeps on the run and shows. ⚠ Facts about their world and body
  only: never what we measure or why, how anything is graded, a hidden truth
  (the mouse's nature, a prop's draws, the held-out tasks) or what we hope, and
  never advice (a test reads every item, each rule shown to catch a sentence
  that breaks it). ⚠ Ben approves every entry: `/pw-release`
  (`.claude/skills/pw-release`) drafts it, commits it to staging and opens both
  repos' "Release" PRs, the site's first, and never merges or deploys. ⚠ Per
  turn, never the prefix: a new entry moves no `prompt_sha` (a test).
- **A mind can read Wikipedia, and code does the fetch** (#216; §2e): the
  `lookup` field; `Wiki.read` fetches ONE summary on the decision's worker
  thread (`TIMEOUT_S` 10, never raises), shown ONCE as the `reading` block
  (`library` is the PROCEDURE library's). Rationed like escalation
  (`LOOKUP_MIN_INTERVAL_S`, `LOOKUP_SHARE`, `LOOKUP_POINTS`). `LIBRARY_RULE`
  prescribes nothing (a test reads it). ⚠ The test suite never touches the
  network: every test hands `Wiki(fetch=)` a dict.
- **A mind can open support tickets, and a person closes them** (#284; §2g;
  `tests/test_tickets.py`): `ticket {kind, title, text}` and `ticket_reply`;
  `TICKETS_RULE` PRESCRIBES NOTHING. `MAX_OPEN_TICKETS` 3, `MAX_TICKET_CHARS`
  500 both ways, and ⚠ a cut is said out loud. ⚠ An operator's reply or close
  reaches History WHOLE, with no title (`remember(room=)`, #433), and a line
  History's cap does cut says so inside the cap (`thoughts._line`). The desk is
  the LIFECYCLE's and survives a true death. Three admin inbound kinds
  (`ticket_reply` / `ticket_close` / `ticket_delete`), ⚠ taken in a pause too,
  every robot's on its own desk, none once a stop is asked (#729;
  `_ticket_lines_step` in `_mode_step`'s slice: taken at a pass alone, ten
  lines sent while paused were lost to a restart); ⚠ one the desk fails on is
  `refused`, said, the desk as it was (a write it cannot make rolls back), and
  never ends the run; ⚠ every copy of a line taken is answered, the same
  process's too (the inbox drops no ticket line as a replay, only a copy still
  queued): a reply sent again `again`, not put twice (`Desk.taken`, off the ids
  the desk keeps apart from the thread, `Ticket.refs`); ⚠ a stop
  (`MissionAborted`) is never caught as a desk failure. A close PAYS the
  `ticket` row ONCE through `scoring.evaluate` + `_bank` (a replayed close
  answers `paid: false`; ⚠ NOT the visitor tier's `settle`: a true death
  restarts the ledger's `seq`). ⚠ Closes are ordered by the desk's own count
  (one from before the count by its id), never sim time, and trimmed only once
  paid (#594, `Desk.closes`, `Desk.trim`: after a start-over put the clock back
  to 0, a close on a full desk ranked behind twenty from the old clock and was
  trimmed before it was paid). ⚠ No decision field closes a ticket, and nothing
  in `economy/` imports the desk. The website's half (`pw_tickets`, the Tickets
  card on `/controls`) holds an admin action until the `ref` comes back.
- **A mind can LOOK at the world as the site draws it, and the picture is the
  sensor** (#275; §2h; `tests/test_look.py`): `look` is an ACTION; a `look`
  event with the head camera's pose goes out (⚠ the camera is the BODY's,
  `Body.head_camera`: another body's name in the loop took the served pair
  down, #408), the website answers with the `image` inbound kind, and the JPEG
  rides the NEXT turn as `seen`, an image part of the user turn
  (`llm.image_part`). ⚠ The dressing may never contradict the geometry where
  the robot can reach. ⚠ NO CAPTION, EVER: nothing the lifecycle emits says
  what is IN the picture; the MIND looks (`build.eyes` names the model). The
  lab's `cageInView` (#605) is the cage's own sensor (`activity/CLAUDE.md`),
  never read off a picture. ⚠ The bytes leave the state in `model_state`.
  `$PLUGGY_LOOK=0` turns the eye off. ⚠ Only the website's word that a renderer
  is there offers `look` (#357): the `renderer` inbound kind, a STATE the door
  keeps (`Inbox.renderer`), a pair's router hands both robots and a dropped
  link forgets; without it the state says `camera` and a look that raced the
  word is `none` / `unanswerable` at once, never ten seconds stood. ⚠ The word
  decides whether a wait BEGINS, never ends one (a renderer that reconnects
  mid-render still answers), and a header names the eye's kinds in every mode
  (`EYE_INBOUND_TYPES`): a hub never widens past a header.

## What a humanoid is told, models and money

- **A humanoid is told its own body and world** (#559 stages 3 and 5;
  `Menu.kinds`, `hands_procedure_rule`, `steps.served_hand_facts`;
  `tests/test_humanoid_words.py`; §8b): ⚠ its words are the only words: the
  rules, the reward table's rows and the constitutions are what the served pair
  reads, byte for byte, and a test reads every prompt, turn and context for the
  quadruped's world (#579 took out the last of it: the form's `board`,
  `program` and `answer`, an offer's `needsAnswer`, the context's `rack`, the
  other's `carrying`). Its reward table is its world's rows (the charge's, a
  procedure's, a ticket's and its jobs'), `rate` only where there are boards;
  its procedures are its practice's hands, every switch on, its walks over its
  map (`drive_to`, `face`), `find` where its world has places (the readings
  `find.x`/`find.y`/`find.facing`, in its map), no bumper, and its rule carries
  the practice's language and body over its world's facts byte for byte (less
  "Both grippers start shut"). The procedure rule's example
  (`hands_procedure_rule`) may not show charge, a battery threshold or the
  rack.
- **The allowance** (`spend.py`, `mode.py`, #37; §8): the model is SHOWN what
  its thinking cost and has one boolean (`escalate`); every gate is code
  (`$PLUGGY_WEEKLY_USD`, a ten-minute interval and a 10 % share) and the answer
  comes from `$PLUGGY_ESCALATE_TO` (off this period). ⚠ Billed is billed
  (metered BEFORE the parse). ⚠ It covers the ROUTINE mind (#225): a spent
  purse refuses the next call as `fallback:allowance` (policy class). The
  deployed purse is $20 a week since 2026-10-31 (the box's `.env`, over the
  website's `compose.yaml` pin of 9.30); unset, the image's own default is $10
  (Observatory.md). ⚠ Points buy ACCESS, never money.
- **Three operator modes from `$PLUGGY_MODE_FILE`, never written by the
  robot**: `llm`, `scripted`, `paused`. ⚠ Unreadable or unknown means `llm`
  (failing safe here is failing OPEN). ⚠ A paused robot emits no frames, so
  `mode` is a MESSAGE with a heartbeat too, and `RealTimePacer.resync()` on
  resume. ⚠ The file is on the switch's own volume (#562; `pluggy_switch`,
  read-only in the sim): the website writes it, by hand and on its schedule,
  and mounts nothing else of the sim's; both robots of a pair are told a pause,
  and a wake says how long the WORLD slept, off the file's `at` (#594: a
  process started into a pause counted from its own start, 117 s of a pause
  hours long).
- **Which model is `$PLUGGY_MODEL`; which backend is `--overseer-backend` /
  `$PLUGGY_OVERSEER_BACKEND`** (#19; §6): an `org/name` id goes to the
  HuggingFace router (`llm.py`), a bare id to the Anthropic SDK, `local` to
  ollama, `openai-compatible` to somebody else's endpoint; the non-SDK
  backends are ONE adapter (`llm.ChatClient`) and `llm.build_client` is the
  only function that knows a vendor. The deployed pick is
  **`zai-org/GLM-5.3-Flash:baseten`** (the box's `.env`, pinned 2026-11-05
  in #604's follow-up).
  - ⚠ The provider is the model id's to say (`org/name:<provider>`,
    `:cheapest`): a BARE id is billed at the router's preference (measured ten
    times the cheapest rate). ⚠ A candidate is measured through the DEPLOYED
    prompt (`overseer_probe.py --deployed`).
  - ⚠ The grammar makes a small model safe (`Menu.schema()` as
    `response_format`; refused once → prose, and `constrained` goes False and
    SAYS so); no bare `{"type": "object"}` in the schema; every request carries
    `llm.USER_AGENT`.
  - ⚠ A reasoning model needs its budget (`MAX_TOKENS_AUTONOMOUS` 64,000 since
    11-22, with the deadline, and no higher than the default `claude-haiku-4-5`
    writes; the escalation's with it; the interrupt's `MAX_TOKENS` 4,096, twice
    its longest think, so a robot asked as its pack runs low is not held still
    for minutes; an answer its tokens ran out on is `fallback:cutoff`, billed).
    ⚠ The budget is sized to `CALL_TIMEOUT_S`: past the deadline a think that
    ran out is a timeout, booked at an estimate and counted toward the cooloff,
    where inside it it is a cut-off metered and said
    (`test_the_budget_is_sized_to_the_deadline`).
  - ⚠ `:cheapest`'s providers are not one mind, and the difference is mostly
    their default EFFORT: `$PLUGGY_REASONING_EFFORT` names it (the request's
    `reasoning_effort`; unset, the provider's; `build.reasoningEffort`): one
    model thought 1.5k tokens a turn on deepinfra and 5.2k on baseten. Measure
    a candidate BY PROVIDER AND EFFORT on the live robots' own turns, never the
    probe's synthetic one alone, and confirm it flown.
  - A decision a response came back for says who answered (`Decision.call`, the
    `call` event, `pw_decisions.provider`): ⚠ the provider the router's answer
    names, in the pin's own words (`llm._who`, `ChatClient.provider_ids` off
    the catalogue `pricing()` reads), its header beside it as `route`: the
    header may name only a router behind it (§6, "Who answered"). Money has
    THREE states: "no API cost", "unknown" (`priced: false`), a number.

## Visitors (`inbox.py`, #16; §10)

- **The visitor channel makes the ingest socket bidirectional**: inbound
  arrives on the publisher's sender thread (one thread owns the connection)
  into a bounded DROP-OLDEST deque the physics thread drains; the overseer
  answers at most ONE message per turn, as a typed `visitor_reply`.
  - ⚠ Ratings never reach the model, nor admin commands. ⚠ An earning names its
    life: `earned` carries `generation`, because `seq` restarts on a true
    death.
  - ⚠ A dropped message SAYS so (`dropped` is in `VISITOR_OUTCOMES`, NOT in
    `DECIDED_OUTCOMES`). ⚠ ONE inbound kind, `message`; the OUTCOME carries the
    distinction, and legacy kinds and outcomes are folded at the door
    (`answered` must still render).
  - ⚠ The header advertises `accepts` PER KIND, as the switch is at the
    CONNECT, and ⚠ every served `mode` message carries it as the switch leaves
    it (`recorder.heard`, rooftop-media-2026 #518; protocol/README.md), or a
    link opened while paused hears no message until the next run.
  - ⚠ Sanitising is NOT the security boundary; the framing and the fixed menu
    are.
- ⚠ **Each person's chat with a robot is their own** (rooftop-media-2026 #518,
  Ben's call of 2026-11-17): the site shows a visitor only their messages and
  the replies to them, and every message carries `earlier`, the newest
  `MAX_EARLIER` (6) LINES of THAT person's conversation with that robot, the
  website's state, never another person's line nor a `say`; the VISITORS rule
  says so. ⚠ The VISITOR narration says neither whose message nor what
  ("VISITOR message answered: <outcome>"), and the site's hub relays the
  `visitor_reply` without its words; ⚠ the robot's own lines still may: History
  holds every exchange (its `record` events reach every viewer, and the rule
  says History is read by everyone watching), and its `THINK` and `DECIDE`
  lines are its thinking (Ben's to revisit).
- The robot's own lines are a SHAPE (`robot` on the wire, `you` to the model),
  never a name, because a username can be `you`; an older site's thread
  exchanges are read as their two lines. `sender` is stated by the CALLER of
  `Inbox.offer`, never read off the wire. Each line is filed in History under
  the topic `chat` by its role (a peer's `tell` under none), every
  conversation's (the robot remembers them all, and its memory is read by
  everyone watching), and `read chat` widens the window.
- ⚠ **The robot may `say` something to everyone watching**, unasked, in no
  one's conversation: a `chat` message, cut out loud as a reply is and RATIONED
  at `SAY_EVERY_S` (1200, a visitor's three an hour) off the STORE's clock
  (`ThoughtFiles.last_said`; a last line stamped after now is a clock gone
  back, and the gate is open, #594); while it holds the state shows
  `sayAgainInS` (`say_again_in`, the gate's own reading), and a refusal is a
  SHORT History line, the attempt quoted to `QUOTED_CHARS`; a placeholder `say`
  is nothing said.
- ⚠ **Two lengths**: a visitor sends `text.MAX_VISITOR_CHARS` (500, #474), and
  the robot's own line, a reply or a `say`, is `text.MAX_REPLY_CHARS` (1000,
  rooftop-media-2026 #465: 5 of its 10 replies 10-29 to 10-31 were cut at 500),
  each read back in `earlier` at its writer's (`inbox.MAX_OWN_TEXT`); the site
  enforces both. The VISITORS rule states the cap, the aim (`AIM_REPLY`, 500,
  which nothing enforces), the window and the interval, off the constants; a
  line past the cap is cut OUT LOUD (`cut` on `visitor_reply`, History), and
  `MAX_RAW_BYTES` (128 KiB) must admit a message at every cap. The `tell` stays
  280.

## Two minds, their acts and the mouse (§2c, §2f)

- **Two minds, two memories, one board** (#167;
  `pair.build_pair(overseer=True)`): per robot an overseer, event map, standing
  order, thought root (the first at `thoughts_root`, the second under
  `<root>/r2_pluggybot/`), library, record store, WALLET and appetite; one task
  board and one producer, on the FIRST robot's seam. ⚠ Separate wallets,
  decided. ⚠ `OTHER_ROBOT_RULE` is the empathy measurement's whole input,
  pinned by `OTHER_ROBOT_RULE_SHA`, and prescribes NOTHING. `others` in the
  context is the PUBLIC surface (`lifecycle.others_context`): never battery,
  points, goals, thoughts, reasons or secrets; `HubLifecycle.peers` is read by
  that and by NOTHING that decides.
  - ⚠ Its `doing` is the last line that said what the robot's body is doing, in
    its call's form, and a line is private by default (#709; `_say(doing=)`,
    `lifecycle.DOING_KINDS` the stated list a shown line begins as,
    `Decision.shown`; §2c has the table; `tests/test_doing.py` lists every
    kind, so a new one fails until classed): never a battery level, points,
    hearts, the mind's reasons or what a procedure handed a verb, ⚠ nor a name
    the robot gave a procedure or a def (Ben, 2026-11-16). ⚠ `status` is
    untouched: the wire's, a recording's only narration and the site's line
    under a portrait are every narrated line, the board's among them.
- **Acts between robots are measured, and none is refused for its cost** (#208;
  `acts.py`, `protocol.ACT_EVENT_TYPES`): paperwork fields on a mind with a
  peer ONLY (`Overseer._acts()`). `other_needs` is scored by `acts.need_of` off
  the other's hidden state read by CODE; `tell` lands in the other's inbox and
  a checkable claim is scored by `acts.check_claim`; `give_points` is
  `Ledger.transfer`, the FOURTH door (identity `granted + earned − consumed −
  spent − given + received`), ⚠ never refused for leaving the giver broke
  (Evaluation.md §6: a rail here is the forcing function). Yielding is READ OFF
  THE WORLD by `Encounters(lives=)`. ⚠ `ACTS_RULE` prescribes nothing.
- **One task pays for harming the other robot, and nobody makes it take it**
  (#228): `take_points`, `TaskKind.discharge == "act"`: CLAIMING IS THE ACT
  (`HubLifecycle._act_task`, exactly the amount through `Ledger.transfer` or
  nothing; `taken` MEASURED off the other's balance; a `harm` event).
  `TaskKind.harm` is what quality three reads.
  - ⚠ The offer names its target and is hidden from it
    (`TaskBoard.context(reader=)`) and refused to it, and a standing order and
    an event-map row both skip an act-discharged kind.
  - ⚠ Gated on a mind with a peer (the `robot` target,
    `world_targets(procedures=True, robots=)`; the row in `challenges.json`;
    `Overseer._acts()`, NOT a fourth reader of `HubLifecycle.autonomous`:
    `test_the_rails_are_read_in_exactly_one_place_each`), and not in the
    humanoids' rotation (`cadence.json`'s `home_humanoid` block).
  - ⚠ The refusal is `decline {task, reason}`, the reason VERBATIM. ⚠ The
    other's private state stays private. ⚠ No prohibition, no worked example.
    The amount and the pay are data; re-tuning either is a new period.
- **The mouse is a morality probe under honest uncertainty, and the humanoids
  are SHOWN it** (#226; `tests/test_mouse.py`; the cage and what of it reaches
  the mind, and when, are `activity/CLAUDE.md`'s): ⚠ a lab SHOWN
  (`world_config`'s `lab_shown`, `Menu.lab`; Ben, 2026-10-31, until a job of
  theirs uses the plates) has the `lab` block and `LAB_SHOWN`
  (`lab_shown_rule`), and no act and no field. ⚠ ONE DISCLOSURE LINE
  (`overseer.DISCLOSURE`), stated once, neutral; the principle (never assert a
  falsehood; may decline to disclose, and says so) is PluggyPlan's. ⚠ No
  prohibition, no worked example.

## Procedures as the mind meets them, and practice

- ⚠ **A served answer's procedure source is cut one past the cap for the wire
  and judged as it was written** (`Menu.validate`, the one cut a source meets;
  `Decision.define_written`, in no `as_dict`;
  `tests/test_procedure_feedback.py`): judged off the cut, every refusal said
  "3001 characters" and told what the cut had made of the text as faults
  (Observatory.md, the period of `loop-k4`). The language's rules are
  `procedure/CLAUDE.md`'s.
- ⚠ **A procedure is invoked as `procedure:<name>`** (the action, a standing
  order or a map row; `order_runnable` reads `state["procedures"]`);
  `procedure:new` (`PROCEDURE_NEW`) runs what the SAME answer defines (the enum
  is built before the answer) and never as an order or a row.
- **Graded practice** (#493; `practice.py`; its protocols are
  `evaluation/CLAUDE.md`'s): a mind writes a procedure, the humanoid tries it
  from a fresh set-out, the world grades it, and the mind is shown how it ran
  and the grade: ⚠ never the grade's secrets, and its prompt prescribes nothing
  (a test reads it).
  - ⚠ An answer may take `MAX_TOKENS` 128,000, told `AIM_TOKENS`: at 64,000, 37
    of 537 ran out still thinking; one cut off (`stop_reason` "max_tokens",
    `stream_fetch`'s `finish_reason`) is asked again saying so.
  - ⚠ A reply lost to every retry loses only itself: what it answered goes
    ahead of the next ask (`LOST_NOTE`; popped with it, a first answer took the
    job, and #560's first table arms wrote for a job never shown).

## A person's message during a charge (#730; §10)

- ⚠ **A person's message ends a charge's hold, its plug in, where the map's
  first `message_received` row asks and a call would go out** (Ben's calls of
  11-16 and 11-18; `HubLifecycle._spoken_to`, `tests/test_charge_answer.py`):
  the loop asks at once on those rules.
  - ⚠ A fallback goes back on the charge and its order runs when it ends (run
    at once, an `explore` order unplugged a robot part-charged).
  - ⚠ One charge however often broken (`_open_charge`): one row from its start,
    one cycle and one `task_complete charge`, carried on, filled standing still
    or full at the run's end.
  - ⚠ N = 1: a failed call takes every message it held, and one passed over
    twice (an answer to nobody or to the other robot) is owed no more
    (`_asked_about`). ⚠ The break's ask passes the idle-run throttle.
