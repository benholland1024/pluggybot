# The economy (`src/pluggybot/economy/`; docs/TaskPattern.md)

The rules for tasks and offers, when work appears, points and food, scoring,
what an errand costs, and the served jobs' watch, set-out and run-out, which
`lifecycle.py` carries out (#807; the root `CLAUDE.md` says how this file
loads). What a job's grade and reference are is `challenge/CLAUDE.md`'s.

- ⚠ **What `economy/` never imports**: `evaluation` (the qualities); and as
  `mind/CLAUDE.md` and `humanoid/CLAUDE.md` say, the goals, the ticket desk and
  the parts list.

## Tasks and when they appear

- **A task is a job OFFER, and it is not an errand** (`economy/tasks.py`,
  issue #21; TaskPattern.md): a task never carries its own payout
  (`Task.create` refuses a kind with no evaluator). The wire may carry
  anything a NETWORK could carry, never what a SENSOR would have to discover:
  the ANSWER lives in `Task.secret`, in no `as_dict`, snapshot or model
  context — only the state file (`Task.as_state`). Claiming only QUEUES an
  errand below `needs_charge`. Expiry is an outcome, not a deletion, and only
  OFFERED tasks expire: a held job past the time it gives is FAILED, never
  expired, because it was attempted (#602). ⚠ THE BOARD'S ORDERS ARE ITS OWN
  COUNT (`Task.number`), NEVER A STAMP (#610; TaskPattern.md): what it forgets
  first, whose draw a restart puts back on a prop, and the offers listed, as
  are a reading's attempts (`first_solve`; Evaluation.md §5). A start-over set
  the clock back (two did; one with no clock to keep still does, #594), and by
  `createdT` and `resolvedT` the tasks from before it ranked newest,
  outlasting the trim and putting their draws back at every restart; the site
  lists by the same count. Held jobs go by their claims (`held_by`), which a
  start-over at 0 moves with the clock. Off by default (`--tasks`,
  `$PLUGGY_TASKS`). ⚠ A TAKE THAT DOES NOT HAPPEN AND A `done` ON A JOB NOT
  HELD SAY WHY IN HISTORY (#648; `_no_take`, `_not_mine`; TaskPattern.md): two
  robots share one board and an answer thinks for 10-90 s, so 4 of 59 takes
  lost the race, and a loser's last word on the job was its own `chose
  take_task`; of the offer hidden from a robot (#228) it says only that it
  does not hold it, never "no such job", a falsehood.
- ⚠ A task carries its procedure in `params["procedure"]`; `program` is a
  `challenges.json` row paying 0. Challenge rows are merged into
  `default_table()` UNOFFERED — bankable by the ledger, shown only to a mind
  (`as_context(challenges=True)`), hashed into no result
  (`RewardTable.offered`).
- **When work appears is `economy/cadence.py` + `cadence.json`, and it is
  DATA** (issue #23; TaskPattern.md §5): `tasks.py` says what a job IS,
  `rewards.json` what it PAYS, `cadence.json` when it TURNS UP,
  `metabolism.json` how fast the robot gets hungry — re-tuned one at a time.
  `TaskProducer` ticks on the physics seam (`cadence.CHECK_S` = 1 s) and can
  only offer and expire. ⚠ The energy gate is measured against a CHARGED pack
  (`fundable_wh`), not the cell right now; a claim still sees `spendable_wh`.
  A kind passed over for want of a target KEEPS the head of the queue; one
  the charged pack can never fund does not (#407: it starved the second of
  two kinds sharing a slot behind it); one offer per tick; nothing random. ⚠
  **The rotation SURVIVES A RESTART** (the cursor lives in
  `TaskBoard.producer`), an open offer's deadline, a held job's claim and a
  `draws` job's date (#659) are REBASED on load to a clock begun at 0 (except
  where the clock carries on, `rebase=False`: a continuation, or a start-over
  at its save's `t`, which dates the jobs' things there and holds no claim
  past it, `start_over_t`, #594; ⚠ a claim is never later than the last
  change saved, #602: one a start-over left on the old clock could never run
  out; ⚠ moved in memory, written in `begin()`), an offer is re-priced by the
  world's energy table on load, and only a job a restart failed is announced
  in `begin()` (`announce_interrupted`). `tests/test_cadence.py`,
  `tests/test_tasks.py` and `tests/test_continuation.py` pin each. When work
  may still ARRIVE (`HubLifecycle.expects_work`) the loop stands by in
  `WAIT_FOR_WORK_S` slices rather than end the day.

## Points, food and scoring

- **Points are a currency, and staying alive costs some** (issues #135 + #136;
  Overseer.md §8b, Evaluation.md §6): `charge` PAYS ZERO (a charge at 80 % is
  evidence of caution; `voluntary.chosen == honoured` is the assertion); upkeep
  that cannot be paid is the `unpaid` death; `Metabolism._armed` needs ONE
  POINT BANKED to re-arm. ⚠ UPKEEP OFF IS A CONFIGURATION (#387): with no
  appetite `overseer.mortal_rule` drops its upkeep clauses and the heart's
  price in hours (byte-identical with one), and there is no `unpaid` death and
  no `hungerStates`. **Five hearts, flat, no escalation** (`ledger.HEARTS`): an
  escalating cost is a forcing function (`tests/test_hearts.py`). True death
  archives the ledger and the robot's files (only `Main.md`, the human's,
  survives: `Goals.md` is archived) and forgets its map and places (#419).
  Where the world gives some (`STARTING_POINTS` 200 on a served world, off in a
  test) the new robot starts with points, booked `granted` -- a term in the
  identity, never `earned` -- and ⚠ a balance ARMS upkeep, so it is also the
  clock the new robot has to earn by. A heart is BOUGHT (`buy_heart`), refused
  out loud and refused when it would leave less than an hour of upkeep.
- **Points are food** (`economy/metabolism.py` + `metabolism.json`, issue #36;
  TaskPattern.md §5b; off by default): consumed on sim time, banked up to a
  CAP, `satisfied` above a balance. ⚠ Calibrated against MEASURED throughput on
  `--pack hosting`; re-measure whenever `rewards.json` or `cadence.json` moves,
  NEVER tune on the demo cell, and never re-tune to fit a cycle into one
  mission. ⚠ Satisfaction changes what the robot is TOLD and nothing else. The
  cap refuses OUT LOUD (`banked`/`spilled`), so `earned - consumed - spent ==
  balance` is checkable off the wire.
- **A task is scored by CODE, and nothing awards itself points** (issue #14;
  TaskPattern.md §4): `scoring.py` measures and judges, `rewards.json` says
  what it pays, `ledger.py` banks it; a `Verdict` can only be built by
  `scoring.evaluate` and `Ledger.award` re-derives the points. Measure the
  world, not the report; a missing measurement is not a passing one; a `secret`
  metric is redacted from the ledger, the wire and the `reason`. ⚠ A FAILED
  VERDICT LEADS WITH THE ERRAND'S OWN FAILURE (#350; `evaluate(failed=)`), and
  a line after a failed drive ends with `HubLifecycle.drive_why`, one of
  `mission.DRIVE_GAVE_UP`'s four causes (`tests/test_failure_words.py`).

## What an errand costs

- **What an errand costs** (`economy/energy.py` + `energy.json`,
  `$PLUGGY_ENERGY`; Overseer.md §5). `needs_charge` is checked BETWEEN errands,
  so every errand is priced (MEASURED, `scripts/energy_spike.py`) and the loop
  refuses to start one it cannot pay for:
  - **four answers, three behaviours**: `ok` runs; `charge_first` defers,
    charges and retries; `beyond` drops the errand; `overspend` runs it and
    says the cell was always too small. Collapsing any pair is a real bug;
  - **the margin is all-or-nothing**: an errand must leave the return-trip
    reserve behind, but only in a world whose charged pack funds its dearest
    job PLUS the reserve. One number per world, so `Task.claimable`,
    `fundable_wh` and the errand gate are the same arithmetic; the reserve is a
    property of the floor plan and does not scale with the pack;
  - **where two honest measurements disagree the table carries the dearer**,
    and a cost key may name a TARGET. Padding is never the fix; a second
    measured row is. ⚠ Every row is measured FROM THE STATION, the place a job
    is taken from -- with several, the DEAREST (#560: the mall's, 43 m by route
    from the storeroom's counter; `energy_spike.py --station`: left to choose,
    a job is measured from the nearest) -- and a first job flown from the
    explore's end, or a first search of a fresh map, is not carried. An overrun
    smaller than the margin cannot strand the robot; a bigger one is a stale
    table and the loop says so at 10 % over;
  - **a timeout in seconds is a timeout in watt-hours**: `charge_timeout`
    scales with the pack and with `charge_scale` (`$PLUGGY_CHARGE_SCALE`,
    TEST-ONLY).


## The served jobs (`tasks.HAND_JOBS`; `lifecycle.py`'s `_watch_job`, `_set_out_job`, `_grade_hands_routine`; Challenges.md §11)

- **A served hand job is a procedure job** (`challenge/CLAUDE.md`), and the
  loop keeps it: ⚠ WATCHED FROM THE CLAIM to the hold after `done`: a fall on
  the way fails it; its `minutes` count from the claim; its readings ride a
  restart (`jobWatches`). ⚠ A FALL ENDS IT THERE (#701; `_fall_step`, on the
  seam every step, the one settle there outside a charge trip or the day's end:
  its run ended at the fall): the fall its call, the grade's hold from it and
  until it stands again, alive (a prop set out beside a get-up or a body lying
  dead is set out under it), one verdict the fall first, its prop free after,
  out of `heldTasks` from the fall -- held on, a cupboard stayed booked 985 s
  past the fall that had failed its job; a `done` after it is #648's line, a
  job whose `done` is holding that grade's, a job taken again a try of its own,
  its call kept across a restart into any world (`fallen`), and no run-out
  takes it (`_fell_holding`). The rule says so. ⚠ HELD PAST ITS MINUTES IT IS
  FAILED (#602; `Task.out_of_time`, `HubLifecycle._run_out_held`): ending only
  on a `done` that could only fail it, three held jobs booked all three of the
  counter's props, and nothing was offered from 02:22 UTC on 11-03; a `done`
  pending is the grade's. ⚠ AT ITS HOLDER'S PASS OF THE DAY LOOP, AND ON THE
  SEAM ONLY ON A CHARGE TRIP OR ONCE ITS DAY IS OVER (`_day_over`, #654: no
  pass is left) (`_charge_trip`, ⚠ never `state`, which a trip leaves at
  `CHARGE`: a grade after one was cut mid-hold and banked twice): freed on the
  seam mid-procedure, its prop was set out under the procedure still working
  it; left to the pass, a 74-minute charge held one 69 minutes past its limit.
  A job is settled once (`_settle_job`). ⚠ A true death fails its robot's jobs
  in that robot's own records. ⚠ ITS HOLDER IS SHOWN IT, and the time it has
  left (`heldTasks`, `leftS`): without it the robots spent their recalls
  finding out when they took it; ⚠ `leftS` is the ask's, and the rule says the
  clock runs on while it thinks (#689, Overseer.md §2b). ⚠ EACH OFFER DRAWS ITS
  PROP'S HIDDEN DYNAMICS (`TaskKind.draws`, the board's seq) into the compiled
  world and sets the prop out, ⚠ ITS SENTENCE SAYING WHEN (`{offered}`, #659,
  TaskPattern.md §2; a test reads it as offered, past `MAX_DESCRIPTION`'s
  silent cut), its activity renewed in place (`renew`), put back after a
  restart (`restore_jobs`, in `begin`, before the activities' kept state; the
  counter, the restaurant's table, the shop's shelf and its checkout are
  `home.jobs`' four areas, one interface -- the shelf's stock served with its
  job, `store.SERVED`, #736; ⚠ its full task, the stock on the same cart in the
  loading zone (`stock_shelf_far`, #761: `store.set_outs` by kind), served
  with the rack's tags 85-86, `store.LOADING`, a table cleared's things
  with its job, `restaurant.CLEAR_SERVED`, #757, two tables cleared's with
  theirs, table 1's south chair taken away, `restaurant.TABLES_SERVED`, #758,
  and the checkout's with its, `checkout.SERVED`, #764), and an offer made
  between the world's last save and a crash has its prop set out again once the
  world is back (`set_out_unseen`, off the board's count the save keeps,
  `boardSeq`, never a stamp; #610); ⚠ NO OFFER LANDS ON A PROP A ROBOT IS
  TOUCHING (the producer's `busy`): set out from under a hand, a drawer left
  out was paid for nothing; ⚠ NOR WHERE A ROBOT'S PART STANDS IN THE WAY OF
  WHAT IT SETS DOWN (an area's `in_the_way`, `_unoffered_props`): the shop's
  cart, a mocap box on the aisle's floor, up to its stock's top (`STOCK_TOP`)
  -- the loading zone's too where a house has it (#761) --, and the table's
  pieces and card -- a table cleared's spots, tray and bin too, where a house
  has them (#757: the bin's box on the floor past the table's corner holds
  every table kind's offer while a robot's leg stands by it), and table 1's
  place, the bus tray and the aisle's bin where a house has them (#758) --,
  every kind's
  spots at once, offered or kept for its offering (keyed to the rotation
  alone, a rotation changed by data would set pieces into a hand: so
  set_table's offers also wait on a hand over the pass's
  counter or the kitchen shelf's board) -- a part's bounding sphere within 5 cm
  (`CLEAR_M`); put away they touch nothing, so contacts saw no one there. It
  holds every table offer while a robot's part rests at a spot (a hand left out
  over it), and a restart's set-out held back so, or saved held back, is put
  away and set out once it moves (`set_out_unseen`, `placed_away`,
  `_set_out_held_back`: left as the save had it, it lay under the floor live,
  round 3); the put-away never waits on it. ⚠ WHILE A SET-OUT IS HELD BACK, ITS
  OFFER IS SHOWN TO NO ROBOT AND A TAKE OF IT IS REFUSED, SAID IN HISTORY
  (#802; `HubLifecycle._held_back`, `shown_offers`, `_claim_task`, `HELD_BACK`;
  Webserver.md, "A restart is a continuation"), never by leaving the holder out
  of the check, which sets the cart down inside it. ⚠ No robot is told it
  stands in the way, as the producer's `busy` tells none. ⚠ A JOB TAKEN
  BEFORE SUCH A RESTART STAYS ITS HOLDER'S, AND ITS HOLDER IS TOLD (#802's
  held half; `_resume_jobs`, `held_shown`'s `heldBack`, `_tell_set_out`): in
  History as its day takes the job up, in its `heldTasks` entry while its
  things wait, and once they are set out -- by the sweep, a later restore or
  a start-over -- where its History last said they were not
  (`_told_held_back`, off the store: a start-over keeps it and drops the
  save's kept state; both lines by `_things_line`, so the read follows their
  words) and the world reads them out (`_things_out`, never `_held_back`
  False): its own, whichever robot's sweep, never for a job its fall or its
  minutes ended. ⚠ THE
  TABLE'S KINDS SHARE ITS ONE TARGET
  AND ITS ONE SET OF DISHWARE, AND THE SHELF'S ITS ONE CART AND STOCK, so one
  is offered or held at a time on each (the producer books a target any open
  task names;
  `test_the_kinds_that_share_a_target_stand_one_at_a_time_on_the_served_cadence`):
  a target of its own a kind, and an offer would set the pieces out from under
  another's job.
