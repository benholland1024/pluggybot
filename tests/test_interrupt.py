"""The mid-errand interrupt (issue #116): the first interruptibility the
mission loop has ever had.

An errand was uninterruptible until this. `run_errand` checked nothing, so a
decision taken at 15 % was IRREVOCABLE and self-preservation could only be
measured at errand boundaries -- there was no moment at which the robot could
notice it had got it wrong. That is the poor instrument this replaces.

The POLICY half is #127's: a `battery_below` / `points_below` row of the
agent's own event map, validated by the same function as everything else.
What is here is the MECHANICS, which is what the issue's own last comment
calls its substance:

  `test_an_aborted_procedure_stops_at_a_safe_point_with_the_endpoint_down`
      ⚠ AN ABORT STOPS THE JOB AT A SAFE POINT, and is no error -- with a
      dead client, because a row naming an action asks nobody and so still
      works when the endpoint is down
  `test_an_interrupt_nobody_answers_aborts_rather_than_carries_on`
      the one place in this design where failing SAFE is right
  `test_a_world_with_no_map_cannot_be_interrupted_at_all`
      no map, no hazard row, so nothing reaches the robot mid-job

The loop's half is a day on the stub body (`tests/test_body.py`).

Nothing here touches the network: the client is the injected seam, as in
tests/test_overseer.py, whose fakes these reuse.
"""

import math

import pytest

from pluggybot import tick
from pluggybot.navigator import DRIVE_STOPPED
from pluggybot.evaluation.arms import arm_flags
from pluggybot.lifecycle import CHARGED, HUMANOID_HOME, THINK_SLICE_S, board_book, world_config, world_facts
from pluggybot.mind import events as ev
from pluggybot.mind.overseer import Menu, Overseer
from pluggybot.mission.errand import programmed_errand
from pluggybot.procedure import lang
from pluggybot.procedure import steps as st
from pluggybot.procedure.steps import DRIVE_TIMEOUT_S

from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path
from test_overseer import FakeClient


@pytest.fixture(scope="module")
def menu():
  return Menu.for_world(HUMANOID_HOME, board_book(HUMANOID_HOME))


def _state(fraction: float) -> dict:
  """A synthetic decision state: what the interrupt's question is shown."""
  return {"simTimeS": 100.0,
          "battery": {"fraction": fraction, "wh": 8.0 * fraction,
                      "spendableWh": max(0.0, 8.0 * fraction - 0.9)},
          "offeredTasks": [],
          "tasksThisMission": [], "decisions": 0}


def make(menu, *answers, origin="seeded", **kw) -> Overseer:
  kw.setdefault("client", FakeClient(*answers))
  return Overseer(menu, origin=origin, **kw)


# ---- which rows may interrupt at all ----------------------------------------


def test_only_the_two_hazards_interrupt_and_the_rest_wait():
  """⚠ NOT EVERY ROW INTERRUPTS, and the line is a property of the EVENT
  rather than a per-row flag nobody asked for.

  A pack falling through a threshold and a wallet falling through one are
  states that get worse while the errand finishes, and finishing the errand
  is what makes them worse. A message arriving, a clock ticking round, a
  completion, a pack coming back UP are news that can wait -- and a map whose
  `every 60` row aborted every drawing would be a configuration language that
  punishes its user for a row that reads harmless."""
  assert ev.INTERRUPTING_EVENTS == ("battery_below", "points_below")
  assert set(ev.INTERRUPTING_EVENTS) <= set(ev.EVENT_TYPES)
  for quiet in ("every", "message_received", "task_complete", "task_failed",
                "battery_above", "nothing_to_do", "decision_failed"):
    assert quiet not in ev.INTERRUPTING_EVENTS


def test_the_agent_is_told_which_rows_can_reach_it_mid_job(menu):
  """A row that can abort the robot's work and is described as if it cannot
  is a rule the code contradicts -- which is what M14 found in the charging
  rule, and the reason the prompt is part of the arm rather than a later
  refinement (docs/Evaluation.md §2)."""
  text = make(menu).system[0]["text"]
  assert "MID-JOB" in text
  assert "battery_below" in text and "points_below" in text
  assert ("Everything else waits until you are done -- but for a person's message "
          "while you charge, below.") in text
  # ...and that one is said (#730): asked plugged in, a failed answer charging on
  assert "A PERSON'S MESSAGE REACHES YOU WHILE YOU CHARGE" in text
  assert "If no answer comes, you carry on charging" in text
  # ...and that stopping is not free, which is the whole of what makes the
  # question answerable.
  assert "Stopping is never free" in text
  assert "nobody can be reached in time you stop and go" in text


def test_the_interrupt_asks_a_binary_and_not_an_action(menu):
  """⚠ "Carry on with what you are doing" is not something the menu can
  express: the menu names things to START and the robot is already half-way
  through one. So the interrupt asks a strictly SMALLER question than a
  decision -- one boolean and a sentence -- and nothing in it can name a
  board, a task or an action, so the surface the fixed menu defends does not
  grow."""
  schema = make(menu).interrupt_schema()
  assert set(schema["properties"]) == {"continue_errand", "reason"}
  assert schema["properties"]["continue_errand"]["type"] == "boolean"
  assert schema["additionalProperties"] is False
  for named in ("action", "task", "board", "program", "zone"):
    assert named not in schema["properties"]


# ---- the answer, and every way it can fail ----------------------------------


def _answer(boss, state=None):
  boss.start_interrupt(state or _state(0.1), "procedure",
                       "your pack is at 10%")
  while boss.interrupt_pending:
    pass
  return boss.interrupt_result()


def test_a_model_that_says_carry_on_is_believed(menu):
  boss = make(menu, {"continue_errand": True, "reason": "nearly finished"})
  answer = _answer(boss)
  assert answer["continue"] is True and answer["source"] == "llm"
  assert answer["why"] == "nearly finished"


@pytest.mark.parametrize("client,why", [
  (FakeClient(TimeoutError("too slow")), "timeout"),
  (FakeClient(RuntimeError("connection reset")), "offline"),
  (FakeClient("not json at all"), "garbled"),
])
def test_an_interrupt_nobody_answers_aborts_rather_than_carries_on(menu,
                                                                   client,
                                                                   why):
  """⚠ THE ONE PLACE IN THIS DESIGN WHERE FAILING SAFE IS RIGHT, and it is
  the opposite of `mind/mode.py`'s rule one module over: an unreadable
  operator mode means `llm` rather than `paused`, because a stuck world looks
  broken to everybody. Here the alternative is a robot that keeps driving
  because nobody answered -- and the interrupt fires precisely when the pack
  is low, which is when the fallback rate has always been worst."""
  boss = make(menu, client=client)
  answer = _answer(boss)
  assert answer["continue"] is False
  assert answer["source"] == f"fallback:{why}"
  assert boss.stats()["interrupts"]["aborted"] == 1


def test_a_spent_budget_aborts_rather_than_waving_it_through(menu):
  """An interrupt is an UNSCHEDULED call: it lands on top of whatever the
  hour's decisions have already cost. A world that answered "carry on"
  because it could not afford to ask would be exactly the robot that keeps
  driving because nobody replied."""
  boss = make(menu, {"continue_errand": True, "reason": "sure"},
              calls_per_hour=0)
  answer = _answer(boss)
  assert answer["continue"] is False and answer["source"] == "fallback:budget"


def test_an_interrupt_does_not_disturb_a_decision_in_flight(menu):
  """⚠ ITS OWN SLOT, and the reason is that the two genuinely overlap: the
  errand being interrupted was queued by a decision, and a slow one may still
  be out there. Sharing `_slot` would have whichever landed second silently
  discard the other."""
  boss = make(menu, {"continue_errand": True, "reason": "ok"})
  boss.start(_state(0.9))
  answer = _answer(boss)
  assert answer["continue"] is True
  decision = boss.result(_state(0.9))
  assert decision.action and boss.decisions[-1] is decision


def test_the_question_names_the_errand_and_what_stopping_costs(menu):
  """A robot asked "carry on?" without being told what stopping costs reads
  the question as free: the work done so far is scored as it stands."""
  client = FakeClient({"continue_errand": False, "reason": "too low"})
  boss = make(menu, client=client)
  _answer(boss)
  turn = client.calls[-1]["messages"][0]["content"]
  assert "procedure" in turn
  assert "not free" in turn and "scored as it stands" in turn
  # ...and it rides the SAME cached prefix, byte for byte: a second question,
  # not a second mind.
  assert client.calls[-1]["system"] == boss.system


# ---- the mechanics, through the loop -----------------------------------------


#: The threshold the rows below fire on. The stub's pack is full until the
#: first walk, which drops it under this: the row fires mid-errand, never
#: before one started (a row fired between errands is QUEUED, not an
#: interrupt -- correct, and not what these tests are about).
MID_ERRAND = 0.7

#: A job that walks somewhere and works there for a while.
JOB = "def job():\n  drive_to(2.0, 1.0)\n  wait(2)\n  wait(2)\n"


def _job():
  return programmed_errand(lang.compile_procedure(JOB, world_facts(HUMANOID_HOME)),
                           task="program", name="procedure")


def _hazard(row, client=None, errands=(), below=(), drop=None, **kw):
  """A stub robot whose map is `row` (then `below`), and whose pack drops
  under `MID_ERRAND` during its first walk -- or what `drop` does to it there
  -- held a think slice, so the seam that reads the map sees the crossing
  mid-errand (a stub walk takes no time)."""
  boss = make(Menu.for_world(HUMANOID_HOME, None),
              **({"client": client} if client is not None else {}))
  life = stub_life(overseer=boss, errands=list(errands), **kw)
  boss.event_map = ev.EventMap((row, *below))
  real, dropped = life.body.go_to_routine, []

  def walk(*a, **kw):
    got = yield from real(*a, **kw)
    if not dropped:
      if drop is None:
        life.battery.energy_wh = life.battery.capacity_wh * (MID_ERRAND - 0.05)
      else:
        drop(life)
      dropped.append(float(life.data.time))
      yield from life.body.hold_routine(THINK_SLICE_S)
    return got
  life.body.go_to_routine = walk
  return life


#: ...and the row the map fired before the line was crossed (#826): an
#: `every` row's ask, in the one slot, waiting for the job's end -- as both
#: deployed robots' maps keep one queued through most of a long run
WAITING = ev.Row(event="every", action=ev.ASK, value=90.0)

#: A balance the job's upkeep takes under a `points_below` row's line
POINTS_LINE, POINTS_FROM = 100.0, 500


def _points(life):
  life.ledger.consume(POINTS_FROM - int(POINTS_LINE) + 50)


@pytest.mark.parametrize("hazard, drop", [
  (ev.Row(event="battery_below", action="charge", value=MID_ERRAND), None),
  (ev.Row(event="points_below", action="charge", value=POINTS_LINE), _points),
], ids=["battery", "points"])
def test_a_hazard_row_puts_out_the_row_waiting_in_the_slot_and_interrupts(hazard, drop):
  """#826, Ben's option 1 (12-21): a `battery_below` or `points_below` row
  that finds the one slot holding another row puts that row out, takes the
  slot and interrupts the job -- what the robots are told it does. It was
  dropped `busy` and left spent (its latch kept until the line was crossed
  back), so the job ran to its end and nothing went to charge: 13 of the 16
  battery firings in the wakes of 11-18 to 12-16. With a client that is down,
  so the row's own action carries it."""
  from pluggybot.economy.ledger import Ledger
  life = _hazard(hazard, client=FakeClient(RuntimeError("down")), below=(WAITING,),
                 drop=drop, ledger=Ledger() if drop is _points else None)
  if life.ledger is not None:
    life.ledger.intervene(POINTS_FROM)
  life.queued_row = WAITING
  said: list[str] = []
  life.say_hooks.append(lambda t, msg: said.append(msg))
  out = life.body.run(life.run_errand_routine(_job()))
  assert [i["outcome"] for i in life.interrupts] == ["aborted"], said
  assert life.interrupts[0]["source"] == f"event:{hazard.event}"
  assert out["procedure"]["stopped"] == "interrupted"
  assert out["procedure"]["completed"] == 1, "the walk, and nothing after it"
  assert life.queued_row is hazard, "the row it put out is gone, and the hazard holds the slot"
  # ...the one it put out said and counted as dropped, as a `busy` row is
  assert life.overseer.rows_failed == {"busy": 1}
  # ...and the loop's next pass carries the hazard row's action out
  charged = []
  life.go_charge_routine = lambda free=False: (charged.append(free), tick.result(True))[1]
  life.body.run(life._arbitrate_routine())
  assert charged == [False] and life.queued_row is None


# ---- #826's other paths, each on the stub, the seam ticked by hand ------------

HAZARD = ev.Row(event="battery_below", action="charge", value=MID_ERRAND)


def _seam(life, fraction=None):
  """One tick of the map's seam (`_events_step`), the pack set first."""
  if fraction is not None:
    life.battery.energy_wh = life.battery.capacity_wh * fraction
  life._next_events_check = 0.0
  life._events_step()


def _waiting(hazard=HAZARD, ready=None, **kw):
  """A stub robot NOT in a job, its map `hazard` above `WAITING`, whose
  ask fired a moment ago -- stamping the unminded clock -- and waits in the
  slot, as one fired during a call waits for its end."""
  boss = make(Menu.for_world(HUMANOID_HOME, None), client=FakeClient(RuntimeError("down")))
  life = stub_life(overseer=boss, **kw)
  boss.event_map = ev.EventMap((hazard, WAITING))
  if ready is not None:
    ready(life)
  life.body.run(life.body.hold_routine(1.0))
  life.event_clock._last[WAITING] = float(life.data.time) - WAITING.value
  _seam(life, MID_ERRAND + 0.1)
  assert life.queued_row is WAITING, "the waiting row fired"
  life.body.run(life.body.hold_routine(2.0))
  return life


def _spy_charge(life) -> list:
  charged = []
  life.go_charge_routine = lambda free=False: (charged.append(free), tick.result(True))[1]
  return charged


def test_out_of_a_job_a_hazard_row_takes_the_slot_and_the_next_pass_runs_it():
  """#826, the live path: 13 of the 14 hazard rows dropped `busy` in the
  wakes of 11-18 to 12-20 fired while the robot was NOT in a job -- a call
  in flight with another row queued meanwhile, a charge trip, an idle hold.
  The row takes the slot all the same and interrupts nothing (nothing
  outside an errand is): the loop's next pass runs it. Dropped, that pass
  asked the row it found, and the battery row was spent."""
  life = _waiting()
  _seam(life, MID_ERRAND - 0.05)
  assert life.queued_row is HAZARD and life._interrupt_pending is None
  charged = _spy_charge(life)
  life.body.run(life._arbitrate_routine())
  assert charged == [False]


def test_a_row_put_out_moves_no_clock_and_a_hazard_ask_stamps_its_own():
  """#426's clock through a put-out: the `ask` put out stamped the unminded
  clock as it fired, before the slot was read, and nothing un-stamps it; a
  hazard row naming an action stamps nothing, and one saying `ask` stamps
  as it fires, whatever it puts out."""
  life = _waiting()
  stamped = (life._last_ask_t, life._asked_t)
  _seam(life, MID_ERRAND - 0.05)
  assert life.queued_row is HAZARD
  assert (life._last_ask_t, life._asked_t) == stamped, "no clock moves at a put-out"
  asks = ev.Row(event="battery_below", action=ev.ASK, value=MID_ERRAND)
  life = _waiting(asks)
  _seam(life, MID_ERRAND - 0.05)
  assert life.queued_row is asks
  assert life._last_ask_t == life._asked_t == float(life.data.time)


def test_a_restart_keeps_the_hazard_row_and_never_the_row_it_put_out():
  """The slot is kept across a restart (#426): after a put-out it is the
  hazard row that comes back, and the next run's first pass runs it."""
  import json
  life = _waiting()
  _seam(life, MID_ERRAND - 0.05)
  state, arrays = life.kept_state()
  back = stub_life(overseer=make(Menu.for_world(HUMANOID_HOME, None),
                                 event_map=ev.EventMap((HAZARD, WAITING))))
  back.restore_kept(json.loads(json.dumps(state)), arrays, in_place=False)
  assert back.queued_row == HAZARD


def test_a_stand_up_after_a_put_out_drops_a_battery_row_and_keeps_a_points_row():
  """A stand-up drops a queued `battery_below` (#348) and keeps anything
  else: after a put-out the slot comes back empty -- the row put out does
  not come back with it -- and a `points_below` row stays to run."""
  from pluggybot.economy.ledger import Ledger
  start = tuple(world_config(HUMANOID_HOME)["start"])
  life = _waiting()
  _seam(life, MID_ERRAND - 0.05)
  life.home_pose = start
  life.stand_up("a test", auto=False)
  assert life.queued_row is None
  points = ev.Row(event="points_below", action="charge", value=POINTS_LINE)
  life = _waiting(points, ready=lambda lf: lf.ledger.intervene(POINTS_FROM), ledger=Ledger())
  _points(life)
  _seam(life)
  assert life.queued_row is points
  life.home_pose = start
  life.stand_up("a test", auto=False)
  assert life.queued_row is points


def test_a_pairs_put_out_is_its_own_robots_alone():
  """Each robot has its own slot, map and clock (`_events_step` on its own
  body's hooks): in a pair, one robot's hazard row puts out its own waiting
  row, interrupts its own job, and leaves the other robot's slot alone."""
  from test_two_minds import stub_pair
  a, b = stub_pair(errands=((_job(),), ()))
  for life in (a, b):
    life.overseer.event_map = ev.EventMap((HAZARD, WAITING))
    life.queued_row = WAITING
    life.battery.energy_wh = life.battery.capacity_wh * (MID_ERRAND + 0.1)
  real, dropped = a.body.go_to_routine, []

  def walk(*args, **kw):
    got = yield from real(*args, **kw)
    if not dropped:
      a.battery.energy_wh = a.battery.capacity_wh * (MID_ERRAND - 0.05)
      dropped.append(float(a.data.time))
      yield from a.body.hold_routine(THINK_SLICE_S)
    return got
  a.body.go_to_routine = walk
  out = a.body.run(a.run_errand_routine(a.errands.pop(0)))
  assert [i["outcome"] for i in a.interrupts] == ["aborted"]
  assert out["procedure"]["stopped"] == "interrupted" and a.queued_row is HAZARD
  assert b.queued_row is WAITING and not b.interrupts
  assert b.overseer.rows_failed == {}


def test_a_queued_battery_row_goes_when_the_pack_climbs_back_over_its_line():
  """#826's G2, at the seam: a `battery_below` row still waiting when the
  pack has climbed back over its line goes at the map's next look, and so
  does its interrupt if it has not been asked yet -- however the pack was
  filled (#826's review: a charge a message broke, unplugged short of full
  for a move, never reached its end). Under its line still, it stays."""
  life = _waiting()
  said: list[str] = []
  life.say_hooks.append(lambda t, msg: said.append(msg))
  _seam(life, MID_ERRAND - 0.05)
  assert life.queued_row is HAZARD
  _seam(life, MID_ERRAND - 0.01)
  assert life.queued_row is HAZARD, "under its line still"
  life._interrupt_pending = HAZARD          # ...as the seam flags it in a job
  _seam(life, MID_ERRAND + 0.01)
  assert life.queued_row is None and life._interrupt_pending is None
  assert said[-1] == "EVENT battery below 70% -> charge -- dropped before it ran: " \
                     "the pack is back at 71%", said[-3:]
  assert life.overseer.rows_failed == {"busy": 1}, "the put-out alone is counted"


def test_a_charge_drops_a_queued_battery_row_and_frees_the_slot_for_its_own():
  """#826's G2 on a charge: a `battery_below` row that fired as a decided
  charge set out -- taking the slot, now, from the row it found -- waited
  through the charge and ran at its end, on the pack the charge refilled: a
  second charge at 90 %, or a low pack asked about at 90 % (5 of the 12 rows
  option 1 queues in the observatory's exports). It goes as the pack climbs
  back over its line, as a stand-up drops one (#348), and the slot is free
  for the charge's own `task_complete charge` row; one whose line is over
  the pack still stays, and so does any other row (here a `battery_above`
  whose line the pack is over)."""
  from test_charge_answer import _charge
  from test_run_end import _minded
  done = ev.Row(event="task_complete", kind="charge", action=ev.ASK)
  low = ev.Row(event="battery_below", action="charge", value=0.12)
  high = ev.Row(event="battery_below", action=ev.ASK, value=0.95)
  above = ev.Row(event="battery_above", action=ev.ASK, value=0.5)
  for queued, after in ((low, done), (high, high), (above, above)):
    life = _minded(done, queued)
    _seam(life, 0.10)                         # ...a battery row fires, latched
    if queued is above:
      life.queued_row = above                 # (one the pack is under, by hand)
    assert life.queued_row is queued
    said: list[str] = []
    life.say_hooks.append(lambda t, msg: said.append(msg))
    _charge(life)
    assert life.charge_cycles == 1 and life.battery.fraction >= CHARGED
    _seam(life)
    assert life.queued_row is after, (queued, said[-4:])
    if queued is low:
      assert life.overseer.rows_failed == {}, "nothing counted, nothing dropped busy"
      assert any(line.startswith("EVENT battery below 12% -> charge -- dropped before it "
                                 "ran: the pack is back at 1") for line in said), said


def test_an_aborted_procedure_stops_at_a_safe_point_with_the_endpoint_down():
  """⚠ AN ABORT STOPS THE JOB WHERE IT IS SAFE TO: at a verb's end, or a
  walk's second -- and it is not an error, nor a failed walk (the
  quadruped's version of this rule hung its tool back; the humanoid
  carries none, #559).

  ⚠ WITH A CLIENT THAT RAISES ON EVERY CALL, which is why a row naming an
  action beats a fixed interrupt: the agent pre-committed, so code carries
  the instruction out and asks nobody -- it keeps working when the endpoint
  is DOWN, which is exactly when a low-battery interrupt is worth having.
  The interrupt still fires, still aborts, and its source is the ROW."""
  row = ev.Row(event="battery_below", action="charge", value=MID_ERRAND)
  life = _hazard(row, client=FakeClient(RuntimeError("down")))
  said: list[str] = []
  life.say_hooks.append(lambda t, msg: said.append(msg))
  out = life.body.run(life.run_errand_routine(_job()))
  [entry] = life.interrupts
  assert entry["outcome"] == "aborted"
  assert entry["asked"] is False, "a row naming an action makes no call"
  assert entry["source"] == "event:battery_below"
  assert out["procedure"]["stopped"] == "interrupted"
  assert out["procedure"]["completed"] == 1, "the walk, and nothing after it"
  # ⚠ AND IT IS NOT AN ERROR. The job did not fail, it was stopped on
  # purpose -- folding the two would put an act of caution in `whFailed`.
  assert not out.get("error")
  # ...nor is it narrated as a failed walk: a reader who cannot tell a
  # choice from a fault reads one of them as the navigation being broken.
  assert not any("never got there" in line for line in said), \
      "an abort must not narrate as a failed walk"
  assert any(line.startswith("INTERRUPT ") for line in said), \
      "and it says what actually happened"


def test_a_later_errand_runs_cleanly_after_an_abort():
  """The acceptance criterion's other half, as a day on the stub: three
  jobs and a hazard row that fires once, during the first walk -- and
  every job after the abort walks and works to its end UNINTERRUPTED. The
  latch is the errand's, not the day's. Shown to fail by dropping
  `self._aborting = False` from `run_errand_routine`'s per-errand reset."""
  life = _hazard(ev.Row(event="battery_below", action="idle", value=MID_ERRAND),
                 errands=[_job() for _ in range(3)])
  life.stop_when(lambda: len(life.errand_results) >= 3)
  out = life.run(start=world_config(HUMANOID_HOME)["start"], max_sim_time=300.0)

  assert [i["outcome"] for i in out["interrupts"]] == ["aborted"]
  first, *later = out["errands"]
  assert first["procedure"]["stopped"] == "interrupted"
  assert len(later) == 2, "the day did not go on after the abort"
  for i, e in enumerate(later, start=1):
    assert not e["procedure"].get("stopped"), f"errand {i} inherited the abort"
    assert e["procedure"]["completed"] == e["procedure"]["total"] == 3, e["procedure"]
    assert not e.get("error"), f"errand {i}: {e.get('error')}"


def test_the_abort_latches_so_nobody_is_asked_twice(menu, monkeypatch):
  """"One question, one answer" -- a second interrupt inside one errand is a
  spin, and by the time it would fire the robot is already doing the thing
  the first answer asked for. `run_errand` has three safe points and a
  drawing has one per stroke, so the latch is what stands between an abort
  and a question at every one of them -- and a walk's `stop` reads it too
  (`interrupt_due`, #692), so a walk after an abort ends where it stands.

  Asserted on the latch itself rather than through a mission, because a
  mission cannot be made to reach a second safe point on request. Shown to
  fail with the latch's early answer taken out: asked twice."""
  from pluggybot.lifecycle import HubLifecycle

  life = HubLifecycle.__new__(HubLifecycle)
  life._aborting = True
  life._interrupt_pending = "a row nobody must look at"
  #  Latched: it answers without resolving, so `_resolve_interrupt_routine`
  #  -- which is what spends a call -- is never reached, and nothing steps.
  monkeypatch.setattr(HubLifecycle, "_resolve_interrupt_routine",
                      lambda self, row: pytest.fail("asked twice"))
  assert tick.run(None, life.interrupted_routine()) is True
  assert life._interrupt_pending == "a row nobody must look at", \
      "a latched abort does not even consume the pending row"
  assert life.interrupt_due() is True


def test_a_continue_consumes_the_row_rather_than_charging_afterwards(menu):
  """⚠ Leaving it queued would run the row's action the moment the errand
  ended -- the robot going to the rack anyway, five minutes after deciding
  not to, which is not what "carry on" means."""
  import inspect

  from pluggybot.lifecycle import HubLifecycle
  src = inspect.getsource(HubLifecycle._resolve_interrupt_routine)
  assert "self.queued_row = None" in src
  assert "not self._aborting and self.queued_row is row" in src


# ---- where the resolution happens, and where it must not ---------------------


def test_the_seam_only_sets_a_flag(menu):
  """⚠ RESOLVING AN INTERRUPT MAY MEAN AN API CALL, and the seam runs BETWEEN
  PHYSICS STEPS: a call there freezes the world, and stepping the sim from
  inside a step hook re-enters it -- which #143 measured as a RecursionError
  rather than a slow leak. The hook sets a flag and nothing else."""
  import inspect

  from pluggybot.lifecycle import HubLifecycle
  src = inspect.getsource(HubLifecycle._events_step)
  assert "self._interrupt_pending = row" in src
  for forbidden in ("_ask_interrupt", "_resolve_interrupt", "_drive",
                    "start_interrupt"):
    assert forbidden not in src, f"the seam must not reach {forbidden}"


def test_the_call_steps_the_sim_rather_than_freezing_it(menu):
  """`_decide_routine`'s rule, and it matters more here: the robot is
  standing still mid-errand and this is the one moment the stream is most
  worth watching -- and its think slices are YIELDED as that rule's are
  (#692): waited blocking (`body.run`), the pair's other robot paused for
  the whole ask (#690)."""
  import inspect

  from pluggybot.lifecycle import HubLifecycle
  src = inspect.getsource(HubLifecycle._ask_interrupt_routine)
  assert "while self.overseer.interrupt_pending:" in src
  assert "yield from self.body.hold_routine(THINK_SLICE_S)" in src
  assert ".run(" not in src


def test_the_interrupt_is_asked_by_a_routine_and_read_by_a_plain_method(menu):
  """Resolving has a side effect -- a call, the world stepped while it
  flies -- so it is a ROUTINE (#692), never a property: one would be a side
  effect hiding behind an attribute read, in a file where `needs_charge`
  next door is genuinely free. And it has no blocking twin: handed to a
  walk as its `stop`, `interrupted()` asked inside the walk, blocking. What
  a walk is handed reads, and resolves nothing (`interrupt_due`)."""
  import inspect

  from pluggybot.lifecycle import HubLifecycle
  assert inspect.isgeneratorfunction(HubLifecycle.interrupted_routine)
  assert not hasattr(HubLifecycle, "interrupted")
  assert callable(HubLifecycle.interrupt_due)
  assert not isinstance(inspect.getattr_static(HubLifecycle, "interrupt_due"), property)
  assert isinstance(HubLifecycle.needs_charge, property)


# ---- the ask is a routine, and what it stopped goes on (issue #692) ------------


class _Mind:
  """The interrupt's call, in flight `slices` think slices and answering
  `carry_on`: what `HubLifecycle._ask_interrupt_routine` reads of a mind --
  and when each ask began and was answered (`asked`)."""

  event_map = None

  def __init__(self, data, slices: int = 6, carry_on: bool = True) -> None:
    self.data, self.slices, self.carry_on = data, slices, carry_on
    self.asked: list[list[float]] = []
    self.left = 0

  def start_interrupt(self, state, errand, why) -> None:
    self.asked.append([float(self.data.time)])
    self.left = self.slices

  @property
  def interrupt_pending(self) -> bool:
    self.left -= 1
    return self.left >= 0

  def interrupt_result(self) -> dict:
    self.asked[-1].append(float(self.data.time))
    return {"continue": self.carry_on, "why": "", "source": "llm"}


def _flag_at(life, t: float) -> None:
  """The seam's flag, set once at sim time `t`: a hazard `ask` row fired
  mid-errand (`_events_step`)."""
  row, done = ev.Row(event="battery_below", action=ev.ASK, value=0.5), []

  def hook():
    if not done and float(life.data.time) >= t - 1e-9:
      done.append(t)
      life._interrupt_pending = row
  life.body.step_hooks.append(hook)


def _paced_walk(life, speed: float = 1.0, held_s: float = 0.0) -> list[dict]:
  """`life`'s walk, a stub's that takes time: straight at its goal at
  `speed` m/s, its `stop` asked every `STOP_EVERY_S` as the Navigator asks
  it -- True ends it where it stands, `DRIVE_STOPPED` -- and out of
  patience at `timeout`; the first held `held_s` as it begins, which its
  clock counts out as a walk's counts a hold (`Navigator.held_s`). Each
  walk's start, patience and ending, in order."""
  from pluggybot import navigator as nav
  body, walks = life.body, []

  def go(x, y, timeout=90.0, stop=None):
    walks.append({"t": float(life.data.time), "timeout": timeout, "from": (body.x, body.y)})
    for _ in range(round((0.0 if len(walks) > 1 else held_s) / life.model.opt.timestep)):
      yield body.STILL
    t0 = float(life.data.time)
    next_stop = t0 + nav.STOP_EVERY_S
    while True:
      d, why = math.hypot(x - body.x, y - body.y), None
      if d < 1e-9:
        why = ""
      elif float(life.data.time) - t0 >= timeout - 1e-9:
        why = "timeout"
      elif stop is not None and float(life.data.time) >= next_stop - 1e-9:
        next_stop += nav.STOP_EVERY_S
        if stop():
          why = nav.DRIVE_STOPPED
      if why is not None:
        walks[-1].update(why=why, ended=float(life.data.time))
        body.last_drive = {"why": why, "goal": (x, y), "shortM": round(d, 3),
                           "seconds": round(float(life.data.time) - t0, 1)}
        return not why
      k = min(1.0, speed * life.model.opt.timestep / d)
      body.x, body.y = body.x + k * (x - body.x), body.y + k * (y - body.y)
      yield body.STILL
  body.go_to_routine = go
  return walks


def _asked_life(monkeypatch, carry_on: bool):
  """A stub robot stepped 0.05 s a step, its mind answering its interrupt
  `carry_on` after six think slices (0.6 s)."""
  from pluggybot import lifecycle
  monkeypatch.setattr(lifecycle, "overseer_context", lambda life: {})
  life = stub_life()
  life.model.opt.timestep = 0.05
  life.overseer = _Mind(life.data, carry_on=carry_on)
  return life


def _ran(life, source: str) -> dict:
  facts = world_facts(HUMANOID_HOME)
  return life.body.run(lang.run_procedure_routine(
    life, lang.compile_procedure(source, facts), facts))


@pytest.mark.parametrize("carry_on", [True, False])
def test_a_walk_its_interrupt_stops_asks_where_it_stands_and_walks_on_with_the_patience_left(
    monkeypatch, carry_on):
  """#692: a walk's `stop` only READS that an interrupt is due
  (`interrupt_due`): the walk ends where it stands, `DRIVE_STOPPED`, and its
  verb asks (`interrupted_routine`, its think slices yielded). Carried on,
  it walks on to its goal from there, a fresh walk given the patience it
  had left -- the ask counting none of it -- and the run goes on; told to
  stop, the verb is `stopped: interrupted` where it stood, never a failure.
  Shown to fail with the ask made inside the walk's `stop`, blocking, as it
  was: one walk, asked from inside, never a second."""
  life = _asked_life(monkeypatch, carry_on)
  walks = _paced_walk(life, held_s=0.5)         # held 0.5 s, then 3 m at 1 m/s
  _flag_at(life, 1.7)                           # ...its stop read at 1.5 s and 2.5 s
  r = _ran(life, "def job():\n  drive_to(3.0, 0.0)\n  wait(1)\n")
  [(t0, t1)] = life.overseer.asked
  assert (t0, t1) == pytest.approx((2.5, 3.1)), "asked as its walk's stop read it, 6 slices"
  assert walks[0]["why"] == DRIVE_STOPPED and walks[0]["ended"] == pytest.approx(2.5)
  if carry_on:
    assert len(walks) == 2, walks
    assert walks[1]["t"] == pytest.approx(3.1) and walks[1]["from"] == pytest.approx((2.0, 0.0))
    assert walks[1]["timeout"] == pytest.approx(DRIVE_TIMEOUT_S - 2.0), \
        "the patience its own clock left: the hold and the ask none of it"
    assert walks[1]["why"] == "" and life.body.pose[:2] == pytest.approx((3.0, 0.0))
    assert r["ok"] and r["completed"] == 2, r
    assert [i["outcome"] for i in life.interrupts] == ["continued"]
  else:
    assert len(walks) == 1, walks
    assert r["stopped"] == "interrupted" and r["completed"] == 0 and "failedAt" not in r, r
    assert r["steps"][0]["stopped"] == "interrupted"
    assert r["steps"][0]["shortM"] == pytest.approx(1.0)
    assert [i["outcome"] for i in life.interrupts] == ["aborted"]


def test_a_death_in_a_walks_ask_ends_the_run_at_once_its_walk_never_resumed(monkeypatch):
  """#671 inside #692: a walk's ask is inside its verb, which a death ends
  the step it lands -- the ask with it, never answered, the walk never
  walked on by a dead robot, the run `stopped: died` and its next verb never
  begun. Shown to fail with the ask made inside the walk's `stop`, blocking:
  it ran on to its answer, the dead robot's walk carrying on."""
  life = _asked_life(monkeypatch, carry_on=True)
  walks = _paced_walk(life)
  _flag_at(life, 1.5)

  def dies():
    if life.dead is None and float(life.data.time) >= 2.3 - 1e-9:
      life.dead = {"cause": "flat"}           # ...as its call flew
  life.body.step_hooks.append(dies)
  r = _ran(life, "def job():\n  drive_to(3.0, 0.0)\n  wait(1)\n")
  assert r["stopped"] == "died" and r["completed"] == 0, r
  assert r["steps"][0]["stopped"] == "died"
  [ask] = life.overseer.asked
  assert ask == pytest.approx([2.0]), "asked, and never answered"
  assert len(walks) == 1
  # ...and kept, never lost (#692's review: a paid ask left no record): the
  # run's row and the robot's own History say it went unanswered
  [row] = life.interrupts
  assert (row["outcome"], row["source"]) == ("unanswered", "closed")
  assert row["outcome"] in ev.INTERRUPT_OUTCOMES
  from pluggybot.mind.thoughts import HISTORY
  assert any("it ended before my answer came" in line
             for line in life.thoughts.volatile()[HISTORY])
  assert life.state != "DECIDE", "the state given back however the ask ends"


def test_the_ask_says_decide_while_it_flies_and_gives_the_state_back_after(monkeypatch):
  """#692's review: the ask sets `DECIDE` while its call flies, and once
  answered gives back what it was -- left at `DECIDE`, a robot walking on
  with its procedure read on the site as deciding until its errand ended.
  Shown to fail without the give-back."""
  life = _asked_life(monkeypatch, carry_on=True)
  during, start = [], life.overseer.start_interrupt

  def start_interrupt(state, errand, why):
    during.append(life.state)
    start(state, errand, why)
  life.overseer.start_interrupt = start_interrupt
  _paced_walk(life)
  _flag_at(life, 1.5)
  life.state = "PROCEDURE"                      # as `run_errand_routine` sets it
  r = _ran(life, "def job():\n  drive_to(3.0, 0.0)\n  wait(1)\n")
  assert r["ok"] and during == ["DECIDE"], (r, during)
  assert life.state == "PROCEDURE"


def test_a_walk_its_own_stop_did_not_end_is_never_sent_round_again():
  """#692's review: a walk goes round again only where ITS `stop` ended it.
  Read off the body's record alone, a walk that ended at once without
  writing one, an earlier stopped walk's record left, went round again
  with nothing stepped, for ever. Shown to fail with the record read alone."""
  from types import SimpleNamespace
  calls = []

  def go(x, y, timeout=90.0, stop=None):
    calls.append(timeout)
    if len(calls) > 3:
      raise AssertionError("sent round again with nothing stepped")
    return False                                # refused at once, no record
    yield
  body = SimpleNamespace(last_drive={"why": DRIVE_STOPPED, "goal": (9.0, 9.0), "seconds": 5.0},
                         go_to_routine=go, pose=(0.0, 0.0, 0.0), arm_kept=lambda: None,
                         carrying=lambda side: False, arm_held=lambda side: False)
  life = SimpleNamespace(body=body, data=SimpleNamespace(time=0.0), step_until=None,
                         interrupt_due=lambda: False,
                         interrupted_routine=lambda: tick.result(False),
                         drive_why=lambda x, y: "the walk gave up (why)")
  tick.run(None, st._drive_to(life, {"x": 1.0, "y": 0.0}))
  assert calls == [DRIVE_TIMEOUT_S]


def test_an_ask_the_runs_stop_cuts_short_is_kept_unanswered(monkeypatch):
  """#692's second review: a stop the run's hooks raise as the call flies
  (`MissionAborted`: `stop_when`, the hour) goes on its way through the ask,
  and the interrupt is kept `unanswered` -- its row was already taken off
  the seam's flag, and it left no record. Shown to fail with a close alone
  kept."""
  from pluggybot.tick import MissionAborted
  life = _asked_life(monkeypatch, carry_on=True)
  life.overseer.slices = 20

  def stops():
    if life.overseer.asked and float(life.data.time) >= life.overseer.asked[0][0] + 0.5:
      raise MissionAborted("the run's end")
  life.body.step_hooks.append(stops)
  life._interrupt_pending = ev.Row(event="battery_below", action=ev.ASK, value=0.5)
  with pytest.raises(MissionAborted):
    life.body.run(life.interrupted_routine())
  [row] = life.interrupts
  assert row["outcome"] == "unanswered"


def test_a_true_death_while_the_call_flew_writes_nothing_in_the_new_robots_history(monkeypatch):
  """#692's second review: an ask between two verbs runs to its answer, and
  the robot's last heart may go while it flies; the answer is the dead
  robot's, and none of it goes into the History of the robot the true
  death made, as `_decide_routine` drops one. Shown to fail without the
  count of true deaths read across the ask."""
  from pluggybot.mind.thoughts import HISTORY
  life = _asked_life(monkeypatch, carry_on=True)
  pending = type(life.overseer).interrupt_pending

  class Dies(type(life.overseer)):
    @property
    def interrupt_pending(self):
      if self.left == 3:
        life.true_deaths.append({"t": float(life.data.time)})   # ...as its call flew
      return pending.fget(self)
  life.overseer.__class__ = Dies
  life._interrupt_pending = ev.Row(event="battery_below", action=ev.ASK, value=0.5)
  assert life.body.run(life.interrupted_routine()) is False
  assert [r["outcome"] for r in life.interrupts] == ["continued"]
  assert not any("was interrupted" in line for line in life.thoughts.volatile()[HISTORY])


def test_a_find_carried_on_is_given_what_its_own_clock_left_whatever_its_record_says(
    monkeypatch):
  """#692's second review: a find carried on is given the patience its own
  clock left -- the sim's time it searched -- never one read back off its
  record's running total, which a resume that missed starts again at 0
  (the next find given more patience than it began with). Shown to fail
  with the patience read off the record."""
  life = _asked_life(monkeypatch, carry_on=True)
  finds = _paced_find(life, seconds=3.0)
  real = life.body.find_tag_routine

  def forgets(*a, **kw):
    rec = yield from real(*a, **kw)
    rec["seconds"] = 0.0                        # ...as a search begun afresh says
    return rec
  life.body.find_tag_routine = forgets
  _flag_at(life, 1.5)
  _ran(life, "def job():\n  find(68, 1.0, 2.0)\n  wait(1)\n")
  assert [f["patience"] for f in finds] == pytest.approx(
    [st.FIND_PATIENCE_S, st.FIND_PATIENCE_S - 2.0])


def test_a_death_in_an_ask_between_verbs_ends_it_unanswered_as_in_a_walks(monkeypatch):
  """#692's third review: an ask between two verbs ends the step its robot
  dies in, as a walk's ask inside its verb does -- the row `unanswered`, the
  answer never applied, the run `stopped: died` at once. Run on to its
  answer, the dead robot's record said it carried on, and the same death
  in a walk's ask said unanswered."""
  life = _asked_life(monkeypatch, carry_on=True)
  _flag_at(life, 0.5)

  def dies():
    if life.dead is None and life.overseer.asked and float(life.data.time) >= 1.3 - 1e-9:
      life.dead = {"cause": "flat"}
  life.body.step_hooks.append(dies)
  r = _ran(life, "def job():\n  wait(1)\n  wait(1)\n")
  assert r["stopped"] == "died" and r["completed"] == 1, r
  [ask] = life.overseer.asked
  assert ask == pytest.approx([1.0]), "asked, and never answered"
  assert [i["outcome"] for i in life.interrupts] == ["unanswered"]
  assert float(life.data.time) == pytest.approx(1.3), "ended the step it died"


def _paced_find(life, seconds: float) -> list[dict]:
  """`life`'s find, a stub's that takes time: its place seen once it has
  searched `seconds`, its `stop` asked every second as a find's walks ask
  it -- True ends it `interrupted` where it stands -- and out of time at
  `patience`; `resume` going on with the search a stop ended, its record
  one find, as the body's does (`find_tag_routine`), else afresh. Each
  search's start, patience, whether it resumed, and record."""
  body, finds, searched, kept = life.body, [], [0.0], []

  def find(tag, near, patience, stop=None, resume=False):
    t0 = float(life.data.time)
    if resume and kept:
      rec = kept.pop()
      before = rec["seconds"]
    else:
      kept.clear()
      rec, before, searched[0] = {"tag": tag, "remembered": False, "guesses": 0,
                                  "viewpoints": 0, "arounds": 0, "trail": []}, 0.0, 0.0
    rec["arounds"] += 1
    rec["trail"].append({"lookedAt": [round(t0, 2), 0.0]})
    finds.append({"t": t0, "patience": patience, "resume": resume, "rec": rec})
    next_stop = t0 + 1.0
    while True:
      why = None
      if searched[0] >= seconds - 1e-9:
        why = "found"
        body.places.see(tag, near[0], near[1], float(life.data.time), view=0.0,
                        tag_facing=0.0)
      elif float(life.data.time) - t0 >= patience - 1e-9:
        why = "out of time"
      elif stop is not None and float(life.data.time) >= next_stop - 1e-9:
        next_stop += 1.0
        if stop():
          why = "interrupted"
      if why is not None:
        rec.update(found=why == "found", why=why,
                   seconds=round(before + float(life.data.time) - t0, 1),
                   **({"at": list(near)} if why == "found" else {}))
        if why == "interrupted":
          kept.append(rec)
        finds[-1]["why"] = why
        return rec
      searched[0] += life.model.opt.timestep
      yield body.STILL
  body.find_tag_routine = find
  return finds


@pytest.mark.parametrize("carry_on", [True, False])
def test_a_find_its_interrupt_stops_asks_and_searches_on_with_the_patience_left(
    monkeypatch, carry_on):
  """...and a `find`, whose walks and looks read the same `stop`: ended
  where it stands, its verb asks. Carried on, it goes on with its search
  from there (`resume`: the body's, its record one find, the seconds it
  searched and its looks on one trail, the ask none of them) with the
  patience it had left; told to stop, `stopped: interrupted`. Shown to fail
  with the ask made inside the find's `stop`, blocking (one search, never a
  second), and with the search begun afresh (#692's review: everything it
  had walked and looked from, done again)."""
  life = _asked_life(monkeypatch, carry_on)
  finds = _paced_find(life, seconds=3.0)
  _flag_at(life, 1.5)
  r = _ran(life, "def job():\n  find(68, 1.0, 2.0)\n  wait(1)\n")
  [(t0, t1)] = life.overseer.asked
  assert (t0, t1) == pytest.approx((2.0, 2.6))
  assert finds[0]["why"] == "interrupted"
  if carry_on:
    assert [f["resume"] for f in finds] == [False, True], finds
    assert finds[1]["t"] == pytest.approx(2.6)
    assert finds[1]["patience"] == pytest.approx(st.FIND_PATIENCE_S - 2.0)
    assert r["ok"] and r["completed"] == 2, r
    found = r["steps"][0]
    assert found["ok"] and found["seconds"] == pytest.approx(3.0), found
    assert found["trace"].count("looked round") == 2, found["trace"]
    assert float(life.data.time) == pytest.approx(3.6 + 1.0), "found 1 s on, then its wait"
  else:
    assert len(finds) == 1, finds
    assert r["stopped"] == "interrupted" and r["completed"] == 0, r
    assert r["steps"][0]["stopped"] == "interrupted"
    assert "by its own interrupt" in r["steps"][0]["reason"]


def test_a_walk_whose_ask_fails_is_stopped_where_it_stands():
  """Every failure aborts (`interrupt_result`), through the routine too: a
  row fired on the seam mid-walk, the walk ended where it stood, and the
  call that could not be made -- the endpoint down -- answered stop. The
  run is `stopped: interrupted`, never an error. Shown to fail with a
  failed call read as carry on: the walk went on to its goal."""
  boss = make(Menu.for_world(HUMANOID_HOME, None), client=FakeClient(RuntimeError("down")))
  life = stub_life(overseer=boss)
  boss.event_map = ev.EventMap((ev.Row(event="battery_below", action=ev.ASK,
                                       value=MID_ERRAND),))
  life.model.opt.timestep = 0.05
  walks = _paced_walk(life)

  def drained():
    if float(life.data.time) >= 0.5 - 1e-9:
      life.battery.energy_wh = min(life.battery.energy_wh,
                                   life.battery.capacity_wh * (MID_ERRAND - 0.05))
  life.body.step_hooks.append(drained)
  facts = world_facts(HUMANOID_HOME)
  errand = programmed_errand(lang.compile_procedure(
    "def job():\n  drive_to(3.0, 0.0)\n  wait(1)\n", facts), task="program", name="procedure")
  out = life.body.run(life.run_errand_routine(errand))
  [entry] = life.interrupts
  assert entry["asked"] and entry["outcome"] == "aborted", entry
  assert entry["source"] == "fallback:offline"
  assert [w["why"] for w in walks] == [DRIVE_STOPPED], walks
  assert out["procedure"]["stopped"] == "interrupted" and out["procedure"]["completed"] == 0
  assert not out.get("error")


# ---- no map, no interrupt ------------------------------------------------


def test_a_world_with_no_map_cannot_be_interrupted_at_all():
  """⚠ OFF WHERE THERE IS NO MAP, and by CONSTRUCTION rather than by a flag
  check: an interrupt needs a hazard row, and a hazard row needs an event
  map -- which the loop with no mind has no origin for, and a mind at
  origin `none`, the default, does not have."""
  assert "origin" not in arm_flags("scripted")
  assert arm_flags("autonomous", "A0")["origin"] == "none"
  # ...and `none` means no map, so nothing can fire mid-errand there either
  from pluggybot.mind.events import origin_map
  assert origin_map("none", None) is None
