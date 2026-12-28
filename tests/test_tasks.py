"""Guards for the task model (issue #21).

The rules this file exists to hold down, in the order they matter:

  1. NOTHING PRICES ITS OWN WORK. A task names an evaluator and a reward-table
     row; what it PAYS is looked up from economy/rewards.json, and there is no
     field on a task that anybody can set to change it. This is issue #14's
     rule arriving from the direction a visitor and an LLM can both reach.
  2. A TASK IS CLOSED BY AN EVALUATOR. `resolve` takes a `scoring.Verdict` and
     nothing that merely looks like one.
  3. NOTHING SECRET REACHES THE WIRE OR THE MODEL.
  4. CHARGE PRIORITY IS NEVER OVERRIDDEN BY A CLAIMABLE TASK.

Everything else here -- persistence, expiry, the bounded board -- is
bookkeeping around those four.
"""

import dataclasses
import json

import pytest

from pluggybot import lifecycle as lc
from pluggybot.challenge import drawer
from pluggybot.economy import scoring
from pluggybot.mind.overseer import Menu
from pluggybot.economy.tasks import (
  KINDS, MAX_DESCRIPTION, MAX_OFFERED, Task, TaskBoard, kind_names,
)
from pluggybot.telemetry.protocol import TASK_SOURCES, TASK_STATES

TABLE = scoring.default_table()

#: A drawer pulled out and let go, as its grader measures it (#525), and
#: one left shut.
PULLED = {"mostM": 0.18, "fastestMS": 0.1, "tiltDeg": 2.0, "falls": 0,
          "outAtCallM": 0.17, "outM": 0.17, "holdS": drawer.HOLD_S, "elapsedS": 20.0,
          "limitS": 960.0, "touchedDuringHold": []}
SHUT = {**PULLED, "mostM": 0.0, "outAtCallM": 0.0, "outM": 0.0}
#: A chest opened and set down, its true catch beside: secret on its row.
LID_SET_DOWN = {"topDeg": 63.8, "downRadS": 0.51, "tiltDeg": 2.8, "falls": 0,
                "touchedDuringHold": [], "angleAtCallDeg": -0.2, "angleDeg": -0.2,
                "caught": True, "holdS": 5.0, "elapsedS": 40.0, "catchN": 3.77}


def board(**kw) -> TaskBoard:
  return TaskBoard(clock=lambda: "2026-08-23T00:00:00", **kw)


def offered(b: TaskBoard, **kw) -> Task:
  spec = {"kind": "open_drawer", "target": "drawer", "params": {"minutes": 16},
          "t": 0.0}
  spec.update(kw)
  task = b.offer(**spec)
  assert task is not None
  return task


# ---- the hard rules ----------------------------------------------------------


def test_a_task_cannot_carry_its_own_payout():
  """The whole reason a task names an evaluator instead of a number.

  A visitor creates tasks (issue #23) and an overseer will propose them; if
  the payout travelled with the task, either could set it. It is looked up
  from the table on every read instead, so re-pricing a job is a JSON edit
  and pricing one is impossible.
  """
  b = board()
  task = offered(b)
  assert task.reward(TABLE) == {"task": "open_drawer", "tier": "auto",
                                "base": TABLE["open_drawer"].base,
                                "bonus": TABLE["open_drawer"].bonus}
  # There is no points-in field to pass, and the one that exists is an
  # OUTPUT: it is zero until an evaluator closes the task.
  assert task.points == 0
  assert "reward" not in dataclasses.asdict(task)
  fields = {f.name for f in dataclasses.fields(Task)}
  assert "base" not in fields and "bonus" not in fields


def test_repricing_the_table_reprices_every_offered_task(tmp_path):
  """`reward` is derived, not stored -- and this is how you can tell. (A
  hand job's row is in the challenge set, so that is the file edited.)"""
  spec = json.loads(scoring.CHALLENGES_PATH.read_text())
  spec["tasks"]["open_drawer"]["base"] = 999
  path = tmp_path / "challenges.json"
  path.write_text(json.dumps(spec))
  cheap = board()
  task = offered(cheap)
  assert task.reward(TABLE)["base"] != 999
  assert task.reward(scoring.RewardTable.load(challenges=path))["base"] == 999


def test_a_task_that_cannot_be_judged_cannot_be_created(monkeypatch):
  """The unscoreable task is not refused at payout time -- it cannot exist.

  Guarded by removing the evaluator rather than by inventing a kind, because
  the failure this prevents is a real one: somebody adds a kind, forgets the
  evaluator, and the robot does the job and is paid by whatever the table
  happened to say.
  """
  monkeypatch.setitem(KINDS, "orphan", dataclasses.replace(
    KINDS["open_drawer"], name="orphan", task="no_such_evaluator"))
  with pytest.raises(ValueError, match="no evaluator"):
    Task.create("orphan", "drawer", task_id="t_0001")


def test_only_an_evaluator_can_close_a_task():
  """`resolve` is `Ledger.award`'s lock, on the other end of the same job."""
  b = board()
  task = offered(b)
  b.claim(task.id, t=1.0)
  lookalike = {"task": "open_drawer", "ok": True, "points": 20, "reason": "trust me"}
  with pytest.raises(TypeError, match="scoring.Verdict"):
    b.resolve(task.id, lookalike, t=2.0)
  # ...and the real thing works, and pays what the evaluator said.
  verdict = scoring.evaluate("open_drawer", PULLED, table=TABLE)
  closed = b.resolve(task.id, verdict, t=2.0)
  assert closed.state == "done"
  assert closed.points == verdict.points


def test_a_failed_job_is_failed_not_expired():
  """Three terminal states, and they are not interchangeable: `failed` is a
  job the robot tried and got wrong, `expired` is one nobody attempted. The
  website draws them differently and a person reads them differently."""
  b = board()
  task = offered(b)
  b.claim(task.id, t=1.0)
  b.resolve(task.id, scoring.evaluate("open_drawer", SHUT, table=TABLE), t=2.0)
  assert b[task.id].state == "failed"
  assert b[task.id].points == 0

  lapsed = offered(b, ttl=10.0)
  assert b.expire_due(50.0) == [b[lapsed.id]]
  assert b[lapsed.id].state == "expired"
  assert b[lapsed.id].verdict is None      # nobody judged it; nobody tried


def test_a_secret_reaches_neither_the_wire_nor_the_model():
  """The honesty rule, made structural rather than promised: a hand job's
  secret is the draw of its prop's hidden dynamics (#559), and a robot
  shown it would know the drawer's friction before it touched it."""
  b = board()
  task = offered(b, secret={"draw": 4817})
  assert task.secret == {"draw": 4817}
  blobs = [json.dumps(task.as_dict()), json.dumps(task.snapshot(TABLE)),
           json.dumps(task.as_context(0.0, 9.0, TABLE)),
           json.dumps(b.snapshot()), json.dumps(b.context(0.0, 9.0))]
  for blob in blobs:
    assert "4817" not in blob and '"secret"' not in blob


# ---- claimability, including the energy gate ---------------------------------


def test_a_task_that_costs_more_than_the_pack_is_not_claimable():
  """The reserve is only checked BETWEEN errands, so a job the robot cannot
  afford has to be refused before it is started, not during.

  The numbers are the ones that matter here. An `open_drawer` is priced at
  7.503 Wh -- MEASURED, economy/energy.json -- so a robot with 8 Wh to
  spend can take it and one with 7 cannot, which is the whole behaviour.

  ⚠ The board is given the world's energy table, because that is what
  production does (issue #15) and the price is per WORLD and per TARGET.
  """
  from pluggybot.economy.energy import load as load_energy
  b = board(energy=load_energy(lc.HUMANOID_HOME))
  task = offered(b)
  assert task.estimate_wh == pytest.approx(7.503)
  assert task.claimable(0.0, pack_wh=8.0)
  assert not task.claimable(0.0, pack_wh=7.0)
  assert b.claim(task.id, t=0.0, pack_wh=7.0) is None
  assert b[task.id].state == "offered"    # still on offer for a fuller robot
  assert b.claim(task.id, t=0.0, pack_wh=8.0) is not None


def test_every_kind_is_affordable_off_a_full_pack():
  """Every kind IS affordable off a full pack, or it could never be taken
  at all and offering it would be a lie about what the robot can do --
  priced PER WORLD (`TaskBoard.estimate_for`, issue #15), the kinds with no
  row of their own at the dearest one the world measured; each in every
  world that has something for it to be about (#559: the humanoids' hand
  jobs are their house's alone)."""
  from pluggybot.economy.energy import load as load_energy
  for world in (lc.HUMANOID_HOME,):
    cap = lc.world_config(world)["battery_wh"]
    board = TaskBoard(energy=load_energy(world))
    here = lc.world_targets(world, lc.board_book(world), procedures=True,
                            robots=("Pluggy", "Rowan"))
    for name, kind in KINDS.items():
      if kind.target_kind not in here:
        continue
      priced = board.estimate_for(name)
      if priced is None:
        priced = kind.estimate_wh
      assert priced <= cap * 0.9, f"{world}/{name}: {priced} Wh"


def test_a_lapsed_offer_cannot_be_claimed_and_a_taken_one_cannot_be_retaken():
  b = board()
  task = offered(b, ttl=10.0)
  assert b.claim(task.id, t=50.0) is None       # past its deadline
  fresh = offered(b, ttl=None)
  assert b.claim(fresh.id, t=1.0) is not None
  assert b.claim(fresh.id, t=2.0) is None       # somebody already has it


def test_expiry_only_touches_offers_never_work_in_progress():
  """A deadline is how long an OFFER stands. A job lapsing while a robot is
  at work on it would take the job out from under the work."""
  b = board()
  task = offered(b, ttl=10.0)
  b.claim(task.id, t=1.0)
  b.start(task.id, t=2.0)
  assert b[task.id].state == "active"
  assert b.expire_due(999.0) == []
  assert b[task.id].state == "active"


def test_claimable_is_oldest_first_and_deterministic():
  """A scripted policy that is not reproducible makes every mission test a
  different test (`Math.random`-shaped bugs, twice paid for in this repo).
  Oldest on the board's own count (#610): an offer made before a start-over
  is stamped on the clock before it, and is still the older."""
  b = board()
  a = offered(b, t=357_000.0)                            # before the start-over
  c = offered(b, kind="open_door", target="door", t=1.0)  # after it
  assert [t.id for t in b.claimable(10.0, 10.0)] == [a.id, c.id]


def test_the_boards_count_is_read_as_a_number_past_four_digits():
  """`Task.number` reads the id as the count it is: past t_9999 an id has
  five digits, and as text t_10000 sorts before t_9999."""
  b = board()
  b.seq = 9_998
  first, second = offered(b), offered(b, kind="open_door", target="door")
  assert (first.id, second.id) == ("t_9999", "t_10000")
  assert [t.id for t in b.claimable(10.0, 10.0)] == [first.id, second.id]


def test_held_jobs_claimed_at_one_instant_are_in_the_boards_count():
  """`held_by` is the order a robot took its jobs in, and a start-over's
  clamp gives every claim ahead of the board's last change that change's
  time (#602): tied, they are in the board's count, never the id as text."""
  b = board()
  b.seq = 9_998
  first, second = offered(b), offered(b, kind="open_door", target="door")
  for task in (first, second):
    assert b.claim(task.id, robot="r", t=5.0) is not None
  assert [t.id for t in b.held_by("r")] == [first.id, second.id]


# ---- the board is bounded ----------------------------------------------------


def test_the_offer_queue_is_capped():
  b = board()
  made = [b.offer("open_drawer", "drawer") for _ in range(MAX_OFFERED + 3)]
  assert made.count(None) == 3
  assert len(b.offered()) == MAX_OFFERED


def test_resolved_tasks_age_out_but_open_ones_never_do():
  """Dropping a job the robot might still do is a different event from that
  job lapsing, and only one of the two has an honest name on the wire."""
  b = board(max_tasks=3, max_offered=99)
  keep = offered(b, t=0.0)
  for i in range(6):
    task = offered(b, t=float(i))
    b.claim(task.id, t=float(i))
    b.resolve(task.id, scoring.evaluate("open_drawer", PULLED, table=TABLE),
              t=float(i))
  assert keep.id in b                     # never dropped: still on offer
  assert len(b) <= 3
  assert b.dropped >= 3
  assert b.stats()["dropped"] == b.dropped


def test_a_full_board_forgets_its_lowest_numbered_closed_task(tmp_path):
  """Oldest on the board's own count, never by its stamp (#610): by
  `resolvedT`, a task resolved on the clock before a start-over ranked as
  the newest, and every newer one was forgotten first -- t_0002, for more
  than 204,000 s from 11-03."""
  path = tmp_path / "tasks.json"
  b = board(path=path, max_tasks=3, max_offered=99)
  old = offered(b, t=356_727.0, ttl=900.0)
  b.expire_due(357_627.0)                 # lapsed, on the clock before
  again = board(path=path, max_tasks=3, max_offered=99)   # the world begun again at 0
  newer = [offered(again, t=t, ttl=5.0) for t in (10.0, 20.0)]
  again.expire_due(30.0)
  offered(again, t=40.0)                  # one more than the board holds
  assert old.id not in again
  assert all(t.id in again for t in newer)


# ---- persistence -------------------------------------------------------------


def test_a_task_outlives_a_restart(tmp_path):
  path = tmp_path / "tasks.json"
  b = board(path=path)
  standing = offered(b, ttl=100.0)
  finished = offered(b, kind="open_door", target="door", t=1.0)
  b.claim(finished.id, t=1.0)
  b.resolve(finished.id, scoring.evaluate("open_drawer", PULLED, table=TABLE),
            t=2.0)

  back = board(path=path)
  assert back[standing.id].state == "offered"
  # the deadline is what was LEFT at the last save (t=2.0), from the new
  # mission's 0 -- a deadline in the old clock could outlive every later
  # mission (the served world, 2026-09-22)
  assert back[standing.id].deadline == standing.deadline - 2.0
  assert back[standing.id].description == standing.description
  assert back[finished.id].state == "done"
  assert back[finished.id].points > 0
  # The counter, not the length: an id is never reused after a trim.
  assert back.next_id() != standing.id


def test_a_board_loaded_never_numbers_a_task_below_one_it_holds(tmp_path):
  """The board is ordered by its count (#610), so a file whose `seq` is
  behind its tasks' numbers (edited by hand, say) must not number the next
  one below them, where it would be the first forgotten."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  b.seq = 41
  for _ in range(3):
    offered(b)                            # t_0042 to t_0044
  doc = json.loads(path.read_text())
  path.write_text(json.dumps({**doc, "seq": 0}))
  assert offered(board(path=path)).id == "t_0045"


def _act_under_way(b: TaskBoard, t: float = 1.0) -> Task:
  """A job whose claim IS the act (#228), on disk as taken and under way:
  it happened or it did not, and a restart cannot tell which."""
  act = b.offer("take_points", "r2_pluggybot", params={"amount": 25}, t=0.0)
  b.claim(act.id, robot="pluggybot", t=t)
  b.start(act.id, t=t + 1.0)
  return act


def test_a_job_under_way_at_a_restart_is_still_its_robots(tmp_path):
  """The robot that took it is still that robot (issue #345): a procedure
  job `active` on disk comes back active and its robot's (the procedure is
  its to run and say done). Before #345 it came back `failed`, a job lost to
  the restart rather than to the work. An ACT still fails: it happened or it
  did not."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  task = offered(b)
  b.claim(task.id, robot="r2_pluggybot", t=1.0)
  b.start(task.id, t=2.0)
  act = _act_under_way(b)
  back = board(path=path)
  assert (back[task.id].state, back[task.id].claimed_by) == ("active", "r2_pluggybot")
  assert back[act.id].state == "failed"


def test_an_offer_keeps_the_life_it_had_left_across_a_restart(tmp_path):
  """A deadline is absolute sim time and every mission starts at 0. Measured
  on the deployed world (2026-09-22): an offer made at 3125 s of a 3600 s
  mission stood ~4700 s, and one made at 3606 s could never lapse -- and it
  held its target booked. On load the deadline is what was left at the last
  save, from 0; an older file with no `simTime` loads as it was."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  late = offered(b, ttl=720.0, t=3125.0)                     # deadline 3845
  last = offered(b, kind="open_door", target="door", ttl=720.0, t=3606.0)  # deadline 4326
  assert b.sim_t == 3606.0
  back = board(path=path)
  assert back[late.id].deadline == 239.0 and back[last.id].deadline == 720.0
  assert [t.id for t in back.expire_due(238.0)] == []
  assert [t.id for t in back.expire_due(239.0)] == [late.id]
  assert [t.id for t in back.expire_due(720.0)] == [last.id]
  # already overdue at the save: lapses at once, never a negative deadline
  b2 = board(path=tmp_path / "over.json")
  gone = offered(b2, ttl=10.0, t=0.0)
  offered(b2, kind="open_door", target="door", ttl=100.0, t=50.0)  # the save at 50
  assert board(path=tmp_path / "over.json")[gone.id].deadline == 0.0
  # an older build's file, no simTime: loaded as it was
  old = tmp_path / "old.json"
  was = offered(board(path=old), ttl=720.0, t=3125.0)
  doc = json.loads(old.read_text())
  del doc["simTime"]
  old.write_text(json.dumps(doc))
  assert board(path=old)[was.id].deadline == 3845.0


def test_a_held_claim_moves_with_the_clock_as_an_offers_deadline_does(tmp_path):
  """A held job's time counts from its claim (#602), so a start-over moves
  the claim as it moves an offer's deadline: by the last save's clock, and
  below 0 too, held before the save being held still. Only deadlines moved,
  and a claim stood in the old clock's future. A world that carries on keeps
  its claims as written."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  held = offered(b, t=900.0)                                     # 16 minutes
  b.claim(held.id, t=1000.0)
  b.start(held.id, t=1000.0)
  standing = offered(b, kind="open_door", target="door", ttl=900.0, t=1200.0)
  back = board(path=path)
  assert back[held.id].claimed_t == -200.0
  assert back[standing.id].deadline == 900.0
  assert not back[held.id].out_of_time(760.0) and back[held.id].out_of_time(761.0)
  assert board(path=path, rebase=False)[held.id].claimed_t == 1000.0


def test_a_claim_is_never_later_than_the_last_change_saved(tmp_path):
  """A claim is one of the board's saved changes, so none is later than the
  last (`simTime`). One that is was left on the old clock by a start-over
  that moved only deadlines: t_0004, taken on 10-31 before 11-01's
  start-over, read 227,000 s ahead of the clock on 11-03 and could never run
  out (#602). It is held from the last change saved: it was held by then."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  held = offered(b, kind="open_door", target="door")
  b.claim(held.id, t=358359.0)
  b.start(held.id, t=358359.0)
  doc = json.loads(path.read_text())
  doc["simTime"] = 103158.0                     # the clock since put back
  path.write_text(json.dumps(doc))
  back = board(path=path, rebase=False)
  assert back[held.id].claimed_t == 103158.0 and back[held.id].out_of_time(131000.0)
  assert board(path=path)[held.id].claimed_t == 0.0     # ...and from a start-over's 0


def test_a_start_over_dates_a_jobs_things_at_its_own_0(tmp_path):
  """A job's sentence says when its things were put back (#659), and a world
  that starts from its XML starts them at rest, an open job's set out as it
  begins (`HubLifecycle.restore_jobs`): the date is the new clock's 0, where
  the old one's stood 205,000 s ahead of the robot's. A world that carries
  on keeps it; a job that is over, and words a job was given, are never
  rewritten."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  standing = offered(b, ttl=3600.0, t=205338.0)
  held = offered(b, kind="open_door", target="door", ttl=3600.0, t=205400.0)
  b.claim(held.id, t=205500.0)
  b.start(held.id, t=205500.0)
  given = offered(b, kind="open_chest", target="chest", ttl=3600.0, t=205550.0,
                  description="Open the chest, as I say.")
  over = offered(b, kind="place_cube", target="cube", ttl=10.0, t=205600.0)
  assert [t.id for t in b.expire_due(205700.0)] == [over.id]
  back = board(path=path)
  for task in (standing, held):
    assert f"at t={task.created_t:.0f}, when" in task.description, task.kind
    assert back[task.id].description == task.description.replace(
      f"at t={task.created_t:.0f}, when", "at t=0, when"), task.kind
  assert back[given.id].description == "Open the chest, as I say."
  assert back[over.id].description == over.description
  assert board(path=path, rebase=False)[standing.id].description == standing.description


def test_a_start_over_on_its_saves_clock_keeps_the_boards_and_dates_its_things_there(tmp_path):
  """A start-over keeps the clock (#594): the world begun again at the
  refused save's `t`, the clock the board was written on, so its deadlines
  and claims stand as written -- rebased to a 0 the world no longer begins
  at, every offer lapsed at once and every held job ran out -- and its open
  jobs' things were set out as it began, at that second (#659). A claim
  made past the save, in a run that then died, is held from there: kept
  as written, it stood ahead of the clock (#667's review). A start-over
  after it dates the things again, whatever second they were dated at:
  matched only at the offer's, one at 0 next left them 2.4 million seconds
  ahead."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  standing = offered(b, ttl=3600.0, t=2375000.0)
  held = offered(b, kind="open_door", target="door", ttl=3600.0, t=2375100.0)
  b.claim(held.id, t=2375200.0)
  b.start(held.id, t=2375200.0)
  late = offered(b, kind="open_chest", target="chest", ttl=3600.0, t=2375340.0)
  b.claim(late.id, t=2375372.0)                    # past the save, then died

  back = board(path=path, rebase=False, start_over_t=2375322.0)
  assert back[standing.id].deadline == standing.deadline == 2378600.0
  assert back[held.id].claimed_t == 2375200.0
  assert back[late.id].claimed_t == 2375322.0
  assert not back[held.id].out_of_time(2375322.0)
  for task in (standing, held, late):
    assert back[task.id].description == task.description.replace(
      f"at t={task.created_t:.0f}, when", "at t=2375322, when"), task.kind
  back.save()
  again = board(path=path)                         # ...and over again, at 0
  for task in (standing, held, late):
    assert again[task.id].description == task.description.replace(
      f"at t={task.created_t:.0f}, when", "at t=0, when"), task.kind


def test_a_board_that_carries_on_keeps_its_last_change(tmp_path):
  """...and so every file this build writes keeps that: on a clock that
  carries on, the last change saved stays the last, though the world came
  back from a save before its board's (a crash's minute) and a change after
  it is stamped earlier. Read as 0, the change at 450 s became the last, and
  the next load held the claim made at 500 s from 450."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  held = offered(b, t=500.0)
  b.claim(held.id, t=500.0)
  back = board(path=path, rebase=False)
  assert back.sim_t == 500.0
  offered(back, kind="open_door", target="door", t=450.0)
  assert board(path=path, rebase=False)[held.id].claimed_t == 500.0


def test_a_held_job_says_what_is_left_of_the_time_it_gives(tmp_path):
  """`leftS` (#602): what is left of a held job's minutes from its claim,
  never below 0 -- and from a claim a start-over moved, still counting the
  time it was held before the save. A job that gives no time, or was never
  taken, has none to show."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  held = offered(b, t=900.0)                                     # 16 minutes
  b.claim(held.id, robot="pluggybot", t=1000.0)
  b.start(held.id, t=1000.0)
  assert b[held.id].left_s(1100.0) == 860.0 and b[held.id].left_s(9999.0) == 0.0
  assert b.held_context("pluggybot", 1100.0)[0]["leftS"] == 860.0
  assert b.held_context("r2_pluggybot", 1100.0) == []
  offered(b, kind="open_door", target="door", ttl=900.0, t=1200.0)  # the save at 1200
  assert board(path=path)[held.id].left_s(0.0) == 760.0
  act = b.offer("take_points", "r2_pluggybot", params={"amount": 25}, t=0.0)
  assert b[act.id].left_s(0.0) is None


def test_a_task_interrupted_by_a_restart_is_said_on_the_wire_once(tmp_path):
  """`load` runs before any hook exists, so a job a restart failed left no
  row: on the observatory the bench's one claim read `active` for five
  hours (2026-09-22). `announce_interrupted` emits the `task_resolved`
  each would have been, after the hooks are attached, and once."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  task = _act_under_way(b)
  back = board(path=path)
  assert [t.id for t in back.interrupted] == [task.id]
  heard = []
  back.on_event.append(heard.append)
  [said] = back.announce_interrupted(t=0.5)
  assert said.id == task.id and said.state == "failed"
  [msg] = heard
  assert msg["type"] == "task_resolved" and msg["state"] == "failed"
  assert msg["id"] == task.id and msg["points"] == 0
  assert msg["verdict"]["reason"] == "interrupted by a restart"
  assert msg["task"]["kind"] == task.kind
  assert back.announce_interrupted() == [] and len(heard) == 1
  assert board(path=path).interrupted == []                 # failed on disk now


def test_a_claim_survives_a_restart_and_an_acts_does_not(tmp_path):
  """A claim is still its robot's (issue #345): the lifecycle queues its
  errand again (`_resume_jobs`), and gives it back only if that robot is
  not in the new world (`release_absent`) -- which is what closed the day
  the served pair held a claim with nobody behind it (2026-09-17). Its
  secret stays with it. An act's claim is cleared, the act not done; a
  resolved job keeps its claims."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  task = offered(b, ttl=100.0, secret={"draw": 9})
  act = b.offer("take_points", "r2_pluggybot", params={"amount": 25}, t=0.0)
  done = offered(b, kind="open_door", target="door", t=1.0)
  b.claim(task.id, robot="r2_pluggybot", t=1.0)
  b.claim(act.id, robot="pluggybot", t=1.0)
  b.claim(done.id, t=1.0)
  b.resolve(done.id, scoring.evaluate("open_drawer", PULLED, table=TABLE), t=2.0)

  back = board(path=path)
  assert (back[task.id].state, back[task.id].claimed_by) == ("claimed", "r2_pluggybot")
  assert back[task.id].secret == {"draw": 9}
  t = back[act.id]
  assert t.state == "offered" and t.claimed_by == "" and t.claimed_t is None
  assert t.claimable(50.0)
  assert back[done.id].state == "done"
  # ...and one whose robot is not in this world goes back on offer
  gone = back.release_absent({"pluggybot"})
  assert {g.id for g in gone} == {task.id}
  assert back[task.id].claimable(50.0)
  assert back[task.id].deadline == task.deadline - 2.0      # rebased, see above


def test_a_hand_edited_state_file_cannot_re_point_a_task_at_a_richer_row(tmp_path):
  """`task` is re-derived from the KIND on load. The state file is world
  state in a mounted volume, so it is not a trusted document."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  task = offered(b, kind="take_points", target="r2_pluggybot", params={"amount": 25})
  doc = json.loads(path.read_text())
  doc["tasks"][0]["task"] = "open_chest"  # a take pays less than a chest
  doc["tasks"][0]["estimateWh"] = 3.0
  path.write_text(json.dumps(doc))
  back = board(path=path)
  assert back[task.id].task == "take"
  assert back[task.id].estimate_wh == KINDS["take_points"].estimate_wh


def test_a_newer_state_version_refuses_to_load(tmp_path):
  path = tmp_path / "tasks.json"
  path.write_text(json.dumps({"version": 99, "tasks": []}))
  with pytest.raises(ValueError, match="task state version"):
    board(path=path)


def test_a_row_of_a_kind_this_build_does_not_know_is_dropped_at_load(tmp_path):
  """The deployed volume's board outlives the kinds a build knows: the
  quadrupeds' jobs went with them (#559) and their rows stay in the file.
  Kept, the next save raised `KeyError` on the row's kind -- the served
  process's first offer after the upgrade -- so a row of an unknown kind is
  dropped as the board loads, counted, and the rest of the board kept."""
  path = tmp_path / "tasks.json"
  b = board(path=path)
  task = offered(b, kind="take_points", target="r2_pluggybot", params={"amount": 25})
  doc = json.loads(path.read_text())
  old = {**doc["tasks"][0], "id": "t_old", "kind": "draw_figure", "task": "draw",
         "target": "whiteboard_a", "state": "expired"}
  doc["tasks"].append(old)
  path.write_text(json.dumps(doc))
  back = board(path=path)
  assert set(back.tasks) == {task.id} and back.dropped == doc.get("dropped", 0) + 1
  back.save()                                    # ...and the board saves again
  assert [t["kind"] for t in json.loads(path.read_text())["tasks"]] == ["take_points"]


# ---- the vocabularies are a two-repo contract --------------------------------


def test_every_kind_names_a_real_evaluator_and_a_real_reward_row():
  for name, spec in KINDS.items():
    assert spec.name == name
    assert spec.task in scoring.EVALUATORS, name
    assert spec.task in TABLE, name
    assert spec.target_kind in ("board", "zone", "module", "world",
                                "challenge", "robot", "cage", "bench",
                                "chest", "drawer", "door", "cube", "table", "shelf",
                                "checkout"), name
    # a job whose claim is the act (issue #228) moves no body and is the
    # one kind honestly priced at nothing
    assert spec.estimate_wh > 0.0 or spec.discharge == "act", name


def test_the_state_and_source_vocabularies_cover_what_the_board_produces():
  b = board()
  assert set(kind_names()) == set(KINDS)
  assert set(b.stats()) >= set(TASK_STATES)
  for source in TASK_SOURCES:
    assert offered(b, source=source).source == source
  with pytest.raises(ValueError, match="unknown task source"):
    Task.create("open_drawer", "drawer", "t_x", source="the_ceo")


def test_a_description_from_a_stranger_is_cleaned_and_capped():
  """A task can be created by a visitor (issue #23), so its text is untrusted
  on exactly the terms a visitor's message is -- and cleaned by the same
  function, so the two can never disagree."""
  task = Task.create("open_drawer", "drawer", "t_1",
                     description="pull\nthe\rdrawer\x00 " + "x" * 1000)
  assert "\n" not in task.description and "\x00" not in task.description
  assert len(task.description) == MAX_DESCRIPTION


def test_no_jobs_sentence_is_cut_at_its_offer():
  """`Task.create` cuts a description at `MAX_DESCRIPTION` without a word
  (`clean`): #264 lost the house's offers' "say you are done" that way, and
  #659's clause would have cost the door, the chest and the table theirs.
  Read with each number wider than it will be for years: four digits of
  minutes, and eight of the clock, three years of the world's around the
  clock at real time (it read 216,306 on 11-08)."""
  for name, kind in KINDS.items():
    text = kind.describe("Rowan", {"minutes": 9999, "amount": 9999}, offered_t=99_999_999.0)
    assert len(text) <= MAX_DESCRIPTION, name


# ---- the events ---------------------------------------------------------------


def test_the_lifecycle_of_a_task_is_on_the_wire():
  seen = []
  b = board()
  b.on_event.append(seen.append)
  task = offered(b, kind="open_chest", target="chest")
  b.claim(task.id, t=1.0)
  b.start(task.id, t=2.0)
  b.resolve(task.id, scoring.evaluate("open_chest", LID_SET_DOWN, table=TABLE), t=3.0)
  assert [m["type"] for m in seen] == [
    "task_offered", "task_claimed", "task_claimed", "task_resolved"]
  assert [m.get("state") for m in seen[1:]] == ["claimed", "active", "done"]
  assert seen[0]["task"]["reward"]["base"] == TABLE["open_chest"].base
  assert seen[-1]["points"] == b[task.id].points > 0
  # The verdict on the wire is the REDACTED one -- `public_metrics`, the same
  # object the ledger publishes: the chest's catch is secret on its row.
  assert "catchN" not in json.dumps(seen[-1])


# ---- the overseer's end -------------------------------------------------------


def test_taking_a_task_that_is_not_on_offer_is_a_malformed_answer():
  """Unlike `respond_to`, which is dropped: there the action survives without
  it, and here the id IS the action."""
  menu = Menu(boards=("whiteboard_a",))
  raw = {"action": "take_task", "reason": "", "board": "", "program": "",
         "zone": "", "note": "", "respond_to": "", "outcome": "", "reply": "",
         "task": "t_9999"}
  with pytest.raises(ValueError, match="not on offer"):
    menu.validate(raw, offered=("t_0001",))
  ok = menu.validate(raw, offered=("t_9999",))
  assert ok.action == "take_task" and ok.task == "t_9999"


def test_the_schema_does_not_change_when_the_board_does():
  """The task id is a free string, not an enum, for the reason `respond_to`
  is: the offers change every call, and a schema that changes every call
  misses the server-side compilation cache and buys nothing."""
  menu = Menu(boards=("whiteboard_a",))
  assert json.dumps(menu.schema()) == json.dumps(menu.schema())
  assert menu.schema()["properties"]["task"] == {"type": "string"}
  assert "take_task" in menu.schema()["properties"]["action"]["enum"]


def test_the_overseer_sees_what_a_job_pays_but_not_what_it_is_worth_deciding():
  """`as_context` answers the affordability question in code. "Can I pay for
  this" is arithmetic with a right answer, and nothing is gained by asking a
  language model to do it."""
  b = board()
  task = offered(b, ttl=100.0)
  ctx = b.context(now=10.0, pack_wh=0.2)
  assert ctx == []                        # unaffordable ones are not shown
  ctx = b.context(now=10.0, pack_wh=20.0)
  assert ctx[0]["id"] == task.id
  assert ctx[0]["claimable"] is True
  assert ctx[0]["pays"] == TABLE["open_drawer"].base + TABLE["open_drawer"].bonus
  assert ctx[0]["expiresInS"] == pytest.approx(90.0)



