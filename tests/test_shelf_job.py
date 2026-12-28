"""The shop's shelf stocked as a JOB (issue #736's stage 1, offered on Ben's
word of 11-30): the stock compiled put away into a house that has it
(`home.store`; the served house since), an offer of `stock_shelf` setting it out at its draw, its
labels the offer's words, watched from the claim and graded after `done`
against those labels -- each rule pinned on a stub whose world is the shop's
shelf alone (`StubBody`), nothing flown. Our reference flown as the job is
`scripts/solve.py --feature shelf`'s.
"""

import math
import re

import mujoco
import numpy as np
import pytest

from pluggybot.activity import dishware as dw
from pluggybot.activity import stock as st
from pluggybot.activity.base import ActivitySet
from pluggybot.body import STUB_WORLD, StubBody
from pluggybot.economy.ledger import Ledger
from pluggybot.economy.scoring import default_table
from pluggybot.economy.tasks import HAND_MINUTES, KINDS, MAX_DESCRIPTION, Task, TaskBoard
from pluggybot.evaluation import counter as ct
from pluggybot.home import jobs, store
from pluggybot.home import world as hw
from pluggybot.lifecycle import (CHECK_S, HUMANOID_HOME, NOT_SET_OUT, HubLifecycle,
                                 task_producer, world_config)
from pluggybot.mind import overseer as ov
from pluggybot.mind.thoughts import HISTORY


class _Mind:
  """A mind as the claim reads one: a library, and nothing that decides."""
  event_map = None
  pending = None
  interrupt_pending = None
  can_escalate = False
  spend = None
  library = object()
  decisions: list = []
  model, backend = "none", "stub"
  reasoning_effort = None


def _shelf_world():
  """The stub's floor with the shop's shelf on it as the house draws it and
  the stock put away (`store.attach`), compiled."""
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  name, cx, cy, length, depth, yaw, double = next(s for s in hw.SHELVES if s[0] == store.SHELF)
  body = spec.worldbody.add_body(name=name, pos=[cx, cy, 0.0],
                                 quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
  for s, c, hh in hw.shelf_geoms(length, depth, double):
    body.add_geom(name=f"{name}_{s}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), size=list(hh))
  store.attach(spec, ct.stock_set_out(0))
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data


def _life(tmp_path):
  model, data = _shelf_world()
  body = StubBody(model, data, grid_bounds=(19.0, -25.0, 25.0, -17.0))
  life = HubLifecycle(model, data, realtime=False, world=HUMANOID_HOME, body=body,
                      battery_wh=world_config(HUMANOID_HOME)["hosting_battery_wh"],
                      tasks=TaskBoard(path=str(tmp_path / "tasks.json")),
                      ledger=Ledger(path=str(tmp_path / "ledger.json")), overseer=_Mind())
  acts = ActivitySet(store.activities(model, data))
  body.step_hooks.append(acts.step_hook(model, data))
  life.activities = acts
  life.tasks.seq = max(life.tasks.seq, 5)
  return life


def _offer(life):
  """The shelf's job offered as the cadence offers it (`TaskProducer._build`:
  its draw's labels filled in by the producer, `home.jobs.words`)."""
  maker = task_producer(life.tasks, HUMANOID_HOME, procedures=True)
  made, secret = maker._build("stock_shelf", store.SHELF)
  return life.tasks.offer("stock_shelf", store.SHELF, params=made, secret=secret,
                          ttl=3000.0, t=float(life.data.time))


def _at(life, name: str) -> np.ndarray:
  return dw._placed_at(life.model, life.data, life.model.body(name).id)


def _grade(life, task_id: str) -> dict:
  life._done(ov.Decision(action="idle", reason="", done=task_id))
  life.body.run(life._grade_routine())
  return dict(life.tasks.get(task_id).verdict or {})


def _stock(life, slots: dict) -> None:
  """Each product at rest over the label `slots` names, its front 5 cm
  behind the board's edge, facing the aisle."""
  front = {"candle": st.CANDLE_R, "frame": st.PANEL[0]}
  for p, label in slots.items():
    x, y = store.to_world(store.label_along(label), -0.05 - front[p])
    dw._pose(life.model, life.data, life.model.body(p).id,
             (x, y, store.board_top(st.BOARD_OF[label])), dw._yaw_quat(store.facing_in()))
  mujoco.mj_forward(life.model, life.data)


def test_an_offer_sets_the_stock_out_at_its_draw_and_a_settled_job_puts_it_away(tmp_path):
  """Its sentence names its draw's labels as the producer builds the offer
  (round 1 of the review: filled by `job_routine` alone, a cadence's offer
  would have read "over label , the frame over label ,")."""
  life = _life(tmp_path)
  assert store.away(life.model, life.data, store.SHELF), "compiled put away"
  task = _offer(life)
  k = task.secret["draw"]
  so, load = ct.stock_set_out(k), st.draw(k)
  # ...its sentence names its draw's labels, says when, within the cap
  assert f"label {so.slots['candle']}" in task.description
  assert f"label {so.slots['frame']}" in task.description
  assert "These were set out at t=" in task.description
  for p, (x, y, _) in so.products.items():
    assert _at(life, p)[:2] == pytest.approx((x, y)), p
    assert life.model.body_mass[life.model.body(p).id] == pytest.approx(getattr(load, f"{p}_kg"))
  act = life._target_activity(store.SHELF)
  assert act.slots == so.slots, "the activity knows its draw's labels"
  assert life._claim_task(task.id)
  life.tasks.resolve(task.id, _verdict(), t=float(life.data.time))
  life.data.time = max(float(life.data.time), life._next_task_check) + CHECK_S
  life._task_step()
  assert store.away(life.model, life.data, store.SHELF), "settled, put away"


def _verdict():
  from pluggybot.economy.scoring import evaluate
  return evaluate("stock_shelf", {})


def _with_a_leg(x: float, y: float, z: float, half: float = 0.05):
  """The shelf's world with a robot's part in it -- a box on a free joint,
  `half` m round, its middle at (x, y, z) -- and the part's geom."""
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  name, cx, cy, length, depth, yaw, double = next(s for s in hw.SHELVES if s[0] == store.SHELF)
  shelf = spec.worldbody.add_body(name=name, pos=[cx, cy, 0.0],
                                  quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
  for s, c, hh in hw.shelf_geoms(length, depth, double):
    shelf.add_geom(name=f"{name}_{s}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), size=list(hh))
  leg = spec.worldbody.add_body(name="leg", pos=[x, y, z])
  leg.add_freejoint()
  leg.add_geom(name="leg_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, half])
  store.attach(spec, ct.stock_set_out(0))
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data, {model.geom("leg_geom").id}


def test_a_robot_standing_where_the_cart_goes_is_in_the_way():
  """Put away, the cart touches nothing (`touched_by` reads contacts alone),
  so an offer would set it down inside a robot standing where it goes, and
  the cart is a mocap box on the aisle's floor (#736's offering, its
  review): a part whose bounding sphere comes within `CLEAR_M` of the box
  the cart and its stock stand in is in the way; beside it, or over the
  stock, it is not. A torso's sphere (0.23 m) reaches in from a middle 0.20
  m off the footprint, which a rule on middles alone, 0.15 m off, let
  through (round 2); and a hand's part over the cart's top but under its
  stock's (`store.STOCK_TOP`), which a box up to the cart's top let through
  (round 3)."""
  x, y, yaw = store.cart_place()
  along = np.array([math.cos(yaw), math.sin(yaw)])
  across = np.array([-along[1], along[0]])
  hx, hy = st.CART_HALF
  leg = 0.05 * math.sqrt(3.0)                     # a 0.05 m box's bounding sphere
  near = leg + store.CLEAR_M
  for at, z, half, inside in (((0.0, 0.0), 0.3, 0.05, True),
                              ((hx + near - 0.01, 0.0), 0.3, 0.05, True),
                              ((0.0, hy + near - 0.01), 0.1, 0.05, True),
                              ((hx + near + 0.02, 0.0), 0.3, 0.05, False),
                              ((0.0, hy + near + 0.02), 0.3, 0.05, False),
                              ((0.0, 0.0), st.CART_TOP + near + 0.02, 0.05, True),
                              ((0.0, 0.0), store.STOCK_TOP + near + 0.02, 0.05, False),
                              ((hx + 0.20, 0.0), 0.9, 0.13, True)):
    px, py = np.array([x, y]) + at[0] * along + at[1] * across
    model, data, part = _with_a_leg(float(px), float(py), z, half)
    assert store.away(model, data, store.SHELF), "put away, as an offer finds it"
    assert not store.touched_by(model, data, store.SHELF, part), (at, z, "contacts read nothing")
    assert store.in_the_way(model, data, store.SHELF, part) == inside, (at, z, half)
  assert not store.in_the_way(model, data, store.SHELF, set()), "no robot, nothing in the way"


def test_no_shelf_offer_sets_the_cart_down_where_a_robot_stands(tmp_path, monkeypatch):
  """The offer's gate (`_unoffered_props`, the producer's `busy`): no
  `stock_shelf` offer lands while a robot stands where the cart goes
  (`store.in_the_way`); out of the way, it is offered and set out. The
  put-away is never held for it: taking the cart away moves it off a robot,
  never onto one."""
  from pluggybot.economy.cadence import Cadence
  life = _life(tmp_path)
  life.producer = task_producer(life.tasks, HUMANOID_HOME, procedures=True,
                                cadence=Cadence._build(HUMANOID_HOME, {"kinds": {"stock_shelf": {}}},
                                                       None))
  standing = {"on": True}
  monkeypatch.setattr(store, "in_the_way", lambda *a: standing["on"])

  def shelves() -> list:
    for _ in range(8):
      life.data.time += 600.0
      life._task_step()
      offered = [t for t in life.tasks.tasks.values() if t.kind == "stock_shelf"]
      if offered:
        return offered
    return []
  assert shelves() == []
  standing["on"] = False
  [task] = shelves()
  assert not store.away(life.model, life.data, store.SHELF), "out of the way, offered and set out"
  # ...settled with a robot standing by the cart: put away all the same
  standing["on"] = True
  life.tasks.resolve(task.id, _verdict(), t=float(life.data.time))
  life.data.time = max(float(life.data.time), life._next_task_check) + CHECK_S
  life._task_step()
  assert store.away(life.model, life.data, store.SHELF), "put away, never held for the way"


def test_a_restart_puts_the_stock_away_where_a_robot_stands_and_sets_it_out_once_it_moves(
    tmp_path, monkeypatch):
  """A restart's set-out of an offer the saved world never saw, held back
  where a robot stands in the way, in a restart's own order: the board's
  open offer set out (`restore_jobs`, in `begin`), the save's places put
  back (`continuation.put_physics`), then `set_out_unseen` -- the stock put
  away there, under the floor with its contacts off and its weight held,
  and set out for its offer by the sweep once nothing stands there; and so
  again for a save taken while it waits, which saw the offer (round 3:
  `restore_jobs` had switched the stock live before the save's places came
  back, and it lay under the floor live, never put away nor set out)."""
  from pluggybot import continuation
  life = _life(tmp_path)
  standing = {"on": True}
  monkeypatch.setattr(store, "in_the_way", lambda *a: standing["on"])
  m, d = life.model, life.data

  def restarted(seen) -> list:
    life.restore_jobs()
    continuation.put_physics(m, d, *saved)
    return life.set_out_unseen(seen)

  def put_away() -> None:
    assert store.away(m, d, store.SHELF), "put away, as `away` reads it"
    for name in st.BODIES:
      b = m.body(name).id
      geoms = range(int(m.body_geomadr[b]), int(m.body_geomadr[b] + m.body_geomnum[b]))
      assert not any(m.geom_contype[g] or m.geom_conaffinity[g] for g in geoms), name
    assert all(m.body_gravcomp[m.body(p).id] == 1.0 for p in st.PRODUCTS), "weight held"

  def swept() -> None:
    life.data.time = max(float(life.data.time), life._next_task_check) + CHECK_S
    life._task_step()

  saved = continuation.physics(m, d)            # ...the stock put away, the offer after it
  task = _offer(life)
  assert restarted(task.number - 1) == []
  put_away()
  swept()
  put_away()
  saved = continuation.physics(m, d)            # ...a save taken while it waits
  assert restarted(task.number) == []
  put_away()
  standing["on"] = False
  swept()
  assert not store.away(m, d, store.SHELF), "set out once it moved"
  so = ct.stock_set_out(task.secret["draw"])
  for p, (x, y, _) in so.products.items():
    assert _at(life, p)[:2] == pytest.approx((x, y)), p


def test_an_offer_a_restart_holds_back_is_shown_to_nobody_and_taken_by_nobody_until_set_out(
    tmp_path, monkeypatch):
  """#802 (why: Webserver.md, "A restart is a continuation"): while a restart
  holds an open offer's set-out back for a robot standing where its things
  go (`set_out_unseen`), no robot is shown it (`shown_offers`) and a take of
  it is refused, said in History (`_no_take`); once nothing stands there the
  sweep sets the stock out (`_set_out_held_back`), and the offer is shown
  and taken as any other. In a restart's own order: the save, the offer,
  `restore_jobs`, the save's places, `set_out_unseen`."""
  from pluggybot import continuation
  from pluggybot.lifecycle import HELD_BACK, shown_offers
  from pluggybot.mind.thoughts import HISTORY
  life = _life(tmp_path)
  standing = {"on": True}
  monkeypatch.setattr(store, "in_the_way", lambda *a: standing["on"])
  m, d = life.model, life.data
  saved = continuation.physics(m, d)            # ...the stock put away, the offer after it
  task = _offer(life)
  life.restore_jobs()
  continuation.put_physics(m, d, *saved)
  assert life.set_out_unseen(task.number - 1) == []
  assert store.away(m, d, store.SHELF), "premise: held back, put away"

  def shown() -> list[str]:
    return [o["id"] for o in shown_offers(life)]

  def swept() -> None:
    life.data.time = max(float(life.data.time), life._next_task_check) + CHECK_S
    life._task_step()

  for _ in range(3):                              # ...however long it stands there
    assert task.id not in shown(), "shown while its stock lies under the floor"
    assert not life._claim_task(task.id), "taken while its stock lies under the floor"
    swept()
    assert store.away(m, d, store.SHELF)
  assert life.tasks.get(task.id).state == "offered" and not life.claimed
  said = [ln for ln in life.thoughts.texts[HISTORY].splitlines() if "could not take" in ln]
  assert len(said) == 3 and all(f"{task.id} (stock_shelf): {HELD_BACK}" in ln for ln in said)
  standing["on"] = False
  swept()
  assert not store.away(m, d, store.SHELF), "set out once it moved"
  assert _told(life, task) == [], "an offer has no holder to tell"
  assert task.id in shown() and life._claim_task(task.id), "then shown and taken"




def _minded(life) -> None:
  """A mind whose context can be built (`overseer_context`): no eye, a
  library over the house."""
  from pluggybot.lifecycle import world_facts
  from pluggybot.procedure import library as lib
  life.overseer.menu = None
  life.overseer.library = lib.Library(world_facts(HUMANOID_HOME))


def _taken_then_held_back(life, monkeypatch, holder=None):
  """#802's held half, in a restart's own order: the world saved with the
  stock put away, the shelf's job offered and TAKEN after that save (by
  `holder`, `life` by default), the run then ending with nothing saved;
  restored with a robot standing where the cart goes, as at the save -- the
  board's open job set out (`restore_jobs`), the save's places put back,
  then `set_out_unseen`, which holds the set-out back and puts the stock
  away. The job, and the switch that stands a robot in the cart's box."""
  from pluggybot import continuation
  holder = life if holder is None else holder
  way = {"on": False}
  monkeypatch.setattr(store, "in_the_way", lambda *a: way["on"])
  m, d = life.model, life.data
  saved = continuation.physics(m, d)            # ...the stock put away, the offer after it
  task = _offer(life)
  assert holder._claim_task(task.id), "taken before the world stopped"
  way["on"] = True
  life.restore_jobs()
  continuation.put_physics(m, d, *saved)
  assert life.set_out_unseen(task.number - 1) == []
  assert store.away(m, d, store.SHELF), "premise: held back, put away"
  return task, way


def _told(life, task) -> list[str]:
  """What `life`'s History says of `task`'s things, unstamped."""
  job = f"the things of the job {task.id} ({task.kind}) are "
  return [ln.split("] ", 1)[1] for ln in life.thoughts.texts[HISTORY].splitlines()
          if job in ln]


def _swept(life) -> None:
  life.data.time = max(float(life.data.time), life._next_task_check) + CHECK_S
  life._task_step()


def test_a_job_taken_before_a_restart_that_holds_its_things_back_tells_its_holder(
    tmp_path, monkeypatch):
  """#802's held half (why: Webserver.md, "A restart is a continuation"): a
  job taken between the world's last save and an end that saved nothing, a
  robot standing where its things go at that save. Restored, they are put
  away while its claim stands (`set_out_unseen`), its sentence saying they
  were set out: its holder is told so as its day takes the job up again
  (`_resume_jobs`), and its `heldTasks` entry says so (`heldBack`) for as
  long as they are not set out; once nothing stands there, the sweep sets
  them out (`_set_out_held_back`), and its holder is told that, once."""
  from pluggybot.lifecycle import overseer_context
  life = _life(tmp_path)
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  job = f"the things of the job {task.id} (stock_shelf) are "

  def held() -> dict:
    [entry] = overseer_context(life)["heldTasks"]
    assert entry["id"] == task.id
    return entry

  assert _told(life, task) == [job + NOT_SET_OUT], "its holder told nothing of its things"
  lines = life.thoughts.texts[HISTORY].splitlines()
  mine = [i for i, ln in enumerate(lines) if f"the job {task.id} (stock_shelf) is still mine" in ln]
  assert mine and job + NOT_SET_OUT in lines[mine[-1] + 1], "said as the job is taken up again"
  assert held().get("heldBack") == "its things are " + NOT_SET_OUT, \
    "its entry says nothing of it, its sentence saying they were set out"
  for _ in range(3):                              # ...however long a robot stands there
    _swept(life)
    assert store.away(life.model, life.data, store.SHELF)
  assert _told(life, task) == [job + NOT_SET_OUT] and "heldBack" in held()
  way["on"] = False
  _swept(life)
  assert not store.away(life.model, life.data, store.SHELF), "set out once it moved"
  assert _told(life, task) == [job + NOT_SET_OUT, job + "set out now"], "never told they came out"
  assert "heldBack" not in held()
  _swept(life)
  assert len(_told(life, task)) == 2, "told once"


def test_the_holder_alone_is_told_in_its_own_history_whichever_robot_sweeps(
    tmp_path, monkeypatch):
  """...on a pair: the world's sweep is the first robot's (its activities),
  the job the second's. The second is told, in its own History, as its own
  day takes the job up and at the set-out the first's sweep makes; the first
  hears nothing of a job it does not hold; only the holder's `heldTasks`
  says its things are held back."""
  from pluggybot.lifecycle import overseer_context
  from pluggybot.robot import SECOND
  luca = _life(tmp_path)
  body = StubBody(luca.model, luca.data, handle=SECOND, grid_bounds=(19.0, -25.0, 25.0, -17.0))
  rowan = HubLifecycle(luca.model, luca.data, realtime=False, world=HUMANOID_HOME, body=body,
                       battery_wh=world_config(HUMANOID_HOME)["hosting_battery_wh"],
                       tasks=luca.tasks, ledger=luca.ledger, overseer=_Mind(), handle=SECOND)
  luca.peers, rowan.peers = [rowan], [luca]
  _minded(luca)
  _minded(rowan)
  task, way = _taken_then_held_back(luca, monkeypatch, holder=rowan)
  luca._resume_jobs(None)
  rowan._resume_jobs(None)
  assert _told(rowan, task) == [f"the things of the job {task.id} (stock_shelf) are {NOT_SET_OUT}"]
  assert _told(luca, task) == []
  assert [h.get("heldBack") for h in overseer_context(rowan)["heldTasks"]] == [
    "its things are " + NOT_SET_OUT]
  assert "heldTasks" not in overseer_context(luca)
  way["on"] = False
  _swept(luca)
  assert not store.away(luca.model, luca.data, store.SHELF), "set out once nobody stands there"
  assert _told(rowan, task)[1:] == [f"the things of the job {task.id} (stock_shelf) are set out now"]
  assert _told(luca, task) == []
  assert "heldBack" not in overseer_context(rowan)["heldTasks"][0]


def test_a_second_restart_while_held_back_tells_the_holder_again_or_that_they_are_out(
    tmp_path, monkeypatch):
  """...and a save taken while they are held back, which keeps them put away
  (`placed_away`): restored with a robot still where they go, they are held
  back again and its holder told again as its day takes the job up;
  restored with nobody there, they are set out as the world comes back
  (`set_out_unseen`), and its holder is told they are out, and never again
  that they are not."""
  from pluggybot import continuation
  life = _life(tmp_path)
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  m, d = life.model, life.data
  job = f"the things of the job {task.id} (stock_shelf) are "
  saved = continuation.physics(m, d)            # ...a save taken while it waits

  def restarted() -> None:
    life.restore_jobs()
    continuation.put_physics(m, d, *saved)
    life.set_out_unseen(task.number)
    life._resume_jobs(None)

  restarted()
  assert store.away(m, d, store.SHELF)
  assert _told(life, task) == [job + NOT_SET_OUT] * 2, "held back again, and not told so"
  way["on"] = False
  restarted()
  assert not store.away(m, d, store.SHELF), "set out as the world came back"
  assert _told(life, task) == [job + NOT_SET_OUT] * 2 + [job + "set out now"]


def test_a_job_whose_things_a_restart_sets_out_tells_its_holder_nothing_new(tmp_path, monkeypatch):
  """...and a restart that sets a held job's things out as the world comes
  back, nobody standing where they go (`set_out_unseen`): they are where its
  sentence says, as its holder last knew them, and it hears nothing new."""
  from pluggybot import continuation
  from pluggybot.lifecycle import overseer_context
  life = _life(tmp_path)
  _minded(life)
  monkeypatch.setattr(store, "in_the_way", lambda *a: False)
  m, d = life.model, life.data
  saved = continuation.physics(m, d)            # ...the stock put away, the offer after it
  task = _offer(life)
  assert life._claim_task(task.id)
  life.restore_jobs()
  continuation.put_physics(m, d, *saved)
  assert life.set_out_unseen(task.number - 1) == [store.SHELF]
  life._resume_jobs(None)
  assert not store.away(m, d, store.SHELF)
  assert _told(life, task) == []
  assert "heldBack" not in overseer_context(life)["heldTasks"][0]


def test_a_holder_is_told_its_things_are_out_only_where_its_history_last_said_they_were_not(
    tmp_path, monkeypatch):
  """...what a holder was told is its History (`_told_held_back`), which
  outlives a restart and a start-over: things set out since it was told they
  were not -- here by a start-over's `restore_jobs`, nobody standing there --
  are told as its day takes the job up, after its "still mine", and once; a
  holder never told they were held back (the sweep came first) is told
  nothing when they come out. A new generation (a true death, which also
  fails its jobs) reads none of the old one's rows: the known limit."""
  life = _life(tmp_path)
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  way["on"] = False
  _swept(life)                                    # ...before its day took the job up
  assert not store.away(life.model, life.data, store.SHELF) and _told(life, task) == []

  (tmp_path / "b").mkdir()
  life = _life(tmp_path / "b")
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  job = f"the things of the job {task.id} (stock_shelf) are "
  way["on"] = False
  life.restore_jobs()                             # ...a start-over: its world from XML, set out
  assert not store.away(life.model, life.data, store.SHELF)
  life._resume_jobs(None)
  lines = life.thoughts.texts[HISTORY].splitlines()
  assert job + "set out now" in lines[-1] and "is still mine" in lines[-2], lines[-2:]
  assert _told(life, task) == [job + NOT_SET_OUT, job + "set out now"]
  life._resume_jobs(None)
  assert len(_told(life, task)) == 2, "told once"
  life._remember("I told Rowan: " + job + NOT_SET_OUT)
  assert not life._told_held_back(task), "a line quoting it is no telling"
  life._remember(job + NOT_SET_OUT)
  life._remember("I told Rowan: " + job + "set out now")
  life._remember("Rowan told me: " + job + NOT_SET_OUT)
  assert life._told_held_back(task), "...nor does a quote hide one"
  life.thoughts.records.archive(life.thoughts.robot)
  assert not life._told_held_back(task), "a new generation reads none of the old one's rows"


def test_a_holders_lines_are_read_back_in_the_words_they_are_written_in(tmp_path, monkeypatch):
  """...the words `NOT_SET_OUT` and `SET_OUT_NOW` hold when they are written
  (`_things_line`): a word changed at a release is written and read back
  alike, and never looked for in the old words."""
  import pluggybot.lifecycle as lifecycle
  monkeypatch.setattr(lifecycle, "NOT_SET_OUT", "still away, a robot standing in their place")
  monkeypatch.setattr(lifecycle, "SET_OUT_NOW", "out again")
  life = _life(tmp_path)
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  job = f"the things of the job {task.id} (stock_shelf) are "
  assert _told(life, task) == [job + "still away, a robot standing in their place"]
  way["on"] = False
  _swept(life)
  assert _told(life, task) == [job + "still away, a robot standing in their place", job + "out again"]


def test_things_this_world_cannot_set_out_are_never_held_back(tmp_path, monkeypatch):
  """...and things this world has not to set out (`_sets_out`: a set-out's
  own world, compiled without them) are never set out, so no robot holds
  them back: `_held_back` reads False, and the holder is told nothing of a
  robot standing where they go, in History or in its `heldTasks`; and a
  holder told they were not set out is never told they are out by a
  restart into such a world, which leaves them away (review round 2)."""
  from pluggybot.lifecycle import overseer_context
  life = _life(tmp_path)
  _minded(life)
  task, _ = _taken_then_held_back(life, monkeypatch)
  monkeypatch.setattr(life, "_sets_out", lambda area, kind: False)
  assert not life._held_back(task)
  life._resume_jobs(None)
  assert _told(life, task) == []
  assert "heldBack" not in overseer_context(life)["heldTasks"][0]

  (tmp_path / "b").mkdir()
  life = _life(tmp_path / "b")
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  monkeypatch.setattr(life, "_sets_out", lambda area, kind: False)
  way["on"] = False
  life._resume_jobs(None)                         # ...the next restart's, its world without them
  assert store.away(life.model, life.data, store.SHELF)
  assert _told(life, task) == [f"the things of the job {task.id} (stock_shelf) are {NOT_SET_OUT}"]


def test_a_held_back_job_its_holder_no_longer_works_is_told_nothing_more(tmp_path, monkeypatch):
  """...and the paths that end a job while its things are held back, or put
  it out of its holder's `heldTasks`: out of time as its day takes it up at
  the restart (run out, never "still mine" nor held back); out of time while
  they are held back (run out: they stay put away, and nobody is told they
  came out); and a job its holder's fall ended, in that fall's hold (#701:
  out of its `heldTasks`, never told its things came out)."""
  life = _life(tmp_path)
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life.data.time += task.limit_s + 1.0           # ...its minutes up as the world came back
  life._resume_jobs(None)
  assert life.tasks.get(task.id).state == "failed" and _told(life, task) == []
  assert not any(f"the job {task.id} (stock_shelf) is still mine" in ln
                 for ln in life.thoughts.texts[HISTORY].splitlines())
  way["on"] = False
  _swept(life)
  assert store.away(life.model, life.data, store.SHELF), "no job holds it: left put away"
  assert _told(life, task) == []

  (tmp_path / "b").mkdir()
  life = _life(tmp_path / "b")                    # ...its minutes up while held back
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  life.data.time += task.limit_s + 1.0
  life._day_over = True                           # ...the seam runs it out (#654)
  _swept(life)
  assert life.tasks.get(task.id).state == "failed"
  way["on"] = False
  _swept(life)
  assert store.away(life.model, life.data, store.SHELF)
  assert _told(life, task) == [f"the things of the job {task.id} (stock_shelf) are {NOT_SET_OUT}"]

  (tmp_path / "c").mkdir()
  life = _life(tmp_path / "c")                    # ...a fall ended it, in its hold
  _minded(life)
  task, way = _taken_then_held_back(life, monkeypatch)
  life._resume_jobs(None)
  monkeypatch.setattr(life, "_fell_holding", lambda task_id: task_id == task.id)
  way["on"] = False
  _swept(life)
  assert _told(life, task) == [f"the things of the job {task.id} (stock_shelf) are {NOT_SET_OUT}"]

  from pluggybot import continuation
  for path in ("d", "e"):         # ...set out as the world came back from a save taken while held
    (tmp_path / path).mkdir()     # back, its minutes up (d) or its fall kept (e): never told so
    life = _life(tmp_path / path)
    _minded(life)
    task, way = _taken_then_held_back(life, monkeypatch)
    life._resume_jobs(None)
    saved = continuation.physics(life.model, life.data)
    way["on"] = False
    life.restore_jobs()
    continuation.put_physics(life.model, life.data, *saved)
    if path == "d":
      life.data.time += task.limit_s + 1.0
    else:
      monkeypatch.setattr(life, "_fell_holding", lambda task_id, t=task: task_id == t.id)
    assert life.set_out_unseen(task.number) == [store.SHELF]
    life._resume_jobs(None)
    assert _told(life, task) == [f"the things of the job {task.id} (stock_shelf) are {NOT_SET_OUT}"]


def test_the_shelf_stocked_over_its_draws_labels_passes_and_is_paid_for_its_time(tmp_path):
  """The grade on the seam reads the products against the labels its OWN
  draw names (the activity's, `_hands_measured`'s `slots`): stocked over
  them it passes and is paid for its time, as the table's place is (Ben's
  call of 11-30: 90 for 16 minutes, times its minutes over 16); over the two
  swapped it does not."""
  life = _life(tmp_path)
  task = _offer(life)
  slots = ct.stock_set_out(task.secret["draw"]).slots
  assert life._claim_task(task.id)
  _stock(life, slots)
  verdict = _grade(life, task.id)
  assert verdict["ok"], verdict["reason"]
  pay = default_table()["stock_shelf"].base
  assert pay == round(90 * KINDS["stock_shelf"].minutes / HAND_MINUTES) == 208
  assert life.ledger.robots[life.root]["balance"] == pay
  life = _life(tmp_path / "again")
  task = _offer(life)
  assert life._claim_task(task.id)
  _stock(life, {"candle": slots["frame"], "frame": slots["candle"]})
  verdict = _grade(life, task.id)
  assert not verdict["ok"] and f"label {slots['candle']}" in verdict["reason"], verdict["reason"]


def test_the_kind_is_offered_in_the_house_alone_and_its_sentence_fits_every_draw():
  """The house's cadence names `stock_shelf` (Ben's word of 11-30), and the
  default's does not; its sentence, labels filled, fits a description's cap
  at a 7-digit clock for any draw."""
  from pluggybot.economy.cadence import default_cadence
  assert "stock_shelf" in default_cadence(HUMANOID_HOME).kinds
  assert "stock_shelf" not in default_cadence("").kinds
  assert jobs.area_of(store.SHELF) is store and KINDS["stock_shelf"].target_kind == "shelf"
  for k in range(64):
    t = Task.create("stock_shelf", store.SHELF, "t_1", params=store.labels(k), t=9_999_999.0)
    assert len(t.description) < MAX_DESCRIPTION and t.description.endswith("procedure.")
  assert dict(store.drawn(store.SHELF, 3).slots) == store.labels(3) == ct.stock_set_out(3).slots


def test_the_offer_says_where_by_the_shelfs_own_area_and_never_a_position():
  """The shelf's offer carries its own area's terms, as every hand job's
  does (#419): the mall's address and the shop shelf's directions
  (`places.json`), offered and held, on the wire too, its sentence no
  position -- and the sentence and the directions name the one shelf they
  mean, the back shelf (the store has a middle one too)."""
  from pluggybot.home import places as addresses
  board = TaskBoard(path=None)
  params, secret = task_producer(board, HUMANOID_HOME, procedures=True)._build(
    "stock_shelf", store.SHELF)
  job = board.offer("stock_shelf", store.SHELF, params=params, secret=secret, t=1.0)
  area = addresses.load()["areas"][store.SHELF]
  assert area["house"] == "mall"
  for shown in (job.as_context(1.0), job.as_held(1.0), job.as_dict()["params"]):
    assert shown["address"] == addresses.address("mall") == addresses.area(store.SHELF)["address"]
    assert shown["directions"] == area["directions"]
  assert "the store's back shelf" in job.description and "the back shelf's" in area["directions"]
  assert not re.search(r"-?\d+\.\d+\s*,\s*-?\d+\.\d+", job.description), job.description


def test_the_shelfs_directions_say_where_an_offer_sets_the_stock_out():
  """#723's rule at the shelf: its directions say where an offer's things
  are -- the labels on the front edges of the back shelf's second and third
  boards from the floor, from left to right as you face them; the candle
  and the frame on a cart standing at the shelf beside the labels, on their
  left; the candle's tag on its top and the frame's on its face -- true at
  every draw by the set-out's own code, so the words move with it."""
  from pluggybot.home import places as addresses
  words = addresses.load()["areas"][store.SHELF]["directions"]
  assert ("the back shelf's second and third boards from the floor mark its slots: tags 79, 80 "
          "and 81 on the second board and 82, 83 and 84 on the third, from left to right as you "
          "face them") in words
  boards = sorted(range(len(hw.SHELF_BOARDS_Z)), key=lambda b: hw.SHELF_BOARDS_Z[b])
  for row, board in ((st.LABEL_IDS[:3], boards[1]), (st.LABEL_IDS[3:], boards[2])):
    assert row == ((79, 80, 81) if board == boards[1] else (82, 83, 84))
    assert {st.BOARD_OF[i] for i in row} == {board}
    along = [store.label_along(i) for i in row]
    assert along == sorted(along) and len(set(along)) == 3, "left to right as you face them"
  assert ("set out on a cart standing at the back shelf, beside the labels on their left as you "
          "face them") in words
  origin, out, right = store.axes()
  assert store.CART_AT + st.CART_HALF[1] < min(store.label_along(i) for i in st.LABEL_IDS)
  for k in range(64):
    for p, (x, y, _) in ct.stock_set_out(k).products.items():
      at = np.array([x, y]) - origin
      s, d = float(at @ right), float(at @ out)
      assert abs(s - store.CART_AT) < st.CART_HALF[1], (k, p, "along the cart")
      assert store.CART_BACK_GAP < d < store.CART_BACK_GAP + 2 * st.CART_HALF[0], (k, p, "on it")
  assert "The candle carries tag 76 on its top and the frame tag 77 on its face" in words
  assert st.TAG_OF == {"candle": 76, "frame": 77}
  model, _ = _shelf_world()
  candle, frame = model.geom("candle_tag"), model.geom("frame_tag")
  assert candle.pos[2] > st.CANDLE_H and abs(candle.pos[0]) + abs(candle.pos[1]) == 0, "its top"
  assert frame.pos[0] < -st.PANEL[0] and abs(frame.pos[2] - st.PANEL[2]) < 1e-9, "its face"


def test_the_labels_are_places_only_where_the_stock_is(monkeypatch):
  """The body's place memory takes the labels where a house has the stock
  (`place_tags`) -- the served house since its job is offered -- and a
  procedure's `find` takes them there too (`world_config`'s places, which
  `world_facts` checks a source against): one list and not the other is a
  find that can never succeed. Served without the stock, neither does."""
  from pluggybot.humanoid.places import place_tags
  from pluggybot.lifecycle import world_facts
  from pluggybot.perception.tags import LABEL_TAG_IDS
  from pluggybot.robot import world_spec
  served = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
  assert set(LABEL_TAG_IDS) <= set(place_tags(served)[0])
  assert set(LABEL_TAG_IDS) <= set(world_config(HUMANOID_HOME)["places"])
  assert set(LABEL_TAG_IDS) <= set(world_facts(HUMANOID_HOME).places)
  model, _ = _shelf_world()
  assert set(LABEL_TAG_IDS) <= set(place_tags(model)[0])
  monkeypatch.setattr(store, "SERVED", False)
  bare = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
  assert not set(LABEL_TAG_IDS) & set(place_tags(bare)[0])
  assert not set(LABEL_TAG_IDS) & set(world_config(HUMANOID_HOME)["places"])


def test_the_stock_put_into_a_house_with_robots_is_compiled_put_away():
  """The served house: home_spec's with its robot in it, the stock put in
  after it (`store.attach`). Such a spec finds no body added after the robot
  by its name, and parked by name the first flight raised
  (`dishware.park_body`, by the bodies themselves)."""
  from pluggybot.robot import world_spec
  spec = world_spec(world_config(HUMANOID_HOME)["model"])
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  assert store.present(model) and store.away(model, data, store.SHELF)


def test_the_served_house_offers_the_shelf_job_only_with_its_stock(monkeypatch):
  """Review round 1: with the store an area of `home.jobs`, the served
  house's config named `shop_shelf` a target it had no stock for. Its job is
  a target only where the house has the stock (`store.SERVED`): served,
  since its job is offered; unserved, no world's."""
  from pluggybot.lifecycle import world_targets
  assert "shelf" in world_targets(HUMANOID_HOME, procedures=True)
  assert store.SHELF in world_config(HUMANOID_HOME)["jobs"]
  monkeypatch.setattr(store, "SERVED", False)
  assert "shelf" not in world_targets(HUMANOID_HOME, procedures=True)
  assert store.SHELF not in world_config(HUMANOID_HOME)["jobs"]
