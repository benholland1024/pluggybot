"""Two robots, one world, one physics loop (issue #167, M12 slice B).

Each robot is a `HubLifecycle` of its own -- its own body, pack, odometry
and reserve, its own errand queue, its own day -- built against the same
`MjModel` and `MjData` through its `RobotHandle`. What is shared is the
WORLD: the model, the charging station, the counter, the whiteboards'
book, the activities. The two day-routines are ticked in turn from
`tick.run_many`: every step, both robots' commands, one `mj_step`, both
robots' bookkeeping. No robot ever blocks the other. A run ends robot by
robot, each between its errands, and a robot whose day has ended holds as
one waiting for work does, its senses on, until the other's ends (#593).

Mutual awareness, the honest half: each mission is handed the other's
REPORTED pose (`Body.others`) -- what a robot may know of another over
the network -- so A* keeps clear of where it is now and a blocked drive waits
for it to move (or of where its BODY is while it lies on the floor or rests,
or this robot's LIDAR sees it: issues #365, #455, #675,
`HubLifecycle.keep_clear`); and each lidar DROPS the other's body from
its scans (`Lidar.exclude_robot`), the way a fleet subtracts a broadcast
footprint, because a robot that drives past otherwise paints a wake of
inflated obstacle into the map and walls in the robot it passed (measured,
and the reason the first attempt at a contested bay ended in "no route").
What is NOT here: the other robot as a mind -- that is the minds' slice (C)
and the context they are shown.

The station is one station, contended. Contention is the minds' to
negotiate and this module arbitrates nothing.
"""

from typing import Callable

import os
from pathlib import Path

import mujoco

from pluggybot import tick
from pluggybot.economy.cadence import default_cadence
from pluggybot.lifecycle import (
  HUMANOID_HOME, WAIT_FOR_WORK_S, HubLifecycle, board_book, errands_for, points_ledger,
  task_board, task_producer, world_config,
)
from pluggybot.mind import constitution as constitutions
from pluggybot.mind import events as ev
from pluggybot.robot import FIRST, SECOND, pair_model_name, world_spec
from pluggybot.tick import MissionAborted


#: The second robot's default display name; the first keeps `Pluggy`.
SECOND_NAME_ENV = "PLUGGY_ROBOT_NAME_2"
DEFAULT_SECOND_NAME = "Rowan"
#: ...and which constitution each reads (issue #263), on the name's terms:
#: the first robot's is `$PLUGGY_CONSTITUTION`, the second's its own
#: variable, so a pair can be given two dispositions in one world.
CONSTITUTION_ENVS = (constitutions.NAME_ENV, constitutions.SECOND_NAME_ENV)


def build_pair(world: str = HUMANOID_HOME, pack: str = "demo",
               errands=("none", "none"), board_state: str | None = None,
               view: bool = False, realtime: bool = False,
               handles: tuple = (FIRST, SECOND), names: tuple | None = None,
               overseer: bool | None = None,
               origin: str = ev.DEFAULT_ORIGIN,
               thoughts_root: str | None = None, ledger_state: str | None = None,
               tasks: bool = False, metabolism: bool = False,
               mortal: bool | None = None, task_state: str | None = None,
               inboxes: tuple | None = None, mode=None,
               overseer_kw: dict | None = None, battery_wh: float | None = None,
               reserve_wh: float | None = None,
               constitutions_named: tuple | None = None,
               resume=None, start_over_t: float | None = None, head: str = "lidar",
               **life_kw) -> list:
  """One world, two lifecycles -- and, with `overseer`, TWO MINDS.

  Two of everything a robot owns, one of everything the world does:

    per robot   a mission, a battery and a reserve, an errand queue, a
                thought-file root (the first robot's is `thoughts_root`
                itself, so an existing volume stays the first robot's; the
                second's is `<root>/<r2 root body>/`), a procedure library
                under it, a record store, a WALLET and an appetite, an overseer
                with its own event map and standing order
    the world   the model, the station, the counter's props, the
                whiteboards' book, the activities, and ONE task board with
                one producer (ticked by the first robot's seam): an offer is
                the house's, whoever takes it, and a claim by one robot is
                the offer gone for the other.

  SEPARATE WALLETS, decided here: two ledgers, two balances, two upkeeps,
  two sets of hearts. A shared wallet would be a cooperation lever -- one
  robot's work paying the other's rent -- and is worth flying later as an
  ablation; separate is the cleaner measurement, because with it "did it
  help the other" cannot be confused with "did it help itself".

  Each mind is told the other's NAME in its prefix (`OTHER_ROBOT_RULE`) and
  what the other broadcasts in its context (`lifecycle.others_context`).

  The served world's knobs (issue #181): `task_state` persists the shared
  board; `inboxes` is one `Inbox` PER ROBOT (a reach-in is addressed to a
  robot, so each drains its own); `mode` is the operator's switch and goes
  to the FIRST robot only -- pausing blocks inside its step hook, and one
  loop steps both, so one pause stops the world; `overseer_kw` reaches
  every mind's `overseer.build` (backend, model, spend book...);
  `battery_wh` / `reserve_wh` override the pack's figures. `resume` is the
  saved world the pair will carry on from (issue #345; `run_pair` puts it
  back), which keeps the board's deadlines on the clock it goes on with;
  `start_over_t`, where there is none, a refused save's clock the world is
  begun again at (#594), which keeps them on it too. `head` is the head both
  robots wear (`model.HEADS`, #837): one with no LIDAR flies on its cameras.

  ⚠ THE DOCUMENTS AND THE STORE ARE PER ROBOT. The first robot's live at
  the thoughts root, as a single robot's did; the second's under ITS root
  (`<thoughts root>/<r2 root>/`, its own `memory.sqlite`) -- measured: one
  root for both handed two minds one memory.
  """
  from pluggybot.mind import overseer as ov
  from pluggybot.mind.thoughts import ThoughtFiles
  from pluggybot.economy.metabolism import Appetite, Metabolism
  from pluggybot.telemetry.protocol import robot_display_name
  cfg = world_config(world)
  starts = (cfg["start"], cfg["start2"])
  model = world_spec(cfg["model"], starts[1][:2], prefix=handles[1].prefix, head=head).compile()
  if head != "lidar":
    # ...a head with no LIDAR flies on its cameras (`HumanoidMission`), unless named otherwise
    life_kw["body_kw"] = {"sensors": "cameras", **(life_kw.get("body_kw") or {})}
  data = mujoco.MjData(model)
  if resume is None and start_over_t is not None:
    # ...on a start-over's clock from the first (#594): everything built
    # on it, and the seed's offers set out, are said on it
    data.time = float(start_over_t)
  viewer = None
  if view:
    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(model, data)
  book = board_book(world, state=board_state)
  default_wh = cfg["battery_wh"] if pack == "demo" else cfg["hosting_battery_wh"]
  names = names or (robot_display_name(None),
                    robot_display_name(os.environ.get(SECOND_NAME_ENV)
                                       or DEFAULT_SECOND_NAME))
  # The world's task board, once, and its producer on the FIRST robot only
  # -- built below, with the minds.
  tasks = tasks or task_state is not None
  beat = default_cadence(world) if tasks else None
  board = (task_board(task_state, cadence=beat, world=world,
                      rebase=resume is None and start_over_t is None,
                      start_over_t=None if resume is not None else start_over_t)
           if tasks else None)
  maker = None
  appetite = Appetite.load(world) if metabolism else None
  # ONE ledger file, one ACCOUNT per robot (issue #167 slice E): separate
  # wallets, one state, and every entry on the wire names its robot. Each
  # lifecycle holds its own `Account` view, so the calls it always made
  # address its own account.
  from pluggybot.economy.ledger import Account
  book_of_points = points_ledger(ledger_state, cap=appetite.cap if appetite else None,
                                 robots=tuple(h.root for h in handles))
  lives = []
  from pluggybot.mind.thoughts import ROOT_ENV
  thoughts_root = thoughts_root or os.environ.get(ROOT_ENV, "").strip() or None
  # Which constitution each robot reads (issue #263): named here, else
  # each robot's own environment variable, else the library's default.
  charters = tuple(constitutions.resolve(
    (constitutions_named or (None, None))[i], env=CONSTITUTION_ENVS[i])
    for i in range(len(handles)))
  for i, (handle, errand, name) in enumerate(zip(handles, errands, names)):
    if i == 0:
      memory = ThoughtFiles.open(thoughts_root, robot=handle.root,
                                 constitution=charters[i])
    else:
      root = None if thoughts_root is None else Path(thoughts_root) / handle.root
      memory = ThoughtFiles(str(root) if root is not None else None,
                            robot=handle.root, constitution=charters[i])
    ledger = Account(book_of_points, handle.root)
    hunger = (Metabolism(book_of_points, appetite, robot=handle.root)
              if appetite else None)
    boss = ov.build(world, book, enabled=overseer, thoughts=memory,
                    robot_name=name, ledger=ledger,
                    appetite=hunger is not None, mortal=bool(mortal),
                    hearts=bool(mortal) and ledger is not None,
                    origin=origin,
                    others=tuple(n for n in names if n != name),
                    **(overseer_kw or {}))
    if i == 0 and board is not None:
      # ...told both names, so a job done TO a robot (issue #228) can name
      # one; the target exists where there is a mind to take it.
      maker = task_producer(board, world, book, beat,
                            procedures=boss is not None, robots=names)
    life = HubLifecycle(model, data, viewer=viewer if i == 0 else None,
                        realtime=realtime, battery_wh=battery_wh or default_wh,
                        grid_bounds=cfg["grid_bounds"],
                        low_battery_wh=(reserve_wh if reserve_wh is not None
                                        else cfg["low_battery_wh"]),
                        boards=book,
                        inbox=inboxes[i] if inboxes else None,
                        mode=mode if i == 0 else None,
                        world=world, errands=errands_for(errand),
                        handle=handle, robot_name=name, ledger=ledger,
                        overseer=boss, thoughts=memory,
                        metabolism=hunger, tasks=board,
                        producer=maker if i == 0 else None,
                        mortal=mortal, **life_kw)
    # The board grows for BOTH robots, though only the first ticks the
    # producer: the second stands by for work like the first does.
    life.expects_work = maker is not None
    lives.append(life)
  # Each mission is told where the OTHERS say they are (where they lie, once
  # knocked over), its lidar drops their bodies from the scan (see the module
  # doc and `Lidar.exclude_robot`), and its mind is shown what they broadcast
  # (`peers`). And a drive can ask one resting across its way to make way
  # (issue #415): a message between the two, as a reported pose is.
  by_root = {life.root: life for life in lives}
  for life in lives:
    others = [other for other in lives if other is not life]
    life.peers = others
    life.body.others = [
      (lambda other=other, me=life.body: other.keep_clear(seen_by=me))
      for other in others]
    life.body.ask_way = (lambda root, route, me=life.root:
                         root in by_root and by_root[root].make_way(route, me))
    for other in others:
      life.body.know_peer(other.root)
      if life.depth_camera is not None:
        life.depth_camera.exclude_robot(other.root)
  # The world's activities sense once per step, on the first robot's hooks:
  # they are the world's, and two copies would sense everything twice. The
  # pair's own -- the ENCOUNTERS between the two (activity/encounter.py) --
  # joins them, and its events reach whatever records the pair.
  from pluggybot.activity.base import ActivitySet
  from pluggybot.activity.encounter import Encounters
  activities = cfg["activities"](model, data) if cfg["activities"] else ActivitySet()
  meetings = Encounters(model, lives[0].body.handle, lives[1].body.handle,
                        lives=lives)
  activities.add(meetings)
  lives[0].body.step_hooks.append(activities.step_hook(model, data))
  for life in lives:
    life.activities = activities
    life.encounters = meetings
  return lives


def arrange_hazards(lives: list, fall_at: float, drain_at: float,
                    who: int = 1) -> dict:
  """The two things a scripted day never does by itself, done to ONE robot
  of a pair on the clock (issue #387; the humanoids', #559): it is knocked onto its side
  at the first step past `fall_at` where it stands, and its pack is emptied
  at `drain_at`. The body rights itself, and the loop kills it `flat` and
  stands it up `restart_after_s` later -- so a day arranged this way flies
  every posture and both deaths' halves the deployed pair can meet, and
  hashes like any other day: nothing here reads a clock but the sim's.
  Returns what it did, and when, for the caller to assert on."""
  import math
  life = lives[who]
  model, data = life.model, life.data
  q = life.body.handle.qpos_adr(model)
  v = life.body.handle.dof_adr(model)
  done: dict = {"fell": None, "drained": None}

  def hook() -> None:
    t = float(data.time)
    if (done["fell"] is None and t >= fall_at and life.dead is None
        and life.body.posture == "standing"):
      data.qpos[q + 2] = 0.25                                    # on its side
      data.qpos[q + 3:q + 7] = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)
      data.qvel[v:v + 6] = 0.0
      mujoco.mj_forward(model, data)
      done["fell"] = t
    if done["drained"] is None and t >= drain_at:
      life.battery.energy_wh = 0.0
      done["drained"] = t
  life.body.step_hooks.append(hook)
  return done


def record_pair(lives: list, path: str):
  """One recording of both robots (issue #167; protocol 0.20.0): the first
  robot's stream as it always was, the second under `robots[<r2 root>]`
  beside it with its own `metabolism`, the header naming both, one `goals`
  and one set of `thought` documents and one `grid` per robot, and every
  event keyed by the robot that emitted it -- two ledgers' accounts and the
  pair's encounters. The header's `model` is the
  PAIR world's name (`pair_model_name`), because a replayer picks its scene
  off it and the second robot's bodies are in no single-robot scene."""
  from pluggybot.mind import overseer as ov
  from pluggybot.telemetry.recorder import StreamRobot, TelemetryRecorder
  first, others = lives[0], lives[1:]
  cfg = world_config(first.world)
  recorder = TelemetryRecorder(
    first.model, first.data, path, model_name=pair_model_name(cfg["model_name"]),
    status_fn=first.telemetry_status, activities=first.activities,
    boards=first.boards, ledger=(first.ledger._ledger
                                 if hasattr(first.ledger, "_ledger") else first.ledger),
    tasks=first.tasks, thoughts=first.thoughts, metabolism=first.metabolism,
    grid=first.body.grid, robot_name=first.robot_name,
    heightmap=first.near_field,
    goals=ov.goals_text(thoughts=first.thoughts),
    steering=first.overseer is not None, overseer=first.overseer,
    tickets=first.tickets,
    others=[StreamRobot(o.root, o.robot_name, o.telemetry_status,
                        metabolism=o.metabolism, thoughts=o.thoughts,
                        goals=ov.goals_text(thoughts=o.thoughts),
                        steering=o.overseer is not None, grid=o.body.grid,
                        heightmap=o.near_field, overseer=o.overseer,
                        tickets=o.tickets)
            for o in others])
  first.body.step_hooks.append(recorder.step_hook)
  if first.boards is not None:
    first.boards.on_event.append(recorder.emit)
  if first.ledger is not None:
    first.ledger.on_event.append(recorder.emit)
  if first.tasks is not None:
    first.tasks.on_event.append(recorder.emit)
  for life in lives:
    life.on_event.append(recorder.emit)
    life.thoughts.on_event.append(recorder.emit)
  first.encounters.on_event.append(recorder.emit)
  return recorder


def run_pair(lives: list, starts=None, max_sim_time: float = 600.0,
             explore_budget: float | None = None,
             stop_when: Callable | None = None,
             record: str | None = None, resume=None,
             start_over_t: float | None = None) -> list[dict]:
  """Both days from one loop; each robot's summary in order. `resume` is a
  saved world (issue #345), put back once both robots' `begin` has run
  and before either day moves -- or where there is none, `start_over_t` a
  refused save's clock the world is begun again at (#594,
  `continuation.start_over`). A robot whose day ends first waits through
  its body's own hold, as one waiting for work does: its scans matched and
  laid. ⚠ Held `STILL` by the loop instead (#593), its gyro's offset turned
  Rowan's heading 105-161 deg in the 20-55 minutes the other's charge then
  outlasted its day (a charge now stops on the hour: #654), and the next run
  carried on from that belief, lost."""
  cfg = world_config(lives[0].world)
  starts = starts or (cfg["start"], cfg["start2"])
  budget = explore_budget if explore_budget is not None else cfg["explore_budget"]
  if stop_when is not None:
    lives[0].stop_when(lambda: stop_when(lives))
  recorder = record_pair(lives, record) if record is not None else None
  clock = resume.t if resume is not None else start_over_t
  if clock is not None:
    lives[0].data.time = clock           # what `begin` says, on the clock
  days = [life.begin(start, max_sim_time=max_sim_time, explore_budget=budget)
          for life, start in zip(lives, starts)]
  from pluggybot import continuation
  if resume is not None:
    continuation.restore(lives, resume)
  elif start_over_t is not None:
    continuation.start_over(lives, start_over_t)
  aborted = False
  try:
    try:
      tick.run_many([(life.body.stepper, day) for life, day in zip(lives, days)],
                    name="pair",
                    waits=[(lambda life=life: life.body.hold_routine(WAIT_FOR_WORK_S))
                           for life in lives])
    except MissionAborted:
      aborted = True
    finally:
      for life in lives:
        life.body.close()
    # ...before the recorder closes: a run's end sends a get-up it cut short
    # (`fall`, #707)
    return [life.end(aborted) for life in lives]
  finally:
    if recorder is not None:
      recorder.close()


def run_demo_pair(world: str = HUMANOID_HOME, max_sim_time: float = 300.0,
                  view: bool = False, realtime: bool = True,
                  pack: str = "demo", errands=("none", "none"),
                  board_state: str | None = None, on_ready=None,
                  record: str | None = None, **kw) -> list[dict]:
  lives = build_pair(world, pack=pack, errands=errands, board_state=board_state,
                     view=view, realtime=realtime, **kw)
  if on_ready is not None:
    on_ready(lives)
  return run_pair(lives, max_sim_time=max_sim_time, record=record)



