"""A served hour, shortened (#837 lane C, round 3's instrument): one robot of the
served pair flies a chain through all three buildings -- an explore from
nothing, walks to development routes' own ends, a charge in the middle --
the other standing at its start, about 15 minutes of sim; and `--score`
reads, against the truth, where the robot believed it was over the whole
chain, how true its map is, and what moved its belief.

It is not the comparison (`stack_routes.py`): no stamped route is flown, and
nothing here is a held-out route's. Its legs (`LEGS`) are `stack_routes`'s
development ends, each walked from where the last leg left the robot. A walk
leg's budget is the longer of the one planned from the last walk's goal and
the one from where the robot truly stands as the leg begins: the truth is the
instrument's clock, never the belief under test.
Per flight (`--arm`, `--k`, `--held`: the cameras' planted corner, by the
ankles' torques or the lowest as before; the noise keyed `long/K`, never the
arm or the corner):

  OUT/long.ARM.HELD.K.trace.jsonl.gz  (`.HEAD` after K for a head not the LIDAR's; `stem`)
                                 the stack_routes trace (the truth beside the
                                 belief every 0.1 s; touch, fall, front stop,
                                 plan, dock events), plus a `leg` and a
                                 `legEnd` row each leg (result "budget" where
                                 the flight's bound closed it), a `belief` row each
                                 belief event (a fix, a relocation, a walls
                                 turn...) with the truth at it, and `counts`
                                 (the matcher's or the walls' verdicts)
  OUT/long.ARM.HELD.K.maps.npz        the robot's map as each leg ended
                                 (`grid_<i>`, log-odds) and the grid its planner
                                 plans on (`plan_<i>`), and under cameras its
                                 wall cells' walk stamps at the end

`--score DIR` (the truth built once a world, `DIR/truth.npz`: what stands on
the floor, robots away, and the doorways off the wall slabs,
`depth_spike.doorways`) prints per flight and leg: the belief's error
(median, p90, worst), the map's wall cells against the true obstacles (how
far each lies from the nearest; the share within 5 and 10 cm; a copy
beside a true one, 15-60 cm off; a phantom past 60 cm), the doorways it has
seen and those its walls shut (raw, and as the planner grows them), and every
belief event with the error before and after it (one that moved the belief
AWAY from the truth is a wrong take).

`--fall PLACE` fells the robot where its truth crosses a gate (`FALLS`, the
instrument's shove: nothing the robot reads; `PLACE:WAYNS`, e.g.
`door:front60`, another push there), `--laps N` flies the chain N
times on one kept map, `--restart-after I` saves the world after leg I and
carries on from the save in a world built afresh (#837 lane C, task 4), and
`--keep HOW` says what a camera robot's dock fix does with its map
(`HumanoidMission.fix_keeps`, `FIX_KEEPS`; `.keep-HOW` in the name
past `drop`; each kept fix's `belief` row carries `mapKept`), and `--chain b`
flies the second chain (`CHAINS`: held out, other routes' ends, the
facility's station; `.chain-b` at the name's end, `chain` in the head;
never with `--fall`, whose places are chain a's walks).

    MUJOCO_GL=osmesa uv run python scripts/long_flight.py --arm lidar cameras --k 0 1 2 --jobs 6 --out DIR
    uv run python scripts/long_flight.py --score DIR
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import stack_routes as sr  # noqa: E402

from pluggybot.humanoid.mission import FIX_KEEPS, HumanoidMission  # noqa: E402

#: The chain, for robot 1 from its start: an explore from nothing (e_start_1's
#: budget), then development routes' ends (`stack_routes.ROUTES`), a charge
#: at the station nearest the shop (the mall's: c_mall's) in the middle, and
#: home. Each leg: (kind, the route whose end it walks to, or None).
LEGS = (
  ("explore", "e_start_1"),
  ("walk", "d_garden"),          # out to the garden, (7.0, 1.0)
  ("walk", "s_store"),           # the facility's store, (25.0, -3.0)
  ("walk", "p_lab_from_store"),  # the facility's lab, (24.8, 2.2)
  ("walk", "d_shop"),            # the mall's shop, (21.5, -21.5)
  ("charge", "c_mall"),          # the station nearest, held, then the day's unplug
  ("walk", "s_park"),            # the park, (0.0, -15.0)
  ("walk", "home"),              # robot 1's start
)
#: The second chain (#837 lane C), HELD OUT: tuned on by nothing, flown to
#: check what chain a showed on other routes -- the same shape, other ends,
#: the charge at the station nearest the facility's study (the facility's).
LEGS_B = (
  ("explore", "e_start_1"),
  ("walk", "s_kitchen"),               # the house's kitchen, (-8.5, 4.0)
  ("walk", "p_workshop_from_living"),  # the house's workshop, (-7.0, -0.9)
  ("walk", "d_room_east"),             # the living room's east door, (3.0, -4.0)
  ("walk", "p_study_from_lobby"),      # the facility's study, (17.3, -0.9)
  ("charge", "c_facility"),            # the station nearest, held, then the day's unplug
  ("walk", "d_lab"),                   # the facility's lab, (24.0, 3.5)
  ("walk", "s_shop"),                  # the mall's shop, (22.0, -21.0)
  ("walk", "home"),                    # robot 1's start
)
#: The chains by name (`--chain`): `a` the one every judge so far flew.
CHAINS = {"a": LEGS, "b": LEGS_B}
#: A charge leg holds the plug this long before the day's unplug, sim s.
CHARGE_HOLD_S = 120.0
#: `--stand-up-after I` (C75): after leg I the robot stood up as the served
#: timer stands it (`HubLifecycle._stand_up`: home, on no map), then on to the
#: next leg; None, none.
STAND_AFTER: int | None = None
#: A walk leg's budget: stack_routes' rule (`BUDGET_S` + `BUDGET_S_M` a metre)
#: on the straight line (`_chain` says from where) times this, the way over
#: the floor being longer than the line.
WAY_OVER_LINE = 1.6
#: A charge leg's budget, sim s: the dock's trip, its hold and the unplug.
CHARGE_BUDGET_S = 300.0 + CHARGE_HOLD_S
#: The truth: a cell whose top stands this high is a true obstacle, m.
TRUE_TOP_M = 0.05
#: A wall cell this far from every true obstacle and within `COPY_M` of one is
#: a copy laid beside it; past `COPY_M`, a phantom, m.
OFF_M, COPY_M = 0.15, 0.60
#: Where the instrument fells the robot (`--fall`, #837 lane C task 4): on
#: walk leg NAME, the step its TRUTH first crosses the gate (a segment, m), a
#: push toward WAY in the robot's own frame, NS N*s, HIGH ON THE TRUNK (at the
#: shoulders' middle, so the body tips over its feet: a force at the root
#: slid it 0.7 m before the fall was counted, as no served fall does) -- and
#: where the body's watch counts no fall within `SHOVE_WAIT_S`, the same way
#: `SHOVE_STEP_NS` harder, `SHOVE_TRIES` in all. The instrument's, as the
#: judge is: nothing the robot reads. Each place on both stacks' walks in
#: c70-legs. MEASURED (C71's smokes, cameras, one push a flight from a few
#: metres before each gate): back 60 fells the body at all three, counted
#: 0.56-0.64 s after the push with the belief 0.13-0.19 m off by then; back 50
#: fells nothing at the door; a side push fells it at 30 (door, open) or 45
#: (lane) but staggers it 1.6-2.1 s first, the belief 0.65-0.99 m off at the
#: count (its catching steps slide, which the legs' count cannot see).
FALLS = {
  "door": ("s_store", ((16.6, 1.5), (16.6, 4.5)), "back", 60.0),     # just inside the facility's west door
  "lane": ("d_shop", ((13.0, -4.0), (16.0, -4.0)), "back", 60.0),    # the street, by the facility's west wall
  "open": ("s_park", ((5.0, -20.0), (5.0, -14.0)), "back", 60.0),    # the park: walls 5 m off and more
  # ...three more, chosen by their geometry before any flight fell there
  # (C71's judgment, 12-26): an indoor corridor, a furnished room, a room
  "corridor": ("d_shop", ((16.3, -18.5), (18.7, -18.5)), "back", 60.0),  # the mall's west corridor, 3 m wide
  "shop": ("d_shop", ((20.8, -22.4), (20.8, -20.4)), "back", 60.0),      # inside the shop's door, by its shelves
  "lab": ("p_lab_from_store", ((23.6, 1.4), (23.6, 3.6)), "back", 60.0),  # inside the lab's door, walls 1-4.6 m off
}
SHOVE_STEP_NS, SHOVE_TRIES = 10.0, 5
SHOVE_WAYS = {"front": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}


def fall_of(spec: str) -> tuple:
  """`FALLS`'s (leg, gate, way, ns) for `PLACE`, or for `PLACE:WAYNS` its
  place with that push (`door:front60`); ValueError for anything else."""
  place, _, push = spec.partition(":")
  if place not in FALLS:
    raise ValueError(f"no fall place {place!r}")
  leg, gate, way, ns = FALLS[place]
  if push:
    way = next((w for w in SHOVE_WAYS if push.startswith(w)), None)
    if way is None:
      raise ValueError(f"no push way in {push!r}")
    ns = float(push[len(way):])
  return leg, gate, way, ns


def _fall_arg(spec: str) -> str:
  try:
    fall_of(spec)
  except ValueError as e:
    raise argparse.ArgumentTypeError(str(e)) from None
  return spec
SHOVE_S, SHOVE_WAIT_S = 0.1, 3.0
#: How long the restart holds the robots for its save to be one the served
#: keeper would take (`_save_ready`), sim s: past it the save is taken as the
#: world stands, and its `saved` row says what was not clean.
SAVE_WAIT_S = 30.0


def _end_of(name: str) -> tuple[float, float]:
  if name == "home":
    return sr.STARTS[1][:2]
  return tuple(sr.ROUTES[name].end)


def lapped(laps: int, charge: bool = True, chain: str = "a") -> tuple:
  """The chain (`CHAINS`) `laps` times on one kept map (`--laps`): the
  explore once, then every later leg again from home -- with no charge leg,
  and so no station's fix, where `charge` is False (`--no-charge`)."""
  legs = CHAINS[chain]
  legs = legs if charge else tuple(x for x in legs if x[0] != "charge")
  return legs + legs[1:] * (laps - 1)


def _crossed(p, q, a, b) -> bool:
  """Whether the step p -> q crosses the segment a-b."""
  def side(o, u, v):
    return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
  return (side(a, b, p) * side(a, b, q) <= 0 and side(p, q, a) * side(p, q, b) <= 0
          and (p[0] != q[0] or p[1] != q[1]))


class Shove:
  """The instrument's fall (`FALLS`), a step hook: armed on its leg
  (`leg_began`), it pushes the robot's trunk at its shoulders' middle once
  the truth crosses the gate, `SHOVE_S` long, and again `SHOVE_STEP_NS`
  harder every `SHOVE_WAIT_S` the body's watch counts no fall; a `shove`
  row each, with the truth and the belief, and `fellAfter` once it fell."""

  def __init__(self, me, rec, place: str):
    self.me, self.rec, self.place = me, rec, place
    self.leg, self.gate, way, ns = fall_of(place)
    self.tries = [(way, ns + SHOVE_STEP_NS * j) for j in range(SHOVE_TRIES)]
    pre = me.body.handle.prefix
    self.trunk = me.model.body(pre + "waist_yaw_link").id
    self.shoulders = [me.model.body(pre + f"{s}_shoulder_pitch_link").id for s in ("left", "right")]
    self.armed, self.left, self.prev, self.n, self.next_t, self.falls0 = False, 0, None, 0, None, None
    self.f = np.zeros(3)

  def leg_began(self, name: str) -> None:
    self.armed, self.prev = self.n == 0 and name == self.leg, None

  def _apply(self) -> None:
    """The push's force on the trunk and its moment about the trunk's centre
    of mass, from the shoulders' middle as it stands this step."""
    d = self.me.data
    at = d.xpos[self.shoulders].mean(axis=0)
    d.xfrc_applied[self.trunk, :3] = self.f
    d.xfrc_applied[self.trunk, 3:] = np.cross(at - d.xipos[self.trunk], self.f)

  def _push(self) -> None:
    way, ns = self.tries[self.n]
    self.n += 1
    tx, ty, th = self.me.body.true_pose()
    bx, by, bth = self.me.body.pose
    u, f = SHOVE_WAYS[way], ns / SHOVE_S
    c, s = math.cos(th), math.sin(th)
    self.f = np.array([f * (c * u[0] - s * u[1]), f * (s * u[0] + c * u[1]), 0.0])
    self._apply()
    self.left = int(round(SHOVE_S / self.me.model.opt.timestep))
    self.next_t = float(self.me.data.time) + SHOVE_WAIT_S
    self.rec.trace.write(e="shove", t=self.rec.now(), place=self.place, way=way, ns=ns, n=self.n,
                         truth=[round(tx, 4), round(ty, 4), round(th, 5)],
                         belief=[round(bx, 4), round(by, 4), round(bth, 5)])

  def __call__(self) -> None:
    if self.left:
      self.left -= 1
      if self.left:
        self._apply()
      else:
        self.me.data.xfrc_applied[self.trunk] = 0.0
      return
    if self.next_t is not None:
      if self.me.body.falls != self.falls0:
        self.rec.trace.write(e="fellAfter", t=self.rec.now(), tries=self.n)
        self.next_t = None
      elif self.me.data.time >= self.next_t:
        if self.n < len(self.tries):
          self._push()
        else:
          self.rec.trace.write(e="fellAfter", t=self.rec.now(), tries=self.n, fell=False)
          self.next_t = None
      return
    if not self.armed:
      return
    tx, ty, _ = self.me.body.true_pose()
    if self.prev is not None and _crossed(self.prev, (tx, ty), *self.gate):
      self.armed, self.falls0 = False, self.me.body.falls
      self._push()
    self.prev = (tx, ty)


def _budget(prev: tuple[float, float], end: tuple[float, float]) -> float:
  return sr.BUDGET_S + sr.BUDGET_S_M * WAY_OVER_LINE * math.dist(prev, end)


def _planned(legs: tuple) -> list[float]:
  """Each leg's budget as planned, a walk's from the last walk's goal (the
  start for the first)."""
  out, prev = [], sr.STARTS[1][:2]
  for kind, name in legs:
    if kind == "walk":
      out.append(_budget(prev, _end_of(name)))
      prev = _end_of(name)
    else:
      out.append(sr.ROUTES[name].budget_s if kind == "explore" else CHARGE_BUDGET_S)
  return out


def _chain(me, rec, maps: dict, legs: tuple, given: list, lo: int = 0, hi: int | None = None,
           shove: Shove | None = None):
  """The legs, one after the other, whatever each ended in. A walk's budget
  is the longer of its planned one and the one from where the robot truly
  stands as it begins (the instrument's own clock, never the belief under
  test): planned alone, a walk after the explore was timed off the start,
  and from the robot alone, the park's walk from the mall's station cut two
  of judge2's arrivals. Each leg's goes into `given` as it begins, the
  flight's bound their sum; a leg the bound closes still writes its end,
  result "budget" (`_leg_end`). Only legs `lo` to `hi` (a restart's halves),
  numbered as in the whole; each leg row says its lap (`lapped`)."""
  planned = _planned(legs)
  for i, (kind, name) in enumerate(legs):
    if i < lo or (hi is not None and i >= hi):
      continue
    if shove is not None:
      shove.leg_began(name)
    t0 = float(me.data.time)
    budget = planned[i]
    if kind == "walk":
      end = _end_of(name)
      tx, ty, _ = me.body.true_pose()
      budget = max(budget, _budget((tx, ty), end))
    given.append(budget)
    lap = sum(1 for _, n in legs[:i] if n == "home")
    rec.trace.write(e="leg", i=i, kind=kind, name=name, lap=lap, t=rec.now(), budgetS=round(budget, 1))
    words, result = "", "budget"
    try:
      if kind == "explore":
        result = yield from me.explore_routine(budget=budget, mark_done=False)
      elif kind == "walk":
        result = yield from me.body.go_to_routine(*end, timeout=budget)
        drive = me.body.last_drive
        words = "" if drive is None or not drive.get("why") else me.body.gave_up(drive)
      else:
        result = yield from me.go_charge_routine()
        if me.body.charging():
          # ...plugged in, the station fixes the belief as the served day's
          # charge does first (`HubLifecycle.charge_routine`)
          me.body.anchor_at_dock()
          yield from me.body.hold_routine(CHARGE_HOLD_S)
          yield from me.unplug_routine("leaving, for the instrument")
          result = "unplugged" if not me.body.charging() else "still plugged in"
        else:
          words = me.charge_failure
    except BaseException as e:
      if not isinstance(e, GeneratorExit):
        result = f"raised {type(e).__name__}"
      raise
    finally:
      _leg_end(me, rec, maps, i, t0, result, words)
    if STAND_AFTER == i:
      me._stand_up("instrument", auto=False, was=None)
      rec.trace.write(e="standUp", i=i, t=rec.now())
  return "chained"


def _leg_end(me, rec, maps: dict, i: int, t0: float, result, words: str) -> None:
  """A leg's end, its map (`grid_<i>`) and the grid the planner plans on
  (`plan_<i>`: the depth camera's low layer burned in), and the verdicts."""
  tx, ty, _ = me.body.true_pose()
  rec.trace.write(e="legEnd", i=i, t=rec.now(), simS=round(float(me.data.time) - t0, 2),
                  result=result if isinstance(result, (bool, str, type(None))) else str(result),
                  words=words, trueAt=[round(tx, 3), round(ty, 3)])
  maps[f"grid_{i}"] = me.body.grid.grid.astype(np.float32).copy()
  maps[f"plan_{i}"] = np.asarray(me.body.mission._planning_grid(), dtype=np.float32).copy()
  rec.trace.write(e="counts", i=i, counts=dict(me.body.match_counts))


class Events:
  """Every belief event into the trace as it is raised, read each physics
  step as the loop drains them: `Navigator.belief_events` keeps only the
  last `BELIEF_EVENTS_KEPT`, so a leg's end read the rest gone."""

  def __init__(self, me, rec):
    self.me, self.rec, self.seen = me, rec, 0

  def __call__(self) -> None:
    events = self.me.body.belief_events
    if events and events[-1]["seq"] > self.seen:
      self.seen = _events(self.me, self.rec, self.seen)
    # ...and, with no LIDAR, every placing window's opening, fit and end
    # (`HumanoidMission.placing_log`, an instrument's list), drained
    log = self.me.body.mission.placing_log
    while log:
      self.rec.trace.write(e="placing", **log.pop(0))
    # ...and, with the remembered views on (C75), every lay, query and fix
    if sr.VIEWS[0] != "off":
      log = self.me.body.mission.views_log
      while log:
        self.rec.trace.write(e="views", **log.pop(0))


def _events(me, rec, seen: int) -> int:
  """Every belief event since the last read, with the truth it carries (and
  a fix that kept the map what it did to it, `HumanoidMission.map_kept`)."""
  events = me.body.belief_events
  for r in events:
    if r["seq"] > seen:
      more = {}
      if r["why"] == "fixed" and not r.get("dropped", True):
        more["mapKept"] = me.body.mission.map_kept
      rec.trace.write(e="belief", **{k: v for k, v in r.items() if k != "seq"}, seq=r["seq"], **more)
  return max([seen] + [r["seq"] for r in events])


class Landing:
  """A step hook: whether a death or a stand-up landed in the last step
  (`continuation.Keeper.landed`'s reading: each robot's death and resets)."""

  def __init__(self, lives):
    self.lives, self.last, self.seen = lives, False, None

  def __call__(self) -> None:
    now = [(None if life.dead is None else id(life.dead), len(life.resets)) for life in self.lives]
    self.last, self.seen = self.seen is not None and now != self.seen, now


def _save_ready(lives, landing: Landing) -> list[str]:
  """What keeps a save from being one the served keeper takes
  (`continuation.Keeper`): a living body mid-move (`continuation._moving`:
  getting up, a hand out, stepping aside), an activity part-way for a living
  robot (`Activity.part_way`: a station's plug in a hand), a death or a
  stand-up landed in the last step. Empty: ready."""
  from pluggybot import continuation
  first = lives[0]
  living = {life.root for life in lives if life.dead is None}
  why = [f"{life.root}: {', '.join(w)}" for life in lives
         if life.dead is None and (w := continuation._moving(life))]
  why += [f"{a.name}: {what}" for a in (first.activities or ()) if (what := a.part_way(first.data, living))]
  if landing.last:
    why.append("a death or a stand-up landed")
  return why


def stem(arm: str, held: str, k: int, fall: str | None = None, laps: int = 1,
         restart_after: int | None = None, charge: bool = True, head: str = "lidar",
         keep: str = "drop", chain: str = "a", d435: str = "part") -> str:
  """A flight's files' name: `long.ARM.HELD.K`, then `.HEAD` for a head not
  the LIDAR's (#837), then `.viewsN[h|q]` with the views on (C75), then
  `.fall-PLACE[-WAYNS]` or `.lapsN` (`nc`: no charge leg; `rI`: restarted
  after leg I), then `.suI` stood up after leg I, then `.keep-HOW` past `drop`,
  then `.chain-b` for chain b, then `.d435-PRESET` for a D435 not the part
  (`--d435`; the draw stays the name's fourth part)."""
  tag = (f".fall-{fall.replace(':', '-')}" if fall else "") + (f".laps{laps}" if laps > 1 else "") + ("" if charge else "nc")
  return (f"long.{arm}.{held}.{k}{'' if head == 'lidar' else '.' + head}{sr.views_tag()}{tag}"
          + (f"r{restart_after}" if restart_after is not None else "")
          + (f".su{STAND_AFTER}" if STAND_AFTER is not None else "")
          + ("" if keep == "drop" else f".keep-{keep}") + ("" if chain == "a" else f".chain-{chain}")
          + sr.d435_tag(d435))


def flight_name(arm: str, held: str, k: int, head: str = "lidar") -> str:
  """A flight's files' stem: one of another head than the LIDAR's (#837) named so, never over its."""
  return stem(arm, held, k, head=head)


def _setup(me, rec, shove_at: str | None):
  """The recorder's hooks on `me` (and the shove's, where one is asked)."""
  me.body.step_hooks.append(rec)
  events = Events(me, rec)
  me.body.step_hooks.append(events)
  sr._watch_plans(me.body.mission, rec)
  sr._watch_dock(me.body, rec)
  shove = None
  if shove_at:
    shove = Shove(me, rec, shove_at)
    me.body.step_hooks.append(shove)
  return events, shove


def _run(me, other, rec, maps, legs, given, lo, hi, shove):
  """Legs `lo` to `hi` in one loop, bounded as the flight is: their budgets'
  sum and `BOUND_PAST_S`, from where they begin."""
  from pluggybot import tick
  t0 = float(me.data.time)
  n0 = len(given)
  routine = sr._until(_chain(me, rec, maps, legs, given, lo, hi, shove),
                      lambda: float(me.data.time) - t0 >= sum(given[n0:]) + sr.BOUND_PAST_S)
  result, _ = tick.run_many([(me.body.stepper, routine), (other.body.stepper, tick.result(None))],
                            name="long", waits=[None, lambda: other.body.hold_routine(1.0)])
  return result


def fly(arm: str, k: int, out: pathlib.Path, legs: tuple = LEGS, held: str = "torques",
        fall: str | None = None, laps: int = 1, restart_after: int | None = None,
        charge: bool = True, head: str = "lidar", keep: str = HumanoidMission.fix_keeps,
        chain: str = "a", d435: str = "part") -> pathlib.Path:
  """One flight: the trace and its maps (the module's doc); `legs` the
  first of the chain (all of them, but to try the instrument); `held` the
  planted sole's corner the cameras' odometry holds: `torques`, nearest its
  centre of pressure, or `lowest`, as before (`odometry.ANKLES`); `head` the
  head both robots wear (`--head`, #837); `keep` what a camera robot's
  dock fix does with its map (`HumanoidMission.fix_keeps`); `chain` the
  chain `legs` were cut from (`CHAINS`: its name and head); `d435` the
  preset the robots' D435s are, the flier's the first (`--d435`). `fall` a
  place of `FALLS` the instrument fells the robot at; `restart_after` a leg
  after whose end the world is saved, built afresh and restored, as a
  served restart carries on (`continuation`: `capture`, `write`, `read`,
  `begin`, `restore`, as `pair.run_pair` puts a save back), the chain going
  on from the next leg. Each `fall` row the lifecycle made is written at the
  end (`fallRow`). A fall and a restart in one flight are refused: the
  instrument's push is no part of a save, and the world built afresh would
  have none. A fall on chain b is refused too: its places are chain a's."""
  if fall and restart_after is not None:
    raise ValueError("--fall and --restart-after fly apart: the push is the instrument's, never a save's")
  if fall and chain != "a":
    raise ValueError(f"--fall flies chain a only: its places are chain a's walks, and chain {chain} has none")
  from pluggybot import continuation
  from pluggybot.humanoid.mission import HumanoidMission
  from pluggybot.humanoid.odometry import StanceOdometry
  StanceOdometry.held_by_torques = held == "torques"
  HumanoidMission.fix_keeps = keep
  noise = f"long/{k}"
  name = stem(arm, held, k, fall, laps, restart_after, charge, head, keep, chain, d435)
  units = sr.d435_units(d435)
  path = out / f"{name}.trace.jsonl.gz"
  trace = sr.Trace(path)
  start = sr.STARTS[1]
  # ...the head's budgets are as planned (the run's `max_sim_time`); each
  # leg's own, given as it begins, rides its `leg` row (`_chain`)
  legs_s = _planned(legs)
  budget = float(sum(legs_s))
  trace.write(head={"route": "long", "kind": "chain", "robot": 1, "arm": arm, "held": held, "k": k, "noise": noise,
                    "commit": sr.commit(), "world": sr.WORLD, "start": start, "end": None, "tolM": 0.5,
                    "budgetS": budget, "legs": [list(x) for x in legs], "legBudgetsS": [round(b, 1) for b in legs_s],
                    "chargeHoldS": CHARGE_HOLD_S, "standS": sr.STAND_S, "sampleS": sr.SAMPLE_S,
                    "fall": None if not fall else dict(zip(("leg", "gate", "way", "ns"), fall_of(fall))),
                    "laps": laps, "restartAfter": restart_after, "charge": charge,
                    "samples": ["t", "tx", "ty", "tth", "bx", "by", "bth", "falls", "charging"],
                    **({} if head == "lidar" else {"head": head}),
                    **({} if keep == "drop" else {"keep": keep}),
                    **({} if chain == "a" else {"chain": chain}), "d435": units.numbers(), **sr.views_head(),
                    **({} if STAND_AFTER is None else {"standUpAfter": STAND_AFTER})})
  maps: dict = {}
  wall0 = time.time()
  fall_rows: list = []
  try:
    from pluggybot import tick
    me, other = sr.build(arm, noise, head, units)
    me.body.start_at(start[0], start[1], math.radians(start[2]))
    for life, at in ((me, (start[0], start[1], math.radians(start[2]))), (other, sr.life_start(other))):
      life.begin(at, max_sim_time=sr.STAND_S + budget + 2 * sr.BOUND_PAST_S).close()
    tick.run_many([(me.body.stepper, me.body.hold_routine(sr.STAND_S)),
                   (other.body.stepper, other.body.hold_routine(sr.STAND_S))], name="stand:long")
    rec = sr.Recorder(me, trace)
    _, shove = _setup(me, rec, fall)
    last = landing = None
    if restart_after is not None:
      # ...where the last step began, hooked LAST, as the keeper's saves carry it
      last = continuation.LastStep(me)
      landing = Landing([me, other])
      me.body.step_hooks.append(landing)
      me.body.last_hooks.append(last.hook)
    given: list = []
    w0 = time.time()
    hi = None if restart_after is None else restart_after + 1
    result = _run(me, other, rec, maps, legs, given, 0, hi, shove)
    if restart_after is not None and result == "chained" and hi < len(legs):
      # ...where the served keeper would save: held until nothing keeps it
      # from one, `SAVE_WAIT_S` at most (`_save_ready`)
      t_held = float(me.data.time)
      if _save_ready([me, other], landing):
        tick.run_many([(me.body.stepper, sr._until(me.body.hold_routine(SAVE_WAIT_S),
                                                   lambda: not _save_ready([me, other], landing))),
                       (other.body.stepper, tick.result(None))],
                      name="long:save", waits=[None, lambda: other.body.hold_routine(1.0)])
      unclean = _save_ready([me, other], landing)
      saved = out / f"{name}.world.npz"
      continuation.write(continuation.capture([me, other], me.world_fingerprint, last_step=last), saved)
      fall_rows += list(me.fall_rows)
      rec.sample()
      t_saved = float(me.data.time)
      trace.write(e="saved", t=rec.now(), simT=round(t_saved, 4), heldS=round(t_saved - t_held, 3),
                  clean=not unclean, why=unclean)
      # ...the trace's clock and fall count go on from the first world's
      clock0, falls0 = rec.t0, rec.falls0
      del me, other, rec, last
      snap = continuation.read(saved)
      me, other = sr.build(arm, noise, head, units)
      me.data.time = snap.t
      left = budget - sum(given) + 2 * sr.BOUND_PAST_S
      for life, at in ((me, (start[0], start[1], math.radians(start[2]))), (other, sr.life_start(other))):
        life.begin(at, max_sim_time=left).close()
      said = continuation.restore([me, other], snap)
      rec = sr.Recorder(me, trace)
      rec.t0, rec.falls0 = clock0, falls0
      events, shove = _setup(me, rec, None)
      events.seen = max([0] + [r["seq"] for r in me.body.belief_events])
      tx, ty, _ = me.body.true_pose()
      trace.write(e="restored", t=rec.now(), simT=round(float(me.data.time), 4), said=str(said)[:300],
                  trueAt=[round(tx, 3), round(ty, 3)])
      result = _run(me, other, rec, maps, legs, given, hi, None, None)
    rec.sample()
    fall_rows += list(me.fall_rows)
    for r in fall_rows:
      trace.write(e="fallRow", row=r)
    mi = me.body.mission
    if getattr(mi, "wall_walk", None) is not None:
      maps["wall_walk"] = mi.wall_walk.astype(np.float32)
      maps["walked_m"] = np.float64(mi.walked_m)
    g = me.body.grid
    maps.update(res=np.float64(g.resolution), x_min=np.float64(g.x_min), y_min=np.float64(g.y_min))
    trace.write(end={"result": result if isinstance(result, (bool, str, type(None))) else str(result),
                     "simS": round(float(me.data.time) - sr.STAND_S, 3), "wallS": round(time.time() - w0, 2),
                     "buildS": round(time.time() - wall0, 2), "charging": bool(me.body.charging()),
                     "givenS": round(sum(given), 1)})
  except Exception as e:                          # a flight's crash is its end
    import traceback
    trace.write(end={"crashed": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
  finally:
    trace.close()
    if maps:
      np.savez_compressed(out / f"{name}.maps.npz", **maps)
  return path


def _job(args) -> None:
  arm, k, out, n, held, fall, laps, restart_after, charge, head, keep, chain, d435 = args[:13]
  global STAND_AFTER
  if len(args) > 13:
    sr.set_views(*args[13])
  if len(args) > 14:
    STAND_AFTER = args[14]
  legs = lapped(laps, charge, chain)
  path = fly(arm, k, pathlib.Path(out), legs[:n] if n else legs, held, fall, laps, restart_after, charge, head,
             keep, chain, d435)
  end = None
  with gzip.open(path, "rt") as f:
    for line in f:
      o = json.loads(line)
      if "end" in o:
        end = o["end"]
  print(json.dumps({"arm": arm, "held": held, "k": k, "fall": fall, "laps": laps, "keep": keep, "chain": chain,
                    "d435": d435, **({} if end is None else {k_: end.get(k_) for k_ in ("result", "simS", "wallS", "crashed")})}),
        flush=True)


# ---- the score ---------------------------------------------------------------


def truth(out: pathlib.Path) -> dict:
  """What stands on the floor over the world's map, the robots away, and its
  doorways: built once and kept (`truth.npz`)."""
  path = out / "truth.npz"
  if path.exists():
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
  from depth_spike import doorways
  lives = sr.build("lidar", "long/truth")
  me = lives[0]
  g = me.body.grid
  rows, cols = g.grid.shape
  x0, y0 = g.x_min + 0.5 * g.resolution, g.y_min + 0.5 * g.resolution
  top = sr.floor_truth(me.model, me.data, [life.body.handle.prefix for life in lives],
                       x0, y0, x0 + (cols - 1) * g.resolution, y0 + (rows - 1) * g.resolution)
  doors = doorways(me.model, me.data)
  t = {"top": top.astype(np.float32), "boxes": _boxes(me, lives, top.shape, x0, y0, g.resolution),
       "x0": np.float64(x0), "y0": np.float64(y0),
       "cell": np.float64(g.resolution),
       "doors": np.array([[d["axis"], d["c"], d["lo"], d["hi"]] for d in doors], dtype=np.float64)}
  np.savez_compressed(path, **t)
  return t


def _boxes(me, lives, shape, x0: float, y0: float, res: float) -> np.ndarray:
  """Every cell a box geom's footprint overlaps, the box standing in the
  camera's band (`TRUE_TOP_M` to 1.35 m): the ray cast down a cell's middle
  steps over a 4 cm wall between two middles, so the walls are laid off
  their own slabs too. The robots and what is floor are left out."""
  import mujoco
  from pluggybot.perception.lidar import robot_geoms
  m, d = me.model, me.data
  mine = set()
  for life in lives:
    mine |= set(robot_geoms(m, life.root))
  out = np.zeros(shape, bool)
  ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
  for gi in range(m.ngeom):
    if gi in mine or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_BOX:
      continue
    name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").lower()
    if any(h in name for h in sr.FLOOR_HINTS):
      continue
    R, size, pos = d.geom_xmat[gi].reshape(3, 3), m.geom_size[gi], d.geom_xpos[gi]
    zr = float(np.abs(R[2]) @ size)
    if pos[2] + zr < TRUE_TOP_M or pos[2] - zr > 1.35:
      continue
    ext = np.abs(R[:2]) @ size                     # its footprint's half box
    i0, i1 = int((pos[0] - ext[0] - x0) / res) - 1, int((pos[0] + ext[0] - x0) / res) + 2
    j0, j1 = int((pos[1] - ext[1] - y0) / res) - 1, int((pos[1] + ext[1] - y0) / res) + 2
    i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, shape[1]), min(j1, shape[0])
    if i0 >= i1 or j0 >= j1:
      continue
    cx, cy = x0 + xs[j0:j1, i0:i1] * res - pos[0], y0 + ys[j0:j1, i0:i1] * res - pos[1]
    # ...each cell's middle in the box's own frame, within its half sizes
    # grown by half a cell's diagonal (a cell the slab overlaps)
    u, v = R[0, 0] * cx + R[1, 0] * cy, R[0, 1] * cx + R[1, 1] * cy
    grow = 0.5 * res * math.sqrt(2.0)
    out[j0:j1, i0:i1] |= (np.abs(u) <= size[0] + grow) & (np.abs(v) <= size[1] + grow)
  return out


def _map_row(grid: np.ndarray, t: dict, res: float, xm: float, ym: float,
             plan: np.ndarray | None = None) -> dict:
  """A map's wall cells against the true obstacles, and the doorways: shut
  as the planner grows them off `plan`, the grid it plans on (the map
  itself where a trace kept none)."""
  from scipy import ndimage
  from pluggybot.mapping.frontier import OCC_THRESH
  from pluggybot.navigator import Navigator
  top, cell = t["top"], float(t["cell"])
  assert abs(cell - res) < 1e-9 and top.shape == grid.shape, "the truth is laid on the map's own cells"
  occ = grid > OCC_THRESH
  true = (top >= TRUE_TOP_M) | t["boxes"]
  far = ndimage.distance_transform_edt(~true) * cell   # each cell to the nearest true obstacle, m
  d = far[occ]
  row = {"wallCells": int(occ.sum())}
  if len(d):
    row.update(within5=round(float(np.mean(d <= 0.05 + 1e-9)), 3), within10=round(float(np.mean(d <= 0.10 + 1e-9)), 3),
               p50=round(float(np.median(d)), 3), p90=round(float(np.percentile(d, 90)), 3),
               copies=int(np.sum((d > OFF_M) & (d <= COPY_M))), phantoms=int(np.sum(d > COPY_M)))
  # ...the doorways: seen (any cell of its gap known), shut raw (every gap cell
  # a wall) and shut as the planner grows the walls (every gap cell inside one)
  solid = occ if plan is None else plan > OCC_THRESH
  grown = ndimage.binary_dilation(solid, structure=_disc(Navigator.INFLATION_CELLS))
  seen = shut = shut_grown = 0
  for axis, c, lo, hi in t["doors"]:
    n = max(2, int(round((hi - lo) / res)))
    along = np.linspace(lo + 0.5 * res, hi - 0.5 * res, n)
    xs, ys = (along, np.full(n, c)) if int(axis) == 0 else (np.full(n, c), along)
    ix = np.clip(((xs - xm) / res).astype(int), 0, grid.shape[1] - 1)
    iy = np.clip(((ys - ym) / res).astype(int), 0, grid.shape[0] - 1)
    known = np.abs(grid[iy, ix]) > 1e-6
    if known.mean() < 0.5:
      continue
    seen += 1
    shut += bool(occ[iy, ix].all())
    shut_grown += bool(grown[iy, ix].all())
  row.update(doorsSeen=seen, doorsShut=shut, doorsShutGrown=shut_grown)
  return row


def _disc(r: int) -> np.ndarray:
  y, x = np.ogrid[-r:r + 1, -r:r + 1]
  return x * x + y * y <= r * r


def score(out: pathlib.Path) -> None:
  t = truth(out)
  print(f"truth: {t['top'].shape} cells of {float(t['cell']):.2f} m, {len(t['doors'])} doorways")
  for path in sorted(out.glob("long.*.trace.jsonl.gz")):
    head, end, S, ev = None, None, [], []
    with gzip.open(path, "rt") as f:
      for line in f:
        o = json.loads(line)
        if "s" in o:
          S.append(o["s"])
        elif "e" in o:
          ev.append(o)
        elif "head" in o:
          head = o["head"]
        elif "end" in o:
          end = o["end"]
    name = path.name[:-len(".trace.jsonl.gz")]
    print(f"\n== {name} at {(head or {}).get('commit')}: {end}")
    if not S:                                    # ...crashed before its first sample
      print("  no samples")
      continue
    S = np.array(S, dtype=float)
    err = np.hypot(S[:, 4] - S[:, 1], S[:, 5] - S[:, 2])
    hd = np.abs(np.degrees(np.remainder(S[:, 6] - S[:, 3] + math.pi, 2 * math.pi) - math.pi))
    legs = [e for e in ev if e["e"] == "leg"]
    ends = {e["i"]: e for e in ev if e["e"] == "legEnd"}
    z = np.load(path.with_name(name + ".maps.npz")) if path.with_name(name + ".maps.npz").exists() else None
    for n, lg in enumerate(legs):
      a = lg["t"]
      b = ends[lg["i"]]["t"] if lg["i"] in ends else S[-1, 0]
      inn = (S[:, 0] >= a) & (S[:, 0] <= b)
      e_ = ends.get(lg["i"], {})
      line = (f"  leg {lg['i']} {lg['kind']:7s} {lg['name']:16s} {e_.get('simS', float('nan')):6.1f} s "
              f"{str(e_.get('result'))[:14]:14s} ")
      if inn.any():
        line += (f"belief off: median {np.median(err[inn]):.2f} m, p90 {np.percentile(err[inn], 90):.2f}, "
                 f"worst {err[inn].max():.2f}; heading worst {hd[inn].max():.1f} deg")
      else:                                      # ...ended inside one sample's interval
        line += "belief off: no sample in the leg"
      if z is not None and f"grid_{lg['i']}" in z.files:
        plan = z[f"plan_{lg['i']}"] if f"plan_{lg['i']}" in z.files else None
        m = _map_row(z[f"grid_{lg['i']}"], t, float(z["res"]), float(z["x_min"]), float(z["y_min"]), plan)
        line += (f" | map: {m['wallCells']} wall cells, within 5/10 cm {m.get('within5')}/{m.get('within10')},"
                 f" p90 {m.get('p90')} m, copies {m.get('copies')}, phantoms {m.get('phantoms')};"
                 f" doorways seen {m['doorsSeen']}, shut {m['doorsShut']} (grown {m['doorsShutGrown']})")
      if e_.get("words"):
        line += f" [{e_['words'][:80]}]"
      print(line)
    print(f"  whole chain: belief off median {np.median(err):.2f} m, p90 {np.percentile(err, 90):.2f}, worst "
          f"{err.max():.2f} at {S[int(err.argmax()), 0]:.0f} s; heading worst {hd.max():.1f} deg; "
          f"front stops {sum(e['e'] == 'front' for e in ev)}, falls {sum(e['e'] == 'fall' for e in ev)}, "
          f"touches {sum(e['e'] == 'touch' and not e.get('designed') for e in ev)}")
    wrong, kinds = 0, {}
    for e in ev:
      if e["e"] != "belief" or "truth" not in e:
        continue
      tr, af = e["truth"], e["after"]
      bf = e.get("before", af)
      off0 = math.hypot(bf["x"] - tr["x"], bf["y"] - tr["y"])
      off1 = math.hypot(af["x"] - tr["x"], af["y"] - tr["y"])
      kinds[e["why"]] = kinds.get(e["why"], 0) + 1
      away = off1 > off0 + 0.02
      wrong += away
      if e["why"] != "walls" or away:
        print(f"    {e['why']:10s} at {e['t']:7.1f}: belief off {off0:.2f} -> {off1:.2f} m"
              + ("  WRONG TAKE" if away else ""))
    counts = [e for e in ev if e["e"] == "counts"]
    print(f"  belief events {kinds}; moved away from the truth (wrong takes): {wrong};"
          f" verdicts at the end {counts[-1]['counts'] if counts else {}}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--arm", nargs="+", default=["lidar"], choices=sr.ARMS, help="the arms")
  ap.add_argument("--k", nargs="+", type=int, default=[0], help="the draws: each its own noise")
  ap.add_argument("--held", nargs="+", default=["torques"], choices=("torques", "lowest"),
                  help="the planted sole's corner the cameras' odometry holds: nearest its centre of pressure, "
                       "or its lowest as before")
  ap.add_argument("--jobs", type=int, default=1, help="flights at once, each its own process")
  ap.add_argument("--out", default=None, help="DIR: a trace and its maps a flight")
  ap.add_argument("--legs", type=int, default=0, help="fly only the first N legs (to try it)")
  ap.add_argument("--fall", nargs="+", default=[None], type=_fall_arg,
                  help="fell the robot at these places (`FALLS`; PLACE:WAYNS another push there), a flight each")
  ap.add_argument("--laps", type=int, default=1, help="the chain this many times on one kept map")
  ap.add_argument("--restart-after", type=int, default=None, metavar="I",
                  help="save the world after leg I's end and carry on from it in a world built afresh")
  ap.add_argument("--no-charge", action="store_true", help="no charge leg, so no station's fix (with --laps)")
  ap.add_argument("--score", metavar="DIR", help="score DIR's flights against the truth")
  ap.add_argument("--head", default="lidar", choices=("lidar", "cameras"),
                  help="both robots wear this head (#837): with no LIDAR, a cameras arm")
  ap.add_argument("--keep", nargs="+", default=[HumanoidMission.fix_keeps], choices=FIX_KEEPS,
                  help="what a camera robot's dock fix does with its map (`humanoid.mission.FIX_KEEPS`; "
                  "default the robot's own, `HumanoidMission.fix_keeps`)")
  ap.add_argument("--chain", default="a", choices=tuple(CHAINS),
                  help="the chain flown (`CHAINS`): a, every judge's so far; b, held out")
  ap.add_argument("--d435", default="part", choices=tuple(sr.D435_PRESETS),
                  help="the robots' depth cameras' error (`perception.depth.PRESETS`): part, as built; "
                  "datasheet, the sheet's bounds (the flier's bias +, the other robot's -)")
  ap.add_argument("--views", default="off", choices=("off", "1", "2", "4"),
                  help="the remembered views (C75; `stack_routes.set_views`): off, or a left picture re-placed "
                  "every N m walked, the camera head's eye drawing what is asked")
  ap.add_argument("--stand-up-after", type=int, default=None, metavar="I",
                  help="after leg I the robot stands up as the served timer stands it (home, on no map), then "
                       "flies on (C75: the views ride a stand-up)")
  ap.add_argument("--views-size", default="full", choices=tuple(sr.VIEW_SIZES),
                  help="the pictures' size with the views on: the stream's 728 x 544, half, a quarter")
  ap.add_argument("--views-gain", type=float, default=None,
                  help="with the views on, re-place only against views laid at least this many m of walk nearer "
                  "a placing than the belief (default `perception.views.GAIN_M`; 0 is C75's first rule)")
  args = ap.parse_args()
  if args.score:
    score(pathlib.Path(args.score).expanduser())
    return
  if args.out is None:
    ap.error("--out DIR")
  if args.restart_after is not None and any(args.fall):
    ap.error("--fall and --restart-after fly apart")
  if args.stand_up_after is not None and (any(args.fall) or args.restart_after is not None):
    ap.error("--stand-up-after flies alone: no --fall, no --restart-after")
  if args.chain != "a" and any(args.fall):
    ap.error(f"--fall flies chain a only: its places are chain a's walks, and chain {args.chain} has none")
  from pluggybot.batch import watched
  watched()
  out = pathlib.Path(args.out).expanduser()
  out.mkdir(parents=True, exist_ok=True)
  sr.set_views(args.views, args.views_size, args.views_gain)    # ...refused here, before any flight, where cv2 is missing
  jobs = [(a, k, str(out), args.legs, h, f, args.laps, args.restart_after, not args.no_charge, args.head, kp,
           args.chain, args.d435, (args.views, args.views_size, args.views_gain), args.stand_up_after)
          for k in args.k for f in args.fall for a in args.arm for h in args.held for kp in args.keep]
  if args.jobs <= 1:
    for j in jobs:
      _job(j)
    return
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
    for _ in pool.imap_unordered(_job, jobs):
      pass


if __name__ == "__main__":
  main()
