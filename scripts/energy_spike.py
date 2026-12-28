#!/usr/bin/env python
"""What the robot's work COSTS, measured (issue #15).

`economy/energy.json` says how much energy each errand takes, and the mission
loop refuses to start one it cannot pay for. Those numbers have to be
MEASURED -- a guessed energy model is how issue #21 shipped a fixture in
which the robot claimed a job at 88 % of its cell, did it perfectly, and died
on the way back. This script is where they come from, and re-running it is
how they are re-derived after anything that changes what an errand does: the
house's layout, the body, a routine.

    MUJOCO_GL=egl uv run python scripts/energy_spike.py
    MUJOCO_GL=egl uv run python scripts/energy_spike.py --actions open_drawer,open_door,place_cube,open_chest
    MUJOCO_GL=egl uv run python scripts/energy_spike.py --station station_mall --actions open_drawer
    MUJOCO_GL=egl uv run python scripts/energy_spike.py --actions stock_shelf --noise k1 --draw 4
    MUJOCO_GL=egl uv run python scripts/energy_spike.py --reserve
    MUJOCO_GL=egl uv run python scripts/energy_spike.py --write

The measurement is deliberately taken on an OVERSIZED pack (`--battery-wh`,
40 Wh by default). Not to flatter the numbers -- energy per errand does not
depend on capacity -- but so nothing measured is cut short by `needs_charge`:
an errand that stopped halfway is not a cost.

What comes out, on the humanoid in its house (`home_humanoid`, #559):
`exploreWhPerS` (so a bounded explore slice can be priced), `chargeW` (the
NET rate into the pack plugged in at its station, which the charge timeout
is sized against), and per hand job (`--actions`, each from the station
with its area remembered -- found again where a station's fix dropped it
with the map -- its reference's procedures flown; the shop's shelf's,
#736, in a house its stock is put into where the served one has none, and
the shelf stocked from the loading zone's cart, #761, in a house the
rack's tags are put into where the served one has none). A
job is taken from any of the world's stations (#560: one in each
building), and the table carries the dearest: `--station` names the one
every job is flown from -- the mall's, 43 m by route from the storeroom's
counter where the house's is 29 and the research center's 7. `--noise`
keys the body's noise and `--draw` the job's, so a job is priced over
several of each:

    wh        the whole errand, the span the loop cannot interrupt: what the
              gate compares against the pack
    s         sim seconds it took, for reading the wh against
    w         mean load over the errand, as a sanity check

`--reserve` measures the return trip from the worst place in the house
instead (`humanoid.world.RESERVE_WH`). ⚠ `--write` OVERWRITES `energy.json`'s
rows it measured -- the jobs', the explore's rate and the charge's watts --
and its `measuredOn` note (never a kind no robot is offered, a job flown
with its area forgotten or whose pack ran dry, or a run in a house this
script put the shop's stock, the loading zone's tags or the checkout into:
`fold`): a re-price is folded in by hand, the dearer of two honest readings
carried, each job's from its dearest station.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mujoco

from pluggybot.challenge import solutions
from pluggybot.economy.tasks import TaskBoard
from pluggybot.home import store
from pluggybot.perception.tags import SHOP_TAG_IDS
from pluggybot.robot import world_spec  # noqa: E402

from pluggybot.lifecycle import (
  HUMANOID_HOME, HubLifecycle, board_book, points_ledger, world_config, world_for,
)

#: The humanoids' hand jobs (#559, stage 3; #560), priced on request, by
#: kind: each with a hand-written reference (`challenge.solutions`), at its
#: target -- a prop on the storeroom's counter, the restaurant's table, the
#: shop's shelf (#736; its stock put into the house for it where the served
#: one has none, `world_model`) -- its procedures flown from the station with its
#: place remembered.
HAND_JOBS = solutions.TARGETS
#: ...and the tags a job's reference finds before its place's, found first
#: too, so no first search of a fresh map is priced: the pass's pair (#682's
#: stage C), which every trip of the place laid from the pass, and from the
#: kitchen's shelf, finds first.
FOUND_FIRST = {"set_table_pass": (69, 68),   # tags.RESTAURANT_TAG_IDS, as `solutions.PASS_TO`
               "set_table_shelf": (69, 68)}  # ...and `solutions.SHELF_TO` find them
#: ...and those it finds after its place's, found after it: the loading
#: zone's rack's left tag, which the shelf stocked from there finds after the
#: shop's (#761, `solutions.FAR`'s walk to the cart).
FOUND_AFTER = {"stock_shelf_far": (85,)}
#: The jobs flown from the loading zone's cart (#761), whose rack's tags a
#: house without them lacks (`home.store.LOADING` False): priced there in a
#: house they are put into (`put_in_loading`), as `solve.py --feature far`
#: flies.
LOADING_JOBS = ("stock_shelf_far",)
#: The jobs at the shop's checkout (#764), whose scanner, tags, mat and
#: register a house without them lacks (`home.checkout.SERVED` False): priced
#: there in a house it is put into (`put_in_checkout`), as `solve.py
#: --feature checkout` flies.
CHECKOUT_JOBS = ("check_out",)
#: The shop's shelf's place: the store's left tag, which the shelf's walk
#: finds round the shop's address (`solutions.STOCK_APPROACH`): its labels
#: and products are no places (`world_facts`).
STORE_TAG = SHOP_TAG_IDS[0]
#: The area whose address a target's tag is searched round: its own, but the
#: shop's shelf's, which is the shop's.
AREA_OF = {"shop_shelf": "shop"}
#: How many times a job's area is found and the station reached again where a
#: station's fix dropped it with the map (#681: one that moves the belief past
#: `FIX_TOL` forgets both), so a job is flown with its area remembered.
FIND_ROUNDS = 3


class _Writer:
  """What the lifecycle reads off a mind on a hand job's path: a library,
  the mark of something that can write a procedure, and nothing that
  decides -- the spike prices the hand-written solution, never a model."""
  event_map = pending = interrupt_pending = spend = None
  can_escalate = False
  library = object()
  decisions: list = []

  def __init__(self, world: str) -> None:
    from pluggybot.mind import overseer as ov
    self.menu = ov.Menu.for_world(world)


#: A pack far bigger than any errand, so nothing being measured is cut short.
#: See the module docstring: this is about not measuring a death.
BIG_PACK_WH = 40.0


def _place_tag(target: str) -> int:
  """The tag a target's place is found by: the counter's row's over its
  prop, the store tag for the shop's shelf and its checkout (whose walk finds
  it first, `solutions.CHECKOUT_APPROACH`, #764), the restaurant's place
  card."""
  from pluggybot.home import checkout, storeroom
  from pluggybot.perception.tags import PLACE_TAG_IDS
  if target in storeroom.TAGS:
    return storeroom.TAGS[target]
  return STORE_TAG if target in (store.SHELF, checkout.COUNTER) else PLACE_TAG_IDS[0]


def found_first(action: str) -> tuple[int, ...]:
  """The tags a job's area is found by before it is flown, in the order its
  reference finds them."""
  return (*FOUND_FIRST.get(action, ()), _place_tag(HAND_JOBS[action]),
          *FOUND_AFTER.get(action, ()))


def address_of(target: str) -> dict:
  """The address a target's tags are searched round: its area's."""
  from pluggybot.home.places import area
  return area(AREA_OF.get(target, target))["address"]


def searched_near(target: str, tag: int) -> tuple[float, float]:
  """Where a job's tag is searched round before the job is priced: its
  area's address (`address_of`) -- but the loading zone's rack's, round the
  cart's place in front of it (`home.store.loading_cart_place`). The rack's
  tags are 10.5-10.75 m from the shop's address its find is given, and a
  search's viewpoints keep within `places.SEARCH_RADIUS_M` (7.5 m) of the
  address: the reference finds 85 from the cart's standoff, where it is in
  view at once (#761)."""
  if tag in store.LOADING_TAGS:
    x, y, _ = store.loading_cart_place()
    return x, y
  at = address_of(target)
  return at["x"], at["y"]


def stocked(actions) -> bool:
  """Whether this script puts the shop's stock into the house for
  `actions`: where the shelf is priced and the served house has none
  (`home.store.SERVED`)."""
  return not store.SERVED and any(HAND_JOBS[a] == store.SHELF for a in actions)


def put_in_loading(actions) -> bool:
  """Whether this script puts the loading zone's rack's tags into the house
  for `actions` -- where a job flown from there is priced and the served
  house has none (`home.store.LOADING`, #761) -- and, if so, does it for the
  whole process, as `solve.py --feature far` does. It must run before the
  world is built and its places listed (`world_config`): otherwise the tags
  are in neither, and the job's finds of 85 search for nothing."""
  if store.LOADING or not any(a in LOADING_JOBS for a in actions):
    return False
  store.LOADING = True
  return True


def put_in_checkout(actions) -> bool:
  """Whether this script puts the shop's checkout into the house for
  `actions` -- where it is priced and the house has none
  (`home.checkout.SERVED` False, #764) -- and, if so, does it for the whole
  process, as `solve.py --feature checkout` does: its things in the model,
  its tags among the places and its register among the world's sensors,
  which all read the flag, so before the world is built."""
  from pluggybot.home import checkout
  if checkout.SERVED or not any(a in CHECKOUT_JOBS for a in actions):
    return False
  checkout.SERVED = True
  return True


def world_model(world: str, actions=()) -> mujoco.MjModel:
  """The world compiled with its body in it -- and, where the shop's shelf is
  priced where the served house has none (`home.store.SERVED`), its stock
  put in, put away until the job's offer sets it out, as `scripts/solve.py
  --feature shelf` puts it (#736); the house as served otherwise, with the
  loading zone's tags where `put_in_loading` put them in (its `home_spec`
  reads `home.store.LOADING`)."""
  spec = world_spec(world_config(world)["model"])
  if stocked(actions):
    from pluggybot.evaluation import counter as ct
    store.attach(spec, ct.stock_set_out(0))
  return spec.compile()


def house(world: str, actions=()) -> tuple[bool, bool, dict, mujoco.MjModel]:
  """The world `actions` are priced in: whether the loading zone's tags were
  put into it (`put_in_loading`, first: its places and its model are both
  read off `home.store.LOADING`), whether the checkout was, likewise
  (`put_in_checkout`), its configuration and its model."""
  loading = put_in_loading(actions)
  checkout = put_in_checkout(actions)
  return loading, checkout, world_config(world), world_model(world, actions)


def _from_the_station(life, prop: str, tag: int) -> bool:
  """To the station, the prop's area (its tag `tag`) found first if it is
  not remembered: where a job is taken from (the energy table's rule) --
  what is put away between jobs set out for it first (the table's card).
  Whether the tag was known as the robot left for the station: False is a
  find that failed."""
  from pluggybot.home import jobs
  known = life.body.places.get(tag) is not None
  if not known:
    job_area = jobs.area_of(prop)
    sweep = life._put_away_step
    if job_area is jobs.restaurant:
      # ...put away between its jobs: set out to be found, and held out
      # while it is (no job holds the table, so the loop's sweep would put
      # it away a second later)
      job_area.set_out(life.model, life.data, prop, 0)
      life._put_away_step = lambda: None
    try:
      rec = life.body.run(life.body.find_tag_routine(tag, near=searched_near(prop, tag),
                                                     patience=600.0))
    finally:
      life._put_away_step = sweep
    print(f"  (found {prop} first: {rec.get('why')} in {rec.get('seconds')} s, unpriced)")
    known = bool(rec.get("found"))
  if life.go_charge():
    life.charge()
  return known


def remember_area(life, action: str) -> bool:
  """At the station with the job's area remembered: its tags found from
  there (`_from_the_station`, each), and all of them again, `FIND_ROUNDS`
  times at most, where a station's fix dropped them with the map -- never
  where a find failed. Whether they are remembered as the job is taken."""
  tags = found_first(action)
  for again in range(FIND_ROUNDS):
    if again:
      print("  (a station's fix dropped the places found with the map: found again)")
    if not all(_from_the_station(life, HAND_JOBS[action], tag) for tag in tags):
      print("  (its area not found: the job is flown with it forgotten)")
      return False
    if all(life.body.places.get(tag) is not None for tag in tags):
      return True
  print(f"  (its area dropped by a station's fix {FIND_ROUNDS} times: the job is flown with it forgotten)")
  return False


def measure(world: str, actions, battery_wh: float, explore_s: float,
            charge_s: float, station: str = "station", noise: str | None = None,
            draw: int | None = None) -> dict:
  """Fly every errand once and report what each one took out of the pack,
  each from `station` -- the body drawing `noise`'s noise where one is named
  (`humanoid.senses.Noise`; else the robot's own), the jobs drawn from
  `draw` on (else the board's first)."""
  # ...the world with its body in it
  loading, checkout, cfg, model = house(world, actions)
  data = mujoco.MjData(model)
  book = board_book(world)
  body = None
  if noise is not None:
    from pluggybot.body import body_for
    body = body_for(model, data, grid_bounds=cfg["grid_bounds"], realtime=False, noise=noise)
  life = HubLifecycle(model, data, body=body, realtime=False, battery_wh=battery_wh,
                      grid_bounds=cfg["grid_bounds"],
                      low_battery_wh=cfg["low_battery_wh"], boards=book,
                      ledger=points_ledger(None), world=world, errands=[],
                      # ...and a board for the hand jobs' offers, in memory:
                      # one is offered and claimed as the loop would
                      tasks=TaskBoard(),
                      # The served configuration (issue #34): the depth
                      # camera streams all day there, so the table prices
                      # the dearer case and a test day without it is safe.
                      near_field=True)
  activities = cfg["activities"](model, data) if cfg["activities"] else None
  if activities is not None:
    life.body.step_hooks.append(activities.step_hook(model, data))
    life.activities = activities
  # ...every job from the one station: left to choose, a charge goes to the
  # nearest, and after a job at the storeroom that is the research center's
  m = life.body.mission
  m.stations, m.station = {station: m.stations[station]}, station

  # `explore` reads these two off the running mission (`run()` sets them);
  # this script drives the phases directly, so it sets them itself.
  life.max_sim_time = 1e9
  life.blacklist = set()
  life.floor_explored = False
  life.explore_deadline = 1e9

  out: dict = {"world": world, "batteryWh": battery_wh, "actions": {},
               # ...in a house this script put the stock, the loading zone's
               # tags or the checkout into, which the served one is not
               "stock": stocked(actions), "loading": loading, "checkout": checkout}
  try:
    life.body.start_at(*cfg["start"])
    life.body.start_discovery()
    life.body.run(life.body.look_around_routine())

    # ---- explore ------------------------------------------------------------
    t0, e0 = float(data.time), life.battery.energy_wh
    life.explore(budget=explore_s, mark_done=False)
    dt = max(1e-6, float(data.time) - t0)
    out["exploreWhPerS"] = (e0 - life.battery.energy_wh) / dt
    out["exploreS"] = dt
    print(f"  explore   {dt:6.1f}s  {e0 - life.battery.energy_wh:.4f} Wh  "
          f"({out['exploreWhPerS'] * 3600:.1f} W)")

    # ---- one hand job at a time --------------------------------------------
    if draw is not None:
      # ...its offer's draw: the board's own count (`TaskProducer._build`)
      life.tasks.seq = int(draw)
    for action in actions:
      # ...from the station, its area's tags found first if the explore missed
      # them, and again where a station's fix dropped them
      remembered = remember_area(life, action)
      t0 = float(data.time)
      # Topped up first, so every job is measured from the same place in the
      # pack and none of them against a battery that ran out halfway.
      # Written rather than charged: a real charge cycle is what `chargeW`
      # below measures.
      life.battery.energy_wh = battery_wh
      life.overseer = _Writer(world)
      # ...its own finds alone, never the unpriced ones before it
      life.body.mission.last_find = None
      try:
        run = life.body.run(solutions.job_routine(life, action, world))
      finally:
        life.overseer = None
      used = battery_wh - life.battery.energy_wh
      # ...and whether the pack ran dry: it stops at 0 Wh while the job goes
      # on, so `used` is then the pack, not the job
      dry = life.battery.energy_wh <= 0.0
      if dry:
        print(f"  (the {battery_wh:g} Wh pack ran dry: the job cost more -- price it on a "
              "bigger --battery-wh)")
      dt = max(1e-6, float(data.time) - t0)
      # ...and what its grade read: the claim to the call (`elapsedS`, its
      # newest task's), and the last find its procedures made (the shelf's
      # walk makes one)
      job = max(life.tasks.tasks.values(), key=lambda t: t.number)
      find = life.body.mission.last_find or {}
      out["actions"][action] = {"wh": used, "s": dt, "w": used * 3600.0 / dt,
                                "errand": action, "ok": run["grade"]["ok"],
                                "reason": run["grade"]["reason"],
                                "draw": run["secret"].get("draw"), "remembered": remembered,
                                "dry": dry, "claimToCallS": ((job.verdict or {}).get("metrics") or {})
                                .get("elapsedS"),
                                "lastFind": {k: find.get(k) for k in
                                             ("tag", "remembered", "why", "seconds", "viewpoints")}}
      print(f"  {action:18s} {dt:6.1f}s  {used:.4f} Wh  ({used * 3600.0 / dt:5.1f} W)  "
            f"{'PASSED' if run['grade']['ok'] else 'FAILED'} -- {run['grade']['reason']}")
      life.battery.energy_wh = battery_wh

    # ---- and the charger, for CHARGE_TIMEOUT ------------------------------
    # Half-empty, so the charger has something to put back and the
    # measurement is not taken against a pack that fills in one step.
    life.battery.energy_wh = battery_wh * 0.5
    if life.go_charge():
      # Deliberately NOT life.charge(): that stops at CHARGED and times out
      # at CHARGE_TIMEOUT, and both are the things being sized here.
      #
      # ⚠ CLOCKED FROM AFTER THE DRIVE, and pressed BEFORE the contact is
      # believed -- exactly as `charge()` does it. Timing from before
      # `go_charge` charged the approach to the charger and read -18.7 W;
      # checking `charging_now` before the first press ends the measurement
      # on the step where the suspension has not settled yet.
      t0, e0 = float(data.time), life.battery.energy_wh
      end = t0 + charge_s
      # ...held as `charge()` holds it: plugged in at its station
      life.body.docked = True
      while float(data.time) < end:
        life.body.run(life.body.dock_hold_routine(0.25))
        if not life.charging_now:
          life.body.run(life.body.redock_routine())
          if not life.charging_now:
            print("  charge    lost the plug")
            break
      life.body.docked = False
      dt = max(1e-6, float(data.time) - t0)
      gained = life.battery.energy_wh - e0
      out["chargeW"] = gained * 3600.0 / dt
      print(f"  charge    {dt:6.1f}s  {gained:+.4f} Wh  "
            f"({out['chargeW']:5.1f} W net into the pack)")
    elif not life.charger:
      print("  charge    nowhere to charge in this world -- no chargeW measured")
    else:
      print("  charge    could not reach the station -- no chargeW measured")
  finally:
    life.body.close()
  return out


def measure_reserve(world: str, battery_wh: float, explore_s: float) -> dict:
  """What it COSTS to get home from the worst place to be (issues #70, #84).

  The reserve (`humanoid.world.RESERVE_WH`) is the one energy number that is
  not about an errand: it is the absolute cost of reaching the station from
  the worst point in the floor plan, which is why it is a property of the
  PLAN and deliberately not scaled with the pack.

  Two parts, measured separately because they fail differently:

    travelWh   walking `home.HOME_WORST_RETURN_PATH` from the worst point to
               the garden doorway. The waypoints are FOLLOWED, not planned --
               the route is a fact about the floor plan and lives in
               home/world.py -- so this is the physical cost of the distance,
               not of the planner's mood that day.
    dockWh     `go_charge()` from the garden doorway: the walk to the
               standoff, the station's tags, the walk in and the plug-in,
               which is the part a plain distance model cannot predict.

  The sum is a FLOOR, not the constant: the constant also has to cover a
  failed docking, so the caller adds margin and says so at the constant.
  """
  from pluggybot.behavior.navigation import drive_toward
  from pluggybot.home import world as home

  cfg = world_config(world)
  # ...the world with its body in it
  model = world_spec(cfg["model"]).compile()
  data = mujoco.MjData(model)
  life = HubLifecycle(model, data, realtime=False, battery_wh=battery_wh,
                      grid_bounds=cfg["grid_bounds"],
                      low_battery_wh=cfg["low_battery_wh"],
                      ledger=points_ledger(None), world=world, errands=[],
                      tasks=TaskBoard(),
                      near_field=True)
  activities = cfg["activities"](model, data) if cfg["activities"] else None
  if activities is not None:
    life.body.step_hooks.append(activities.step_hook(model, data))
  life.max_sim_time = 1e9
  life.blacklist = set()
  life.floor_explored = False
  life.explore_deadline = 1e9

  out: dict = {"world": world}
  try:
    life.body.start_at(*cfg["start"])
    life.body.start_discovery()
    life.body.run(life.body.look_around_routine())
    life.explore(budget=explore_s, mark_done=False)

    path = list(home.HOME_WORST_RETURN_PATH)
    # Start AT the worst point, odometry seeded from truth: this measures the
    # route's energy, not the robot's confusion about where it is.
    hd = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0])
    life.body.start_at(path[0][0], path[0][1], hd)
    life.battery.energy_wh = battery_wh

    t0, e0 = float(data.time), life.battery.energy_wh
    metres = 0.0
    # ⚠ Every waypoint EXCEPT the last: the final leg belongs to `go_charge`,
    # which walks to the station's STANDOFF and in off its tags. That split
    # is also the honest one: travel is what a distance model can predict,
    # docking is what it cannot.
    for wx, wy in path[1:-1]:
      metres += math.hypot(wx - life.body.pose[0],
                           wy - life.body.pose[1])
      deadline = float(data.time) + 120.0
      while float(data.time) < deadline:
        px, py, _ = life.body.pose
        if math.hypot(wx - px, wy - py) < 0.15:
          break
        v, w = drive_toward(life.body.pose, (wx, wy), slow_radius=0.5)
        life.body.run(life.body.velocity_routine(0.05, v, w))
    travel = e0 - life.battery.energy_wh
    out["travelWh"] = travel
    out["travelS"] = float(data.time) - t0
    out["routeM"] = metres
    print(f"  return    {out['travelS']:6.1f}s  {travel:.4f} Wh over "
          f"{metres:.2f} m  ({travel / max(metres, 1e-6) * 1000:.1f} mWh/m)"
          f"  [to the garden doorway; the rest is the station]")

    e1 = life.battery.energy_wh
    docked = life.go_charge()
    out["dockWh"] = e1 - life.battery.energy_wh
    out["docked"] = bool(docked)
    print(f"  dock      {'reached' if docked else 'FAILED'}  "
          f"{out['dockWh']:.4f} Wh")
    out["reserveWh"] = out["travelWh"] + out["dockWh"]
    print(f"  RESERVE   {out['reserveWh']:.4f} Wh floor "
          f"(travel + dock, before the retry margin)")
  finally:
    life.body.close()
  return out


def fold(out: dict, path: Path, world: str, measured_on: str) -> None:
  """`--write`: `out`'s rows into the energy table at `path`, and its
  `measuredOn` note where anything was written -- each job's row but one
  flown with its area forgotten (a first search of the map is never priced:
  economy/CLAUDE.md, "What an errand costs"), one whose pack ran dry (what
  it cost is more than the pack), or one of a kind its world offers no
  robot (the dearest row prices every errand that has none), and the
  explore's rate and the charge's watts -- and nothing of a run in a house
  this script put the shop's stock, the loading zone's tags or the checkout
  into, which the served house is not."""
  if out["stock"] or out.get("loading") or out.get("checkout"):
    print("NOT written: flown in a house this script put the shop's stock, the loading "
          "zone's tags or the checkout into, which the served one is not")
    return
  from pluggybot.economy.cadence import default_cadence
  offered = default_cadence(world).kinds
  doc = json.loads(path.read_text())
  block = doc.setdefault("worlds", {}).setdefault(world, {})
  costs = block.setdefault("errandWh", {})
  wrote = False
  for key, row in out["actions"].items():
    if key not in offered:
      print(f"{key}: NOT written -- no robot of {world} is offered it")
    elif not row["remembered"]:
      print(f"{key}: NOT written -- flown with its area forgotten")
    elif row.get("dry"):
      print(f"{key}: NOT written -- its pack ran dry")
    else:
      costs[key], wrote = round(row["wh"], 3), True
  for key, digits in (("exploreWhPerS", 6), ("chargeW", 1)):
    if key in out:
      block[key], wrote = round(out[key], digits), True
  if wrote:
    block["measuredOn"] = measured_on
    path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"folded into {path}")

def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--world", default=HUMANOID_HOME, choices=(HUMANOID_HOME, "home"),
                  help="the house with the humanoid in it (#559; `home` names it too): "
                       "its explore, its station and its hand jobs")
  ap.add_argument("--battery-wh", type=float, default=BIG_PACK_WH,
                  help="an oversized pack, so nothing measured is cut short")
  ap.add_argument("--explore-s", type=float, default=None,
                  help="sim seconds of exploring before the errands "
                       "(default: the world's explore budget)")
  ap.add_argument("--charge-s", type=float, default=90.0,
                  help="sim seconds plugged in to measure the charge rate")
  ap.add_argument("--actions", default="",
                  help="hand jobs to price besides the explore and the charger, "
                       f"comma separated: any of {','.join(HAND_JOBS)}")
  from pluggybot.home import world as home
  ap.add_argument("--station", default="station", choices=sorted(home.STATION_WALLS),
                  help="the station every job is flown from and the charge measured at "
                       "(#560; the house's by default): the table carries the dearest")
  ap.add_argument("--noise", default=None,
                  help="the noise key the body draws (`humanoid.senses.Noise`), so a job is "
                       "priced over several draws of it; the robot's own by default")
  ap.add_argument("--draw", type=int, default=None,
                  help="the first job's draw (its offer's set-out and hidden dynamics); "
                       "the board's first by default")
  ap.add_argument("--reserve", action="store_true",
                  help="measure the worst-case return trip instead of the "
                       "errands (issues #70/#84): what humanoid.world.RESERVE_WH "
                       "has to cover on the current floor plan")
  ap.add_argument("--json", default=None, help="write the raw measurement here")
  ap.add_argument("--write", action="store_true",
                  help="overwrite src/pluggybot/economy/energy.json's rows it measured -- its "
                       "jobs', the explore's rate and the charge's watts -- and its "
                       "measuredOn note (a re-price is folded by hand, the dearer kept)")
  args = ap.parse_args()
  args.world = world_for(args.world)

  cfg = world_config(args.world)
  explore_s = args.explore_s if args.explore_s is not None \
      else float(cfg["explore_budget"])
  actions = tuple(a for a in args.actions.split(",") if a)
  unknown = [a for a in actions if a not in HAND_JOBS]
  if unknown:
    ap.error(f"--actions: {', '.join(unknown)} is no hand job ({', '.join(HAND_JOBS)})")
  wall = time.time()
  if args.reserve and (args.noise is not None or args.draw is not None):
    ap.error("--reserve flies no job: it takes neither --noise nor --draw")
  if args.reserve:
    print(f"== {args.world}: measuring the worst-case return trip on a "
          f"{args.battery_wh:g} Wh pack")
    out = measure_reserve(args.world, args.battery_wh, explore_s)
    out["wallS"] = round(time.time() - wall, 1)
    print(f"-- {out['wallS']:.0f} s of wall clock")
    if args.json:
      Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
      print(f"wrote {args.json}")
    # Deliberately never --write: the reserve is a constant in
    # humanoid/world.py with a paragraph of reasoning attached, not a row in
    # a data file, and it needs a human to add the retry margin.
    return
  print(f"== {args.world}: pricing the explore, the charger"
        f"{''.join(', ' + a for a in actions)} on a {args.battery_wh:g} Wh pack")
  out = measure(args.world, actions, args.battery_wh, explore_s, args.charge_s, args.station,
                noise=args.noise, draw=args.draw)
  out["station"], out["noise"], out["draw"] = args.station, args.noise, args.draw
  out["wallS"] = round(time.time() - wall, 1)
  print(f"-- {out['wallS']:.0f} s of wall clock")

  if args.json:
    Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.json}")
  if args.write:
    from pluggybot.economy import energy
    fold(out, energy.ENERGY_PATH, args.world,
         f"{args.battery_wh:g} Wh pack, {math.floor(explore_s)} s explore"
         + (f", noise {args.noise}" if args.noise is not None else "")
         + (f", draws from {args.draw}" if args.draw is not None else ""))


if __name__ == "__main__":
  main()
