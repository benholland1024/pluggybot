"""Guards for the per-errand energy model (issue #15).

economy/energy.py prices every errand. The loop with no mind gates on the
price, because `needs_charge` is checked BETWEEN errands and never inside one,
so a job bigger than what is left in the pack cannot be survived by any
charging policy -- and a mind is shown the same measured price to weigh for
itself (issue #115). What these hold down:

  1. THE ARITHMETIC HAS FOUR ANSWERS, not two. "charge and try again", "this
     world can never do that" and "this cell was always too small for this"
     want different things from the mission loop, and collapsing any pair of
     them writes either a charge/defer spin or a deleted capability.
  2. THE MARGIN IS ALL-OR-NOTHING: a world whose charged pack funds its
     dearest job plus the return trip keeps the whole reserve, and one that
     cannot keeps none. A margin charged on a battery smaller than one
     errand refuses every job in that world forever.
  3. AN ERRAND THAT WILL NOT FIT IS DEFERRED, NOT STARTED, by the loop with
     no mind (`_afford_next`, rail two; a mind's are off).
  4. NOTHING SPINS. An errand that cannot be paid for after two charges is
     given up on, and one no pack here could cover is dropped on sight.
  5. THE MODEL IS TOLD, and told only what was measured. Costs ride the
     cached prefix and the pack the volatile turn -- the numbers, never the
     verdict (`model_state`); an unmeasured action is priced for the GATE
     and never printed to the model as though somebody had measured it.
"""

import json
from dataclasses import replace
from pathlib import Path

import mujoco
import pytest

from pluggybot import lifecycle as lc
from pluggybot.economy import energy as en
from pluggybot.humanoid import world as humanoid_world
from pluggybot.lifecycle import HUMANOID_HOME
from pluggybot.mind import overseer as ov
from pluggybot.mind.thoughts import GOALS, ThoughtFiles
from pluggybot.mission.errand import Errand

RESERVE = humanoid_world.RESERVE_WH    # the house's return-trip reserve
DEMO_WH = humanoid_world.DEMO_WH       # ...a test's pack, which keeps it too
HOSTING_WH = humanoid_world.PACK_WH    # what the deployment actually runs
SMALL_WH = 30.0                        # a pack too small to keep it (the demo pack before #560)


def table(**kw) -> en.EnergyModel:
  spec = {"world": "test", "errand_wh": {"open_drawer": 7.08, "open_door": 5.72,
                                         "place_cube": 4.70, "open_chest": 5.98}}
  spec.update(kw)
  return en.EnergyModel(**spec)


def job_errand() -> Errand:
  """A job's errand as the gate prices it: the drawer's, by its table row
  (`Errand.task` off the name's prefix)."""
  return Errand(name="open_drawer:drawer")


# ---- 1. three answers, not two ----------------------------------------------


@pytest.mark.parametrize("energy_wh, charged_wh, cost_wh, want, runs", [
  # A pack that funds margins with plenty in it: just do the job.
  (30.0, 36.0, None, en.OK, True),
  # The same pack, nearly flat: the job fits a full charge, so charge first.
  (10.0, 36.0, None, en.CHARGE_FIRST, False),
  # A pack that funds margins and still cannot cover THIS job -- which can
  # only be a job priced above the table, i.e. a task's own per-kind
  # estimate. Never, in this world.
  (30.0, 36.0, 20.0, en.BEYOND, False),
  # A DEMO cell, which has no margin to fund: smaller than its jobs on
  # purpose, so the job is attempted and the cell is what gets named.
  (5.0, 5.0, None, en.OVERSPEND, True),
])
def test_affordability_has_a_now_a_later_a_never_and_a_demo_cell(
    energy_wh, charged_wh, cost_wh, want, runs):
  """Four answers, three loop behaviours, and a boolean cannot express any of
  it. `charge_first` returned as `beyond` refuses work a top-up would allow;
  `beyond` returned as `charge_first` is the loop charging and retrying
  forever; `overspend` returned as `beyond` deletes a job from a cell that
  was always too small for it and ran it anyway."""
  fit = table().afford("open_chest", energy_wh=energy_wh, charged_wh=charged_wh,
                       reserve_wh=RESERVE, cost_wh=cost_wh)
  assert fit.state == want, fit.why()
  assert fit.ok is runs


def test_the_why_line_says_which_of_the_four_it_is():
  """The narration channel is what a person watching reads, and "deferred",
  "given up on" and "this cell was always too small" must not look the same
  on the wire -- the same argument `Decision.source` is built on."""
  t = table()

  def why(**kw) -> str:
    return t.afford("open_chest", reserve_wh=RESERVE, **kw).why()

  assert "charging first" in why(energy_wh=10.0, charged_wh=36.0)
  assert "not possible in this world" in why(energy_wh=30.0, charged_wh=36.0,
                                             cost_wh=20.0)
  assert "smaller than this job" in why(energy_wh=5.0, charged_wh=5.0)
  assert "costs about" in why(energy_wh=30.0, charged_wh=36.0)


# ---- 2. the margin ----------------------------------------------------------


def test_a_pack_too_small_keeps_no_margin_it_cannot_fund():
  """All or nothing, on the humanoids' own table: a 30 Wh pack funds the
  dearest job but not that job AND the 19.5 Wh return trip, so it keeps none
  of the trip -- a demo cell, whose jobs run on what is left."""
  t = en.load(HUMANOID_HOME)
  assert t.dearest_wh() + RESERVE > SMALL_WH * lc.CHARGED >= t.dearest_wh()
  assert t.margin_wh(SMALL_WH * lc.CHARGED, RESERVE) == 0.0


def test_the_demo_pack_keeps_the_return_trip_as_the_served_one_does():
  """#580: the tests' pack funds the dearest job and the reserve both, so a
  day on it runs the gate the served pack runs. At 20 Wh it kept none, a
  branch the served pack never takes. A re-priced job or reserve past its
  room fails this: grow `DEMO_WH`, and re-record the fixture flown on it."""
  t = en.load(HUMANOID_HOME)
  assert t.dearest_wh() + RESERVE <= DEMO_WH * lc.CHARGED
  assert t.margin_wh(DEMO_WH * lc.CHARGED, RESERVE) == RESERVE


def test_a_hosting_pack_charges_the_whole_reserve():
  """...and the same table on a battery the deployment actually runs keeps
  the return trip in hand, which is the entire point."""
  t = en.load(HUMANOID_HOME)
  assert t.margin_wh(HOSTING_WH * lc.CHARGED, RESERVE) == RESERVE


def test_the_margin_flips_on_the_dearest_errand_not_the_mean():
  """A world that can fund its average job and not its worst one has no
  margin to keep: the errand that strands the robot is the expensive one."""
  t = table(errand_wh={"cheap": 0.1, "dear": 2.0})
  assert t.margin_wh(2.0 + 0.5, 0.5) == 0.5
  assert t.margin_wh(2.0 + 0.4, 0.5) == 0.0       # 0.1 short of the dear one


def test_a_targets_own_row_is_priced_apart_from_the_bare_action():
  """A cost key may name a TARGET (`open_drawer:far`), which wins over the
  bare action's row: two plates, or two whiteboards, were not the same trip.
  Padding the table is the fix not to reach for; a second measured row
  costs nothing and is true."""
  t = table(errand_wh={"open_drawer": 7.08, "open_drawer:far": 8.31, "open_door": 5.72})
  assert t.cost("open_drawer", "far") == t.errand_wh["open_drawer:far"] != t.cost("open_drawer")
  # ...and an unmeasured target falls back to the bare action rather than to
  # the dearest thing in the world.
  assert t.cost("open_drawer", "nowhere") == t.cost("open_drawer")
  # The margin has to survive the DEAREST thing the robot can be asked for,
  # per-target rows included, or a hosting pack could still be caught out.
  assert t.dearest_wh() >= max(t.errand_wh.values())


def test_a_task_offer_is_priced_for_the_target_it_names():
  from pluggybot.economy.tasks import TaskBoard
  board = TaskBoard(energy=table(errand_wh={"open_drawer": 7.08, "open_drawer:far": 8.31}))
  near = board.offer("open_drawer", "drawer", params={"minutes": 16})
  far = board.offer("open_drawer", "far", params={"minutes": 16})
  assert far.estimate_wh > near.estimate_wh, (near.estimate_wh, far.estimate_wh)


def test_an_unmeasured_errand_is_priced_as_the_dearest_one():
  """Pessimistic on purpose. An unpriced errand guessed cheap is the mid-
  errand death this module exists to prevent; guessed dear it is only ever a
  charge the robot did not strictly need."""
  t = table()
  assert t.cost("something_new") == max(t.errand_wh.values())
  assert en.EnergyModel(world="bare").cost("anything") == en.FALLBACK_WH


def test_a_free_errand_is_refused_at_load(tmp_path):
  """A table edited into saying an errand costs nothing is a table saying the
  one thing it must never say."""
  bad = tmp_path / "energy.json"
  bad.write_text(json.dumps({"version": en.ENERGY_VERSION,
                             "worlds": {HUMANOID_HOME: {"errandWh": {"open_drawer": 0.0}}}}))
  with pytest.raises(ValueError, match="zero or less"):
    en.load(HUMANOID_HOME, bad)


def test_a_version_this_build_does_not_know_is_refused(tmp_path):
  bad = tmp_path / "energy.json"
  bad.write_text(json.dumps({"version": en.ENERGY_VERSION + 7}))
  with pytest.raises(ValueError, match="energy version"):
    en.load(HUMANOID_HOME, bad)


def test_the_shipped_table_is_the_one_the_deploy_can_repoint(tmp_path, monkeypatch):
  """$PLUGGY_ENERGY, on the same terms as $PLUGGY_REWARDS and
  $PLUGGY_CADENCE: a mounted file, no rebuild."""
  mine = tmp_path / "energy.json"
  mine.write_text(json.dumps({"version": en.ENERGY_VERSION,
                              "worlds": {HUMANOID_HOME: {"errandWh": {"open_drawer": 3.5}}}}))
  monkeypatch.setenv(en.ENERGY_ENV, str(mine))
  assert en.load(HUMANOID_HOME).cost("open_drawer") == 3.5


def _shipped_worlds() -> list[str]:
  doc = json.loads((Path(__file__).parents[1]
                    / "src/pluggybot/economy/energy.json").read_text())
  return list(doc["worlds"])


def test_a_task_kind_is_never_priced_below_the_errand_that_discharges_it():
  """⚠ TWO TABLES, ONE TRUTH, AND THE DRIFT IS SILENT. `TaskKind.estimate_wh`
  is what a board with no row for a job prices it at, and it is a separate
  number from economy/energy.json. Under-priced, it is a robot that takes
  on a job it cannot finish.

  This is not hypothetical: `count_plants` was 0.87 Wh against a census that
  measured 1.12, which the `ENERGY ... economy/energy.json is low` narration
  line caught on a real unattended run. The dearest measured world is the
  bar, because the kind's figure is world-agnostic and the offer could be
  anywhere.
  """
  from pluggybot.economy.tasks import KINDS
  dearest: dict = {}
  for world in _shipped_worlds():
    for key, wh in en.load(world).errand_wh.items():
      # `care` and `care:feed` were the same JOB priced for different
      # targets, and the fallback has to cover the dearest of them: it is
      # what a world nobody has measured is charged, and there is no target
      # row there to correct it.
      action = key.split(":", 1)[0]
      dearest[action] = max(dearest.get(action, 0.0), wh)
  for name, spec in KINDS.items():
    floor = dearest.get(spec.task)
    if floor is None:
      continue                          # nothing measured for it yet
    assert spec.estimate_wh >= floor - 1e-9, (
      f"{name} is priced at {spec.estimate_wh} Wh against a measured "
      f"{floor} Wh {spec.task} -- re-run scripts/energy_spike.py")


def test_every_shipped_world_prices_every_job_it_offers():
  """A world that offers a job it has no measurement for prices it at the
  kind's own guess, which is not a measurement. This is the reminder to run
  scripts/energy_spike.py when a world learns a new trick."""
  from pluggybot.economy.cadence import default_cadence
  from pluggybot.economy.tasks import KINDS
  for world in _shipped_worlds():
    priced = set(en.load(world).errand_wh)
    offered = default_cadence(world).kinds
    assert offered, world
    for kind in offered:
      assert KINDS[kind].task in priced, f"{world} offers {kind} and has no cost for it"


# ---- 3 & 4. the gate in the mission loop ------------------------------------


def life_with(battery_wh: float = HOSTING_WH, errands=None, **kw) -> lc.HubLifecycle:
  """A lifecycle with nothing driving: `_afford_next` touches no physics,
  so it lives on a stub body (issue #380) and this stays a fast test."""
  from test_body import stub_life
  return stub_life(battery_wh=battery_wh, errands=errands or [], **kw)


def test_an_errand_that_will_not_fit_is_deferred_and_stays_queued():
  """THE ACCEPTANCE CRITERION, as arithmetic: an errand whose cost exceeds
  what the pack can spend is not started. Deferred, not dropped -- the job is
  still the job, and the answer is a charge."""
  life = life_with(errands=[job_errand()])
  life.battery.energy_wh = 0.8            # short of the drawer's 7.503 + the 19.5 reserve
  assert life._afford_next() is False
  assert len(life.errands) == 1, "a deferred errand must survive the charge"
  assert any("DEFER" in line for line in life.log), life.log


def test_the_same_errand_runs_once_the_pack_can_pay_for_it():
  life = life_with(errands=[job_errand()])
  life.battery.energy_wh = life.energy.cost("open_drawer") + RESERVE + 1.0
  assert life._afford_next() is True
  assert len(life.errands) == 1


def test_an_errand_no_charge_could_cover_is_dropped_not_deferred():
  """⚠ THE SPIN. `beyond` deferred would be: charge, still short, charge
  again, forever -- a robot that never does anything, wearing a safety
  feature's clothes. It is dropped, said out loud, and the loop moves on."""
  life = life_with(errands=[Errand(name="huge", task="open_drawer",
                                   estimate_wh=HOSTING_WH)])
  assert life._afford_next() is True       # nothing left to gate
  assert life.errands == []
  assert any("SKIP" in line and "not possible in this world" in line
             for line in life.log), life.log


def test_the_hosting_pack_funds_the_dearest_job_with_the_reserve_intact():
  """No shipped world offers a job bigger than its own charged pack, so
  `overspend` is reachable only synthetically -- and it stays guarded
  there, in `test_affordability_has_a_now_a_later_a_never_and_a_demo_cell`,
  which builds its own too-small cell. The four answers still exist and
  still must not collapse; a future world that exercises the fourth is
  flown again. The pack the deployment runs funds the dearest job with the
  return trip in hand."""
  # the dearest row's job, whichever it is, as the board prices its offer
  from pluggybot.economy.tasks import KINDS
  board = lc.task_board(world=HUMANOID_HOME)
  rows = en.load(HUMANOID_HOME).errand_wh
  kind = max(rows, key=rows.get)
  target = lc.world_targets(HUMANOID_HOME, procedures=True)[KINDS[kind].target_kind][0]
  job = board.offer(kind, target, t=0.0)
  errand = Errand(name=f"{kind}:{target}", task_id=job.id, estimate_wh=job.estimate_wh)
  life = life_with(battery_wh=HOSTING_WH, errands=[errand])
  assert errand.estimate_wh == life.energy.dearest_wh() == life.energy.cost(kind)
  assert life.energy.dearest_wh() + RESERVE <= life.charged_wh, \
      "the hosting pack no longer holds reserve + the dearest job"
  assert life._afford_next() is True
  assert len(life.errands) == 1
  assert not any("smaller than this job" in line for line in life.log), \
      "the hosting pack went back to overspending"


def test_an_errand_deferred_too_often_is_given_up_on():
  """The other spin, and a different fault: the pack COULD hold this job and
  does not, which means charging is what is broken. Two goes, then the errand
  is dropped rather than blocking the queue behind it."""
  life = life_with(errands=[job_errand()])
  life.battery.energy_wh = 0.8
  for _ in range(lc.MAX_ERRAND_DEFERRALS):
    assert life._afford_next() is False    # ...charge would go here
  assert life._afford_next() is True
  assert life.errands == []
  assert any("giving up on it" in line for line in life.log), life.log


def test_a_task_errand_is_priced_by_its_own_kind_not_by_the_action():
  """A task's estimate knows which target it is being asked about; a
  per-action figure cannot. The task's has to win, or a far target is
  priced as the near one."""
  life = life_with()
  errand = job_errand()
  errand.estimate_wh = 3.0
  assert life.affords(errand).cost_wh == 3.0
  errand.estimate_wh = 0.0
  assert life.affords(errand).cost_wh == en.load(HUMANOID_HOME).cost("open_drawer")


def test_a_pack_with_no_margin_spends_what_it_holds():
  """A pack too small to fund the margin (above) has `spendable_wh` the
  whole pack, and what the WORLD can offer is a whole charged pack -- the
  other side of the all-or-nothing rule from the hosting test below."""
  life = life_with(battery_wh=SMALL_WH)
  life.battery.energy_wh = RESERVE - 1.0
  assert life.reserve_margin_wh == 0.0
  assert life.spendable_wh == pytest.approx(RESERVE - 1.0)
  assert life.fundable_wh == pytest.approx(SMALL_WH * lc.CHARGED)


def test_a_hosting_pack_keeps_the_return_trip_out_of_a_job_s_budget():
  life = life_with(battery_wh=HOSTING_WH)
  life.battery.energy_wh = RESERVE + 3.0
  assert life.reserve_margin_wh == RESERVE
  assert life.spendable_wh == pytest.approx(3.0)


def test_a_charge_timeout_is_sized_against_the_pack_it_has_to_fill():
  """⚠ A TIMEOUT IN SECONDS IS A TIMEOUT IN WATT-HOURS. 400 s was right for a
  0.7 Wh cell and quietly ended the deployed 8 Wh one at about two thirds,
  narrating "CHARGE complete (65 %)" every cycle."""
  demo = life_with(battery_wh=DEMO_WH)
  host = life_with(battery_wh=HOSTING_WH)
  rate = en.load(HUMANOID_HOME).charge_w
  assert demo.charge_timeout >= demo.charged_wh * 3600.0 / rate
  assert demo.charge_timeout >= lc.CHARGE_TIMEOUT_MIN
  # Long enough to actually put a hosting pack's worth in at the measured
  # net rate, with the slack a real press needs.
  assert host.charge_timeout >= host.charged_wh * 3600.0 / rate
  assert host.charge_timeout > demo.charge_timeout


# ---- 5. what the model is shown ---------------------------------------------


def priced_menu():
  """The humanoids' menu with a measured cost on it. Their own menu names no
  errand the table prices (a job's price rides its offer), so the cost is
  put on: what is under test is where a cost rides, not what it is."""
  menu = ov.Menu.for_world(HUMANOID_HOME, lc.board_book(HUMANOID_HOME))
  return replace(menu, costs_wh={"explore": 4.2})


def test_the_costs_ride_the_cached_prefix_and_not_the_turn():
  """What an errand costs is a property of the world, so it belongs in the
  stable half. Putting it in the volatile turn would invalidate the prompt
  cache on every call for a number that never changes -- the classic silent
  invalidator docs/Overseer.md §6 is about."""
  menu = priced_menu()
  prompt = ov.system_prompt(ThoughtFiles(texts={GOALS: "be useful"}), menu,
                             ov.default_table())
  text = prompt[0]["text"]
  assert "energyCostWh" in text
  assert '"explore": 4.2' in text


def test_only_measured_costs_are_shown_to_the_model():
  """⚠ `cost()` answers for ANY name, because the gate has to price an
  unmeasured errand at something. Printing that fallback would tell the model
  that `idle` costs 7 Wh -- false, and exactly the confident wrong number
  the rest of this design keeps out of the prompt."""
  t = en.load(HUMANOID_HOME)
  assert t.as_context(("idle", "explore", "open_drawer")) == {"open_drawer": 7.503}
  assert t.cost("idle") == t.dearest_wh(), "the gate still prices it"
  menu = ov.Menu.for_world(HUMANOID_HOME, lc.board_book(HUMANOID_HOME))
  assert set(menu.costs_wh) <= set(t.errand_wh)
  for free in ("idle", "explore", "charge", "take_task"):
    assert free not in menu.costs_wh


def test_an_order_filters_on_what_the_world_can_do_never_on_the_pack_now():
  """⚠ IMPOSSIBLE, NOT UNWISE (`order_runnable`). An order with nothing to
  act on -- a job when none is on offer -- is filtered; one the pack cannot
  pay for THIS SECOND is dangerous and runs anyway -- an agent that sets a
  fatal order and dies of it is the result."""
  menu = ov.Menu.for_world(HUMANOID_HOME, lc.board_book(HUMANOID_HOME))
  flat = {"decisions": 0, "battery": {"fraction": 0.0, "wh": 0.0}}
  assert ov.order_runnable(menu, "explore", flat)
  assert not ov.order_runnable(menu, "take_task", flat)


def test_the_context_carries_what_the_pack_can_actually_spend():
  """`wh` is what is in the pack; `spendableWh` is what a job may cost. They
  differ by the margin, and on a hosting pack that difference is the whole
  guard -- a model shown only `wh` would plan against energy it is not
  allowed to spend."""
  life = life_with(battery_wh=HOSTING_WH)
  life.battery.energy_wh = RESERVE + 3.0
  state = ov.context_for(life)
  assert state["battery"]["wh"] == pytest.approx(RESERVE + 3.0)
  assert state["battery"]["spendableWh"] == pytest.approx(3.0)


def test_the_prompt_still_never_carries_a_hidden_answer():
  """The energy block is new context, and new context is a new chance to
  leak. Same claim as `test_the_prompt_never_carries_a_hidden_answer`, made
  again against the half of the prompt this issue touched."""
  text = ov.system_prompt(ThoughtFiles(texts={GOALS: "be useful"}), priced_menu(),
                          ov.default_table())[0]["text"]
  assert "truth" not in text.lower().split("energycostwh")[-1]


# ---- 3, the gate and the cap -------------------------------------------------

#: About the SMALLEST pack in the margin regime here: the dearest job, the
#: place laid from the kitchen's shelf at 25.164 Wh, plus the 19.5 Wh reserve
#: must fit a charged pack -- capacity >= 44.664 / 0.9 = 49.63, so 49.7 -- and these
#: cost one short charge. The regime is what is under test, not the capacity -- the hosting
#: pack is the same arithmetic with more room in it. A pack below the floor
#: silently drops to zero margin (the all-or-nothing rule), which is exactly
#: what the first assertion catches.
MARGIN_PACK_WH = 49.7


# What regresses is a RULE -- an inequality in `_afford_next`, the loop bound
# in `charge()`, the two factors of `charge_timeout` agreeing -- pinned first,
# then a charge on the stub (issues #158, #380). What only physics
# adds is the press's real rate and an errand's real cost: measurements,
# `scripts/energy_spike.py`'s, folded into energy.json.


def test_the_gate_refuses_an_errand_the_pack_cannot_finish_and_permits_one_it_can():
  """The rule the day below runs on: `_afford_next` is False when cost plus
  the return-trip reserve exceeds what is in the pack, and True when it
  does not. Shown to fail with `_afford_next` returning True
  unconditionally, which is the regression that day was written for.
  """
  life = life_with(battery_wh=MARGIN_PACK_WH)
  assert life.reserve_margin_wh == RESERVE, "not in the margin regime"
  cost = life.energy.cost("open_drawer")
  assert cost + RESERVE <= life.charged_wh, "the drawer must be fundable"

  # Just short of cost + reserve: the gate must send the robot to charge.
  life.errands = [job_errand()]
  life.battery.energy_wh = cost + RESERVE - 0.01
  assert life._afford_next() is False, "started an errand it could not finish"
  assert life.errands, "a deferred errand was dropped rather than kept"
  # Just over: the same errand runs.
  life.errands = [job_errand()]
  life.battery.energy_wh = cost + RESERVE + 0.01
  assert life._afford_next() is True, "refused an errand the pack covers"


def test_the_charge_loop_is_bounded_by_the_scaled_cap_not_the_old_constant():
  """The wiring the table-rate charge below runs through: `charge()` gives
  a cycle `self.charge_timeout` seconds, sized to THIS pack, and not the
  flat `CHARGE_TIMEOUT` that ended every deployed charge at 65 %.

  The press is FAKED -- the stub's hold advances the sim clock and steps no
  physics -- and the pack is held below full, so the loop runs to its bound
  and the bound is what is measured. Shown to fail by putting
  `CHARGE_TIMEOUT` back in place of `self.charge_timeout` in
  `HubLifecycle.charge_routine`: the elapsed time collapses to 400 s.
  """
  life = life_with(battery_wh=HOSTING_WH, charge_scale=1.0)
  assert life.charge_timeout > lc.CHARGE_TIMEOUT, "pick a bigger pack"

  def fake_press(seconds):
    life.data.time += float(seconds)
    return
    yield
  life.body.dock_hold_routine = fake_press
  life.charging_now = True                   # the pins conduct throughout
  life.battery.energy_wh = 0.9               # ...and it never fills

  t0 = life.data.time
  life.charge()
  elapsed = life.data.time - t0
  assert elapsed == pytest.approx(life.charge_timeout, abs=1.0), \
      f"the cycle ran {elapsed:.0f} s against a cap of {life.charge_timeout:.0f}"
  assert elapsed > lc.CHARGE_TIMEOUT * 1.5, \
      "the loop is still reading the flat 400 s constant"


@pytest.mark.parametrize("scale", [1.0, 2.0, 5.0])
@pytest.mark.parametrize("pack_wh", [0.7, 6.0])
def test_the_scaled_cap_still_clears_the_time_a_full_charge_takes(pack_wh,
                                                                  scale):
  """The two factors of `charge_timeout` agreeing: the cap divides by the
  scale and so does the fill time, so at every scale the cap stays
  `CHARGE_TIMEOUT_SLACK` above what a charge from empty actually needs.
  The two ways it goes wrong -- forget the SLACK and a press that drops
  contact once is cut off short of full; forget the FLOOR and a small
  pack's cap shrinks under the time it takes to seat the pins -- are each
  a mutation this catches. The rate is the SLOWEST measured press, which
  is the one the cap has to cover.
  """
  life = life_with(battery_wh=pack_wh, charge_scale=scale)
  fill_s = life.charged_wh * 3600.0 / (life.energy.charge_w * scale)
  assert life.charge_timeout >= fill_s * lc.CHARGE_TIMEOUT_SLACK * 0.999, \
      "the cap sits under the slack a real press needs"
  assert life.charge_timeout >= lc.CHARGE_TIMEOUT_MIN, \
      "the floor is gone: a small pack gets less than it takes to seat the pins"


@pytest.mark.parametrize("scale", [1.0, 5.0])
def test_a_charge_at_the_tables_own_rate_completes_inside_its_cap(scale):
  """⚠ A TIMEOUT IN SECONDS IS A TIMEOUT IN WATT-HOURS, through `charge()`:
  a 60 Wh pack from 0.9 Wh, on a stub whose pins net exactly the table's
  `chargeW` -- the slowest press measured -- reaches CHARGED rather than
  hitting its cap partway up and narrating "CHARGE complete (65 %)", which
  is what the deployed 8 Wh sim once did. At 1x that takes longer than the
  old flat 400 s; at 5x it fits a cap five times tighter (and floored).
  Whether a real press nets the table's rate is
  `scripts/energy_spike.py`'s to measure.

  Shown to fail by putting `CHARGE_TIMEOUT` back in place of
  `self.charge_timeout` in `HubLifecycle.charge_routine`.
  """
  from pluggybot.body import STUB_WORLD, StubBody

  from test_body import stub_life
  cfg = lc.world_config(HUMANOID_HOME)
  # The stub's clock at 10 ms rather than 2: the press in a fifth of the
  # steps, and nothing the stub steps is physics.
  model = mujoco.MjModel.from_xml_string(
    STUB_WORLD.replace("<worldbody>", '<option timestep="0.01"/><worldbody>'))
  body = StubBody(model, mujoco.MjData(model), grid_bounds=cfg["grid_bounds"])
  # 60 Wh: a pack the table's press takes longer than the old 400 s to fill
  life = stub_life(body=body, battery_wh=60.0, errands=[], charge_scale=scale)
  life.battery.draw_w = life.battery.charge_w - life.energy.charge_w
  life.battery.energy_wh = 0.9
  topped: list[float] = []
  life.say_hooks.append(
    lambda _t, msg: topped.append(life.battery.fraction)
    if msg.startswith("CHARGE complete") else None)
  t0 = float(life.data.time)
  assert life.go_charge(), "never reached the station"
  life.charge()
  took = float(life.data.time) - t0
  assert topped and topped[0] >= lc.CHARGED, \
      f"the charge stopped at {(topped or [0])[0]:.1%} -- the cap and the rate disagree"
  assert life.charge_cycles == 1 and took < life.charge_timeout
  if scale == 1.0:
    assert took > lc.CHARGE_TIMEOUT, "the premise: longer than the old flat cap"


# ---- 6. what `scripts/energy_spike.py` prices, and from where ----------------


def _energy_spike(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import energy_spike
  return energy_spike


def test_energy_spike_writes_no_row_a_job_was_not_priced_for(monkeypatch, tmp_path):
  """`--write` folds what was measured into the energy table, but never a
  job flown with its area forgotten (a first search of the map is never
  priced), nor one whose pack ran dry (the pack stops at 0 Wh, the job
  does not), nor a kind its world offers no robot (the dearest row prices
  every errand without one), nor anything of a run in a house the
  instrument put the shop's stock (#736's review), the loading zone's
  tags (#761's) or the checkout (#764's) into, which the served house is
  not -- and its note only where something was written."""
  spike = _energy_spike(monkeypatch)
  path = tmp_path / "energy.json"
  before = {"worlds": {HUMANOID_HOME: {"errandWh": {"set_table": 9.0}, "chargeW": 300.0,
                                       "measuredOn": "old"}}}
  path.write_text(json.dumps(before))
  row = {"wh": 8.5, "remembered": True}
  spike.fold({"actions": {"set_table": dict(row)}, "stock": True, "chargeW": 330.0}, path,
             HUMANOID_HOME, "new")
  assert json.loads(path.read_text()) == before, "a stocked house's run written"
  spike.fold({"actions": {"set_table": dict(row)}, "stock": False, "loading": True,
              "chargeW": 330.0}, path, HUMANOID_HOME, "new")
  assert json.loads(path.read_text()) == before, "a run with the loading zone's tags put in written"
  spike.fold({"actions": {"set_table": dict(row)}, "stock": False, "loading": False,
              "checkout": True, "chargeW": 330.0}, path, HUMANOID_HOME, "new")
  assert json.loads(path.read_text()) == before, "a run with the checkout put in written"
  spike.fold({"actions": {"take_points": dict(row), "open_door": dict(row, remembered=False),
                          "set_table": dict(row, dry=True)},
              "stock": False}, path, HUMANOID_HOME, "new")
  assert json.loads(path.read_text()) == before, \
      "an unoffered kind's, a forgotten area's or a dry pack's row written"
  spike.fold({"actions": {"set_table": dict(row)}, "stock": False, "chargeW": 330.0}, path,
             HUMANOID_HOME, "new")
  block = json.loads(path.read_text())["worlds"][HUMANOID_HOME]
  assert (block["errandWh"], block["chargeW"], block["measuredOn"]) == ({"set_table": 8.5}, 330.0, "new")


def test_energy_spike_finds_every_tag_a_reference_finds_before_it_flies(monkeypatch):
  """A job is priced from its station with its area remembered: every tag
  its reference's procedures `find` is found first, round the address its
  `find` searches round -- so no first search of the map is priced. The
  counter's row aside: its prop's own tag is found, its neighbours seen
  with it. Unfound, the shop's shelf's walk (`solutions.STOCK_APPROACH`)
  searched the shop for the store's left tag inside the job (#736)."""
  import re
  from pluggybot.challenge import solutions
  from pluggybot.home import jobs, storeroom
  spike = _energy_spike(monkeypatch)
  for kind, target in solutions.TARGETS.items():
    if jobs.area_of(target) is storeroom:
      continue
    runs = solutions.PROCEDURES[kind]
    sources = (*solutions.LIBRARY.get(kind, ()), *(runs if isinstance(runs, tuple) else (runs,)))
    finds = [(int(t), float(x), float(y)) for s in sources
             for t, x, y in re.findall(r"\bfind\(\s*(\d+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)", s)]
    assert finds and len(finds) == sum(len(re.findall(r"\bfind\(", s)) for s in sources), kind
    at = spike.address_of(target)
    for tag, x, y in finds:
      assert tag in spike.found_first(kind), (kind, tag)
      assert (x, y) == pytest.approx((at["x"], at["y"]), abs=1e-4), (kind, tag)


def test_energy_spike_flies_the_shelf_in_a_house_its_stock_is_put_into(monkeypatch):
  """The served house has the shop's stock (`store.SERVED`, #736), so the
  instrument flies the house as served, the shelf priced or not, and puts no
  second stock into it (a repeated name); in a house served without it, it
  puts it in, put away, where the shelf is priced -- as `solve.py --feature
  shelf` does -- and leaves the house as served otherwise."""
  from pluggybot.home import store
  spike = _energy_spike(monkeypatch)
  assert store.SERVED and not spike.stocked(("stock_shelf",))
  assert store.present(spike.world_model(HUMANOID_HOME, ("stock_shelf",)))
  assert store.present(spike.world_model(HUMANOID_HOME, ("set_table", "open_drawer")))
  monkeypatch.setattr(store, "SERVED", False)
  assert spike.stocked(("stock_shelf",)) and not spike.stocked(("set_table", "open_drawer"))
  assert store.present(spike.world_model(HUMANOID_HOME, ("stock_shelf",)))
  assert not store.present(spike.world_model(HUMANOID_HOME, ("set_table", "open_drawer")))


def test_energy_spike_prices_the_far_shelf_in_a_house_its_racks_tags_are_put_into(monkeypatch):
  """The served house has the loading zone's rack's tags (`store.LOADING`,
  #761) since its job is offered, so the instrument flies the house as
  served and puts none in; in a house served without them, it puts them
  into its own where the shelf stocked from there is priced, as `solve.py
  --feature far` does -- BEFORE the world's places are listed and its model
  built, which both read the flag: built first, its house had no 85 and the
  job's finds searched for nothing (#761's review) -- and never where no
  such job is priced."""
  from pluggybot.home import store
  spike = _energy_spike(monkeypatch)
  assert store.LOADING and not spike.put_in_loading(("stock_shelf_far",))
  monkeypatch.setattr(store, "LOADING", False)       # ...and restored after
  assert not spike.put_in_loading(("stock_shelf", "set_table")) and not store.LOADING
  loading, _, cfg, model = spike.house(HUMANOID_HOME, ("stock_shelf_far",))
  assert loading and store.LOADING
  assert set(store.LOADING_TAGS) <= set(cfg["places"]), "listed without the rack's tags"
  assert store.loading_present(model), "built without the rack's tags"
  assert not spike.put_in_loading(("stock_shelf_far",)), "put in twice"


def test_energy_spike_prices_the_checkout_in_a_house_it_is_put_into(monkeypatch):
  """The served house has the shop's checkout (`checkout.SERVED`, #764) since
  its job is offered, so the instrument flies the house as served and puts
  none in; in a house served without it, it puts it into its own where the
  checkout is priced, as `solve.py --feature checkout` does -- its things,
  its tags and its register, which all read the flag, before the world is
  built -- and never where it is not priced; and it says it did, so
  `--write` folds nothing of that run."""
  from pluggybot.home import checkout
  spike = _energy_spike(monkeypatch)
  assert checkout.SERVED and not spike.put_in_checkout(("check_out",))
  monkeypatch.setattr(checkout, "SERVED", False)     # ...and restored after
  assert not spike.put_in_checkout(("stock_shelf", "set_table")) and not checkout.SERVED
  _, put_in, cfg, model = spike.house(HUMANOID_HOME, ("check_out",))
  assert put_in, "put in and not said"
  assert checkout.SERVED and checkout.present(model), "built without the checkout"
  assert set(checkout.TAGS) <= set(cfg["places"]) and cfg["register"]
  assert not spike.put_in_checkout(("check_out",)), "put in twice"


class _SpikeBody:
  """A fake body for `energy_spike`'s finds: each find remembers its tag (or
  fails), the tags it searched for in `found` and where in `nears`."""
  def __init__(self, finds=True):
    self.places, self.found, self.nears, self.finds = {}, [], [], finds

  def find_tag_routine(self, tag, near, patience):
    self.found.append(tag)
    self.nears.append(tuple(near))
    if not self.finds:
      return {"found": False, "why": "out of time", "seconds": patience}
    self.places[tag] = near
    return {"found": True, "why": "found", "seconds": 1.0}
    yield

  def run(self, routine):
    try:
      while True:
        next(routine)
    except StopIteration as done:
      return done.value


class _SpikeLife:
  """A fake life round `_SpikeBody`: its first `drops` dockings forget every
  place, as a station's fix that moves the belief does (#681)."""
  def __init__(self, drops, finds=True):
    self.body, self.drops, self._put_away_step = _SpikeBody(finds), drops, lambda: None

  def go_charge(self):
    if self.drops:
      self.drops -= 1
      self.body.places.clear()
    return True

  def charge(self):
    pass


def test_energy_spike_finds_an_area_again_that_a_stations_fix_dropped(monkeypatch):
  """A station's fix that moves the belief drops the map and its places
  (#681), so a job's area found and then docked at may be forgotten as the
  job is taken: found again from the station, `FIND_ROUNDS` times at most,
  and said where it never stays remembered -- never where its find failed
  (#736's review). A fake life: its find remembers the tag (or fails), its
  first `drops` dockings forget every place."""
  spike = _energy_spike(monkeypatch)
  Life = _SpikeLife
  life = Life(drops=0)
  assert spike.remember_area(life, "stock_shelf") and life.body.found == [spike.STORE_TAG]
  life = Life(drops=1)
  assert spike.remember_area(life, "stock_shelf"), "flown with its area forgotten"
  assert life.body.found == [spike.STORE_TAG] * 2
  life = Life(drops=spike.FIND_ROUNDS)
  assert not spike.remember_area(life, "stock_shelf")
  assert len(life.body.found) == spike.FIND_ROUNDS, "unbounded"
  # ...but a find that failed is no fix's: searched once, never again, and
  # the round ends there
  life = Life(drops=0, finds=False)
  assert not spike.remember_area(life, "stock_shelf")
  assert life.body.found == [spike.STORE_TAG], "a failed find searched again"
  from pluggybot.home import restaurant
  monkeypatch.setattr(restaurant, "set_out", lambda *a, **kw: None)   # ...the card's things, set out to be found
  life = Life(drops=0, finds=False)
  life.model = life.data = None
  assert not spike.remember_area(life, "set_table_pass")
  assert life.body.found == [spike.found_first("set_table_pass")[0]], "searched on past a failed find"


def test_energy_spike_finds_the_racks_tag_round_the_cart_after_the_shops(monkeypatch):
  """The shelf stocked from the loading zone (#761) has its area found as its
  reference finds it: the shop's tag 70 round the shop's address, then the
  rack's 85 -- which the reference finds from the cart's standoff, in view at
  once -- round the cart's place in front of the rack, never round the
  address: 85 is 10.75 m from it, where a search's viewpoints keep within
  7.5 m of it (#761's review)."""
  from pluggybot.home import store
  spike = _energy_spike(monkeypatch)
  at = spike.address_of(store.SHELF)
  cart = store.loading_cart_place()[:2]
  life = _SpikeLife(drops=0)
  assert spike.remember_area(life, "stock_shelf_far")
  assert life.body.found == [spike.STORE_TAG, 85], "not in the reference's order"
  assert life.body.nears == [pytest.approx((at["x"], at["y"])), pytest.approx(cart)]
