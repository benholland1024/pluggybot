"""Clearing two tables (issue #758, #560's bussing task, its second rung,
stage 1): what it stands on, each pinned without a flight (docs/Testing.md).

  1. the grader (`challenge/clears.py`) passes only what its criteria say --
     the cans in the bin, the plates and the forks in the bus tray under its
     rim, the plates one stack, the dishes never dropped, everything let go,
     in time, no fall -- each criterion failing alone for its own reason,
     each piece named by its place's card and its own tag, judged unrounded
     and shown rounded, a fall first, measured on states built in a world of
     its own;
  2. its watch reads a dish's free fall and, in the hold, a touch of a
     piece, the bus tray or the bin; a can may fall;
  3. what the second place adds -- its pieces, its card and the bus tray --
     is put away as the dishware is, set out where its draw lays it, its
     weights off a stream of its own; and THE TWO TRAYS, WHICH WEAR ONE TAG
     (98), ARE NEVER OUT TOGETHER: each kind's set-out puts the other's away,
     so do the sweep and a restart's set-out of what its save never saw;
  4. the kind is offered nowhere, in no served house, its rows paying
     nothing and shown to no mind; its sentence states the grader's numbers
     and its directions what the world holds.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot import sleeping
from pluggybot.activity import clearing as cl
from pluggybot.activity import dishware as dw
from pluggybot.body import STUB_WORLD
from pluggybot.challenge import clears, lid
from pluggybot.economy import scoring
from pluggybot.economy.tasks import HAND_JOBS, KINDS, MAX_DESCRIPTION
from pluggybot.evaluation import counter as ct
from pluggybot.home import restaurant
from pluggybot.home import world as hw
from pluggybot.perception import tags
from pluggybot.perception.cull import CAST_GROUPS, PARKED_GROUP, UNCULLED_GROUPS

SRC = Path(__file__).parent.parent / "src" / "pluggybot"
KIND = "clear_tables"
TABLE_1 = f"dining_table_{ct.TABLES_I}"


def _world(draw: int = 0, part=None, asleep: bool = False, tables: bool = True,
           clearing: bool = True):
  """The stub's floor, the house's dining tables 0 and 1 on it, the place's
  dishware and -- `clearing` -- what a table cleared adds and -- `tables`
  -- what the second place adds, all put away (`restaurant.attach`,
  `attach_clearing`, `attach_tables`), compiled; and, given `part` ((x, y,
  z), half), a robot's part there: a box on a free joint, named `part`.
  `asleep`: the world sleeps as the served house does (#779)."""
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  hx, hy, hz = hw.DINING_TABLE_HALF
  for i in (hw.SET_TABLE, ct.TABLES_I):
    tx, ty = hw.DINING_TABLES[i]
    body = spec.worldbody.add_body(name=f"dining_table_{i}", pos=[tx, ty, 0.0])
    for suffix, c, h in hw.table_geoms(hx, hy, 2 * hz):
      body.add_geom(name=f"dining_table_{i}_{suffix}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=list(h), pos=list(c))
  if part is not None:
    at, half = part
    leg = spec.worldbody.add_body(name="part", pos=list(at))
    leg.add_freejoint()
    leg.add_geom(name="part", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3)
  restaurant.attach(spec, draw)
  if clearing:
    restaurant.attach_clearing(spec, draw)
  if tables:
    restaurant.attach_tables(spec, draw)
  if asleep:
    sleeping.enable(spec, ())
  model = spec.compile()
  return model, mujoco.MjData(model)


def _set_out(k: int = 3, **kw):
  model, data = _world(**kw)
  restaurant.set_out(model, data, restaurant.TABLE, k, kind=KIND)
  mujoco.mj_forward(model, data)
  return model, data


def _container(model, data, name: str) -> tuple[np.ndarray, np.ndarray]:
  b = model.body(name).id
  return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()


def _put(model, data, piece: str, container: str, local, z_over: float = 0.0, quat=None) -> None:
  """A piece placed by hand at `local` (x, y) in a container's frame, its
  origin `z_over` over the container's floor's top, still."""
  origin, rot = _container(model, data, container)
  at = origin + rot @ np.array([local[0], local[1], 0.0])
  at[2] = origin[2] + clears.FLOOR[container] + z_over
  dw._pose(model, data, model.body(piece).id, tuple(at), quat or [1.0, 0.0, 0.0, 0.0])


def _cleared(model, data, offset: float = 0.0) -> None:
  """The tables cleared by hand: the plates stacked in the bus tray, table
  1's on table 0's, `offset` m off its middle; the forks on the tray's floor
  beside the stack; the cans in the bin."""
  _put(model, data, "plate", cl.BUS_TRAY, (0.0, -0.08))
  _put(model, data, "plate_t1", cl.BUS_TRAY, (offset, -0.08), dw.PLATE_H)
  _put(model, data, "fork", cl.BUS_TRAY, (-0.05, 0.12))
  _put(model, data, "fork_t1", cl.BUS_TRAY, (-0.05, 0.16))
  _put(model, data, "can", "bin", (0.0, -0.06))
  _put(model, data, "can_t1", "bin", (0.0, 0.06))
  mujoco.mj_forward(model, data)


def _watch(**kw):
  """A watch's readings as the grader reads them: nothing dropped, no fall,
  nothing touched in the hold -- or `kw`'s."""
  w = SimpleNamespace(highest={p: 0.08 for p in clears.PIECES},
                      fastest_free={p: 0.1 for p in clears.PIECES}, worst_tilt=0.1,
                      touched=set(), n_falls=0)
  for k, v in kw.items():
    if isinstance(v, dict):
      getattr(w, k).update(v)
    else:
      setattr(w, k, v)
  w.falls = lambda: w.n_falls
  return w


def _graded(model, data, watch=None, held: float = clears.HOLD_S, elapsed: float = 400.0,
            limit: float = 2400.0):
  """The verdict on the world as it stands, called at `elapsed` and
  measured again `held` later (the world unchanged), as a job's grade is."""
  at_call = clears.measure(model, data)
  settled = dict(clears.measure(model, data))
  settled["t"] = at_call["t"] + held
  m = clears.measurements(at_call, settled, watch or _watch(), started=at_call["t"] - elapsed,
                          limit_s=limit)
  return clears.eval_clears(m)


def _named(piece: str) -> str:
  card = 93 if piece in ("plate", "fork", "can") else 100
  what = piece.removesuffix("_t1")
  return f"{what} at card {card} (tag {clears.TAG[piece]})"


# ---- the grader: each criterion fails alone -----------------------------------------


def test_two_tables_cleared_and_let_go_in_time_pass():
  model, data = _set_out()
  _cleared(model, data, offset=0.012)
  ok, metrics, why = _graded(model, data)
  assert ok, why
  assert why == ("the tables cleared in 400 s -- the plates stacked 1.2 cm apart, the forks in "
                 "the bus tray, the cans in the bin -- and let go"), why
  assert metrics["stack"]["order"] == ["plate", "plate_t1"]
  for p in clears.PIECES:
    assert metrics[p]["inM"] > 0 and metrics[p]["underRimM"] > 0, p


def test_each_piece_is_named_by_its_places_card_and_its_own_tag():
  """Two places, one drawing each: a reason says which (#758's words: each
  card's tag, each piece's)."""
  assert [clears._named(p) for p in clears.PIECES] == [
    "plate at card 93 (tag 90)", "fork at card 93 (tag 92)", "plate at card 100 (tag 102)",
    "fork at card 100 (tag 104)", "can at card 93 (tag 95)", "can at card 100 (tag 105)"]


def test_the_set_out_as_it_stands_is_nowhere_near_cleared():
  model, data = _set_out()
  ok, _, why = _graded(model, data)
  assert not ok
  for p in clears.PIECES:
    assert why.count(f"the {_named(p)} ended ") == 1, (p, why)
  assert why.count("must rest in the bus tray") == 1 and why.count("must rest in the bin") == 1


def test_a_can_left_at_the_second_place_fails_naming_it_alone():
  model, data = _set_out()
  _cleared(model, data)
  x, y, yaw = ct.tables_set_out(3).pieces["can_t1"]
  dw._pose(model, data, model.body("can_t1").id, (x, y, ct.TABLE_H), dw._yaw_quat(yaw))
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the can at card 100 (tag 105) ended "), why
  assert "cm from the bin's middle, " in why, why
  assert why.endswith("cm past its walls: each piece of trash must rest in the bin, its middle "
                      "inside its walls and its lowest point under its rim"), why
  assert "bus tray" not in why and "card 93" not in why, why


def test_a_fork_left_on_the_first_table_fails_naming_it_alone():
  model, data = _set_out()
  _cleared(model, data)
  x, y, yaw = ct.tables_set_out(3).pieces["fork"]
  dw._pose(model, data, model.body("fork").id, (x, y, ct.TABLE_H), dw._yaw_quat(yaw))
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the fork at card 93 (tag 92) ended "), why
  assert why.endswith("cm past its walls: each dish must rest in the bus tray, its middle inside "
                      "its walls and its lowest point under its rim"), why
  assert "the bin" not in why and "card 100" not in why, why


def test_a_fork_resting_on_the_stacked_plates_is_over_the_rim_and_fails():
  """#757's criterion 1, kept: every dish's lowest point under the tray's
  rim -- a fork on the upper plate's floor is 33 mm up, over the 30 mm rim."""
  model, data = _set_out()
  _cleared(model, data)
  _put(model, data, "fork", cl.BUS_TRAY, (0.0, -0.08), dw.PLATE_H + dw.PLATE_FLOOR_T)
  mujoco.mj_forward(model, data)
  ok, metrics, why = _graded(model, data)
  over = dw.PLATE_H + dw.PLATE_FLOOR_T - cl.TRAY_RIM
  assert metrics["fork"]["underRimM"] == pytest.approx(-over, abs=1e-4)
  assert not ok and why.startswith(f"the fork at card 93 (tag 92) rests {100 * over:.1f} cm over "
                                   "the bus tray's rim: each dish must rest in the bus tray"), why


def test_the_plates_must_be_one_stack_within_3_cm_flat_on_the_trays_floor():
  model, data = _set_out()
  _cleared(model, data, offset=0.035)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the plate at card 100 (tag 102) is stacked 3.5 cm off the plate at "
                            "card 93 (tag 90)'s middle: each plate's middle must be within 3 cm "
                            "of the one under it"), why
  # ...a reading past its line never printed as the line's own number (#737)
  model, data = _set_out()
  _cleared(model, data, offset=0.0302)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the plate at card 100 (tag 102) is stacked 3.02 cm off"), why
  # ...the upper plate's bottom 0.8 cm under the lower one's rim, not resting
  # on it -- and 0.4 cm over it, its lowest point over the tray's rim first,
  # in the criteria's order
  model, data = _set_out()
  _cleared(model, data)
  _put(model, data, "plate_t1", cl.BUS_TRAY, (0.0, -0.08), dw.PLATE_H - 0.008)
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the plates are not one stack: the plate at card 100 (tag 102)'s "
                            "bottom is 0.8 cm under the plate at card 93 (tag 90)'s rim: it must "
                            "lie flat on that rim, within 0.4 cm"), why
  _put(model, data, "plate_t1", cl.BUS_TRAY, (0.0, -0.08), dw.PLATE_H + 0.004)
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the plate at card 100 (tag 102) rests 0.2 cm over the bus "
                                   "tray's rim"), why
  # ...the two side by side on the tray's floor: no stack
  model, data = _set_out()
  _cleared(model, data)
  _put(model, data, "plate", cl.BUS_TRAY, (0.0, -0.10))
  _put(model, data, "plate_t1", cl.BUS_TRAY, (0.0, 0.10))
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the plates are not one stack: the plate at card "), why
  assert f"'s bottom is {100 * dw.PLATE_H:.1f} cm under the plate at card " in why, why
  # ...the lowest one 0.6 cm over the tray's floor: a world can show it only
  # with the upper one over the rim first (a plate is 28 mm tall, the rim 30),
  # so its line is pinned on the measurements alone
  model, data = _set_out()
  _cleared(model, data)
  at_call = clears.measure(model, data)
  settled = {**at_call, "t": at_call["t"] + clears.HOLD_S}
  m = clears.measurements(at_call, settled, _watch(), started=at_call["t"] - 400.0,
                          limit_s=2400.0)
  m["plate"]["overFloorM"] = 0.006
  ok, _, why = clears.eval_clears(m)
  assert not ok and why == ("the lowest plate, the plate at card 93 (tag 90), rests 0.6 cm over "
                            "the bus tray's floor: it must lie flat on the floor, within 0.4 cm"), why
  # ...the lowest one tipped 15 deg, its middle still inside the tray's walls
  model, data = _set_out()
  _cleared(model, data)
  tip = math.radians(15.0)
  _put(model, data, "plate", cl.BUS_TRAY, (0.0, -0.08), dw.PLATE_R * math.sin(tip) + 0.001,
       quat=[math.cos(tip / 2), math.sin(tip / 2), 0.0, 0.0])
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the lowest plate, the plate at card 93 (tag 90), is tipped 15 deg: it "
                            "must lie flat on the bus tray's floor, within 10 deg"), why
  # ...and the upper one tipped on the lower one's rim, its low side's edge on it
  model, data = _set_out()
  _cleared(model, data)
  _put(model, data, "plate_t1", cl.BUS_TRAY, (0.0, -0.08),
       dw.PLATE_H + dw.PLATE_R * math.sin(tip) + 0.001,
       quat=[math.cos(tip / 2), math.sin(tip / 2), 0.0, 0.0])
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the plate at card 100 (tag 102) is tipped 15 deg: it must lie flat "
                            "on the plate at card 93 (tag 90)'s rim, within 10 deg"), why


def test_a_dish_that_came_down_free_fails_and_trash_let_fall_does_not():
  model, data = _set_out()
  _cleared(model, data)
  ok, _, why = _graded(model, data, _watch(fastest_free={"fork_t1": 0.61}))
  assert not ok and why == ("the fork at card 100 (tag 104) came down at 0.6 m/s with nothing "
                            "holding it -- dropped or knocked over, not set down (no faster than "
                            "0.5)"), why
  ok, _, why = _graded(model, data, _watch(fastest_free={"plate": 0.5004}))
  assert not ok and why.startswith("the plate at card 93 (tag 90) came down at 0.5004 m/s"), why
  ok, _, why = _graded(model, data, _watch(fastest_free={"can": 2.9, "can_t1": 2.4}))
  assert ok, why


def test_something_still_touching_after_the_call_fails():
  model, data = _set_out()
  _cleared(model, data)
  ok, _, why = _graded(model, data, _watch(touched={"right_gripper_pad"}))
  assert not ok and why == ("the tables cleared, but right_gripper_pad still touched them after "
                            "the call -- let go"), why


def test_late_short_held_unmeasured_or_fallen_each_fails_for_its_own_reason():
  model, data = _set_out()
  _cleared(model, data)
  ok, _, why = _graded(model, data, elapsed=2400.4, limit=2400.0)
  assert not ok and why == "called 2400.4 s after the start, past the 2400 s the job allows", why
  ok, _, why = _graded(model, data, held=4.0)
  assert not ok and why == "measured 4.0 s after the call, not the 5 s the job asks for", why
  ok, _, why = _graded(model, data, _watch(n_falls=1))
  assert not ok and why.startswith("you fell"), why
  ok, _, why = clears.eval_clears({})
  assert not ok and why == "the tables were never measured", why
  ok, _, why = _graded(model, data, _watch(n_falls=None))
  assert not ok and why == "your falls were never counted", why


def test_a_reason_names_each_piece_once_by_its_first_fault():
  """#687's rule: each piece at fault once, by its first fault -- a dropped
  dish by its drop, never also where it ended -- and each rule once over the
  pieces it names."""
  model, data = _set_out()
  ok, _, why = _graded(model, data, _watch(fastest_free={"fork_t1": 1.1}))
  assert not ok
  assert why.count("the fork at card 100") == 1, why
  assert "the fork at card 100 (tag 104) came down at 1.1 m/s" in why, why
  assert why.count("nothing holding it") == 1


def test_the_shown_metrics_are_rounded_and_the_verdict_judged_on_the_raw():
  """2.996 cm off passes and 3.004 cm fails, each shown as 3.0, the reason
  printing the reading against its line (#737)."""
  for offset, passes in ((0.02996, True), (0.03004, False)):
    model, data = _set_out()
    _cleared(model, data, offset=offset)
    ok, metrics, why = _graded(model, data)
    assert ok is passes, why
    assert metrics["stack"]["offsetM"] == [pytest.approx(0.03, abs=1e-9)]
  assert "is stacked 3.004 cm off the plate at card 93 (tag 90)'s middle" in why, why


# ---- the watch -------------------------------------------------------------------------


def test_the_watch_reads_a_dishs_free_fall_and_a_touch_of_the_bus_tray_or_the_bin_in_the_hold():
  model, data = _set_out(part=((0.0, 0.0, 3.0), 0.03))
  part = model.geom("part").id
  body = SimpleNamespace(geom_ids=[part], falls=0, orientation=lambda: [1.0, 0.0, 0.0, 0.0])
  watch = clears.Watch(model, data, body)
  # the second place's fork let fall 12 cm onto its table; its can 30 cm
  for p, up in (("fork_t1", 0.12), ("can_t1", 0.30)):
    b = model.body(p).id
    x, y, _ = data.xpos[b]
    dw._pose(model, data, b, (x, y, ct.TABLE_H + up))
  for _ in range(400):
    mujoco.mj_step(model, data)
    watch()
  assert watch.fastest_free["fork_t1"] > clears.DROP_M_S and watch.fastest_free["can_t1"] > 1.0
  assert watch.fastest_free["plate_t1"] < 0.05 and not watch.touched
  # ...the part laid on the bus tray's rim in the hold, then on the bin's
  watch.hold()
  for name, inside, wall, top in ((cl.BUS_TRAY, cl.BUS_IN, cl.TRAY_WALL,
                                   cl.TRAY_FLOOR + cl.TRAY_RIM),
                                  ("bin", cl.BIN_IN, cl.BIN_WALL, cl.BIN_H)):
    origin, rot = _container(model, data, name)
    rim = origin + rot @ np.array([0.0, inside[1] + wall / 2, 0.0])
    dw._pose(model, data, model.body("part").id, (rim[0], rim[1], origin[2] + top + 0.03))
    watch.touched.clear()
    for _ in range(100):
      mujoco.mj_step(model, data)
      watch()
    assert watch.touched == {"part"}, name


# ---- put away, set out ---------------------------------------------------------------------


def _out(model, data, name: str) -> bool:
  """Whether a body of the table's things is set out: not where it waits
  put away."""
  at = {**restaurant.PARK_AT, **restaurant.CLEAR_PARK_AT, **restaurant.TABLES_PARK_AT}
  return not dw.parked(model, data, {name: at[name]})


def test_put_away_what_the_second_place_adds_is_in_no_cast_meets_nothing_and_is_held():
  """As the dishware is (`test_table_job.py`): each body under the floor, in
  the parked group no cast reads and no camera draws, its contacts off, a
  free piece's weight held."""
  model, data = _world()
  mujoco.mj_forward(model, data)
  assert restaurant.tables_present(model) and restaurant.away(model, data, restaurant.TABLE)
  for name in cl.TABLES_BODIES:
    b = model.body(name).id
    assert data.xpos[b][2] < 0.0, name
    geoms = range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
    assert all(model.geom_group[g] == PARKED_GROUP for g in geoms), name
    assert not any(model.geom_contype[g] or model.geom_conaffinity[g] for g in geoms), name
    if name in cl.TABLES_PIECES:
      assert model.body_gravcomp[b] == 1.0, name
  assert not mujoco.MjvOption().geomgroup[PARKED_GROUP]
  assert not CAST_GROUPS[PARKED_GROUP] and not UNCULLED_GROUPS[PARKED_GROUP]


def test_set_out_each_piece_rests_where_it_is_laid_touching_its_table_alone():
  """A second on, every piece of both places rests within a millimetre of
  where its set-out lays it, on its table, touching nothing but its table --
  the bus tray on table 1, the bin on the floor -- and put away again they
  wait under the floor, still, their weight held."""
  for k in (0, 7):
    model, data = _set_out(k)
    so = ct.tables_set_out(k)
    for _ in range(500):
      mujoco.mj_step(model, data)
    ours = {model.body(n).id: n for n in (*clears.PIECES, *clears.CONTAINERS)}
    tables = {model.body(f"dining_table_{i}").id for i in (hw.SET_TABLE, ct.TABLES_I)}
    for p in clears.PIECES:
      at = data.xpos[model.body(p).id]
      assert np.hypot(*(at[:2] - so.pieces[p][:2])) < 1e-3, (k, p)
      assert at[2] == pytest.approx(ct.TABLE_H, abs=2e-3), (k, p)
    for i in range(data.ncon):
      a = int(model.geom_bodyid[data.contact[i].geom1])
      b = int(model.geom_bodyid[data.contact[i].geom2])
      assert not (a in ours and b in ours), (k, ours[a], ours[b])
      assert (a in tables) or (b in tables), (k, a, b)
    assert data.xpos[model.body(cl.BUS_TRAY).id][2] == pytest.approx(ct.TABLE_H)
    assert data.xpos[model.body("bin").id][2] == pytest.approx(0.0)
    # ...and of #757's things only what this kind sets out: its card's place's
    # plate, fork and can, the bin
    for name in ("cup", "plate_2", "napkin", "tray"):
      assert not _out(model, data, name), (k, name)
    restaurant.put_away(model, data, restaurant.TABLE)
    for _ in range(300):
      mujoco.mj_step(model, data)
    assert restaurant.away(model, data, restaurant.TABLE), k
    assert model.ngravcomp == len(dw.PIECES) + len(cl.PIECES) + len(cl.TABLES_PIECES)


def test_the_two_trays_are_never_out_together():
  """⚠ The bus tray wears the tray's tag (98; #758's call 5), so the two are
  never out together: each kind's set-out puts the other's things away --
  the tray and #757's pieces this kind does not set out, or the bus tray and
  the second place -- and a place laid after either puts both away. Where
  they are put away already, untouched."""
  for k in (0, 5):
    model, data = _world()
    restaurant.set_out(model, data, restaurant.TABLE, k, kind="clear_table")
    assert _out(model, data, "tray") and not _out(model, data, cl.BUS_TRAY), k
    restaurant.set_out(model, data, restaurant.TABLE, k, kind=KIND)
    assert _out(model, data, cl.BUS_TRAY) and not _out(model, data, "tray"), k
    for name in ("cup", "plate_2", "napkin"):
      assert not _out(model, data, name), (k, name)
    restaurant.set_out(model, data, restaurant.TABLE, k, kind="clear_table")
    assert _out(model, data, "tray") and not _out(model, data, cl.BUS_TRAY), k
    for name in cl.TABLES_BODIES:
      assert not _out(model, data, name), (k, name)
    restaurant.set_out(model, data, restaurant.TABLE, k, kind=KIND)
    for kind in ("set_table", "set_table_pass", "set_table_shelf"):
      restaurant.set_out(model, data, restaurant.TABLE, k, kind=kind)
      for name in (*cl.BODIES, *cl.TABLES_BODIES):
        assert not _out(model, data, name), (k, kind, name)
      qpos = data.qpos.copy()
      restaurant.set_out(model, data, restaurant.TABLE, k, kind=kind)
      assert np.array_equal(data.qpos, qpos), (k, kind)


def _life(tmp_path, part=None, tables: bool = True, clearing: bool = True):
  """A humanoid world's lifecycle on a stub at the two tables (`_world`'s):
  its board, its ledger, a mind, the place's activity on its seam -- and
  `part`, a robot's part, read as a robot's."""
  from test_table_job import _Mind  # noqa: I001 -- tests/ is on sys.path
  from pluggybot.activity.base import ActivitySet
  from pluggybot.body import StubBody
  from pluggybot.economy.ledger import Ledger
  from pluggybot.economy.tasks import TaskBoard
  from pluggybot.lifecycle import HUMANOID_HOME, HubLifecycle, world_config
  model, data = _world(part=part, tables=tables, clearing=clearing)
  body = StubBody(model, data, grid_bounds=(15.0, -16.0, 26.0, -8.0))
  life = HubLifecycle(model, data, realtime=False, world=HUMANOID_HOME, body=body,
                      battery_wh=world_config(HUMANOID_HOME)["hosting_battery_wh"],
                      tasks=TaskBoard(path=str(tmp_path / "tasks.json")),
                      ledger=Ledger(path=str(tmp_path / "ledger.json")), overseer=_Mind())
  acts = ActivitySet(restaurant.activities(model, data))
  body.step_hooks.append(acts.step_hook(model, data))
  life.activities = acts
  # ...its offers drawing past the world's compiled draw (0)
  life.tasks.seq = max(life.tasks.seq, 5)
  if part is not None:
    mujoco.mj_forward(model, data)
    life._robot_geoms = {model.geom("part").id}
  return life


def _offer(life, kind: str):
  """`kind` offered at the table as the cadence offers it, its things not
  yet set out."""
  from pluggybot.lifecycle import HUMANOID_HOME, task_producer
  made, secret = task_producer(life.tasks, HUMANOID_HOME, procedures=True)._build(
    kind, restaurant.TABLE)
  return life.tasks.offer(kind, restaurant.TABLE, params=made, secret=secret, ttl=3000.0,
                          t=float(life.data.time))


def test_the_trays_are_never_out_together_through_a_restarts_set_out_unseen(tmp_path):
  """A restart sets out each job's things whose offer its save never saw
  (`set_out_unseen`): the world comes back as saved, one kind's things out,
  and the other kind's offer, made between the save and a crash, is set out
  over them -- the other tray put away, each way."""
  life = _life(tmp_path)
  m, d = life.model, life.data
  first = _offer(life, "clear_table")
  assert life._set_out_job(first) and _out(m, d, "tray")
  second = _offer(life, KIND)
  assert life.set_out_unseen(first.number) == [restaurant.TABLE]
  assert _out(m, d, cl.BUS_TRAY) and not _out(m, d, "tray")
  third = _offer(life, "clear_table")
  assert life.set_out_unseen(second.number) == [restaurant.TABLE]
  assert _out(m, d, "tray") and not _out(m, d, cl.BUS_TRAY)
  assert third.number > second.number


def test_the_sweep_puts_the_bus_tray_away_and_sets_a_held_back_set_out_out_alone(tmp_path):
  """The sweep (`_put_away_step`) puts away what no job holds -- the bus
  tray and the second place among it -- and sets out a set-out a restart
  held back for a robot standing where its things go, once it moves (#757's
  review): neither leaves the two trays out together."""
  from test_table_job import _sweep  # noqa: I001 -- tests/ is on sys.path
  away = (19.5, -12.9, 0.3)
  life = _life(tmp_path, part=(away, 0.04))
  m, d = life.model, life.data
  part = m.body("part").id
  first = _offer(life, KIND)
  assert life._set_out_job(first) and _out(m, d, cl.BUS_TRAY)
  # ...its offer lapsed: the next sweep puts every one of its things away
  assert [t.id for t in life.tasks.expire_due(float(d.time) + 3001.0)] == [first.id]
  _sweep(life)
  assert restaurant.away(m, d, restaurant.TABLE)
  for name in (*cl.TABLES_BODIES, "plate", "fork", "can", "bin"):
    assert not _out(m, d, name), name
  # ...#757's things out as a save holds them, then the part where the bus
  # tray goes and the two tables' offer made between the save and a crash:
  # the restart's set-out held back, everything put away
  second = _offer(life, "clear_table")
  assert life._set_out_job(second) and _out(m, d, "tray")
  x, y = ct.place1_to_world(*ct.TABLES_TRAY[0])
  dw._pose(m, d, part, (x, y, ct.TABLE_H + 0.05))
  mujoco.mj_forward(m, d)
  third = _offer(life, KIND)
  assert life.set_out_unseen(second.number) == []
  assert restaurant.away(m, d, restaurant.TABLE)
  _sweep(life)
  assert restaurant.away(m, d, restaurant.TABLE), "held back while the part stands there"
  dw._pose(m, d, part, away)
  mujoco.mj_forward(m, d)
  _sweep(life)
  assert _out(m, d, cl.BUS_TRAY) and not _out(m, d, "tray")
  assert third.open


def test_a_piece_asleep_put_away_wakes_where_its_set_out_lays_it():
  """#779: put away, a piece sleeps under the floor; set out, its pose is
  written, which wakes it, and it comes to rest on its table where its
  set-out lays it -- never hung asleep at the pose it slept in."""
  model, data = _world(asleep=True)
  assert sleeping.on(model)
  for _ in range(200):
    mujoco.mj_step(model, data)
  asleep = {p: int(data.tree_asleep[model.body_treeid[model.body(p).id]]) >= 0
            for p in cl.TABLES_PIECES}
  assert all(asleep.values()), asleep
  restaurant.set_out(model, data, restaurant.TABLE, 4, kind=KIND)
  so = ct.tables_set_out(4)
  for _ in range(400):
    mujoco.mj_step(model, data)
  for p in cl.TABLES_PIECES:
    at = data.xpos[model.body(p).id]
    assert np.hypot(*(at[:2] - so.pieces[p][:2])) < 1e-3 and at[2] > 0.7, (p, at)


def test_a_redraw_draws_the_second_places_pieces_off_their_own_stream():
  """`restaurant.redraw(k)` sets the second place's pieces at
  `clearing.draw_tables(k)` -- a stream of their own, in table 0's pieces'
  ranges -- beside the dishware's and a table cleared's, as ever."""
  model, data = _world(0)
  restaurant.redraw(model, data, restaurant.TABLE, 7)
  t1 = cl.draw_tables(7)
  for p in cl.TABLES_PIECES:
    b = model.body(p).id
    assert model.body_mass[b] == pytest.approx(getattr(t1, f"{p}_kg")), p
    solid = [g for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
             if not dw._is_film(model, g)]
    assert all(model.geom_friction[g][0] == pytest.approx(t1.friction) for g in solid), p
  assert t1.plate_t1_kg != dw.draw(7).plate_kg and t1.can_t1_kg != cl.draw(7).can_kg
  # ...its own stream: drawn off table 0's plate's or #757's second plate's,
  # in the same range, it would weigh what they weigh at every draw
  assert all(cl.draw_tables(k).plate_t1_kg not in (dw.draw(k).plate_kg, cl.draw(k).plate_2_kg)
             for k in range(32))
  assert cl.draw_tables(7) == cl.draw_tables(7)
  for name, (lo, hi) in cl.TABLES_RANGES.items():
    for k in range(32):
      assert lo <= getattr(cl.draw_tables(k), name) <= hi, (k, name)
  assert cl.TABLES_RANGES["plate_t1_kg"] == dw.RANGES["plate_kg"]
  assert cl.TABLES_RANGES["can_t1_kg"] == cl.RANGES["can_kg"]


def _footprint(name: str, x: float, y: float, yaw: float) -> np.ndarray:
  """A piece's outline's points, a few millimetres apart, in a place's
  frame."""
  if name in ("plate", "can"):
    r = dw.PLATE_R if name == "plate" else cl.CAN_R
    return np.array([(x + r * math.cos(a), y + r * math.sin(a))
                     for a in np.linspace(0, 2 * math.pi, 64)])
  segs = []                                # the fork: its handle and its head
  for cx, (hx, hy) in ((0.0, dw.HANDLE[:2]), (dw.HANDLE[0] + dw.HEAD[0], dw.HEAD[:2])):
    segs += [((cx - hx, -hy), (cx + hx, -hy)), ((cx + hx, -hy), (cx + hx, hy)),
             ((cx + hx, hy), (cx - hx, hy)), ((cx - hx, hy), (cx - hx, -hy))]
  c, s = math.cos(yaw), math.sin(yaw)
  pts = []
  for (a0, b0), (a1, b1) in segs:
    for t in np.linspace(0, 1, 12):
      u, v = a0 + t * (a1 - a0), b0 + t * (b1 - b0)
      pts.append((x + c * u - s * v, y + s * u + c * v))
  return np.array(pts)


def _to_place(i: int, wx: float, wy: float) -> tuple[float, float]:
  """A world point in table `i`'s place frame (`counter.place_to_world`'s
  and `place1_to_world`'s inverse)."""
  tx, ty = hw.DINING_TABLES[i]
  return wy - (ty - hw.DINING_TABLE_HALF[0]), tx - wx


def _rects_apart(pts: np.ndarray, rects) -> bool:
  return not any(((np.abs(pts[:, 0] - cx) < hx) & (np.abs(pts[:, 1] - cy) < hy)).any()
                 for cx, cy, hx, hy in rects)


def test_the_set_out_lays_each_place_on_its_table_apart_over_32_draws():
  """Seeded, its own stream: over 32 draws each place's pieces lie on its
  table, every one's outline apart from every other's and from its card's
  -- and at table 1 from the bus tray's and its flag's -- the bus tray and
  its flag on table 1's top, and the bin on the floor in the aisle, clear of
  every table and of every chair that stands."""
  half = hw.DINING_TABLE_HALF[0]
  card = (ct.CARD_IN, 0.0, dw.CARD[1], dw.CARD[0])
  across, thick, _ = cl.BUS_FLAG
  fx, fy = cl.BUS_FLAG_AT
  for k in range(32):
    so = ct.tables_set_out(k)
    bx, by, byaw = so.containers[cl.BUS_TRAY]
    assert byaw == 0.0, "its frame's x east, away from a robot putting from the gap"
    px, py = _to_place(ct.TABLES_I, bx, by)
    # ...in table 1's place frame the tray's x is -y and its y is x
    tray = (px, py, cl.BUS_IN[1] + cl.TRAY_WALL, cl.BUS_IN[0] + cl.TRAY_WALL)
    flag = (px + fy, py - fx, across, thick)
    for cx, cy, hx, hy in (tray, flag):
      assert cx - hx >= 0.0 and cx + hx <= 2 * half and abs(cy) + hy <= half, (k, "on table 1")
    for i, names in ((hw.SET_TABLE, ct.TABLES_EACH), (ct.TABLES_I, cl.TABLES_PIECES)):
      outlines = {}
      for p in names:
        wx, wy, yaw = so.pieces[p]
        x, y = _to_place(i, wx, wy)
        # the place's frame turns the world's north (pi/2) to its x
        outlines[p] = _footprint(p.removesuffix("_t1"), x, y, yaw - math.pi / 2)
        pts = outlines[p]
        assert (pts[:, 0] > 0.0).all() and (pts[:, 0] < 2 * half).all(), (k, p)
        assert (np.abs(pts[:, 1]) < half).all(), (k, p)
        assert _rects_apart(pts, [card] + ([tray, flag] if i == ct.TABLES_I else [])), (k, p)
      for a, p in enumerate(names):
        for q in names[a + 1:]:
          gap = np.min(np.linalg.norm(outlines[p][:, None, :] - outlines[q][None, :, :], axis=2))
          assert gap > 0.004, (k, p, q, gap)
    # the bin on the floor in the aisle, clear of every table and every
    # chair that stands (table 0's south chair is never there, table 1's is
    # taken away)
    wx, wy, _ = so.containers["bin"]
    reach = cl.BIN_IN[0] + cl.BIN_WALL
    room = next(z for z in hw.ZONES if z["name"] == "dining_room")
    assert room["min"][0] + reach < wx < room["max"][0] - reach, k
    assert room["min"][1] + reach < wy < room["max"][1] - reach, k
    off = half + hw.CHAIR_GAP + hw.CHAIR_HALF[1]
    for i, (tx, ty) in enumerate(hw.DINING_TABLES):
      boxes = [((tx, ty), (half, half))]
      boxes += [((tx, ty + off), hw.CHAIR_HALF[:2])]
      if i not in (hw.SET_TABLE, ct.TABLES_I):
        boxes += [((tx, ty - off), hw.CHAIR_HALF[:2])]
      for (cx, cy), (hx, hy) in boxes:
        gap = max(abs(wx - cx) - hx - reach, abs(wy - cy) - hy - reach)
        assert gap > 0.5, (k, i, (cx, cy), gap)


def test_a_robot_part_where_the_second_place_goes_is_in_the_way():
  """Put away, the second place's things touch nothing, so an offer would
  set the bus tray, the bin, the card or a piece down round a robot's part
  standing where they go: a part there is in the way, one across the room is
  not -- and one resting on a piece set out works it."""
  so = ct.tables_set_out(0)
  spots = {"the bus tray": (*so.containers[cl.BUS_TRAY][:2], ct.TABLE_H + 0.02),
           "the bin": (*so.containers["bin"][:2], 0.40),
           "the card": (*so.card_1[:2], ct.TABLE_H + 0.10),
           "the plate": (*so.pieces["plate_t1"][:2], ct.TABLE_H + 0.05)}
  for name, at in spots.items():
    model, data = _world(part=(at, 0.04))
    mujoco.mj_forward(model, data)
    part = {model.geom("part").id}
    assert restaurant.away(model, data, restaurant.TABLE), name
    assert not restaurant.touched_by(model, data, restaurant.TABLE, part), name
    assert restaurant.in_the_way(model, data, restaurant.TABLE, part), name
    # ...and in a world without the second place, nothing is put there
    model, data = _world(part=(at, 0.04), tables=False)
    mujoco.mj_forward(model, data)
    assert not restaurant.in_the_way(model, data, restaurant.TABLE, {model.geom("part").id}), name
  model, data = _world(part=((19.5, -12.9, 0.3), 0.04))
  mujoco.mj_forward(model, data)
  assert not restaurant.in_the_way(model, data, restaurant.TABLE, {model.geom("part").id})
  x, y, _ = so.pieces["can_t1"]
  model, data = _world(part=((x, y, ct.TABLE_H + cl.CAN_H + 0.045), 0.04))
  restaurant.set_out(model, data, restaurant.TABLE, 0, kind=KIND)
  for _ in range(50):
    mujoco.mj_step(model, data)
  assert restaurant.touched_by(model, data, restaurant.TABLE, {model.geom("part").id})


def test_the_second_places_card_is_a_place_where_the_world_has_it():
  """A robot finds table 1's card as it finds table 0's (`humanoid.places.
  place_tags`, the places a look takes): where the world has the second
  place, and nowhere else."""
  from pluggybot.humanoid.places import place_tags
  assert 100 in place_tags(_world()[0])[0]
  assert 100 not in place_tags(_world(tables=False)[0])[0]
  assert restaurant.TABLES_PLACE_TAGS == (100,)


def test_a_world_without_the_second_place_is_refused_its_set_out(tmp_path):
  """A table cleared's world (`attach_clearing` alone) has no second place
  or bus tray: an offer of the kind there is a KeyError, which the
  lifecycle's set-out says and sets nothing -- as in a house built with
  `TABLES_SERVED` False, which has neither (#757's rule)."""
  model, data = _world(tables=False)
  assert restaurant.clearing_present(model) and not restaurant.tables_present(model)
  assert not restaurant.sets_out(model, KIND) and restaurant.sets_out(model, "clear_table")
  with pytest.raises(KeyError, match="no second place or bus tray"):
    restaurant.set_out(model, data, restaurant.TABLE, 0, kind=KIND)
  life = _life(tmp_path, tables=False)
  task = _offer(life, KIND)
  said = []
  life.say_hooks.append(lambda t, msg, *a: said.append(msg))
  mass = life.model.body_mass.copy()
  assert not life._set_out_job(task)
  assert f"TASK {task.id}: this world has nothing at the {restaurant.TABLE} to set out for " \
         f"{KIND}" in said, said
  assert np.array_equal(life.model.body_mass, mass)
  assert restaurant.away(life.model, life.data, restaurant.TABLE)


@pytest.mark.parametrize("kind, clearing", ((KIND, True), ("clear_table", False)))
def test_an_offer_whose_things_the_world_has_not_is_never_held_back(tmp_path, kind, clearing):
  """An offer at the table of a kind whose things this world has not --
  this kind without the second place, #757's without its tray and bin, as
  in a house built without them -- is never held back as #802 holds one a restart
  put away for a robot standing where its things go (`_held_back`): its
  set-out is refused and said (above), its things stay away for want of
  them, and it is shown (`shown_offers`) and taken as any other, never
  refused in #802's words (`HELD_BACK`), which would be false."""
  from pluggybot.lifecycle import HELD_BACK, shown_offers
  from pluggybot.mind.thoughts import HISTORY
  life = _life(tmp_path, tables=False, clearing=clearing)
  task = _offer(life, kind)
  assert not life._set_out_job(task)
  assert restaurant.away(life.model, life.data, restaurant.TABLE), "premise: its things away"
  assert not life._held_back(task)
  assert task.id in [o["id"] for o in shown_offers(life)]
  assert life._claim_task(task.id)
  assert HELD_BACK not in life.thoughts.texts[HISTORY]


# ---- the served house, the tags, the kind, its rows and its words -----------------------


def test_the_served_house_has_the_second_place_its_chair_taken_and_they_moved_its_fingerprint(
    monkeypatch):
  """Offered, what the second place adds is compiled into the served house,
  put away until its offer sets it out, #757's things with it, table 1's
  south chair taken away and its card a place -- which moved the world's
  geometry fingerprint (`continuation.fingerprint`: both robots' maps
  dropped at that deploy). `TABLES_SERVED` False is the house before it,
  the chair standing."""
  from pluggybot.continuation import fingerprint
  from pluggybot.humanoid import world as humanoid_world
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  assert restaurant.TABLES_SERVED is True
  tx, ty = hw.DINING_TABLES[ct.TABLES_I]

  def south_chairs(model) -> list[str]:
    """Table 1's chairs on its south side, where its place's robot stands."""
    names = [model.body(b).name for b in range(model.nbody)]
    return [n for n in names if n.startswith(f"dining_table_{ct.TABLES_I}_chair")
            and model.body(n).pos[1] < ty - hw.DINING_TABLE_HALF[1]]
  spec = humanoid_world.home_spec()
  assert spec.body(restaurant.TABLES_CHAIR) is None
  served = spec.compile()
  assert south_chairs(served) == [], "no chair where the second place's robot stands"
  assert restaurant.tables_present(served) and restaurant.clearing_present(served)
  assert restaurant.sets_out(served, KIND)
  data = mujoco.MjData(served)
  mujoco.mj_forward(served, data)
  assert restaurant.away(served, data, restaurant.TABLE), "put away until an offer"
  assert 100 in world_config(HUMANOID_HOME)["places"]
  monkeypatch.setattr(restaurant, "TABLES_SERVED", False)
  before = humanoid_world.home_spec()
  assert before.body(restaurant.TABLES_CHAIR) is not None
  before = before.compile()
  assert south_chairs(before) == [restaurant.TABLES_CHAIR]
  assert not restaurant.tables_present(before) and restaurant.clearing_present(before)
  assert 100 not in world_config(HUMANOID_HOME)["places"]
  assert fingerprint(before) != fingerprint(served), "serving them moved it"


def test_the_tags_are_the_registrys_each_its_own_drawn_at_the_first_places_sizes():
  others = [i for ids in (tags.BLOCK_TAG_IDS, tags.MASS_TAG_IDS, tags.PLATE_TAG_IDS,
                          tags.CHEST_TAG_IDS, tags.DRAWER_TAG_IDS, tags.DOOR_TAG_IDS,
                          tags.CUBE_TAG_IDS, tags.MAT_TAG_IDS, tags.STATION_TAG_IDS,
                          tags.COUNTER_TAG_IDS, tags.STATION_2_TAG_IDS, tags.STATION_3_TAG_IDS,
                          tags.RESTAURANT_TAG_IDS, tags.SHOP_TAG_IDS, tags.PARK_TAG_IDS,
                          tags.ROOM_TAG_IDS, tags.STUDY_TAG_IDS, tags.DISH_TAG_IDS,
                          tags.PLACE_TAG_IDS, tags.STOCK_TAG_IDS, tags.LABEL_TAG_IDS,
                          tags.CLEAR_TAG_IDS, tags.LOADING_TAG_IDS)
            for i in ids]
  others += [i for ids in tags.BOARD_TAG_IDS.values() for i in ids]
  mine = list(tags.TABLES_TAG_IDS)
  assert not set(mine) & set(others) and len(set(mine)) == len(mine)
  # #758's call 5: 100 the second card, 102 its plate, 104 its fork, 105 its
  # can (101 and 103 kept for the third table's card and its cup); the bus
  # tray the tray's 98
  assert set(mine) == {100, 102, 104, 105}
  assert set(cl.TABLES_TAG_OF.values()) == {*mine, 98} and cl.TABLES_TAG_OF[cl.BUS_TRAY] == 98
  for i in mine:
    assert tags.TAG_SIZES[i] == tags.TABLES_TAG_SIZES[i]
    assert (Path(__file__).parent.parent / "models" / "tags" / f"tag{i}.png").exists(), i
  for theirs, ours in ((93, 100), (90, 102), (92, 104), (95, 105)):
    assert tags.TAG_SIZES[ours] == tags.TAG_SIZES[theirs], ours


def test_the_kind_is_offered_in_the_house_alone_paid_for_its_time_and_the_check_not():
  """Ben's word on #758: the house's cadence names `clear_tables` and the
  default's does not, its row paid as the table's are for their time (90 a
  16 minutes: 202.5 for its 36, rounded half up, Ben's to round) and shown
  where it is offered, the check's row -- the practice's -- paying
  nothing."""
  from pluggybot.economy.cadence import CADENCE_PATH, Cadence
  from pluggybot.lifecycle import HUMANOID_HOME, _hand_grader
  from pluggybot.mind.overseer import world_kinds
  rows = json.loads((SRC / "economy" / "challenges.json").read_text())["tasks"]
  assert rows["clears"]["base"] == 0 and rows["clears"].get("bonus", 0) == 0
  assert rows[KIND]["base"] == math.floor(90 * KINDS[KIND].minutes / 16 + 0.5) == 203
  assert rows[KIND].get("bonus", 0) == 0
  for row in ("clears", KIND):
    assert rows[row]["shown"] is False, row
    assert row in scoring.EVALUATORS and row in scoring.SAMPLERS, row
    assert row not in scoring.default_table().offered, row
  assert HAND_JOBS[KIND] == "clears" and _hand_grader("clears") is clears
  assert scoring.EVALUATORS[KIND] is scoring.EVALUATORS["clears"] is clears.eval_clears
  assert scoring.SAMPLERS[KIND] is clears.sample_clears and clears.HOLD_S == lid.HOLD_S
  assert KINDS[KIND].target_kind == "table" and KINDS[KIND].draws
  assert restaurant.SET_OUTS[KIND] is ct.tables_set_out
  worlds = json.loads(CADENCE_PATH.read_text())["worlds"]
  assert [w for w in ["", *worlds] if KIND in Cadence.load(w, CADENCE_PATH).kinds] == [HUMANOID_HOME]
  assert KIND in world_kinds(HUMANOID_HOME)
  assert restaurant.TABLES_SERVED is True


def test_the_sentence_says_the_graders_own_numbers_within_the_cap():
  words = KINDS[KIND].template
  assert f"{100 * clears.STACK_M:.0f} cm" in words and f"{clears.DROP_M_S:g} m/s" in words
  assert f"{clears.HOLD_S:g} s later" in words and "bus tray" in words and "bin" in words
  assert "without falling" in words and "write the procedure" in words
  assert len(words.format(minutes=999, offered=99_999_999)) <= MAX_DESCRIPTION


def _tag_faces(model, data, geom: str, inside) -> np.ndarray:
  """Which way a tag's film faces in the world: its thin axis, away from a
  point inside what it is on."""
  g = model.geom(geom).id
  axis = data.geom_xmat[g].reshape(3, 3)[:, int(np.argmin(model.geom_size[g]))]
  return axis * np.sign(axis @ (data.geom_xpos[g] - np.asarray(inside)))


def _tag_of(model, geom: str) -> str:
  return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL,
                           int(model.geom_matid[model.geom(geom).id]))


def test_the_bus_trays_flag_stands_clear_past_its_far_wall_at_its_right_corner():
  """#758's call 6: the bus tray's tag on a flag past its far wall, at its
  right corner as a robot putting faces it -- clear of the wall (stage 0's
  card at the wall's middle had the fork lean on it, 2 of 2), past the
  plates' half (at the left, past the forks', a plate's put's stance had it
  beside the picture, `test_every_put_to_the_bus_tray_sees_its_flag`) -- its
  whole tag over the rim by 2 cm or more (at the place card's height the rim
  hid it from the standoff, 0 of 4)."""
  model, data = _set_out(3)
  b = model.body(cl.BUS_TRAY).id
  origin, rot = data.xpos[b], data.xmat[b].reshape(3, 3)

  def local(geom: str):
    g = model.geom(geom).id
    return rot.T @ (data.geom_xpos[g] - origin), model.geom_size[g]
  # ...its drawing turned a quarter in the tray's frame: its across along
  # the tray's y, its thickness along the tray's x
  (fx, fy, _), (across, thick, _) = local(f"{cl.BUS_TRAY}_flag")
  assert fx - thick >= cl.BUS_IN[0] + cl.TRAY_WALL + 0.015, "clear past the far wall"
  assert fy + across < 0.0 and fy - across >= -(cl.BUS_IN[1] + cl.TRAY_WALL) - 1e-9, "right corner"
  (_, _, tz), (half, _, _) = local(f"{cl.BUS_TRAY}_tag")
  assert tz - half >= cl.TRAY_FLOOR + cl.TRAY_RIM + 0.02, "its whole tag over the rim"


def test_every_put_to_the_bus_tray_sees_its_flag():
  """Each dish's put reads the flag again from where it stands to put (the
  reference, `solutions.TABLES_PUT`: up close the first plate's tag is under
  the picture, and the legs read a 0.45 m step up to 3 cm short): from where
  the carry pose holds the dish over its place in the tray
  (`solutions.TABLES_HOLDS`, `TABLES_TARGETS`), and from the walk's standoff
  0.40 m back, the stance turned up to 6 deg either way, the flag's whole tag
  is in `spot`'s picture standing -- a pinhole pitched down as the head's
  colour camera is (`steps.SPOT_TOP_DEG`'s numbers). At the left corner a
  plate's put had it beside the picture (dev smoke 7003)."""
  from pluggybot.challenge import solutions
  from pluggybot.procedure import steps
  pitch = math.radians(steps.CHOSEN.depth_pitch_deg)
  tall = math.tan(math.radians(steps.COLOR_FOVY_DEG / 2))
  wide = tall * steps.PICTURE_W / steps.PICTURE_H
  eye = np.array([steps.color_camera_ahead(), 0.0, steps.color_camera_z()])
  ahead, up = np.array([math.cos(pitch), 0.0, -math.sin(pitch)]), np.array([math.sin(pitch), 0.0, math.cos(pitch)])
  half = tags.plate_half_extent(cl.TAG_SIZE["tray"])
  face = cl.BUS_FLAG_AT[0] - cl.BUS_FLAG[1] - cl.FILM / 2
  hold = solutions.TABLES_HOLDS["tray"]
  for name, (u, v) in solutions.TABLES_TARGETS.items():
    for back in (0.0, 0.40):
      for turn in np.radians([-6.0, 0.0, 6.0]):
        c, s = math.cos(turn), math.sin(turn)
        for dy in (-half, half):
          for dz in (-half, half):
            rx, ry = face - u, cl.BUS_FLAG_AT[1] + dy - v
            corner = np.array([hold[0] + back + c * rx - s * ry, hold[1] + s * rx + c * ry,
                               ct.TABLE_H + cl.BUS_TAG_Z + dz]) - eye
            depth = corner @ ahead
            assert depth > 0 and abs(corner[1]) / depth < wide and abs(corner @ up) / depth < tall, (
              name, back, round(math.degrees(turn)))


def test_the_directions_say_what_the_world_holds():
  """The area's words for this kind (`places.json`'s `byKind`), held to the
  world each set-out lays: the second place at the table to the right of
  one facing the first card, on its south side, its card facing south; each
  piece's tag; the bus tray on table 1, at its corner nearer table 0 and
  away from its place, its tag on a card past its east side facing west;
  the bin on the floor in the aisle behind the second place, its tag on its
  west side."""
  from pluggybot.home import places as addresses
  area = addresses.load()["areas"][restaurant.TABLE]
  words = area["byKind"][KIND]["directions"]
  assert words.startswith(area["byKind"]["clear_table"]["directions"].split(" When a job")[0])
  for said in ("the place at the table to your right as you face its card, on that table's south "
               "side too, where no chair stands; that place's card carries tag 100",
               "at this place they carry tags 90 (the plate, in its middle), 92 (the fork, on its "
               "handle) and 95 (the can, on its top); at the other, tags 102, 104 and 105 the "
               "same way",
               "The bus tray stands on the second table, at its corner nearer the first table and "
               "further from its place, and carries tag 98, the tray's tag, on a card standing just "
               "past its east side, facing west",
               "the bin stands on the floor in the aisle behind the second place and carries tag "
               "99 on its west side"):
    assert said in words, said
  (x0, y0), (x1, y1) = hw.DINING_TABLES[hw.SET_TABLE], hw.DINING_TABLES[ct.TABLES_I]
  half = hw.DINING_TABLE_HALF[0]
  for k in (0, 9):
    model, data = _set_out(k)
    so = ct.tables_set_out(k)
    # one facing card 93's face looks north: its right is east
    assert so.card[2] == pytest.approx(-math.pi / 2) and x1 > x0 and y1 == y0
    assert so.card_1[2] == pytest.approx(-math.pi / 2) and so.card_1[1] < y1
    for p in clears.PIECES:
      assert _tag_of(model, f"{p}_tag") == f"tagmat{clears.TAG[p]}", p
    assert _tag_of(model, f"{cl.TABLES_CARD}_tag") == "tagmat100"
    bx, by, _ = data.xpos[model.body(cl.BUS_TRAY).id]
    assert abs(bx - x1) < half and abs(by - y1) < half, "on table 1"
    assert bx < x1 and by > y1, "its corner nearer table 0, away from its place"
    flag, tag = f"{cl.BUS_TRAY}_flag", f"{cl.BUS_TRAY}_tag"
    assert _tag_of(model, tag) == "tagmat98"
    fx = data.geom_xpos[model.geom(flag).id]
    assert fx[0] > bx + cl.BUS_IN[0] + cl.TRAY_WALL, "past its east side"
    assert _tag_faces(model, data, tag, fx) == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)
    bin_at = data.xpos[model.body("bin").id]
    assert bin_at[2] == pytest.approx(0.0) and abs(bin_at[0] - x1) < half, "behind the place"
    assert bin_at[1] < y1 - half - 0.5, "in the aisle, behind the second place"
    inside = bin_at + np.array([0.0, 0.0, cl.BIN_H / 2])
    assert _tag_faces(model, data, "bin_tag", inside) == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)
