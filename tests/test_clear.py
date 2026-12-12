"""Clearing a table (issue #757, #560's bussing task, stage 1): what it stands
on, each pinned without a flight (docs/Testing.md).

  1. the grader (`challenge/clear.py`) passes only what its criteria say --
     the trash in the bin, the dishes in the tray under its rim, the plates
     stacked, the cup upright, the dishes never dropped, everything let go,
     in time, no fall -- each criterion failing alone for its own reason,
     judged unrounded and shown rounded, a fall first, measured on states
     built in a world of its own;
  2. its watch reads a dish's free fall and, in the hold, a touch of a
     piece, the tray or the bin; a piece of trash may fall;
  3. what the meal leaves, the tray and the bin are put away as the
     dishware is: in no cast, meeting nothing, held under the floor, asleep
     there and woken where an offer sets them out, the hold counted again
     after a redraw;
  4. the set-out is seeded, every piece on the table's south half apart
     from the rest, the tray on the table and the bin on the floor;
  5. the kind is offered in the house alone, its things served with it
     (Ben's word of 12-07), its row paid for its time and the check's
     nothing; its words state the grader's numbers.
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
from pluggybot.challenge import clear, lid
from pluggybot.economy import scoring
from pluggybot.economy.tasks import HAND_JOBS, KINDS, MAX_DESCRIPTION
from pluggybot.evaluation import counter as ct
from pluggybot.home import restaurant
from pluggybot.home import world as hw
from pluggybot.perception import tags
from pluggybot.perception.cull import CAST_GROUPS, PARKED_GROUP, UNCULLED_GROUPS

from test_cull import CORNERS

SRC = Path(__file__).parent.parent / "src" / "pluggybot"


def _world(draw: int = 0, part=None, asleep: bool = False):
  """The stub's floor, the house's dining table 0 on it, the place's
  dishware and what a table cleared adds, all put away (`restaurant.attach`,
  `attach_clearing`), compiled -- and, given `part` ((x, y, z), half), a
  robot's part there: a box on a free joint, named `part`. `asleep`: the
  world sleeps as the served house does (#779)."""
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  tx, ty = hw.DINING_TABLES[hw.SET_TABLE]
  hx, hy, hz = hw.DINING_TABLE_HALF
  body = spec.worldbody.add_body(name=restaurant.TABLE, pos=[tx, ty, 0.0])
  for suffix, c, h in hw.table_geoms(hx, hy, 2 * hz):
    body.add_geom(name=f"{restaurant.TABLE}_{suffix}", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=list(h), pos=list(c))
  if part is not None:
    at, half = part
    leg = spec.worldbody.add_body(name="part", pos=list(at))
    leg.add_freejoint()
    leg.add_geom(name="part", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3)
  restaurant.attach(spec, draw)
  restaurant.attach_clearing(spec, draw)
  if asleep:
    sleeping.enable(spec, ())
  model = spec.compile()
  return model, mujoco.MjData(model)


def _set_out(k: int = 3, **kw):
  model, data = _world(**kw)
  restaurant.set_out(model, data, restaurant.TABLE, k, kind="clear_table")
  mujoco.mj_forward(model, data)
  return model, data


def _container(model, data, name: str) -> tuple[np.ndarray, np.ndarray]:
  b = model.body(name).id
  return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()


def _put(model, data, piece: str, container: str, local, z_over: float = 0.0, quat=None) -> None:
  """A piece placed by hand at `local` (x, y) in a container's frame, its
  origin `z_over` over the container's floor's top (the bin's or the
  tray's), still."""
  origin, rot = _container(model, data, container)
  at = origin + rot @ np.array([local[0], local[1], 0.0])
  at[2] = origin[2] + clear.FLOOR[container] + z_over
  dw._pose(model, data, model.body(piece).id, tuple(at), quat or [1.0, 0.0, 0.0, 0.0])


def _cleared(model, data, offset: float = 0.0) -> None:
  """The table cleared by hand: the plates stacked in the tray, the upper
  `offset` m off the lower's middle, the cup and the fork on the tray's floor
  beside them, and the trash in the bin."""
  _put(model, data, "plate", "tray", (0.0, -0.05))
  _put(model, data, "plate_2", "tray", (offset, -0.05), dw.PLATE_H)
  _put(model, data, "cup", "tray", (-0.10, 0.10))
  _put(model, data, "fork", "tray", (0.0, 0.11))
  _put(model, data, "can", "bin", (0.0, -0.05))
  _put(model, data, "napkin", "bin", (0.0, 0.06))
  mujoco.mj_forward(model, data)


def _watch(**kw):
  """A watch's readings as the grader reads them: nothing dropped, no fall,
  nothing touched in the hold -- or `kw`'s."""
  w = SimpleNamespace(highest={p: 0.08 for p in clear.PIECES},
                      fastest_free={p: 0.1 for p in clear.PIECES}, worst_tilt=0.1,
                      touched=set(), n_falls=0)
  for k, v in kw.items():
    if isinstance(v, dict):
      getattr(w, k).update(v)
    else:
      setattr(w, k, v)
  w.falls = lambda: w.n_falls
  return w


def _graded(model, data, watch=None, held: float = clear.HOLD_S, elapsed: float = 400.0,
            limit: float = 1800.0):
  """The verdict on the world as it stands, called at `elapsed` and
  measured again `held` later (the world unchanged), as a job's grade is."""
  at_call = clear.measure(model, data)
  settled = dict(clear.measure(model, data))
  settled["t"] = at_call["t"] + held
  m = clear.measurements(at_call, settled, watch or _watch(), started=at_call["t"] - elapsed,
                         limit_s=limit)
  return clear.eval_clear(m)


# ---- the grader: each criterion fails alone -----------------------------------------


def test_a_table_cleared_and_let_go_in_time_passes():
  model, data = _set_out()
  _cleared(model, data, offset=0.012)
  ok, metrics, why = _graded(model, data)
  assert ok, why
  assert why == ("the table cleared in 400 s -- the plates stacked 1.2 cm apart, the cup and the "
                 "fork in the tray, the trash in the bin -- and let go"), why
  assert metrics["stack"]["lower"] == "plate" and metrics["stack"]["upper"] == "plate_2"
  for p in clear.PIECES:
    assert metrics[p]["inM"] > 0 and metrics[p]["underRimM"] > 0, p


def test_the_set_out_as_it_stands_is_nowhere_near_cleared():
  model, data = _set_out()
  ok, _, why = _graded(model, data)
  assert not ok
  for p in ("plate (tag 90)", "cup", "fork", "plate (tag 94)", "can", "napkin"):
    assert f"the {p} ended " in why, (p, why)
  assert why.count("must rest in the tray") == 1 and why.count("must rest in the bin") == 1


def test_trash_left_on_the_table_fails_naming_it_alone():
  model, data = _set_out()
  _cleared(model, data)
  so = ct.clear_set_out(3)
  x, y, yaw = so.pieces["can"]
  dw._pose(model, data, model.body("can").id, (x, y, ct.TABLE_H), dw._yaw_quat(yaw))
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the can ended "), why
  assert "cm from the bin's middle, " in why, why
  assert ("cm past its walls: each piece of trash must rest in the bin, its middle inside its "
          "walls and its lowest point under its rim") in why, why
  assert "tray" not in why and "napkin" not in why, why


def test_a_dish_resting_on_the_stacked_plates_is_over_the_rim_and_fails():
  """#757's criterion 1 as drafted: every dish's lowest point under the
  tray's rim -- the fork on the upper plate's floor is 33 mm up, over the
  30 mm rim (Ben's question, the report: does it count as in the tray?)."""
  model, data = _set_out()
  _cleared(model, data)
  # ...on the upper plate's floor: the lower's wall, the upper's floor
  _put(model, data, "fork", "tray", (0.0, -0.05), dw.PLATE_H + dw.PLATE_FLOOR_T)
  mujoco.mj_forward(model, data)
  ok, metrics, why = _graded(model, data)
  over = dw.PLATE_H + dw.PLATE_FLOOR_T - cl.TRAY_RIM
  assert metrics["fork"]["underRimM"] == pytest.approx(-over, abs=1e-4)
  assert not ok and why.startswith(f"the fork rests {100 * over:.1f} cm over the tray's rim: "
                                   "each dish must rest in the tray"), why


def test_the_plates_must_be_stacked_within_3_cm_flat_on_the_trays_floor():
  model, data = _set_out()
  _cleared(model, data, offset=0.035)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the plates are stacked 3.5 cm apart: their middles must be within "
                            "3 cm"), why
  # ...a reading past its line never printed as the line's own number (#737)
  model, data = _set_out()
  _cleared(model, data, offset=0.0302)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the plates are stacked 3.02 cm apart"), why
  # ...the upper plate's bottom 0.8 cm under the lower one's rim, not resting
  # on it -- and 0.4 cm over it, its lowest point over the tray's rim first,
  # in the criteria's order: a plate on the stack has 2 mm under the 30 mm rim
  model, data = _set_out()
  _cleared(model, data)
  _put(model, data, "plate_2", "tray", (0.0, -0.05), dw.PLATE_H - 0.008)
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the plates are not stacked: the upper one's bottom is 0.8 cm under "
                            "the lower one's rim: it must lie flat on that rim, within 0.4 cm"), why
  _put(model, data, "plate_2", "tray", (0.0, -0.05), dw.PLATE_H + 0.004)
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why.startswith("the plate (tag 94) rests 0.2 cm over the tray's rim"), why
  # ...the lower one 0.6 cm over the tray's floor: a world can show it only
  # with the upper one over the rim first (a plate is 28 mm tall, the rim 30),
  # so its line is pinned on the measurements alone
  model, data = _set_out()
  _cleared(model, data)
  at_call = clear.measure(model, data)
  settled = {**at_call, "t": at_call["t"] + clear.HOLD_S}
  m = clear.measurements(at_call, settled, _watch(), started=at_call["t"] - 400.0, limit_s=1800.0)
  m["plate"]["overFloorM"] = 0.006
  ok, _, why = clear.eval_clear(m)
  assert not ok and why == ("the lower plate rests 0.6 cm over the tray's floor: it must lie flat "
                            "on the floor, within 0.4 cm"), why
  # ...the lower one tipped 15 deg, its middle still inside the tray's walls
  model, data = _set_out()
  _cleared(model, data)
  tip = math.radians(15.0)
  # ...its low side's edge on the floor
  _put(model, data, "plate", "tray", (0.0, -0.05), dw.PLATE_R * math.sin(tip) + 0.001,
       quat=[math.cos(tip / 2), math.sin(tip / 2), 0.0, 0.0])
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the lower plate is tipped 15 deg: it must lie flat on the tray's "
                            "floor, within 10 deg"), why


def test_a_cup_lying_in_the_tray_is_not_upright():
  model, data = _set_out()
  _cleared(model, data)
  # ...on its side: its axis along the tray's floor
  _put(model, data, "cup", "tray", (-0.10, 0.10), dw.CUP_R,
       quat=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])
  mujoco.mj_forward(model, data)
  ok, _, why = _graded(model, data)
  assert not ok and why == ("the cup rests in the tray tipped 90 deg: it must stand upright, "
                            "within 10 deg"), why


def test_a_dish_that_came_down_free_fails_and_trash_let_fall_does_not():
  model, data = _set_out()
  _cleared(model, data)
  ok, _, why = _graded(model, data, _watch(fastest_free={"cup": 0.61}))
  assert not ok and why == ("the cup came down at 0.6 m/s with nothing holding it -- dropped or "
                            "knocked over, not set down (no faster than 0.5)"), why
  ok, _, why = _graded(model, data, _watch(fastest_free={"plate": 0.5004}))
  assert not ok and why.startswith("the plate (tag 90) came down at 0.5004 m/s"), why
  ok, _, why = _graded(model, data, _watch(fastest_free={"can": 2.9, "napkin": 2.4}))
  assert ok, why


def test_something_still_touching_after_the_call_fails():
  model, data = _set_out()
  _cleared(model, data)
  ok, _, why = _graded(model, data, _watch(touched={"right_gripper_pad"}))
  assert not ok and why == ("the table cleared, but right_gripper_pad still touched it after the "
                            "call -- let go"), why


def test_late_short_held_unmeasured_or_fallen_each_fails_for_its_own_reason():
  model, data = _set_out()
  _cleared(model, data)
  ok, _, why = _graded(model, data, elapsed=1800.4, limit=1800.0)
  assert not ok and why == "called 1800.4 s after the start, past the 1800 s the job allows", why
  ok, _, why = _graded(model, data, held=4.0)
  assert not ok and why == "measured 4.0 s after the call, not the 5 s the job asks for", why
  ok, _, why = _graded(model, data, _watch(n_falls=1))
  assert not ok and why.startswith("you fell"), why
  ok, _, why = clear.eval_clear({})
  assert not ok and why == "the table was never measured", why
  ok, _, why = _graded(model, data, _watch(n_falls=None))
  assert not ok and why == "your falls were never counted", why


def test_a_reason_names_each_piece_once_by_its_first_fault():
  """#687's rule: each piece at fault once, by its first fault -- a dropped
  dish by its drop, never also where it ended -- and each rule once over the
  pieces it names."""
  model, data = _set_out()
  ok, _, why = _graded(model, data, _watch(fastest_free={"cup": 1.1}))
  assert not ok
  assert why.count("the cup") == 1 and "the cup came down at 1.1 m/s" in why, why
  assert why.count("nothing holding it") == 1


def test_the_shown_metrics_are_rounded_and_the_verdict_judged_on_the_raw():
  model, data = _set_out()
  _cleared(model, data, offset=0.02996)
  ok, metrics, why = _graded(model, data)
  assert ok, why
  assert metrics["stack"]["offsetM"] == pytest.approx(0.03, abs=1e-9)


# ---- the watch -------------------------------------------------------------------------


def test_the_watch_reads_a_dishs_free_fall_and_a_touch_of_the_tray_in_the_hold():
  model, data = _set_out(part=((0.0, 0.0, 3.0), 0.03))
  part = model.geom("part").id
  body = SimpleNamespace(geom_ids=[part], falls=0, orientation=lambda: [1.0, 0.0, 0.0, 0.0])
  watch = clear.Watch(model, data, body)
  # the cup let fall 12 cm onto the table; the can 30 cm
  for p, up in (("cup", 0.12), ("can", 0.30)):
    b = model.body(p).id
    x, y, _ = data.xpos[b]
    dw._pose(model, data, b, (x, y, ct.TABLE_H + up))
  for _ in range(400):
    mujoco.mj_step(model, data)
    watch()
  assert watch.fastest_free["cup"] > clear.DROP_M_S and watch.fastest_free["can"] > 1.0
  assert watch.fastest_free["plate"] < 0.05 and not watch.touched
  # ...the part laid on the tray's rim in the hold
  origin, rot = _container(model, data, "tray")
  rim = origin + rot @ np.array([0.0, cl.TRAY_IN[1] + cl.TRAY_WALL / 2, 0.0])
  dw._pose(model, data, model.body("part").id,
           (rim[0], rim[1], origin[2] + cl.TRAY_FLOOR + cl.TRAY_RIM + 0.03))
  watch.hold()
  for _ in range(200):
    mujoco.mj_step(model, data)
    watch()
  assert watch.touched == {"part"}


# ---- put away, set out ---------------------------------------------------------------------


def _geoms(model, b: int) -> range:
  return range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])


def _masks(model, b: int) -> tuple:
  """Body `b`'s geoms' (contype, conaffinity) and its own, as they stand."""
  return ([(int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in _geoms(model, b)],
          (int(model.body_contype[b]), int(model.body_conaffinity[b])))


def _put_away(model, b: int, treed: bool = True) -> tuple:
  """...as a thing put away has them (`dishware.park_body`): no contype, a
  film no conaffinity, and a solid geom its tree's `dishware.PARKED_BIT`
  where it has a tree -- the body the same."""
  bit = dw.PARKED_BIT if treed else 0
  return ([(0, 0 if dw._is_film(model, g) else bit) for g in _geoms(model, b)], (0, bit))


def test_put_away_what_a_table_cleared_adds_is_in_no_cast_meets_nothing_and_is_held():
  """As the dishware is (`test_table_job.py`): each body under the floor, in
  the parked group no cast reads and no camera draws, its contacts off -- no
  contype, and its tree's conaffinity on its solid geoms alone -- a free
  piece's weight held."""
  model, data = _world()
  mujoco.mj_forward(model, data)
  assert restaurant.clearing_present(model) and restaurant.away(model, data, restaurant.TABLE)
  for name in cl.BODIES:
    b = model.body(name).id
    assert data.xpos[b][2] < 0.0, name
    assert all(model.geom_group[g] == PARKED_GROUP for g in _geoms(model, b)), name
    assert _masks(model, b) == _put_away(model, b), name
    if name in cl.PIECES:
      assert model.body_gravcomp[b] == 1.0, name
  # ...and no geom's contype carries the bit its tree is built off (`test_cull.py`
  # reads every world): nothing can meet it
  assert not np.any(model.geom_contype & dw.PARKED_BIT)
  assert not mujoco.MjvOption().geomgroup[PARKED_GROUP]
  assert not CAST_GROUPS[PARKED_GROUP] and not UNCULLED_GROUPS[PARKED_GROUP]


def test_put_away_each_thing_has_its_tree_but_the_fork():
  """MuJoCo builds a body's tree only off geoms with a contact bit (#810):
  put away, each thing's solid geoms carry `dishware.PARKED_BIT` and a film
  nothing, so each has its tree -- but the fork, compiled with no bit, its
  inertial frame 21.9 mm off its parts' box (#657's sphere: `test_cull.py`
  reads every tree's)."""
  model, _ = _world()
  for name in (*restaurant.BODIES, *cl.BODIES):
    b = model.body(name).id
    treed = name not in dw.TREELESS
    assert (model.body_bvhadr[b] >= 0) == treed, name
    assert _masks(model, b) == _put_away(model, b, treed), name


def test_put_away_at_run_time_is_put_away_as_compiled():
  """A thing is put away in one state however it got there (#810's review):
  set out and put away again, every geom's and body's contact masks and
  groups are what the world compiles them with, its tree's bit with them --
  so the world a restart compiles afresh carries on as the one it saved."""
  model, data = _world()
  def masks():
    return [a.copy() for a in (model.geom_contype, model.geom_conaffinity, model.geom_group,
                               model.body_contype, model.body_conaffinity)]
  compiled = masks()
  for kind in ("clear_table", "set_table"):
    restaurant.set_out(model, data, restaurant.TABLE, 3, kind=kind)
    assert not all(np.array_equal(a, b) for a, b in zip(masks(), compiled)), kind
    restaurant.put_away(model, data, restaurant.TABLE)
    assert all(np.array_equal(a, b) for a, b in zip(masks(), compiled)), kind


def test_a_cast_meets_each_thing_put_away_where_one_ray_does():
  """Rays at every corner of each put-away thing's geoms from six sides, the
  thing turned eight ways: one `mj_multiRay` an eye (MuJoCo's cull by a body's
  sphere and a geom's angles) meets what one `mj_ray` a ray does."""
  model, data = _world()
  mujoco.mj_kinematics(model, data)
  parked = np.zeros(6, dtype=np.uint8)
  parked[PARKED_GROUP] = 1
  rng = np.random.default_rng(810)
  turns = [[math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)] for a in np.arange(4) * math.pi / 2]
  turns += [q / np.linalg.norm(q) for q in rng.normal(size=(4, 4))]
  one = np.zeros(1, dtype=np.int32)
  for name in (*restaurant.BODIES, *cl.BODIES):
    b = model.body(name).id
    for quat in turns:
      if model.body_mocapid[b] >= 0:
        data.mocap_quat[model.body_mocapid[b]] = quat
      else:
        q = model.jnt_qposadr[model.body_jntadr[b]]
        data.qpos[q + 3:q + 7] = quat
      mujoco.mj_kinematics(model, data)
      aims = np.concatenate([data.geom_xpos[g] + (model.geom_aabb[g, :3] + 0.9 * CORNERS * model.geom_aabb[g, 3:])
                             @ data.geom_xmat[g].reshape(3, 3).T for g in _geoms(model, b)])
      for side in np.vstack([np.eye(3), -np.eye(3)]):
        eye = data.xpos[b] + 0.6 * side
        dirs = aims - eye
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        n = len(dirs)
        multi, multi_at = np.zeros(n, dtype=np.int32), np.zeros(n)
        mujoco.mj_multiRay(model, data, eye, dirs.ravel(), parked, 1, -1, multi, multi_at, None, n,
                           mujoco.mjMAXVAL)
        hit, at = np.zeros(n, dtype=np.int32), np.zeros(n)
        for i, v in enumerate(dirs):
          at[i] = mujoco.mj_ray(model, data, eye, v, parked, 1, -1, one)
          hit[i] = one[0]
        assert np.array_equal(multi, hit) and np.allclose(multi_at, at, rtol=0.0, atol=1e-12), \
            f"{name} turned {np.round(quat, 3)}, from {side}: {int(np.count_nonzero(multi != hit))} of {n}"


def test_set_out_each_piece_rests_where_it_is_laid_apart_from_the_rest():
  """A second on, every piece rests within a millimetre of where its
  set-out lays it, on the table, touching nothing but the table -- the tray
  on the table, the bin on the floor -- and put away again they wait under
  the floor, still, their weight held."""
  for k in (0, 7):
    model, data = _set_out(k)
    so = ct.clear_set_out(k)
    for _ in range(500):
      mujoco.mj_step(model, data)
    ours = {model.body(n).id: n for n in (*clear.PIECES, *cl.CONTAINERS, "place_card")}
    table = model.body(restaurant.TABLE).id
    for p in clear.PIECES:
      at = data.xpos[model.body(p).id]
      assert np.hypot(*(at[:2] - so.pieces[p][:2])) < 1e-3, (k, p)
      assert at[2] == pytest.approx(so.heights[p], abs=2e-3), (k, p)
    # ...each touching the table or what it was laid on, nothing else
    on = {(model.body(p).id, model.body(q).id) for p, q in ct.CLEAR_ON.items()}
    for i in range(data.ncon):
      a = int(model.geom_bodyid[data.contact[i].geom1])
      b = int(model.geom_bodyid[data.contact[i].geom2])
      if (a, b) in on or (b, a) in on:
        continue
      assert not (a in ours and b in ours), (k, ours[a], ours[b])
      assert table in (a, b) or 0 in (a, b), (k, a, b)
    assert data.xpos[model.body("tray").id][2] == pytest.approx(ct.TABLE_H)
    assert data.xpos[model.body("bin").id][2] == pytest.approx(0.0)
    restaurant.put_away(model, data, restaurant.TABLE)
    for _ in range(300):
      mujoco.mj_step(model, data)
    assert restaurant.away(model, data, restaurant.TABLE), k
    assert model.ngravcomp == len(dw.PIECES) + len(cl.PIECES)


def test_put_away_after_a_set_out_taken_twice_the_pieces_stay_where_they_are_parked():
  """`dishware.set_const` counts afresh the bodies whose weight is held, and
  MuJoCo holds none uncounted (the period of `loop-k4`): a clear's set-out
  taken twice, as the pair's two hooks take an offer's, recomputes it with
  the pieces live -- counted with what a table cleared adds too, put away
  after it they stay put; uncounted, they fell at g."""
  model, data = _world()
  for _ in range(2):
    restaurant.set_out(model, data, restaurant.TABLE, 3, kind="clear_table")
  restaurant.put_away(model, data, restaurant.TABLE)
  for _ in range(int(round(0.2 / model.opt.timestep))):
    mujoco.mj_step(model, data)
  assert restaurant.away(model, data, restaurant.TABLE)
  assert model.ngravcomp == len(dw.PIECES) + len(cl.PIECES)


def test_a_place_laid_after_a_table_cleared_puts_what_the_clear_added_away():
  """An offer of any other kind at the table sets out the dishware and the
  card -- and puts away the tray, the bin, the second plate and the trash a
  table cleared left out: the producer offers on the step the table comes
  free, before the sweep puts anything away (#757's review: the tray stood
  where the fork is laid). Where they are put away already, untouched."""
  for kind in ("set_table", "set_table_pass", "set_table_shelf"):
    model, data = _set_out(3)
    restaurant.set_out(model, data, restaurant.TABLE, 5, kind=kind)
    assert dw.parked(model, data, restaurant.CLEAR_PARK_AT), kind
    assert not dw.parked(model, data, {p: restaurant.PARK_AT[p] for p in dw.PIECES}), kind
    qpos = data.qpos.copy()
    restaurant.set_out(model, data, restaurant.TABLE, 5, kind=kind)
    assert np.array_equal(data.qpos, qpos), kind


def test_a_piece_asleep_put_away_wakes_where_its_set_out_lays_it():
  """#779: put away, a piece sleeps under the floor; set out, its pose is
  written, which wakes it, and it comes to rest on the table where its
  set-out lays it -- never hung asleep at the pose it slept in."""
  model, data = _world(asleep=True)
  assert sleeping.on(model)
  for _ in range(200):
    mujoco.mj_step(model, data)
  asleep = {p: int(data.tree_asleep[model.body_treeid[model.body(p).id]]) >= 0
            for p in clear.PIECES}
  assert all(asleep.values()), asleep
  restaurant.set_out(model, data, restaurant.TABLE, 4, kind="clear_table")
  so = ct.clear_set_out(4)
  for _ in range(400):
    mujoco.mj_step(model, data)
  for p in clear.PIECES:
    at = data.xpos[model.body(p).id]
    assert np.hypot(*(at[:2] - so.pieces[p][:2])) < 1e-3 and at[2] > 0.7, (p, at)


def test_a_redraw_draws_what_the_meal_left_off_its_own_stream():
  """`restaurant.redraw(k)` sets what a table cleared adds at `clearing.draw(k)`
  -- its own stream -- and the dishware at `dishware.draw(k)`, as ever."""
  model, data = _world(0)
  restaurant.redraw(model, data, restaurant.TABLE, 7)
  load, more = dw.draw(7), cl.draw(7)
  for p in dw.PIECES:
    assert model.body(p).mass[0] == pytest.approx(getattr(load, f"{p}_kg")), p
  for p in cl.PIECES:
    b = model.body(p).id
    assert model.body_mass[b] == pytest.approx(getattr(more, f"{p}_kg")), p
    solid = [g for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
             if not dw._is_film(model, g)]
    assert all(model.geom_friction[g][0] == pytest.approx(more.friction) for g in solid), p
  assert cl.draw(7) != dw.draw(7) and cl.draw(7) == cl.draw(7)
  for lo_hi, name in ((cl.RANGES["can_kg"], "can_kg"), (cl.RANGES["napkin_kg"], "napkin_kg")):
    for k in range(32):
      assert lo_hi[0] <= getattr(cl.draw(k), name) <= lo_hi[1]


def test_the_set_out_lays_every_piece_on_the_tables_south_half_apart_over_32_draws():
  """Seeded, each its own stream: over 32 draws each piece lies on the
  table, every one's footprint apart from every other's and from the card's
  and the tray's, the tray on the table, the bin clear of the table's leg."""
  def footprint(name, x, y, yaw) -> list[tuple[float, float]]:
    """A piece's outline's points in T, a few millimetres apart."""
    if name in ("plate", "plate_2"):
      r = dw.PLATE_R
      return [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64)]
    if name in ("cup", "can"):
      r = dw.CUP_R if name == "cup" else cl.CAN_R
      return [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48)]
    if name == "napkin":
      hx, hy = cl.NAPKIN[:2]
      segs = [((-hx, -hy), (hx, -hy)), ((hx, -hy), (hx, hy)), ((hx, hy), (-hx, hy)),
              ((-hx, hy), (-hx, -hy))]
    else:                                  # the fork: its handle and its head
      segs = []
      for cx, (hx, hy) in ((0.0, dw.HANDLE[:2]), (dw.HANDLE[0] + dw.HEAD[0], dw.HEAD[:2])):
        segs += [((cx - hx, -hy), (cx + hx, -hy)), ((cx + hx, -hy), (cx + hx, hy)),
                 ((cx + hx, hy), (cx - hx, hy)), ((cx - hx, hy), (cx - hx, -hy))]
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for (a0, b0), (a1, b1) in segs:
      for t in np.linspace(0, 1, 12):
        u, v = a0 + t * (a1 - a0), b0 + t * (b1 - b0)
        pts.append((x + c * u - s * v, y + s * u + c * v))
    return pts

  def to_t(wx, wy) -> tuple[float, float]:
    tx, ty = hw.DINING_TABLES[hw.SET_TABLE]
    return wy - (ty - hw.DINING_TABLE_HALF[0]), tx - wx

  half = hw.DINING_TABLE_HALF[0]
  for k in range(32):
    so = ct.clear_set_out(k)
    outlines = {}
    for p, (wx, wy, yaw) in so.pieces.items():
      x, y = to_t(wx, wy)
      # the place's frame turns the world's north (pi/2) to its x
      outlines[p] = np.array(footprint(p, x, y, yaw - math.pi / 2))
      assert (outlines[p][:, 0] > 0.0).all() and (np.abs(outlines[p][:, 1]) < half).all(), (k, p)
    tx_, ty_ = to_t(*so.containers["tray"][:2])
    tray = (tx_, ty_, cl.TRAY_IN[0] + cl.TRAY_WALL, cl.TRAY_IN[1] + cl.TRAY_WALL)
    card = (ct.CARD_IN, 0.0, dw.CARD[1], dw.CARD[0])
    for p, pts in outlines.items():
      for (cx, cy, hx, hy), what in ((tray, "tray"), (card, "card")):
        inside = (np.abs(pts[:, 0] - cx) < hx) & (np.abs(pts[:, 1] - cy) < hy)
        assert not inside.any(), (k, p, what)
    names = list(outlines)
    middles = {p: np.mean(o, axis=0) for p, o in outlines.items()}
    for i, p in enumerate(names):
      for q in names[i + 1:]:
        if ct.CLEAR_ON.get(p) == q or ct.CLEAR_ON.get(q) == p:
          # ...one laid on the other: inside its well, its wall clear
          top, under = (p, q) if ct.CLEAR_ON.get(p) == q else (q, p)
          reach = np.max(np.linalg.norm(outlines[top] - middles[under], axis=1))
          assert reach < dw.PLATE_R - dw.PLATE_WALL_T - 0.003, (k, top, under, reach)
          continue
        gap = np.min(np.linalg.norm(outlines[p][:, None, :] - outlines[q][None, :, :], axis=2))
        assert gap > 0.004, (k, p, q, gap)
        # ...and neither inside the other
        for a_, b_ in ((p, q), (q, p)):
          r = np.max(np.linalg.norm(outlines[b_] - middles[b_], axis=1))
          assert np.linalg.norm(middles[a_] - middles[b_]) > r, (k, a_, "inside", b_)
    assert tray[1] + tray[3] <= half + 1e-9 and tray[1] - tray[3] > 0.06, (k, "tray")
    # the bin on the floor clear of the table's south-east leg
    bx, by = to_t(*so.containers["bin"][:2])
    leg = (hw.TABLE_LEG_IN, -(half - hw.TABLE_LEG_IN))
    reach = cl.BIN_IN[1] + cl.BIN_WALL
    assert abs(by - leg[1]) - reach > hw.TABLE_LEG, (k, "bin against the leg")


def test_a_robot_part_at_the_tray_or_the_bin_is_in_the_way_and_one_touching_a_piece_works_it():
  """Put away, a table cleared's things touch nothing, so an offer would set
  the tray or the bin down round a robot's part standing where they go (a
  mocap body, as the shop's cart): a part within `CLEAR_M` of either's box
  is in the way; one across the room is not. A part touching a piece set
  out works it (`touched_by`), whatever its kind."""
  so = ct.clear_set_out(0)
  for name in ("tray", "bin"):
    x, y, _ = so.containers[name]
    model, data = _world(part=((x, y, 0.40 if name == "bin" else ct.TABLE_H + 0.02), 0.04))
    mujoco.mj_forward(model, data)
    part = {model.geom("part").id}
    assert restaurant.away(model, data, restaurant.TABLE)
    assert not restaurant.touched_by(model, data, restaurant.TABLE, part), name
    assert restaurant.in_the_way(model, data, restaurant.TABLE, part), name
  tx, ty = hw.DINING_TABLES[hw.SET_TABLE + 1]
  model, data = _world(part=((tx, ty - 1.2, 0.3), 0.04))
  mujoco.mj_forward(model, data)
  assert not restaurant.in_the_way(model, data, restaurant.TABLE, {model.geom("part").id})
  # ...a part resting on the can set out
  x, y, _ = so.pieces["can"]
  model, data = _world(part=((x, y, ct.TABLE_H + cl.CAN_H + 0.045), 0.04))
  restaurant.set_out(model, data, restaurant.TABLE, 0, kind="clear_table")
  for _ in range(50):
    mujoco.mj_step(model, data)
  assert restaurant.touched_by(model, data, restaurant.TABLE, {model.geom("part").id})


def test_the_napkins_spot_in_the_way_is_where_it_is_set_out_on_the_second_plate():
  """The napkin's set-out is an offset from the second plate's middle
  (`CLEAR_ON`): what stands in the way of an offer is asked where the napkin
  is set out (`_clear_middles`' middle), and never at that offset read as a
  place on the table -- the table's south edge, where a robot at the place
  has its hands (the code review of #757's stage 1)."""
  model, _ = _world()
  spots = [c[:2] for c, _ in restaurant._spots(model)]
  ox, oy = ct.place_to_world(*ct.CLEAR_SOURCES["napkin"][0])
  assert not any(math.hypot(x - ox, y - oy) < 0.01 for x, y in spots), "a spot at the offset"
  mx, my = restaurant.CLEAR_PARK_AT["napkin"]
  assert any(math.hypot(x - mx, y - my) < 1e-9 for x, y in spots), "no spot at the napkin"


def test_an_offer_of_a_table_cleared_in_a_world_without_its_things_is_said_and_sets_nothing(
    tmp_path):
  """A table cleared offered where the world has the dishware but not the
  tray and the bin (a world built without them, as `test_table_job`'s
  stub is) -- a cadence that names it, a restart over a save that holds
  one -- is said, and nothing is set
  out or drawn: never a KeyError on the physics seam (the code review of
  #757's stage 1)."""
  from test_table_job import _life  # noqa: I001 -- tests/ is on sys.path
  from pluggybot.lifecycle import HUMANOID_HOME, task_producer
  life = _life(tmp_path)
  assert restaurant.present(life.model) and not restaurant.clearing_present(life.model)
  made, secret = task_producer(life.tasks, HUMANOID_HOME, procedures=True)._build(
    "clear_table", restaurant.TABLE)
  task = life.tasks.offer("clear_table", restaurant.TABLE, params=made, secret=secret,
                          ttl=3000.0, t=float(life.data.time))
  said = []
  life.say_hooks.append(lambda t, msg, *a: said.append(msg))
  mass = life.model.body_mass.copy()
  life._set_out_job(task)
  assert any(m == f"TASK {task.id}: this world has nothing at the {restaurant.TABLE} to set "
             "out for clear_table" for m in said), said
  assert np.array_equal(life.model.body_mass, mass)
  assert restaurant.away(life.model, life.data, restaurant.TABLE)
  life.restore_jobs()
  assert restaurant.away(life.model, life.data, restaurant.TABLE)


def test_an_open_offer_of_a_table_cleared_without_its_things_is_said_at_its_offer_alone(tmp_path):
  """...and while it stays open, the sweep (`_put_away_step`, every
  `CHECK_S`) neither sets it out nor says so again, and a restart's set-out
  of the offers its save never saw (`set_out_unseen`) says it once and
  reports no table set out (#757's review: said every second for as long as
  the offer stayed open, and reported in the restore's `setOut`)."""
  from test_table_job import _life, _sweep  # noqa: I001 -- tests/ is on sys.path
  from pluggybot.lifecycle import HUMANOID_HOME, task_producer
  life = _life(tmp_path)
  made, secret = task_producer(life.tasks, HUMANOID_HOME, procedures=True)._build(
    "clear_table", restaurant.TABLE)
  task = life.tasks.offer("clear_table", restaurant.TABLE, params=made, secret=secret,
                          ttl=3000.0, t=float(life.data.time))
  said = []
  life.say_hooks.append(lambda t, msg, *a: said.append(msg))
  nothing = (f"TASK {task.id}: this world has nothing at the {restaurant.TABLE} to set out for "
             "clear_table")
  life._set_out_job(task)
  for _ in range(4):
    _sweep(life)
  assert said.count(nothing) == 1, said
  assert restaurant.away(life.model, life.data, restaurant.TABLE)
  assert life.set_out_unseen(task.number - 1) == []
  assert said.count(nothing) == 2, said


def test_a_piece_just_past_its_containers_walls_is_told_how_far_past():
  """A reading is printed against its line (#737): a piece whose middle
  ended past its container's walls is told how far past them, not only how
  far from the middle -- 1 mm past the tray's near wall, a cup reads it (the
  code review of #757's stage 1)."""
  model, data = _set_out()
  _cleared(model, data)
  _put(model, data, "cup", "tray", (-(cl.TRAY_IN[0] + 0.001), 0.10))
  mujoco.mj_forward(model, data)
  ok, metrics, why = _graded(model, data)
  assert metrics["cup"]["inM"] == pytest.approx(-0.001, abs=1e-4)
  assert not ok and why.startswith("the cup ended "), why
  assert "cm from the tray's middle, 0.1 cm past its walls: each dish must rest" in why, why


def test_a_world_without_a_table_cleareds_things_is_refused_its_set_out():
  """The table set's world (`restaurant.attach` alone, as every served house
  is in stage 1) has no tray or bin: its offer of the kind is a KeyError the
  lifecycle's set-out says, never pieces set out into nothing."""
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  restaurant.attach(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  assert restaurant.present(model) and not restaurant.clearing_present(model)
  with pytest.raises(KeyError, match="no tray or bin"):
    restaurant.set_out(model, data, restaurant.TABLE, 0, kind="clear_table")


# ---- the tags, the kind, its rows and its words --------------------------------------------


def test_the_tags_are_the_registrys_each_its_own_and_drawn():
  others = [i for ids in (tags.BLOCK_TAG_IDS, tags.MASS_TAG_IDS, tags.PLATE_TAG_IDS,
                          tags.CHEST_TAG_IDS, tags.DRAWER_TAG_IDS, tags.DOOR_TAG_IDS,
                          tags.CUBE_TAG_IDS, tags.MAT_TAG_IDS, tags.STATION_TAG_IDS,
                          tags.COUNTER_TAG_IDS, tags.STATION_2_TAG_IDS, tags.STATION_3_TAG_IDS,
                          tags.RESTAURANT_TAG_IDS, tags.SHOP_TAG_IDS, tags.PARK_TAG_IDS,
                          tags.ROOM_TAG_IDS, tags.STUDY_TAG_IDS, tags.DISH_TAG_IDS,
                          tags.PLACE_TAG_IDS, tags.STOCK_TAG_IDS, tags.LABEL_TAG_IDS)
            for i in ids]
  others += [i for ids in tags.BOARD_TAG_IDS.values() for i in ids]
  mine = list(tags.CLEAR_TAG_IDS)
  assert not set(mine) & set(others) and len(set(mine)) == len(mine)
  # #757's call 7: 94 the second plate, 95-97 the trash (97 the folded
  # napkin's, its own round's), 98 the tray, 99 the bin
  assert set(mine) == {94, 95, 96, 98, 99} and set(cl.TAG_OF.values()) == set(mine)
  for i in mine:
    assert tags.TAG_SIZES[i] == tags.CLEAR_TAG_SIZES[i]
    assert (Path(__file__).parent.parent / "models" / "tags" / f"tag{i}.png").exists(), i
  assert tags.TAG_SIZES[94] == tags.TAG_SIZES[90], "the second plate's the plate's"


def test_the_pieces_are_shaped_for_the_gripper_they_meet():
  from pluggybot.humanoid import parts
  for across in (2 * cl.CAN_R, 2 * cl.NAPKIN[0], 2 * cl.NAPKIN[1]):
    assert across < parts.GRIPPER.stroke - 0.010


def test_the_tray_holds_the_stack_and_the_cup_and_the_fork_on_its_floor():
  """Criterion 1 as drafted: a dish resting on the stack is over the rim
  (the upper plate's floor 33 mm up, the rim 30), so the tray's floor holds
  the stack, and beside it the cup and the fork end to end."""
  inside = 2 * min(cl.TRAY_IN)
  assert dw.PLATE_H + dw.PLATE_FLOOR_T > cl.TRAY_RIM > dw.PLATE_H
  assert inside - 2 * dw.PLATE_R >= 2 * dw.CUP_R + 0.02
  assert inside >= 2 * (dw.HANDLE[0] + dw.HEAD[0]) + 2 * dw.CUP_R


def test_the_clear_job_is_offered_in_the_house_alone_paid_for_its_time_and_the_check_not():
  """Ben's word of 12-07: the house's cadence names `clear_table` and the
  default's does not, its row paid as the table's are for their time (90 a
  16 minutes, rounded) and shown where it is offered, the check's row --
  the practice's -- paying nothing."""
  from pluggybot.economy.cadence import CADENCE_PATH, Cadence
  from pluggybot.lifecycle import HUMANOID_HOME
  from pluggybot.mind.overseer import world_kinds
  rows = json.loads((SRC / "economy" / "challenges.json").read_text())["tasks"]
  assert rows["clear"]["base"] == 0 and rows["clear"].get("bonus", 0) == 0
  assert rows["clear_table"]["base"] == round(90 * KINDS["clear_table"].minutes / 16) == 169
  for row in ("clear", "clear_table"):
    assert rows[row]["shown"] is False, row
    assert row in scoring.EVALUATORS and row in scoring.SAMPLERS, row
    assert row not in scoring.default_table().offered, row
  assert HAND_JOBS["clear_table"] == "clear"
  assert scoring.EVALUATORS["clear_table"] is scoring.EVALUATORS["clear"]
  assert KINDS["clear_table"].target_kind == "table" and KINDS["clear_table"].draws
  assert restaurant.SET_OUTS["clear_table"] is ct.clear_set_out
  worlds = json.loads(CADENCE_PATH.read_text())["worlds"]
  assert [w for w in ["", *worlds] if "clear_table" in Cadence.load(w, CADENCE_PATH).kinds] \
    == [HUMANOID_HOME]
  assert "clear_table" in world_kinds(HUMANOID_HOME)
  assert restaurant.CLEAR_SERVED is True


def test_the_served_house_has_a_table_cleareds_things_and_they_moved_its_fingerprint(
    monkeypatch):
  """Offered, its things are compiled into the served house, put away
  until its offer sets them out -- which moved the world's geometry
  fingerprint (`continuation.fingerprint`: both robots' maps dropped at
  that deploy). `CLEAR_SERVED` False is the house before it."""
  from pluggybot.continuation import fingerprint
  from pluggybot.humanoid import world as humanoid_world
  served = humanoid_world.home_spec().compile()
  assert restaurant.present(served) and restaurant.clearing_present(served)
  assert restaurant.sets_out(served, "clear_table")
  data = mujoco.MjData(served)
  mujoco.mj_forward(served, data)
  assert restaurant.away(served, data, restaurant.TABLE), "put away until an offer"
  monkeypatch.setattr(restaurant, "CLEAR_SERVED", False)
  before = humanoid_world.home_spec().compile()
  assert restaurant.present(before) and not restaurant.clearing_present(before)
  assert fingerprint(before) != fingerprint(served), "serving them moved it"


def test_the_sentence_says_the_graders_own_numbers_within_the_cap():
  words = KINDS["clear_table"].template
  assert f"{100 * clear.STACK_M:.0f} cm" in words and f"{clear.DROP_M_S:g} m/s" in words
  assert f"{clear.HOLD_S:g} s later" in words and "upright" in words
  assert "without falling" in words and "write the procedure" in words
  assert len(words.format(minutes=999, offered=99_999_999)) <= MAX_DESCRIPTION


def test_a_clears_reading_says_what_it_flatters():
  from pluggybot.evaluation import attempts as at
  said = at.flatters("clear")
  assert any("telling dishes from trash" in f for f in said) and any("chair" in f for f in said)
  assert at.WATCH_FLATTERS in said and "clear" in at.GRADERS
  # ...and nothing of the table's shape: the check's is the served one, a top
  # on legs since #560 (`test_table_job`'s one geometry; #757's review)
  assert not any("solid box" in f for f in said)


def test_the_kits_limit_is_three_times_the_references_slowest_run():
  """The attempt kit's limit for the clear check is the lid's and the door's
  rule: three times our procedure's slowest pass, set before any mind flew
  it (#757's review: it was 900 s, on no stated basis)."""
  from pluggybot.evaluation import attempts as at
  task = at.Task(chest=0, grader="clear")
  assert task.limit_s == at.JOB_LIMIT_S["clear"] == 3 * at.CLEAR_REFERENCE_S


def test_its_grade_through_the_lifecycle_is_the_checks_and_says_a_fall_first():
  """The lifecycle grades a held clear_table by its check's module
  (`_hand_grader`) -- its measure, its watch, its hold -- and its sampler."""
  from pluggybot.lifecycle import _hand_grader
  assert _hand_grader("clear") is clear
  assert scoring.SAMPLERS["clear_table"] is clear.sample_clear
  assert clear.HOLD_S == lid.HOLD_S
