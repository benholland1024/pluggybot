"""With no LIDAR a step's walk past what its look sees goes over floor its
D435 saw before (#837): `FloorMemory` (`humanoid/mission.py`), `seen_before`
and `_past_look` (`humanoid/body.py`), `Body.lost_grip`
(`procedure/steps.py`). Each clause pinned as cheaply as it fails for the
right reason: a memory built by hand, or folded from made-up pictures, and
judged by a direct call; a body on a bare floor where the claim is about a
step. docs/SimNotes.md, "A step over floor it saw", has the story."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import (STEP_LEVEL_WAIT_S, STEP_OWN_M, STEP_SEEN_HALF_M, STEP_STOP_S,
                                     STEP_V, STEP_VIEW_RAD, STEP_WALL_M, seen_before)
from pluggybot.humanoid.mission import (_DISC, FLOOR_FREE_S, KNEE_JUMP_M, KNEE_JUMP_RAD, KNEE_M, KNEE_S,
                                        LOW_MIN_Z, STEP_SEEN_CELL_M, STEP_SEEN_TOL_M, FloorMemory,
                                        _cell_centres, _cell_keys, seen_columns)
from pluggybot.perception.depth import DepthPicture
from pluggybot.procedure import steps
from test_hands import _Life, _stub
from test_step_look import _picture, _turn

CELL = STEP_SEEN_CELL_M
#: A step's way along +x from the pelvis, as far as a 0.5 m step reads it.
REACH = 0.5 + STEP_V * STEP_STOP_S + STEP_WALL_M
POSE = (0.0, 0.0, 0.0)


def _memory(free=(), met=(), t: float = 0.0) -> FloorMemory:
  """A memory holding cells seen free (`free`, floor points) and met (`met`:
  those points kept, their cells met), all at time `t`."""
  mem = FloorMemory()
  fk, mk = _cell_keys(np.array(free).reshape(-1, 2)), _cell_keys(np.array(met).reshape(-1, 2))
  fk = np.unique(fk[~np.isin(fk, mk)])
  mk = np.unique(mk)
  mem.restore_kept({"seen": [0.0, 0.0, 0.0]}, {
    "floorKeys": np.concatenate((mk, fk)), "floorT": np.full(len(mk) + len(fk), float(t)),
    "floorMet": np.concatenate((np.ones(len(mk), bool), np.zeros(len(fk), bool))),
    "floorPts": np.array(met, dtype=float).reshape(-1, 2)})
  return mem


def _corridor_cells(half=STEP_SEEN_HALF_M, reach=REACH):
  """Every floor point of the way along +x from the pelvis that a step's
  look asks, `unseen_along`'s lattice."""
  along = np.arange(0.0, reach + 1e-9, CELL)
  across = np.arange(-half, half + 1e-9, CELL)
  S, L = (a.ravel() for a in np.meshgrid(along, across, indexing="ij"))
  return np.stack([S, L], axis=1)[np.hypot(S, L) > STEP_OWN_M]


def _judge(mem, t, way=(1.0, 0.0), corrected=(0.0, 0.0, 0.0), reach=REACH):
  return seen_before(mem, (0.0, 0.0), *way, reach, POSE, corrected, t)


def test_floor_seen_free_counts_for_five_minutes_and_a_thing_met_for_one():
  """Every cell of the way seen free goes until `FLOOR_FREE_S`, then the
  first is refused; a thing met across it (its points kept) ends the way
  short of it while it counts, `KNEE_S`, and past that is a cell that no
  longer counts -- refused there, never stepped through."""
  assert (FLOOR_FREE_S, KNEE_S) == (300.0, 60.0)
  free = _corridor_cells()
  mem = _memory(free=free)
  assert _judge(mem, FLOOR_FREE_S - 0.1) is None
  assert _judge(mem, FLOOR_FREE_S + 0.1) == pytest.approx(STEP_OWN_M, abs=CELL)
  # ...its points two cells deep: the look counts a cell behind a face it met
  wall = free[(free[:, 0] > 0.39) & (free[:, 0] < 0.43)]
  mem = _memory(free=free[free[:, 0] < 0.39], met=wall)
  assert _judge(mem, KNEE_S - 0.1) is None
  assert _judge(mem, KNEE_S + 0.1) == pytest.approx(0.4, abs=1e-9)
  # ...and floor never seen is refused where it begins
  assert _judge(_memory(free=free[free[:, 0] < 0.3]), 1.0) == pytest.approx(0.3, abs=1e-9)
  assert _judge(FloorMemory(), 1.0) == pytest.approx(STEP_OWN_M, abs=CELL)


def test_the_way_asked_is_the_looks_own_no_wider():
  """The cells asked are `unseen_along`'s corridor and no margin: a cell
  left unseen just outside it changes nothing, one inside refuses; a thing
  met ends the way only within its band (its half and a cell)."""
  free = _corridor_cells()
  ys = np.unique(np.rint(free[:, 1] / CELL)) * CELL
  outside = [(s, y) for s in np.arange(0.0, REACH, CELL) for y in (ys.min() - CELL, ys.max() + CELL)]
  assert _judge(_memory(free=free), 1.0) is None
  assert _judge(_memory(free=np.concatenate((free, outside))), 1.0) is None
  hole = free[~((np.abs(free[:, 0] - 0.45) < 1e-9) & (free[:, 1] == free[:, 1].max()))]
  assert _judge(_memory(free=hole), 1.0) == pytest.approx(0.45, abs=1e-9)
  # ...a thing met at the band's edge ends it, one past it does not
  short = free[free[:, 0] < 0.54]
  edge = STEP_SEEN_HALF_M + CELL - 0.005
  assert _judge(_memory(free=short, met=[(0.5, edge)]), 1.0) is None
  assert _judge(_memory(free=short, met=[(0.5, edge + 0.01)]), 1.0) == pytest.approx(0.55, abs=1e-9)


def test_each_cells_newest_frame_decides():
  """A wall seen across the way and then, in a newer frame, floor seen free
  there: free counts (five minutes); floor seen free and then a thing met
  there: the thing counts, and once it no longer does the way is refused
  there -- the older free sighting never stands in for it."""
  wall, bare = _picture(wall_x=0.6), _picture()
  mem = FloorMemory()
  mem.fold(wall, 0.0, POSE, POSE)
  assert mem.met.any(), "premise: the wall's face is met"
  mem.fold(bare, 10.0, POSE, POSE)
  assert not mem.met.any()
  assert _judge(mem, 100.0, reach=0.9) is None
  mem = FloorMemory()
  mem.fold(bare, 0.0, POSE, POSE)
  assert _judge(mem, 100.0, reach=0.9) is None, "premise: the floor alone goes"
  mem.fold(wall, 10.0, POSE, POSE)
  assert _judge(mem, 50.0, reach=0.9) is None
  assert _judge(mem, 100.0, reach=0.9) is not None


def test_the_memory_holds_floor_within_reach_and_a_jump_forgets_it():
  """A fold keeps the cells within `KNEE_M` of the pelvis; a jump of its
  belief past `KNEE_JUMP_M` or `KNEE_JUMP_RAD` forgets them all, a smaller
  one nothing."""
  mem = FloorMemory()
  mem.fold(_picture(), 0.0, POSE, POSE)
  assert len(mem.keys)
  mem.fold(_picture(), 1.0, (1.0, 0.0, 0.0), POSE)
  assert (np.hypot(*(_cell_centres(mem.keys) - (1.0, 0.0)).T) <= KNEE_M).all()
  assert (mem.t[np.hypot(*_cell_centres(mem.keys).T) < 0.3] == 0.0).any(), "premise: old floor kept"
  mem.fold(_picture(), 2.0, (3.0, 0.0, 0.0), POSE)
  assert (np.hypot(*(_cell_centres(mem.keys) - (3.0, 0.0)).T) <= KNEE_M).all()
  assert len(mem.keys) and not (mem.t == 0.0).any(), "walked off, the floor it saw first is gone"
  for jump, gone in (((0.9 * KNEE_JUMP_M, 0.0, 0.0), False), ((1.1 * KNEE_JUMP_M, 0.0, 0.0), True),
                     ((0.0, 0.0, 1.1 * KNEE_JUMP_RAD), True)):
    mem = FloorMemory()
    mem.fold(_picture(), 0.0, POSE, POSE)
    n = len(mem.keys)
    mem.counts(np.zeros((1, 2)), 1.0, jump)
    assert len(mem.keys) == (0 if gone else n), jump


def _plain(pic, q):
  """The step's reading asked plainly: every height of every column at once,
  each point laid by the pinhole (`DepthPicture.project`)."""
  zs = np.arange(LOW_MIN_Z, float(pic.eye[2]) + 1e-9, CELL)
  rows, cols = pic.z.shape
  pts = np.stack([np.repeat(q[:, 0], len(zs)), np.repeat(q[:, 1], len(zs)), np.tile(zs, len(q))], axis=1)
  axial = -((pts - pic.eye) @ pic.turn)[:, 2]
  ahead = axial > 1e-6
  rc = np.full((len(pts), 2), -1, dtype=np.int64)
  rc[ahead] = np.rint(pic.project(pts[ahead])).astype(np.int64)
  inside = ahead & (rc[:, 0] >= 0) & (rc[:, 0] < rows) & (rc[:, 1] >= 0) & (rc[:, 1] < cols)
  read = np.full(len(pts), np.nan)
  read[inside] = pic.z[rc[inside, 0], rc[inside, 1]]
  with np.errstate(invalid="ignore"):
    met = read >= axial - STEP_SEEN_TOL_M - 3.0 * pic.noise_k * axial * axial
  return met.reshape(len(q), len(zs)).any(axis=1)


def test_a_frames_reading_is_the_looks_own_asked_a_few_heights_at_a_time():
  """`seen_columns` -- only a column between its picture's corners'
  bearings framed, only its heights inside the view asked, a few at a time
  -- reads every cell of a fold's disc and round it as the plain reading
  does, whichever way the camera turns: pitched as built, shallow, or so
  steep the picture holds the floor straight below."""
  rng = np.random.default_rng(7)
  base = _picture(wall_x=0.6, drop=rng.random((70, 120)) < 0.05)
  q = np.concatenate((_DISC[::4] * CELL, rng.uniform(-1.7, 1.7, (1000, 2))))
  for pitch, yaw in ((40.0, 0.7), (40.0, 180.0), (15.0, -115.0), (80.0, 0.0)):
    pitch, yaw = math.radians(pitch), math.radians(yaw)
    cz, sz = math.cos(yaw), math.sin(yaw)
    turn = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ _turn(pitch)
    pic = DepthPicture(z=base.z, points=base.points, eye=np.array([0.05, -0.03, 1.25]), turn=turn,
                       focal=base.focal, near=base.near, reach=base.reach, noise_k=base.noise_k)
    fast, plain = seen_columns(pic, q), _plain(pic, q)
    assert plain.any() and (~plain).any(), "premise: some seen, some not"
    assert np.array_equal(fast, plain), (pitch, yaw, int((fast != plain).sum()))


def _floor_body(scenery: str = "", **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, **{"noise": "switch", "sensors": "cameras", **kw})


@pytest.fixture(scope="module")
def bare():
  return _floor_body()


def test_a_fall_a_get_up_new_drivers_and_a_lost_grip_forget_the_floor():
  """What it saw of the floor goes where no leg counts how the body moved --
  new drivers (a start, a stand-up), a get-up's end, a fall -- and where a
  hand verb says its grip lost what it held (`lost_grip`)."""
  b = _floor_body()
  mi = b.mission
  for forget in (mi.fresh_drivers, mi._stood_up, b.lost_grip, mi._fell):
    b.start_at(0.0, 0.0, 0.0)
    b.run(b.hold_routine(0.3))
    assert len(mi.seen_floor.keys), "premise: it saw the floor"
    forget()
    assert not len(mi.seen_floor.keys), forget.__name__


def test_only_a_lost_grip_a_verb_did_not_ask_for_is_told():
  """A verb that ends with a hand empty that held as it began, or whose
  report says its grip let go or a hand dropped what it held, tells the body
  (`lost_grip`); `open_hand` and `withdraw` were asked to let go, and a
  verb whose hands held nothing tells nothing."""
  def verb(name, rep, empty=True):
    def run(life, args):
      if empty:
        life.body.grips["left"] = False
      return rep
      yield
    return steps.Verb(name, {}, run, "")

  def told(name, rep, held=True, empty=True):
    body = _stub()
    body.grips["left"] = held
    life = _Life(body)
    gen = steps._verb_routine(life, verb(name, rep, empty), {})
    with pytest.raises(StopIteration):
      next(gen)
    return body.grips_lost
  assert told("reach", {"ok": True}) == 1
  assert told("open_hand", {"ok": True}) == 0 and told("withdraw", {"ok": True}) == 0
  assert told("move_hand", {"ok": False, "why": "let go"}, empty=False) == 1
  assert told("step", {"ok": True, "dropped": ["left"]}, empty=False) == 1
  assert told("reach", {"ok": True}, held=False) == 0
  assert told("close_hand", {"ok": True}, empty=False) == 0


def test_a_restore_keeps_the_floor_it_saw_and_judges_alike(bare):
  """The memory rides a save (`kept_state`): restored into another body it
  holds the same cells and judges every way alike."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.5))
  b.run(b.step_routine(0.0, 0.0, math.pi / 2))
  mi = b.mission
  assert len(mi.seen_floor.keys) and mi.seen_floor.met.sum() == 0
  state, arrays = b.kept_state()
  other = _floor_body()
  other.restore_kept(state, arrays)
  got = other.mission.seen_floor
  for k in ("keys", "t", "met", "pts"):
    assert np.array_equal(getattr(got, k), getattr(mi.seen_floor, k)), k
  t = float(b._d.time)
  for deg in (0.0, 45.0, 90.0, 180.0, -90.0):
    way = (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
    assert (seen_before(got, (0.0, 0.0), *way, REACH, mi.pose, mi.odo.corrected, t)
            == seen_before(mi.seen_floor, (0.0, 0.0), *way, REACH, mi.pose, mi.odo.corrected, t))


def test_under_the_lidar_or_its_net_nothing_is_remembered():
  """Only a robot with no LIDAR keeps the floor: one on the LIDAR, or
  under an instrument's safety net, folds nothing."""
  for kw in ({"sensors": "lidar"}, {"net": True}):
    b = _floor_body(**kw)
    b.start_at(0.0, 0.0, 0.0)
    b.run(b.hold_routine(0.5))
    assert not len(b.mission.seen_floor.keys), kw


def test_past_what_a_look_sees_only_a_step_of_its_own_is_remembered(bare, monkeypatch):
  """Inside `STEP_VIEW_RAD` a step never asks its memory; past it, a step
  the unplug asks (`remember` false) or one taken with its plug in is
  refused whatever the memory holds -- the unplug's step back is its own
  rule -- and any other goes where its memory holds it."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  asked = []
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: asked.append(a) or None)
  near = 0.9 * STEP_VIEW_RAD
  ahead = [(0.3 * math.cos(near), 0.3 * math.sin(near))]
  assert not b._past_look(ahead, 0.0) and not b._past_look(ahead, 0.0, remember=False) and not asked
  monkeypatch.setattr(b, "charging", lambda: True)
  assert not b._past_look(ahead, 0.0) and not asked
  monkeypatch.setattr(b, "charging", lambda: False)
  assert b.run(b.step_routine(0.2, 0.0, 0.0))["why"] == "stepped" and not asked
  side = [(0.0, 0.2)]
  assert not b._past_look(side, 0.0) and len(asked) == 1
  assert b._past_look(side, 0.0, remember=False) and len(asked) == 1
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0, way_in=True))
  assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t0
  monkeypatch.setattr(b, "charging", lambda: True)
  assert b._past_look(side, 0.0) and len(asked) == 1
  monkeypatch.setattr(b, "charging", lambda: False)
  # ...each walk of a step from where the one before it ends, turned
  asked.clear()
  assert not b._past_look([(0.0, 0.2), (0.0, 0.3)], math.pi / 2)
  ox, oy = b.mission.head_origin()
  start = (-oy, ox)
  assert [a[3] for a in asked] == [pytest.approx(start), pytest.approx((start[0] - 0.2, start[1]))]
  assert [a[:2] for a in asked] == [pytest.approx((-1.0, 0.0)), pytest.approx((-1.0, 0.0))]


def test_the_other_robot_still_keeps_a_remembered_step_off(bare, monkeypatch):
  """A step its memory would let go is still kept off another robot
  (`_kept_off`), before it turns or its legs move."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  monkeypatch.setattr(b, "_remembered", lambda *a, **kw: None)
  keep = {"by": "keep", "m": 0.5, "keepM": 0.65}
  monkeypatch.setattr(b, "_kept_off", lambda *a, **kw: keep)
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.2, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "keep" and float(b._d.time) == t0


#: A box standing 0.7 m to the left of the start: its face at 0.6 m.
BOX = '<geom name="box" type="box" pos="0 0.7 0.4" size="0.3 0.1 0.4"/>'


def test_a_sidestep_over_floor_seen_stops_short_of_what_it_met_by_its_knees():
  """Walked in toward a box, then turned away from it, a sidestep toward it
  goes over the floor its D435 saw walking in -- the way ends short of the
  box's face, met within `KNEE_S` -- and its walk stops on what its knees'
  memory holds (`_Room`), `STEP_LOW_M` off; with nothing remembered it never
  moves."""
  b = _floor_body(scenery=BOX)
  b.start_at(0.0, -0.4, math.pi / 2)
  b.run(b.hold_routine(0.5))
  assert b.run(b.step_routine(0.4, 0.0, 0.0))["why"] == "stepped"
  mi = b.mission
  assert mi.seen_floor.met.any(), "premise: it met the box's face"
  rep = b.run(b.step_routine(0.0, 0.5, -math.pi / 2))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "low", rep
  assert 0.6 - b.true_pose()[1] > 0.15
  b.start_at(0.0, 0.0, 0.0)
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.0, 0.3, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"] == {"by": "unseen"} and float(b._d.time) == t0


def test_a_walks_look_taken_leaning_waits_for_a_level_one_and_at_its_bound_refuses(
    bare, monkeypatch):
  """A walk's look its memories did not keep (off level) is taken again,
  standing, until one is level -- then the walk goes -- or until
  `STEP_LEVEL_WAIT_S`, then refused as before ("unseenWalk")."""
  b = bare
  b.start_at(0.0, 0.0, 0.0)
  b.run(b.hold_routine(0.3))
  mi = b.mission
  look, leaning = mi._camera_look, []

  def lean():
    look()
    if leaning:
      leaning.pop()
      mi.look_folded = False
  monkeypatch.setattr(mi, "_camera_look", lean)
  leaning[:] = [1, 1, 1]
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "stepped" and not leaning
  leaning[:] = [1] * 1000
  t0 = float(b._d.time)
  rep = b.run(b.step_routine(0.2, 0.0, 0.0))
  assert rep["why"] == "blocked" and rep["keptOff"]["by"] == "unseenWalk"
  assert STEP_LEVEL_WAIT_S - 0.01 <= float(b._d.time) - t0 <= STEP_LEVEL_WAIT_S + 2.0
