"""With no LIDAR a station's dock fix keeps the map's floor alone (#837
lane C; `HumanoidMission.fix_keeps`, `keep_map`, `HumanoidBody._fix_at`): a
robot that sees 3 m cannot lay a dropped map again as it walks. Or, told
so, it keeps the map as it lies, or drops it. `floor` is the default: it
passed the judges, and lies lost the walk home.
Each rule pinned by a direct call, the fix's branch on one body on a bare
floor with walls painted into its map. docs/SimNotes.md, "A station's fix
keeps the camera robot's map", has the story."""

import ast
import copy
import math
import pathlib
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot.body import RackPose, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import KEEP_FIX_MAX_M, UNPLUG_FIX_MAX_M, UNPLUG_FIX_MAX_RAD, _fixed_to
from pluggybot.humanoid.mission import KEPT_FLOOR
from pluggybot.mapping.frontier import FREE_THRESH
from pluggybot.mapping import walls as W


@pytest.fixture(scope="module")
def cams():
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="kept", sensors="cameras")


#: Three walls painted along x = WALL_X, each last hit at its walk
#: (`wall_walk`).
WALL_X, WALKS = (1.0, -1.0, 2.5), (10.0, 0.0, 5.0)


def _mapped(cams, monkeypatch, how: str):
  """The body's map holding three walls (`WALL_X`, `WALKS`), the low layer a
  cell beside the first, a place on it; its axes taught, the station made
  2 m ahead; `fix_keeps` = `how` (None: the class's default)."""
  mi, w = cams.mission, cams.mission.walls
  if how is not None:
    monkeypatch.setattr(mi, "fix_keeps", how)
  monkeypatch.setitem(mi.stations, "made", (RackPose(2.0, 0.0, math.pi), (0, 1)))
  monkeypatch.setattr(mi, "station", "made")
  cams.forget_world()
  cams.start_at(0.0, 0.0, 0.0)
  t = float(mi.data.time)
  w.restore_kept(W.WallHeading().kept_state())
  w.known(t - 60.0, 0.0)
  w.x[0], w.P[0, 0], w.taught = 0.0, 1e-8, True
  g = mi.grid
  mi.walked_m = 10.0
  mi.wall_walk[...] = -np.inf                # ...a forget leaves stamps where no wall is
  rows = slice(*sorted(int((v - g.y_min) / g.resolution) for v in (-1.0, 1.0)))
  for x, walk in zip(WALL_X, WALKS):
    g.grid[rows, _col(mi, x)] = 3.0
    mi.wall_walk[rows, _col(mi, x)] = walk
  mi.low[rows, _col(mi, WALL_X[0]) - 1] = 1.0
  tag = 7
  monkeypatch.setattr(mi.places, "ids", frozenset({tag}))
  mi.places.see(tag, WALL_X[0], 0.0, t, 0.0)
  return mi, tag


def _col(mi, x):
  g = mi.grid
  return int((x - g.x_min) / g.resolution)


def _row(mi, y):
  g = mi.grid
  return int((y - g.y_min) / g.resolution)


def _fix(cams, off, dock=True, turn_deg=0.0):
  """The station seen `off` m further along x than the belief puts it: the
  fix moves the belief `-off` along x."""
  prior = cams._station
  return cams._fix_at(SimpleNamespace(x=prior.x + off, y=prior.y,
                                      yaw=prior.yaw + math.radians(turn_deg)), dock=dock)


def test_the_dock_fix_keeps_the_map_as_it_lies(cams, monkeypatch):
  mi, tag = _mapped(cams, monkeypatch, "lies")
  before = mi.grid.grid.copy(), mi.low.copy(), mi.wall_walk.copy()
  rec = _fix(cams, 0.2)
  assert rec["moved"] and not rec["dropped"], rec
  assert cams.pose[0] == pytest.approx(-0.2, abs=1e-6), "the belief moves"
  # ...and the map, its layer, its walk stamps and the place stay
  for a, was in zip((mi.grid.grid, mi.low, mi.wall_walk), before):
    assert np.array_equal(a, was)
  assert mi.places.get(tag).x == pytest.approx(WALL_X[0], abs=1e-6)
  assert mi.map_kept == {"how": "lies", "cells": int((mi.grid.grid > 1.0).sum())}


@pytest.mark.parametrize("how", ["floor", None])
def test_a_floor_fix_keeps_the_floor_and_forgets_the_walls(cams, monkeypatch, how):
  # ...a wall the old belief laid and one the new lays shut a door between
  # them (SimNotes): the floor stays, the map's and the layer's capped at
  # KEPT_FLOOR so a wall the drifted floor runs into lays again in a few
  # hits; every wall, the layer's too, goes back to unseen, and no stamp is
  # left for a doubting plan. ⚠ The camera robot's default (None): it passed
  # the judges (SimNotes, "A station's fix keeps the camera robot's map")
  mi, tag = _mapped(cams, monkeypatch, how)
  g = mi.grid
  sure, unsure = (g.resolution * 0.5 + v for v in (-0.5, -1.5))
  g.grid[_row(mi, 0.0), _col(mi, sure)] = -5.0
  g.grid[_row(mi, 0.0), _col(mi, unsure)] = -0.3
  mi.low[_row(mi, 0.0), _col(mi, sure)] = -2.0
  mi.low[_row(mi, 0.0), _col(mi, unsure)] = -0.3
  rec = _fix(cams, 0.2)
  assert rec["moved"] and not rec["dropped"], rec
  assert cams.pose[0] == pytest.approx(-0.2, abs=1e-6), "the belief moves"
  assert g.grid.max() <= 0.0 and mi.low.max() <= 0.0
  assert g.grid[_row(mi, 0.0), _col(mi, sure)] == KEPT_FLOOR < FREE_THRESH
  assert g.grid[_row(mi, 0.0), _col(mi, unsure)] == pytest.approx(-0.3)
  assert mi.low[_row(mi, 0.0), _col(mi, sure)] == KEPT_FLOOR, "the layer's floor capped as the map's"
  assert mi.low[_row(mi, 0.0), _col(mi, unsure)] == pytest.approx(-0.3)
  assert np.isneginf(mi.wall_walk).all()
  assert mi.places.get(tag).x == pytest.approx(WALL_X[0], abs=1e-6)
  assert mi.map_kept == {"how": "floor", "cells": 0}


@pytest.mark.parametrize("how", ["lies", "floor"])
@pytest.mark.parametrize("why, kw", [("the lost search's fix", dict(dock=False)),
                                     ("past the bound", dict(off=KEEP_FIX_MAX_M + 0.05)),
                                     ("the axes disagree", dict(off=0.0, turn_deg=6.0)),
                                     ("the axes not yet taught", dict(untaught=True)),
                                     ("a turn the axes keep", dict(turn_deg=2.5))])
def test_a_fix_the_rule_does_not_keep_drops_the_map(cams, monkeypatch, why, kw, how):
  # ...the map is never turned: kept only on axes the walls taught before
  # the fix and keep through it, by a turn under KEEP_FIX_MAX_RAD
  mi, tag = _mapped(cams, monkeypatch, how)
  kw = dict(kw)                              # ...each `how` pops its own
  if kw.pop("untaught", False):
    mi.walls.taught = False
  x, y, _ = cams.pose
  rec = _fix(cams, kw.pop("off", 0.2), **kw)
  assert rec["dropped"], why
  if why in ("the axes disagree", "a turn the axes keep"):
    # ...by a move the bound would keep
    assert math.dist(cams.pose[:2], (x, y)) < KEEP_FIX_MAX_M
    assert rec["wallAxes"] == ("forgotten" if why == "the axes disagree" else "kept"), rec
  assert not (mi.grid.grid > 1.0).any() and mi.places.get(tag) is None, why


def test_with_the_lidar_or_drop_the_fix_drops_the_map(cams, monkeypatch):
  mi, _ = _mapped(cams, monkeypatch, "drop")
  assert _fix(cams, 0.2)["dropped"]
  for how in ("lies", "floor", "doubt", None):
    # ...None, the default: the LIDAR's stack drops, whatever the switch,
    # and marks nothing
    mi, _ = _mapped(cams, monkeypatch, how)
    monkeypatch.setattr(mi, "sensors", "lidar")
    assert _fix(cams, 0.2)["dropped"], how
    assert not mi.forgotten.any(), how


def _aim(cams, station):
  """The hand's aim by `station` against the body: its seat ahead, to its
  left and the turn (`charge.to_seat`), and where the parked plug is
  gripped, in the frame of its feet."""
  from pluggybot.humanoid import charge
  x, y, yaw = cams.pose
  gx, gy, gz = charge.parked_grip(station)
  c, s = math.cos(yaw), math.sin(yaw)
  return (*charge.to_seat(cams, station), c * (gx - x) + s * (gy - y),
          -s * (gx - x) + c * (gy - y), gz)


def _seen_for(cams, dx, dy, turn_deg):
  """The look at the station that puts the belief `dx`, `dy` m and
  `turn_deg` from where it stands (`_fixed_to`): the commissioned station
  as the body so moved has it, seen from the belief."""
  prior = cams._station
  x, y, yaw = cams.pose
  tx, ty, tyaw = x + dx, y + dy, yaw + math.radians(turn_deg)
  c, s = math.cos(tyaw), math.sin(tyaw)
  lx, ly = c * (prior.x - tx) + s * (prior.y - ty), -s * (prior.x - tx) + c * (prior.y - ty)
  c, s = math.cos(yaw), math.sin(yaw)
  seen = RackPose(x + c * lx - s * ly, y + s * lx + c * ly, prior.yaw + yaw - tyaw)
  assert _fixed_to(prior, cams.pose, seen)[:3] == pytest.approx((tx, ty, tyaw), abs=1e-9)
  return seen


def _parts(w):
  """The walls' axes and the gyro's offset and scale, with their doubts:
  all of the heading's filter but the belief's own error."""
  keep = [0, 2, 3]
  return w.x[keep].copy(), w.P[np.ix_(keep, keep)].copy(), w.taught


@pytest.mark.parametrize("taught", [True, False])
@pytest.mark.parametrize("turn_deg", [0.0, 9.0])
def test_the_look_after_the_unplugs_step_back_puts_the_belief_right_and_keeps_the_floor(
    cams, monkeypatch, turn_deg, taught):
  # #837 (log entry 269; `HumanoidBody.fix_at_unplug`): plugged in, the creep
  # moves the body 0.13 m and turns it 9 deg while its legs count nothing.
  # With no LIDAR the look after the unplug's step back puts the belief right
  # by the station; what it measures is the creep, never the map's skew, so
  # the map is kept by `keep_map` whatever the turn and whether or not the
  # walls had taught the axes -- under the default `floor` its floor and the
  # places stay and every wall goes back to unseen: they hold what the crept
  # belief laid (main's review of 0f14ebf1). And the hand is given the
  # station where the fix put it: against the body, where the look saw it
  mi, tag = _mapped(cams, monkeypatch, None)
  mi.walls.taught = taught
  seen = _seen_for(cams, -0.2, 0.0, turn_deg)
  was, trace = _aim(cams, seen), []
  got = cams.fix_at_unplug(seen, trace)
  assert trace == [{"fix": "kept"}], trace
  assert got is cams._station
  assert cams.pose == pytest.approx((-0.2, 0.0, math.radians(turn_deg)), abs=1e-9)
  assert _aim(cams, got) == pytest.approx(was, abs=1e-9), "the hand's aim against the body"
  assert mi.grid.grid.max() <= 0.0 and mi.low.max() <= 0.0 and np.isneginf(mi.wall_walk).all()
  assert mi.places.get(tag).x == pytest.approx(WALL_X[0], abs=1e-6)
  assert mi.map_kept == {"how": "floor", "cells": 0}


def test_the_unplugs_fix_drops_the_map_only_when_told_to(cams, monkeypatch):
  # ...the switch says what it says: `drop` drops, the axes put back
  mi, tag = _mapped(cams, monkeypatch, "drop")
  trace = []
  cams.fix_at_unplug(_seen_for(cams, -0.2, 0.0, 9.0), trace)
  assert trace == [{"fix": "dropped"}], trace
  assert not (mi.grid.grid > 1.0).any() and mi.places.get(tag) is None
  assert mi.walls.taught


@pytest.mark.parametrize("turn_deg", [2.5, 9.0])
def test_the_unplugs_fix_sets_the_heading_as_known_and_weighs_nothing(cams, monkeypatch, turn_deg):
  # ...the creep's turn is the body's, real motion nobody counted, never the
  # heading filter's error: weighed (`WallHeading.fixed`) a turn under three
  # sigma was folded into the axes and the gyro's offset and scale, and one
  # past it forgot the taught axes and reopened the offset, so the next
  # dock's fix could not keep the map. Set as known: the belief's error
  # alone, at the station's sd; the axes, the gyro's parts and `taught` as
  # they were
  mi, _ = _mapped(cams, monkeypatch, None)
  w = mi.walls
  before = _parts(w)
  cams.fix_at_unplug(_seen_for(cams, -0.2, 0.0, turn_deg), [])
  after = _parts(w)
  assert np.array_equal(after[0], before[0]) and np.array_equal(after[1], before[1])
  assert after[2] is before[2] is True
  assert w.x[1] == 0.0 and w.P[1, 1] == pytest.approx(W.FIX_SD_RAD ** 2)
  assert w.known_t == pytest.approx(float(mi.data.time))


@pytest.mark.parametrize("dx, turn_deg, word", [(-0.30, 0.0, "kept"), (-0.1, 20.0, "kept"),
                                                (-0.40, 0.0, "far"), (-0.1, 30.0, "far")])
def test_a_look_after_the_step_back_further_than_a_creep_goes_changes_nothing(
    cams, monkeypatch, dx, turn_deg, word):
  # ...past what a creep explains (`UNPLUG_FIX_MAX_*`: 0.35 m, 25 deg,
  # measured) the look is wrong, not the belief: nothing moves, the hand goes
  # by the look as before #837's fix, and the trace says so; within, the fix
  # is taken. One fix each side of each bound
  assert abs(dx) < UNPLUG_FIX_MAX_M or word == "far"
  assert math.radians(turn_deg) < UNPLUG_FIX_MAX_RAD or word == "far"
  mi, tag = _mapped(cams, monkeypatch, None)
  w = mi.walls
  seen = _seen_for(cams, dx, 0.0, turn_deg)
  pose, maps = cams.pose, (mi.grid.grid.copy(), mi.low.copy(), mi.wall_walk.copy())
  heading, events, trace = w.kept_state(), len(mi.belief_events), []
  got = cams.fix_at_unplug(seen, trace)
  assert trace == [{"fix": word}], trace
  if word == "kept":
    assert got is cams._station and cams.pose[0] == pytest.approx(dx, abs=1e-9)
    return
  assert got is seen
  assert cams.pose == pose and len(mi.belief_events) == events
  for a, was in zip((mi.grid.grid, mi.low, mi.wall_walk), maps):
    assert np.array_equal(a, was)
  assert w.kept_state() == heading and mi.places.get(tag) is not None


def test_the_docks_own_fix_is_unchanged_by_the_unplugs(cams, monkeypatch):
  # ...the same 9 deg look given to the dock's fix weighs it against the
  # axes (`WallHeading.fixed`, on a copy here) and drops the map past
  # KEEP_FIX_MAX_RAD, as before #837's unplug fix
  mi, tag = _mapped(cams, monkeypatch, None)
  seen = _seen_for(cams, -0.2, 0.0, 9.0)
  yaw = cams.pose[2]
  copy = W.WallHeading()
  copy.restore_kept(mi.walls.kept_state())
  axes = copy.fixed(float(mi.data.time), yaw, yaw + math.radians(9.0), W.FIX_SD_RAD)
  rec = cams._fix_at(seen, dock=True)
  assert rec["dropped"] and rec["wallAxes"] == ("kept" if axes else "forgotten"), rec
  assert mi.walls.kept_state() == copy.kept_state()
  assert mi.places.get(tag) is None


def test_a_look_after_the_step_back_that_agrees_or_under_the_lidar_moves_nothing(cams, monkeypatch):
  # ...a look within FIX_TOL_* moves no belief and aims the hand by itself
  # (5 cm off is 5 cm against the body); under the LIDAR its matcher followed
  # the creep, and nothing is fixed nor said
  from pluggybot.humanoid.body import FIX_TOL_M
  for sensors, off, said in (("cameras", 0.5 * FIX_TOL_M, [{"fix": "none"}]), ("lidar", 0.2, [])):
    mi, _ = _mapped(cams, monkeypatch, None)
    monkeypatch.setattr(mi, "sensors", sensors)
    events = len(mi.belief_events)
    prior = cams._station
    seen = RackPose(prior.x + off, prior.y, prior.yaw)
    was, trace = cams.pose, []
    assert cams.fix_at_unplug(seen, trace) is seen and trace == said, (sensors, trace)
    assert cams.pose == was and len(mi.belief_events) == events, sensors


def test_only_the_dock_keeps_the_map():
  # The lost search walks on at once from a belief that was lost: its fix
  # drops the map (and History says so). The code is read, as the anchor's
  # window is (test_scan_match): `dock=True` in `anchor_at_dock` alone, and
  # `unplug=True` in the unplug's look after its step back (`fix_at_unplug`,
  # #837), whose keep rule is its own.
  src = pathlib.Path(__file__).resolve().parents[1] / "src/pluggybot/humanoid/body.py"
  tree = ast.parse(src.read_text())
  calls = []
  for fn in ast.walk(tree):
    if isinstance(fn, ast.FunctionDef):
      for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_fix_at"):
          said = tuple(any(k.arg == arg and isinstance(k.value, ast.Constant) and k.value.value
                           for k in node.keywords) for arg in ("dock", "unplug"))
          calls.append((fn.name, *said))
  assert sorted(calls) == [("_near_station_routine", False, False),
                           ("anchor_at_dock", True, False), ("fix_at_unplug", False, True)], calls


@pytest.mark.parametrize("how, off, moves", [("doubt", 0.07, True), ("floor", 0.07, False),
                                             ("doubt", 0.04, False)])
def test_under_doubt_the_docks_look_moves_the_belief_from_its_own_tolerance(
        cams, monkeypatch, how, off, moves):
  # BR4 (#837 lane B): under `doubt` the forgotten walls stay priced, so the
  # dock's look moves the belief past DOUBT_FIX_TOL_M (lapsB: two doors shut
  # after looks 10 cm off that moved nothing); under floor FIX_TOL_M holds
  from pluggybot.humanoid.body import DOUBT_FIX_TOL_M, FIX_TOL_M
  assert off < FIX_TOL_M and (off > DOUBT_FIX_TOL_M) == moves or how == "floor", "the premise"
  mi, _ = _mapped(cams, monkeypatch, how)
  was = cams.pose
  rec = _fix(cams, off)
  if not moves:
    assert rec is None and cams.pose == was, (how, off, rec)
    return
  assert rec is not None and rec["moved"] and not rec["dropped"], rec
  assert cams.pose[0] == pytest.approx(was[0] - off, abs=1e-6), "the belief moves"
  assert mi.forgotten.any(), "...and the walls it forgot are marked"


def test_under_doubt_the_unplugs_look_and_the_lost_searchs_fix_keep_fix_tol(cams, monkeypatch):
  # ...the dock's alone: the unplug's look measures the creep, and the lost
  # search's fix walks on at once (its fix drops the map)
  from pluggybot.humanoid.body import DOUBT_FIX_TOL_M, FIX_TOL_M
  off = 0.5 * (DOUBT_FIX_TOL_M + FIX_TOL_M)
  mi, _ = _mapped(cams, monkeypatch, "doubt")
  was = cams.pose
  assert _fix(cams, off, dock=False) is None and cams.pose == was, "the lost search's"
  prior = cams._station
  seen, trace = RackPose(prior.x + off, prior.y, prior.yaw), []
  assert cams.fix_at_unplug(seen, trace) is seen and trace == [{"fix": "none"}], trace
  assert cams.pose == was and not mi.forgotten.any(), "the unplug's"


@pytest.mark.parametrize("why", ["the axes not yet taught", "the axes disagree"])
def test_under_doubt_the_docks_look_moves_nothing_from_its_own_tolerance_where_its_fix_drops_the_map(
        cams, monkeypatch, why):
  # BR5 (#837 lane B): under `doubt` the dock's look moves the belief from
  # DOUBT_FIX_TOL_M only where its fix keeps the map -- the axes taught and
  # the station's heading agreeing with them -- and elsewhere from FIX_TOL_M,
  # as before BR4: BR4 dropped the map at a look 7 cm off that kept it whole
  from pluggybot.humanoid.body import DOUBT_FIX_TOL_M, FIX_TOL_M, FIX_TOL_RAD
  mi, tag = _mapped(cams, monkeypatch, "doubt")
  w, off, prior = mi.walls, 0.07, cams._station
  if why == "the axes not yet taught":
    w.taught = False
  else:
    w.x[1] = math.radians(3.5)               # ...the walls held the belief's heading 3.5 deg off
  *_, tyaw, moved, turned = _fixed_to(prior, cams.pose, SimpleNamespace(
      x=prior.x + off, y=prior.y, yaw=prior.yaw))
  assert DOUBT_FIX_TOL_M < moved < FIX_TOL_M and turned < FIX_TOL_RAD, "the premise"
  assert not w.taught or not copy.deepcopy(w).fixed(float(mi.data.time), cams.pose[2], tyaw), \
      "the premise: the fix would forget the axes"
  was, held = cams.pose, w.kept_state()
  maps = mi.grid.grid.copy(), mi.low.copy(), mi.wall_walk.copy()
  assert _fix(cams, off) is None, why
  assert cams.pose == was and w.kept_state() == held, "nothing moved, the axes not weighed"
  for a, b in zip((mi.grid.grid, mi.low, mi.wall_walk), maps):
    assert np.array_equal(a, b), why
  assert mi.places.get(tag) is not None and not mi.forgotten.any(), why
