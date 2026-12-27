"""With no LIDAR a station's dock fix keeps the map's floor alone (#837
lane C; `HumanoidMission.fix_keeps`, `keep_map`, `HumanoidBody._fix_at`): a
robot that sees 3 m cannot lay a dropped map again as it walks. Or, told
so, it keeps the map as it lies, or drops it. `floor` is the default: it
passed the judges, and lies lost the walk home.
Each rule pinned by a direct call, the fix's branch on one body on a bare
floor with walls painted into its map. docs/SimNotes.md, "A station's fix
keeps the camera robot's map", has the story."""

import ast
import math
import pathlib
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot.body import RackPose, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.body import KEEP_FIX_MAX_M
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
  for how in ("lies", "floor", None):
    # ...None, the default: the LIDAR's stack drops, whatever the switch
    mi, _ = _mapped(cams, monkeypatch, how)
    monkeypatch.setattr(mi, "sensors", "lidar")
    assert _fix(cams, 0.2)["dropped"], how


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


@pytest.mark.parametrize("turn_deg, word", [(0.0, "kept"), (9.0, "dropped")])
def test_the_look_after_the_unplugs_step_back_puts_the_belief_right_as_the_dock_does(
    cams, monkeypatch, turn_deg, word):
  # #837 (log entry 269; `HumanoidBody.fix_at_unplug`): plugged in, the creep
  # moves the body 0.13 m and turns it 9 deg while its legs count nothing.
  # With no LIDAR the look after the unplug's step back puts the belief right
  # by the station through the dock's own fix -- the floor kept by its rule,
  # dropped past its 2 deg -- and the hand is given the station where the
  # fix put it: against the body, where the look saw it
  mi, tag = _mapped(cams, monkeypatch, None)
  prior = cams._station
  seen = RackPose(prior.x + 0.2, prior.y, prior.yaw + math.radians(turn_deg))
  was, trace = _aim(cams, seen), []
  got = cams.fix_at_unplug(seen, trace)
  assert trace == [{"fix": word}], trace
  assert got is prior and math.dist(cams.pose[:2], (0.0, 0.0)) > 0.1, (got, cams.pose)
  assert _aim(cams, got) == pytest.approx(was, abs=1e-9), "the hand's aim against the body"
  assert (mi.places.get(tag) is None) == (word == "dropped")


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
  # window is (test_scan_match): `dock=True` in `anchor_at_dock` and the
  # unplug's look after its step back (`fix_at_unplug`, #837) alone.
  src = pathlib.Path(__file__).resolve().parents[1] / "src/pluggybot/humanoid/body.py"
  tree = ast.parse(src.read_text())
  calls = []
  for fn in ast.walk(tree):
    if isinstance(fn, ast.FunctionDef):
      for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_fix_at"):
          dock = any(k.arg == "dock" and isinstance(k.value, ast.Constant) and k.value.value
                     for k in node.keywords)
          calls.append((fn.name, dock))
  assert sorted(calls) == [("_near_station_routine", False), ("anchor_at_dock", True),
                           ("fix_at_unplug", True)], calls
