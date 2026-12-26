"""#633's spike (A58, loop-1225): the height map beside the D435's map, off
unless asked (`HumanoidMission.height_rule`, `$PLUGGY_HEIGHT_STORE`). Its one
rule today's grid lacks -- a floor point in a cell votes down what was laid
standing there (`HeightStore.fold`) -- and the rules it keeps, each pinned by a
direct call on a bare grid; the wiring by one body holding still."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import FLOOR_Z, LOW_MAX_Z, LOW_MIN_Z
from pluggybot.mapping.height_store import FLOOR_VOTE, HeightStore
from pluggybot.mapping.occupancy_grid import OccupancyGrid
from pluggybot.perception.depth import DepthFrame

BAND = (LOW_MIN_Z, LOW_MAX_Z)
AT = (1.025, 0.025)                     # the middle of one 5 cm cell


def _grid():
  return OccupancyGrid(-1.0, -1.0, 3.0, 3.0, 0.05)


def _cell(g, x, y):
  cx, cy = g.world_to_cell(x, y)
  return cy, cx


def _pts(x, y, zs, k=6):
  """`k` points at each height in `zs` inside the 5 cm cell round (x, y), in a frame posed at the origin."""
  d = np.linspace(-0.015, 0.015, k)
  return np.array([(x + a, y + b, z) for z in zs for a in d for b in d[:1]])


def _laid(g, store, bottom):
  """A wall at `AT` in the grid, its lowest point seen at `bottom` (a frame's band point)."""
  g.grid[_cell(g, *AT)] = 4.0
  store.fold(_pts(*AT, [bottom]), (0.0, 0.0, 0.0), BAND, FLOOR_Z)


def test_a_floor_point_votes_down_what_was_laid_standing_never_an_overhang_or_a_cell_never_seen():
  """THE RULE: the floor seen in a cell whose lowest point seen stands on the
  floor takes `FLOOR_VOTE` from it; a table top's cell (its lowest point
  0.7 m up) keeps its evidence, and so does a cell the band never saw."""
  for bottom, voted in ((0.10, True), (0.70, False), (None, False)):
    g = _grid()
    store = HeightStore(g)
    if bottom is None:
      g.grid[_cell(g, *AT)] = 4.0
    else:
      _laid(g, store, bottom)
    store.fold(_pts(*AT, [0.0]), (0.0, 0.0, 0.0), BAND, FLOOR_Z)
    assert g.grid[_cell(g, *AT)] == (4.0 - FLOOR_VOTE if voted else 4.0), bottom
    assert store.votes == int(voted) and math.isfinite(store.ground[_cell(g, *AT)])


def test_a_cell_the_frame_hits_in_the_band_keeps_its_evidence():
  """#559's thin pole: a 4 cm pole fills part of its cell and the floor round
  it the rest -- a frame that hits it in the band votes nothing down there,
  however many of its points land on the floor beside it."""
  g = _grid()
  store = HeightStore(g)
  _laid(g, store, 0.10)
  store.fold(np.concatenate([_pts(*AT, [0.0, 0.0, 0.0]), _pts(*AT, [0.5], k=2)]),
             (0.0, 0.0, 0.0), BAND, FLOOR_Z)
  assert g.grid[_cell(g, *AT)] == 4.0


def test_r2old_votes_only_a_wall_last_hit_fresh_m_of_walk_back():
  """`only_old` (the rule "r2old"): a wall a frame hit within `fresh_m` of
  walk is law to the floor too, as to the doubting plan; one older is voted."""
  for stamp, voted in ((9.5, False), (7.0, True)):
    g = _grid()
    store = HeightStore(g)
    _laid(g, store, 0.10)
    walk = np.full_like(g.grid, -np.inf, dtype=np.float32)
    walk[_cell(g, *AT)] = stamp
    store.fold(_pts(*AT, [0.0]), (0.0, 0.0, 0.0), BAND, FLOOR_Z, walk, 10.0, 2.0, only_old=True)
    assert g.grid[_cell(g, *AT)] == (4.0 - FLOOR_VOTE if voted else 4.0), stamp


def _body(**kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="switch", **kw)


def test_the_store_is_off_unless_asked_and_only_under_the_cameras(monkeypatch):
  """Default off: a body built with nothing asked has none. Asked for a rule
  it has not, or beside the LIDAR, the body refuses to be built."""
  monkeypatch.delenv("PLUGGY_HEIGHT_STORE", raising=False)
  assert _body(sensors="cameras").mission.height is None
  monkeypatch.setenv("PLUGGY_HEIGHT_STORE", "r3")
  with pytest.raises(ValueError, match="'r2' or 'r2old'"):
    _body(sensors="cameras")
  monkeypatch.setenv("PLUGGY_HEIGHT_STORE", "r2old")
  with pytest.raises(ValueError, match="cameras only"):
    _body(sensors="lidar")


@pytest.fixture(scope="module")
def stored():
  with pytest.MonkeyPatch.context() as mp:
    mp.setenv("PLUGGY_HEIGHT_STORE", "r2old")
    return _body(sensors="cameras")


def test_a_frame_folds_into_the_store_and_another_robot_never_does(stored, monkeypatch):
  """`_layer_step` folds each level frame into the store after the map: the
  floor it saw has a height, and another robot's pixels (their own channel)
  leave nothing standing where it stood."""
  m = stored.mission
  assert m.height_rule == "r2old" and m.height is not None
  x, y, th = m.pose
  c, s = math.cos(th), math.sin(th)
  floor = np.array([(r, 0.0, 0.0) for r in np.arange(0.6, 1.2, 0.02)])
  robot = np.array([(1.5, 0.0, z) for z in np.arange(0.1, 1.4, 0.1)])
  frame = DepthFrame(z=np.zeros((1, 1)), points=floor, self_fraction=0.0,
                     peers=robot, peer_geoms=np.zeros(len(robot), dtype=np.int32))
  monkeypatch.setattr(m, "latest_depth", lambda: frame)
  monkeypatch.setattr(m, "_place_step", lambda: None)
  m._frame_t, m._frame_used_t, m._frame_level = 1.0, 0.0, True
  m._layer_step()
  assert m._frame_used_t == 1.0
  at = lambda r: _cell(m.grid, x + r * c, y + r * s)          # noqa: E731
  assert math.isfinite(m.height.ground[at(0.9)])
  assert not np.isfinite(m.height.bottom[at(1.5)])


def test_the_store_rides_the_save_and_goes_with_the_map(stored):
  """A save carries the store's arrays and its restore puts them back; the
  map forgotten (a stand-up, a fix that drops it, a true death) forgets it."""
  m = stored.mission
  m.height.bottom[3, 4], m.height.ground[3, 4] = 0.25, 0.01
  state, arrays = m.kept_state()
  arrays = {k: np.array(v) for k, v in arrays.items()}             # ...as a save writes them
  assert "heightGround" in arrays and "heightBottom" in arrays
  m.height.forget()
  m.restore_kept(state, arrays)
  assert m.height.bottom[3, 4] == np.float16(0.25) and m.height.ground[3, 4] == np.float16(0.01)
  m.forget_map()
  assert np.isinf(m.height.bottom).all() and np.isnan(m.height.ground).all()
