"""With no LIDAR a robot that hung by an arm asks where it is (#837, lane C;
`HumanoidMission._hangs`, `_open_hung`): its hand held by what it caught, its
trunk pulled over, its legs stepped on for 76 s and were counted 2.3 m, and it
believed itself 1.5 m off its place for good. One camera body on a bare floor,
its map, its frames and its odometry's ticks made up. docs/SimNotes.md, "Hung by
an arm", has the story."""
import json
import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.mapping import placing
from pluggybot.perception.depth import DepthFrame
from test_placing import _corner_round, _frame_of


@pytest.fixture(scope="module")
def cams():
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="hung", sensors="cameras")


@pytest.fixture
def mi(cams, monkeypatch):
  """Its mission on a blank map, no window open and nothing counted as it hung,
  put back after."""
  m = cams.mission
  grid, low, pose, log = m.grid.grid.copy(), m.low.copy(), m.pose, list(m.placing_log)
  m.grid.grid[...] = 0.0
  for name, value in (("placing", None), ("_placing_low", None), ("_fallen_at", None), ("walked_m", 5.0),
                      ("_walk_from", pose), ("_walk_pose", pose), ("hung_by", np.zeros(2)),
                      ("wall_walk", m.wall_walk.copy())):
    monkeypatch.setattr(m, name, value)
  m.placing_log.clear()
  yield m
  m.grid.grid[...], m.low[...], m.placing_log[:] = grid, low, log
  m._set_pose(*pose)


def _stands(mi, monkeypatch, legs="walk", phase="held", over=True):
  """Its legs, its left arm's phase, and its trunk pulled over or upright."""
  monkeypatch.setattr(mi, "legs", legs)
  monkeypatch.setitem(mi.reach.phase, "left", phase)
  monkeypatch.setattr(mi, "maps", lambda: not over)


def _ticks(mi, monkeypatch, n, dx=0.01, dy=0.0):
  """`n` of its odometry's ticks, its legs counting (dx, dy) in each."""
  def counted(*_):
    mi.odo.x, mi.odo.y = mi.odo.x + dx, mi.odo.y + dy
  monkeypatch.setattr(mi.odo, "step", counted)
  for _ in range(n):
    monkeypatch.setattr(mi, "_steps", 0)
    mi._after_physics()


def _sees(mi, monkeypatch, walls, truth):
  """Its layer step, off a level frame of `walls` taken from `truth`."""
  frame = DepthFrame(z=np.zeros((1, 1)), points=_frame_of(walls, truth), self_fraction=0.0,
                     peers=np.zeros((0, 3)), peer_geoms=np.zeros(0, dtype=np.int32))
  for name, value in (("latest_depth", lambda: frame), ("_place_step", lambda: None), ("_walls_turn", lambda pts: None),
                      ("_frame_t", float(mi.data.time)), ("_frame_used_t", -1.0), ("_frame_level", True)):
    monkeypatch.setattr(mi, name, value)
  mi._layer_step()


@pytest.mark.parametrize("legs, phase, over, counts", [
  ("walk", "held", True, True),
  ("walk", "held", False, False),        # ...held lightly, upright: that walk is any other's
  ("walk", "rest", True, False),
  ("walk", "carried", True, False),
  ("stand", "held", True, False)], ids=["hangs", "upright", "arms home", "carries", "stands"])
def test_what_its_legs_count_as_it_hangs_is_summed_and_no_other_walk_is(mi, monkeypatch, legs, phase, over, counts):
  _stands(mi, monkeypatch, legs, phase, over)
  _ticks(mi, monkeypatch, 3, dx=0.01, dy=-0.02)
  _ticks(mi, monkeypatch, 1, dx=-0.01)
  assert mi.hung_by == pytest.approx((0.02, -0.06) if counts else (0.0, 0.0), abs=1e-9)


def test_with_a_lidar_it_is_never_said_to_hang(mi, monkeypatch):
  """Its scans, matched wide once it is upright, put it right."""
  _stands(mi, monkeypatch)
  assert mi._hangs()
  monkeypatch.setattr(mi, "sensors", "lidar")
  assert not mi._hangs()


def test_upright_again_its_place_is_searched_before_a_picture_is_laid(mi, monkeypatch):
  """The belief 1.2 m off where its legs walked it as it hung, a window open from
  before, of pictures from before: at the first level picture that one goes, and
  a wide one opened round the belief places it there and then. ⚠ Nothing is laid
  at the belief it hung with, and what was counted is no metre of the search."""
  x, y, th = mi.pose
  walls, truth = _corner_round(mi), (x + 1.0, y - 0.6, th)
  mi.placing = placing.Window(mi.grid, (x, y), placing.TYPICAL_HALF_M, mi.walked_m)
  mi.placing.add(np.full((900, 2), 1.0))
  mi._placing_low = mi.low.copy()
  mi._walk_from = mi._walk_pose = (x + 1.1, y, th)     # ...as its last frame before the hang was folded
  mi.hung_by[:] = (0.24, -0.19)
  mapped = mi.grid.grid.copy()
  _sees(mi, monkeypatch, walls, truth)
  close, opened, fit = mi.placing_log
  assert (close["kind"], close["why"]) == ("close", "hung")
  assert (opened["kind"], opened["hungM"]) == ("open", pytest.approx(0.306, abs=1e-3))
  assert fit["halfM"] == placing.WIDE_HALF_M and len(mi.placing.fixed) == 2
  assert math.dist(mi.pose[:2], truth[:2]) <= 0.051 and np.array_equal(mi.grid.grid, mapped)
  assert not mi.hung_by.any()
  assert mi.walked_m - mi.placing.walked0 == pytest.approx(0.0, abs=0.02)


def test_held_for_a_moment_it_asks_nothing(mi, monkeypatch):
  """12 s of it counted 0.24 m, its belief 0.18 m off: its map goes on."""
  x, y, th = mi.pose
  mi.hung_by[:] = (0.29, 0.0)
  _sees(mi, monkeypatch, _corner_round(mi), (x, y, th))
  assert mi.placing is None and not mi.placing_log and mi.hung_by[0] == 0.29


def test_fallen_from_where_it_hung_it_is_searched_wide(mi):
  """A typical get-up's window is narrow round where it puts the belief: not
  where the belief was off by what it had hung."""
  _corner_round(mi)
  for hung, half in ((0.29, placing.TYPICAL_HALF_M), (0.31, placing.WIDE_HALF_M)):
    mi.hung_by[:] = (0.0, hung)
    mi._fallen_at = (float(mi.data.time) - 2.2, mi.pose[2] + math.radians(100.0), -150.0)
    mi._open_placing()
    assert mi.placing_log[-1]["typical"] and mi.placing.half_m == half and not mi.hung_by.any()


@pytest.mark.parametrize("why, kept", [("placed", False), ("station", False), ("forgotten", False), ("warped", False),
                                       ("bound", True)])
def test_a_place_put_right_ends_what_it_hung_and_a_bound_does_not(mi, why, kept):
  """⚠ A station's look, a map forgotten and a warp with no window open too."""
  mi.placing = placing.Window(mi.grid, mi.pose[:2], placing.WIDE_HALF_M, mi.walked_m) if why in ("placed", "bound") else None
  mi.hung_by[:] = (0.2, 0.0)
  mi._close_placing(why)
  assert mi.placing is None and mi.hung_by[0] == (0.2 if kept else 0.0)


def test_what_it_hung_rides_a_restart(mi):
  mi.hung_by[:] = (0.21, -0.05)
  state, arrays = mi.kept_state()
  state = json.loads(json.dumps(state))
  mi.hung_by[:] = 0.0
  mi.restore_kept(state, arrays)
  assert mi.hung_by == pytest.approx((0.21, -0.05), abs=1e-12)
  del state["hungBy"]                    # ...and a save from before it was counted has none
  mi.restore_kept(state, arrays)
  assert not mi.hung_by.any()
