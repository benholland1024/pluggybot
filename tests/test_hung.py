"""With no LIDAR a robot that hung by an arm asks where it is (#837, lane C;
`HumanoidMission._hangs`, `_open_hung`): its hand held by what it caught, its
trunk pulled over, its legs stepped on for 76 s and were counted 2.3 m, and it
believed itself 1.5 m off its place for good. One camera body on a bare floor,
its map, its frames and its odometry's ticks made up. docs/SimNotes.md, "Hung by
an arm", has the story."""
import json
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.mission import STILL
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
                      ("_walk_from", pose), ("_walk_pose", pose), ("hung_by", np.zeros(2)), ("hung_s", 0.0),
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
def test_what_its_legs_count_as_it_hangs_is_summed_and_no_other_walk_is(cams, mi, monkeypatch, legs, phase, over,
                                                                        counts):
  _stands(mi, monkeypatch, legs, phase, over)
  _ticks(mi, monkeypatch, 3, dx=0.01, dy=-0.02)
  _ticks(mi, monkeypatch, 1, dx=-0.01)
  assert mi.hung_by == pytest.approx((0.02, -0.06) if counts else (0.0, 0.0), abs=1e-9)
  # ...and how long, for its row (`Body.hung_s`): four ticks of `ODO_S`, or not one
  assert cams.hung_s == (pytest.approx(4 * mi.ODO_S) if counts else 0.0)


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


# ---- its belief stays, and its walk ends --------------------------------------


def test_its_belief_takes_none_of_what_its_legs_count_as_it_hangs(mi, monkeypatch):
  """The body hangs where it was: the belief stays there to the digit, what its
  legs alone walked goes on being told (a step measures its own walk by that),
  and what it saw from there is forgotten by no jump. Upright, it walks on."""
  _stands(mi, monkeypatch)
  monkeypatch.setattr(mi.knee, "seen", mi.odo.corrected.copy())
  track = SimpleNamespace(corrected_then=tuple(float(v) for v in mi.odo.corrected))
  monkeypatch.setitem(mi.peer_tracks, "r2_", track)
  at, corrected = mi.pose, mi.odo.corrected.copy()
  _ticks(mi, monkeypatch, 40, dx=0.01, dy=-0.005)
  assert mi.pose == at and mi.hung_by == pytest.approx((0.4, -0.2), abs=1e-9)
  assert mi.odo.corrected - corrected == pytest.approx((-0.4, 0.2, 0.0), abs=1e-9)
  for seen in (mi.knee.seen, np.array(track.corrected_then)):
    assert mi.odo.corrected - seen == pytest.approx(0.0, abs=1e-9)
  _stands(mi, monkeypatch, over=False)
  _ticks(mi, monkeypatch, 3, dx=0.01)
  assert mi.pose[0] - at[0] == pytest.approx(0.03, abs=1e-9)


@pytest.fixture
def walks(mi, monkeypatch):
  """Its walks with no physics under them, over floor its map holds: every step
  0.1 s, its legs counting what they are asked; a way home, `home(side)`, ends
  held again while `caught`, its trunk over by `over`. What it did, `did`."""
  me = SimpleNamespace(mi=mi, did=[], caught=True, over=True)
  x, y, th = mi.pose
  g = mi.grid
  (x0, y0), (x1, y1) = g.world_to_cell(x - 6.0, y - 6.0), g.world_to_cell(x + 6.0, y + 6.0)
  g.grid[y0:y1, x0:x1] = -5.0
  _stands(mi, monkeypatch)
  monkeypatch.setattr(mi, "maps", lambda: not (me.over and mi.reach.held("left")))
  asked = [STILL]

  def counted(*_):
    v, _, w = asked[0] if mi.legs == "walk" else (0.0, 0.0, 0.0)
    h = mi.pose[2]
    mi.odo.x, mi.odo.y = mi.odo.x + 0.1 * v * math.cos(h), mi.odo.y + 0.1 * v * math.sin(h)
    mi.odo.offset += 0.1 * w

  def booked(command):
    asked[0], mi._steps = command, 0
    mi.data.time += 0.1
    mi._after_physics()
    return
    yield

  def home(side, **_):
    me.did.append("home")
    mi.reach.phase[side] = "held" if me.caught else "rest"

  def recorded(name):
    real = getattr(mi, name)

    def run(*args, **kw):
      me.did.append(name)
      return (yield from real(*args, **kw))
    monkeypatch.setattr(mi, name, run)
  t0 = float(mi.data.time)
  for name, value in (("_steps", 0), ("_booked_routine", booked)):
    monkeypatch.setattr(mi, name, value)
  monkeypatch.setattr(mi.odo, "step", counted)
  monkeypatch.setattr(mi.reach, "retreat", home)
  for name in ("to_stand_routine", "to_walk_routine"):
    recorded(name)
  yield me
  mi.data.time = t0


def _run(routine):
  """A routine with nothing under it to step, to its end."""
  while True:
    try:
      next(routine)
    except StopIteration as e:
      return e.value


@pytest.mark.parametrize("over, why", [(True, "stalled"), (False, "")], ids=["hanging", "held lightly"])
def test_a_walk_it_hangs_in_ends_stalled(walks, over, why):
  """Its legs were counted 3 m on, and it said it had arrived."""
  mi, walks.over = walks.mi, over
  x, y, _ = mi.pose
  _run(mi.drive_to_routine(x + 3.0, y))
  assert mi.last_drive["why"] == why
  assert (math.dist(mi.pose[:2], (x, y)) == 0.0) == over
  assert not over or mi.last_drive["seconds"] < 12.0
