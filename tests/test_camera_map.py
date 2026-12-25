"""With no LIDAR the D435 maps (#837, lane B): each level frame is a scan
from its eye into the grid's own update (`HumanoidMission._fold_map`,
`MAP_BIN_RAD`'s rule). Each rule pinned as cheaply as it fails for the right
reason: made-up frames folded by a direct call, one body on a bare floor
holding still where the claim is about what a real frame reaches.
docs/SimNotes.md, "The switch", has the table."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH
from pluggybot.perception.depth import DepthFrame


def _body(scenery: str = "", **kw):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="switch", sensors="cameras", **kw)


@pytest.fixture(scope="module")
def cams():
  return _body()


@pytest.fixture
def mi(cams):
  """Its mission on a blank map and layer, put back after."""
  m = cams.mission
  saved = m.grid.grid.copy(), m.low.copy()
  m.grid.grid[...] = 0.0
  m.low[...] = 0.0
  yield m
  m.grid.grid[...], m.low[...] = saved


def _fan(lo: float, hi: float, z: float = 0.0, deg: float = 10.0, step: float = 0.02,
         eye=(0.082, 0.0)) -> np.ndarray:
  """Points in its level frame on rays from its eye, `deg` either side of
  ahead, from `lo` to `hi` m out, at height `z`."""
  a = np.radians(np.arange(-deg, deg + 1e-9, 0.25))
  r = np.arange(lo, hi + 1e-9, step)
  A, R = np.meshgrid(a, r)
  return np.stack([eye[0] + R.ravel() * np.cos(A.ravel()), eye[1] + R.ravel() * np.sin(A.ravel()),
                   np.full(A.size, z)], axis=1)


def _cell(m, ahead: float, left: float = 0.0) -> tuple[int, int]:
  x, y, th = m.pose
  cx, cy = m.grid.world_to_cell(x + ahead * math.cos(th) - left * math.sin(th),
                                y + ahead * math.sin(th) + left * math.cos(th))
  return cy, cx


def _wall(lo: float, deg: float = 10.0) -> np.ndarray:
  return np.concatenate([_fan(lo, lo, z) for z in np.arange(0.1, 1.0, 0.1)] +
                        [_fan(lo, lo + 0.1, z, deg) for z in (0.2,)])


def test_a_wall_seen_stays_until_a_ray_passes_through_it(mi):
  """A wall the D435 saw is the map's, and stays: a frame that reads nothing
  there says nothing; one that sees floor past where it stood clears it, a
  pass at a time, as the LIDAR's grid would."""
  m = mi
  seen = np.concatenate([_fan(0.6, 1.4), _wall(1.5)])
  for _ in range(3):
    m._fold_map(seen)
  wall, floor = _cell(m, 0.082 + 1.505), _cell(m, 1.0)
  assert m.grid.grid[wall] > OCC_THRESH and m.grid.grid[floor] < FREE_THRESH
  held = float(m.grid.grid[wall])
  for _ in range(5):
    m._fold_map(np.zeros((0, 3)))
    m._fold_map(_fan(0.6, 1.0))
  assert m.grid.grid[wall] == held
  for k in range(20):
    m._fold_map(_fan(0.6, 2.2))
    if m.grid.grid[wall] < 0.0:
      break
  assert m.grid.grid[wall] < 0.0 and k >= 1


def test_nearer_than_a_bearings_first_return_rays_free_only_what_holds_no_wall(mi):
  """THE BLIND STRIP: nearer than where its lowest ray meets the floor, the
  rays pass over what is lower -- a cell there is freed by them, never
  measured, and a wall the map holds there is never cleared by them."""
  m = mi
  wall, empty = _cell(m, 0.30), _cell(m, 0.40)
  m.grid.grid[wall] = 4.0
  m._fold_map(_fan(0.6, 1.4))
  assert m.grid.grid[wall] == 4.0
  assert m.grid.grid[empty] < 0.0


def test_another_robot_is_no_wall_and_clears_none_behind_it(cams, mi, monkeypatch):
  """Another robot's points come on their own channel and never into the
  map (the sim's word until a camera can tell a robot): a frame with one
  1.2 m ahead lays no wall where it stands and clears none behind it."""
  m = mi
  behind = _cell(m, 0.082 + 1.6)
  m.grid.grid[behind] = 4.0
  robot = np.concatenate([_fan(1.2, 1.3, z, 4.0) for z in np.arange(0.1, 1.45, 0.1)])
  frame = DepthFrame(z=np.zeros((1, 1)), points=_fan(0.6, 1.15), self_fraction=0.0,
                     peers=robot, peer_geoms=np.zeros(len(robot), dtype=np.int32))
  monkeypatch.setattr(m, "latest_depth", lambda: frame)
  monkeypatch.setattr(m, "_place_step", lambda: None)
  m._frame_t, m._frame_used_t, m._frame_level = 1.0, 0.0, True
  m._layer_step()
  assert m._frame_used_t == 1.0
  stood = [_cell(m, 0.082 + r) for r in (1.2, 1.25, 1.3)]
  assert all(m.grid.grid[c] <= 0.0 for c in stood)
  assert m.grid.grid[behind] == 4.0


def test_a_level_frame_maps_the_floor_out_to_the_parts_range_and_the_explore_starts():
  """One body on a bare floor holding still: its frames free the floor out
  to the part's range ahead (`MAX_Z` along its axis: about 2.9 m ahead of
  the pelvis), none of it a wall, the cells round its feet freed by the rays
  passing over them -- so the explore finds where it stands on its own map
  and plans out (`no-reachable` with the floor freed only where a point
  landed: its nearest free cell 0.52 m off, past the halo escape's 0.50)."""
  b = _body()
  m = b.mission
  b.run(b.hold_routine(0.6))
  g = m.grid.grid
  assert not (g > OCC_THRESH).any()
  assert g[_cell(m, 2.7)] < FREE_THRESH and g[_cell(m, 0.3)] < FREE_THRESH
  assert g[_cell(m, 3.2)] == 0.0
  path, status = b.plan_frontier(set())
  assert status == "ok" and path
