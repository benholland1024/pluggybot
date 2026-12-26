"""The pair instrument's own rules (`scripts/pair_scenes.py`, #837's lane B):
a drift lays ALL of a robot's map off the world, a read is told by how its
observer's stack placed the other robot, and a camera that finds the other
robot itself records no label."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pair_scenes as ps  # noqa: E402
from test_sensors import _body  # noqa: E402,I001 -- tests/ is on sys.path


@pytest.mark.parametrize("sensors", ["lidar", "cameras"])
def test_a_drift_moves_everything_the_robot_holds_in_the_worlds_frame(sensors):
  """Every grid moves with the belief, and the rest is forgotten: left
  where it was, the D435's layer held the walls twice, 0.64 m apart, and
  the matcher's old field pulled the belief back."""
  b = _body(sensors=sensors)
  m = b.mission
  g = m.grid
  rows, cols = g.grid.shape
  ix, iy = cols // 2, rows // 2
  g.grid[iy, ix], m.low[iy, ix], m.wall_walk[iy, ix] = 5.0, 3.0, 7.0
  m.knee.pts, m.knee.t = np.ones((3, 2)), np.zeros(3)
  m.swing.pts, m.swing.t = np.ones((2, 3)), np.zeros(2)
  m._walls_t, m._walls_mask = 1.0, np.ones_like(g.grid, dtype=bool)
  m.over_returns, m.look_peers = (0.0, np.zeros(1), np.ones(1), (0.0, 0.0, 0.0)), (0.0, np.zeros(1), np.ones(1))
  if m.matcher is not None:
    m.matcher.field, m.matcher.at = np.zeros((4, 4)), (0.0, 0.0)
  ps.drift(NS(body=b), 0.45, 0.45)
  c = round(0.45 / g.resolution)
  for a, was, empty in ((g.grid, 5.0, 0.0), (m.low, 3.0, 0.0), (m.wall_walk, 7.0, -np.inf)):
    assert a[iy + c, ix + c] == was and a[iy, ix] == empty
  assert len(m.knee.pts) == 0 and len(m.swing.pts) == 0
  assert m._walls_mask is None and m.over_returns is None and m.look_peers is None
  if m.matcher is not None:
    assert m.matcher.field is None and m.matcher.at is None
  (x, y, _), (bx, by, _) = b.true_pose(), b.pose
  assert math.isclose(bx - x, 0.45, abs_tol=1e-9) and math.isclose(by - y, 0.45, abs_tol=1e-9)


def _read(sensors, *, tracks=None, resting=True, seen=False):
  """One read by robot 0 of robot 1, resting where it stands, on a fake
  recorder: the category it is written under."""
  rows = []
  other = NS(root="r2_pluggybot", dead=None, down=lambda: False,
             body=NS(footprint_centre=lambda: (1.0, 0.0), resting=resting, posture="standing", making_way=None))
  mission = NS(sensors=sensors) if tracks is None else NS(sensors=sensors, peer_tracks=tracks)
  me = NS(root="pluggybot", body=NS(mission=mission, as_seen=lambda x, y: (x, y)))
  rec = NS(now=lambda: 0.0, read_bin={}, lives=[me, other], apart=lambda: 1.0,
           trace=NS(write=lambda **row: rows.append(row)))
  ps.PairRecorder.read(rec, 0, "others", kc=NS(seen=seen, x=1.0, y=0.0))
  return rows[0]["cat"]


def test_a_read_is_told_by_how_its_observers_stack_placed_the_other_robot():
  """With the LIDAR a resting robot is given at its body, whether or not the
  build has the camera's tracks; with a camera that tracks, it is carried
  or said; with a camera that does not, given as with the LIDAR."""
  assert _read("lidar") == "given"
  assert _read("lidar", tracks={}) == "given"
  assert _read("lidar", resting=False, tracks={}) == "said"
  assert _read("cameras") == "given"
  assert _read("cameras", tracks={}) == "said"
  assert _read("cameras", tracks={"r2_pluggybot": NS(at=(1.0, 0.0))}) == "carried"
  assert _read("cameras", tracks={}, seen=True) == "seen"


def test_frames_are_refused_where_the_camera_finds_the_other_robot_itself():
  """Its split would be the detector's own answer, scored against itself."""
  life = NS(body=NS(mission=NS(sensors="cameras", peer_tracks={})))
  with pytest.raises(SystemExit, match="no label"):
    ps.FrameRecorder([life], rec=None)
