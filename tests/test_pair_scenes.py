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


def test_the_judge_counts_map_cells_laid_where_the_other_robots_true_body_stands_and_each_ambiguity():
  """Beside the stamped rule (round 1): a cell turned solid within the other
  robot's true body, as the observer's own sensors would put it, is the
  leak left; one already solid, or past its reach, is not."""
  from pluggybot.mapping.occupancy_grid import OccupancyGrid
  rows = []
  grids = [OccupancyGrid(-5.0, -5.0, 5.0, 5.0), OccupancyGrid(-5.0, -5.0, 5.0, 5.0)]
  at = [(0.0, 0.0), (2.0, 1.0)]
  lives = [NS(body=NS(mission=NS(grid=grids[i], peer_ambiguities=0), as_seen=lambda x, y: (x, y),
                      from_seen=lambda x, y: (x, y), footprint_centre=lambda i=i: at[i]),
              down=lambda: False) for i in (0, 1)]
  rec = NS(lives=lives, now=lambda: 1.0, trace=NS(write=lambda **row: rows.append(row)),
           leak_prev=[None, None], ambig_seen=[0, 0], LEAK_R_M=0.30, LEAK_DOWN_M=0.75, LEAK_BOX_M=1.0,
           walled=lambda x, y, half: x > 2.05)
  ps.PairRecorder.leak(rec)
  assert rows == []
  g = grids[0]
  for x, y in ((2.0, 1.0), (2.1, 1.0), (2.9, 1.0)):
    ix, iy = g.world_to_cell(x, y)
    g.grid[iy, ix] = 3.0
  lives[0].body.mission.peer_ambiguities = 2
  ps.PairRecorder.leak(rec)
  assert {"e": "leak", "t": 1.0, "i": 0, "n": 2, "w": 1} in rows, (
    "two within its 0.3 m, the third 0.9 m off; one of the two a wall's column")
  assert {"e": "ambig", "t": 1.0, "i": 0, "n": 2} in rows
  rows.clear()
  ps.PairRecorder.leak(rec)
  assert rows == [], "solid already: laid once"
  # ...a map dropped and begun again: what it lays there is laid anew
  g = lives[0].body.mission.grid = OccupancyGrid(-5.0, -5.0, 5.0, 5.0)
  ix, iy = g.world_to_cell(2.0, 1.0)
  g.grid[iy, ix] = 3.0
  ps.PairRecorder.leak(rec)
  assert {"e": "leak", "t": 1.0, "i": 0, "n": 1, "w": 0} in rows


def test_a_leak_cell_is_a_walls_where_anything_but_a_robot_stands_in_its_column():
  """`leakWall` (pair set v1.1): a jamb within 0.3 m of a robot in a door was
  counted as the robot's body laid in the map. A column is a wall's where a
  geom not a robot's reaches into the D435's band -- seen from above every
  roof, through the robots and a slab wholly over the band."""
  import mujoco
  m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><geom type='plane' size='9 9 .1'/>
    <geom type='box' pos='0 0 1.25' size='0.05 2 1.25'/><geom type='box' pos='0 0 2.65' size='9 9 0.05'/>
    <geom type='box' pos='3 0 0.74' size='0.4 0.4 0.01'/><geom type='box' pos='-3 0 0.05' size='0.4 0.4 0.05'/>
    <body pos='1.5 0 0'><geom type='capsule' fromto='0 0 0.2 0 0 1.5' size='0.2'/></body>
    </worldbody></mujoco>""")
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  own = np.full(m.ngeom, -1, np.int8)
  own[m.ngeom - 1] = 1
  rec = NS(m=m, d=d, own=own, WALL_Z=ps.PairRecorder.WALL_Z, RAY_TOP_M=ps.PairRecorder.RAY_TOP_M)
  walled = lambda x, y: ps.PairRecorder.walled(rec, x, y, 0.025)  # noqa: E731
  assert walled(0.0, 0.5), "the wall under the roof"
  assert walled(0.06, 0.5), "its face, a cell's corner in it"
  assert walled(3.0, 0.0), "a table's top"
  assert not walled(1.5, 0.0), "the robot alone"
  assert not walled(-3.0, 0.0), "a step under the band"
  assert not walled(5.0, 5.0), "bare floor under the roof"


def test_a_walking_robot_2_is_closed_by_the_budget_alone():
  """Pair set v1.1: v1 closed robot 2's routine when robot 1's ended, so a
  head-on robot 2 still walking, 0.5 m from its goal, was scored a fail. One
  walking to a goal of its own ends by its routine or the budget; one that
  rests, stays, charges or lies ends with robot 1's, as before."""
  done, over = {"a": True}, (lambda: False)
  walks = ps.SCENES["head_on_hall"]
  rests = ps.SCENES["rest_door_hall"]
  assert walks.b_goal is not None and rests.b_goal is None
  assert not ps.b_bound(walks, done, over)()
  assert ps.b_bound(rests, done, over)()
  assert ps.b_bound(walks, {"a": False}, lambda: True)(), "the budget closes it"


def test_a_head_not_the_lidars_is_its_own_trace_scored_apart_and_flies_the_cameras_alone(tmp_path, monkeypatch,
                                                                                          capsys):
  """A camera head's flight (#837) is a trace of its own beside the LIDAR
  head's of the same scene, arm, drift and draw, and its row says its head;
  one directory holding both heads is refused, never totalled as one arm; and
  the LIDAR's senses (its arm, or the judge beside the cameras) on a head with
  no LIDAR are refused before anything flies."""
  import gzip
  import json
  lidar = ps.trace_path(tmp_path, "head_on_hall", "cameras", 0, "d")
  cams = ps.trace_path(tmp_path, "head_on_hall", "cameras", 0, "d", "cameras")
  assert lidar.name == "head_on_hall.cameras.d.0.trace.jsonl.gz", "the LIDAR head's keeps its name"
  assert cams.name == "head_on_hall.cameras.d.0.cameras.trace.jsonl.gz"
  for path, extra in ((lidar, {}), (cams, {"head": "cameras"})):
    with gzip.open(path, "wt") as f:
      f.write(json.dumps({"head": {"scene": "head_on_hall", "kind": "head_on", "half": "dev", "arm": "cameras",
                                   "k": 0, "drift": "d", **extra}}) + "\n")
      f.write(json.dumps({"end": {"crashed": "x"}}) + "\n")
  with pytest.raises(SystemExit, match="2 heads"):
    ps.score(tmp_path)
  assert ps.score_trace(cams)["head"] == "cameras"
  assert "head" not in ps.score_trace(lidar)
  for arm in ("lidar", "cameras+judge"):
    out = tmp_path / arm
    monkeypatch.setattr(sys, "argv", ["pair_scenes.py", "--scene", "head_on_hall", "--arm", arm, "--head", "cameras",
                                      "--out", str(out)])
    with pytest.raises(SystemExit):
      ps.main()
    assert "no LIDAR" in capsys.readouterr().err
    assert not out.exists(), "nothing flew"
