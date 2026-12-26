"""With no LIDAR a station's dock fix keeps the map (#837 lane C;
`mapping/kept.py`, `HumanoidMission.keep_map`, `HumanoidBody._fix_at`): a
robot that sees 3 m cannot lay a dropped map again as it walks, and paid for
the bare map with the long way round. Each rule pinned by a direct call: the
share and the move on small grids, the fix's branch on one body on a bare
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
from pluggybot.mapping import kept
from pluggybot.mapping import walls as W

# ---- the share and the move, by direct calls --------------------------------


def test_a_walls_share_is_its_walk_since_the_place_was_known():
  walk = np.full((3, 5), -np.inf, dtype=np.float32)
  walls = np.zeros((3, 5), bool)
  walls[1, 0], walk[1, 0] = True, 4.0       # ...laid before the place was last known
  walls[1, 2], walk[1, 2] = True, 15.0      # ...halfway
  walls[1, 4], walk[1, 4] = True, 20.0      # ...just before the fix
  s = kept.shares(walk, walls, since=10.0, now=20.0)
  assert s[1, 0] == 0.0 and s[1, 2] == pytest.approx(0.5) and s[1, 4] == 1.0
  # ...and the floor beside a wall takes that wall's
  assert s[0, 4] == 1.0 and s[2, 0] == 0.0 and s[0, 2] == pytest.approx(0.5)


def test_a_cleared_wall_and_an_unstamped_one_give_no_share_of_their_own():
  walk = np.full((1, 5), -np.inf, dtype=np.float32)
  walls = np.zeros((1, 5), bool)
  walk[0, 4] = 20.0                          # ...a stamp a later frame cleared: no wall now
  walls[0, 0], walk[0, 0] = True, 10.0
  assert (kept.shares(walk, walls, since=10.0, now=20.0) == 0.0).all()
  walls[0, 4] = True
  walk[0, 4] = -np.inf                       # ...a wall never stamped
  assert (kept.shares(walk, walls, since=10.0, now=20.0) == 0.0).all()
  assert (kept.shares(walk, np.zeros_like(walls), 0.0, 1.0) == 0.0).all(), "no wall: nothing moves"


def test_a_map_moved_by_a_step_in_its_shift_puts_each_part_where_its_shift_does():
  key = np.full((6, 8), -1.0)
  key[:, 3] = 3.0                            # ...a wall one cell thick, top to bottom
  sx = np.zeros(key.shape)
  sx[3:, :] = 1.0                            # ...its lower half moved one cell east
  moved = kept.move_cells([key], sx, np.zeros(key.shape), key)[0][0]
  walled = moved > 0
  assert walled[:3, 3].all() and walled[3:, 4].all(), "each half where its shift put it"
  assert walled.sum() == 6, "every wall cell once"


def test_a_converging_step_of_8_cells_keeps_every_wall_cell():
  # Two walls laid at different walks, the floor between taking the nearer
  # one's share: the west one moves 8 cells east onto floor that did not move.
  # A read-back that looks a cell aside for a neighbour's shift lost it whole.
  key = np.full((12, 30), -1.0)
  key[:, 5] = key[:, 15] = 3.0
  sx = np.where(np.arange(30) < 10, 8.0, 0.0)[None, :].repeat(12, axis=0)
  moved = kept.move_cells([key], sx, np.zeros(key.shape), key)[0][0]
  assert [int(c) for c in np.flatnonzero((moved > 0).any(axis=0))] == [13, 15]
  assert (moved[:, 13] == 3.0).all() and (moved > 0).sum() == (key > 0).sum()


@pytest.mark.parametrize("way", ["across", "along"])
def test_a_wall_split_by_a_step_of_8_cells_stays_shut_on_the_planners_lattice(way):
  # A wall along a row, its east half moved 8 cells by a step in the share:
  # across it (a jog of 8 cells) or along it (a gap of 8 cells nothing landed
  # on, left unknown). Each is shut by the planner's own keep-off (7 cells,
  # taxicab) on its own lattice, 8-connected: what a share step of up to
  # KEEP_FIX_MAX_M (10 cells) opens is never a way through.
  from scipy import ndimage

  from pluggybot.mapping import optimistic
  key = np.full((40, 40), -1.0)
  key[20, :] = 3.0
  step = np.where(np.arange(40) < 20, 0.0, 8.0)[None, :].repeat(40, axis=0)
  zero = np.zeros(key.shape)
  sx, sy = (zero, step) if way == "across" else (step, zero)
  moved = kept.move_cells([key], sx, sy, key)[0][0]
  assert (moved > 0).sum() == (key > 0).sum() - (0 if way == "across" else 8)
  lattice = np.isfinite(optimistic.coarsen(optimistic.map_costs(moved, 7, optimistic.UNKNOWN_COST),
                                           optimistic.BLOCK))
  lab, _ = ndimage.label(lattice, structure=np.ones((3, 3)))
  south, north = lab[1, 1], lab[18, 18]
  assert south and north and south != north, way


def test_a_cell_nothing_lands_on_is_left_for_the_caller():
  # ...a diverging step of 3 cells: the cells it opens inside what was seen
  # are counted (`holes`), a move off the grid opens none; a cell that lost
  # to a larger one is counted where it came from
  key = np.full((4, 20), -1.0)
  key[:, 12] = 3.0
  sx = np.where(np.arange(20) < 10, 0.0, 3.0)[None, :].repeat(4, axis=0)
  (moved,), landed, lost = kept.move_cells([key], sx, np.zeros(key.shape), key)
  assert not landed[:, 10:13].any() and landed[:, :10].all() and landed[:, 13:].all()
  assert (moved[:, 10:13] == 0.0).all() and (moved[:, 15] == 3.0).all()
  assert kept.holes(key, sx, np.zeros(key.shape), landed) == 12 and not lost.any()
  unseen = key.copy()
  unseen[0, 7:10] = 0.0
  assert kept.holes(unseen, sx, np.zeros(key.shape), landed) == 9, "...pointing back at unseen ground: none"
  sx[:] = 2.0                                # ...one piece: no hole, the trailing edge none
  (moved,), landed, lost = kept.move_cells([key], sx, np.zeros(key.shape), key)
  assert not landed[:, :2].any() and kept.holes(key, sx, np.zeros(key.shape), landed) == 0
  sx = np.where(np.arange(20) < 10, 2.0, 0.0)[None, :].repeat(4, axis=0)
  (moved,), landed, lost = kept.move_cells([key], sx, np.zeros(key.shape), key)
  assert lost.sum() == lost[:, 8:12].sum() == 2 * 4, "two cells a row landed on taken ones"


def test_unknown_landing_on_seen_floor_never_erases_it():
  # (#837 lane C's second review) the collision's rank is the log-odds, but
  # unknown (0) below every cell seen: raw, it beat floor (< 0) and erased it
  key = np.array([[0.0, -1.0, -1.0, 3.0]])
  sx = np.array([[1.0, 0.0, 0.0, 0.0]])
  (moved,), landed, lost = kept.move_cells([key], sx, np.zeros(key.shape), key)[:3]
  assert moved[0, 1] == -1.0 and lost[0, 0] and not lost[0, 1]
  # ...and a layer merged by its largest takes the largest SEEN value there
  key = np.array([[1.0, -1.0, 2.0, -1.0, 0.0]])
  low = np.array([[0.0, -1.0, 3.0, -2.0, 0.0]])
  sx = np.array([[1.0, 0.0, -1.0, 0.0, -1.0]])
  (_, low_moved), _, _ = kept.move_cells([key, low], sx, np.zeros(key.shape), key, maxed=(1,))
  assert low_moved.tolist() == [[0.0, 3.0, 0.0, -2.0, 0.0]], low_moved


def test_a_map_moved_off_its_grid_lands_nothing_there():
  key = np.zeros((4, 4))
  key[:, 0] = 3.0
  (moved,), landed, _ = kept.move_cells([key], np.full(key.shape, 2.0), np.zeros(key.shape), key)
  assert (moved[:, 2] == 3.0).all() and not landed[:, :2].any() and landed[:, 2:].all()


# ---- the fix's branch, on one body ------------------------------------------


@pytest.fixture(scope="module")
def cams():
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="kept", sensors="cameras")


#: Three walls painted along x = WALL_X, each a frame last hit at its walk:
#: the place known at walk 0, the fix at walk 10.
WALL_X, WALKS = (1.0, -1.0, 2.5), (10.0, 0.0, 5.0)


def _mapped(cams, monkeypatch, how: str):
  """The body's map holding three walls (`WALL_X`, `WALKS`), the low layer a
  cell beside the first, a place on it; its axes taught, the station made
  2 m ahead; `fix_keeps` = `how`."""
  mi, w = cams.mission, cams.mission.walls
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
  mi.walked_m, mi._fix_walk = 10.0, 0.0
  mi.wall_walk[...] = -np.inf                # ...a forget leaves stamps where no wall is
  rows =slice(*sorted(int((v - g.y_min) / g.resolution) for v in (-1.0, 1.0)))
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


def _cols(mi):
  """The map's walled columns."""
  return [int(c) for c in np.flatnonzero((mi.grid.grid > 1.0).any(axis=0))]


def _fix(cams, off, dock=True, turn_deg=0.0):
  """The station seen `off` m further along x than the belief puts it: the
  fix moves the belief `-off` along x."""
  prior = cams._station
  return cams._fix_at(SimpleNamespace(x=prior.x + off, y=prior.y,
                                      yaw=prior.yaw + math.radians(turn_deg)), dock=dock)


@pytest.mark.parametrize("how, shifts", [("lies", (0, 0, 0)), ("whole", (-4, -4, -4)),
                                         ("share", (-4, 0, -2))])
def test_the_dock_fix_keeps_the_map_as_it_lies_as_one_piece_or_by_share(cams, monkeypatch, how, shifts):
  mi, tag = _mapped(cams, monkeypatch, how)
  assert _cols(mi) == sorted(_col(mi, x) for x in WALL_X)
  rec = _fix(cams, 0.2)
  assert rec["moved"] and not rec["dropped"], rec
  assert cams.pose[0] == pytest.approx(-0.2, abs=1e-6)
  assert _cols(mi) == sorted(_col(mi, x) + s for x, s in zip(WALL_X, shifts)), how
  # ...the walk stamps, the layer and the place go with their cells
  ix = _col(mi, WALL_X[0]) + shifts[0]
  walled = mi.grid.grid[:, ix] > 1.0
  assert walled.any() and (mi.wall_walk[walled, ix] == WALKS[0]).all()
  assert np.isfinite(mi.wall_walk).sum() == (mi.grid.grid > 1.0).sum(), "no stamp where nothing landed"
  assert mi.low[:, ix - 1].max() == 1.0 and mi.low.sum() == walled.sum()
  assert mi.places.get(tag).x == pytest.approx(WALL_X[0] + shifts[0] * mi.grid.resolution, abs=1e-6)
  assert mi._fix_walk == mi.walked_m, "the walk since the place was known starts again"
  assert mi.map_kept["how"] == how and mi.map_kept["cells"] == len(WALL_X) * walled.sum()


def test_every_cell_given_one_share_moves_the_map_as_one_piece(cams, monkeypatch):
  # The share's move is the whole move where every cell has the same share:
  # cell for cell in every layer, the places with them, nothing left unknown.
  layers = {}
  for how in ("share", "whole"):
    mi, tag = _mapped(cams, monkeypatch, how)
    if how == "share":
      monkeypatch.setattr(kept, "shares", lambda walk, walls, since, now: np.ones(walk.shape))
    _fix(cams, 0.2)
    layers[how] = (mi.grid.grid.copy(), mi.low.copy(), mi.wall_walk.copy(), mi.places.get(tag).x)
    assert mi.map_kept["unknownCells"] == mi.map_kept["landedOnTaken"] == 0, how
  for a, b in zip(layers["share"], layers["whole"]):
    assert np.array_equal(a, b)


@pytest.mark.parametrize("why, kw", [("the lost search's fix", dict(dock=False)),
                                     ("past the bound", dict(off=KEEP_FIX_MAX_M + 0.05)),
                                     ("the axes disagree", dict(off=0.0, turn_deg=6.0)),
                                     ("the axes not yet taught", dict(untaught=True)),
                                     ("a turn the axes keep", dict(turn_deg=2.5))])
def test_a_fix_the_rule_does_not_keep_drops_the_map(cams, monkeypatch, why, kw):
  # ...the map is never turned: kept only on axes the walls taught before
  # the fix and keep through it, by a turn under KEEP_FIX_MAX_RAD
  mi, tag = _mapped(cams, monkeypatch, "share")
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
  mi, _ = _mapped(cams, monkeypatch, "share")
  monkeypatch.setattr(mi, "sensors", "lidar")
  assert _fix(cams, 0.2)["dropped"]


def test_only_the_dock_keeps_the_map():
  # The lost search walks on at once from a belief that was lost: its fix
  # drops the map (and History says so). The code is read, as the anchor's
  # window is (test_scan_match): `dock=True` in `anchor_at_dock` alone.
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
  assert sorted(calls) == [("_near_station_routine", False), ("anchor_at_dock", True)], calls


def test_a_low_thing_the_share_moves_floor_onto_still_blocks_the_plan(cams, monkeypatch):
  # (#837 lane C's second review) a low obstacle across the floor, where the
  # share's step lands surer-free floor... less sure floor on it: taken from
  # the grid's winner, the planner's layer lost it, and a plan went through
  from scipy import ndimage

  from pluggybot.humanoid.mission import LOW_OCC
  from pluggybot.mapping import optimistic
  mi, _ = _mapped(cams, monkeypatch, "share")
  bar = slice(_col(mi, -0.1), _col(mi, -0.1) + 2)       # ...stays: the wall at -1 is nearer
  mi.grid.grid[:, bar], mi.low[:, bar] = -1.5, LOW_OCC + 1.0
  near = slice(_col(mi, 0.0), _col(mi, 0.2))            # ...the wall at 1's cells move 4 onto it
  mi.grid.grid[:, near] = -0.5

  def apart():
    lat = np.isfinite(optimistic.coarsen(optimistic.map_costs(mi._planning_grid(), 7), optimistic.BLOCK))
    lab, _ = ndimage.label(lat)
    row = lat.shape[0] - 5
    left, right = lab[row, (_col(mi, -2.0)) // 2], lab[row, _col(mi, 2.0) // 2]
    return left and right and left != right
  assert apart(), "the bar shuts the floor before the fix"
  assert not _fix(cams, 0.2)["dropped"]
  assert apart(), "...and after it"


def test_the_walk_the_place_was_known_at_rides_a_save(cams):
  mi = cams.mission
  mi._fix_walk = 12.5
  state, arrays = mi.kept_state()
  mi._fix_walk = 0.0
  mi.restore_kept(state, arrays)
  assert mi._fix_walk == 12.5
  del state["fixWalk"]                       # ...a save from before: known at the start
  mi.restore_kept(state, arrays)
  assert mi._fix_walk == 0.0
