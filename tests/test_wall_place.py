"""With no LIDAR the walls seen again hold the place across them (#837, lane C
round 3's Part 2; `mapping/walls.py`'s `WallPlace`, `HumanoidMission.
_walls_pin`): a wall taken is a line along one of the building's axes, and
the map's own wall along it, laid more than `FRESH_M` of walk back, says how
far the belief has moved across it since. Each rule by a direct call; the
wiring on a body is in tests/test_wall_heading.py."""

import math

import numpy as np
import pytest

from pluggybot.mapping import walls as W


def _place(sd):
  p = W.WallPlace()
  p.sd[:] = sd
  return p


def test_a_wall_seen_again_moves_the_place_across_it_by_its_weight():
  p = _place(0.3)
  pin = p.pin(1, 1.15, [(1.0, 1.5, 0.05)], 1.5)
  var = 0.3 ** 2 + 0.05 ** 2 + W.PIN_SD_M ** 2
  assert pin.why == "pinned" and pin.off == pytest.approx(0.15)
  assert pin.shift == pytest.approx(0.15 * 0.3 ** 2 / var)
  # ...the place across it now as true as the wall it was pinned to, and
  # along it as doubted as before
  assert p.sd[1] == pytest.approx(math.sqrt(0.3 ** 2 * (var - 0.3 ** 2) / var))
  assert p.sd[1] < math.hypot(0.05, W.PIN_SD_M) and p.sd[0] == 0.3


def test_two_walls_inside_their_gates_are_refused_and_change_nothing():
  p = _place(0.3)
  pin = p.pin(0, 1.15, [(1.0, 1.5, 0.05), (1.3, 1.5, 0.05)], 1.5)
  assert pin.why == "ambiguous" and pin.shift == 0.0
  assert list(p.sd) == [0.3, 0.3]


def test_a_wall_past_its_gate_or_hardly_covered_is_new():
  p = _place(W.PLACE_SD_M)
  gate = 3.0 * math.sqrt(2 * W.PLACE_SD_M ** 2 + W.PIN_SD_M ** 2)
  assert p.pin(0, 1.0 + gate + 0.01, [(1.0, 1.5, W.PLACE_SD_M)], 1.5).why == "new"
  assert p.pin(0, 1.0 + gate - 0.01, [(1.0, 1.5, W.PLACE_SD_M)], 1.5).why == "pinned"
  p = _place(0.3)
  assert p.pin(0, 1.1, [(1.0, W.PIN_SUPPORT * 1.5 - 0.05, 0.05)], 1.5).why == "new"
  # ...and however doubted the place, never further across than PIN_REACH_M
  p = _place(5.0)
  assert p.pin(0, 1.0 + W.PIN_REACH_M + 0.01, [(1.0, 1.5, 0.05)], 1.5).why == "new"


def test_the_doubt_grows_with_the_walk_and_a_known_place_starts_it_again():
  p = W.WallPlace()
  p.grow(0.0, 0.0)
  p.grow(6.0, 8.0)
  assert list(p.sd) == pytest.approx([W.PLACE_SD_M + 10 * W.PLACE_FRAC] * 2)
  p.known()
  p.grow(50.0, 0.0)                     # ...the jump a fix made is no walk
  assert list(p.sd) == [W.PLACE_SD_M] * 2


def test_the_maps_walls_part_where_their_offsets_do():
  offs = np.array([0.30, 0.0, 0.02, 0.05, 0.32])
  along = np.array([0.0, 0.0, 0.07, 0.12, 0.5])
  stamps = np.array([0.2, 0.1, 0.1, 0.1, 0.2])
  got = W.candidates(offs, along, stamps, 0.05)
  assert len(got) == 2
  assert got[0] == pytest.approx((0.07 / 3, 3 * 0.05, 0.1))
  assert got[1] == pytest.approx((0.31, 2 * 0.05, 0.2))


def test_the_place_rides_the_walls_save_and_a_fix_or_a_start_knows_it():
  wh = W.WallHeading()
  wh.place.sd[:] = (0.2, 0.3)
  wh.place.last = (1.0, 2.0)
  fresh = W.WallHeading()
  fresh.restore_kept(wh.kept_state())
  assert list(fresh.place.sd) == [0.2, 0.3] and fresh.place.last == (1.0, 2.0)
  fresh.known(0.0, 0.0)
  assert list(fresh.place.sd) == [W.PLACE_SD_M] * 2 and fresh.place.last is None
  # ...and a station's fix that keeps the axes, as one that forgets them
  fresh.place.sd[:], fresh.place.last = (0.2, 0.3), (1.0, 2.0)
  assert fresh.fixed(10.0, 0.0, 0.0)
  assert list(fresh.place.sd) == [W.PLACE_SD_M] * 2 and fresh.place.last is None


# ---- a map moved at a fix (Part 1) ------------------------------------------


def test_a_cells_share_of_a_fix_is_its_stamp_over_the_doubt_and_the_floor_takes_its_walls():
  st = np.full((2, 4, 5), np.nan)
  st[:, 1, 1] = (0.1, 0.4)
  st[:, 2, 4] = (0.3, 0.05)
  got = W.shares(st, np.array([0.2, 0.2]))
  assert got[:, 1, 1] == pytest.approx((0.5, 1.0)), "clipped at the whole shift"
  assert got[:, 2, 4] == pytest.approx((1.0, 0.25))
  assert got[:, 1, 0] == pytest.approx((0.5, 1.0)) and got[:, 2, 3] == pytest.approx((1.0, 0.25)), "nearest's"
  assert not W.shares(np.full((2, 3, 3), np.nan), np.array([0.2, 0.2])).any()


def test_a_moved_cells_doubt_is_least_sure_in_the_middle():
  left = W.residual(np.array([0.05, 0.2, 0.4, np.nan]), np.array([0.1, 0.5, 1.0, 0.5]))
  assert left[0] == W.PLACE_SD_M and left[1] == pytest.approx(0.2 * math.sqrt(0.5))
  assert left[2] == W.PLACE_SD_M and np.isnan(left[3])


def _room(rows=40, cols=60):
  g = np.full((rows, cols), -1.0)                  # ...seen floor
  g[20, 5:55] = 3.0                                # a wall one cell thick along x
  return g


def test_a_uniform_shift_moves_every_cell_by_it_rounded():
  g = _room()
  walk = np.where(g > 0, 7.0, -np.inf)
  (moved, mwalk), valid = W.move_cells([g, walk], np.full(g.shape, 2.4), np.full(g.shape, -1.4), key=g)
  assert np.array_equal(np.argwhere(moved > 0), np.argwhere(g > 0) + (-1, 2))
  assert np.all(mwalk[moved > 0] == 7.0), "the walk each wall was hit at moves with it"
  assert not valid[:, :2].any() and moved[0, 0] == 0.0, "what nothing moved into is unknown"


def test_a_wall_one_cell_thick_stays_one_wall_where_the_shift_steps():
  from scipy import ndimage
  g = _room()
  cols = g.shape[1]
  # ...the share growing along the wall: 0 to 3 cells across it
  sy = np.tile(np.linspace(0.0, 3.0, cols), (g.shape[0], 1))
  (moved,), _ = W.move_cells([g], np.zeros(g.shape), sy, key=g)
  wall = moved > 0
  _, n = ndimage.label(wall)                       # ...4-connected
  assert n == 1, "one wall, never broken"
  assert all(wall[:, c].any() for c in range(5, 55)), "every stretch of it kept"
  assert wall.sum() <= (g > 0).sum() + 2 * 3, "thickened a cell each side of each of the 3 steps, no more"


def test_a_seen_doorway_stays_open():
  g = _room()
  g[20, 22:38] = -2.0                              # ...a doorway 0.8 m wide in the wall
  cols = g.shape[1]
  sx = np.tile(np.linspace(1.4, 0.6, cols), (g.shape[0], 1))   # its jambs pushed together
  sy = np.tile(np.linspace(0.3, 0.7, cols), (g.shape[0], 1))
  (moved,), _ = W.move_cells([g], sx, sy, key=g)
  row = moved[np.argmax((moved > 0).sum(axis=1))]
  gap = np.flatnonzero(row[10:50] < 0)
  assert len(gap) >= 14 and np.all(np.diff(gap) == 1), "open, at most a cell narrower each side"
