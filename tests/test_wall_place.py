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
