"""#816 round 2 (`scripts/depth_near.py`, `depth_lit.py`, `depth_real.py`, and
`depth_path.py`'s loose placing, flat surfaces and sized count): the corridor
the near field is held to, the loose placing trial, the refined and the sized
fairness counts and the shadow check. No sim."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import depth_frames  # noqa: E402
import depth_lit  # noqa: E402
import depth_near  # noqa: E402
import depth_path as dp  # noqa: E402
import depth_real  # noqa: E402


def test_the_corridor_is_the_robots_front_stop_width_and_the_d435_layers_heights():
  from pluggybot.humanoid import mission
  assert depth_near.CORRIDOR_HALF_M == mission.HumanoidMission.FRONT_HALF_M
  assert depth_near.LOW_Z == (mission.LOW_MIN_Z, mission.LOW_MAX_Z)


ROOM = (-2.0, 4.0, -1.5, 2.5)   # x0, x1, y0, y1


def _room_ranges(x, y, th, angles):
  x0, x1, y0, y1 = ROOM
  c, s = np.cos(th + angles), np.sin(th + angles)
  with np.errstate(divide="ignore", invalid="ignore"):
    tx = np.where(c > 1e-9, (x1 - x) / c, np.where(c < -1e-9, (x0 - x) / c, np.inf))
    ty = np.where(s > 1e-9, (y1 - y) / s, np.where(s < -1e-9, (y0 - y) / s, np.inf))
  return np.minimum(tx, ty)


def _room_grid():
  from pluggybot.mapping.occupancy_grid import GRAZE_M, OccupancyGrid
  from pluggybot.navigator import GRID_M
  from pluggybot.perception.lidar import MAX_RANGE
  grid = OccupancyGrid(x_min=-3.0, y_min=-2.5, x_max=5.0, y_max=3.5, resolution=GRID_M)
  ang = np.linspace(-math.pi, math.pi, 720, endpoint=False)
  for px, py in ((0.0, 0.0), (1.5, 0.5), (2.5, -0.5), (0.5, 1.5)):
    r = _room_ranges(px, py, 0.0, ang)
    for _ in range(3):
      grid.update((px, py, 0.0), ang, r, MAX_RANGE, origin=(0.0, 0.0), free_from=np.zeros_like(r), graze_m=GRAZE_M)
  return grid


def test_a_true_scan_is_brought_in_from_every_loose_start_and_one_the_matcher_cannot_read_is_not():
  grid, truth, ang = _room_grid(), (1.0, 0.3, 0.2), dp.bin_angles()
  rows = dp.place_loose(grid, truth, ang, _room_ranges(*truth, ang), (0.0, 0.0))
  assert len(rows) == dp.STARTS
  assert all(t["broughtIn"] and not t["movedOff"] and t["accepted"] for t in rows)
  # too few points to search with: the trial ends where it began, 40 cm and 5 deg off -- neither
  # brought in nor moved off, which is why the loose trial starts further off than its tolerance
  few = ang[::20]
  rows = dp.place_loose(grid, truth, few, _room_ranges(*truth, few), (0.0, 0.0))
  assert all(t["offM"] == pytest.approx(dp.LOOSE_START_M) for t in rows)
  assert not any(t["broughtIn"] or t["movedOff"] or t["accepted"] for t in rows)


K = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0}


def test_a_surface_filling_the_view_takes_back_its_counted_pixels_and_keeps_what_stands_off_it():
  depth = np.full((240, 320), 2.0)
  box = (slice(100, 140), slice(140, 180))     # 2.1 % of the picture, 30 cm proud of the wall
  depth[box] = 1.7
  counted = np.zeros(depth.shape, dtype=bool)
  counted[box] = True
  counted[10:30, 10:60] = True                  # a picture flush on the wall
  share, refined = dp.counted_off_flat(depth, K, counted, np.random.default_rng(0))
  assert share >= dp.FLAT_SHARE
  assert refined == pytest.approx(40 * 40 / depth.size)
  # a room's worth of depth (a floor below the wall): no surface fills the view, the count stands
  v = np.arange(240)[:, None] - K["cy"]
  depth[160:, :] = np.minimum(2.0, 0.7 * K["fy"] / np.maximum(v[160:], 1.0))
  share, refined = dp.counted_off_flat(depth, K, counted, np.random.default_rng(0))
  assert share < dp.FLAT_SHARE
  assert refined == pytest.approx(counted.mean())


def test_only_what_the_light_took_into_shadow_is_lost_never_a_thing_dark_in_its_own_colour():
  unlit = np.array([120.0, 120.0, 10.0, 10.0])
  lit = np.array([20.0, 90.0, 5.0, 40.0])
  counted = np.array([True, True, True, False])
  lost, dark_unlit = depth_lit.lost_in_shadow(lit, unlit, counted)
  assert lost == pytest.approx(1 / 3)        # the first: light unlit, under the bar lit
  assert dark_unlit == pytest.approx(1 / 3)  # the third: dark either way, never lost
  assert depth_lit.lost_in_shadow(lit, unlit, np.zeros(4, dtype=bool)) == (0.0, 0.0)


def test_the_sized_count_stands_on_what_has_a_size_a_model_could_know_each_pixel_once():
  # Ben, 2026-12-21: a picture comes in any size, the station and its tags are ours alone
  order = ("frame", "station", "tag", "furniture", "door", "step", "fence", "wall")
  kind = np.array([[dp.KINDS.index(k) for k in order]])
  door = np.zeros(kind.shape, dtype=bool)
  plan, sized = dp.counted_masks(kind, door)
  assert plan.tolist() == [[True] * 7 + [False]]
  assert sized.tolist() == [[False, False, False, True, True, True, True, False]]
  # a picture and a wall seen through a doorway count, once each, as the doorway
  door[0, 0] = door[0, 7] = True
  plan, sized = dp.counted_masks(kind, door)
  assert sized[0, 0] and sized[0, 7] and plan.sum() == 8 and sized.sum() == 6


def test_a_photographs_sized_count_drops_the_labellers_pictures(tmp_path):
  from PIL import Image
  table = {"kindOfAde": ["", "frame", "furniture", "door"]}           # ADE class 0 a wall, 1 a painting, ...
  path = tmp_path / "seg.png"
  Image.fromarray(np.array([[1, 2, 3, 4]], dtype=np.uint8)).save(path)  # stored as class + 1
  assert depth_real.seg_counted(path, table).tolist() == [[False, True, True, True]]
  assert depth_real.seg_counted(path, table, dp.AGREED_SIZED).tolist() == [[False, False, True, True]]


def test_a_band_carried_a_metre_forward_reads_the_wall_nearer_over_every_bearing_it_spans():
  import depth_score as ds
  band = np.full(ds.BEARINGS, np.nan)
  for k in range(ds.BEARINGS):
    a = k * 2 * math.pi / ds.BEARINGS - math.pi
    if abs(a) < math.radians(30):
      band[k] = 3.0 / math.cos(a)    # a wall across x = 3 m, seen from the origin
  moved = depth_frames.rebin(band, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
  assert moved[ds.bins_of(0.0)] == pytest.approx(2.0, abs=0.01)
  # 30 degrees each side from 3 m is 40 from 2 m, and no bearing between is left empty
  span = [ds.bins_of(math.radians(d)) for d in range(-40, 41)]
  assert np.isfinite(moved[span]).all() and np.isnan(moved[ds.bins_of(math.radians(43))])
  # carried to where it was laid, a band comes back as it was
  assert np.allclose(depth_frames.rebin(band, (0.5, 0.2, 0.3), (0.5, 0.2, 0.3)), band, equal_nan=True)



def test_the_share_within_10_cm_is_of_the_readings_a_source_gave_never_of_the_truths_bearings():
  # Part B prints it beside each placing score: the matcher takes a fit with half
  # a scan's readings within its tolerance of a mapped wall and a found place with
  # three in four, so a bearing the model left unread is bar 1's coverage, never a
  # reading off (#816's batch read placing off this share).
  from pluggybot.mapping.scan_match import INLIER_M
  assert depth_frames.WITHIN_M == INLIER_M
  near = {"n": 4, "have": 2, "err": [0.05, 0.20], "phantom": 0, "quiet": 0}
  mid = {"n": 1, "have": 1, "err": [0.10], "phantom": 0, "quiet": 0}
  far = {"n": 0, "have": 0, "err": [], "phantom": 0, "quiet": 0}
  w = depth_frames.within_share([[near, mid, far], [dict(near, err=[0.01, 0.02]), mid, far]])
  assert w[0] == pytest.approx(3 / 4)   # 3 of the 4 readings given, never 3 of the 8 bearings
  assert w[1] == 1.0                     # 10 cm itself is within
  assert math.isnan(w[2])


def test_a_source_passes_loose_at_nine_tenths_of_the_true_depths_rate_and_never_moving_off_more():
  def trials(n, inn, off):
    return [{"broughtIn": i < inn, "movedOff": i >= n - off, "accepted": False} for i in range(n)]

  truth = trials(10, 10, 1)
  assert dp.loose_summary(trials(10, 9, 1), truth)["pass"]
  assert not dp.loose_summary(trials(10, 8, 1), truth)["pass"]  # brought in at 0.8 of the true depth's rate
  assert not dp.loose_summary(trials(10, 9, 2), truth)["pass"]  # moved off more often than the true depth
  assert not dp.loose_summary(trials(10, 10, 0), trials(10, 0, 0))["pass"]  # nothing to be 90 % of
  # the rates, never the counts: a source with half the trials is held to the same shares
  assert dp.loose_summary(trials(5, 5, 0), truth)["pass"]
  assert not dp.loose_summary(trials(5, 5, 1), truth)["pass"]


def test_a_method_that_reads_each_camera_apart_is_placed_from_its_cameras_bands_joined():
  # Video Depth Anything reads each LILocBench camera's frames as a video of its own
  # (`...|ahead|color_ahead`, `...|left|color_left`, ...), so none of its bands was laid
  # from the three cameras together, and a placing that took only `...|all3` never
  # placed it.
  def band(i, r):
    b = np.full(360, np.nan)
    b[i] = r
    return b

  fair = ["color_ahead", "color_left"]
  bands_p = {("vda|none|ahead", "color_ahead"): band(0, 1.0), ("vda|none|left", "color_left"): band(1, 2.0),
             ("vda|none|right", "color_right"): band(2, 3.0),
             # the front camera's band as the left view holds it is never the left view's
             ("vda|none|ahead", "color_left"): band(1, 9.0)}
  got = depth_real.placed_bands(bands_p, fair)
  assert list(got) == ["vda|none|each3"]
  assert got["vda|none|each3"][:3].tolist()[:2] == [1.0, 2.0]   # each fair view from its own camera
  assert np.isnan(got["vda|none|each3"][2])                     # the right camera's view is not fair
  # a band laid from the three cameras' frames together is placed as it was
  together = {("m|true|all3", v): band(3, 4.0) for v in fair}
  assert depth_real.placed_bands(together, fair)["m|true|all3"][3] == 4.0
  assert list(depth_real.placed_bands(together, fair)) == ["m|true|all3"]
