"""#816's three.js batch (`scripts/depth_path.py`, `depth_spike.py --path`):
the poses kept off a flight, the depth's storage, the doorways found in the
walls, the kinds a fairness count stands on, the bearing rule a mismatch is
read from, and the placing trial's starts and joins. No sim but one tiny
model of boxes."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import depth_path as dp  # noqa: E402
import depth_score as ds  # noqa: E402
import depth_spike  # noqa: E402


def _row(t, x, y, h):
  return {"t": t, "true": [x, y, h], "phase": "walk", "zone": "hall"}


def test_a_pose_is_kept_where_the_robot_moved_half_a_metre_or_turned_twenty_degrees():
  rows = [_row(0, 0.0, 0.0, 175.0),
          _row(5, 0.3, 0.0, -178.0),      # 0.3 m and 7 deg, across +-180: not kept
          _row(10, 0.3, 0.0, -160.0),     # 25 deg from the last kept: kept
          _row(15, 0.6, 0.0, -150.0),     # 0.3 m and 10 deg: not kept
          _row(20, 0.85, 0.0, -150.0)]    # 0.55 m: kept
  kept = depth_spike.keep_poses(rows)
  assert [k["t"] for k in kept] == [0.0, 10.0, 20.0]


def test_depth_is_kept_in_whole_millimetres_and_nothing_or_too_far_reads_as_no_surface():
  z = np.array([0.0, np.nan, np.inf, 1.2344, 1.2346, 70.0])
  mm = depth_spike.to_mm(z)
  assert mm.tolist() == [0, 0, 0, 1234, 1235, 65535]
  back = depth_spike.from_mm(mm)
  assert np.isnan(back[[0, 1, 2, 5]]).all()
  assert back[3] == pytest.approx(1.234)


def _walls(*boxes):
  """A model of named box slabs: (name, x, y, half-x, half-y, half-z)."""
  import mujoco
  geoms = "".join(
    f'<body name="{n}" pos="{x} {y} {hz}"><geom type="box" size="{sx} {sy} {hz}"/></body>'
    for n, x, y, sx, sy, hz in boxes)
  m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{geoms}</worldbody></mujoco>")
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  return m, d


def test_a_doorway_is_a_gap_in_a_wall_and_a_slab_over_an_end_leaves_none_there():
  m, d = _walls(("wall_a", 0.0, -2.0, 0.02, 1.0, 1.2),     # x = 0, y -3..-1
                ("wall_b", 0.0, 1.0, 0.02, 1.0, 1.2),      # y 0..2: a 1 m door at y -1..0
                # y 1.0..2.6, over wall_b's end (the house's pass and loading walls)
                ("wall_c", 0.0, 1.8, 0.02, 0.8, 1.2),
                ("wall_d", 0.0, 4.3, 0.02, 0.7, 1.2),      # y 3.6..5: the door 2.6..3.6, not 2.0..3.6
                ("fence_a", 5.0, 0.0, 1.0, 0.02, 0.45),    # y = 0, x 4..6
                ("fence_b", 9.0, 0.0, 1.0, 0.02, 0.45))    # x 8..10: a 2.0 m gate at 6..8
  doors = depth_spike.doorways(m, d)
  got = [(dw["axis"], round(dw["c"], 2), round(dw["lo"], 2), round(dw["hi"], 2), round(dw["top"], 2))
         for dw in doors]
  assert got == [(0, 0.0, 6.0, 8.0, 0.9), (1, 0.0, -1.0, 0.0, 2.4), (1, 0.0, 2.6, 3.6, 2.4)]


def test_a_doorway_ends_at_the_face_of_the_wall_across_it():
  m, d = _walls(("wall_a", 0.0, 1.0, 0.02, 1.0, 1.2),      # x = 0, y 0..2
                ("wall_x", 1.0, 3.0, 1.0, 0.02, 1.2))      # y = 3, x 0..2: its face at y 2.98
  doors = depth_spike.doorways(m, d)
  assert [(dw["axis"], round(dw["lo"], 2), round(dw["hi"], 2)) for dw in doors] == [(1, 2.0, 2.98)]


def _label(top, mesh="m", hint=None, picture=False, robot=None):
  return {"id": 1, "top": top, "mesh": mesh, "hint": hint, "picture": picture, "robot": robot}


def test_the_kinds_a_fairness_count_stands_on():
  k = dp.kind_of
  assert k(_label("wall_1", "picture-frame", "wall", picture=True)) == "frame"
  assert k(_label("wall_1", "wall-baseboard", "wall")) == "wall_foot"
  assert k(_label("wall_1", "wall-slab", "wall")) == "wall"
  assert k(_label("station", "station_tag58")) == "tag"
  assert k(_label("station", "station_box")) == "station"
  assert k(_label("park_tag72")) == "tag"
  assert k(_label("couch", hint="couch")) == "furniture"
  assert k(_label("chest_lid_body")) == "furniture"
  assert k(_label("door_door")) == "door"
  assert k(_label("stairs", hint="stairs")) == "step"
  assert k(_label("fence_east_0", hint="fence")) == "fence"
  assert k(_label("world")) == "floor"
  assert k(_label("park_sign")) == "sign"
  assert k(_label("block_0")) == "prop"
  assert k(_label("left_foot", robot="pluggybot")) == "robot"
  assert set(dp.AGREED) == {"furniture", "frame", "door", "doorway", "step", "fence", "station", "tag"}


def _camera_facing_x(fovy=41.0):
  f = (dp.H / 2) / math.tan(math.radians(fovy) / 2)
  K = {"fx": f, "fy": f, "cx": (dp.W - 1) / 2, "cy": (dp.H - 1) / 2}
  cam = {"pos": [0.0, 0.0, 1.3], "forward": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "right": [0.0, -1.0, 0.0]}
  return cam, K


def test_a_pixel_shows_a_doorway_when_its_ray_passes_the_opening_before_it_meets_a_surface():
  cam, K = _camera_facing_x()
  door = [{"axis": 1, "c": 3.0, "lo": -0.5, "hi": 0.5, "top": 2.4}]   # a wall's gap 3 m ahead
  centre = (dp.H // 2, dp.W // 2)
  beyond = np.full((dp.H, dp.W), 6.0)                                   # the room behind it
  assert dp.doorway_mask(cam, K, beyond, door, 0.0)[centre]
  occluded = np.full((dp.H, dp.W), 2.0)                                 # something before it
  assert not dp.doorway_mask(cam, K, occluded, door, 0.0)[centre]
  sky = np.full((dp.H, dp.W), np.nan)
  assert dp.doorway_mask(cam, K, sky, door, 0.0)[centre]
  # ...and the pixels beside the opening do not
  assert not dp.doorway_mask(cam, K, beyond, door, 0.0)[centre[0], 0]


def test_a_doorway_counts_only_what_stands_up_through_it_never_the_floor_past_its_threshold():
  cam, K = _camera_facing_x()
  door = [{"axis": 1, "c": 3.0, "lo": -0.5, "hi": 0.5, "top": 2.4}]
  depth = np.full((dp.H, dp.W), 6.0)                                    # a wall 6 m off, behind the gap
  floor_t = 1.3 / (((dp.H - 1) / 2) / K["fy"])                          # the bottom row meets the floor
  depth[-1] = floor_t                                                   # past the threshold (3.48 m)
  low = (dp.H - 1, dp.W // 2)
  assert dp.doorway_mask(cam, K, depth, door, 0.0)[low]                 # seen through the opening...
  counted = dp.doorway_counted(cam, K, depth, door, 0.0)
  assert not counted[low]                                               # ...but floor: not counted
  assert counted[dp.H // 2, dp.W // 2]                                  # the wall through it is
  assert not dp.doorway_counted(cam, K, np.full((dp.H, dp.W), np.nan), door, 0.0).any()  # nor sky


def test_a_doorway_is_looked_through_at_the_depths_own_size():
  # #817's probe draws 640 x 480; read at #816's 1280 x 720, the mask and the
  # pixels it is anded with did not line up
  h, w = 480, 640
  f = (h / 2) / math.tan(math.radians(41.0) / 2)
  K = {"fx": f, "fy": f, "cx": (w - 1) / 2, "cy": (h - 1) / 2}
  cam, _ = _camera_facing_x()
  door = [{"axis": 1, "c": 3.0, "lo": -0.5, "hi": 0.5, "top": 2.4}]
  counted = dp.doorway_counted(cam, K, np.full((h, w), 6.0), door, 0.0)
  assert counted.shape == (h, w) and counted[h // 2, w // 2] and not counted[h // 2, 0]


def test_a_cached_band_is_used_as_is_and_a_model_missing_from_the_cache_is_laid_from_its_depth(tmp_path):
  cam, K = _camera_facing_x()
  p = {"name": "a_000", "views": {"nav_ahead": cam}, "floorZ": 0.0, "yaw": 0.0}
  (tmp_path / "bands").mkdir()
  np.savez(tmp_path / "bands" / "a_000.npz", origin=np.zeros(2))
  for m in ("cached", "fresh"):
    (tmp_path / "pred" / m).mkdir(parents=True)
    (tmp_path / "pred" / m / "kind.json").write_text('{"kind": "metric"}')
    np.savez(tmp_path / "pred" / m / "a_000__nav_ahead.npz", depth=np.full((dp.H, dp.W), 2.0, np.float16))
  models = dp.read_models(tmp_path / "pred")
  cached = {"cached|nav_ahead": np.full(360, 7.0)}
  out = dp.model_bands(tmp_path, p, {"nav_ahead": K}, models, cached)
  assert (out["cached", "nav_ahead"] == 7.0).all()                     # the cache, not the depth
  fresh = out["fresh", "nav_ahead"]                                     # laid: a wall 2 m ahead,
  assert abs(np.nanmin(fresh) - 2.0) < 0.05                             # nearest straight on
  assert ("cached+floor", "nav_ahead") in out                           # a variant the cache lacks


def test_a_bearing_disagrees_where_one_band_reads_a_surface_and_the_other_none_or_ten_cm_apart():
  a = np.array([1.0, 1.0, np.nan, 2.0, np.nan])
  b = np.array([1.05, 1.2, 3.0, np.nan, np.nan])
  assert dp.band_disagree(a, b) == (4, 3)


def test_facings_are_joined_by_the_median_on_each_bearing():
  a = np.array([1.0, np.nan, 2.0, np.nan])
  b = np.array([1.2, 3.0, np.nan, np.nan])
  j = dp.join([a, b])
  assert j[:3] == pytest.approx([1.1, 3.0, 2.0])
  assert np.isnan(j[3])


def test_the_starts_ring_the_true_pose_twenty_cm_out_the_heading_off_three_degrees_each_way():
  offs = dp.start_offsets(0.7)
  assert len(offs) == dp.STARTS == 8
  assert all(math.hypot(dx, dy) == pytest.approx(0.20) for dx, dy, _ in offs)
  assert [round(math.degrees(t), 6) for _, _, t in offs] == [3.0, -3.0] * 4
  assert math.atan2(offs[0][1], offs[0][0]) == pytest.approx(0.7)


def test_the_band_is_scored_by_distance_and_a_phantom_is_a_surface_where_the_truth_has_none():
  truth = np.full(ds.BEARINGS, np.nan)
  model = np.full(ds.BEARINGS, np.nan)
  seen = np.zeros(ds.BEARINGS, dtype=bool)
  seen[:6] = True
  truth[0], model[0] = 1.0, 1.05      # 0-3 m, read 5 cm off
  truth[1] = 2.0                      # 0-3 m, no reading
  truth[2], model[2] = 4.0, 4.5       # 3-6 m
  truth[3], model[3] = 8.0, 8.1       # 6-10 m
  model[4] = 2.5                      # a phantom within 3 m
  bins = dp.compare_bins(model, truth, seen)
  assert [(b["n"], b["have"]) for b in bins] == [(2, 1), (1, 1), (1, 1)]
  assert bins[0]["err"] == pytest.approx([0.05])
  assert bins[0]["phantom"] == 1 and bins[1]["phantom"] == 0


def test_a_relative_model_fitted_two_ways_is_scored_as_both():
  assert dp.variants({"kind": "metric"}) == [("raw", None), ("+floor", "depth")]
  assert dp.variants({"kind": "rel_depth", "alsoFit": ["affine_depth"]}) == [
    ("+floor", "depth"), ("+floor_affine", "affine_depth")]


def test_the_band_is_laid_out_to_ten_metres_only_when_asked():
  far = np.array([[9.0, 0.0, 1.0]] * 50)
  assert np.isnan(ds.band(far, np.zeros(2), 0.0, 0.0)[0]).all()
  assert np.nanmax(ds.band(far, np.zeros(2), 0.0, 0.0, max_range=dp.MAX_RANGE_M)[0]) == pytest.approx(9.0)
