"""#816's scorer (`scripts/depth_score.py`): the band read robustly off a
camera's points, the floor fit a relative model is scaled by, and the
bookkeeping the bars are read from. No sim: points and pinholes made here."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import depth_score as ds  # noqa: E402
import depth_spike  # noqa: E402


def _arc(r, lo_deg, hi_deg, n, seed=0):
  """Points on a wall `r` out from the origin between two bearings, 0.2-2.0 m over the floor."""
  rng = np.random.default_rng(seed)
  a = np.radians(rng.uniform(lo_deg, hi_deg, n))
  return np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(0.2, 2.0, n)], axis=1)


def _bin(deg):
  return int(ds.bins_of(math.radians(deg)))


def test_the_band_is_the_nearest_surface_on_each_bearing_and_nothing_where_there_is_none():
  band, seen = ds.band(_arc(1.0, 0.6, 9.4, 4000), np.zeros(2), 0.0, 0.0)
  assert band[[_bin(d) for d in range(1, 10)]] == pytest.approx(1.0)
  assert np.isnan(band[[_bin(30), _bin(90), _bin(180)]]).all()
  assert not seen[_bin(90)]


def test_a_few_stray_near_points_do_not_move_a_bearing_and_too_few_points_are_no_reading():
  wall = _arc(2.0, 4.6, 5.4, 2000)
  a = math.radians(5.0)
  stray = np.array([[0.8 * math.cos(a), 0.8 * math.sin(a), 1.0]] * 4)  # four mismatched pixels
  band, _ = ds.band(np.vstack([wall, stray]), np.zeros(2), 0.0, 0.0)
  assert band[_bin(5)] == pytest.approx(2.0)
  band, seen = ds.band(_arc(1.0, 19.9, 20.1, ds.MIN_POINTS - 1), np.zeros(2), 0.0, 0.0)
  assert np.isnan(band[_bin(20)]) and seen[_bin(20)]


def _camera(w=320, h=180):
  """The D435's colour imager as mounted: 1.26 m up, 40 deg down, fovy 42."""
  p = math.radians(40.0)
  cam = {"pos": [0.0, 0.0, 1.26], "forward": [math.cos(p), 0.0, -math.sin(p)],
         "up": [math.sin(p), 0.0, math.cos(p)], "right": [0.0, -1.0, 0.0]}
  f = (h / 2) / math.tan(math.radians(21.0))
  return cam, {"fx": f, "fy": f, "cx": (w - 1) / 2, "cy": (h - 1) / 2}


@pytest.mark.parametrize("kind, wrong", [
  ("depth", lambda z: 0.5 * z),                 # a relative model's depth, off by its scale
  ("affine_depth", lambda z: (z - 0.3) / 1.7),  # ...and by a shift
  ("inv_depth", lambda z: 2.0 / z + 0.1),       # an inverse depth's scale and shift
])
def test_the_floor_fit_finds_the_scale_the_cameras_height_and_pitch_imply(kind, wrong):
  cam, K = _camera()
  zf = ds.floor_depth(cam, K, 320, 180, 0.0)
  assert np.isfinite(zf).all()  # 40 deg down, fovy 42: every pixel is floor
  fitted = ds.floor_fit(wrong(zf), zf, kind, np.random.default_rng(816))
  assert fitted == pytest.approx(zf, rel=1e-6)


def _world(root, models):
  """One place: the colour imager over a floor with a wall 1.5 m ahead, and
  each model's depth the truth's at half scale with its own 1 % noise."""
  import json
  cam, K = _camera()
  xu, yv = ds.rays(K, 320, 180)
  r, up, f = (np.asarray(cam[k]) for k in ("right", "up", "forward"))
  d = xu[..., None] * r + (-yv)[..., None] * up + f
  with np.errstate(divide="ignore", invalid="ignore"):
    floor = np.where(d[..., 2] < 0, 1.26 / -d[..., 2], np.inf)
    wall = np.where(d[..., 0] > 0, 1.5 / d[..., 0], np.inf)
  truth = np.minimum(floor, wall)
  (root / "truth").mkdir(parents=True)
  place = {"name": "p", "yaw": 0.0, "floorZ": 0.0, "pelvis": [0.0, 0.0, 1.0], "case": "plain_wall",
           "dark": False, "views": {"color": cam, "nav": cam}, "d435": cam}
  (root / "truth" / "poses.json").write_text(json.dumps({"places": [place]}))
  (root / "camera.json").write_text(json.dumps({"color": K, "nav": K}))
  offs = np.array([[x, y] for y in (-0.1, 0.0, 0.1) for x in (0.8, 0.9, 1.0)])
  np.savez(root / "truth" / "p.npz", lidar_origin=np.zeros(2), lidar_ranges=np.array([1.5]),
           lidar_angles=np.zeros(1), truth_color=truth, truth_nav=truth, scan_offsets=offs,
           ideal_scan=np.full(len(offs), 1.0), d435_z=np.ones(1), d435_dirs=np.array([[0.0, 0.0, -1.0]]),
           d435_axial=np.ones(1))
  for name in models:
    md = root / "pred" / name
    md.mkdir(parents=True)
    (md / "kind.json").write_text(json.dumps({"kind": "rel_depth"}))
    noise = 1 + 0.01 * np.random.default_rng(list(name.encode())).standard_normal(truth.shape)
    for view in ("color", "nav"):
      np.savez(md / f"p__{view}.npz", depth=(0.5 * truth * noise).astype(np.float32))
  return root / "pred"


def test_a_models_floor_fit_is_the_same_whatever_else_the_run_scores(tmp_path):
  alone = ds.score(tmp_path / "1", _world(tmp_path / "1", ["b"]))["models"]["b+floor"]
  beside = ds.score(tmp_path / "2", _world(tmp_path / "2", ["a", "b"]))["models"]["b+floor"]
  assert alone["color"]["p"]["have"] > 0
  assert alone == beside


def test_coverage_error_and_phantoms_are_counted_on_the_bearings_they_belong_to():
  truth, model = np.full(360, np.nan), np.full(360, np.nan)
  truth[[10, 11, 12]] = [1.0, 2.0, 3.5]   # the last past the 3 m the bars are read within
  model[[10, 12, 50]] = [1.05, 3.4, 2.0]
  seen = np.zeros(360, dtype=bool)
  seen[[10, 11, 12, 50, 51]] = True
  row = ds.compare(model, truth, seen)
  assert (row["n"], row["have"]) == (2, 1) and row["err"] == pytest.approx([0.05])
  # 12, 50 and 51 have no surface within 3 m in the truth; only 50 has one in the model's
  assert (row["quiet"], row["phantom"]) == (3, 1)


def test_the_places_whose_dressing_is_not_the_geometry_are_in_no_pool():
  places = [{"name": "workshop_table", "case": "furniture", "dark": False},
            {"name": "bedroom_bed", "case": "furniture", "dark": False}]
  rows = {p["name"]: {"n": 1} for p in places}
  assert ds.case_rows(rows, places, "furniture") == [rows["bedroom_bed"]]
  assert ds.case_rows(rows, places, "all_lit") == [rows["bedroom_bed"]]


def test_the_runners_pinholes_follow_from_each_cameras_fovy():
  views = {"color": {"fovy": 42.0}, "right": {"fovy": 42.0}, "nav": {"fovy": 41.0}}
  cam = depth_spike.camera_json({"places": [{"name": "a", "case": "furniture", "dark": False, "views": views}]})
  assert cam["color"]["fx"] == pytest.approx(360 / math.tan(math.radians(21.0)))
  assert (cam["color"]["cx"], cam["color"]["cy"]) == (639.5, 359.5)
  assert cam["views"] == ["a__color", "a__right", "a__nav"]
