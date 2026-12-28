"""The D435's error as a setting of the camera (#837's B52; `perception.depth.
Unit`, `PRESETS`; docs/SimNotes.md, "The D435 at its datasheet's error"):
the part as built by default, to the bit; the datasheet's bounds named by one
preset; the stack told the per-ray figure and never the unit's bias. Each
rule pinned with a standing robot and a frame or a direct call."""

import inspect
import sys

from pathlib import Path

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.scan import HeadScan
from pluggybot.perception import depth
from pluggybot.perception.depth import NOISE_K, PRESETS, DepthCamera, Unit
from pluggybot.robot import FIRST, SECOND

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

W0 = {"waist_yaw": 0.0}
#: A wall across the D435's view, its face 2.3 m ahead of the pelvis: the
#: camera, 40 deg down, meets it about 2 m along its axis.
WALL = '<geom name="wall" type="box" pos="2.4 0 1.0" size="0.1 3.0 1.0"/>'


def _world(scenery: str = WALL):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN, scenery=scenery))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return model, data


@pytest.fixture(scope="module")
def wall():
  model, data = _world()
  clean = DepthCamera(model, noise_k=0.0, dropout=0.0).frame(data, W0).z.reshape(-1)
  return model, data, clean


def _wall_at_2m(clean):
  near = np.isfinite(clean) & (np.abs(clean - 2.0) < 0.05)
  assert near.sum() > 100, near.sum()
  return near


@pytest.mark.parametrize("sign", (1, -1))
def test_a_flat_wall_at_2_m_reads_2_percent_long_or_short_by_the_bias(wall, sign):
  """The sheet's Z-accuracy is a BIAS, a constant disparity error: every
  reading z + bias_k z^2, so at +2 % (bias_k 0.01) a wall 2 m off reads
  2.04 m, at -2 % 1.96, and each point lies along its own ray."""
  model, data, clean = wall
  unit = Unit(noise_k=0.0, bias_k=sign * depth.SHEET_BIAS_K, dropout=0.0)
  got = DepthCamera(model, unit=unit).frame(data, W0).z.reshape(-1)
  near = _wall_at_2m(clean)
  want = clean[near] + sign * 0.01 * clean[near] ** 2
  assert np.allclose(got[near], want, atol=1e-9)
  at2 = np.abs(clean - 2.0) < 0.002                     # 2 m to 2 mm: 4 cm long or short
  assert at2.sum() > 10 and np.allclose((got - clean)[at2], sign * 0.04, atol=2e-4), got[at2]


def test_the_datasheet_presets_per_ray_sigma_at_2_m_is_40_mm_and_1_percent_of_it_afresh(wall):
  """The sheet's RMS error (2 % at 2 m: 40 mm) is the per-ray error about
  the surface in one frame; its temporal noise (1 %) is the share drawn
  afresh each frame, and the rest is the unit's own at each pixel, frame
  after frame. Over z^2 against the clean frame, bias taken off: 0.01 in a
  frame, 0.005 x sqrt 2 between two."""
  model, data, clean = wall
  unit = PRESETS["datasheet"].first
  cam = DepthCamera(model, unit=unit, seed=3)
  a, b = (cam.frame(data, W0).z.reshape(-1) for _ in range(2))
  ok = np.isfinite(clean) & np.isfinite(a) & np.isfinite(b) & (clean > 1.0)
  z2 = clean[ok] ** 2
  ra = (a[ok] - clean[ok]) / z2 - unit.bias_k
  rb = (b[ok] - clean[ok]) / z2 - unit.bias_k
  assert ok.sum() > 2000
  assert abs(ra.std() / 0.01 - 1.0) < 0.05, ra.std()
  assert abs(ra.std() * 4.0 - 0.040) < 0.002          # at 2 m: 40 mm
  assert abs((ra - rb).std() / (0.005 * np.sqrt(2.0)) - 1.0) < 0.05, (ra - rb).std()
  assert abs(np.mean(ra)) < 0.001                      # no bias left over


def test_the_part_as_built_draws_todays_frames_to_the_bit(wall):
  """The default camera is the part, drawn as before the setting: the clean
  frame, then from the camera's own stream one normal draw a pixel times
  `NOISE_K` z^2, then one uniform draw a pixel for its 1 % dropout -- the
  same draws from the same seed, three frames running."""
  model, data, clean = wall
  cam = DepthCamera(model, seed=11)
  rng = np.random.default_rng(11)
  for _ in range(3):
    got = cam.frame(data, W0).z.reshape(-1)
    z = clean + rng.normal(0.0, 1.0, clean.size) * NOISE_K * np.square(np.nan_to_num(clean))
    z = np.where(rng.random(clean.size) < depth.DROPOUT, np.nan, z)
    assert np.array_equal(got, z, equal_nan=True)
  assert cam.unit == depth.PART and cam._fixed is None


def test_the_stack_is_told_the_per_ray_figure_and_never_the_bias():
  """A robot is configured from the sheet: its gates read the noise's bound
  (`DepthCamera.noise_k`, what every gate stated in sigmas reads), never its
  own unit's bias; `untold` draws the sheet's and tells the part's."""
  model, _ = _world("")
  sheet = DepthCamera(model, unit=PRESETS["datasheet"].first)
  assert sheet.noise_k == depth.SHEET_K and not hasattr(sheet, "bias_k")
  untold = DepthCamera(model, unit=PRESETS["untold"].first)
  assert untold.noise_k == NOISE_K and untold.unit.noise_k == depth.SHEET_K
  with pytest.raises(ValueError):
    DepthCamera(model, noise_k=0.0, unit=depth.PART)


def test_the_presets_say_the_sheet_and_two_robots_are_two_units():
  """`datasheet`: 2 % at 2 m of RMS error, 1 % of it afresh, a 2 % bias,
  99 % fill; the second robot's bias the other sign. Each arm's unit by
  name, and an instrument whose flier is the second robot gives it the
  preset's first."""
  ds = PRESETS["datasheet"]
  for u, sign in ((ds.first, 1), (ds.second, -1)):
    assert (u.noise_k * 4, u.afresh * 4, u.bias_k * 4, u.dropout, u.told) == (
      pytest.approx(0.04), pytest.approx(0.02), pytest.approx(sign * 0.04), 0.01, u.noise_k)
  assert ds.of(FIRST) is ds.first and ds.of(SECOND) is ds.second
  assert ds.swapped().of(FIRST) is ds.second
  assert PRESETS["part"].first == PRESETS["part"].second == depth.PART
  assert PRESETS["noise"].first.bias_k == 0.0 and PRESETS["noise"].first.noise_k == depth.SHEET_K
  assert PRESETS["bias+"].first.noise_k == NOISE_K and PRESETS["bias+"].first.bias_k > 0
  assert PRESETS["bias-"].first.bias_k < 0 < PRESETS["bias-"].second.bias_k
  assert PRESETS["datasheet-"].first.bias_k < 0
  assert ds.numbers()["first"] == {"noiseK": 0.01, "temporalK": 0.005, "fixedK": 0.00866,
                                   "biasK": 0.01, "toldK": 0.01, "dropout": 0.01}


@pytest.mark.parametrize("name, share", (("flat+", 0.02), ("flat-", -0.02)))
def test_the_flat_presets_read_2_percent_off_at_1_m_and_at_2_m(wall, name, share):
  """The other shape the sheet's Z-accuracy allows (`Unit.scale`): the same
  share of the distance at every distance, 2 cm at 1 m where a disparity
  bias of the sheet's is 1 cm. Read off the preset's own unit, its noise off."""
  import dataclasses
  model, data, clean = wall
  unit = dataclasses.replace(PRESETS[name].first, noise_k=0.0, temporal_k=None, dropout=0.0)
  got = DepthCamera(model, unit=unit).frame(data, W0).z.reshape(-1)
  # ...the wall 2 m off, and the floor and the wall nearer in
  for at, tol in ((1.6, 0.02), (2.0, 0.02)):
    near = np.abs(clean - at) < tol
    assert near.sum() > 10 and np.allclose((got - clean)[near], share * clean[near], atol=1e-9)
  z = np.array([1.0, 2.0])
  cam = DepthCamera(model, unit=unit)
  cam._axial = np.ones(2)
  read, _ = cam._cloud(z, np.random.default_rng(0), np.zeros(3), np.eye(3)[:2])
  assert np.allclose(read - z, share * z, atol=1e-12)


def test_the_flat_presets_are_the_sheets_noise_told_the_sheet_and_never_the_share():
  """What the stack is told is the noise's bound alone; the second robot's
  unit is off the other way; the trace's head says the share."""
  for name, sign in (("flat+", 1), ("flat-", -1)):
    p = PRESETS[name]
    for u, s in ((p.first, sign), (p.second, -sign)):
      assert u.scale == pytest.approx(s * 0.02) and u.bias_k == 0.0
      assert (u.noise_k, u.afresh, u.told, u.dropout) == (0.01, 0.005, 0.01, 0.01)
      assert u.numbers()["scale"] == u.scale
  model, _ = _world("")
  cam = DepthCamera(model, unit=PRESETS["flat+"].first)
  assert cam.noise_k == depth.SHEET_K and not hasattr(cam, "scale")


@pytest.mark.parametrize("name", sorted(set(PRESETS) - {"flat+", "flat-"}))
def test_a_unit_with_no_share_draws_as_before_the_setting_and_says_none(wall, name):
  """Every preset that stood before the flat ones, to the bit: the bias, one
  normal draw a pixel, the unit's own pattern, one uniform draw; and its
  numbers, the first row of every kept trace, name no share."""
  model, data, clean = wall
  unit = PRESETS[name].first
  cam = DepthCamera(model, unit=unit, seed=11)
  rng, zz = np.random.default_rng(11), np.square(np.nan_to_num(clean))
  for _ in range(2):
    got = cam.frame(data, W0).z.reshape(-1)
    z = clean + unit.bias_k * zz if unit.bias_k else clean
    z = z + rng.normal(0.0, 1.0, clean.size) * unit.afresh * zz
    if cam._fixed is not None:
      z = z + cam._fixed * zz
    z = np.where(rng.random(clean.size) < unit.dropout, np.nan, z)
    assert np.array_equal(got, z, equal_nan=True)
  assert unit.scale == 0.0 and "scale" not in unit.numbers()


def test_every_depth_camera_the_body_builds_takes_its_unit():
  """The navigation camera, a hand's watched look, `measure`'s pictures and
  the ground's scan: each the robot's unit, the preset's by its number."""
  model, data = _world("")
  body = body_for(model, data, noise="unit", d435=PRESETS["datasheet"])
  unit = PRESETS["datasheet"].first
  assert body.mission.d435 == unit and body.mission.depth.unit == unit
  body.depth_watched(40, 24)
  assert body._depth_watch[1].unit == unit
  next(body.depth_pictures(60, 35, 0.2))
  assert body._depth[1].unit == unit
  assert HeadScan(model, data, unit=unit).cam.unit == unit
  assert body_for(model, data, noise="unit").mission.d435 == depth.PART


def test_a_units_pixel_pattern_comes_back_off_its_seed_as_a_body_is_built_again():
  """A restore builds its bodies afresh, keyed as before (`continuation`):
  the unit's own error at each pixel is drawn off the camera's seed alone,
  never off the stream a save carries, so it comes back the same -- and the
  bias is the unit's, a setting. Each camera of one robot has a pattern of
  its own (their seeds differ); the bias is one."""
  model, data = _world("")
  a = body_for(model, data, noise="unit", d435=PRESETS["noise"]).mission.depth
  a.frame(data, W0)
  b = body_for(model, data, noise="unit", d435=PRESETS["noise"]).mission.depth
  assert a._fixed is not None and np.array_equal(a._fixed, b._fixed)
  other = DepthCamera(model, unit=PRESETS["noise"].first, seed=1)
  assert not np.array_equal(other._fixed, a._fixed)


def test_each_instrument_takes_the_preset_by_one_flag_and_names_its_traces(tmp_path, monkeypatch):
  """`--d435` on the three instruments, the part unless named; a trace of
  another preset is named so, never over the part's."""
  import long_flight as lf
  import pair_scenes as ps
  import stack_routes as sr
  from pluggybot import batch
  monkeypatch.setattr(batch, "watched", lambda: None)
  got = []
  for mod, argv in ((lf, ["long_flight.py", "--k", "0"]), (sr, ["stack_routes.py", "--route", "l_mall"]),
                    (ps, ["pair_scenes.py", "--scene", "head_on_hall", "--arm", "cameras"])):
    assert inspect.signature(mod.fly).parameters["d435"].default == "part"
    for extra in ([], ["--d435", "datasheet"]):
      monkeypatch.setattr(mod, "_job", lambda j: got.append(j[-1]))
      monkeypatch.setattr(sys, "argv", argv + ["--out", str(tmp_path)] + extra)
      mod.main()
  assert got == ["part", "datasheet"] * 3
  assert sr.trace_path(tmp_path, "d_garden", "cameras", 0, "cameras", "datasheet").name == \
    "d_garden.cameras.0.cameras.d435-datasheet.trace.jsonl.gz"
  assert sr.trace_path(tmp_path, "d_garden", "cameras", 0).name == "d_garden.cameras.0.trace.jsonl.gz"
  assert sr.d435_units("bias+", flier=2).of(SECOND).bias_k > 0


def test_a_folder_of_two_presets_is_refused_never_scored_as_one_arm(tmp_path):
  """Flights of one route, draw and arm at two D435 presets key alike, so an
  `--out` holding both is refused by either scorer; scored apart, a row says
  its preset (none for the part, as before the setting)."""
  import gzip
  import json
  import pair_scenes as ps
  import stack_routes as sr

  def trace(preset):
    r = sr.ROUTES["d_garden"]
    with gzip.open(sr.trace_path(tmp_path, "d_garden", "cameras", 0, "cameras", preset), "wt") as f:
      f.write(json.dumps({"head": {"route": "d_garden", "kind": r.kind, "robot": r.robot, "arm": "cameras", "k": 0,
                                   "commit": "x", "end": r.end, "tolM": r.tol_m, "head": "cameras",
                                   "d435": sr.d435_units(preset).numbers()}}) + "\n")
      f.write(json.dumps({"s": [0.0, *r.start[:2], 0.0, *r.start[:2], 0.0, 0, 0]}) + "\n")
      f.write(json.dumps({"s": [1.0, *r.end, 0.0, *r.end, 0.0, 0, 0]}) + "\n")
      f.write(json.dumps({"end": {"result": True, "simS": 1.0, "wallS": 1.0}}) + "\n")
  trace("part")
  trace("datasheet")
  with pytest.raises(SystemExit, match="2 D435 presets"):
    sr.score(tmp_path)
  with pytest.raises(SystemExit, match="2 D435 presets"):
    ps.sr.refuse_mixed_presets(tmp_path, [{"d435": "datasheet"}, {}])
  sr.trace_path(tmp_path, "d_garden", "cameras", 0, "cameras").unlink()
  sr.score(tmp_path)
  assert json.loads((tmp_path / "score_dev.jsonl").read_text())["d435"] == "datasheet"


class _Built(Exception):
  """The body's builder was reached: its arguments."""


def _asked(monkeypatch, fly) -> dict:
  """What `fly` hands the body's builder, over a world of nothing."""
  import pluggybot.body as pb
  bare = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")

  def built(model, data, **kw):
    raise _Built(kw)
  monkeypatch.setattr(pb, "body_for", built)
  with pytest.raises(_Built) as e:
    fly(bare)
  return e.value.args[0]


@pytest.mark.parametrize("preset", ["part", "datasheet"])
def test_the_hand_jobs_and_the_checks_fly_the_preset_they_name_and_nothing_unless_named(monkeypatch, tmp_path, preset):
  """`solve.py --d435` and `hands_check.py --d435` (C101): the body is built
  on the preset's units; the part asks for nothing, as before the switch."""
  import types
  import solve
  from pluggybot.evaluation import counter, hands_check
  want = None if preset == "part" else PRESETS[preset]

  def job(bare):
    monkeypatch.setattr(solve, "world_spec", lambda *a, **kw: types.SimpleNamespace(compile=lambda: bare))
    solve.hand_life(str(tmp_path), "station", sensors="cameras", head="cameras", d435=preset)

  def check(bare):
    monkeypatch.setattr(counter, "model_of", lambda so, head: bare)
    hands_check.fly("drawer", 0, head="cameras", d435=preset)
  for fly in (job, check):
    asked = _asked(monkeypatch, fly)
    assert asked["sensors"] == "cameras" and asked.get("d435") is want
    assert ("d435" in asked) is (want is not None)
  assert solve._specs(types.SimpleNamespace(feature="door", start="store", noise=None, sensors="cameras", head="cameras",
                                            d435=preset, draw=3, n=1, held_out=None, seed=None))[0][-1] == preset
