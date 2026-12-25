"""With no LIDAR the D435's walls hold the heading (#837, lane C;
`mapping/walls.py`, `HumanoidMission._walls_turn`): a straight run of a
vertical face, square to the building's axes, says how far the gyro has
turned the belief. Each rule pinned as cheaply as it fails for the right
reason: made-up frames, cast as the part sees, read by a direct call; one
body on a bare floor where the claim is about its wiring.
docs/SimNotes.md, "The heading from the walls", has the story."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.mapping import walls as W
from pluggybot.perception.depth import DepthFrame

EYE = (0.08, 0.0, 1.26)


def _frame(segments=(), arcs=(), table=None, noise=0.0036, seed=0, heading=0.0):
  """A levelled D435 frame as its 120 x 70 rays see a room: from its eye,
  pitched 40 deg down over 87 x 58 deg, to 3 m along its axis, the range's
  noise `noise` z^2 along each ray. `segments` are walls ((x0, y0), (x1,
  y1)) and `arcs` round ones ((cx, cy), r, a0, a1), 2.5 m high, and `table`
  a top ((x0, y0, x1, y1), z), all in a room the robot faces `heading` in
  (rad): the frame is the room turned by -heading."""
  az = np.radians(np.linspace(-43.5, 43.5, 120))
  el = np.radians(np.linspace(-69.0, -11.0, 70))
  A, E = np.meshgrid(az, el)
  d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1).reshape(-1, 3)
  c, s = math.cos(heading), math.sin(heading)
  d[:, 0], d[:, 1] = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
  o = np.array([c * EYE[0], s * EYE[0], EYE[2]])
  t = np.full(len(d), np.inf)
  down = d[:, 2] < 0
  t[down] = -o[2] / d[down, 2]
  for (x0, y0), (x1, y1) in segments:
    ex, ey = x1 - x0, y1 - y0
    den = d[:, 0] * ey - d[:, 1] * ex
    with np.errstate(divide="ignore", invalid="ignore"):
      tt = ((x0 - o[0]) * ey - (y0 - o[1]) * ex) / den
      u = ((x0 - o[0]) * d[:, 1] - (y0 - o[1]) * d[:, 0]) / den
    z = o[2] + tt * d[:, 2]
    ok = (tt > 0) & (u >= 0) & (u <= 1) & (z >= 0) & (z <= 2.5)
    t = np.where(ok & (tt < t), tt, t)
  for (cx, cy), r, a0, a1 in arcs:
    for _ in range(1):
      px, py = o[0] - cx, o[1] - cy
      b = d[:, 0] * px + d[:, 1] * py
      aa = d[:, 0] ** 2 + d[:, 1] ** 2
      disc = b * b - aa * (px * px + py * py - r * r)
      with np.errstate(invalid="ignore"):
        tt = (-b + np.sqrt(disc)) / aa
      hx, hy = o[0] + tt * d[:, 0] - cx, o[1] + tt * d[:, 1] - cy
      ang = np.arctan2(hy, hx)
      z = o[2] + tt * d[:, 2]
      ok = (disc > 0) & (tt > 0) & (ang >= a0) & (ang <= a1) & (z >= 0) & (z <= 2.5)
      t = np.where(ok & (tt < t), tt, t)
  if table is not None:
    (x0, y0, x1, y1), zt = table
    with np.errstate(divide="ignore"):
      tt = (zt - o[2]) / d[:, 2]
    hx, hy = o[0] + tt * d[:, 0], o[1] + tt * d[:, 1]
    ok = down & (tt > 0) & (hx >= x0) & (hx <= x1) & (hy >= y0) & (hy <= y1)
    t = np.where(ok & (tt < t), tt, t)
  axis = np.array([c * math.cos(math.radians(40)), s * math.cos(math.radians(40)), -math.sin(math.radians(40))])
  zc = t * (d @ axis)
  keep = np.isfinite(t) & (zc >= 0.28) & (zc <= 3.0)
  rng = np.random.default_rng(seed)
  t = t[keep] + rng.standard_normal(int(keep.sum())) * noise * zc[keep] ** 2 / (d[keep] @ axis)
  p = o + t[:, None] * d[keep]
  # ...into the body's level frame
  return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]], axis=1)


ROOM = (((0.5, 1.4), (3.2, 1.4)), ((3.0, -1.5), (3.0, 1.5)))


def _cells(**kw):
  return W.faces(_frame(**kw), EYE[:2])


def test_a_wall_stands_up_and_a_tables_top_and_the_floor_do_not():
  cells = _cells(segments=[((0.5, 1.2), (2.5, 1.2))], table=((1.0, -0.8, 2.0, 0.3), 0.75))
  assert len(cells) > 20
  assert np.all(np.abs(cells[:, 1] - 1.2) < 0.06), "only the wall's cells are faces"
  assert not len(_cells(table=((1.0, -0.8, 2.0, 0.3), 0.75))), "a top and the floor stand up nowhere"


def test_a_straight_wall_reads_its_direction_to_a_fraction_of_a_degree():
  for deg in (0.0, 25.0, -40.0):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    wall = ((1.6 - 1.5 * c, -0.2 - 1.5 * s), (1.6 + 1.5 * c, -0.2 + 1.5 * s))
    found = W.runs(_cells(segments=[wall], seed=int(deg) + 50))
    assert found, deg
    best = found[0]
    assert abs(math.degrees(W.wrap_quarter(best.angle - a))) < 0.3, (deg, math.degrees(best.angle))
    assert W.judge(best, a) == "wall"


def test_a_short_wall_a_round_wall_and_one_off_the_axes_are_no_evidence():
  short = W.runs(_cells(segments=[((1.5, 0.6), (2.0, 0.6))]))
  assert short and all(W.judge(r, 0.0) == "short" for r in short)
  # ...a round room's wall 2.5 m across, every bit of it near an axis somewhere
  bowed = W.runs(_cells(arcs=[((0.0, 0.0), 2.5, -0.9, 0.9)]))
  assert bowed and all(W.judge(r, 0.0, W.GATE_MAX_RAD) in ("crooked", "short") for r in bowed)
  assert any(W.judge(r, 0.0, W.GATE_MAX_RAD) == "crooked" for r in bowed)
  a = math.radians(8.0)
  slant = W.runs(_cells(segments=[((1.0, 1.2 - math.tan(a)), (3.0, 1.2 + math.tan(a)))]))
  assert slant and W.judge(slant[0], 0.0, W.GATE_RAD) == "off_axis"
  assert W.judge(slant[0], 0.0, math.radians(9.0)) == "wall"


def test_a_frame_with_no_wall_says_so_and_turns_nothing():
  wh = W.WallHeading()
  wh.known(0.0)
  seen = wh.see(_cells(), 0.0, 0.2)
  assert seen.why == "no_face" and seen.turn == 0.0 and seen.error is None


def _learnt(heading=0.3):
  wh = W.WallHeading()
  wh.known(0.0)
  cells = _cells(segments=ROOM, heading=heading)
  for i in range(W.LEARN_FRAMES):
    seen = wh.see(cells, heading, 0.2 * i)
  assert seen.why == "learnt", seen
  return wh


def test_the_axes_are_learnt_from_frames_seen_where_the_heading_is_known_and_only_there():
  wh = _learnt()
  assert abs(math.degrees(W.wrap_quarter(wh.axis))) < 0.3
  late = W.WallHeading()
  late.known(0.0)
  cells = _cells(segments=ROOM, heading=0.3)
  for i in range(W.LEARN_FRAMES + 2):
    seen = late.see(cells, 0.3, W.LEARN_S + 0.1 + 0.2 * i)
  assert seen.why == "no_axes" and late.axis is None
  never = W.WallHeading()
  assert never.see(cells, 0.3, 0.2).why == "no_axes"


def test_frames_that_disagree_teach_no_axes():
  wh = W.WallHeading()
  wh.known(0.0)
  a = _cells(segments=ROOM)
  b = _cells(segments=ROOM, heading=math.radians(2.0))
  whys = [wh.see(a if i % 2 else b, 0.0, 0.2 * i).why for i in range(2 * W.LEARN_FRAMES)]
  assert set(whys) == {"learning"} and wh.axis is None


def test_a_wall_turns_a_drifted_heading_back_by_its_gain():
  wh = _learnt(heading=0.3)
  cells = _cells(segments=ROOM, heading=0.3, seed=9)
  seen = wh.see(cells, 0.3 + math.radians(2.0), 1.2)
  assert seen.why == "turned"
  assert abs(math.degrees(seen.error) - 2.0) < 0.3
  assert seen.turn == pytest.approx(-W.GAIN * seen.error)


def test_the_gate_widens_while_the_gyro_alone_carries_the_heading():
  wh = _learnt(heading=0.0)
  t0 = wh.took_t
  assert wh.gate(t0) == pytest.approx(W.GATE_RAD)
  assert wh.gate(t0 + 60.0) == pytest.approx(W.GATE_RAD + 60.0 * W.GATE_RATE)
  assert wh.gate(t0 + 1e4) == pytest.approx(W.GATE_MAX_RAD)
  off = math.radians(5.0)
  cells = _cells(segments=ROOM)
  assert wh.see(cells, off, t0 + 0.2).why == "off_axis"
  seen = wh.see(cells, off, t0 + 60.0)
  assert seen.why == "turned" and seen.turn < 0
  # ...and a frame it took narrows it again
  assert wh.gate(t0 + 60.0) == pytest.approx(W.GATE_RAD)


def test_the_axes_and_the_gate_ride_a_save():
  wh = _learnt(heading=0.2)
  wh.see(_cells(segments=ROOM, heading=0.2), 0.2, 30.0)
  back = W.WallHeading()
  back.restore_kept(wh.kept_state())
  assert back.kept_state() == wh.kept_state()
  cells = _cells(segments=ROOM, heading=0.2, seed=4)
  assert back.see(cells, 0.21, 31.0) == wh.see(cells, 0.21, 31.0)


# ---- the wiring, on a body on a bare floor ----------------------------------


def _body(sensors: str):
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data, noise="walls", sensors=sensors)


@pytest.fixture(scope="module")
def cams():
  return _body("cameras")


def test_with_no_lidar_a_frames_walls_turn_the_heading_before_its_points_are_laid(cams, monkeypatch):
  mi = cams.mission
  x, y, th = mi.pose
  mi.walls.restore_kept(W.WallHeading().kept_state())
  mi.walls.axis, mi.walls.took_t = W.wrap_quarter(th), float(mi.data.time)
  drift = math.radians(2.0)
  mi.odo.correct(x, y, th + drift)
  frame = DepthFrame(z=np.zeros((1, 1)), points=_frame(segments=ROOM), self_fraction=0.0)
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  monkeypatch.setattr(mi, "_frame_t", float(mi.data.time) + 1.0, raising=False)
  monkeypatch.setattr(mi, "_frame_level", True, raising=False)
  laid = []
  monkeypatch.setattr(mi, "_fold_low", lambda pts: laid.append(("low", mi.pose[2])))
  monkeypatch.setattr(mi, "_fold_map", lambda pts: laid.append(("map", mi.pose[2])))
  mi._layer_step()
  turned = math.remainder(mi.pose[2] - (th + drift), math.tau)
  assert turned == pytest.approx(-W.GAIN * drift, abs=math.radians(0.15))
  assert [k for k, _ in laid] == ["low", "map"]
  assert all(h == pytest.approx(mi.pose[2]) for _, h in laid), "laid through the turned heading"
  assert mi.pose[:2] == (x, y), "the heading only"


def test_a_start_is_a_known_heading_and_the_walls_ride_the_bodys_save(cams):
  mi = cams.mission
  cams.start_at(0.0, 0.0, 0.5)
  assert mi.walls.known_t == pytest.approx(float(mi.data.time))
  mi.walls.axis = 0.1
  state, arrays = mi.kept_state()
  assert state["wallHeading"]["axis"] == 0.1
  mi.walls.axis = None
  mi.restore_kept(state, arrays)
  assert mi.walls.axis == 0.1


def test_with_the_lidar_no_wall_turns_anything():
  assert _body("lidar").mission.walls is None
