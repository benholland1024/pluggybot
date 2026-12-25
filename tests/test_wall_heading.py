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


#: The made frames' range noise, sigma = NOISE_K z^2: under the part's 0.0036,
#: as their cells RMS 1.2-1.3 cm off a wall 2 m ahead where the flown frames'
#: cells read 0.2-0.6 cm (s_store k1); at this they read like the flown.
NOISE_K = 0.002


def _frame(segments=(), arcs=(), table=None, noise=NOISE_K, seed=0, heading=0.0):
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


#: A room's corner 1.2 m to the left and 2.2 m ahead: where the flown frames'
#: walls mostly stood (1.5-2 m off the eye).
ROOM = (((0.4, 1.2), (2.4, 1.2)), ((2.2, -1.2), (2.2, 1.4)))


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
    wall = ((1.5 - 1.2 * c, -0.2 - 1.2 * s), (1.5 + 1.2 * c, -0.2 + 1.2 * s))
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
  assert slant and W.judge(slant[0], 0.0, math.radians(3.0)) == "off_axis"
  assert W.judge(slant[0], 0.0, math.radians(9.0)) == "wall"


def test_a_frame_with_no_wall_says_so_and_turns_nothing():
  wh = W.WallHeading()
  wh.known(0.0, 0.0)
  seen = wh.see(_cells(), 0.0, 0.2)
  assert seen.why == "no_face" and seen.turn == 0.0 and seen.error is None


def _taught(heading=0.3):
  wh = W.WallHeading()
  wh.known(0.0, heading)
  seen = wh.see(_cells(segments=ROOM, heading=heading), heading, 0.2)
  assert seen.why == "turned" and wh.axis is not None, seen
  return wh


def test_the_axes_are_taught_only_once_the_heading_is_known():
  cells = _cells(segments=ROOM, heading=0.3)
  never = W.WallHeading()
  assert never.see(cells, 0.3, 0.2).why == "no_axes" and never.axis is None
  wh = _taught(0.3)
  assert abs(math.degrees(W.wrap_quarter(wh.axis))) < 0.3, "the room's axes, never told"


def _drifted(wh, heading, drift, t):
  """A frame of the room at `t`, the belief `drift` off a robot facing `heading`."""
  return wh.see(_cells(segments=ROOM, heading=heading, seed=int(t)), heading + drift, t)


def test_a_wall_turns_back_what_the_gyro_turned_the_belief_by():
  wh = _taught(0.3)
  seen = _drifted(wh, 0.3, math.radians(2.0), 60.0)
  assert seen.why == "turned"
  assert abs(math.degrees(seen.error) - 2.0) < 0.3
  assert seen.turn == pytest.approx(-seen.error)


def test_a_wall_further_off_than_the_gyro_could_have_turned_is_refused_and_teaches_nothing():
  wh = _taught(0.3)
  kept = wh.kept_state()
  # ...0.2 s on, 5 deg is no gyro's: furniture askew, a door leaf
  seen = _drifted(wh, 0.3, math.radians(5.0), 0.4)
  assert seen.why == "off_axis" and seen.turn == 0.0
  assert wh.x[0] == kept["x"][0], "the axes untaught by it"


def test_the_gate_widens_while_the_gyro_alone_carries_the_heading():
  wh = _taught(0.0)
  narrow = wh.gate()
  assert narrow == pytest.approx(W.GATE_MIN_RAD)
  wh._predict(math.radians(1.0), 60.2)       # ...a minute walked, no wall
  assert wh.gate() > math.radians(5.0)
  wh._predict(math.radians(2.0), 6000.0)
  assert wh.gate() == pytest.approx(W.GATE_MAX_RAD)


def test_held_still_at_rest_the_gyro_gathers_no_offset():
  wh = _taught(0.0)
  P = wh.P.copy()
  wh._predict(0.0, 3600.2)                    # ...an hour on the charger, the hold still
  assert wh.P[1, 1] == pytest.approx(P[1, 1]), "no time of drift where the belief never turned"


def test_walls_teach_the_gyros_offset_and_it_carries_the_heading_between_walls():
  wh = W.WallHeading()
  wh.known(0.0, 0.0)
  rate = math.radians(0.04)                   # the belief turning off the truth, rad/s
  for i in range(1, 61):
    # ...a robot facing the room square, its belief as the last wall left it
    # and turned off since by the gyro's offset
    seen = wh.see(_cells(segments=ROOM, seed=i), wh.last[0] + rate * 2.0, 2.0 * i)
    assert seen.why == "turned", (i, seen)
  assert math.degrees(wh.x[2]) == pytest.approx(0.04, rel=0.2), "the gyro's offset, from walls alone"
  # ...then a minute with no wall: the next wall finds the belief where the model carried it
  far = wh.last[0] + rate * 60.0
  wh._predict(far, 180.0)
  assert abs(math.degrees(wh.x[1]) - 0.04 * 60.0) < 0.5


def test_the_axes_and_the_model_ride_a_save():
  wh = _taught(0.2)
  _drifted(wh, 0.2, math.radians(0.5), 30.0)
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
  t = float(mi.data.time)
  # ...the room's axes taught a minute ago, the gyro since turning the belief 2 deg
  mi.walls.restore_kept(W.WallHeading().kept_state())
  mi.walls.known(t - 60.0, th)
  mi.walls.x[0], mi.walls.P[0, 0], mi.walls.taught = W.wrap_quarter(th), 1e-8, True
  drift = math.radians(2.0)
  mi.odo.correct(x, y, th + drift)
  frame = DepthFrame(z=np.zeros((1, 1)), points=_frame(segments=ROOM), self_fraction=0.0)
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  monkeypatch.setattr(mi, "_frame_t", t, raising=False)
  monkeypatch.setattr(mi, "_frame_level", True, raising=False)
  laid = []
  monkeypatch.setattr(mi, "_fold_low", lambda pts: laid.append(("low", mi.pose[2])))
  monkeypatch.setattr(mi, "_fold_map", lambda pts: laid.append(("map", mi.pose[2])))
  mi._layer_step()
  turned = math.remainder(mi.pose[2] - (th + drift), math.tau)
  assert turned == pytest.approx(-drift, abs=math.radians(0.3))
  assert [k for k, _ in laid] == ["low", "map"]
  assert all(h == pytest.approx(mi.pose[2]) for _, h in laid), "laid through the turned heading"
  assert mi.pose[:2] == (x, y), "the heading only"


def test_a_start_is_a_known_heading_and_the_walls_ride_the_bodys_save(cams):
  mi = cams.mission
  cams.start_at(0.0, 0.0, 0.5)
  assert mi.walls.known_t == pytest.approx(float(mi.data.time))
  mi.walls.x[0], mi.walls.taught = 0.1, True
  state, arrays = mi.kept_state()
  assert state["wallHeading"]["x"][0] == 0.1
  mi.walls.restore_kept(W.WallHeading().kept_state())
  mi.restore_kept(state, arrays)
  assert mi.walls.axis == 0.1


def test_with_the_lidar_no_wall_turns_anything():
  assert _body("lidar").mission.walls is None
