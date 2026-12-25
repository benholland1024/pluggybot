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
from pluggybot.perception.depth import NOISE_K as PART_NOISE_K, DepthFrame

EYE = (0.08, 0.0, 1.26)


#: The made frames' range noise, sigma = NOISE_K z^2: the part's.
NOISE_K = PART_NOISE_K


def _frame(segments=(), arcs=(), table=None, noise=NOISE_K, seed=0, heading=0.0, lin=0.0):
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
  t = t[keep] + rng.standard_normal(int(keep.sum())) * (noise * zc[keep] ** 2 / (d[keep] @ axis) + lin * t[keep])
  p = o + t[:, None] * d[keep]
  # ...into the body's level frame
  return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]], axis=1)


#: A room's corner 1.2 m to the left and 2.2 m ahead: where the flown frames'
#: walls mostly stood (1.5-2 m off the eye).
ROOM = (((0.4, 1.2), (2.4, 1.2)), ((2.2, -1.2), (2.2, 1.4)))


def _cells(**kw):
  return W.faces(_frame(**kw), EYE)


def test_a_wall_stands_up_and_a_tables_top_and_the_floor_do_not():
  cells = _cells(segments=[((0.5, 1.2), (2.5, 1.2))], table=((1.0, -0.8, 2.0, 0.3), 0.75))
  assert len(cells) > 20
  assert np.all(np.abs(cells.cells[:, 1] - 1.2) < 0.06), "only the wall's cells are faces"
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


def test_the_axes_are_taught_by_a_long_wall_alone():
  wh = W.WallHeading()
  wh.known(0.0, 0.0)
  seen = wh.see(_cells(segments=[((1.5, 0.6), (1.5, -0.6))]), 0.0, 0.2)
  assert seen.why == "short" and wh.axis is None, seen
  assert wh.see(_cells(segments=ROOM), 0.0, 0.4).why == "turned" and wh.axis is not None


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


def test_the_straightness_gate_is_the_parts_noise_not_a_number():
  # ...a straight wall 2.5 m off at the datasheet's 2 % of range: its points
  # lie 4-5 cm off its line. Told that noise it is a wall, read to half a
  # degree; judged by the sim's model it is crooked
  wall = ((2.5, -1.4), (2.5, 1.4))
  pts = _frame(segments=[wall], noise=0.0, lin=0.02, seed=3)
  told = W.runs(W.faces(pts, EYE, noise_k=0.0, noise_frac=0.02))
  assert told and W.judge(told[0], 0.0) == "wall", told[:1]
  assert abs(math.degrees(W.wrap_quarter(told[0].angle - math.pi / 2))) < 0.5
  untold = W.runs(W.faces(pts, EYE))
  assert untold and W.judge(untold[0], 0.0) == "crooked", untold[:1]


def test_a_stepped_face_is_crooked_at_the_parts_noise():
  # ...boxes stood in a row, every other one 2.5 cm back
  steps = [((1.6 + 0.025 * (i % 2), -1.2 + 0.2 * i), (1.6 + 0.025 * (i % 2), -1.0 + 0.2 * i)) for i in range(12)]
  found = W.runs(_cells(segments=steps))
  assert found and W.judge(found[0], 0.0) == "crooked", found[:1]


def _face(deg):
  """A straight face 2 m long, 1.6 m ahead, `deg` off the room's axes."""
  a = math.radians(deg) + math.pi / 2
  return ((1.6 - math.cos(a), -0.3 - math.sin(a)), (1.6 + math.cos(a), -0.3 + math.sin(a)))


def _gap(heading=0.0):
  """A room taught at the start, then a minute with no wall: the gate wide."""
  wh = _taught(heading)
  wh._predict(heading + 1e-3, 60.0)
  assert wh.gate() > math.radians(5.0)
  return wh


def test_walls_that_disagree_in_one_frame_turn_nothing():
  wh = _gap()
  seen = wh.see(_cells(segments=[ROOM[0], _face(4.0)]), 1e-3, 60.2)
  assert seen.why == "disagree" and seen.turn == 0.0, seen


def test_a_face_askew_past_the_widest_gate_is_never_taken():
  wh = _gap()
  wh._predict(2e-3, 6000.0)
  assert wh.gate() == pytest.approx(W.GATE_MAX_RAD)
  assert wh.see(_cells(segments=[_face(20.0)]), 2e-3, 6000.2).why == "off_axis"


def test_a_lone_face_askew_inside_the_gate_turns_the_belief_and_the_walls_doubt_it_back():
  # THE LIMIT: nothing in one frame tells a face askew from the building's
  # own, so seen alone inside an open gate it turns the belief by its angle;
  # the room's walls, all agreeing against it for DOUBT_S, turn it back
  wh = _gap()
  seen = wh.see(_cells(segments=[_face(3.0)]), 1e-3, 60.2)
  assert seen.why == "turned" and math.degrees(seen.turn) == pytest.approx(-3.0, abs=0.5)
  belief, t, back = 1e-3 + seen.turn, 60.2, None
  while t < 60.2 + W.DOUBT_S + 2.0:
    t += 0.2
    seen = wh.see(_cells(segments=ROOM, seed=int(t * 5)), belief, t)
    belief += seen.turn
    if seen.why == "turned":
      back = t - 60.2
      break
    assert seen.why == "off_axis", seen
  assert back is not None and W.DOUBT_S <= back <= W.DOUBT_S + 0.5, back
  assert abs(math.degrees(belief)) < 0.3, "turned back onto the room's axes"
  assert wh.counts["doubted"] == 1
  # ...and kept there as the robot turns on: what the wrong take taught of
  # the gyro's offset is doubted with it, or the walls taken after it lag
  truth = 0.0
  for i in range(150):
    t += 0.2
    turn = math.radians(8.0) * math.sin(t / 3.0) * 0.2
    truth, belief = truth + turn, belief + turn
    belief += wh.see(_cells(segments=ROOM, heading=truth, seed=i), belief, t).turn
  assert abs(math.degrees(belief - truth)) < 0.3


def _doubting(wh, t0, n, drift=math.radians(3.0)):
  """`n` frames of the room from `t0`, 0.2 s apart, the belief `drift` off:
  each refused `off_axis` (the gate narrow after a wall) and doubted."""
  for i in range(n):
    assert _drifted(wh, 0.0, drift, t0 + 0.2 * i).why == "off_axis"


def test_a_doubt_runs_or_it_is_two():
  # ...frames a minute apart never agreed DOUBT_S running
  wh = _taught(0.0)
  _doubting(wh, 0.4, W.DOUBT_FRAMES // 2)
  _doubting(wh, 61.2, W.DOUBT_FRAMES // 2)
  assert "doubted" not in wh.counts and len(wh.doubts) == W.DOUBT_FRAMES // 2


def test_a_doubt_ends_with_the_prediction_it_doubted():
  for end in (lambda wh: wh.known(2.0, 0.0), lambda wh: wh.forget(),
              lambda wh: wh.fixed(2.0, math.radians(3.0), 0.0)):
    wh = _taught(0.0)
    _doubting(wh, 0.4, 5)
    assert wh.doubts
    end(wh)
    assert wh.doubts == []


def test_a_doubt_the_gate_cannot_open_to_is_ended_not_kept():
  # ...a slanted face stood before for minutes, past the widest gate: the
  # frames it is refused in are never kept growing
  wh = _gap()
  wh._predict(2e-3, 6000.0)
  for i in range(300):
    assert wh.see(_cells(segments=[_face(12.0)], seed=i), 2e-3, 6000.2 + 0.2 * i).why == "off_axis"
  assert "doubted" not in wh.counts
  assert len(wh.doubts) <= W.DOUBT_FRAMES + int(W.DOUBT_S / 0.2), len(wh.doubts)


def test_what_the_hold_learns_at_a_rest_comes_off_the_walls_offset():
  # ...the walls had taught the gyro's offset; a rest's hold learns it too,
  # and the next walls, a minute's turning later, are where the belief is
  rate = math.radians(0.04)
  wh = _taught(0.0)
  wh.x[2], wh.P[2, 2] = rate, math.radians(0.002) ** 2
  wh.held(0.0)
  wh.held(rate)
  assert wh.x[2] == pytest.approx(0.0, abs=1e-12)
  turn = math.radians(30.0)
  seen = wh.see(_cells(segments=ROOM, heading=turn, seed=7), turn, 60.2)
  assert seen.why == "turned" and abs(math.degrees(seen.error)) < 0.3, seen
  # ...and a new robot's model is the hold's from its next frame
  wh.forget(parts=True)
  wh.held(2 * rate)
  assert wh.x[2] == 0.0 and wh.hold_bias == 2 * rate


def test_a_fix_that_forgets_the_axes_doubts_the_offset_they_taught():
  wh = _taught(0.0)
  wh.x[2], wh.P[2, 2] = math.radians(0.03), math.radians(0.002) ** 2
  assert not wh.fixed(0.4, math.radians(8.0), 0.0)
  assert wh.P[2, 2] >= W.PRIOR_BIAS ** 2 and not wh.P[2, [0, 1, 3]].any()


def test_a_stand_up_forgets_the_axes_and_a_true_death_the_gyros_offset_too():
  wh = _taught(0.0)
  wh.x[2], wh.P[2, 2] = math.radians(0.03), math.radians(0.002) ** 2
  wh.forget()
  assert wh.axis is None and wh.P[0, 0] == pytest.approx(W.AXES_SD_RAD ** 2)
  assert wh.x[2] == math.radians(0.03), "the robot's own part, kept across a stand-up"
  wh.forget(parts=True)
  assert wh.x[2] == 0.0 and wh.P[2, 2] == pytest.approx(W.PRIOR_BIAS ** 2), "a new robot: the datasheet's"


def test_a_fix_that_agrees_keeps_the_axes_and_one_that_does_not_forgets_them():
  wh = _gap()
  # ...a minute's gyro has turned the belief 1.5 deg: the station says so
  assert wh.fixed(60.0, math.radians(1.5), 0.0)
  assert wh.axis is not None and abs(math.degrees(wh.x[1])) < 0.5
  wh = _taught(0.0)
  # ...0.2 s after a wall, the station says 8 deg: the axes were wrong
  assert not wh.fixed(0.4, math.radians(8.0), 0.0)
  assert wh.axis is None and wh.known_t == 0.4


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
  monkeypatch.setattr(mi.odo.hold, "bias", 1e-4)
  laid = []
  monkeypatch.setattr(mi, "_fold_low", lambda pts: laid.append(("low", mi.pose[2])))
  monkeypatch.setattr(mi, "_fold_map", lambda pts: laid.append(("map", mi.pose[2])))
  mi._layer_step()
  turned = math.remainder(mi.pose[2] - (th + drift), math.tau)
  assert turned == pytest.approx(-drift, abs=math.radians(0.3))
  assert [k for k, _ in laid] == ["low", "map"]
  assert all(h == pytest.approx(mi.pose[2]) for _, h in laid), "laid through the turned heading"
  assert mi.pose[:2] == (x, y), "the heading only"
  # ...its record: a turn of a degree or more a belief event, and every
  # frame's verdict the samples' count
  rec = mi.belief_events[-1]
  assert rec["why"] == "walls" and rec["turnDeg"] == pytest.approx(-2.0, abs=0.3), rec
  assert cams.match_counts.get("walls_turned", 0) >= 1
  assert mi.walls.hold_bias == 1e-4, "what the hold has learnt read each frame"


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
  body = _body("lidar")
  assert body.mission.walls is None
  # ...and its legs' step is as it stood (`StanceOdometry.exact`)
  assert not body.mission.odo.exact


def test_with_no_lidar_the_legs_step_is_exact(cams):
  """The legs' two faults are fixed with no LIDAR only (`StanceOdometry.exact`,
  tests/test_legs_exact.py)."""
  assert cams.mission.odo.exact


def test_a_stand_up_forgets_the_bodys_axes_and_keeps_its_gyro_a_true_death_neither(cams):
  w = cams.mission.walls
  w.x[0], w.taught, w.x[2] = 0.1, True, math.radians(0.03)
  cams.forget_world()
  assert w.axis is None and w.x[2] == math.radians(0.03)
  w.x[0], w.taught = 0.1, True
  cams.forget_world(new_robot=True)
  assert w.axis is None and w.x[2] == 0.0


def test_a_true_death_tells_the_body_a_new_robot_and_a_stand_up_does_not():
  from pluggybot.body import StubBody
  from pluggybot.economy.ledger import Ledger
  from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path
  body = StubBody()
  life = stub_life(body=body)
  life.ledger = Ledger()
  life._forget_world()                      # ...a stand-up's
  assert body.forgot == 1 and body.new_robots == 0
  life._true_death(float(life.data.time))
  assert body.forgot == 2 and body.new_robots == 1


def _fix(cams, monkeypatch, off_deg, ready=None):
  """A station's fix of a belief `off_deg` off, 0.3 m off, the walls having
  taught the axes a minute ago and the gyro carried the heading since;
  `ready` called just before it."""
  from types import SimpleNamespace
  from pluggybot.body import RackPose
  mi, w = cams.mission, cams.mission.walls
  monkeypatch.setitem(mi.stations, "made", (RackPose(2.0, 0.0, math.pi), (0, 1)))
  monkeypatch.setattr(mi, "station", "made")
  t = float(mi.data.time)
  x, y, th = mi.pose
  w.restore_kept(W.WallHeading().kept_state())
  w.known(t - 60.0, th)
  w.x[0], w.P[0, 0], w.taught = W.wrap_quarter(th), 1e-8, True
  w._predict(th + 1e-3, t - 0.2)
  prior = cams._station
  if ready is not None:
    ready()
  # ...the station seen 0.3 m off and turned off_deg where the belief puts it
  return cams._fix_at(SimpleNamespace(x=prior.x + 0.3, y=prior.y, yaw=prior.yaw + math.radians(off_deg)))


def test_a_stations_fix_weighs_the_walls_axes(cams, monkeypatch):
  rec = _fix(cams, monkeypatch, 1.5)
  assert rec is not None and rec["wallAxes"] == "kept" and cams.mission.walls.axis is not None, rec
  rec = _fix(cams, monkeypatch, 15.0)
  assert rec is not None and rec["wallAxes"] == "forgotten" and cams.mission.walls.axis is None, rec


def test_a_fix_counts_the_samples_walls_from_where_they_stood():
  # The walls' verdicts run on through a fix that drops the map (the
  # matcher's start again): a sample after it counts the walls' since,
  # never their whole life's.
  from pluggybot.body import StubBody
  from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path
  life = stub_life(body=StubBody())
  rows = []
  life.on_event.append(rows.append)
  life.body.match_counts = {"walls_turned": 100}
  life._belief_step()                       # ...the first sample's period begun
  at = {"x": 0.0, "y": 0.0, "yawDeg": 0.0}
  life.body.belief_events = [{"seq": 1, "t": 1.0, "why": "fixed", "fixture": "station",
                              "dropped": True, "truth": at, "after": at, "before": at}]
  life._belief_step()
  life.body.match_counts = {"walls_turned": 103}
  life.data.time = life._drift_due
  life._belief_step()
  sample = [r for r in rows if r.get("why") == "sample"]
  assert sample and sample[-1]["matched"] == {"walls_turned": 3}, sample


# ---- the place from walls seen again (#837, round 3's Part 2) ---------------


def _seen_again(cams, monkeypatch, walk_back=10.0, stamp=0.05, copy_m=None, off_m=0.15):
  """The room's wall ahead (`ROOM`'s, 2.2 m off, across the robot's way)
  laid in its map `walk_back` m of walk ago at a place doubted `stamp`, and
  with `copy_m` a copy of it that far beyond; the belief then carried
  `off_m` forward of the truth, the place doubted 0.3 m, and one frame of
  the room fed through the layer. Returns the place before and as the map
  laid the frame, and the true place."""
  mi = cams.mission
  x, y, th = mi.pose
  t = float(mi.data.time)
  mi.walls.restore_kept(W.WallHeading().kept_state())
  mi.walls.known(t - 1.0, th)
  mi.walls.x[0], mi.walls.P[0, 0], mi.walls.taught = W.wrap_quarter(th), 1e-8, True
  g, c, s = mi.grid, math.cos(th), math.sin(th)
  laid = []
  for ahead in (2.2,) + (() if copy_m is None else (2.2 + copy_m,)):
    for v in np.arange(-1.2, 1.4, 0.02):
      cx, cy = g.world_to_cell(x + c * ahead - s * v, y + s * ahead + c * v)
      laid.append((cy, cx))
  for cy, cx in laid:
    g.grid[cy, cx] = 2.0
    mi.wall_walk[cy, cx] = mi.walked_m - walk_back
    mi.place_sd[:, cy, cx] = stamp
  mi.odo.correct(x + off_m * c, y + off_m * s, th)
  mi.walls.place.sd[:], mi.walls.place.last = 0.3, None
  frame = DepthFrame(z=np.zeros((1, 1)), points=_frame(segments=ROOM), self_fraction=0.0)
  monkeypatch.setattr(mi, "latest_depth", lambda: frame)
  monkeypatch.setattr(mi, "_frame_t", t, raising=False)
  monkeypatch.setattr(mi, "_frame_level", True, raising=False)
  monkeypatch.setattr(mi, "_frame_used_t", -math.inf, raising=False)
  at = []
  monkeypatch.setattr(mi, "_fold_low", lambda pts: None)
  monkeypatch.setattr(mi, "_fold_map", lambda pts: at.append(mi.pose))
  before = mi.pose
  try:
    mi._layer_step()
  finally:
    for cy, cx in laid:
      g.grid[cy, cx], mi.wall_walk[cy, cx] = 0.0, -np.inf
      mi.place_sd[:, cy, cx] = np.nan
  after = mi.pose
  mi.odo.correct(x, y, th)
  return before, at[0], after, (x, y, th)


def test_with_no_lidar_a_wall_seen_again_pins_the_place_before_its_points_are_laid(cams, monkeypatch):
  mi = cams.mission
  before, laid, after, true = _seen_again(cams, monkeypatch)
  c, s = math.cos(true[2]), math.sin(true[2])
  off = lambda p: c * (p[0] - true[0]) + s * (p[1] - true[1])   # noqa: E731 -- forward of the truth
  side = lambda p: -s * (p[0] - true[0]) + c * (p[1] - true[1])  # noqa: E731
  assert off(before) == pytest.approx(0.15)
  # ...back to within the map's cell of the wall as laid, across it alone
  assert abs(off(after)) <= 0.035 and side(after) == pytest.approx(0.0, abs=1e-6), (off(after), side(after))
  assert laid == after, "pinned BEFORE the frame was laid"
  rec = mi.belief_events[-1]
  assert rec["why"] == "walls" and rec["pinM"] == pytest.approx(0.15, abs=0.035), rec
  assert mi.walls.counts["pinned"] == 1 and cams.match_counts["walls_pinned"] == 1
  assert mi.walls.place.pins[-1][2] == 0 and mi.walls.place.sd[0] < 0.06, "the place across it as true as the wall"
  *_, stamp, sd, gap = mi.walls.place.pins[-1]
  assert stamp == pytest.approx(0.05) and sd == pytest.approx(0.3), "the wall's stamp, the doubt before"
  assert abs(gap) == pytest.approx(0.15, abs=0.035), "the wall seen off the map's: the robot against its own map"


def test_a_wall_still_laid_never_stamped_or_with_a_copy_inside_the_gate_pins_nothing(cams, monkeypatch):
  for kw, why in (({"walk_back": 0.5}, "fresh"), ({"stamp": np.nan}, "fresh"), ({"copy_m": 0.3}, "ambiguous")):
    before, _, after, _ = _seen_again(cams, monkeypatch, **kw)
    assert after[:2] == before[:2], kw
    assert cams.mission.walls.counts.get(why) == 1, (kw, cams.mission.walls.counts)


def test_a_cell_is_stamped_with_the_places_doubt_as_it_is_laid_and_a_pin_moves_no_stamp(cams):
  """Part 1's share and Part 2's weight read one stamp: the place's doubt as
  a frame laid the cell. A pin lowers the doubt, so the cells laid after it
  carry the lower one, and those laid before keep theirs."""
  mi = cams.mission
  place = mi.walls.place
  try:
    place.sd[:] = (0.2, 0.3)
    mi._fold_map(_frame(segments=ROOM))
    first = np.isfinite(mi.place_sd[0])
    assert first.any() and np.all(mi.place_sd[:, first] == np.array([[0.2], [0.3]], np.float32))
    place.sd[0] = 0.05                      # ...as a pin across the axes' u leaves it
    mi.wall_walk[first] = mi.walked_m - 1.0  # ...marked: a cell the next frame hits loses it
    mi._fold_map(_frame(segments=(((1.5, -1.0), (1.5, 1.0)),)))
    later = np.isfinite(mi.place_sd[0]) & ~first
    assert later.any() and np.all(mi.place_sd[0, later] == np.float32(0.05))
    kept = first & (mi.wall_walk == np.float32(mi.walked_m - 1.0))
    assert kept.any() and np.all(mi.place_sd[0, kept] == np.float32(0.2)), "laid before: kept"
  finally:
    mi.grid.grid[...] = 0.0
    mi.wall_walk[...] = -np.inf
    mi.place_sd[...] = np.nan


def test_the_stamps_ride_the_bodys_save(cams):
  mi = cams.mission
  try:
    mi.place_sd[:, 3, 4] = (0.07, 0.09)
    state, arrays = mi.kept_state()
    arrays = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in arrays.items()}
    mi.place_sd[...] = np.nan
    mi.restore_kept(state, arrays)
    assert tuple(mi.place_sd[:, 3, 4]) == (np.float32(0.07), np.float32(0.09))
    assert np.isnan(mi.place_sd[0, 3, 5])
  finally:
    mi.place_sd[...] = np.nan


# ---- a station's fix moves the map (Part 1) ---------------------------------


def _map_to_fix(cams, monkeypatch):
  """Two walls a column of cells each, 1.5 m either side of the belief: one
  laid at the place's whole doubt at the fix (0.2 m: it moves by the whole
  shift), one at half of it (by half); a low thing and a place beside the
  first. Returns a function laying them, and where it laid them."""
  from pluggybot.mapping.places import Places
  mi, g = cams.mission, cams.mission.grid
  x, y, _ = mi.pose
  tag = 7
  monkeypatch.setattr(mi, "places", Places(ids=(tag,)))
  laid = {}

  def lay():
    mi.forget_map()
    mi.places.forget()
    mi.low[...] = 0.0
    mi.wall_walk[...] = -np.inf
    mi.walls.place.sd[:] = 0.2
    for name, dx, stamp in (("whole", 1.5, 0.2), ("half", -1.5, 0.1)):
      cx, cy = g.world_to_cell(x + dx, y)
      g.grid[cy - 10:cy + 10, cx] = 3.0
      mi.wall_walk[cy - 10:cy + 10, cx] = 7.0
      mi.place_sd[:, cy - 10:cy + 10, cx] = stamp
      laid[name] = (cx, cy)
    cx, cy = laid["whole"]
    mi.low[cy, cx - 1] = 5.0
    mi.places.see(tag, x + 1.4, y, 0.0, 0.0)
    laid["place"] = (x + 1.4, y)
  return lay, laid, tag


def test_a_fix_the_walls_agree_with_moves_the_map_each_cell_by_its_stamps_share(cams, monkeypatch):
  mi, g = cams.mission, cams.mission.grid
  lay, laid, tag = _map_to_fix(cams, monkeypatch)
  monkeypatch.setattr(mi.walls, "fixed", lambda *a: True)   # ...the axes agree (`_fix`'s 1.5 deg)
  try:
    rec = _fix(cams, monkeypatch, 1.5, ready=lay)
    assert rec["map"] == "moved" and not rec["dropped"] and rec["wallAxes"] == "kept", rec
    dx = rec["after"]["x"] - rec["before"]["x"]
    dy = rec["after"]["y"] - rec["before"]["y"]
    assert math.hypot(dx, dy) > 0.2
    # ...its walls half and the whole way: the median between, the most the whole
    assert rec["mapMovedM"][1] == pytest.approx(math.hypot(dx, dy), abs=2e-3), rec["mapMovedM"]
    assert rec["mapMovedM"][0] == pytest.approx(0.75 * math.hypot(dx, dy), abs=2e-3)
    assert rec["mapCells"] == 40, "both walls a cell or more"
    res = g.resolution
    for name, share in (("whole", 1.0), ("half", 0.5)):
      cx, cy = laid[name]
      mx, my = int(np.rint(share * dx / res)), int(np.rint(share * dy / res))
      assert np.all(g.grid[cy - 10 + my:cy + 10 + my, cx + mx] == 3.0), name
      assert np.all(mi.wall_walk[cy - 10 + my:cy + 10 + my, cx + mx] == 7.0), "its walk with it"
      assert (g.grid > 0).sum() == 40, "no wall lost or grown"
      left = W.residual(np.float32(0.2 if name == "whole" else 0.1), share)
      assert mi.place_sd[0, cy + my, cx + mx] == pytest.approx(left), "what is left of its doubt"
    cx, cy = laid["whole"]
    mx, my = int(np.rint(dx / res)), int(np.rint(dy / res))
    assert mi.low[cy + my, cx - 1 + mx] == 5.0, "the planner's layer with it"
    p = mi.places.get(tag)
    assert (p.x, p.y) == pytest.approx((laid["place"][0] + dx, laid["place"][1] + dy), abs=1.5e-3), "the record rounds"
  finally:
    mi.forget_map()
    mi.low[...] = 0.0
    mi.wall_walk[...] = -np.inf
    mi.places.forget()


@pytest.mark.parametrize("why", ["the axes forgotten", "the instrument's switch"])
def test_a_fix_drops_the_map_where_the_axes_are_forgotten(cams, monkeypatch, why):
  mi, g = cams.mission, cams.mission.grid
  lay, laid, tag = _map_to_fix(cams, monkeypatch)
  if why == "the axes forgotten":
    monkeypatch.setattr(mi.walls, "fixed", lambda *a: False)
  else:
    monkeypatch.setattr(mi.walls, "fixed", lambda *a: True)
    monkeypatch.setattr(cams, "move_map_at_fix", False)
  try:
    rec = _fix(cams, monkeypatch, 1.5, ready=lay)
    assert rec["map"] == "dropped" and rec["dropped"], rec
    assert not (g.grid > 0).any() and not np.isfinite(mi.place_sd).any() and mi.places.get(tag) is None
    assert not mi.low.any()
  finally:
    mi.forget_map()
    mi.places.forget()


def test_the_instruments_switch_pins_nothing(cams, monkeypatch):
  monkeypatch.setattr(cams.mission, "pin_walls", False)
  before, _, after, _ = _seen_again(cams, monkeypatch)
  assert after[:2] == before[:2] and cams.mission.walls.counts.get("pinned", 0) == 0, "moved by a turn alone"
