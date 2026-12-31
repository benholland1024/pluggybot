"""With no LIDAR the walls hold a robot's HEADING while it stands, as they do
where a step is booked (#837, lane D; `HumanoidMission._walls_turn` at
`_hold_step`'s look): its gyro's offset ran on for as long as a hand worked,
12 deg off in four minutes, and the first look booked after it turned the
belief back in one jump, which emptied its floor's memory. One body on a bare
floor, a made-up frame put where the near field leaves one, its gyro's run-on
put into its heading by hand. docs/SimNotes.md, "The heading held while it
stands", has the story."""

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid import mission as ms
from pluggybot.mapping import placing
from pluggybot.mapping import walls as W
from pluggybot.perception import imu
from pluggybot.perception.depth import DepthFrame
from pluggybot.perception.peers import PeerTrack
from test_wall_heading import _body, _frame

#: A wall a metre ahead, square to the room; one 3 deg off it; and no wall.
WALL = _frame(segments=(((1.0, -1.2), (1.0, 1.2)),), noise=0.0)
ASKEW = _frame(segments=(((1.0 - 1.2 * math.sin(math.radians(3.0)), -1.2), (1.0 + 1.2 * math.sin(math.radians(3.0)), 1.2)),), noise=0.0)
NONE = _frame(segments=(), noise=0.0)


@pytest.fixture(scope="module")
def cams():
  return _body("cameras")


@pytest.fixture
def stood(cams):
  """`cams` at (0, 0) facing 0 along the room's axes, which its walls have
  taught, its last step asked and its heading last known at 9 s; and `look(t,
  points, ran)`: a frame of these taken at `t`, its gyro having turned the
  belief `ran` deg since the last, and the body's next step: how far off its
  heading is after it, deg."""
  mi = cams.mission
  was = float(mi.data.time)
  cams.start_at(0.0, 0.0, 0.0)
  mi.odo.corrected[:] = 0.0
  mi.last_motion_t, mi.placing = 9.0, None
  mi.face_hold.restore_kept(None)
  mi.taken_back = dict(ms.NOTHING_TAKEN)
  mi.walls.restore_kept(W.WallHeading().kept_state())
  mi.walls.known(9.0, 0.0)
  mi.walls.P[0, 0], mi.walls.taught = 1e-8, True

  def look(t, points=WALL, ran=0.0):
    mi.odo.offset += math.radians(ran)
    mi._frame = DepthFrame(z=np.zeros((1, 1)), points=points, self_fraction=0.0)
    mi._frame_t = float(t)
    mi.data.time = t + 0.002
    mi._hold_step()
    return math.degrees(mi.pose[2])
  yield NS(body=cams, mi=mi, walls=mi.walls, look=look,
           corrected=lambda: math.degrees(float(mi.odo.corrected[2])))
  mi.data.time, mi._frame, mi._frame_t, mi._frame_used_t = was, None, -math.inf, -math.inf


def test_its_walls_hold_its_heading_as_it_stands_and_its_near_memories_stay(stood):
  """50 s of a hand's work, no step booked, the gyro running on by 0.08 deg/s,
  4 deg in all. ⚠ The memories forget on the SUM of what corrections moved
  the belief by since they last folded: taken back a little every second and
  summed, the drift emptied them as the one jump did."""
  mi = stood.mi
  low = np.array([[0.5, 0.0, 0.2]] * 40)
  mi.knee.forget()
  mi.knee.fold(low, 9.0, mi.pose, mi.odo.corrected)
  assert len(mi.knee.near(mi.pose, mi.odo.corrected))
  off = [stood.look(10.0 + k, ran=0.08) for k in range(50)]
  assert max(map(abs, off)) < 0.2
  assert stood.corrected() == pytest.approx(0.0, abs=0.1)
  assert len(mi.knee.near(mi.pose, mi.odo.corrected)), "what it knew of its knees' room is kept"
  told = stood.body.face_held
  assert told["turns"] >= 45 and told["deg"] == pytest.approx(-4.0, abs=0.2) and told["mostDeg"] <= 0.1


def test_with_no_wall_in_view_nothing_turns_it(stood):
  """...whatever its walls' filter believes of its gyro: sure of an offset
  0.015 deg/s wrong, a rule that took the filter's word turned a true belief
  3.8 deg in 250 s."""
  stood.walls.x[2], stood.walls.P[2, 2] = math.radians(0.015), math.radians(0.001) ** 2
  for k in range(250):
    assert stood.look(10.0 + k, NONE) == 0.0
  assert stood.walls.counts == {"no_face": 250} and stood.body.face_held == {}


def test_a_frame_a_booked_look_has_read_is_not_read_again(stood):
  stood.mi._frame_used_t = 10.0
  assert stood.look(10.0, ran=0.05) == pytest.approx(0.05) and stood.walls.counts == {}
  assert abs(stood.look(11.0)) < 0.05 and stood.walls.counts == {"turned": 1}


@pytest.mark.parametrize("no_stand", [
  lambda s, mp: setattr(s.mi, "last_motion_t", 9.8), lambda s, mp: mp.setattr(s.mi, "maps", lambda: False),
  lambda s, mp: mp.setattr(s.mi, "plugged_in", lambda: True)],
  ids=["a step asked", "off its feet", "plugged in"])
def test_only_as_it_stands(stood, monkeypatch, no_stand):
  no_stand(stood, monkeypatch)
  assert stood.look(10.0, ran=0.05) == pytest.approx(0.05) and stood.walls.counts == {}


@pytest.mark.parametrize("right, stepped, want", [
  (18.0, 9.0, 0.2), (9.0, 18.0, 0.2), (18.0, 17.0, 0.2), (-math.inf, 17.0, 0.3), (16.0, 9.0, 0.4), (12.0, 9.0, 0.5),
  (-500.0, -500.0, 0.5)])
def test_how_far_its_gyro_can_have_run_on(stood, right, stepped, want):
  """...since a wall or a word from outside put its heading right, or it was
  asked a step: twice the offset the sheet leaves, never more than half a
  degree -- what its memories laid over a longer gap may lie further round
  than that, and a turn taken back moves a hand on its way in one tick."""
  assert math.degrees(imu.BIAS_MAX) == pytest.approx(0.1)
  stood.walls.right_t, stood.mi.last_motion_t, stood.mi._frame_t = right, stepped, 20.0
  assert math.degrees(stood.mi._ran_on()) == pytest.approx(want)


@pytest.mark.parametrize("ran, gap, counted", [(0.6, 1.0, True), (0.4, 8.0, False), (0.8, 30.0, True), (-0.8, 30.0, True),
                                               (1.4, 30.0, True)],
                         ids=["more than a second's", "eight seconds'", "over half a degree", "...the other way", "over a degree"])
def test_a_turn_its_gyro_cannot_have_run_on_by_is_a_correction(stood, ran, gap, counted):
  """...summed, and its memories hear of it, as a booked look's always is; and
  one of a degree or more is a `drift` row's."""
  stood.look(10.0)
  before = stood.corrected()
  stood.mi.belief_events.clear()
  left = stood.look(10.0 + gap, ran=ran)
  assert 0.1 < math.copysign(1.0, ran) * (ran - left) <= abs(ran) + 0.01
  assert [r["why"] for r in stood.mi.belief_events] == ["walls"] * (abs(ran) > 1.0)
  told = stood.body.face_held
  if counted:
    assert stood.corrected() - before == pytest.approx(left - ran, abs=1e-6)
    assert told["corrected"] == 1 and told["mostDeg"] < 0.01
  else:
    assert stood.corrected() == before
    assert told["corrected"] == 0 and told["mostDeg"] == pytest.approx(ran - left, abs=0.01)


def test_both_holds_in_one_look(stood):
  """Its feet creep half a millimetre a look toward the wall while its gyro
  runs on: the walls turn it back and the place hold moves it, in one step.
  ⚠ The place hold's move puts the heading the walls left: the one it read
  before them, put back, was summed as a correction, and emptied the memories
  as the jump did."""
  off = [stood.look(10.0 + k, _frame(segments=(((1.0 - 5e-4 * k, -1.2), (1.0 - 5e-4 * k, 1.2)),), noise=0.0), ran=0.05)
         for k in range(60)]
  told = stood.body.face_held
  assert told["turns"] >= 50 and told["cm"] > 1.0, "the premise: both acted"
  assert stood.corrected() == 0.0 and max(map(abs, off)) < 0.1


@pytest.mark.parametrize("turning, most", [(0.3, 6.0), (-0.6, 2.0)])
def test_a_long_face_that_itself_turns_is_not_followed(stood, turning, most):
  """...for a minute, alone in view, its gyro's offset not learnt yet: its
  turning was taken for the gyro's, at up to eleven times what the part can
  have, and the belief went with it for as long as it turned."""
  for k in range(60):
    a = math.radians(turning * k)
    dx, dy = -1.2 * math.sin(a), 1.2 * math.cos(a)
    # ...and its gyro's noise with it: a heading the same to the digit is taken for a held one
    off = stood.look(10.0 + k, _frame(segments=(((1.0 - dx, -dy), (1.0 + dx, dy)),), noise=0.0), ran=1e-4 * (-1) ** k)
  assert abs(math.degrees(stood.walls.x[2])) <= 0.1 + 1e-9 and abs(off) < most


@pytest.mark.parametrize("way", [1, -1])
@pytest.mark.parametrize("held", [0.0, 0.04])
def test_the_offset_it_learns_is_one_its_gyro_can_have(stood, monkeypatch, held, way):
  """...the heading hold's share with it, bounded as the hold bounds its own."""
  monkeypatch.setattr(stood.mi.odo.hold, "bias", math.radians(held))
  stood.walls.x[2] = math.radians(0.5 * way)
  stood.look(10.0)
  assert stood.walls.counts == {"turned": 1}
  assert math.degrees(stood.walls.x[2]) + held == pytest.approx(0.1 * way)


def test_a_look_hands_on_the_runs_it_read(stood):
  """...to the place hold, which read them out of the same frame again, a wall
  taken, one refused, or no heading known yet: the same to the last digit."""
  for k, (said, points) in enumerate((("turned", WALL), ("off_axis", ASKEW), ("no_axes", WALL))):
    stood.mi._frame_t = 10.0 + k
    if said == "no_axes":
      stood.walls.known_t = None
    seen = stood.mi._walls_turn(points, stands=True)
    alone = W.runs(stood.mi._faces(points))
    assert seen.why == said and len(alone) == 1
    assert [r._replace(lean=0.0) for r in seen.runs] == [r._replace(lean=0.0) for r in alone]


def test_a_booked_looks_turn_is_a_correction_however_small(stood):
  stood.mi.odo.offset += math.radians(0.05)
  stood.mi._frame_t = 10.0
  seen = stood.mi._walls_turn(WALL)
  assert seen.why == "turned" and stood.corrected() == pytest.approx(math.degrees(seen.turn)) != 0.0
  assert stood.body.face_held == {}, "and none of a stand's own"


@pytest.mark.parametrize("ran, gap, kept", [(0.05, 0.2, True), (-0.3, 5.0, True), (1.3, 30.0, False)],
                         ids=["a charge's", "...larger, the other way", "over a degree"])
def test_the_walls_small_turns_drop_no_place_the_other_robot_was_seen_at(stood, monkeypatch, ran, gap, kept):
  """Plugged in, a body creeps round its plug and every booked look's walls
  turn its belief after it by hundredths of a degree, each a correction:
  summed they passed 3 deg four to six minutes into a charge, and the place
  its camera had learnt of the other robot went as at a jump, each turn right.
  One of a degree or more says the belief was wrong, and three of those still
  drop it."""
  mi = stood.mi
  track = PeerTrack()
  track.saw(9.0, (0.2, -0.7), (0.3, -0.7), mi.walked_m, mi.odo.corrected)
  monkeypatch.setattr(mi, "peer_tracks", {"r2_": track})
  for k in range(1, 1 + round(4.0 / abs(ran))):
    mi.odo.offset += math.radians(ran)
    mi._frame_t = 9.0 + gap * k
    mi._walls_turn(WALL)
    track.heard((0.3, -0.7), mi.odo.corrected)
  assert abs(stood.corrected()) > 3.1, "the premise: a jump, summed"
  assert (track.at == (0.2, -0.7)) == kept


def test_a_look_at_a_hands_work_opens_no_doubt(stood):
  """One face 3 deg askew all there is to see for half a minute: a booked
  look's walls doubt their axes after three seconds of it, and take it."""
  for k in range(30):
    assert stood.look(10.0 + k, ASKEW) == 0.0
  assert stood.walls.counts == {"off_axis": 30} and stood.walls.doubts == []
  for k in range(30):
    stood.mi._frame_t = 41.0 + 0.2 * k
    stood.mi._walls_turn(ASKEW)
  assert abs(math.degrees(stood.mi.pose[2])) > 1.0


def test_the_pelvis_the_drift_swung_round_its_planted_corner_swings_back(stood):
  """Its legs' reckoning lays its planted corner through the heading as
  believed: 5 deg of drift moved the pelvis a centimetre round it."""
  mi = stood.mi
  q, _, tau = mi.stand.joints.read(mi.data)

  def tick():
    mi.odo.step(q, mi.stand.trunk.gravity(), tau)
    return np.array(mi.pose[:2])
  tick()
  at = tick()
  mi.odo.offset += math.radians(5.0)
  assert np.hypot(*(tick() - at)) > 0.005
  mi.odo.take_back(math.radians(-5.0))
  assert np.hypot(*(tick() - at)) < 1e-6 and stood.corrected() == 0.0


@pytest.mark.parametrize("word, t", [
  (lambda wh: wh.known(30.0, 0.1), 30.0), (lambda wh: wh.fixed(31.0, 0.1, 0.11), 31.0),
  (lambda wh: wh.fixed(31.0, 0.1, 0.9), 31.0), (lambda wh: wh.see(W.faces(WALL), 0.001, 32.0), 32.0),
  (lambda wh: wh.see(W.faces(ASKEW), 0.0, 32.0), 9.0), (lambda wh: wh.see(W.faces(NONE), 0.0, 32.0), 9.0)],
  ids=["known", "a fix", "a fix that forgets the axes", "a wall taken", "a wall refused", "no wall"])
def test_when_a_heading_was_last_put_right(word, t):
  wh = W.WallHeading()
  wh.known(9.0, 0.0)
  wh.P[0, 0], wh.taught = 1e-8, True
  word(wh)
  assert wh.right_t == t


def test_it_rides_a_save_and_the_look_after_it_is_the_same(stood):
  """...a wall taken a second ago saved with it, or half a degree would be
  read as the gyro's since the last step."""
  for k in range(4):
    stood.look(10.0 + k, ran=0.05)
  state, arrays = stood.mi.kept_state()
  state = json.loads(json.dumps(state))

  def on():
    off = [stood.look(14.0, ran=0.5), stood.look(15.0, ran=0.05)]
    return off, stood.corrected(), stood.body.face_held, stood.walls.right_t
  want = on()
  assert want[2]["corrected"] and want[2]["turns"] == 6 - want[2]["corrected"]
  stood.mi.restore_kept(state, arrays)
  assert on() == want
  # ...a save from before it: nothing taken back yet
  del state["takenBack"], state["wallHeading"]["rightT"]
  stood.mi.restore_kept(state, arrays)
  assert stood.mi.taken_back == ms.NOTHING_TAKEN and stood.walls.right_t == -math.inf


def test_the_lidars_save_says_nothing_of_it():
  assert "takenBack" not in _body("lidar").mission.kept_state()[0]


# ---- what a hand's work, which books no step, left unread ----------------------


def test_its_heading_is_held_through_a_hands_work_with_a_placing_window_open(stood):
  """Up from a fall and straight to a long reach. ⚠ No length of it ends the
  window: metres do, read here too, for the walk to the reach may pass them at
  its last look, after the fit, and none is booked in the work. What the window
  saw is not turned with the heading: laid before the gyro ran on."""
  mi = stood.mi
  mi.placing = placing.Window(mi.grid, (0.0, 0.0), 1.0, mi.walked_m)
  mi.placing.add(np.array([[2.0, 0.0]]))
  off = [stood.look(10.0 + 100.0 * k, ran=0.05) for k in range(8)]
  assert max(map(abs, off)) < 0.05
  assert mi.placing is not None and np.array_equal(mi.placing.points, [[2.0, 0.0]])
  mi.placing.walked0 -= placing.BOUND_M
  assert abs(stood.look(711.0, ran=0.05)) < 0.05
  assert mi.placing is None and mi.placing_log[-1]["why"] == "bound"


def test_no_look_after_a_warp_reads_a_picture_taken_before_it(stood):
  """An admin's reset within 0.2 s of a hand's work, whose last picture no look
  had read: read from the start pose, the wall the robot worked at, 3 deg
  askew here, taught the building's axes, forgotten a moment before. The
  room's own walls were refused then, and the heading turned to fit it."""
  mi = stood.mi
  mi._frame = DepthFrame(z=np.zeros((1, 1)), points=ASKEW, self_fraction=0.0)
  mi._frame_t, mi._frame_level, mi.data.time = 10.0, True, 10.1
  stood.body.start_at(0.0, 0.0, 0.0)
  stood.body.forget_world()
  mi._layer_step()
  assert stood.walls.axis is None
  # ...begun again alone, the picture's clock does the same: every look asks
  # it before it reads the picture (`latest_depth`, `_hold_step`)
  assert mi._frame_t == mi._frame_used_t == 10.1, "one taken where it stands, at once"


def test_the_lidar_robots_picture_is_as_it_was_after_a_warp():
  """...where one picture is no obstacle (its layer asks for three), and a new
  one now would draw its noise again."""
  body = _body("lidar")
  body.mission._frame, body.mission._frame_t = "a picture", 10.0
  body.start_at(0.0, 0.0, 0.0)
  assert (body.mission._frame, body.mission._frame_t) == ("a picture", 10.0)


# ---- with its plug in --------------------------------------------------------


def _side(deg, ahead=0.9, left=0.2, long=0.6):
  """A thing's straight side `long` m long, its middle `ahead` and `left` m
  off, `deg` round from the wall its station hangs on."""
  a = math.radians(deg)
  dx, dy = -0.5 * long * math.sin(a), 0.5 * long * math.cos(a)
  return (ahead - dx, left - dy), (ahead + dx, left + dy)


#: What is left in its view of the wall its station hangs on.
STATIONS = _side(0.0)


@pytest.fixture
def plugged(stood, monkeypatch):
  """`stood` with its plug in, where every look is booked: `see(k, *sides)`,
  the `k`th of a second apart, of these sides."""
  monkeypatch.setattr(stood.mi, "plugged_in", lambda: True)

  def see(k, *sides, ran=0.0):
    stood.mi.odo.offset += math.radians(ran)
    stood.mi._frame_t = 10.0 + k
    seen = stood.mi._walls_turn(_frame(segments=sides, noise=0.0))
    return math.degrees(stood.mi.pose[2]), seen
  stood.see = see
  return stood


def test_plugged_in_half_a_metre_of_its_stations_wall_holds_its_heading(plugged, monkeypatch):
  """The balancer creeps it round until no wall is in view: its rest's hold
  took that creep for its gyro's offset, and it stood 7.7 deg off after 25
  minutes. Off the charger the same side is a cupboard's, or a door's."""
  assert max(abs(plugged.see(k, STATIONS, ran=0.05)[0]) for k in range(60)) < 0.2
  monkeypatch.setattr(plugged.mi, "plugged_in", lambda: False)
  off, seen = plugged.see(60, STATIONS, ran=0.05)
  assert seen.why == "short" and seen.turn == 0.0 and off > 0.04


@pytest.mark.parametrize("ran", [1e-3, 0.0], ids=["beside its odometry's ticks", "on them"])
def test_plugged_in_its_walls_follow_the_body_wherever_its_pictures_fall(plugged, ran):
  """Six degrees of the balancer's creep in five minutes, its hold keeping the
  believed heading still and half a metre of its station's wall in view. A
  charge's pictures keep one place of five against the odometry's ticks: on
  them a held heading is the last picture's TO THE BIT, no time passed for its
  walls' filter, and the wall was refused for good once it lay a degree off (7
  to 7.6 deg off after 25 minutes, by recorded charges)."""
  off = []
  for k in range(300):
    body = 0.02 * k
    believed, seen = plugged.see(k, _side(-body), ran=ran if k % 2 else -ran)
    off.append(believed - body)
  assert seen.why == "turned" and max(map(abs, off)) < 0.3


@pytest.mark.parametrize("sides", [
  [_side(4.0, long=0.45)], [_side(4.0)], [_side(-7.0)], [_side(30.0)],
  [_side(4.0, ahead=1.1, left=-0.55, long=0.9), _side(0.0, ahead=0.8, left=0.35)]],
  ids=["a thing under half a metre", "a cart's side", "...another way", "...well round",
       "a door's leaf beside its station's wall"])
def test_plugged_in_nothing_that_stands_beside_it_turns_it(plugged, sides):
  """...for a minute: off the axes by more than its walls' gate, too short to
  be a wall elsewhere, a side says nothing -- and opens no doubt, as three
  seconds of a wall off the axes do."""
  for k in range(60):
    off, _ = plugged.see(k, *sides)
    assert abs(off) < 0.05
  assert plugged.walls.doubts == [] and "doubted" not in plugged.walls.counts


@pytest.mark.parametrize("askew, wrong", [(2.0, 0.0), (5.0, 0.0), (-9.0, 0.0), (0.9, 0.9)])
def test_a_side_beside_it_after_ten_minutes_with_no_wall_in_view(rested, monkeypatch, askew, wrong):
  """Its walls' gate is ten degrees wide by then, and a run too short for a
  wall elsewhere goes through one degree of it: what a thing beside the plug
  turns stays inside the gate its station's own wall passes, which turns it
  back. Through the whole gate the thing was believed, up to ten degrees of
  it, and the station's half metre refused from then on."""
  monkeypatch.setattr(rested.mi, "plugged_in", lambda: True)
  rested.believe(0.0)
  rested.rest(600, every=10)
  assert rested.walls.gate() == W.GATE_MAX_RAD

  def off(side):
    seen = rested.look(_frame(segments=(side,), noise=0.0))
    return seen.why, abs(math.degrees(rested.mi.pose[2]))
  assert off(_side(askew)) == ("turned" if wrong else "short", pytest.approx(wrong, abs=0.05))
  back = [off(STATIONS) for _ in range(5)]
  assert {why for why, _ in back} == {"turned"} and back[-1][1] < 0.3


def test_the_other_robots_front_is_kept_out_by_its_shape(plugged):
  """...long enough for a wall there, and square before it, inside every gate:
  a round one that reads as its pictures do, 0.53 m long, its points 13 mm off
  their line where a wall's may lie 8 (`walls.RUN_RMS_M`)."""
  r, half = 0.75, math.asin(0.3 / 0.75)
  at = [(1.5 + r - r * math.cos(a), r * math.sin(a)) for a in np.linspace(-half, half, 11)]
  for k in range(5):
    plugged.mi._frame_t = 10.0 + k
    seen = plugged.mi._walls_turn(_frame(segments=list(zip(at, at[1:])), seed=k))
    assert seen.verdicts == ("crooked",) and seen.turn == 0.0 and seen.runs[0].length >= W.PLUGGED_RUN_M


def test_half_a_metre_is_no_wall_in_the_step_that_pulls_its_plug_out(plugged):
  """The feet walk back before the plug is out of its port: a side 1.1 deg
  askew was taken there, and the whole wall beside it refused."""
  assert plugged.see(0, STATIONS, ran=0.05)[1].why == "turned"
  plugged.mi.last_motion_t = 10.8
  off, seen = plugged.see(1, STATIONS, ran=0.05)
  assert seen.why == "short" and seen.turn == 0.0 and off > 0.04
  assert plugged.see(2, STATIONS)[1].why == "turned", "...and one again as it stands"


def test_how_short_a_side_is_a_wall_with_its_plug_in():
  sides = [W.Run(0.0, long, 0.002, 0.0, 20, (0.9, 0.2)) for long in (0.45, 0.52)]
  assert [W.judge(r, None, least=W.PLUGGED_RUN_M) for r in sides] == ["short", "wall"]
  assert [W.judge(r, None) for r in sides] == ["short", "short"]


def test_a_side_too_short_for_a_wall_has_no_word_beside_one(plugged):
  """A cart 0.9 deg askew, inside the gate, beside a wall in view: the turn is
  the wall's alone."""
  wall, cart = ((1.3, -1.4), (1.3, 0.05)), _side(0.9, left=0.5)
  known = plugged.walls.kept_state()
  _, both = plugged.see(0, wall, cart, ran=0.05)
  assert sorted(both.verdicts) == ["short", "wall"]
  plugged.walls.restore_kept(known)
  plugged.mi.odo.correct(0.0, 0.0, 0.0)
  _, alone = plugged.see(0, wall, ran=0.05)
  assert alone.turn == pytest.approx(both.turn, abs=1e-9) and alone.turn != 0.0


def test_a_side_too_short_for_a_wall_teaches_no_axes(plugged):
  plugged.walls.forget()
  _, seen = plugged.see(0, STATIONS, ran=0.05)
  assert seen.why == "short" and not plugged.walls.taught


# ---- at a long rest ----------------------------------------------------------


@pytest.fixture
def rested(stood):
  """`stood` at rest, its heading held (`imu.HeadingHold`), its walls' filter
  `wrong` deg/s off about the gyro's offset, and sure of it: `rest(seconds,
  creep, ran, every)`, a look `every` so many seconds with no wall in view, a
  booked one and a stand's own by turns, the body turning by `creep` deg/s
  under its belief and the gyro turning that by `ran`; `wall()`, a look at a
  wall square to the room: how far off the belief is after it, deg."""
  mi, on = stood.mi, NS(t=10.0, true=0.0, looks=0, jitter=1e-6)
  mi.odo.hold.still = True

  def look(points, every=1):
    # ...a frame between two of the odometry's ticks reads the gyro's turn
    # since the last; on them, `jitter` 0, a held heading is the last frame's
    # to the bit (`walls.HELD_RAD`)
    on.t, on.looks = on.t + every, on.looks + 1
    mi.odo.offset += on.jitter if on.looks % 2 else -on.jitter
    mi._frame_t = on.t
    return mi._walls_turn(points, stands=on.looks % 2 == 0)

  def believe(wrong, sd=0.002):
    mi.walls.x[2], mi.walls.P[2, 2] = math.radians(wrong), math.radians(sd) ** 2

  def rest(seconds, creep=0.0, ran=0.0, every=1):
    for _ in range(seconds // every):
      on.true += creep * every
      mi.odo.offset += math.radians(ran * every)
      assert look(np.zeros((0, 3)), every).why == "no_face"

  def wall():
    a = math.radians(-on.true)
    dx, dy = -1.2 * math.sin(a), 1.2 * math.cos(a)
    seen = look(_frame(segments=(((1.0 - dx, -dy), (1.0 + dx, dy)),), noise=0.0))
    return seen.why, math.degrees(mi.pose[2]) - on.true
  yield NS(mi=mi, walls=mi.walls, on=on, believe=believe, look=look, rest=rest, wall=wall)
  mi.odo.hold.still = False


@pytest.mark.parametrize("wrong, minutes", [(0.0086, 20), (0.0015, 120), (-0.0086, 175)])
def test_a_long_rest_with_no_wall_in_view_shuts_no_true_wall_out(rested, wrong, minutes):
  """Its filter reckoned on with the offset it had wrong while the hold kept
  its heading: the true wall was refused after it, walking too, and after
  three hours taken a quarter turn off."""
  rested.believe(wrong)
  rested.rest(minutes * 60, every=10)
  assert abs(math.degrees(rested.walls.x[1])) <= 1.0 + 1e-9
  assert rested.walls.gate() == W.GATE_MAX_RAD, "its gate widens as before"
  why, off = rested.wall()
  assert why == "turned" and abs(off) < 0.1


def test_an_error_reckoned_before_the_rest_is_kept_through_it(rested):
  """...three degrees run up on the way there, where no wall was in view."""
  rested.believe(0.0015)
  rested.on.true, rested.walls.x[1] = -3.0, math.radians(3.0)
  rested.rest(30)
  assert rested.walls.gate() < math.radians(1.5)
  why, off = rested.wall()
  assert why == "turned" and abs(off) < 0.1


@pytest.mark.parametrize("still, plug, how, jitter", [
  (False, False, dict(ran=0.02), 1e-6), (True, True, dict(creep=0.02), 1e-6), (True, True, dict(creep=0.02), 0.0)],
  ids=["a hand at work", "plugged in", "plugged in, on its odometry's ticks"])
def test_where_its_heading_is_lost_the_filter_reckons_on(rested, monkeypatch, still, plug, how, jitter):
  """Five minutes with no wall in view: not held, the gyro turns the belief 6
  deg; plugged in, the balancer turns the body as far under a held one. The
  first wall is taken where the filter reckoned it, further off than its gate
  is wide."""
  rested.mi.odo.hold.still, rested.on.jitter = still, jitter
  monkeypatch.setattr(rested.mi, "plugged_in", lambda: plug)
  rested.believe(0.02 if "ran" in how else -0.02)
  rested.rest(300, **how)
  assert rested.walls.gate() < math.radians(5.0)
  why, off = rested.wall()
  assert why == "turned" and abs(off) < 0.2


def test_a_restart_in_the_middle_of_a_rest(rested):
  mi = rested.mi
  rested.believe(0.0086)
  rested.rest(600)
  state, arrays = mi.kept_state()
  state, at = json.loads(json.dumps(state)), (rested.on.t, rested.on.looks)

  def on():
    rested.on.t, rested.on.looks = at
    rested.rest(600)
    return rested.wall(), mi.walls.kept_state(), mi.pose[2]
  want = on()
  mi.odo.hold.still = False                   # ...a body just built, before its first tick
  mi.restore_kept(state, arrays)
  assert mi.odo.hold.still and on() == want
