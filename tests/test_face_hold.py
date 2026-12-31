"""With no LIDAR the faces its D435 sees hold a robot's place while it stands
(#837, lane C; `mapping/facehold.py`, `HumanoidMission._hold_step`): its
planted feet creep under a hand's pull and no leg counts it, but a wall has
not moved. Each rule pinned as cheaply as it fails for the right reason:
runs made by hand and read by a direct call; one body on a bare floor, a
made-up frame put where the near field leaves one, where the claim is about
its wiring. docs/SimNotes.md, "The place held while it stands", has the
story."""

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.mapping import facehold as H
from pluggybot.mapping import walls as W
from pluggybot.perception.depth import DepthFrame
from test_toes import both_flyers
from test_wall_heading import _body, _frame


def _run(far=1.0, way=0.0, along=0.0, length=1.2):
  """A sound run whose line passes `far` m off the robot, `way` deg round
  from straight ahead, its middle `along` m along it from the nearest point."""
  a = math.radians(way)
  mid = (far * math.cos(a) - along * math.sin(a), far * math.sin(a) + along * math.cos(a))
  return W.Run((a + math.pi) % math.pi - math.pi / 2, length, 0.002, 0.0, 30, mid)


def _see(hold, runs, pose=(0.0, 0.0, 0.0), gyro=None):
  """A look at these runs from the believed `pose`, nothing having ever
  corrected its heading where `gyro` says no other."""
  return hold.see(runs, pose, pose[2] if gyro is None else gyro)


def _held(*runs, pose=(0.0, 0.0, 0.0)):
  """A hold that has had its first looks at these."""
  hold = H.FaceHold()
  for _ in range(H.FIRST_LOOKS):
    assert _see(hold, runs, pose) == (0.0, 0.0)
  return hold


def test_the_first_looks_are_a_faces_place_and_move_nothing():
  hold = H.FaceHold()
  # ...each reading over `LEAST_M` off the others, and none of them believed
  for far in (1.02, 1.03, 0.98):
    assert _see(hold, [_run(far)]) == (0.0, 0.0)
  assert hold.faces == [[pytest.approx(1.0), pytest.approx(0.0, abs=1e-9), pytest.approx(1.01), H.FIRST_LOOKS]]
  assert hold.told() == {}


def test_a_slide_is_taken_back_a_third_a_look():
  """The body 3 cm nearer the wall than its legs say: the belief follows it,
  to within one look's own error, and never past it."""
  hold, x = _held(_run(1.0)), 0.0
  went = []
  for _ in range(9):
    dx, dy = _see(hold, [_run(0.97)], (x, 0.0, 0.0))
    assert dy == pytest.approx(0.0, abs=1e-9)
    x += dx
    went.append(x)
  assert went[0] == pytest.approx(0.03 * H.SHARE) and went[1] == pytest.approx(went[0] + 0.02 * H.SHARE)
  assert 0.03 - H.LEAST_M <= x <= 0.03
  assert went[-1] == went[-2], "under LEAST_M left alone"
  assert hold.told() == {"times": 7, "cm": pytest.approx(100 * x, abs=0.05), "mostCm": 3.0}


def test_it_is_moved_along_the_faces_own_way_in_the_world():
  th = math.radians(30.0)
  hold = _held(_run(1.0), pose=(5.0, -2.0, th))
  dx, dy = _see(hold, [_run(0.97)], (5.0, -2.0, th))
  assert (dx, dy) == (pytest.approx(0.01 * math.cos(th)), pytest.approx(0.01 * math.sin(th)))
  # ...a wall ahead and one at its left, each its own way's word in one look
  hold = _held(_run(1.0), _run(0.8, way=90.0))
  assert _see(hold, [_run(0.97), _run(0.86, way=90.0)]) == (pytest.approx(0.01), pytest.approx(-0.02))


@pytest.mark.parametrize("off, taken", [
  (dict(far=0.95), True), (dict(far=0.93), False),              # 5 cm off where it stands, and 7
  (dict(far=0.97, way=3.0), True), (dict(far=0.97, way=5.0), False),
  (dict(far=0.97, way=-5.0), False)])
def test_a_run_that_is_no_face_held_moves_nothing_and_is_a_new_one(off, taken):
  hold = _held(_run(1.0))
  moved = _see(hold, [_run(**off)])
  assert (moved != (0.0, 0.0)) == taken
  assert len(hold.faces) == (1 if taken else 2)


def test_a_run_whose_near_end_is_far_along_it_is_not_read():
  """A line fitted 1 deg off reads its distance 1.7 cm wrong a metre along:
  both walls of a lobby walked a stand 2.4 cm off (the datasheet's error)."""
  hold = _held(_run(1.0, along=0.95, length=0.8), _run(1.0, way=180.0, along=-1.05, length=0.8))
  assert len(hold.faces) == 1
  assert _see(hold, [_run(0.97, along=-0.95, length=0.8)])[0] == pytest.approx(0.01)
  assert _see(hold, [_run(0.97, along=1.05, length=0.8)]) == (0.0, 0.0)


@pytest.mark.parametrize("along,read", ((1.65, True), (-1.65, True), (1.75, False), (-1.75, False)))
def test_a_long_face_is_read_by_its_near_end_never_its_middle(along, read):
  """A counter's front 2.2 m long, its end beside the robot and its middle
  past a metre, was the one face in view for 48 s of a drawer's pull:
  refused, nothing held the belief, and the feet slid 4 cm."""
  assert (_see(_held(_run(1.0)), [_run(0.97, along=along, length=2.2)]) != (0.0, 0.0)) == read


def test_of_two_faces_of_one_way_the_one_held_longest_speaks():
  """The wall behind a counter, and the counter's front first seen once the
  belief had slid 3 cm: put where the slide left it, whichever is longer."""
  for behind, front in ((3.0, 1.0), (1.0, 3.0)):
    hold = _held(_run(1.6, length=behind))
    for _ in range(H.FIRST_LOOKS):
      _see(hold, [_run(0.97, length=front)])
    for seen in ([_run(1.57, length=behind), _run(0.97, length=front)],
                 [_run(0.97, length=front), _run(1.57, length=behind)]):
      kept = json.dumps(hold.kept_state())
      assert _see(hold, seen)[0] == pytest.approx(0.01)
      hold.restore_kept(json.loads(kept))


def test_a_face_is_known_by_the_heading_it_was_first_seen_at_never_the_beliefs():
  """A hand pulls for minutes, and nothing turns the belief meanwhile: 0.1
  deg off a look, and the wall ahead, out of view under a hand, was a new
  one when it came back, whatever the belief had slid. The wall at its left
  says how far the heading ran. And turned back at once as the hand ends,
  by the walls, it is the same wall still."""
  ahead, left = _run(1.0), _run(0.8, way=90.0)
  hold, th = _held(ahead, left), 0.0
  for _ in range(100):
    th += math.radians(0.1)
    hold.see([left], (0.0, 0.0, th), th)
  assert hold.see([_run(0.97), left], (0.0, 0.0, th), th) == (pytest.approx(0.01, abs=1e-4), pytest.approx(0.0, abs=1e-4))
  assert hold.see([_run(0.97), left], (0.01, 0.0, 0.0), th)[0] == pytest.approx(0.02 / 3, abs=1e-4)
  assert len(hold.faces) == 2


def test_a_stand_begins_by_the_beliefs_heading_never_the_last_stands():
  hold, th = _held(_run(1.0)), math.radians(10.0)
  hold.drop()                                # ...and the walls turned the belief as it walked on
  for far in (1.0, 1.0, 1.0):
    assert hold.see([_run(far)], (0.0, 0.0, th), 0.0) == (0.0, 0.0)
  assert hold.see([_run(0.97)], (0.0, 0.0, th), 0.0) == (pytest.approx(0.01 * math.cos(th)), pytest.approx(0.01 * math.sin(th)))


def test_a_face_is_said_by_one_run_a_look():
  """A front in two pieces, a hand between them: the longer, which
  `walls.runs` gives first, is the face; the other is not it again."""
  hold = _held(_run(1.0))
  assert _see(hold, [_run(0.97, length=1.5), _run(0.95, length=0.9)])[0] == pytest.approx(0.01)
  assert len(hold.faces) == 2


def test_a_face_first_seen_as_the_belief_is_moved_stands_by_the_moved_one():
  hold = _held(_run(1.0))
  x, _ = _see(hold, [_run(0.97), _run(0.7, way=90.0), _run(2.0, way=180.0)])
  assert x == pytest.approx(0.01)
  assert [f[2] for f in hold.faces] == [pytest.approx(1.0), pytest.approx(0.7), pytest.approx(2.0 - x)]


def test_a_face_missed_before_its_first_looks_are_had_is_forgotten_and_one_after_is_not():
  hold = H.FaceHold()
  for far in (1.0, 1.0):
    _see(hold, [_run(far)])
  _see(hold, [])
  assert hold.faces == []
  # ...held, it may be out of view for minutes (an arm, a bow): the slide
  # meanwhile is put right as it comes back
  hold = _held(_run(1.0))
  for _ in range(200):
    assert _see(hold, []) == (0.0, 0.0)
  assert _see(hold, [_run(0.95)])[0] == pytest.approx(0.05 * H.SHARE)


def test_a_robot_that_stands_for_hours_gathers_no_more_faces():
  hold = _held(*(_run(1.0, way=10.0 * k) for k in range(12)))
  assert len(hold.faces) == H.MAX_FACES


def test_all_it_decides_by_rides_its_state():
  hold, fresh = H.FaceHold(), H.FaceHold()
  for far in (1.0, 1.0, 1.0, 0.97):
    hold.see([_run(far), _run(0.8, way=90.0)], (0.0, 0.0, 0.02), 0.3)
  hold.stand, hold.read_t, hold.next_t = (4.0, 0.1, -0.2), 7.2, 8.0
  assert all(v != vars(fresh)[k] for k, v in vars(hold).items()), "every field of it told apart from a new one's"
  fresh.restore_kept(json.loads(json.dumps(hold.kept_state())))
  assert vars(fresh) == vars(hold)


# ---- its wiring, on a body --------------------------------------------------


@pytest.fixture(scope="module")
def cams():
  return _body("cameras")


@pytest.fixture
def stood(cams, monkeypatch):
  """`cams` at (0, 0), facing 0, its last step asked ten seconds ago; and
  `look(t, wall)`: a frame of a wall that far ahead taken at `t`, and the
  body's next step."""
  mi = cams.mission
  cams.start_at(0.0, 0.0, 0.0)
  mi.odo.corrected[:] = 0.0
  mi.last_motion_t, mi.placing, was = 0.0, None, float(mi.data.time)
  mi.face_hold.restore_kept(None)

  def asked(*_, **__):
    raise AssertionError("it takes no frame of its own")
  monkeypatch.setattr(mi, "latest_depth", asked)
  monkeypatch.setattr(mi.depth, "frame", asked)

  def look(t, wall=1.0, late=0.002, half=1.2, ends=None, heading=0.0):
    y0, y1 = ends or (-half, half)
    points = _frame(segments=(((wall, y0), (wall, y1)),), noise=0.0, heading=heading)
    mi._frame = DepthFrame(z=np.zeros((1, 1)), points=points, self_fraction=0.0)
    mi._frame_t = float(t)
    mi.data.time = t + late
    mi._hold_step()
    return mi.pose[0]
  yield NS(body=cams, mi=mi, hold=mi.face_hold, look=look)
  mi.data.time, mi._frame, mi._frame_t = was, None, -math.inf


def _three(s, t=10.0):
  for k in range(H.FIRST_LOOKS):
    assert s.look(t + k) == 0.0
  assert len(s.hold.faces) == 1 and s.hold.faces[0][3] == H.FIRST_LOOKS
  return t + H.FIRST_LOOKS


def test_a_faces_near_end_is_the_end_of_what_this_look_saw_of_it(stood):
  """A long wall beside it, held whole; then an arm hides its near part. What
  is left is read by its OWN near end, never the wall's as first seen."""
  turned = dict(heading=math.radians(45.0))
  for k in range(H.FIRST_LOOKS):
    stood.look(10.0 + k, 1.0, ends=(-1.0, 3.0), **turned)
  assert len(stood.hold.faces) == 1 and stood.hold.times == 0
  stood.look(13.0, 0.97, ends=(0.75, 3.0), **turned)
  assert len(stood.hold.faces) == 1 and stood.hold.times == 0, "its far part alone moves nothing, and is no face of its own"
  stood.look(14.0, 0.97, ends=(0.45, 3.0), **turned)
  assert stood.hold.times == 1 and stood.hold.took_m == pytest.approx(0.01, abs=1e-3)


def test_a_standing_robot_is_put_back_where_its_feet_slid_to(stood):
  t = _three(stood)
  y, th = stood.mi.pose[1:]
  x = stood.look(t, 0.97)
  assert x == pytest.approx(0.01, abs=5e-4)
  assert stood.mi.pose[1:] == (pytest.approx(y, abs=1e-4), th), "along the wall's normal alone, its heading kept"
  assert float(stood.mi.odo.corrected[0]) == pytest.approx(x), "a correction, as a wall's turn is"
  # ...a look a second, whatever the near field's frames
  assert stood.look(t + 0.2, 0.97) == x and stood.look(t + 0.8, 0.97) == x
  assert stood.look(t + 1.0, 0.97) > x, "and its own move ended no stand"
  assert stood.body.face_held["times"] == 2


def test_a_frame_is_read_the_step_after_it_was_taken_or_never(stood):
  """The near field off, or its last frame a quarter of a second old: the
  body has moved since (a bow's 1 cm and more), and nothing is read."""
  t = _three(stood)
  assert stood.look(t, 0.97, late=0.25) == 0.0
  stood.mi.data.time += 5.0
  stood.mi._hold_step()
  assert stood.mi.pose[0] == 0.0
  assert stood.look(t + 6.0, 0.97) > 0.0


def test_the_walls_turn_as_it_stands_ends_no_stand(stood):
  """The belief turned back 10 deg at once, its body never having moved."""
  t = _three(stood)
  stood.mi.odo.correct(0.0, 0.0, math.radians(10.0))
  x = stood.look(t, 0.97)
  assert x == pytest.approx(0.01, abs=5e-4) and len(stood.hold.faces) == 1
  assert stood.mi.pose[1] == pytest.approx(0.0, abs=5e-4), "along the way the wall was first seen"


def test_a_face_too_short_for_a_wall_is_none(stood):
  """A chest's front, a cupboard's door, a drawer's: they move, and the
  walls' own rule (`walls.judge`) lets none speak."""
  for k in range(5):
    assert stood.look(10.0 + k, 1.0 - 0.01 * k, half=0.3) == 0.0
  assert stood.hold.faces == []


def _asked_a_step(s, t):
  s.mi.last_motion_t = t


def _asked_one_between_two_frames(s, t):
  s.mi.last_motion_t = t - 0.8


def _put_elsewhere(s, t):
  s.mi.odo.correct(0.5, 0.0, 0.0)
  s.mi.odo.x = 0.0


@pytest.mark.parametrize("ended", [
  _asked_a_step, _asked_one_between_two_frames, _put_elsewhere,
  lambda s, t: s.monkeypatch.setattr(s.mi, "maps", lambda: False),
  lambda s, t: s.monkeypatch.setattr(s.mi, "placing", object()),
  lambda s, t: s.monkeypatch.setattr(s.mi, "plugged_in", lambda: True),
  lambda s, t: s.body.start_at(0.0, 0.0, 0.0)],
  ids=["a step asked", "a step between two frames", "put elsewhere", "off its feet", "being placed", "plugged in", "stood up"])
def test_what_ends_a_stand_drops_its_faces(stood, monkeypatch, ended):
  """...and what they had read and no look had taken out yet with them."""
  t = _three(stood)
  stood.monkeypatch = monkeypatch
  ended(stood, t + 1.0)
  x = stood.mi.pose[0]
  assert stood.look(t + 1.0, 0.97) == x
  monkeypatch.undo()
  stood.mi.placing = None
  # ...and the next stand's are its own: the wall where it is seen now
  for k in range(2, 6):
    assert stood.look(t + k, 0.97) == x


def test_a_stand_begins_half_a_second_after_the_last_step(stood):
  stood.mi.last_motion_t = 10.0
  stood.look(10.4)
  assert stood.hold.faces == []
  stood.look(10.6)
  assert len(stood.hold.faces) == 1


def test_a_robot_at_rest_is_held_and_a_plugged_one_is_its_stations(stood, monkeypatch):
  """A rest is a stand. ⚠ Its plug in, the balancer creeps it in to the
  station, and its dock and its unplug read that creep by the station."""
  stood.mi.last_motion_t = -3600.0
  t = _three(stood)
  assert stood.look(t, 0.97) > 0.0
  monkeypatch.setattr(stood.mi, "plugged_in", lambda: True)
  x = stood.mi.pose[0]
  for k in range(1, 8):
    assert stood.look(t + k, 0.94) == x
  assert stood.hold.faces == []


def test_what_a_hand_holds_is_no_face(stood, monkeypatch):
  from pluggybot.humanoid import mission as ms
  cut = []
  monkeypatch.setattr(stood.mi, "_held_drop", lambda r=None: cut.append(r) or (np.array([[1.0, 0.0, 0.7]]), 2.0))
  stood.look(10.0)
  assert cut == [ms.HELD_LOW_M] and stood.hold.faces == []


def test_its_faces_ride_a_save_and_the_look_after_it_is_the_same(stood):
  t = _three(stood)
  stood.look(t, 0.97)
  state, arrays = stood.mi.kept_state()
  state = json.loads(json.dumps(state))
  want = [stood.look(t + k, 0.97) for k in (1, 2, 3)]
  told = stood.body.face_held
  stood.mi.restore_kept(state, arrays)
  assert stood.mi.pose[0] < want[0]
  # ...the frame the save was taken after is not read twice
  stood.mi._hold_step()
  assert [stood.look(t + k, 0.97) for k in (1, 2, 3)] == want and stood.body.face_held == told
  # ...a save from before it holds nothing yet
  del state["faceHold"]
  stood.mi.restore_kept(state, arrays)
  assert stood.hold.faces == [] and stood.body.face_held == {}


def test_it_is_said_before_the_hooks_a_save_is_taken_in(cams, monkeypatch):
  mi, order = cams.mission, []
  monkeypatch.setattr(mi, "_hold_step", lambda: order.append("held"))
  monkeypatch.setattr(mi, "step_hooks", [lambda: order.append("hook")])
  monkeypatch.setattr(mi, "last_hooks", [lambda: order.append("save")])
  mi._after_physics()
  assert order == ["held", "hook", "save"]


def test_with_the_lidar_no_face_is_asked(monkeypatch):
  body = _body("lidar")
  mi = body.mission
  monkeypatch.setattr(mi, "_hold_step", lambda: pytest.fail("asked"))
  mi._after_physics()
  assert mi.face_hold is None and body.face_held == {}
  assert "faceHold" not in mi.kept_state()[0]


def test_a_place_put_right_as_a_hand_works_is_no_step_of_its_feet(cams, monkeypatch):
  """A pull went on through its feet's creep before the creep was read: 6 cm
  put right under it is no stumble, 6 cm of its legs' own is."""
  mi, reach = cams.mission, cams.mission.reach
  monkeypatch.setitem(reach.phase, "right", "carry")
  stopped = []
  monkeypatch.setattr(reach, "stop", lambda side, why: stopped.append(why))
  monkeypatch.setitem(reach.report, "right", {"why": "?"})
  x, y, th = mi.pose
  held = cams._held_routine("right", 1.0)
  next(held)
  mi.odo.correct(x + 0.06, y, th)
  next(held)
  assert stopped == []
  mi.odo.x += 0.06
  with pytest.raises(StopIteration):
    next(held)
  assert stopped == ["feet moved"]


def test_a_row_says_what_its_faces_did_and_only_where_they_did(monkeypatch):
  did = {"times": 4, "cm": 2.1, "mostCm": 1.2}
  body, fly = both_flyers(monkeypatch, face_held=did)
  assert [row["faceHeld"] for row in fly()] == [did, did]
  body.face_held = {}
  assert not any("faceHeld" in row for row in fly())
