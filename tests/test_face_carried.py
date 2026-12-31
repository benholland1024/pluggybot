"""A procedure's turn on the spot that is carried away ends (SimNotes, "A turn
that is carried away"): the rule on `HumanoidMission`'s own routines over a
fake that carries what they read, no world."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.evaluation.attempts import face_carried
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import odometry as od
from pluggybot.humanoid.mission import (FACE_AGAIN_M, FACE_AGAIN_RAD, FACE_AGAIN_TURN_RAD,
                                        FACE_CARRIED_M, FACE_CAUGHT_RAD, FACE_HELD_S,
                                        FACE_LEANT_RAD, FACE_WALK_LEAST_M, SETTLE_MORE_S,
                                        SETTLE_S, HumanoidMission)
from pluggybot.navigator import SENSORS

DT = 0.01
#: The steps a reading takes to have been held.
HELD = round(FACE_HELD_S / DT)


def _arms(**off):
  """Every arm joint's error, zero but `off` ("right_elbow": rad)."""
  return {s: np.array([off.get(f"{s}_{j}", 0.0) for j in hm.ARM]) for s in hm.SIDES}


#: An arm leaning on something, as much as the 18 cm line asks.
LEANT = _arms(right_elbow=FACE_LEANT_RAD + 0.001)


def _turning(at=lambda k: (0.0, 0.0), start=(3.0, -2.0), rise=0.0, arms=lambda k: LEANT):
  """A body that turns as it is told, its pelvis `at(k)` (x, y) from `start`
  by its own belief after k steps, and nowhere near by the truth; its arms'
  errors `arms(k)`, but at the turn's start, none. With a `rise` it begins
  bowed on its standing legs, and its first step's hand-over brings the pelvis
  that far first, m."""
  m = NS(legs="stand" if rise else "walk",
         model=NS(opt=NS(timestep=DT)), data=NS(time=5.0), pose=(*start, 0.0), steps=0,
         FACING_TOLERANCE=HumanoidMission.FACING_TOLERANCE, face_turns=[],
         _ended_turn=None, _walk_asked=False, _shift_asked=False, _handing_over=False, sensors="lidar",
         last_motion_t=0.0, reckoned=(0.0, 0.0, 0.0), true_pose=lambda: pytest.fail("the truth was read"))
  began = 1 if rise else 0
  m.reach = NS(arm_errors=lambda: arms(m.steps) if m.steps > began else _arms(),
               q_cmd=_arms(), drawn=dict.fromkeys(hm.SIDES))

  def twist(vx, vy, w):
    m.steps, m.legs = m.steps + 1, "walk"
    m.data.time += DT
    dx, dy = at(m.steps)
    m.pose = (start[0] - rise + dx, start[1] + dy, m.pose[2] + w * DT)
    yield None
  m._twist_routine = twist
  m.face_routine = lambda *a, **kw: HumanoidMission.face_routine(m, *a, **kw)
  m._sent = lambda: HumanoidMission._sent(m)
  m._gone = lambda: HumanoidMission._gone(m)
  m._away = HumanoidMission._away
  return m


def _ran(routine):
  try:
    while True:
      next(routine)
  except StopIteration as end:
    return end.value


@pytest.mark.parametrize("far, squared", [(FACE_CARRIED_M - 0.001, True), (FACE_CARRIED_M, False)])
def test_a_turn_carried_to_the_line_ends_and_one_just_under_it_goes_on(far, squared):
  m = _turning(lambda k: (-far, 0.0) if k >= 40 else (0.0, 0.0), start=(0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is squared
  assert (abs(m.pose[2] - 2.0) < m.FACING_TOLERANCE) is squared
  [turn] = m.face_turns
  assert turn["t"] == 5.0 and turn["m"] == pytest.approx(far)
  if squared:
    assert turn["ended"] is None
  else:
    assert turn["ended"] == {"by": "carried", "hand": "right", "joint": "elbow", "s": 0.4,
                             "rad": pytest.approx(FACE_LEANT_RAD + 0.001), "m": pytest.approx(far)}
    # ...on the step it was read, then stood still as any turn's end is
    assert m.steps == 40 + round(0.5 / DT)


def test_it_is_measured_straight_from_where_the_turn_began():
  """...never summed along the way, nor from the map's middle: feet that
  shuffle 5 cm out and back go metres and arrive."""
  m = _turning(lambda k: (0.05 * (k % 2), 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.steps * 0.05 > 2.0
  assert m.face_turns[0]["m"] == pytest.approx(0.05)


def test_the_way_up_out_of_a_bow_is_no_carry():
  """...the hand-over comes inside the first step, and the turn is measured
  from after it: 16 cm up and 4 cm of turn is a turn made, 4 cm out; 16 cm up
  and the line's own is ended."""
  m = _turning(lambda k: (-0.04, 0.0) if k >= 20 else (0.0, 0.0), rise=0.16)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns[0]["m"] == pytest.approx(0.04) and m.face_turns[0]["ended"] is None
  m = _turning(lambda k: (FACE_CARRIED_M + 0.001, 0.0) if k >= 40 else (0.0, 0.0), rise=0.16)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  assert m.steps == 40 + round(0.5 / DT)


def test_a_turn_carried_sideways_ends_too():
  m = _turning(lambda k: (0.0, -FACE_CARRIED_M - 0.001) if k >= 20 else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False


def test_the_heading_is_asked_before_the_line():
  """...a turn past the line on the very step it squares up was made."""
  m = _turning(lambda k: (0.0, 0.0))
  _ran(HumanoidMission.face_routine(m, 2.0))
  square = m.steps - round(0.5 / DT)
  m = _turning(lambda k: (0.3, 0.0) if k >= square else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.steps == square + round(0.5 / DT) and m.face_turns[0]["ended"] is None


def test_a_row_tells_the_furthest_a_turn_went_not_where_it_ended():
  m = _turning(lambda k: (0.1, 0.0) if k == 20 else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns[0]["m"] == pytest.approx(0.1)


def test_a_turn_already_square_is_not_ended_by_where_it_stands_still():
  """...carried as it stands after its heading is reached: the turn was made,
  and how far it went is told."""
  m = _turning(lambda k: (0.3, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 0.0)) is True
  assert m.face_turns == [{"t": 5.0, "m": pytest.approx(0.3), "rad": 0.0, "ended": None}]


def test_the_loops_own_turns_are_not_bound():
  """A charge's, a place's: `face_routine`, told to nobody."""
  m = _turning(lambda k: (0.4, 0.0))
  assert _ran(HumanoidMission.face_routine(m, 2.0)) is True
  assert m.face_turns == []


def test_the_verb_alone_asks_it_and_answers_as_a_turn_that_did_not_arrive():
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.procedure import steps
  m = _turning(lambda k: (0.4, 0.0))
  m.verb_face_routine = lambda heading: HumanoidMission.verb_face_routine(m, heading)
  body = object.__new__(HumanoidBody)
  body.mission = m
  # ...the body's own turn (what the loop, a charge and a place call), then the verb's
  assert _ran(body.face_routine(2.0)) is True and m.face_turns == []
  m.pose, m.steps = (3.0, -2.0, 0.0), 0
  life = NS(body=body)
  with pytest.MonkeyPatch.context() as mp:
    mp.setattr(steps, "_arm_out", lambda life, what: None)
    mp.setattr(steps, "_carried", lambda life: {})
    said = _ran(steps._face(life, {"heading": 2.0}))
  assert said == {"ok": False,
                  "reason": "did not square up to heading 2.00 rad within its time"}
  assert len(m.face_turns) == 1


def test_nothing_but_the_verb_asks_for_the_bound_turn():
  """...a `step`'s turn, a charge's, a place's among them: every call in the
  source, by the function it is in."""
  import ast
  from pathlib import Path
  import pluggybot
  calls = []
  for path in sorted(Path(pluggybot.__file__).parent.rglob("*.py")):
    for fn in ast.walk(ast.parse(path.read_text())):
      if isinstance(fn, ast.FunctionDef):
        calls += [(path.name, fn.name) for c in ast.walk(fn) if isinstance(c, ast.Call)
                  and getattr(c.func, "attr", None) == "verb_face_routine"]
  # ...and the body's own handing on to its mission
  assert calls == [("body.py", "verb_face_routine"), ("steps.py", "_face")]


def test_a_row_says_how_far_in_every_flight_and_which_were_ended_only_where_one_was():
  assert face_carried(()) == {"faceCarried": {"turns": 0, "m": 0.0, "rad": 0.0}}
  went = [{"t": 1.0, "m": 0.05, "rad": 0.07, "ended": None},
          {"t": 2.0, "m": 0.143, "rad": 0.01, "ended": None}]
  assert face_carried(went) == {"faceCarried": {"turns": 2, "m": 0.143, "rad": 0.07}}
  went.append({"t": 3.0, "m": 0.06, "rad": 0.12, "ended": {
    "by": "caught", "s": 0.44, "m": 0.031, "hand": "left", "joint": "elbow", "rad": 0.131}})
  assert face_carried(went) == {
    "faceCarried": {"turns": 3, "m": 0.143, "rad": 0.12},
    "faceStopped": [[3.0, "caught", 0.44, 0.031, "left", "elbow", 0.131]]}


def test_the_belief_is_what_is_read():
  """...a turn on a belief that goes nowhere goes on, whatever the body does
  (`_turning`'s truth fails the test if it is asked)."""
  m = _turning(lambda k: (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, -math.pi / 2)) is True
  assert m.face_turns[0]["m"] == 0.0


def _placed(at, by, sensors="cameras", went=lambda k: (0.0, 0.0), **kw):
  """A body whose belief is moved `by` (x, y) in one step, `at` steps in, as a
  placing after a get-up moves it (`_placing_step`: its real booking), beside
  what its legs count (`went`); one joint 0.06 rad off all along. Its belief
  had been corrected before."""
  odo = od.StanceOdometry(NS(soles=[0, 1]), NS(yaw=lambda: 0.0))
  odo.correct(0.5, -0.4, 0.2)

  def pelvis(k):
    if k == at:
      HumanoidMission._set_pose(NS(odo=odo), odo.x + by[0], odo.y + by[1], 0.2)
    (x, y), (dx, dy) = (odo.x - 0.5, odo.y + 0.4), went(k)
    return x + dx, y + dy
  m = _turning(pelvis, arms=lambda k: _arms(right_elbow=0.06), **kw)
  m.sensors, m.odo = sensors, odo
  return m


@pytest.mark.parametrize("rise", [0.0, 0.16])
@pytest.mark.parametrize("sensors, squared", [("cameras", True), ("lidar", False)])
def test_with_no_lidar_a_belief_moved_in_one_step_carries_nobody(sensors, squared, rise):
  """Up from a fall, the camera robot's frames are fitted to its map and its
  belief moved there, the body where it stands: 30 cm of it end no turn, and
  its row reads none of them. The LIDAR robot's distance is its belief's, whose
  matcher takes back what the legs count wrong."""
  m = _placed(40, (0.3, 0.0), sensors, rise=rise)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is squared
  [turn] = m.face_turns
  assert turn["rad"] == pytest.approx(0.06) and (turn["ended"] is None) is squared
  assert turn["m"] == pytest.approx(0.0 if squared else 0.3)


def test_with_no_lidar_a_body_carried_as_its_belief_is_moved_back_ends():
  """...a correction hides no carry: its legs count the 18 cm that its belief,
  moved back as far, no longer reads."""
  far = FACE_CARRIED_M + 0.001
  m = _placed(40, (0.0, -far), went=lambda k: (0.0, far) if k >= 40 else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  assert m.face_turns[0]["ended"]["by"] == "carried" and m.face_turns[0]["m"] == pytest.approx(far)


def test_with_no_lidar_a_row_reads_no_belief_moved_as_the_turn_stands_still():
  m = _placed(20, (0.3, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 0.0)) is True
  assert m.steps == round(0.5 / DT) and m.face_turns[0]["m"] == pytest.approx(0.0)


# ---- the arms ----

def test_a_caught_hand_ends_the_turn_at_any_distance_once_held():
  """...0.11 rad for 0.3 s running, and one just under it goes on."""
  m = _turning(arms=lambda k: _arms(left_wrist_roll=-FACE_CAUGHT_RAD))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  [turn] = m.face_turns
  assert turn["ended"] == {"by": "caught", "hand": "left", "joint": "wrist_roll", "m": 0.0,
                           "rad": FACE_CAUGHT_RAD, "s": pytest.approx((HELD + 1) * DT)}
  assert m.steps == HELD + 1 + round(0.5 / DT) and turn["rad"] == FACE_CAUGHT_RAD
  m = _turning(arms=lambda k: _arms(left_wrist_roll=-FACE_CAUGHT_RAD + 0.001))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns[0]["rad"] == pytest.approx(FACE_CAUGHT_RAD - 0.001)


@pytest.mark.parametrize("rad, at", [(FACE_CAUGHT_RAD, (0.0, 0.0)),
                                     (FACE_LEANT_RAD, (FACE_CARRIED_M, 0.0))])
def test_the_time_is_running_never_summed(rad, at):
  """...a reading let go of every 0.3 s, as long again in all, ends nothing."""
  m = _turning(lambda k: at, arms=lambda k: _arms(right_elbow=rad if k % (HELD + 1) else 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.steps > 3 * HELD and m.face_turns[0]["rad"] == 0.0


def test_a_turn_far_out_with_quiet_arms_goes_on():
  m = _turning(lambda k: (0.3, 0.0), arms=lambda k: _arms(right_elbow=FACE_LEANT_RAD - 0.001))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True


def test_an_arm_is_read_against_where_the_turn_began():
  """...a hand's weight that holds a joint off its command all along is no
  catch; and the start is the walking legs', after the hand-over."""
  heavy = _arms(right_elbow=0.2)
  m = _turning()
  m.reach.arm_errors = lambda: heavy
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns[0]["rad"] == 0.0
  m = _turning(rise=0.16)
  m.reach.arm_errors = lambda: heavy if m.legs == "walk" else _arms()
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True


def test_arms_on_other_legs_than_the_walks_are_not_read():
  """...a get-up's torques are no commands to be off, and what was held before
  it is not held after."""
  m = _turning(arms=lambda k: _arms(right_elbow=0.2))
  twist = m._twist_routine

  def fallen(vx, vy, w):
    yield from twist(vx, vy, w)
    m.legs = "getup" if m.steps % HELD == 0 else "walk"
  m._twist_routine = fallen
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True


def test_an_arms_error_is_its_joints_commands_less_their_drivers_replies():
  """...each arm its own, the waist and the legs in neither."""
  from pluggybot.humanoid.reach import Reach
  n = len(hm.JOINT_NAMES)
  act = np.arange(n)[::-1].copy()       # ...the actuators in an order of their own
  ctrl = np.zeros(n)
  ctrl[act] = np.arange(n) + 1.0
  arm = {s: np.array([hm.JOINT_NAMES.index(f"{s}_{j}") for j in hm.ARM]) for s in hm.SIDES}
  r = NS(d=NS(ctrl=ctrl), stand=NS(joints=NS(act=act)), sensed=np.full(n, 1.0),
         self_model=NS(arm=arm))
  errors = Reach.arm_errors(r)
  assert set(errors) == set(hm.SIDES)
  for s in hm.SIDES:
    assert errors[s].tolist() == arm[s].tolist()


def test_a_hand_that_comes_free_is_no_catch():
  """...only growth is read: one 0.15 rad off as the turn begins, let go of 0.3
  s in, is nearer its command from there on."""
  m = _turning()
  m.reach.arm_errors = lambda: _arms(left_wrist_roll=0.15 if m.steps <= HELD else 0.0)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns[0]["rad"] == 0.0 and m.face_turns[0]["ended"] is None


def test_the_seconds_are_the_walking_legs():
  """...as the metres and the arms are: a hand-over of 2 s is no part of them."""
  m = _turning(rise=0.16, arms=lambda k: _arms(left_elbow=FACE_CAUGHT_RAD))
  walk = m._twist_routine

  def twist(vx, vy, w):
    if m.legs != "walk":
      m.data.time += 2.0
    yield from walk(vx, vy, w)
  m._twist_routine = twist
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  [turn] = m.face_turns
  assert turn["t"] == 5.0 and turn["ended"]["s"] == pytest.approx((HELD + 1) * DT, abs=2 * DT)


def test_an_ended_turn_names_the_joint_that_grew_most_and_its_last_reading():
  """...not the one furthest off (a weight held all along), nor the held
  reading, nor the window's largest."""
  m = _turning()
  last = HELD + 11        # ...the step its growth has been 0.11 for 0.3 s
  m.reach.arm_errors = lambda: _arms(
    right_shoulder_pitch=0.6, right_elbow=0.01 * m.steps if m.steps < last else 0.2)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  [turn] = m.face_turns
  assert turn["ended"]["joint"] == "elbow"
  assert turn["rad"] == pytest.approx(FACE_CAUGHT_RAD)
  assert turn["ended"]["rad"] == pytest.approx(0.2)


# ---- the same turn asked again ----

def _ended(**kw):
  """A body whose turn a caught hand has just ended, and its steps so far."""
  m = _turning(arms=lambda k: _arms(left_elbow=FACE_CAUGHT_RAD), **kw)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  assert m.face_turns[-1]["ended"]["by"] == "caught"
  return m, m.steps


def _tick(m, planted=True):
  HumanoidMission._leave_ended_turn(m, planted)


def _stands(m, *at):
  """The odometry's ticks with no walk asked, its legs reckoning its stance at
  each of `at`, (x, y, heading), or where it was."""
  m._walk_asked = m._shift_asked = False
  for place in at or (m.reckoned,):
    m.reckoned = place
    _tick(m)


def _walks(m, *at, on_the_spot=False, rest=True):
  """...with a walk asked (a turn on the spot alone, `on_the_spot`), and then,
  `rest`, come to rest where the last of them left it."""
  m._walk_asked, m._shift_asked = True, not on_the_spot
  for place in at:
    m.reckoned, m.last_motion_t = place, m.data.time
    _tick(m)
  m._walk_asked = m._shift_asked = False
  if rest:
    m.data.time += SETTLE_S + DT
    _tick(m)


def _sends(m, sent):
  """...its arms sent `sent`, and then back."""
  was, m.reach.q_cmd = m.reach.q_cmd, sent
  _stands(m)
  m.reach.q_cmd = was
  _stands(m)


@pytest.mark.parametrize("legs", ["walk", "stand"])
@pytest.mark.parametrize("heading", [2.0, -2.0])
def test_a_turn_ended_is_not_begun_again_in_place(legs, heading):
  """...whichever legs have the body and whatever heading is asked: no at once,
  no step, however often; walked, turned and sent just under the lines too."""
  m, steps = _ended()
  m.legs = legs
  _stands(m)
  _walks(m, (FACE_AGAIN_M - 0.001, 0.0, 0.3))
  _sends(m, _arms(right_elbow=FACE_AGAIN_RAD - 0.001))
  for _ in range(2):
    assert _ran(HumanoidMission.verb_face_routine(m, heading)) is False
  assert m.steps == steps and m.legs == legs
  assert [t["ended"] for t in m.face_turns[1:]] == 2 * [
    {"by": "again", "hand": "left", "joint": "elbow", "rad": 0.0, "m": 0.0, "s": 0.0}]


FAR = FACE_AGAIN_M + 1e-6


@pytest.mark.parametrize("walks", [
  [(FAR, 0.0, 0.0)],
  [(0.0, -FAR, 0.0)],                                      # ...sideways
  [(0.03, 0.0, 0.0), (FAR, 0.0, 0.0)],                     # ...in two walks
  [(FAR, 0.0, 0.0), (0.0, 0.0, 0.0)],                      # ...rested there, and come back
  [(0.04, 0.04, 0.0)],                                     # ...by the straight line
  [(0.0, 0.0, FACE_AGAIN_TURN_RAD)],
  [(0.0, 0.0, -FACE_AGAIN_TURN_RAD)]])
def test_a_stance_walked_or_turned_away_turns_again(walks):
  m, steps = _ended()
  _stands(m)
  for at in walks:
    _walks(m, at)
  assert m._ended_turn is None
  m.reach.arm_errors = _arms
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.steps > steps and m.face_turns[-1]["ended"] is None


def test_an_arm_sent_elsewhere_turns_again():
  m, _ = _ended()
  _sends(m, _arms(right_wrist_roll=-FACE_AGAIN_RAD - 0.001))
  assert m._ended_turn is None


def test_a_stance_moved_less_than_the_line_straight_keeps_it():
  """...though its x and its y add up to more."""
  m, _ = _ended()
  _stands(m)
  _walks(m, (0.03, 0.03, 0.0))
  assert m._ended_turn["gone"] == pytest.approx((0.03, 0.03, 0.0))


def test_a_heading_that_crosses_pi_is_no_whole_turn():
  """...walked across it, and twisted back across it as it stands."""
  m, _ = _ended()
  _stands(m, (0.0, 0.0, 3.1))
  _walks(m, (0.0, 0.0, -3.1))
  assert m._ended_turn["gone"][2] == pytest.approx(2.0 * math.pi - 6.2)
  _stands(m, (0.0, 0.0, 3.12))
  assert m._gone()[2] == pytest.approx(0.02)


@pytest.mark.parametrize("read, counts", [(0.009, False), (0.011, True)])
def test_a_walk_under_a_centimeter_counts_no_way_and_its_heading_still(read, counts):
  """...each by its own reading, straight, from where it was asked to where it
  rests: seven of them add up to nothing."""
  assert read < FACE_WALK_LEAST_M or counts
  m, _ = _ended()
  _stands(m)
  _walks(m, (0.6 * read, -0.8 * read, 0.1))
  assert m._ended_turn["gone"] == pytest.approx(
    (0.6 * read, -0.8 * read, 0.1) if counts else (0.0, 0.0, 0.1))
  for k in range(2, 8):
    _walks(m, (0.6 * k * read, -0.8 * k * read, 0.1))
  assert (m._ended_turn is None) is counts


def test_walks_that_end_where_they_began_keep_it():
  """...by where each came to rest: neither its ticks summed, nor its furthest,
  nor steps out and back."""
  m, _ = _ended()
  _stands(m)
  _walks(m, *((0.04 * (k % 2), 0.0, 0.0) for k in range(9)))
  _walks(m, (0.2, 0.0, 1.0), (0.01, 0.0, 0.1))
  _walks(m, (0.04, 0.0, 0.0))
  _walks(m, (0.0, 0.0, 0.0))
  assert m._ended_turn["gone"] == pytest.approx((0.0, 0.0, 0.0))


@pytest.mark.parametrize("way", [1, -1])
def test_standing_adds_nothing_before_a_walk_or_after(way):
  """...its legs reckoning the stance 10 cm and 0.6 rad on over planted soles,
  the way its walks turned it or the other."""
  m, _ = _ended()
  _stands(m, (0.0, 0.0, 0.0), (0.1, 0.0, 0.6 * way))
  _walks(m, (0.12, 0.0, 0.7 * way))
  _stands(m, (0.22, 0.0, 1.3 * way))
  assert m._gone() == pytest.approx((0.02, 0.0, 0.1 * way))
  _walks(m, (0.24, 0.0, 1.3 * way))
  assert m._ended_turn["gone"] == pytest.approx((0.04, 0.0, 0.1 * way))
  _walks(m, (0.26, 0.0, 1.3 * way))
  assert m._ended_turn is None


@pytest.mark.parametrize("way", [1, -1])
def test_what_a_stance_twists_back_as_it_stands_comes_off_what_its_walks_turned_it(way):
  """...down to nothing and no further, whichever way that was; by where the
  stand left it, never by its ticks: a reading that shakes takes nothing off."""
  m, _ = _ended()
  _stands(m)
  _walks(m, (0.0, 0.0, 0.3 * way))
  _stands(m, *((0.0, 0.0, (0.3 - 0.02 * (k % 2)) * way) for k in range(41)))
  assert m._gone()[2] == pytest.approx(0.3 * way)
  _stands(m, (0.0, 0.0, 0.1 * way))
  assert m._gone()[2] == pytest.approx(0.1 * way)
  _walks(m, (0.0, 0.0, 0.3 * way))                # ...0.2 more, from there
  assert m._ended_turn["gone"][2] == pytest.approx(0.3 * way)
  _stands(m, (0.0, 0.0, -0.4 * way))              # ...0.7 back, of 0.3
  assert m._gone()[2] == 0.0
  _walks(m, (0.0, 0.0, 0.05 * way))
  assert m._ended_turn["gone"][2] == pytest.approx(0.45 * way)


@pytest.mark.parametrize("planted", [True, False])
def test_a_turning_steps_twist_back_comes_off_its_turn(planted):
  """...a walk that only turned on the spot, read at its rest or, its soles
  never planted, at the settle's bound."""
  m, _ = _ended()
  _stands(m)
  _walks(m, (0.0, 0.0, 0.3), on_the_spot=True, rest=planted)
  if not planted:
    m.data.time += SETTLE_S + SETTLE_MORE_S + DT
    _tick(m, False)
  assert m._ended_turn["gone"] == pytest.approx((0.0, 0.0, 0.3))
  m.legs = "stand"
  _stands(m, (0.0, 0.0, 0.1))
  assert m._gone()[2] == pytest.approx(0.1)


def test_a_stride_still_coming_to_rest_as_the_turn_ended_is_no_walk():
  m, _ = _ended()
  m.last_motion_t = m.data.time
  _stands(m, (0.0, 0.0, 0.0), (0.03, 0.0, 0.0), (0.06, 0.0, 0.0))
  _walks(m, (0.10, 0.0, 0.0))
  assert m._ended_turn["gone"] == pytest.approx((0.04, 0.0, 0.0))


def test_a_walk_asked_on_the_tick_after_the_end_is_read_from_there():
  m, _ = _ended()
  _walks(m, (0.01, 0.0, 0.0), (0.05, 0.0, 0.0))
  assert m._ended_turn["gone"] == pytest.approx((0.04, 0.0, 0.0))


def test_a_turn_on_the_spot_counts_by_its_heading_alone():
  """...its legs reading 8 cm that its feet did not go; with a way walked before
  the rest, by both."""
  m, _ = _ended()
  _stands(m)
  _walks(m, (0.08, 0.0, 0.3), on_the_spot=True)
  assert m._ended_turn["gone"] == pytest.approx((0.0, 0.0, 0.3))
  _walks(m, (0.10, 0.0, 0.1), rest=False)
  _walks(m, (0.12, 0.0, 0.1), on_the_spot=True)
  assert m._ended_turn["gone"] == pytest.approx((0.04, 0.0, 0.1))
  _walks(m, (0.20, 0.0, 0.2), on_the_spot=True)
  assert m._ended_turn["gone"] == pytest.approx((0.04, 0.0, 0.2))
  _walks(m, (0.20, 0.0, 0.5), on_the_spot=True)
  assert m._ended_turn is None


@pytest.mark.parametrize("legs, planted, after, read", [
  ("walk", True, SETTLE_S + DT, True), ("walk", True, SETTLE_S - DT, False),
  ("walk", False, SETTLE_S + DT, False), ("stand", True, DT, True), ("stand", False, DT, False),
  ("walk", False, SETTLE_S + SETTLE_MORE_S - DT, False),
  ("walk", False, SETTLE_S + SETTLE_MORE_S + DT, True),
  ("stand", False, SETTLE_S + SETTLE_MORE_S - DT, False),
  ("stand", False, SETTLE_S + SETTLE_MORE_S + DT, True)])
def test_a_walk_is_read_once_its_legs_have_come_to_rest(legs, planted, after, read):
  """...or, a sole that never reads planted, once the settle's bound is out."""
  m, _ = _ended()
  _stands(m)
  _walks(m, (0.06, 0.0, 0.0), rest=False)
  m.legs = legs
  m.data.time += after
  _tick(m, planted)
  assert (m._ended_turn is None) is read


@pytest.mark.parametrize("gone, again", [(0.04, False), (FAR, True)])
def test_asked_before_its_walk_has_come_to_rest_it_is_read_as_it_is(gone, again):
  """...and a no commits nothing: the walk is read again at its rest."""
  m, steps = _ended()
  _stands(m)
  _walks(m, (gone, 0.0, 0.0), rest=False)
  m.reach.arm_errors = _arms
  was = dict(m._ended_turn)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is again
  assert (m.steps > steps) is again
  if not again:
    assert m._ended_turn == was
    m.data.time += SETTLE_S + DT
    m.reckoned = (0.06, 0.0, 0.0)               # ...its coast
    _tick(m)
    assert m._ended_turn is None


@pytest.mark.parametrize("side", hm.SIDES)
def test_a_hand_its_own_reflex_drew_in_is_not_compared_and_one_sent_out_is(side):
  m, _ = _ended()
  m.reach.q_cmd = _arms(**{f"{side}_shoulder_pitch": 0.2})
  m.reach.drawn[side] = m.reach.q_cmd[side].copy()
  _stands(m)
  assert m._ended_turn is not None
  m.reach.drawn[side] = None                   # ...as the reach sends it out
  _stands(m)
  assert m._ended_turn is None
  m, _ = _ended()                              # ...nor does it hide the other hand's
  other = next(s for s in hm.SIDES if s != side)
  m.reach.drawn[side] = m.reach.q_cmd[side].copy()
  _sends(m, _arms(**{f"{other}_elbow": 0.2}))
  assert m._ended_turn is None


@pytest.mark.parametrize("command, shifts", [((0.0, 0.2, 0.0), True), ((0.0, 0.0, 0.5), False)])
def test_a_step_aside_is_a_walk_asked(command, shifts):
  """...beneath a routine that commands none: the command its legs are given,
  a turn on the spot told from one that goes somewhere."""
  m = NS(_aside=object(), _aside_command=lambda _, t: command, legs="walk",
         data=NS(time=5.0), getup=None, _steps=1, stepping=False,
         odo=NS(sideways=False), step_walk=False,
         walker=NS(ask=lambda *c: None, step=lambda carrying: None),
         reach=NS(carried=lambda s: False, step=lambda: None))
  HumanoidMission._before_step(m, (0.0, 0.0, 0.0))
  assert m._walk_asked and m._shift_asked is shifts


@pytest.mark.parametrize("more", [0, 20, None])
def test_an_ended_turn_is_refused_from_its_end_on(more):
  """...a program cut off as it stands still after it, at once or part-way, as
  one it has answered (None)."""
  m = _turning(arms=lambda k: _arms(left_elbow=FACE_CAUGHT_RAD))
  turn = HumanoidMission.verb_face_routine(m, 2.0)
  while m.face_turns == [] or m.face_turns[0]["ended"] is None:
    next(turn)
  if more is None:
    assert _ran(turn) is False
  for _ in range(more or 0):
    next(turn)
  turn.close()
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  assert m.face_turns[-1]["ended"]["by"] == "again"


def test_a_fall_as_it_stands_still_leaves_nothing_behind():
  """...the ended turn's answer does not bring back what the fall cleared."""
  m = _turning(arms=lambda k: _arms(left_elbow=FACE_CAUGHT_RAD))
  twist, fell = m._twist_routine, []

  def falls(vx, vy, w):
    yield from twist(vx, vy, w)
    if w == 0.0 and not fell:
      fell.append(True)
      m._ended_turn = None
  m._twist_routine = falls
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  assert fell and m._ended_turn is None


#: Both robots, the camera one by name: its save, its fall, its odometry's tick
#: and what its walks are read by have lines of their own (#837).
both_robots = pytest.mark.parametrize("sensors", SENSORS)


def _bodied(sensors="lidar"):
  """The body on a bare floor, a turn of its own just ended where it stands --
  the LIDAR robot, or the one with no LIDAR, its cameras' head on."""
  import mujoco
  from pluggybot.body import body_for
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for(sensors)))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data, sensors=sensors)
  m = body.mission
  body.run(body.hold_routine(0.1))      # ...its arms read at their rest
  _ends(m)
  return body, m


def _ends(m):
  """...the state `verb_face_routine` ends one with."""
  m._ended_turn = {"at": None, "gone": (0.0, 0.0, 0.0), "rest": None, "walked": False,
                   "shifted": False, "sent": m._sent(), "hand": "left", "joint": "elbow"}


@both_robots
def test_standing_keeps_it_through_a_bow_and_any_correction_and_a_walk_lets_it_go(sensors):
  """...a bow to a look's deepest, up again, its belief put 10 cm and 0.5 rad off
  as a scan or a station's fix does; then its own legs, asked to walk, once they
  rest and not on the way."""
  body, m = _bodied(sensors)
  body.run(body.gaze_routine(0.45))
  assert m.reach.posture[1] == pytest.approx(0.45)
  body.run(body.gaze_routine(0.0))
  x, y, yaw = m.pose
  m._set_pose(x + 0.1, y, yaw + 0.5)
  body.run(body.hold_routine(0.1))
  assert m._ended_turn["gone"] == (0.0, 0.0, 0.0) and not m._ended_turn["walked"]
  for _ in range(round(1.0 / body.model.opt.timestep)):
    body.run(m._twist_routine(0.3, 0.0, 0.0))
  assert m._ended_turn["walked"] and m._gone()[:2] != (0.0, 0.0)
  assert math.hypot(*m._gone()[:2]) > FACE_AGAIN_M
  body.run(m.to_stand_routine())
  body.run(body.hold_routine(0.1))
  assert m._ended_turn is None


def test_the_hand_overs_own_arm_keeps_it_and_a_programs_after_it_does_not():
  """...an arm left out, sent home by the walk that takes the legs."""
  body, m = _bodied()
  r = m.reach
  r.set_joints("right", r.rest["right"] + 0.3)
  body.run(body.hold_routine(1.5))
  assert m._ended_turn is None                    # ...a program's own
  _ends(m)
  out = m._sent()
  body.run(m.to_walk_routine())
  assert m.legs == "walk" and np.abs(r.q_cmd["right"] - out["right"]).max() > 0.2
  body.run(body.hold_routine(0.1))
  assert m._ended_turn is not None
  body.run(m.to_walk_routine())                   # ...one asked of the walker's legs: none
  body.run(m.to_stand_routine())
  r.set_joints("right", r.rest["right"] + 0.3)
  body.run(body.hold_routine(0.2))
  assert m._ended_turn is None


def test_a_hand_over_cut_off_takes_what_it_sent_as_it_ends():
  body, m = _bodied()
  over = m.to_walk_routine()
  next(over)
  m.reach.q_cmd["right"] = m.reach.q_cmd["right"] + 0.02      # ...between two ticks
  over.close()
  assert np.array_equal(m._ended_turn["sent"]["right"], m.reach.q_cmd["right"])
  assert not m._handing_over
  over = m.to_walk_routine()
  next(over)
  m._ended_turn = None                             # ...a fall's, in it
  over.close()
  assert m._ended_turn is None


@both_robots
def test_a_correction_in_a_walk_is_no_way_walked_and_no_rest_is_read_unplanted(sensors):
  """...its belief put 10 cm off as it walks; and the tick's own reading of its
  soles is what the rest waits for."""
  body, m = _bodied(sensors)
  m._ended_turn.update(at=m.reckoned, walked=True, shifted=True)
  x, y, yaw = m.pose
  m._set_pose(x + 0.1, y, yaw)
  assert m._gone() == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
  m.planted.read = lambda *_: False
  body.run(body.hold_routine(0.2))
  assert m._ended_turn["walked"]
  del m.planted.read
  body.run(body.hold_routine(0.2))
  assert not m._ended_turn["walked"]


@pytest.mark.parametrize("blocked", [False, True])
def test_a_hand_the_body_draws_in_for_a_push_keeps_it_and_one_reached_out_does_not(blocked):
  """...an arm drawn in as its push lets up, or one the push holds back, left
  where its drivers read it; then its joints sent somewhere, asked."""
  body, m = _bodied()
  r = m.reach
  told = []
  r.on_draw = told.append
  hand = body.model.body("right_hand").id
  body.data.xfrc_applied[hand, :3] = (-30.0, 0.0, 0.0)
  for _ in range(20):
    body.run(body.hold_routine(0.1))
    if told and not blocked:
      body.data.xfrc_applied[hand] = 0.0
    if told and r._draw_wait["right"] < 0.0:
      break
  body.data.xfrc_applied[hand] = 0.0
  assert [t["did"] for t in told] == ["drawn", "held"][:1 + blocked]
  assert m._ended_turn is not None
  r.set_joints("right", r.rest["right"] + 0.3)
  body.run(body.hold_routine(0.2))
  assert m._ended_turn is None


@pytest.mark.parametrize("heading, again", [(1.0, True), (0.25, False)])
def test_a_turn_in_place_that_is_no_face_is_a_walk_asked(heading, again):
  """...read at the next ask, by its heading."""
  body, m = _bodied()
  assert body.run(m.face_routine(heading)) is True
  assert m._ended_turn["walked"] and not m._ended_turn["shifted"]
  steps = m._steps
  asked = m.verb_face_routine(heading + 0.5)
  if again:
    next(asked)
    assert m._ended_turn is None
    asked.close()
  else:
    assert _ran(asked) is False and m._steps == steps


@both_robots
def test_a_fall_and_a_stand_up_each_clear_it(sensors):
  body, m = _bodied(sensors)
  kept = dict(m._ended_turn)
  m._fell()
  assert m._ended_turn is None
  m._ended_turn = kept
  body.start_at(*body.pose)
  assert m._ended_turn is None


@both_robots
def test_a_restart_keeps_it(sensors):
  """...through the save's own JSON, to the bit, a walk begun and all; one from
  the build before, which kept the metres its legs had gone, from where it
  stands; and a save from before that, or with none, brings none."""
  import json
  _, was = _bodied(sensors)
  x, y, turn = was.reckoned
  was._ended_turn.update(at=(x - 0.03, y, turn), gone=(0.03, 0.0, 0.1), rest=turn + 0.02,
                         walked=True, shifted=True)
  state, arrays = was.kept_state()
  state = json.loads(json.dumps(state))
  # ...what the build before reads at its restore, a box rolled back
  assert state["endedTurn"]["went"] == [0.0, 0.0]
  body, now = _bodied(sensors)
  now._ended_turn = None
  now.restore_kept(state, arrays)
  assert {k: v for k, v in now._ended_turn.items() if k != "sent"} == {
    k: v for k, v in was._ended_turn.items() if k != "sent"}
  for s in hm.SIDES:
    assert np.array_equal(now._ended_turn["sent"][s], was._ended_turn["sent"][s])
  body.run(body.hold_routine(0.2))                 # ...the walk it had begun read at its rest
  assert now._ended_turn is None
  old = {k: state["endedTurn"][k] for k in ("sent", "hand", "joint")}
  now.restore_kept({**state, "endedTurn": {**old, "went": [0.04, 0.0]}}, arrays)
  assert now._ended_turn["gone"] == (0.0, 0.0, 0.0) and now._ended_turn["at"] is None
  assert now._ended_turn["rest"] is None
  steps = now._steps
  assert _ran(now.verb_face_routine(2.0)) is False and now._steps == steps
  body.run(body.hold_routine(0.2))
  assert now._ended_turn["gone"] == (0.0, 0.0, 0.0)
  del state["endedTurn"]
  now.restore_kept(state, arrays)
  assert now._ended_turn is None
