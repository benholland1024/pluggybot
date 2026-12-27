"""#763: a body that takes a posture with its hand closed on what it pulls
takes it no faster than its own balance allows (`reach.ROOM_LOW_M`): its
height's, its pitch's and its waist's ramps. Ramped whole, its hand held to a
lid, it went over its own toes: its centre of mass left its soles, and its
pelvis came to the counter's face after (SimNotes, "A posture taken with the
hand closed on a lid")."""

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.policy import HEIGHT_RATE, PITCH_RATE
from pluggybot.telemetry.protocol import ROBOT_ROOT

from test_reach_swing import _floor


@pytest.fixture(scope="module")
def floor():
  return _floor()


@pytest.fixture
def hand(floor, monkeypatch):
  """The robot standing, every hand as a test puts it: `hand(phase, pull,
  verb)`, its gripper reading held or not."""
  monkeypatch.setattr(floor, "standing", True)

  def put(phase, pull=None, verb=True, held=True, side="left"):
    floor.phase[side] = phase
    floor.pulls[side] = None if pull is None else {"verb": verb, **pull}
    monkeypatch.setattr(floor.grippers[side], "held", lambda: held)
  yield put
  for s in hm.SIDES:
    floor.phase[s], floor.pulls[s], floor.tied[s] = "rest", None, False
  floor.pace, floor._com_was = 1.0, []


GRIPPED, OPEN = {"pull": {"gripped": True}}, {"pull": {"gripped": False}}


def _paced(reach) -> float:
  reach._take_pace(rc.EVERY_S)
  return reach.pace


def test_a_body_with_a_hand_closed_on_what_it_pulls_goes_at_the_share_its_balance_allows(floor, hand, monkeypatch):
  """`Reach._take_pace`: whole with 7 cm of room left or more, not at all
  under 3, its share between -- either hand's, off the hands tied alone, and
  whole where the standing policy has not the legs."""
  left, asked = {}, []
  monkeypatch.setattr(floor, "_room", lambda held, dt: asked.append(held) or (0.10, left["m"]))
  for side in hm.SIDES:
    hand("carry", GRIPPED, side=side)
    for left["m"], pace in ((0.12, 1.0), (0.07, 1.0), (0.05, 0.5), (0.03, 0.0), (-0.05, 0.0)):
      assert _paced(floor) == pytest.approx(pace), (left, side)
      assert asked[-1] == [side]
    floor.standing = False
    assert _paced(floor) == 1.0
    floor.standing = True
    hand("rest", side=side)


def test_a_body_at_rest_near_its_soles_edge_is_never_held_there(floor, hand, monkeypatch):
  """...but one that stands nearer its edge than 3 cm (b_S_k87 of #763's
  flights, bowed and turned 45 deg: 2-3 cm, its hand bearing 3 N) goes at a
  quarter while neither its speed nor its hand takes any of that, and not at
  all once they take a centimetre: held by the line alone, the posture that
  brought it back in never came."""
  room = {}
  monkeypatch.setattr(floor, "_room", lambda held, dt: room["m"])
  hand("carry", GRIPPED)
  for own, left, pace in ((0.02, 0.02, 0.25), (0.02, 0.015, 0.125), (0.02, 0.01, 0.0), (0.02, -0.03, 0.0),
                          (-0.01, -0.01, 0.25), (0.039, 0.039, 0.25), (0.041, 0.041, 0.275), (0.02, 0.06, 1.0)):
    room["m"] = (own, left)
    assert _paced(floor) == pytest.approx(pace), room


def test_a_hand_is_tied_until_it_lets_go_or_is_moved_otherwise_and_every_other_goes_whole(floor, hand, monkeypatch):
  """...from a procedure's pull on, the hand held where it ended or its joints
  held (`blocked`), until its gripper reads nothing or another move has it; a
  pull of a hand that holds nothing, a carry, a hold after either and the
  loop's own pulls -- a charge's plug, a walk's lift -- go whole."""
  monkeypatch.setattr(floor, "_room", lambda held, dt: (0.10, 0.0))
  hand("carry", GRIPPED)
  assert _paced(floor) == 0.0
  hand("hold")
  assert _paced(floor) == 0.0 and _paced(floor) == 0.0
  hand("blocked")          # its place out of the arm's reach, its joints held: it rides the body
  assert _paced(floor) == 0.0
  hand("hold", held=False)
  assert _paced(floor) == 1.0
  hand("hold")
  assert _paced(floor) == 1.0                      # let go, it is tied no more
  for after in (("carry", {"ways": []}), ("approach",), ("retreat",), ("rest",)):
    hand("carry", GRIPPED)
    assert _paced(floor) == 0.0
    hand(*after)
    assert _paced(floor) == 1.0, after
    hand("hold")
    assert _paced(floor) == 1.0, after
  for pull, verb in ((OPEN, True), ({"ways": []}, True), (GRIPPED, False)):
    hand("carry", pull, verb=verb)
    assert _paced(floor) == 1.0, (pull, verb)
    hand("hold")
    assert _paced(floor) == 1.0, (pull, verb)


def test_a_pull_its_balance_slowed_leaves_no_posture_coming_behind_it(floor, hand, monkeypatch):
  """...a pull over with its posture still on its way and its hand still
  closed holds the body where it has got to: left going, the body rose on and
  its hand dragged the lid it had just shut 52 deg open (a fork of #763's n4
  S_k28). A pull never slowed, one whose posture is in and one whose grip is
  lost leave the posture asked, as they did."""
  got_to, at, turn = (-0.11, 0.32, 0.68), np.array([0.4, 0.2, 0.8]), np.eye(3)
  pull = {"pull": {"gripped": True, "went": 0.05, "last": at, "way": -turn[2], "trail": [at]},
          "t": 10.0, "start": at, "peak": 0.0}
  monkeypatch.setattr(floor, "posture_now", lambda: np.array(got_to))
  near = tuple(np.array(got_to) + [0.02, -0.05, 0.015])
  kept = {k: getattr(floor, k)["left"] for k in ("goal", "cmd", "report")}
  try:
    for left, asked, held, stands_in in ((0.0, (0.0, 0.0, 0.0), True, got_to), (0.06, (0.0, 0.0, 0.0), True, got_to),
                                         (0.12, (0.0, 0.0, 0.0), True, (0.0, 0.0, 0.0)), (0.0, near, True, near),
                                         (0.0, (0.0, 0.0, 0.0), False, (0.0, 0.0, 0.0))):
      floor.goal["left"] = floor.cmd["left"] = rc.HandGoal(at.copy(), turn.copy(), 1.0)
      hand("carry", dict(pull))
      floor.hold_posture(*asked)
      monkeypatch.setattr(floor, "_room", lambda h, dt, m=left: (0.10, m))
      _paced(floor)
      monkeypatch.setattr(floor, "_room", lambda h, dt: (0.10, 0.12))      # ...whole again by its end
      monkeypatch.setattr(floor.grippers["left"], "held", lambda h=held: h)
      _paced(floor)
      floor._end("left", "distance", at, turn)
      assert floor.posture == pytest.approx(np.array(stands_in)), (left, asked, held)
  finally:
    floor.hold_posture(0.0, 0.0)
    for k, v in kept.items():
      getattr(floor, k)["left"] = v


def test_a_restart_keeps_a_hand_tied_and_where_its_balance_stood(floor, hand, monkeypatch):
  """...a world saved between a pull's end and the hand's letting go carries
  on paced, its speed read off the same tenth of a second."""
  monkeypatch.setattr(floor, "_room", lambda held, dt: (0.10, 0.0))
  hand("carry", GRIPPED)
  _paced(floor)
  hand("hold")
  floor._com_was = [np.array([0.01, 0.02])]
  kept = json.loads(json.dumps(floor.kept_state()))
  floor.tied, floor.pace, floor._com_was = {s: False for s in hm.SIDES}, 1.0, []
  floor.restore_kept(kept)
  assert floor.tied == {"left": True, "right": False} and floor.pace == 0.0
  assert np.array(floor._com_was) == pytest.approx(np.array([[0.01, 0.02]]), abs=0.0)
  assert _paced(floor) == 0.0


def test_the_room_is_its_own_balance_where_its_speed_takes_it_and_its_hands_force(floor):
  """`Reach._room`, the body standing still: its centre of mass inside its
  soles' edge as the sim has it, within 1 cm, read off its own senses; what it
  pulls drawing its hand forward 40 N takes the point its soles must push at
  40 N x its hand's height over its weight nearer its toes, drawing it back
  as much further from them; and a body going forward has the room where its
  speed takes it, not where it stands."""
  sm = floor.self_model
  floor._pose()
  com, soles = sm.balance()
  toes = soles[:, 0].max()
  truth = floor.d.subtree_com[floor.m.body(ROBOT_ROOT).id]
  assert sm.weight == pytest.approx(9.81 * floor.m.body_subtreemass[floor.m.body(ROBOT_ROOT).id])
  feet = np.mean([floor.d.geom_xpos[floor.m.geom(f"{s}_sole").id] for s in hm.SIDES], axis=0)
  assert com[:2] == pytest.approx((truth - feet)[:2], abs=0.01)
  assert soles[:, 2] == pytest.approx(np.zeros(8), abs=2e-3)      # their lower corners, on the floor

  def left(force=(0.0, 0.0, 0.0), moved=0.0):
    floor.force = {s: np.zeros(3) for s in hm.SIDES} | {"left": np.array(force)}
    # ...stood this far behind where it stands now a tenth of a second ago
    floor._com_was = [com[:2] - [moved * (1 - k / 10), 0.0] for k in range(10)]
    own, on = floor._room(["left"], rc.EVERY_S)
    assert own == pytest.approx(min(ahead, behind), abs=2e-3)      # its soles stand turned a little
    return on

  floor.sensed_grip["left"] = np.array([0.45, 0.2, 0.85])
  ahead, behind = toes - com[0], com[0] - soles[:, 0].min()
  assert left() == pytest.approx(min(ahead, behind), abs=2e-3)
  arm = 40.0 * 0.85 / sm.weight
  # its hand pushes back on what draws it forward
  assert left((-40.0, 0.0, 0.0)) == pytest.approx(min(ahead - arm, behind + arm), abs=2e-3)
  assert left((40.0, 0.0, 0.0)) == pytest.approx(min(ahead + arm, behind - arm), abs=2e-3)
  went = 0.05 / 0.1 * math.sqrt(com[2] / 9.81)
  assert left(moved=0.05) == pytest.approx(min(ahead - went, behind + went), abs=2e-3)


def test_the_pace_holds_all_three_ramps_and_a_get_ups_waist_goes_home_whole(floor):
  """The standing policy's shown posture and the waist's command at a pace:
  half of a step at 0.5, none at 0, whole where none is given -- the get-up's
  hold of the waist among them, whatever pace a pull left as it fell."""
  stand = floor.stand
  stand.ask(-0.10, 0.40)
  whole = np.array([-HEIGHT_RATE, PITCH_RATE]) * stand.policy.period
  for pace in ((), (1.0,), (0.5,), (0.0,)):
    stand.posture, stand.steps = np.zeros(2), 0
    stand.step(*pace)
    assert stand.posture == pytest.approx(whole * (pace[0] if pace else 1.0), abs=1e-12), pace
  stand.ask(0.0, 0.0)
  stand.posture = np.zeros(2)
  at, speed, goal, top = np.zeros(1), np.zeros(1), np.ones(1), {}
  for pace in (1.0, 0.5, 0.0):
    a, s = at, speed
    for _ in range(100):
      a, s = rc.turned(a, s, goal, rc.EVERY_S, pace)
      top[pace] = max(top.get(pace, 0.0), float(s[0]))
  assert top == {1.0: pytest.approx(rc.WAIST_RATE), 0.5: pytest.approx(rc.WAIST_RATE / 2), 0.0: 0.0}
  floor.pace, floor.waist_cmd, floor.waist_speed, floor.steps = 0.0, np.array([0.3]), np.zeros(1), 0
  try:
    for _ in range(10 * floor.every):
      floor.hold_waist()
    assert 0.0 < float(floor.waist_cmd[0]) < 0.3
  finally:
    floor.pace, floor.waist_cmd, floor.waist_speed = 1.0, np.zeros(1), np.zeros(1)


def test_the_other_hand_waits_for_a_posture_its_balance_holds_back_no_longer_than_for_any(floor, hand, monkeypatch):
  """A hand at its pre-grasp goes in once its body is still in the posture
  asked, or `POSTURE_WAIT_S` after -- its ramps in, or held from it by what
  the other hand is closed on: waiting for them alone it stands there until
  its reach's 20 s run out, as long as a lid's pull leaves the body no room
  (the change's own review). With no hand tied it waits for its ramps, as it
  did."""
  monkeypatch.setattr(rc, "POSTURE_WAIT_S", 5 * rc.EVERY_S)
  monkeypatch.setattr(floor, "_room", lambda held, dt: (0.10, 0.0))
  monkeypatch.setattr(floor, "_look", lambda side: looked.append(side) or True)
  monkeypatch.setattr(floor, "_line", lambda side, dt: False)
  grip = {s: floor.self_model.grip_pose(s) for s in hm.SIDES}
  kept = {k: dict(getattr(floor, k)) for k in ("goal", "cmd", "q_to", "q_cmd", "outs", "looking")}
  floor.goal.update({s: rc.HandGoal(*grip[s], 1.0) for s in hm.SIDES})
  floor.cmd.update({s: rc.HandGoal(*grip[s], 1.0) for s in hm.SIDES})

  def ticks(tied, height, looking=False) -> int | None:
    """How many ticks the right hand waits before it goes in (None: ten are not enough)."""
    looked.clear()
    floor._posture_wait = 0.0
    floor.hold_posture(height, 0.0)                  # ...its ramps never move: no step is taken
    floor.q_to["right"], floor.outs["right"] = floor.q_cmd["right"].copy(), []
    floor.tied["left"], floor.looking["right"] = tied, looking
    hand("hold" if tied else "rest")
    floor.phase["right"] = "approach" if looking else "move"
    for k in range(1, 11):
      floor._update(rc.EVERY_S)
      if looked:
        assert floor.phase["right"] == "approach" and not floor.looking["right"]
        return k
    return None
  looked: list[str] = []
  try:
    for looking in (False, True):
      assert ticks(True, 0.0, looking) == 1          # its ramps in
      assert ticks(True, -0.02, looking) == 1        # ...not, its body near enough, and still
      assert ticks(True, -0.10, looking) == 5        # ...nor that: it has been given its time
      assert ticks(False, -0.02, looking) is None and ticks(False, -0.10, looking) is None
  finally:
    floor.hold_posture(0.0, 0.0)
    floor._posture_wait = 0.0
    for k, v in kept.items():
      getattr(floor, k).update(v)


def test_the_loop_takes_the_pace_off_its_senses_and_hands_it_to_the_body(floor, hand, monkeypatch):
  """The wiring: a tick of the arms' loop with a hand closed on a pull reads
  its room off the model as its senses pose it, its arm where it is and not
  where it was sent, turns the waist at that pace, and the mission steps the
  standing policy at it."""
  from pluggybot.humanoid.mission import HumanoidMission
  seen, turned = [], []
  arm = floor.self_model.arm["left"]
  monkeypatch.setattr(floor, "_room", lambda held, dt: seen.append(
    (held, dt, floor.self_model.q[arm].copy())) or (0.10, 0.04))
  monkeypatch.setattr(floor, "_pulled", lambda side, dt, h, r: 1.0)
  monkeypatch.setattr(floor, "_turn_waist", lambda dt, feed, pace=1.0: turned.append(pace))
  sent = floor.q_cmd["left"].copy()
  hand("carry", GRIPPED)
  try:
    floor.q_cmd["left"] = sent + 0.5
    floor._update(rc.EVERY_S)
  finally:
    floor.q_cmd["left"] = sent
  assert [(h, dt) for h, dt, _ in seen] == [(["left"], rc.EVERY_S)]
  assert seen[0][2] == pytest.approx(floor.sensed[arm], abs=0.01)
  assert turned == [pytest.approx(0.25)] and floor.pace == pytest.approx(0.25)
  m, given = object.__new__(HumanoidMission), []
  m.getup, m.legs, m.stepping, m.step_walk = None, "stand", False, False
  m.odo = NS(sideways=False)
  m.stand = NS(step=lambda pace=1.0: given.append(pace))
  m.reach = NS(step=lambda: None, standing=None, pace=0.25)
  m._before_step((0.0, 0.0, 0.0))
  assert given == [0.25]
