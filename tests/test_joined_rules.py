"""Rules of the camera build (#837) and of the deployed robot that sit in one
routine of the reach, each called with both: dropped, either is silent."""

import json
import math

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import body as hb
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal
from test_carry import _floor
from test_caught_hand import HOME, _sent_out, _stopped
from test_hands import _out_hand

import test_let_go as lg
import test_rise_stop as rs


@pytest.fixture
def reach():
  body = body_for(*_floor())
  yield body.mission.reach
  body.close()


def test_a_save_carries_what_both_keep(reach):
  """The half turn, the grip and its rise beside the trunk's wait and the far
  hand's time: one left out of `KEPT`, a restart parts from the day it saved."""
  was = {"half": {"left": True, "right": False}, "shut_at": {"left": 0.91, "right": None},
         "raised": {"left": True, "right": False}, "_held_down": 3.5,
         "far_for": {"left": 0.1, "right": None},
         "_far_run": {"left": (3, 2, 5, 27.0), "right": (0, 0, 0, 0.0)}}
  for name, value in was.items():
    setattr(reach, name, value)
  state = reach.kept_state()
  other = body_for(*_floor())
  try:
    other.mission.reach.restore_kept(state)
    for name, value in was.items():
      got = getattr(other.mission.reach, name)
      assert (got if name != "_far_run" else {s: tuple(v) for s, v in got.items()}) == value, name
  finally:
    other.close()


@pytest.mark.parametrize("phase", ["approach", "move"])
def test_a_reach_stopped_holds_the_body_and_keeps_only_a_half_turn_its_hand_took(
    reach, monkeypatch, phase):
  """`halt`: the body held where it has got to, whether its arm is on its way
  out or its hand waits at its pre-grasp; and a half turn (`half`) forgotten
  on the way out alone, where the hand had not come round."""
  posed = []
  monkeypatch.setattr(reach, "hold_posture", lambda *p: posed.append(p))
  monkeypatch.setattr(reach, "_came_round", lambda side, sm: False)
  at, rot = reach.self_model.grip_pose("left")
  reach.goal["left"] = HandGoal(at.copy(), rot @ rc.HALF_TURN, 1.0)
  reach.cmd["left"] = HandGoal(at.copy(), rot.copy(), 1.0)
  reach.phase["left"], reach.looking["left"] = phase, phase == "approach"
  reach.half["left"] = True
  assert reach.halt("left", "until")
  assert reach.phase["left"] == "blocked" and not reach.looking["left"]
  assert len(posed) == 1 and posed[0] == pytest.approx(tuple(reach.posture_now()))
  assert reach.half["left"] == (phase == "approach")


def test_a_hand_held_after_a_pull_that_ended_out_of_reach_counts_its_stops_afresh(reach):
  """A pull's pushes (`_pull_sizes`) and a stop's run (`_pushes`) are two
  records: under one name, a pull ended out of reach left the hold ten sizes
  where it unpacks three counts, and the next tick its arm missed raised."""
  dt = reach.every * reach.m.opt.timestep
  reach.step()
  far = HandGoal(np.array([1.5, 0.2, 0.9]), None, 1.0)
  reach.goal["left"], reach.cmd["left"], reach.phase["left"] = far, far, "hold"
  reach._off["left"] = rc.BLOCKED_S
  reach._pull_sizes["left"] = [2.5] * reach._mean_ticks()
  reach._update(dt)
  assert reach.phase["left"] == "blocked" and reach.stopped["left"] == {"by": "reach"}
  assert reach._pull_sizes["left"] == [2.5] * reach._mean_ticks()


@pytest.mark.parametrize("by", ["caught", "until"])
def test_a_hand_stopped_on_its_way_out_goes_home_from_there_with_what_stopped_it(by):
  """`retreat`: no line behind it (`lineless`), it goes home from where it is; and
  what it met is a touch still (`touched`), which its way home is judged by. A
  stop condition's stop is none."""
  r = _stopped(_sent_out(), by)
  assert r.lineless["left"] and r.touched["left"] is (by == "caught"), "the premise"
  r.retreat("left")
  assert r.phase["left"] == "home" and r.hand_eased == HOME and not r.lineless["left"]
  assert r.touched["left"] is (by == "caught")


def test_a_rise_a_press_ended_is_not_told_again_as_one_short_of_the_toes(reach, monkeypatch):
  """`_update`: the tick an arm at rest has pressed long enough is the tick the room
  under a moved hand has run short long enough too. The press is asked first: it
  ends the rise, says so (`press_ended`, which holds the trim), and what is left
  to count reads a body that comes up no more. Counted before it, one rise was
  told as both."""
  r, got_to = reach, (-0.07, 0.20, 0.0)
  r.standing, told = True, []
  r.on_press_stop, r.on_rise_stop = (lambda said: told.append("press")), (lambda said: told.append("rise"))
  r.hold_posture(0.0, 0.0)
  r.stand.posture = np.array([-0.05, 0.10])          # ...what the legs are shown, ahead of the body
  at, rot = r.self_model.grip_pose("left")
  _out_hand(r, at, rot)
  r.pulls["left"].update(verb=True, rising=[rc.MEAN_S - rc.EVERY_S, 0.05])
  r._trunk_push["right"] = rc.TRUNK_PRESS_S - rc.EVERY_S
  monkeypatch.setattr(r, "_feel", lambda: setattr(r, "force", {
    "left": np.zeros(3), "right": np.array([0.0, 0.0, 2 * rc.TRUNK_PRESS_N])}))
  monkeypatch.setattr(r, "posture_now", lambda: np.array(got_to))
  monkeypatch.setattr(r, "_own_room", lambda side: 0.05)
  monkeypatch.setattr(r, "_on_itself", lambda side: False)
  assert r._coming_up(), "the premise"
  r._update(rc.EVERY_S)
  assert told == ["press"] and tuple(r.posture) == got_to
  assert r.press_ended == (0.0, 0.0, 0.0) and r._pressed_on()


def test_a_save_carries_what_the_arms_the_presses_and_the_caught_hand_keep(reach):
  """A touch, a hand with no line in behind it, one that let go of what it pulled, a
  press so far, the posture it ended and the stand a walk asked: one left out of
  `KEPT`, a restart parts from the day it saved."""
  was = {"touched": {"left": True, "right": False}, "lineless": {"left": False, "right": True},
         "gave": {"left": True, "right": False},
         "_trunk_push": {"left": 0.0, "right": 0.15}, "press_ended": (-0.16, 0.0, 0.0),
         "posture_must": True}
  for name, value in was.items():
    setattr(reach, name, value)
  state = json.loads(json.dumps(reach.kept_state()))
  other = body_for(*_floor())
  try:
    other.mission.reach.restore_kept(state)
    got = {name: getattr(other.mission.reach, name) for name in was}
    assert {**got, "press_ended": tuple(got["press_ended"])} == was
  finally:
    other.close()


@pytest.mark.parametrize("way", [rs.OUT, rs.IN, rs.UP], ids=["out", "in", "up"])
def test_a_rise_under_a_carried_move_is_stopped_as_ever_and_the_hand_ends_at_its_place_in_the_room(way):
  """A procedure's `move_hand` goes to a place in the ROOM: its goal, its command and
  where it began are turned back by each turn its robot counts (`_Move`). The
  body coming up under it is stopped short of its toes (`_stop_rise`), which
  reads off the same goal and start which way the hand goes. Beside a body that
  does not turn: stopped at the same tick and told the same, and the hand goes on
  from there to its place in the room, by the way it went in the room."""
  stops = []
  for turn in (0.0, math.radians(0.2)):
    r = rs._rising("carry", way)
    asked, move, h, yaw = np.array(r.goal["left"].pos), hb._Move(r, "left", 0.0), rs.H.copy(), 0.0
    waited = 0
    for _ in range(2000):
      if r.phase["left"] != "carry":
        break
      yaw += turn
      move.carry(r, yaw)
      h = np.array(r.cmd["left"].pos)
      r.sensed_grip = {**r.sensed_grip, "left": h.copy()}
      r._on_toes(rs.DT)
      r._held("left", rs.DT, h, np.eye(3))
      waited += not r.risen
    stops.append((waited, r.risen))
    rep = r.report["left"]
    assert rep["why"] == "arrived" and r.postures == [rs.GOT_TO]
    assert np.linalg.norm(hb._rz(yaw) @ h - asked) < 0.003
    went = hb._rz(yaw) @ [rep["dx"], rep["dy"], rep["dz"]]
    assert np.linalg.norm(went - (asked - rs.H)) < 0.003
  assert yaw > math.radians(5.0), "turned far enough to tell"
  assert stops[0] == stops[1] and [s["inward"] for s in r.risen] == [way is rs.IN]


@pytest.mark.parametrize("name", ["its waist turned further", "bowed too"])
def test_the_arms_judge_does_not_send_a_hand_that_has_just_let_go_home_by_the_side(name):
  """Two rules choose a way home (`Reach._judged`): elbow first for a hand that let
  go of what it pulled (`gave`), and the judge on the body coming up beside the
  arm (`_turning_home`). That judge knows straight and the side way alone, and at a
  shut lid the side way, its pick here, carries the open hand on through the lid's
  handle: whatever it reads, only a straight way it finds clear keeps the elbow's
  from being taken."""
  judged = lg._pulled(lg._at_the_lid(name))
  judged.gave = lg._Never(judged.gave)
  way, q0 = lg._home(judged)
  assert judged.turned[lg.SIDE]["by"] == "turning" and not lg._elbow_first(way, q0), \
    "the premise: unmarked, the judge has the last word here"
  assert len(way) > 1, "...and it is no straight way home"
  r = lg._pulled(lg._at_the_lid(name))
  way, q0 = lg._home(r)
  assert lg._elbow_first(way, q0) and r.turned[lg.SIDE] is None
