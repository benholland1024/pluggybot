"""Rules of the arms' loop built one beside another and joined, each called where
two of them sit in one routine: dropped there, either is silent."""

import json

import numpy as np
import pytest

import test_let_go as lg
from pluggybot.body import body_for
from pluggybot.humanoid import reach as rc
from test_caught_hand import HOME, _sent_out, _stopped
from test_hands import _out_hand
from test_humanoid_body import _floor


@pytest.fixture
def reach():
  body = body_for(*_floor())
  yield body.mission.reach
  body.close()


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
