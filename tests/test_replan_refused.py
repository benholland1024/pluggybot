"""A program's plain move is not called back up out of the posture asked for its end
(`Reach._back_up`; SimNotes, "A body sent down is not called back up"): that posture
is often out of the arm's reach of the START, where the command waits for the body,
and the look there found the one the body had just left. Back up in it with its hand
held out, the robot ended the move on its toes, or fell."""

import numpy as np
import pytest

from pluggybot.evaluation.attempts import replans_refused
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_toes import DT, H, _moved, both_flyers

DOWN = np.array([0.0, 0.0, -1.0])
#: The posture asked for the move's end; where the body has got to on its way
#: there; and the one it left, the least bent that reaches where the command waits.
ASKED, GOT_TO, LEFT = (-0.20, 0.55, 0.0), (-0.09, 0.36, 0.0), (0.0, 0.0, 0.0)
MISSED = 1.5 * rc.REPLAN_M                               # ...by the arm: a look's, no move's end


def _lowered(found=LEFT, verb: bool = True, asked=ASKED):
  """`test_toes._moved`'s hand on its way down, its body on its way to `asked`, its
  arm short of its command: each look finds `found`. The postures asked after are in
  `r.postures`, what is told in `r.refused`."""
  r = _moved("carry", DOWN, verb)
  r.room = 1.0
  r.stand.trunk.rate = np.zeros(3)
  r.posture, r.posture_now = np.array(asked), lambda: np.array(GOT_TO)
  r.pulls["left"].update(postured=0.0, fixed=False)      # ...asked as the move began
  hold = r.hold_posture

  def ask(*p):
    hold(*p)
    r.posture = np.array(p)
  r.hold_posture, r.postures = ask, []
  r.looks, r.refused = [], []
  r.posture_for = lambda side, pos, **_: r.looks.append(np.array(pos)) or found
  r.self_model.follow = lambda side, pos, rot, turn: (np.zeros(len(hm.ARM)), MISSED, 0.0, None)
  r.on_replan_refused = r.refused.append
  return r


def _ticks(r, seconds: float):
  for _ in range(round(seconds / DT)):
    r._held("left", DT, H, np.eye(3))


TOLD = {"t": 7.0, "side": "left", "to": list(ASKED), "not": list(LEFT)}


def test_a_body_on_its_way_down_is_not_called_back_up_by_the_hand_that_waits_on_it():
  r = _lowered()
  _ticks(r, 0.5)
  assert r.looks and np.allclose(r.looks[0], H), "the premise: it looks for where its command waits"
  assert r.postures == [] and tuple(r.posture) == ASKED and r.refused == [TOLD]
  assert np.allclose(r.cmd["left"].pos, H) and r.phase["left"] == "carry"
  _ticks(r, rc.REPLAN_S)                                 # ...asked once a second, as any look
  assert r.postures == [] and r.refused == [TOLD] * 2 and len(r.looks) == 2


def test_nor_in_the_rest_of_the_time_it_was_given_its_command_on_its_way_into_reach():
  """There, the look found it one tick after the body had come to rest: 2 of 7 moves
  were ended by that one, with only a body on its way held to it."""
  r = _lowered()
  r.goal["left"].pos = H + 2.0 * DOWN                    # ...further than it goes in that time
  r.posture_now = lambda: np.array(ASKED)
  _ticks(r, 0.1)
  assert r.postures == [] and r.refused == [TOLD]
  _ticks(r, rc.POSTURE_WAIT_S - 0.1 - DT)
  assert r.postures == [] and len(r.refused) == 4
  _ticks(r, rc.REPLAN_S)                                 # ...past it, as ever
  assert r.postures == [LEFT] and len(r.refused) == 4


@pytest.mark.parametrize("asked, found, refused", [
  ((-0.16, 0.30, 0.0), (0.0, 0.30, 0.0), True),          # ...higher alone
  ((0.0, 0.30, 0.0), (0.0, 0.15, 0.26), True),           # ...less bowed alone, its waist turned
  (ASKED, (-0.22, 0.80, 0.0), False),                    # ...deeper
  (ASKED, (-0.20, 0.55, 0.26), False),                   # ...its waist turned, no more
  ((-0.16, 0.0, 0.0), (0.0, 0.15, 0.0), False),          # ...higher and more bowed
  ((0.0, 0.30, 0.0), (-0.08, 0.0, 0.0), False),          # ...lower and less bowed
  ((0.0, 0.0, 0.0), (0.0, 0.30, 0.0), False)])           # ...on its way up, one below
def test_one_above_it_alone(asked, found, refused):
  r = _lowered(found, asked=asked)
  _ticks(r, 0.1)
  assert len(r.looks) == 1 and (r.postures == [], len(r.refused)) == (refused, int(refused))
  assert refused or r.postures == [found]


@pytest.mark.parametrize("found", [None, ASKED])
def test_a_look_that_finds_none_or_the_one_that_was_asked_tells_nothing(found):
  r = _lowered(found)
  _ticks(r, 0.1)
  assert len(r.looks) == 1 and r.postures == [] and not r.refused


@pytest.mark.parametrize("how", ["a look's own ask", "held where it stood", "the loop's own"])
def test_never_out_of_another_ask(how):
  """A posture a look asked was for where the command was, and the end may need one
  above it; so may a body held where it stood at a loaded ask, light since; and a
  charge's plug goes as it did, bit for bit."""
  r = _lowered(verb=how != "the loop's own")
  if how == "a look's own ask":
    r.pulls["left"].update(t=1.0, postured=0.5)
  elif how == "held where it stood":
    r.pulls["left"]["held_here"] = True
  _ticks(r, 0.1)
  assert r.postures == [LEFT] and not r.refused


def test_each_reaches_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from types import SimpleNamespace as NS
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=_lowered(), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, press_stops=[],
         eased_arrivals=[], rise_stops=[], replans_refused=[], postures_led=[],
         solves_again=[], lifts_near=[])
  HumanoidMission._wire_draw(m)
  assert replans_refused(m.replans_refused) == {}
  _ticks(m.reach, 0.1)
  want = [[7.0, "left", list(ASKED), list(LEFT)]]
  body, fly = both_flyers(monkeypatch, replans_refused=HumanoidBody.replans_refused.fget(NS(mission=m)))
  assert [row["replansRefused"] for row in fly()] == [want, want]
  body.replans_refused = []
  assert not any("replansRefused" in row for row in fly())
