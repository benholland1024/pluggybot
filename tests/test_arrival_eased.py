"""A reach that arrives with its hand pressing along its fingers is eased
(`reach.ARRIVED_EASE_N`, `Reach._arrived`; SimNotes, "A hand that arrives
pressing"): a jaw come down on a place card at 31-44 N pressed on through the
look and the pull after it, and the robot went over backward."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.evaluation.attempts import arrivals_eased
from pluggybot.humanoid import reach as rc
from pluggybot.procedure import steps as st

from test_body import stub_life
from test_hands import _coming_in

DT = rc.EVERY_S
#: Where the stub's senses put the hand, 5 cm short of its goal; its fingers
#: point straight down.
AT, GOAL = np.array([0.40, 0.30, 0.90]), np.array([0.45, 0.30, 0.90])
#: A grip turned so that its fingers point straight ahead, and a push that way, N.
LEVEL, AHEAD = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), np.array([45.0, 0.0, 0.0])


def _down(n):
  return np.array([0.0, 0.0, -float(n)])


def _arriving(push, phase="approach"):
  """A left hand whose command reaches its goal at the next tick, its arm
  reading `push`, N."""
  r, _ = _coming_in(0.0, 0.0)
  r.phase["left"], r.d, r.told = phase, NS(time=12.3456), []
  r.cmd["left"].pos = GOAL - [1e-6, 0.0, 0.0]
  r.on_arrival_eased = r.told.append
  r.feel(push)
  return r


@pytest.mark.parametrize("push, eased", [
  (_down(34.0), True), (_down(28.0), False), (np.array([45.0, 0.0, 0.0]), False), (-_down(45.0), False)])
def test_a_hand_that_arrives_pressing_along_its_fingers_is_held_where_it_is(push, eased):
  """...and has arrived all the same; under the line, across the fingers or
  back along them its command stays. Its command walks to the hand, never
  steps. 28 N was the hardest of 24 arrivals at a table that ended in no fall:
  eased from 10 N on, 16 flights of 56 were re-dealt for nothing."""
  assert rc.ARRIVED_EASE_N == 33.0
  r = _arriving(push)
  r._update(DT)
  assert r.phase["left"] == "hold" and r.done("left") and r.stopped["left"] is None
  assert np.allclose(r.goal["left"].pos, AT if eased else GOAL)
  assert np.allclose(r.cmd["left"].pos, GOAL)
  assert arrivals_eased(r.told) == ({"easedAtArrival": [[12.346, "left", 34.0, None, None]]} if eased else {})
  r._update(DT)
  assert np.linalg.norm(r.cmd["left"].pos - GOAL) == pytest.approx(rc.HAND_SPEED * DT if eased else 0.0)
  assert r.done("left") and len(r.told) == eased


@pytest.mark.parametrize("turned, push, eased", [
  (True, _down(45.0), True), (True, AHEAD, False), (False, AHEAD, True), (False, _down(45.0), False)])
def test_the_fingers_way_is_the_commands_else_the_one_the_arm_found(turned, push, eased):
  """A reach asked at no turn has its fingers where its arm's joints put them,
  on the robot's model of itself -- here straight ahead -- and is held at no
  turn after it; one asked at a turn has them there, whatever the arm reads."""
  r = _arriving(push)
  r.self_model.grip_pose = lambda side: (AT, LEVEL)
  if not turned:
    r.cmd["left"].rot = r.goal["left"].rot = None
  r._update(DT)
  assert r.phase["left"] == "hold" and len(r.told) == eased
  assert np.allclose(r.goal["left"].pos, AT if eased else GOAL)
  assert np.allclose(r.goal["left"].rot, np.eye(3)) if turned else r.goal["left"].rot is None


def test_a_push_that_begins_once_it_has_arrived_eases_nothing():
  r = _arriving(_down(0.0))
  r._update(DT)
  r.feel(_down(60.0))
  for _ in range(50):
    r._update(DT)
  assert r.phase["left"] == "hold" and np.allclose(r.goal["left"].pos, GOAL) and not r.told


def test_a_pulls_end_is_not_eased():
  """It presses on purpose, by the force it was asked."""
  r = _arriving(_down(45.0), "pull")
  r._update(DT)
  assert r.phase["left"] == "hold" and np.allclose(r.goal["left"].pos, GOAL) and not r.told


@pytest.mark.parametrize("arrives", [False, True], ids=["on its way", "as its command arrives"])
def test_a_push_past_the_stops_line_on_the_way_in_still_stops_it_short(arrives):
  """30 N for 0.15 s is "stopped short", as before: eased and arrived there,
  the robot would read a hand that got where it was sent."""
  r, _ = _coming_in(0.002, 0.0)
  r.d, r.told = NS(time=1.0), []
  r.on_arrival_eased = r.told.append
  r.feel(_down(52.0))
  for _ in range(round(rc.BLOCKED_S / DT) - 1):
    r._update(DT)
  assert r.phase["left"] == "approach"
  if arrives:
    r.cmd["left"].pos = GOAL - [1e-6, 0.0, 0.0]
  r._update(DT)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "pushed", "n": 52.0}
  assert not r.told


def test_it_is_switched_off_alone(monkeypatch):
  monkeypatch.setattr(rc, "ARRIVED_EASE_N", math.inf)
  r = _arriving(_down(45.0))
  r._update(DT)
  assert np.allclose(r.goal["left"].pos, GOAL) and not r.told
  assert r.ease("left") and np.allclose(r.goal["left"].pos, AT)      # ...a close's own, as before


def test_an_easing_names_the_verb_it_arrived_in_and_the_next_one_begun():
  """...so that a row says where it changed nothing: a close begun next eases
  that hand itself. One outside any verb (a charge's own reach) names none."""
  life = stub_life()
  told = life.body.eased_arrivals = [{"t": 0.5, "side": "right", "n": 50.0}]

  def run(name, n=None):
    def routine(life, args):
      if n is not None:
        told.append({"t": 1.0, "side": "left", "n": n})
      yield (0.0, 0.0, 0.0)
      return {"ok": True}
    life.body.run(st.run_verb(life, st.Verb(name, {}, routine, ""), {}))
  run("reach", 40.0)
  run("spot")
  run("reach", 60.0)
  assert arrivals_eased(told)["easedAtArrival"] == [
    [0.5, "right", 50.0, None, "reach"], [1.0, "left", 40.0, "reach", "spot"],
    [1.0, "left", 60.0, "reach", None]]


def test_an_easing_reaches_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=NS(), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, rise_stops=[], drawn_stops=[], solves_again=[],
         press_stops=[], eased_arrivals=[])
  HumanoidMission._wire_draw(m)
  m.reach.on_arrival_eased({"t": 252.31, "side": "left", "n": 38.2})
  want = [[252.31, "left", 38.2, None, None]]

  def attempt(task, flown, *_, **__):
    for _ in flown(b):
      pass
    return {}
  run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}

  def ran(routine):
    routine.close()
    return run
  b = NS(falls=0, head_kept=[], searches_opened=[], lean_walks=[], hung_s=0.0, middle_m=0.0, walls_paid=[], step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
         true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=[],
         toe_stops=[], places_carried={}, moves_carried={}, face_held={}, sway_m=0.0, hand_eased={}, rise_stops=[], drawn_stops=[],
         solves_again=[], press_stops=[],
         eased_arrivals=m.eased_arrivals, face_turns=[], half_turns={}, full_outs={},
         homes_turned={}, second_ways={}, lifts_kept=[], lifts_near=[], floor_share=None, low_kept=[])
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter(()))
  monkeypatch.setattr(hc.at, "attempt", attempt)
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  life = NS(data=NS(time=5.0), body=b, tasks=NS(seq=0))
  monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
  monkeypatch.setattr(solve, "_Record", lambda life: NS(error=lambda: (0.0, 0.0), verbs=[],
                                                        touches=[], more=0))
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  assert hc.fly("drawer", 0)["easedAtArrival"] == want
  assert solve.hand_job("drawer", "station", None, noise="t")["easedAtArrival"] == want
  b.eased_arrivals = []
  assert "easedAtArrival" not in hc.fly("drawer", 0)
  assert "easedAtArrival" not in solve.hand_job("drawer", "station", None, noise="t")
