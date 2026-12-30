"""A hand caught on its way out goes home from where it is (`humanoid.reach.
Reach.lineless`; docs/SimNotes.md's section of that name), on the bare reach:
nothing flown.

  1. an empty hand a `reach` sent out from rest, stopped before its line in
     began -- caught, by a stop condition, by any rule that stops it there, and
     sent on from there and stopped again -- goes home from where its joints
     are, judged and gone from the same place;
  2. every other hand comes out along its line, as ever: one whose line in
     began, one out already as it was sent, one sent from anywhere but rest, one
     that holds something or held it there, one anything but a reach sent since,
     and the robot's other hand;
  3. a stand-up's fresh reach has none, a restart keeps it, and a hand drawn in
     at rest goes out as any at rest;
  4. each such way home is told in a flight's row, and nothing else is."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal

from test_hands import AWAY, _accepting, _walking_out
from test_hands_check import _stub_set_out
from test_humanoid_body import _floor

#: The sim clock the bare reach reads, s.
NOW = 12.5
HOME = {"home": [[NOW, "left"]]}


def _walk(r, ticks=10):
  """`ticks` of the loop, the left arm's drivers 0.02 rad behind its command."""
  arm = r.self_model.arm["left"]
  for _ in range(ticks):
    r.sensed[arm] = r.q_cmd["left"] - 0.02
    r._update(0.01)


def _sent_out(holds=False):
  """`_walking_out`'s left hand hanging at its rest, sent out by `reach` itself
  (`_accepting`'s plan) and a tenth of a second on its way, its body in the
  posture it was asked, nothing in its gripper (`holds`: something)."""
  r, _ = _walking_out("rest")
  r.q_cmd["left"], r.goal["left"], r.d = r.rest["left"].copy(), None, NS(time=NOW)
  r.posture, r.grippers["left"].holding = r.posture_now(), holds
  _reach(r)
  _walk(r)
  assert r.phase["left"] == "move" and not np.allclose(r.q_cmd["left"], r.rest["left"])
  return r


def _reach(r):
  assert r.reach("left", _accepting(r)) and r.phase["left"] == "move"


def _stopped(r, by="caught"):
  """`r`'s left hand stopped on its way out: `by` its reading (`_tipped`), a
  stop condition, or another rule that halts it."""
  if by == "caught":
    r.feel(1.05 * rc.OUT_TIP_NM / 0.9 * -AWAY)
    _walk(r, 1)
    assert r.stopped["left"] == {"by": "caught"}
    r.feel(np.zeros(3))
  elif by == "until":
    assert r.halt("left", "until")
  else:
    assert r.halt("left", by)
    r.stopped["left"] = None
  _walk(r, 3)
  assert r.phase["left"] == "blocked" and r.cmd["left"] is not None and r.out("left")
  return r


def _in_on_its_line(r):
  """`r`'s left hand at its pre-grasp, its line in just begun."""
  r._ramps_done, r._posture_there, r._look = (lambda: True), (lambda dt: True), (lambda side: True)
  for _ in range(200):
    _walk(r, 1)
    if r.phase["left"] != "move":
      break
  assert r.phase["left"] == "approach"
  return r


def _home(r):
  """`r`'s left hand sent home: whether straight from where it was, judged from
  there too, and what its row says of it."""
  at, judged = r.q_cmd["left"].copy(), r._home_from("left")
  r.retreat("left")
  straight = r.phase["left"] == "home"
  assert straight or r.phase["left"] == "retreat"
  assert np.array_equal(r.q_cmd["left"], at), "a setpoint written as it was sent"
  assert np.array_equal(judged, at) == straight, "judged from another place than it goes from"
  return straight, r.hand_eased


# ---- 1: from where it is -----------------------------------------------------------------


@pytest.mark.parametrize("by", ["caught", "until", "another rule"])
def test_a_hand_stopped_on_its_way_out_from_rest_goes_home_from_where_it_is(by):
  """Backed 8 cm along its fingers instead, a hand a chest's lid had stopped
  lifted the lid by its side and dropped it. Whatever stopped it: the mark is
  the hand's, never the stop's."""
  assert _home(_stopped(_sent_out(), by)) == (True, HOME)


@pytest.mark.parametrize("by", ["caught", "until"])
def test_a_hand_sent_on_from_there_and_stopped_again_goes_home_from_there(by):
  """A second reach from where the first was stopped has no line in either --
  and once it has one, it comes out along it."""
  r = _stopped(_sent_out())
  _reach(r)
  _walk(r)
  assert _home(_stopped(r, by)) == (True, HOME)
  r = _stopped(_sent_out())
  _reach(r)
  assert r.halt("left", "until") is True and r.lineless["left"], "stopped at once"
  _reach(r)
  _in_on_its_line(r)
  assert r.halt("left", "until")
  assert _home(r) == (False, {})


@pytest.mark.parametrize("then", ["a refused reach", "a refused carry", "a shut that eases it"])
def test_what_sends_the_arm_nowhere_leaves_it_so(then):
  """A refused call moves nothing, and a shut's `ease` holds the hand where it
  is: it still came in along no line."""
  r = _stopped(_sent_out())
  if then == "a refused reach":
    goal = _accepting(r)
    r._planned = lambda side, goal, approach, postures, flip, **kw: (None, goal, None, None)
    assert not r.reach("left", goal)
  elif then == "a refused carry":
    r.posture_for = lambda side, pos, rot=None, **kw: None
    assert not r.carry("left", r.cmd["left"].pos + [0.0, 0.0, 0.05])
  else:
    r.feel(np.array([0.0, 0.0, -3.0 * rc.EASE_N]))       # ...pressing on along its fingers
    assert r.ease("left") and r.phase["left"] == "hold"
  assert _home(r) == (True, HOME)


def test_the_way_judged_against_another_robot_is_the_way_it_goes():
  """A withdraw asks whether the way home keeps off another robot before it
  lets go (`home_clear`): judged from the end of a line the hand never goes,
  the way was judged again as it went, and nothing refused that one."""
  r = _stopped(_sent_out())
  r.keep_out = [np.array([0.0, -5.0])]
  assert r.home_clear("left")
  way = [w.copy() for w in r.judged_home["left"][1]]
  r.way_home = lambda *a, **kw: pytest.fail("judged again as it went")
  r.retreat("left")
  assert np.array_equal([r.q_to["left"], *r.homes["left"]], way)


# ---- 2: along its line, as ever ----------------------------------------------------------


def test_a_hand_whose_line_in_began_comes_out_along_it():
  r = _in_on_its_line(_sent_out())
  assert r.halt("left", "until") and r.phase["left"] == "blocked"
  assert _home(r) == (False, {})


def test_a_hand_out_already_as_it_was_sent_comes_out_along_its_fingers():
  """The reference's checkout sends a hand on from where it holds: caught
  there, its next step backs it out as it did."""
  r = _in_on_its_line(_sent_out())
  r.phase["left"] = "hold"
  _reach(r)
  _walk(r)
  assert _home(_stopped(r)) == (False, {})


@pytest.mark.parametrize("when", ["as it goes out", "where it was stopped", "there, and let go"])
def test_a_hand_that_holds_something_comes_out_along_its_fingers(when):
  r = _sent_out(holds=when == "as it goes out")
  _stopped(r)
  if when != "as it goes out":
    r.grippers["left"].holding = True
    _walk(r, 1)
    r.grippers["left"].holding = when != "there, and let go"
    _walk(r, 1)
  assert _home(r) == (False, {})


@pytest.mark.parametrize("move", ["carry", "pull", "move_goal"])
def test_a_hand_anything_else_sent_comes_out_along_its_fingers(move):
  """Carried on, pulled or its goal moved, though the move ends where it
  began: it is a hand at its work."""
  r = _stopped(_sent_out())
  here, up = tuple(float(v) for v in r.posture), r.cmd["left"].pos + [0.0, 0.0, 0.05]
  r.posture_for = lambda side, pos, rot=None, **kw: here
  r.path_for = lambda side, poses, rot=None, **kw: here
  if move == "carry":
    assert r.carry("left", up)
  elif move == "pull":
    assert r.pull("left", (0.0, 0.0, 1.0), 10.0, 0.05)
  else:
    r.move_goal("left", up)
  r.phase["left"] = "blocked"
  assert _home(r) == (False, {})


def test_a_hand_sent_home_and_out_again_begins_afresh():
  """Its way home takes the mark: a hand sent out again before it is home has
  come from no rest (`Reach.lineless`)."""
  r = _stopped(_sent_out())
  assert _home(r) == (True, HOME)
  _reach(r)
  assert not r.lineless["left"]


@pytest.mark.parametrize("phase", ["held", "carried", "joints"])
def test_a_hand_sent_out_from_anywhere_but_rest_is_not_marked(phase):
  r, _ = _walking_out(phase)
  r.goal["left"], r.d, r.posture = None, NS(time=NOW), r.posture_now()
  _reach(r)
  assert not r.lineless["left"]


def _right_out(r, holding=False, marked=False):
  """`r`'s right hand out too, its elbow bent, stopped on its line in where its
  joints put it."""
  r.q_cmd["right"] = r.rest["right"] + np.array([-0.5, 0.0, 0.0, 0.6, 0.0, 0.0])
  sm = r._planner_model()
  sm._set_arm("right", r.q_cmd["right"])
  pos, rot = sm.grip_pose("right")
  r.goal["right"], r.cmd["right"] = HandGoal(pos.copy(), rot.copy(), 1.0), HandGoal(pos, rot, 1.0)
  r.phase["right"], r.grippers["right"].holding, r.lineless["right"] = "blocked", holding, marked
  return r


def test_the_mark_is_each_hands_own():
  """The right hand's grip and the calls that send it leave the left's mark, and
  the right goes home along its own line beside it."""
  r = _sent_out()
  assert r.lineless == {"left": True, "right": False}
  _right_out(_stopped(r), holding=True)
  _walk(r, 1)
  assert r.lineless == {"left": True, "right": False}
  r._sent("right", watched=True)
  assert r.lineless["left"]
  r.phase["right"] = "blocked"
  assert not np.array_equal(r._home_from("right"), r.q_cmd["right"])
  r.retreat("right")
  assert r.phase["right"] == "retreat" and not r.hand_eased
  assert _home(r) == (True, HOME)


@pytest.mark.parametrize("what", ["grips", "goes in on its line"])
def test_the_other_hands_mark_outlives_what_takes_this_ones(what):
  r = _right_out(_stopped(_sent_out()), marked=True)
  if what == "grips":
    r.grippers["left"].holding = True
    _walk(r, 1)
  else:
    _reach(r)
    _in_on_its_line(r)
  assert r.lineless == {"left": False, "right": True}


# ---- 3: a stand-up, a restart, a hand drawn in --------------------------------------------


def test_a_stand_up_has_no_such_hand_and_keeps_what_was_told():
  body = body_for(*_floor())
  m = body.mission
  for afresh in (m._stood_up, lambda: body.start_at(0.0, 0.0, 0.0)):
    m.reach.lineless["left"] = True
    m.reach.hand_eased.setdefault("home", []).append([NOW, "left"])
    was = m.reach
    afresh()
    assert m.reach is not was and m.reach.lineless == {"left": False, "right": False}
    assert m.reach.hand_eased is m.hand_eased, "what the next one tells is lost"
  assert body.hand_eased == {"home": [[NOW, "left"]] * 2}


def test_a_restart_keeps_a_hand_caught_on_its_way_out():
  """A world saved with the hand where it was stopped: carried on, its next
  walk's hand-over sends it home. A save from before the mark has none."""
  from pluggybot.humanoid.arms import HandGoal
  from pluggybot.humanoid.policy import StandDriver
  model, data = _floor()
  r = rc.Reach(model, data, StandDriver(model, data))
  r.step()
  r.q_cmd["left"] = r.rest["left"] + 0.2
  r.lineless["left"], r.phase["left"] = True, "blocked"
  r.goal["left"] = r.cmd["left"] = HandGoal(np.array([0.3, 0.2, 0.9]), np.eye(3))
  kept = json.loads(json.dumps(r.kept_state()))
  before = json.loads(json.dumps(kept))
  del before["reach"]["lineless"]
  for state, phase in ((kept, "home"), (before, "retreat")):
    again = rc.Reach(model, data, StandDriver(model, data))
    again.restore_kept(state)
    again.retreat("left")
    assert again.phase["left"] == phase


def test_a_hand_drawn_in_at_rest_goes_out_as_any_at_rest():
  """The reflex draws in a hanging hand a push reads at (#798): it sends no arm
  out, so it marks none, and a reach from there leaves a rest."""
  r, _ = _walking_out("rest")
  r.q_cmd["left"], r.goal["left"], r.d = r.rest["left"].copy(), None, NS(time=NOW)
  r.posture = r.posture_now()
  r.way_clear, r.arm_force["left"] = (lambda side, q1: True), np.array([30.0, 0.0, 0.0])
  r._draw_in("left")
  assert r.drawn["left"] is not None and not r.lineless["left"]
  _reach(r)
  _walk(r)
  assert _home(_stopped(r)) == (True, HOME)


# ---- 4: told in a flight's row ------------------------------------------------------------


def test_a_hand_still_on_its_way_goes_home_untold():
  """Out of time in `move`, it went home from its command before the rule: a
  row that names it would name a flight the rule never touched."""
  assert _home(_sent_out()) == (True, {})


def test_each_way_home_is_told():
  r = _stopped(_sent_out())
  _home(r)
  r.phase["left"], r.homing["left"] = "rest", False
  _reach(r)
  _walk(r)
  assert _home(_stopped(r)) == (True, {"home": [[NOW, "left"]] * 2})


def test_a_flights_row_carries_it_and_only_where_a_hand_went_so(monkeypatch):
  """An attempt's row, a hands check's too (`attempts.attempt`), and a hand
  job's (`solve.hand_job`): one with none is the row it was, key for key."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import attempts as at
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve

  def attempt(eased):
    def flown(body):
      monkeypatch.setattr(type(body), "hand_eased", eased)
      yield body.STILL
    return at.attempt(at.Task(chest=0, body="humanoid", mount="counter", grader="place"),
                      flown, build=_stub_set_out)

  def hand_job(eased):
    run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}
    model, data = _floor()
    body = body_for(model, data)
    body.mission.hand_eased.update(eased)
    body.run = lambda routine: (routine.close(), run)[1]
    life = NS(model=model, data=data, root=body.handle.root, body=body, tasks=NS(seq=0))
    monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
    monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
    return solve.hand_job("drawer", "station", None, noise="t")
  for eased in (HOME, {}):
    for row in (attempt(eased), hand_job(eased)):
      assert ("handEased" in row) == bool(eased) and row.get("handEased", {}) == eased
