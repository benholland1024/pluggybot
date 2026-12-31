"""A hand that let go of what it pulled goes home elbow first (`humanoid.reach.
Reach.gave`, `_elbow_way`; docs/SimNotes.md, "A hand that let go of a lid goes
home elbow first"), on the bodies and arms four flights recorded as a hand let go
of a chest's shut lid: the reach's own loop walked, nothing flown.

  1. after a procedure's pull, closed on something and the hand giving across
     its way, some of the arm ahead of the robot's front: 8 cm out along its
     fingers as ever, then the elbow alone, then by the side -- and the hand
     never comes back toward the place it let go of;
  2. every other last move, an arm with none of it ahead, a way to a carry pose
     and a plan's question leave today's way, to the bit -- and so does a body
     that goes home beside the arm and leaves straight clear
     (tests/test_way_home_waist.py);
  3. with another robot by, that way is asked first and today's after it, and
     the way judged before the let-go is the way it goes;
  4. the mark is each hand's own, outlives a restart and ends as its way home is
     chosen, and a flight's row tells each way home gone so, and nothing else."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal
from pluggybot.humanoid.policy import StandDriver

from test_hands import _standing_reach
from test_humanoid_body import _floor

SIDE, NOW, ELBOW = "right", 12.5, hm.ARM.index("elbow")
#: The body's posture (height, bow, waist) and the right arm's joints as the hand
#: let go of the lid's knob: in the first three the lid was thrown open again as
#: it went home, at 6.0, 1.9 and 5.8 rad/s.
LET_GOS = {
  "its waist turned": ((0.0, 0.0, 0.7854), (-0.4869, -0.5218, 0.8163, 1.1913, -1.1414, 0.0586)),
  "its waist turned further": ((0.0, 0.0, 1.0472), (-0.3995, -0.4869, 0.4767, 1.1354, -1.1661, 0.2154)),
  "bowed too": ((-0.0074, 0.0397, 1.0415), (-0.5117, -0.5473, 0.6961, 1.1377, -1.0485, 0.2404)),
  # ...and one put square: nothing of the body goes home beside the arm
  "square": ((0.0, 0.0, 0.0), (-0.6166, -0.4805, 0.9187, 1.0377, -1.1082, 0.0)),
}
#: An arm out with none of it ahead of the robot's front: a drawer pulled close.
CLOSE = (0.9, -0.1, 0.0, 1.4, 0.0, 0.0)


class _Never(dict):
  """A mark set as ever and read as off."""

  def __getitem__(self, side):
    return False


def _at_the_lid(name="its waist turned further", joints=None, side=SIDE):
  """The bare reach in a recorded let-go's posture, its right hand out where it
  was (`joints`: its arm there instead) -- or, `side` the left, all of it seen in
  a mirror."""
  (height, bow, waist), recorded = LET_GOS[name]
  flip = 1.0 if side == SIDE else -1.0
  q = np.array([v * (flip if j in hm.MIRRORED else 1.0) for j, v in zip(hm.ARM, joints or recorded)])
  posture = (height, bow, flip * waist)
  r = _standing_reach()
  arms = {f"{s}_{j}": float(v) for s in hm.SIDES for j, v in zip(hm.ARM, q if s == side else r.rest[s])}
  rc.statue(r.self_model, posture, np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES]),
            arms=arms, fast=True)
  r.q_cmd[side], r.d = q, NS(time=NOW)
  r.posture, r.waist_cmd = np.array(posture), np.array(posture[2:])
  r.stand.posture = r.stand.goal = np.array(posture[:2])
  pos, rot = r.self_model.grip_pose(side)
  r.goal[side], r.cmd[side] = HandGoal(pos.copy(), rot.copy()), HandGoal(pos.copy(), rot.copy())
  r.phase[side] = "hold"
  # ...the loop's reads and its drivers a test's, the body standing as recorded,
  # and a pull taking no other posture
  r._pose, r._trim, r._feel = (lambda arms=None: None), (lambda dt: None), (lambda: None)
  r.arms = {s: NS(command=lambda *a: None) for s in hm.SIDES}
  r.sensed_force = {s: np.zeros(3) for s in hm.SIDES}
  r.path_for = lambda *a, **kw: None
  return r


def _pulled(r, side=SIDE, holds=True, **kw):
  """`r`'s hand after a pull of its own ended and its gripper opened."""
  r.grippers[side].holding = holds
  assert r.pull(side, (0.0, 0.0, -1.0), 30.0, 0.05, **{"verb": True, **kw})
  r.grippers[side].holding, r.phase[side] = False, "hold"
  return r


def _home(r, side=SIDE):
  """The way home `r`'s hand takes, sent home as a withdraw sends it and its line
  out walked first; and where its arm was as that way was chosen."""
  r.retreat(side)
  for _ in range(400):
    if r.phase[side] == "home":
      break
    r._update(0.01)
  assert r.phase[side] == "home"
  return [r.q_to[side], *r.homes[side]], r.q_cmd[side].copy()


def _same(a, b):
  return [np.asarray(w).tolist() for w in a] == [np.asarray(w).tolist() for w in b]


def _elbow_first(way, q0, side=SIDE):
  """Whether `way` bends the elbow alone from `q0`, then goes by the side."""
  bent = np.where(np.arange(len(hm.ARM)) == ELBOW, max(q0[ELBOW], rc.TUCK_ELBOW), q0)
  return _same(way, [bent, *rc._side_way(side, bent, way[-1])])


# ---- 1: elbow first ----------------------------------------------------------------------


@pytest.mark.parametrize("name, side", [*((n, SIDE) for n in LET_GOS), ("bowed too", "left")])
def test_a_hand_that_let_go_of_a_lid_goes_home_elbow_first(name, side):
  """Straight and the side way both begin by carrying the open hand on, ahead or
  aside: at a chest's shut lid it went through the handle and threw the lid open.
  Where the waist or the trunk goes home beside the arm the way is judged again
  (`_turning_home`), and that knows today's ways alone: a flight ended there."""
  r = _pulled(_at_the_lid(name, side=side), side)
  at = r.cmd[side].pos.copy()
  way, q0 = _home(r, side)
  r.self_model._set_arm(side, q0)
  assert np.linalg.norm(r.self_model.grip_pose(side)[0] - at) == pytest.approx(rc.APPROACH_M, abs=2e-3), \
    "its line out, as ever"
  assert _elbow_first(way, q0, side) and np.array_equal(way[-1], r.rest[side])
  assert r.hand_eased == {"elbow": [[NOW, side]]}


@pytest.mark.parametrize("name", LET_GOS)
def test_the_hand_never_comes_back_toward_the_place_it_let_go_of(name):
  """...on the robot's model of itself, its body going to the stand beside it."""
  r = _at_the_lid(name)
  at, q0, rest = r.cmd[SIDE].pos.copy(), r._home_from(SIDE), r.rest[SIDE]
  sm = r._planner_model()

  def nearer(way):
    stood, off = r._body_home(sm), []
    for body, q in r._beside(q0, way):
      stood(*body)
      sm._set_arm(SIDE, q)
      off.append(float(np.linalg.norm(sm.grip_pose(SIDE)[0] - at)))
    return off[0] - min(off)
  assert nearer([rest]) > 0.02, "the premise: straight home comes back at it"
  assert nearer(rc._elbow_way(SIDE, q0, rest)) < 5e-4


def test_an_elbow_bent_further_already_stays_as_it_is():
  joints = np.array(LET_GOS["square"][1])
  joints[ELBOW] = 2.0
  way, q0 = _home(_pulled(_at_the_lid("square", tuple(joints))))
  assert q0[ELBOW] > rc.TUCK_ELBOW, "the premise"
  assert way[0][ELBOW] == q0[ELBOW] and _elbow_first(way, q0)


# ---- 2: today's way ----------------------------------------------------------------------


def _then(r, last):
  """`r`'s hand after `last`, its last move, which ends where it began."""
  if last == "none":
    return r
  if last == "a pull not to give":
    return _pulled(r, give=False)
  if last == "an empty hand's pull":
    return _pulled(r, holds=False)
  if last == "the loop's own pull":
    return _pulled(r, verb=False)
  _pulled(r)
  here, pos, q = tuple(r.posture), r.cmd[SIDE].pos.copy(), r.q_cmd[SIDE].copy()
  r.posture_for = lambda *a, **kw: here
  if last == "a carry":
    assert r.carry(SIDE, pos)
  elif last == "its goal moved":
    r.move_goal(SIDE, pos)
  elif last == "its joints set":
    r.set_joints(SIDE, q)
    return r
  else:
    r._planned = lambda side, goal, *a, **kw: ((here, q, q, True), goal, None, None)
    r.way_out = lambda *a, **kw: [q.copy()]
    assert r.reach(SIDE, HandGoal(pos, r.cmd[SIDE].rot))
  r.phase[SIDE] = "hold"
  return r


@pytest.mark.parametrize("last", ["none", "a pull not to give", "an empty hand's pull", "the loop's own pull",
                                  "a carry", "its goal moved", "its joints set", "a reach"])
def test_after_any_other_last_move_it_goes_as_it_did(last):
  """Our own programs lift and lay with `give=0` or a carry, and a charge's plug and
  a walk's lift are the loop's own pulls: their ways home are measured."""
  got, before = _then(_at_the_lid(), last), _at_the_lid()
  before.gave = _Never(before.gave)
  way, q0 = _home(got)
  assert _same([q0, *way], (lambda w, q: [q, *w])(*_home(_then(before, last))))
  assert not _elbow_first(way, q0) and got.hand_eased == {}


def test_an_arm_with_none_of_it_ahead_goes_as_it_did():
  """At a drawer pulled close the side way swept a jaw into its face and pushed
  it 4 cm back in (#560)."""
  r, before = _pulled(_at_the_lid("square", CLOSE)), _pulled(_at_the_lid("square", CLOSE))
  before.gave = _Never(before.gave)
  way, q0 = _home(r)
  assert not r._ahead(SIDE, q0) and _same(way, _home(before)[0]) and len(way) == 1
  assert r.hand_eased == {} and not r.gave[SIDE]


def test_a_way_to_a_carry_pose_goes_as_it_did():
  """Asked before a step or a walk of a hand that still holds what it pulled."""
  r = _pulled(_at_the_lid())
  carry = r.rest[SIDE] + [0.0, 0.0, 0.0, 1.2, 0.0, 0.0]
  r.keep_out = [np.array([0.0, -5.0])]
  assert r.home_clear(SIDE, carry) and r.gave[SIDE]
  way = r.judged_home[SIDE][1]
  r.gave[SIDE] = False
  assert r.home_clear(SIDE, carry) and _same(way, r.judged_home[SIDE][1])


def test_a_plans_question_is_asked_of_todays_ways(monkeypatch):
  """A reach asks first whether its hand could come home from there (`_returns`),
  and then takes the mark: judged by the elbow's way, it could go where every way
  home it has crosses another robot."""
  r = _pulled(_at_the_lid())
  r.keep_out = [np.array([0.0, -5.0])]
  monkeypatch.setattr(rc, "_elbow_way", lambda *a: pytest.fail("asked by a way the hand will not go"))
  assert r._returns(SIDE, r._home_from(SIDE), tuple(r.posture)) and r.gave[SIDE]


# ---- 3: another robot by -----------------------------------------------------------------


@pytest.mark.parametrize("meanwhile", ["nothing", "the other hand goes home"])
def test_the_way_judged_before_the_let_go_is_the_way_it_goes(meanwhile):
  """A withdraw, a step and a walk ask first whether the way home keeps off
  another robot (`home_clear`). Judged while the other hand was out, it is judged
  again on the body that goes home with this one (`_go_home`)."""
  r = _pulled(_at_the_lid())
  r.keep_out = [np.array([0.0, -5.0])]
  if meanwhile != "nothing":
    r.phase["left"] = "hold"
  assert r.home_clear(SIDE) and r.gave[SIDE] and r.hand_eased == {}, "asked, not gone"
  judged, asked, real = r.judged_home[SIDE], [], r.way_home
  assert _elbow_first(judged[1], judged[0])
  r.phase["left"] = "rest"
  r.way_home = lambda *a, **kw: (asked.append(a), real(*a, **kw))[1]
  assert _same(_home(r)[0], judged[1]) and len(asked) == (meanwhile != "nothing")
  assert r.hand_eased == {"elbow": [[NOW, SIDE]]}


#: Another robot, stance frame, and the way a hand then goes home by: the first of
#: the elbow's, straight, the side way and the way drawn in that keeps off it.
@pytest.mark.parametrize("name, at, legs", [
  ("its waist turned further", (0.0, -1.1), 5), ("its waist turned further", (-0.1, -0.9), 1),
  ("square", (0.6, -0.6), 4), ("its waist turned further", (0.3, -0.6), 3),
  ("square", (-0.1, -0.8), None)])
def test_with_another_robot_in_its_way_todays_ways_are_asked_after_it(name, at, legs):
  """...and where every way crosses it, the withdraw is refused and the hand, not
  sent, keeps its mark."""
  r = _pulled(_at_the_lid(name))
  r.keep_out = [np.array(at)]
  if legs is None:
    assert not r.home_clear(SIDE) and r.kept[SIDE] is not None and r.gave[SIDE]
    return
  assert r.home_clear(SIDE)
  q0, way = r.judged_home[SIDE][0], _home(r)[0]
  assert len(way) == legs and _elbow_first(way, q0) == (legs == 5)
  assert r.hand_eased == ({"elbow": [[NOW, SIDE]]} if legs == 5 else {})


# ---- 4: the mark and the row --------------------------------------------------------------


def test_the_mark_ends_as_its_way_home_is_chosen_and_that_is_told_once():
  """Held on its way home and sent home again (`_held_home`), the arm goes as any
  -- as the flights that measured the cure flew it."""
  r = _pulled(_at_the_lid())
  _home(r)
  assert not r.gave[SIDE] and r.hand_eased == {"elbow": [[NOW, SIDE]]}
  r.phase[SIDE] = "held"
  way, q0 = _home(r)
  assert not _elbow_first(way, q0) and r.hand_eased == {"elbow": [[NOW, SIDE]]}


def test_what_the_other_hand_does_leaves_the_mark():
  """One hand holds the lid it pulled while the other works."""
  r = _pulled(_at_the_lid())
  r.set_joints("left", r.rest["left"] + 0.1)
  assert r.gave[SIDE], "the other arm sent somewhere"
  r._go_home("left")
  assert r.gave[SIDE], "the other arm sent home"


def test_a_way_home_told_before_is_not_told_again():
  """What was read of an earlier way home beside a body going too (`turned`)."""
  r = _pulled(_at_the_lid())
  r.turned[SIDE] = {"still": [0.0, 0.0], "turning": [0.0, 0.0], "was": "side", "took": "side"}
  read = r.homes_turned["read"]
  _home(r)
  assert r.homes_turned["read"] == read


def test_a_restart_keeps_the_mark_and_a_save_from_before_it_has_none():
  """A world saved between the pull and the withdraw, or on its line out."""
  model, data = _floor()
  r = rc.Reach(model, data, StandDriver(model, data))
  r.step()
  r.q_cmd[SIDE], r.phase[SIDE] = np.array(LET_GOS["square"][1]), "retreat"
  r.goal[SIDE] = r.cmd[SIDE] = HandGoal(np.array([0.3, -0.3, 0.8]), np.eye(3))
  r.gave[SIDE] = True
  kept = json.loads(json.dumps(r.kept_state()))
  before = json.loads(json.dumps(kept))
  del before["reach"]["gave"]
  for state, marked in ((kept, True), (before, False)):
    again = rc.Reach(model, data, StandDriver(model, data))
    again.restore_kept(state)
    q0 = again.q_cmd[SIDE].copy()
    again._go_home(SIDE)
    assert _elbow_first([again.q_to[SIDE], *again.homes[SIDE]], q0) == marked == bool(again.hand_eased)
