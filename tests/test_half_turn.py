"""A hand keeps the half turn it took its grip with (issue #837, `Reach.half`;
SimNotes, "The half turn a hand keeps"). Where the grip a procedure asks plans
no reach, the same grip half a turn round its fingers is planned (#493), and
nothing told the program: at the far shelf's second try an empty hand took the
picture frame that way, and the set-down's reach, planned as asked, turned the
hand and the frame in it upside down. Direct calls, the planner stubbed."""

import mujoco
import numpy as np
import pytest

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal
from pluggybot.humanoid.policy import StandDriver

from test_hands import _Grip

ASKED, HALF = np.eye(3), np.diag([-1.0, -1.0, 1.0])
AT = np.array([0.4, 0.2, 0.95])


@pytest.fixture
def hand(monkeypatch):
  """A real `Reach`, its left gripper holding what the test says, whose
  planner finds the turns `r.plans` names ("asked", "half", "any") alone."""
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)

  def which(rot):
    return "any" if rot is None else r.which(np.asarray(rot))

  def plan(side, goal, sm, **kw):
    r.asked.append(which(goal.rot))
    q = np.zeros(len(hm.ARM))
    return ((0.0, 0.0, 0.0), q, q, 0.0) if which(goal.rot) in r.plans else None

  def path_for(self, side, poses, rot=None, **kw):
    self.asked.append(which(rot[-1]))
    return (0.0, 0.0, 0.0) if which(rot[-1]) in self.plans else None
  monkeypatch.setattr(rc, "plan", plan)
  r = rc.Reach(model, data, StandDriver(model, data))
  r.grippers["left"] = _Grip()
  r.plans, r.asked = {"half"}, []
  r.which = lambda rot: "half" if rot[0, 0] < 0 else "asked"
  r.way_out = lambda side, q, *a, **kw: [np.array(q)]
  r.path_for = path_for.__get__(r)
  return r


def _reach(r, *plans, rot=ASKED, verb=True, **kw):
  """One reach of the left hand, the planner finding `plans`: the turn it
  went at, or None where it did not go."""
  r.plans, r.asked = set(plans), []
  if not r.reach("left", HandGoal(AT.copy(), rot, 1.0), verb=verb, **kw):
    return None
  got = r.goal["left"].rot
  return "any" if got is None else "half" if got[0, 0] < 0 else "asked"


def _picked(r):
  """The left hand's grip taken half a turn round, and shut on a thing."""
  r.grippers["left"].holding = False
  assert _reach(r, "half") == "half"
  r.grippers["left"].holding = True
  r.phase["left"] = "hold"
  assert r.half["left"]


def _counts(r):
  return {k: n for k, n in r.halves.items() if n}


def test_a_holding_hand_keeps_the_half_turn_its_empty_reach_took(hand):
  _picked(hand)
  assert _reach(hand, "half", "asked") == "half" and hand.half["left"]
  assert _reach(hand, "half", "asked") == "half", "kept for every reach while it holds"
  assert _counts(hand) == {"picked": 1, "kept": 2}


def test_where_the_kept_turn_plans_nothing_the_reach_is_as_asked_and_no_longer_kept(hand):
  _picked(hand)
  assert _reach(hand, "asked") == "asked"
  assert not hand.half["left"] and _counts(hand) == {"picked": 1, "fellBack": 1}
  # ...one that goes nowhere at all left the hand, and its turn, as they were
  _picked(hand)
  assert _reach(hand) is None and hand.half["left"]


def test_where_no_way_out_takes_the_kept_turn_the_reach_is_as_asked(hand):
  """No reach is refused that was planned before the rule: a kept turn whose
  way out is refused falls back as one no posture plans does."""
  _picked(hand)
  ways = iter([None, [np.zeros(len(hm.ARM))]])
  hand.way_out = lambda *a, **kw: next(ways)
  assert _reach(hand, "half", "asked") == "asked"


def test_a_hand_with_nothing_kept_reaches_as_before(hand):
  """Holding, its bit unset: asked first, then swapped, and the swap counted,
  never kept; empty with the bit set: asked first, the bit written afresh."""
  hand.grippers["left"].holding = True
  assert _reach(hand, "half", "asked") == "asked" and hand.asked == ["asked"]
  assert _reach(hand, "half") == "half" and hand.asked == ["asked", "half"]
  assert not hand.half["left"] and _counts(hand) == {"swapped": 1}
  hand.grippers["left"].holding = False
  _picked(hand)
  hand.grippers["left"].holding = False
  assert _reach(hand, "half", "asked") == "asked" and hand.asked == ["asked"]
  assert not hand.half["left"]


def test_a_reach_asked_no_turn_forgets_it(hand):
  _picked(hand)
  assert _reach(hand, "any", rot=None) == "any" and not hand.half["left"]


def test_a_charges_reach_neither_keeps_nor_takes_it_and_leaves_none(hand):
  _picked(hand)
  assert _reach(hand, "half", "asked", verb=False) == "asked" and hand.asked == ["asked"]
  assert not hand.half["left"]
  hand.grippers["left"].holding = False
  assert _reach(hand, "half", verb=False) == "half" and not hand.half["left"]
  assert _counts(hand) == {"picked": 1}


def test_a_reach_that_follows_a_path_is_as_asked(hand):
  _picked(hand)
  assert _reach(hand, "half", "asked", flip=False) == "asked" and not hand.half["left"]


def _move(r, *plans, turns=(ASKED,), verb=True):
  r.plans, r.asked = set(plans), []
  if not r.carry("left", AT, turns=None if turns is None else list(turns), verb=verb):
    return None
  return "half" if r.goal["left"].rot[0, 0] < 0 else "asked"


def _out(r):
  """The picked hand held out at its turn."""
  _picked(r)
  r.goal["left"], r.cmd["left"] = (HandGoal(AT.copy(), HALF.copy(), 1.0) for _ in range(2))
  r.grip_now = lambda side: (AT.copy(), HALF.copy())
  r.posture_for = lambda *a, **kw: (0.0, 0.0, 0.0)


def test_a_move_hand_that_asks_a_turn_keeps_it_too(hand):
  _out(hand)
  assert _move(hand, "half", "asked") == "half" and hand.half["left"]
  assert _counts(hand) == {"picked": 1, "moved": 1}
  # ...where no posture takes it so, as asked, and no longer kept
  assert _move(hand, "asked") == "asked" and hand.asked == ["half", "asked"]
  assert not hand.half["left"]
  assert _counts(hand) == {"picked": 1, "moved": 1, "fellBack": 1}


def test_a_move_hand_through_points_turns_only_those_asked_a_turn(hand):
  """A point with no turn keeps the hand's own, already half a turn round; and
  a path with none asked is no turn of the hand: the grip stays kept."""
  _out(hand)
  seen, plain = [], hand.path_for

  def path_for(side, poses, rot=None, **kw):
    seen.append([bool(t[0, 0] < 0) for t in rot])
    return plain(side, poses, rot=rot, **kw)
  hand.path_for, hand.plans = path_for, {"half"}
  assert hand.carry("left", AT, path=[AT], turns=[None, ASKED], verb=True)
  assert seen == [[True, True, True]] and hand.half["left"]
  _out(hand)
  assert hand.carry("left", AT, path=[AT], verb=True) and hand.half["left"]


def test_one_hands_half_turn_is_not_the_others(hand):
  _picked(hand)
  hand.grippers["right"] = _Grip()
  hand.grippers["right"].holding = True
  hand.plans, hand.asked = {"half", "asked"}, []
  assert hand.reach("right", HandGoal(AT.copy(), ASKED, 1.0), verb=True)
  assert hand.asked == ["asked"] and hand.half == {"left": True, "right": False}
  hand.grip_now = lambda side: (AT.copy(), ASKED.copy())
  hand.goal["right"] = hand.cmd["right"] = HandGoal(AT.copy(), ASKED.copy(), 1.0)
  hand.phase["right"], hand.asked = "hold", []
  assert hand.carry("right", AT, turns=[ASKED], verb=True) and hand.asked == ["asked"]


@pytest.mark.parametrize("by", ["condition", "caught"])
@pytest.mark.parametrize("there", [False, True])
def test_a_reach_stopped_on_its_way_out_keeps_it_only_where_the_hand_has_come_round(
    hand, there, by):
  """The bit says where the hand's turn IS, by its drivers: stopped as it sets
  off, the hand never took the half turn, and a thing it then shuts on sits as
  the program asks; stopped at its goal, it did."""
  sm, arm = hand._planner_model(), hand.self_model.arm["left"]
  start = hand.q_cmd["left"].copy()
  round_ = start + [0, 0, 0, 0, 0, 1.9]
  sm._set_arm("left", start)
  now = np.array(sm.grip_pose("left")[1])
  hand.grippers["left"].holding = False
  hand.which = lambda rot: "half" if np.sum(rot * now) < 1 else "asked"
  hand.plans = {"half"}
  assert hand.reach("left", HandGoal(AT.copy(), now, 1.0), verb=True) and hand.half["left"]
  assert hand.phase["left"] == "move"
  # ...its drivers' word, whatever its command says
  hand.sensed[:] = 0.0
  hand.sensed[arm] = round_ if there else start
  hand.q_cmd["left"] = (start if there else round_).copy()
  if by == "condition":
    assert hand.halt("left", "stopped")
  else:
    hand._struck("left")
  assert hand.half["left"] is there


@pytest.mark.parametrize("deg", [0, 120])
def test_a_holding_hand_stopped_on_its_way_out_keeps_it(hand, deg):
  """It was half a turn round before it set off, however far round its fingers
  the next turn asked lies from its last."""
  hand.sensed[:] = 0.0
  hand.sensed[hand.self_model.arm["left"]] = hand.q_cmd["left"]
  sm = hand._planner_model()
  sm._set_arm("left", hand.q_cmd["left"])
  now = np.array(sm.grip_pose("left")[1])
  c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
  _picked(hand)
  goal = now @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
  hand.which = lambda rot: "half" if np.allclose(rot, goal) else "asked"
  hand.plans = {"half"}
  assert hand.reach("left", HandGoal(AT.copy(), goal @ HALF, 1.0), verb=True)
  assert _counts(hand) == {"picked": 1, "kept": 1}
  assert hand.halt("left", "stopped") and hand.half["left"]


def test_a_reach_as_asked_stopped_at_its_goal_sets_nothing(hand):
  hand.sensed[:] = 0.0
  hand.sensed[hand.self_model.arm["left"]] = hand.q_cmd["left"]
  sm = hand._planner_model()
  sm._set_arm("left", hand.q_cmd["left"])
  now = np.array(sm.grip_pose("left")[1])
  hand.grippers["left"].holding = False
  hand.which, hand.plans = (lambda rot: "asked"), {"asked"}
  assert hand.reach("left", HandGoal(AT.copy(), now, 1.0), verb=True)
  assert hand.halt("left", "stopped") and not hand.half["left"]


def test_a_move_hand_that_goes_nowhere_or_keeps_its_turn_leaves_it(hand):
  _out(hand)
  assert _move(hand) is None and hand.half["left"]
  assert _move(hand, turns=None) == "half" and hand.half["left"]


def test_an_empty_hands_or_a_charges_turned_move_is_as_asked_and_forgets_it(hand):
  for holding, verb in ((False, True), (True, False)):
    _out(hand)
    hand.grippers["left"].holding = holding
    assert _move(hand, "half", "asked", verb=verb) == "asked" and hand.asked == ["asked"]
    assert not hand.half["left"], (holding, verb)


def test_a_hand_opened_and_shut_again_where_it_is_keeps_it(hand):
  """Its turn is still the one its reach left: a fork's run opens its hand and
  shuts it again on the fork with no reach between."""
  _picked(hand)
  hand.grippers["left"].holding = False
  hand.grippers["left"].holding = True
  assert _reach(hand, "half", "asked") == "half"


@pytest.mark.parametrize("ends", ["home", "withdraw", "let go", "joints"])
def test_what_else_sets_the_hands_turn_forgets_it(hand, ends):
  _picked(hand)
  if ends == "home":
    hand._go_home("left")
  elif ends == "withdraw":
    # ...one on its way to its carry pose goes on to its rest (`retreat` returns at once)
    hand.carry_q["left"], hand.phase["left"] = np.zeros(len(hm.ARM)), "home"
    hand.drop_carry("left")
    hand.retreat("left")
  elif ends == "let go":
    hand.drop_carry("left")
  else:
    hand.set_joints("left", np.zeros(len(hm.ARM)))
  assert not hand.half["left"]


def test_a_piece_carried_at_the_side_keeps_it(hand):
  """The frame is picked at the cart, carried through a walk and set down at
  the shelf: the hand-over's way to its carry pose ends no grip."""
  _picked(hand)
  hand.carry_q["left"] = np.zeros(len(hm.ARM))
  hand._go_home("left")
  assert hand.half["left"] and _reach(hand, "half", "asked") == "half"


def test_the_other_hands_way_is_judged_in_the_turn_it_would_take(hand):
  _picked(hand)
  hand.plans, hand.asked = {"half", "asked"}, []
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) is True and hand.asked == ["half"]
  hand.plans, hand.asked = {"asked"}, []
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) is True and hand.asked == ["half", "asked"]
  hand.grippers["left"].holding, hand.asked = False, []
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) is True and hand.asked == ["asked"], "empty"


def test_it_rides_a_restart_and_a_save_from_before_it_reads_clear(hand):
  model, data = hand.m, hand.d
  r, again = (rc.Reach(model, data, StandDriver(model, data)) for _ in range(2))
  r.half["left"] = True
  state = r.kept_state()
  again.restore_kept(state)
  assert again.half == {"left": True, "right": False}
  del state["reach"]["half"]
  again = rc.Reach(model, data, StandDriver(model, data))
  again.restore_kept(state)
  assert again.half == {"left": False, "right": False}


def test_a_get_up_and_a_stand_up_forget_it_and_keep_the_count():
  """...and the record of a full hand's ways out (`Reach.full_outs`), whose
  last may be the one it fell in."""
  from pluggybot.body import body_for
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  try:
    mi = body.mission
    mi.reach.halves["picked"] = 2
    mi.reach.full_outs["ways"], mi.reach.full_outs["now"]["left"] = 3, 21.0
    for afresh in (mi._stood_up, lambda: body.start_at(0.0, 0.0, 0.0)):
      mi.reach.half["left"] = True
      afresh()
      assert not mi.reach.half["left"] and body.half_turns["picked"] == 2
      assert body.full_outs == {"ways": 3, "mostNm": 21.0, "stops": []}
  finally:
    body.close()
