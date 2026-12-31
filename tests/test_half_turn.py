"""A hand keeps the half turn it took its grip with (issue #837, `Reach.half`;
SimNotes, "The half turn a hand keeps"). Where the grip a procedure asks plans
no reach, the same grip half a turn round its fingers is planned (#493), and
nothing told the program: at the far shelf's second try an empty hand took the
picture frame that way, and the set-down's reach, planned as asked, turned the
hand and the frame in it upside down. And a hand that holds as asked never
takes the other grip: the 8 flights whose hand did were all lost. Direct
calls, the planner stubbed."""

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
  # ...plain ints, or a flight's row is lost as it is written
  assert {type(n) for n in r.halves.values()} == {int}
  return {k: n for k, n in r.halves.items() if n}


def test_a_holding_hand_keeps_the_half_turn_its_empty_reach_took(hand):
  _picked(hand)
  assert _reach(hand, "half", "asked") == "half" and hand.half["left"]
  assert _reach(hand, "half", "asked") == "half", "kept for every reach while it holds"
  assert _counts(hand) == {"picked": 1, "kept": 2}


def test_where_the_kept_turn_plans_nothing_the_reach_is_refused_and_it_stays_kept(hand):
  """As asked, it would turn what the hand holds over: nothing moves."""
  _picked(hand)
  goal, to = hand.goal["left"], hand.q_to["left"].copy()
  assert _reach(hand, "asked") is None and hand.asked == ["half"]
  assert hand.half["left"] and _counts(hand) == {"picked": 1, "turnBackRefused": 1}
  assert hand.phase["left"] == "hold" and hand.goal["left"] is goal
  assert np.array_equal(hand.q_to["left"], to)
  assert _reach(hand, "half", "asked") == "half", "the next that can go goes, kept"


def test_where_no_way_out_takes_the_kept_turn_the_reach_is_refused(hand):
  """A kept turn whose way out is refused is refused as one no posture plans."""
  _picked(hand)
  ways = iter([None, [np.zeros(len(hm.ARM))]])
  hand.way_out = lambda *a, **kw: next(ways)
  assert _reach(hand, "half", "asked") is None and hand.half["left"]
  assert _counts(hand) == {"picked": 1, "turnBackRefused": 1}


def test_a_hand_with_nothing_kept_reaches_as_before(hand):
  """Holding, its bit unset: as asked; empty with the bit set: asked first, the
  bit written afresh."""
  hand.grippers["left"].holding = True
  assert _reach(hand, "half", "asked") == "asked" and hand.asked == ["asked"]
  assert not hand.half["left"] and not _counts(hand)
  hand.grippers["left"].holding = False
  _picked(hand)
  hand.grippers["left"].holding = False
  assert _reach(hand, "half", "asked") == "asked" and hand.asked == ["asked"]
  assert not hand.half["left"]


def test_a_holding_hand_never_swaps_its_grip_for_the_other(hand):
  """The other grip turns what it holds over: where that one alone has a plan
  nothing moves, and the refusal is counted apart from a swap. An empty hand
  still takes it, and so does a charge's own reach."""
  hand.grippers["left"].holding = True
  phase, to = hand.phase["left"], hand.q_to["left"].copy()
  assert _reach(hand, "half") is None and hand.asked == ["asked", "half"]
  assert hand.phase["left"] == phase and np.array_equal(hand.q_to["left"], to)
  assert not hand.half["left"] and _counts(hand) == {"swapRefused": 1}
  # ...neither grip with a plan: no swap was there to refuse
  assert _reach(hand) is None and _counts(hand) == {"swapRefused": 1}
  assert _reach(hand, "half", verb=False) == "half", "a charge's, as it was"
  hand.grippers["left"].holding = False
  assert _reach(hand, "half") == "half" and hand.half["left"]
  assert _counts(hand) == {"swapRefused": 1, "picked": 1}


def test_a_swap_refused_says_what_kept_the_grip_asked_from_its_plan(hand, monkeypatch):
  """Refused, a reach says why the grip asked had no plan -- what its swing
  would have met (#747), or its own trunk (#726) --, never the other grip's."""
  hand.grippers["left"].holding, hand.seen = True, np.zeros((1, 3))
  hand._trunk_view = lambda: (None, None)
  met = {"m": 0.01, "part": "gripper", "side": "left", "at": (0.3, 0.4, 0.7)}

  def plan(side, goal, sm, own=None, swing=None, **kw):
    q = np.zeros(len(hm.ARM))
    if goal.rot[0, 0] < 0:
      return (0.0, 0.0, 0.0), q, q, 0.0
    if why == "swing":
      swing["met"] = met
    elif why == "own":
      own.update(part="trunk", m=0.0, plan=((0.0, 0.0, 0.0), q, q, 0.0))
    return None
  monkeypatch.setattr(rc, "plan", plan)
  goal = HandGoal(AT.copy(), ASKED, 1.0)
  said = {}
  for why in ("swing", "own", "nothing"):
    assert not hand.reach("left", goal, verb=True)
    said[why] = (hand.swung["left"], hand.own["left"])
  assert said == {"swing": (met, None), "own": (None, {"part": "trunk", "m": 0.0}),
                  "nothing": (None, None)}
  assert _counts(hand) == {"swapRefused": 3}


@pytest.mark.parametrize("why", ["swing", "own"])
def test_what_kept_the_other_grip_from_its_plan_is_never_said_of_a_holding_hand(hand, monkeypatch, why):
  """The grip asked is out of reach and the other one, which a holding hand may
  not take, is stopped by its swing or its trunk: that reason is not the
  refusal's, in the reach nor in what the words ask (`clear_way`). An empty
  hand, which may take it, hears it."""
  hand.seen = np.zeros((1, 3))
  hand._trunk_view = lambda: (None, None)
  met = {"m": 0.01, "part": "gripper", "side": "left", "at": (0.3, 0.4, 0.7)}

  def plan(side, goal, sm, own=None, swing=None, **kw):
    q = np.zeros(len(hm.ARM))
    if goal.rot[0, 0] < 0 and why == "swing":
      swing["met"] = met
    elif goal.rot[0, 0] < 0:
      own.update(part="trunk", m=0.0, plan=((0.0, 0.0, 0.0), q, q, 0.0))
    return None
  monkeypatch.setattr(rc, "plan", plan)
  goal = HandGoal(AT.copy(), ASKED, 1.0)
  for holding in (False, True):
    hand.grippers["left"].holding = holding
    assert hand.clear_way("left", goal) == (None if holding else why)
    assert not hand.reach("left", goal, verb=True)
    said = hand.swung["left"], hand.own["left"]
    assert (said == (None, None)) == holding, said
    # ...neither grip had a plan, so no swap was there to refuse: the reason is
    # what it kept back, and an empty hand's counts nothing
    assert _counts(hand) == ({"askedKept": 1, "reasonKept": 1} if holding else {})


HOWS = ("plan", "none", "swing", "own")


def _without(asked, other, half):
  """What a holding hand's reach comes to with no rule that it keeps its grip
  (#493 and the kept half turn alone): the grip it goes at, or what refuses it
  and whose reason that is."""
  if (half and other == "plan") or (asked != "plan" and other == "plan"):
    return "plan", "half"
  if asked == "plan":
    return "plan", "asked"
  for why in ("swing", "own"):
    for how, grip in ((asked, "asked"), (other, "half")):
      if how == why:
        return why, grip
  return "none", None


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("other", HOWS)
@pytest.mark.parametrize("asked", HOWS)
def test_every_answer_a_holding_hands_kept_grip_changes_is_counted(hand, monkeypatch, asked, other, half):
  """Whatever keeps either grip from its plan: an answer of `reach`,
  `clear_way` or `plans` that is not what it was without the rule moves a
  count, and one that is moves none -- but `askedKept` and `turnBackRefused`, of
  a hand that keeps a half turn that does not go."""
  hand.seen, hand._trunk_view = np.zeros((1, 3)), lambda: (None, None)
  hand.grippers["left"].holding, hand.half["left"], hand.phase["left"] = True, np.bool_(half), "hold"
  q = np.zeros(len(hm.ARM))

  def plan(side, goal, sm, own=None, swing=None, **kw):
    grip = hand.which(goal.rot)
    how = asked if grip == "asked" else other
    if how == "swing":
      swing["met"] = {"grip": grip}
    elif how == "own":
      own.update(part=grip, m=0.0, plan=((0.0, 0.0, 0.0), q, q, 0.0))
    return ((0.0, 0.0, 0.0), q, q, 0.0) if how == "plan" else None
  monkeypatch.setattr(rc, "plan", plan)
  goal = HandGoal(AT.copy(), ASKED, 1.0)
  was, mine = _without(asked, other, half), other if half else asked
  now = mine, None if mine == "none" else "half" if half else "asked"

  way = hand.clear_way("left", goal)
  assert way == {"plan": True, "none": None}.get(now[0], now[0])
  assert _counts(hand) == ({"askedKept": 1} if (now[0] != "plan" if half else was != now) else {})
  hand.halves["askedKept"] = 0
  went = rc.Reach.plans(hand, "left", goal)
  assert went == (now[0] == "plan")
  assert _counts(hand) == ({"askedKept": 1} if not went and (half or was[0] == "plan") else {})
  hand.halves["askedKept"] = 0

  if hand.reach("left", goal, verb=True):
    got = "plan", hand.which(hand.goal["left"].rot)
  elif hand.swung["left"]:
    got = "swing", hand.swung["left"]["grip"]
  else:
    got = ("own", hand.own["left"]["part"]) if hand.own["left"] else ("none", None)
  assert got == now
  assert _counts(hand) == ({"kept" if other == "plan" else "turnBackRefused": 1} if half
                           else {} if was == now
                           else {"swapRefused" if was[0] == "plan" else "reasonKept": 1})


def test_a_kept_grips_way_that_is_not_clear_is_counted(hand):
  """...where the grip asked would have been judged next."""
  _picked(hand)
  hand.plans, hand.way_out = {"asked", "half"}, lambda side, q, *a, **kw: None
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) is False
  assert _counts(hand) == {"picked": 1, "askedKept": 1}
  # ...and a hand with nothing kept, whose way is not clear either, changed none
  hand.half["left"] = False
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) is False
  assert _counts(hand) == {"picked": 1, "askedKept": 1}


def test_a_kept_grips_way_through_its_own_trunk_is_counted(hand):
  """...which is an answer too, "own", and not the grip asked's."""
  def way_out(side, q, *a, **kw):
    hand.own[side] = {"part": "trunk", "m": 0.0}
  _picked(hand)
  hand.plans, hand.way_out = {"asked", "half"}, way_out
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) == "own"
  assert _counts(hand) == {"picked": 1, "askedKept": 1}


@pytest.mark.parametrize("other, counted", [("swing", "reasonKept"), ("plan", "swapRefused"), ("own", None)])
def test_a_reach_that_refuses_nothing_moves_no_hand_whose_other_grip_was_left_out(
    hand, monkeypatch, other, counted):
  """Asked with `refuse` off, an arm may go through its own body: never where
  the rule refused its other grip -- by the swing that grip would have met no
  arm moved without the rule either. Where the rule left nothing out, it goes."""
  hand.seen, hand._trunk_view = np.zeros((1, 3)), lambda: (None, None)
  hand.grippers["left"].holding, hand.phase["left"] = True, "hold"
  q = np.zeros(len(hm.ARM))

  def plan(side, goal, sm, own=None, swing=None, **kw):
    if hand.which(goal.rot) == "half" and other == "plan":
      return (0.0, 0.0, 0.0), q, q, 0.0
    if hand.which(goal.rot) == "half" and other == "swing":
      swing["met"] = {"m": 0.01}
    else:
      own.update(part="trunk", m=0.0, plan=((0.0, 0.0, 0.0), q, q, 0.0))
    return None
  monkeypatch.setattr(rc, "plan", plan)
  before = hand.goal["left"]
  went = hand.reach("left", HandGoal(AT.copy(), ASKED, 1.0), refuse=False, verb=True)
  assert went == (counted is None) == (hand.goal["left"] is not before)
  assert hand.phase["left"] == ("move" if went else "hold")
  assert hand.own["left"] == {"part": "trunk", "m": 0.0}
  assert _counts(hand) == ({counted: 1} if counted else {})


@pytest.mark.parametrize("refuse", [True, False])
def test_a_procedures_reach_is_never_asked_with_refuse_off(refuse):
  """The body's reach waits out another robot and then goes the way that
  comes least near it, `refuse` off: the loop's own alone, never a verb's,
  which is refused at once -- so no hand of a procedure's meets the case above."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import body as hb
  asked = []

  def _reached(side, goal, postures, follows, words, refuse=True, verb=False):
    asked.append((refuse, verb))
    body._why[side] = "kept off"
    return False

  def nothing():
    return
    yield

  def waits(clear, sides, move):
    return "clear" if clear() else "waited"
    yield
  body = NS(_why={}, _halted=set(), _kept={}, stance=np.zeros(3), to_stance=np.asarray,
            _reached=_reached, mission=NS(to_stand_routine=nothing, arm_wait_routine=waits))
  assert not list(hb.HumanoidBody.reach_routine(body, "left", AT, ASKED, refuse=refuse))
  assert asked == ([(True, True)] if refuse else [(True, False), (False, False)])


@pytest.mark.parametrize("kept", [False, True])
def test_what_a_reach_would_do_is_asked_as_the_reach_goes(hand, kept):
  """`clear_way` and `plans`, which the words of a refusal are said off,
  answer as a holding hand's reach goes: its grip kept, never the other."""
  if kept:
    _picked(hand)
  hand.grippers["left"].holding = True
  mine, other = ("half", "asked") if kept else ("asked", "half")
  goal = HandGoal(AT.copy(), ASKED, 1.0)
  for plans, goes in (({mine}, True), ({other}, False), ({mine, other}, True), (set(), False)):
    hand.plans = plans
    assert (hand.clear_way("left", goal) is True) == goes == rc.Reach.plans(hand, "left", goal)
    # ...counted apart from what a reach refuses, twice where neither goes
    assert hand.half["left"] == kept and "swapRefused" not in _counts(hand)
    assert hand.halves["askedKept"] == (2 if not goes and (kept or other in plans) else 0)
    assert (_reach(hand, *plans) is not None) == goes
    hand.halves["swapRefused"] = hand.halves["askedKept"] = 0


def test_the_refusal_a_holding_hand_hears_is_one_it_could_always_hear(hand, monkeypatch):
  """Off the real verb, over the real body's own reach and queries: the turn
  asked is out of reach there, and another way it can."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import body as hb
  from pluggybot.procedure import steps as st
  from pluggybot.body import StubBody
  from test_hands import _bare, _fly

  def plan(side, goal, sm, **kw):
    q = np.zeros(len(hm.ARM))
    return None if goal.rot is not None and hand.which(goal.rot) == "asked" else ((0.0, 0.0, 0.0), q, q, 0.0)
  monkeypatch.setattr(rc, "plan", plan)
  hand.grippers["left"].holding = True
  del hand.plans                      # ...the test's set: `Reach.plans` again
  body = NS(reach=hand, _why={}, _kept={}, stance=np.zeros(3),
            to_stance=lambda p: np.asarray(p, dtype=float),
            mission=NS(keep_out=lambda seen: [], look_round=lambda: None,
                       arms_seen=lambda: np.zeros((0, 3))))

  class Real(StubBody):
    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                      turns=None, refuse=False):
      return hb.HumanoidBody._reached(body, side, HandGoal(np.asarray(pos, dtype=float), np.asarray(rot), 1.0),
                                      rc.REACH_POSTURES, False, words=refuse, verb=refuse)
      yield

    def hand_why(self, side):
      return body._why[side]

    def hand_reaches(self, side, pos, rot=None, verb=False):
      return hb.HumanoidBody.hand_reaches(body, side, pos, rot, verb)
  step = _fly('def a():\n    reach("left", 0.4, 0.2, 0.95, fz=-1.0, jx=1.0)\n', Real(*_bare()))["steps"][-1]
  assert not step["ok"] and step["reason"].startswith(
    st.REACH_WHY["out of reach"].format(hand="left") + st.TURNED_ELSE)
  assert _counts(hand) == {"swapRefused": 1}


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


def test_a_reach_that_follows_a_path_keeps_it_too_or_is_refused(hand):
  """Asked with no other grip (`flip`, a path's), it went as asked and turned
  what the hand holds over."""
  _picked(hand)
  assert _reach(hand, "half", "asked", flip=False) == "half" and hand.half["left"]
  assert _reach(hand, "asked", flip=False) is None and hand.half["left"]
  assert _counts(hand) == {"picked": 1, "kept": 1, "turnBackRefused": 1}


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
  # ...where no posture takes it so, refused: as asked would turn it over
  assert _move(hand, "asked") is None and hand.asked == ["half"]
  assert hand.half["left"] and hand.report["left"]["why"] == "out of reach"
  assert _counts(hand) == {"picked": 1, "moved": 1, "turnBackRefused": 1}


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
  # ...and one refused moved nothing: the hand's turn is what it was
  _out(hand)
  hand.grippers["left"].holding = False
  assert _move(hand, "half") is None and hand.half["left"]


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
  assert hand.clear_way("left", HandGoal(AT.copy(), ASKED, 1.0)) is None and hand.asked == ["half"]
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
  """An empty hand's (one still shut on a thing keeps it: the next test);
  and the record of a full hand's ways out (`Reach.full_outs`), whose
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


def test_a_get_up_keeps_how_a_hand_holds_what_it_still_holds():
  """13 of 16 falls left the thing in the jaws, and the arms' fresh reach had
  forgotten it was held half a turn round, had come away and at what height
  the jaws shut: the next reach went as asked and turned it over. The other
  hand, empty, keeps nothing; nor does either through a stand-up, which
  warps the robot and opens its jaws."""
  from pluggybot.body import body_for
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  try:
    mi = body.mission
    grip = mi.reach.grippers["left"]
    grip.shut_asked, grip.gap, grip.gap_mean, grip.squeeze = True, 0.04, 0.04, 1000.0
    grip.sense.read = lambda data: (0.04, 1000.0)
    for s in hm.SIDES:
      mi.reach.half[s], mi.reach.shut_at[s], mi.reach.raised[s] = True, 0.93, True
    was = mi.reach
    mi._stood_up()
    now = mi.reach
    assert now is not was and now.grippers["left"] is grip and grip.held()
    assert (now.half, now.shut_at, now.raised) == (
      {"left": True, "right": False}, {"left": 0.93, "right": None}, {"left": True, "right": False})
    assert now._keeps_half("left", HandGoal(AT.copy(), ASKED, 1.0))
    now.step()                                  # ...its first tick reads the grip, never begins one
    assert grip.held() and (now.shut_at["left"], now.raised["left"]) == (0.93, True)
    grip.sense.read = lambda data: (0.0, 0.0)   # ...and one that fell out reads empty at its first tick
    mi._stood_up()
    assert mi.reach.raised["left"], "the premise: as last sampled, before the fall"
    mi.reach.step()
    assert (mi.reach.shut_at["left"], mi.reach.raised["left"]) == (None, False)
    assert not mi.reach._keeps_half("left", HandGoal(AT.copy(), ASKED, 1.0))
    # ...each hand its own: one holding as asked, not come away, stays so
    for s, how in (("left", (True, 0.93, True)), ("right", (False, 0.81, False))):
      g = mi.reach.grippers[s]
      g.shut_asked, g.gap, g.gap_mean, g.squeeze = True, 0.04, 0.04, 1000.0
      g.sense.read = lambda data: (0.04, 1000.0)
      mi.reach.half[s], mi.reach.shut_at[s], mi.reach.raised[s] = how
    mi._stood_up()
    assert (mi.reach.half, mi.reach.shut_at, mi.reach.raised) == (
      {"left": True, "right": False}, {"left": 0.93, "right": 0.81}, {"left": True, "right": False})
    body.start_at(0.0, 0.0, 0.0)
    assert not any(mi.reach.half.values()) and not any(mi.reach.raised.values())
  finally:
    body.close()
