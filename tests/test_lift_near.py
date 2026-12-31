"""A walk's own lift of a held thing takes no posture that stands lower, bows
deeper or turns further from square than the one its body was asked as the lift
began, past `reach.LIFT_NEAR` (#837; `Reach.pull`'s `near_to`). At the pass, a
fork in the left hand and 7 mm of the 2 cm lift to go, the pull asked 14 cm
lower, bowed 46 deg and the waist 120 deg round: the full hand came down on the
counter and the body went over backward (SimNotes, "The lift that bowed the
body"). ⚠ Where the bound leaves nothing out the lift is the one it was, posture
for posture: a flight's row with no `liftsNear` is the flight flown without
it."""

import math
import types

import numpy as np
import pytest

from pluggybot.humanoid import arms as ha
from pluggybot.humanoid import body as hbody
from pluggybot.humanoid import mission as hmis
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_hands import _bare_reach
from test_reach_swing import _floor

TURN = math.radians(15)
STAND = (0.0, 0.0, 0.0)
#: What the pass's lift stood in, and what it asked.
PASS, BACKWARD = (-0.08, 0.0, -4 * TURN), (-0.22, 0.8, 4 * TURN)
#: ...and the other lift a body fell by, the pass's from the pass itself.
PASS_2, BACKWARD_2 = (-0.08, 0.0, -3 * TURN), (-0.22, 0.8, 2 * TURN)
#: Hands raised as far as their arm goes in a deep bow (measured on a bare
#: floor): the posture held, the arm's joints, which search asks for another,
#: and the one it takes with no bound.
BOWED = (((-0.2, 0.55, 0.0), (-2.801, 0.424, 0.609, 0.38, -0.9, -0.746), "path_for", STAND),
         ((-0.2, 0.55, 3 * TURN), (-2.964, 0.134, -0.385, 0.189, -1.11, 0.461), "path_for", (-0.16, 0.0, 0.0)),
         ((-0.22, 0.8, -3 * TURN), (0.013, 2.975, 0.953, 1.363, -0.352, 2.009), "posture_for", (0.0, 0.0, PASS[2])))
#: A point in easy reach of the left hand from most postures -- and turned
#: fingers up, from none.
EASY, UPTURNED = np.array([0.30, 0.15, 0.95]), np.eye(3)
#: The search's own order cut short (its whole table's statues cost seconds);
#: the last two are too far from its second, where a lift of these begins.
SHORT = (STAND, (0.0, 0.15, 0.0), (0.0, 0.3, 0.0), (-0.08, 0.0, 0.0), (-0.16, 0.3, 0.0),
         (-0.2, 0.55, 0.0), (-0.22, 0.8, 0.0))


@pytest.fixture(scope="module")
def floor():
  return _floor()


def test_too_far_is_lower_deeper_or_turned_further_and_never_the_other_way():
  """`_too_far`: more than 0.16 m lower, 0.15 rad deeper or 15 deg further from
  square than the posture asked -- further round, or out square's other side --
  each beyond its own tolerance (a stop holds the body where it reads itself, a
  little off the table's); all three at once and no more is not. Higher,
  straighter or squarer never is. With no bound, nothing is."""
  tol = rc.POSTURE_TOL
  low, bow, round_ = 0.16 + tol[0], 0.15 + tol[1], TURN + tol[2]
  for s in (1.0, -1.0):                  # ...the waist round either way
    asked = (-0.08, 0.3, s * 4 * TURN)
    for p in ((-0.08 - low, 0.3 + bow, asked[2] + s * round_), (0.2, 0.0, asked[2]), STAND, (-0.08, 0.3, -s * round_)):
      assert not rc._too_far(p, asked), p
    for p in ((-0.081 - low, 0.3, asked[2]), (-0.08, 0.301 + bow, asked[2]),
              (-0.08, 0.3, asked[2] + s * (round_ + 0.001)), (-0.08, 0.3, -s * (round_ + 0.001))):
      assert rc._too_far(p, asked) and not rc._too_far(p, None), p


def _searched(monkeypatch, reach, how, pos, **kw):
  """One search of `reach` (`how`: its name) for its left hand, out at `pos`:
  its answer, every posture it tried in turn (`stands` is asked first of each
  but the one held), what it noted too far, and its planner's model as it
  leaves it."""
  monkeypatch.setattr(reach, "out", lambda side: True)
  monkeypatch.setattr(reach, "grip_now", lambda side: (pos, np.eye(3)))
  tried, stands = [], rc.stands
  monkeypatch.setattr(rc, "stands", lambda sm, posture, q0: tried.append(tuple(posture)) or stands(sm, posture, q0))
  reach.too_far["left"] = BACKWARD if "near_to" in kw else None      # ...an older lift's note
  if how == "path_for":
    got = reach.path_for("left", [pos, pos + [0.0, 0.0, 0.02]], **kw)
  else:
    got = reach.posture_for("left", pos, onward=True, **kw)
  monkeypatch.setattr(rc, "stands", stands)
  sm = reach._planner_model()
  return got, tried, reach.too_far["left"], sm.d.qpos.tobytes() + sm.q.tobytes()


@pytest.mark.parametrize("how, began, far", [("path_for", PASS, BACKWARD), ("posture_for", PASS_2, BACKWARD_2)],
                         ids=["the pass's from the hall", "the pass's from the pass"])
def test_the_posture_a_lift_fell_by_is_passed_over_for_the_next_it_may_take(monkeypatch, floor, how, began, far):
  """The deep bow that took each body over backward reaches: unbounded the
  search takes it where it comes first; bounded at the posture that lift began
  in it takes the next it may, and notes the bow -- the first, never one past
  it; with none it may take, it takes none."""
  further, near = (-0.25, 0.95, 0.0), (-0.16, 0.0, -3 * TURN)
  search = lambda order, **kw: _searched(monkeypatch, floor, how, EASY, postures=order, **kw)  # noqa: E731
  assert search((far, further, near))[:3] == (far, [far], None), "the premise: it reaches"
  assert search((far, further, near), near_to=began)[:3] == (near, [far, near], far)
  assert search((far, further), near_to=began)[:3] == (None, [far], far)
  assert search((near, far), near_to=began)[:3] == (near, [near], None), "none left out before it"


@pytest.mark.parametrize("held, arm, how, up", BOWED, ids=["square", "turned", "turned, on its way"])
def test_a_lift_begun_in_a_deep_bow_stands_the_body_up_as_before(monkeypatch, floor, held, arm, how, up):
  """⚠ Bounded both ways these three let go what they had carried: no posture
  straighter is near a bow of 0.55 or 0.8 rad. The bounded search takes the one
  the unbounded does, notes none and leaves the model the same."""
  me = ha.SelfModel()
  rc.statue(me, held, np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES]),
            floor._arms(but="left") | rc._arm("left", arm))
  monkeypatch.setattr(floor, "self_model", me)
  monkeypatch.setattr(floor, "posture", np.array(held))
  monkeypatch.setitem(floor.q_cmd, "left", np.array(arm))
  monkeypatch.setattr(rc, "CARRY_POSTURES", (held, up))
  at, rot = (v.copy() for v in me.grip_pose("left"))
  at[2] += 0.03 * (how == "posture_for")      # (its command, run ahead of the hand)
  free = _searched(monkeypatch, floor, how, at, rot=rot)
  assert free[0] == up, "the premise"
  assert _searched(monkeypatch, floor, how, at, rot=rot, near_to=held) == free


@pytest.mark.parametrize("how", ["path_for", "posture_for"])
@pytest.mark.parametrize("rot", [None, UPTURNED], ids=["a near one reaches", "none does"])
def test_with_nothing_left_out_a_bounded_search_is_the_unbounded_one(monkeypatch, floor, how, rot):
  """...and where the first that reaches is near, or none reaches at all, the
  bounded search tries the same postures in the same order, ends on the same
  one and leaves the planner's model the same to the bit; going on, the
  posture held and the ones the move has left stay out of it. One too far
  that does not reach is tried too, in its place, and noted nowhere."""
  monkeypatch.setattr(rc, "CARRY_POSTURES", SHORT)
  began = SHORT[1]                       # ...the lift has left it for the stand since
  kw = {"rot": rot} | ({"past": (began,)} if how == "posture_for" else {})
  free = _searched(monkeypatch, floor, how, EASY, **kw)
  assert _searched(monkeypatch, floor, how, EASY, near_to=began, **kw) == free
  got, tried, noted, _ = free
  order = SHORT[2:] if how == "posture_for" else SHORT[1:]     # (the one held asks no `stands`)
  if rot is None:
    assert got == (SHORT[2] if how == "posture_for" else STAND), "the premise: a near one"
  else:
    assert got is None and tuple(tried) == order, "the premise: every one tried"


def _held(posture=PASS):
  """A bare reach whose left hand is out holding, its body asked `posture`:
  its searches answer what a test sets (`answers`: the posture taken and the
  one too far, by search), each recorded with its bound; who is told, `said`."""
  r = _bare_reach()
  at = np.array([0.4, 0.2, 0.9])
  r.d, r.posture = types.SimpleNamespace(time=417.5), np.array(posture)
  r.phase["left"], r.goal["left"], r.grippers["left"].holding = "hold", rc.HandGoal(at.copy()), True
  r.grip_now = lambda side: (at.copy(), np.eye(3))
  r.posture_now = lambda: r.posture
  r._reaching, r._posture_held, r._posture_clock = (lambda *a: None), (lambda: True), (lambda *a: None)
  r.too_far = {s: None for s in hm.SIDES}
  r.answers, r.asked, r.said = {"start": (None, None), "way": (None, None)}, [], []
  r.on_too_far = r.said.append

  def search(when):
    def answer(side, *a, near_to=None, **kw):
      r.asked.append((when, near_to))
      took, r.too_far[side] = r.answers[when]
      return took
    return answer
  r.path_for, r.posture_for = search("start"), search("way")
  # ...a posture asked is the one held from then on, as `hold_posture`'s
  hold = r.hold_posture
  r.hold_posture = lambda *p: (hold(*p), setattr(r, "posture", np.array(p)))[0]
  # ...the arm past its reach on its way
  r.self_model = types.SimpleNamespace(
    follow=lambda side, pos, rot, turn: (np.zeros(len(hm.ARM)), 2 * rc.REPLAN_M, 0.0, None))
  r._on_stops = lambda side: []
  r.way = lambda: r._pulled("left", rc.REPLAN_S, at, np.eye(3))
  return r


UP = (0.0, 0.0, 1.0)


def test_a_lifts_bound_is_where_it_began_and_no_other_pull_has_one():
  """The wiring: `pull` hands its searches `near_to` as it begins and on its way,
  the posture asked as the LIFT began, never the one it took since (two small
  steps would make a far one); a pull with none given -- a procedure's, any
  other of the loop's -- hands none, and is told of nothing."""
  r = _held(STAND)             # ...its body asked another by now, as a second hand's is
  r.answers["start"] = ((-0.16, 0.0, -3 * TURN), None)
  assert r.pull("left", UP, 20.0, 0.02, give=False, near_to=PASS)
  assert tuple(r.posture) == (-0.16, 0.0, -3 * TURN)
  r.way()
  assert r.asked == [("start", PASS), ("way", PASS)] and r.said == []
  for verb in (True, False):
    r = _held()
    r.answers["way"] = (BACKWARD, None)
    assert r.pull("left", UP, 20.0, 0.02, give=False, verb=verb)
    r.way()
    assert r.asked == [("start", None), ("way", None)] and r.said == [] and tuple(r.posture) == BACKWARD
  # ...and one nobody listens to is pulled as well
  r = _held()
  r.on_too_far, r.answers["start"] = None, (None, BACKWARD)
  assert r.pull("left", UP, 20.0, 0.02, give=False, near_to=PASS)


@pytest.mark.parametrize("start, way, said", [
  ((None, None), (None, None), None),
  (((-0.16, 0.0, PASS[2]), None), (None, None), None),
  ((None, BACKWARD), (None, BACKWARD), ("start", None)),
  (((-0.16, 0.0, PASS[2]), BACKWARD), (None, None), ("start", [-0.16, 0.0, -1.047])),
  ((None, None), (None, BACKWARD), ("way", None)),
  ((None, None), ((0.0, 0.0, PASS[2]), BACKWARD), ("way", [0.0, 0.0, -1.047])),
], ids=["none anywhere", "a near one", "at its start and again on its way", "a near one instead", "on its way",
        "on its way, a near one instead"])
def test_a_lift_is_told_once_as_it_leaves_a_posture_too_far_and_not_else(start, way, said):
  """The mark: the moment the bound leaves out the posture its search would
  take, at the lift's start or on its way, with the posture its body was asked
  as it began and the one taken instead -- one a lift, and none where the
  search ended on one it may take, or on none, by itself."""
  r = _held()
  r.answers = {"start": start, "way": way}
  assert r.pull("left", UP, 20.0, 0.02, give=False, near_to=PASS)
  assert len(r.said) == (said is not None and said[0] == "start"), "as it happens"
  r.way()
  r.way()
  assert {near for _, near in r.asked} == {PASS}, "bounded on its way, whatever its start took"
  assert r.said == ([] if said is None else [
    {"t": 417.5, "hand": "left", "held": [-0.08, 0.0, -1.047], "at": said[0],
     "left": [-0.22, 0.8, 1.047], "took": said[1]}])


class _Walk(hmis.HumanoidMission):
  """A walk's hand-over of two hands that hold (`_lift_routine`, on no world):
  each hand's pull takes a posture of its own, ends at the first step with
  `went`, m, and tells the mission what `told` says of it."""

  def __init__(self, went: dict, told: dict, falls: bool = False):  # noqa: D107 -- the routine's members alone
    self.falls, self.data, self.lifts_near, self.lifts_kept = 0, types.SimpleNamespace(time=0.0), [], []
    self.draw_ins, self.trunk_waits, self.toe_stops, self.tips = [], [], [], falls
    self.rise_stops, self.solves_again, self.replans_refused = [], [], []
    self.postures_led = []
    self.press_stops, self.eased_arrivals = [], []
    self.went, self.near = went, []
    mission = self

    class Reach:
      posture = np.array(PASS)
      phase = {s: "hold" for s in hm.SIDES}
      report = {s: None for s in hm.SIDES}
      raised = {s: False for s in hm.SIDES}
      grippers = {s: types.SimpleNamespace(held=lambda: True) for s in hm.SIDES}

      def out(self, side) -> bool:
        return self.phase[side] == "hold"

      def pull(self, side, way, force, distance_m, give=True, near_to=None) -> bool:
        mission.near.append(near_to)
        self.posture = np.array((-0.16, 0.0, PASS[2] + TURN))
        self.phase[side] = "carry"
        if side in told:
          self.on_too_far({"hand": side} | told[side])
        return True

    self.reach = Reach()
    self._wire_draw()

  def _booked_routine(self, command):
    self.falls += self.tips
    for s in hm.SIDES if not self.tips else ():
      self.reach.phase[s], self.reach.report[s] = "hold", {"why": "out of reach", "went": self.went[s]}
    yield command

  def lifted(self) -> dict:
    lift = self._lift_routine({s: np.zeros(6) for s in hm.SIDES})
    try:
      while True:
        next(lift)
    except StopIteration as done:
      return done.value


def test_a_walks_lift_bounds_every_hand_where_it_began_and_marks_what_it_left():
  """`_lift_routine` asks each hand's pull within the posture asked as the
  lift began, the second hand's too, the first having taken another
  meanwhile; and a mark is completed as its lift ends -- how far up, kept or
  let go -- where one that fell keeps what it was told as it happened."""
  m = _Walk({"left": 0.012, "right": 0.021}, {"left": {"at": "way"}, "right": {"at": "start"}})
  assert set(m.lifted()) == {"right"} and m.near == [PASS, PASS]
  assert m.lifts_near == [{"hand": "left", "at": "way", "up": 0.012, "kept": False},
                          {"hand": "right", "at": "start", "up": 0.021, "kept": True}]
  assert hbody.HumanoidBody.lifts_near.fget(types.SimpleNamespace(mission=m)) == m.lifts_near
  # ...the next lift's own marks alone are its to complete
  m.went, m.reach.phase = {"left": 0.03, "right": 0.03}, {s: "hold" for s in hm.SIDES}
  m.lifted()
  assert [k["up"] for k in m.lifts_near] == [0.012, 0.021, 0.03, 0.03]
  m = _Walk({}, {"left": {"at": "way"}}, falls=True)
  assert m.lifted() == {} and m.lifts_near == [{"hand": "left", "at": "way", "up": None, "kept": False}]
  m = _Walk({"left": 0.03, "right": 0.03}, {})
  assert set(m.lifted()) == set(hm.SIDES) and m.lifts_near == []
