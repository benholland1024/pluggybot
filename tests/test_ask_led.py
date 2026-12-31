"""A procedure's plain move of an empty hand does not stand the body up out of the
posture it holds where its arm cannot follow (`Reach._led`; SimNotes, "The arm comes
in before the body comes up"): that posture was found from fresh arms, and the hand
may still be round the thing it let go of. From a frame on a shelf the body stood up
16 cm in the move back in, and the arm, at its stops, pushed the frame."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.evaluation.attempts import postures_led
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_hands import _bare_reach, _out_hand
from test_toes import both_flyers

H, IN = np.array([0.50, 0.34, 0.93]), np.array([-0.12, 0.0, 0.0])
#: The posture the hand let go in, and the least bent its move's end is reached from.
HELD, FOUND = (-0.16, 0.30, 0.0), (0.0, 0.0, 0.0)
#: Three between, as soon got to from it: the soonest, one a little later, the last.
NEAR, LATER, LAST = (-0.20, 0.55, 0.0), (-0.16, 0.0, 0.0), (-0.25, 1.1, 0.0)


# --- which posture ----------------------------------------------------------

def _asked(follows, steps: int = 1, held=HELD):
  """A bare reach in `held`, its arm able to follow the body into `follows` alone (each
  to its line's end, or so far off it, m, as a dict says), each try `steps` of its
  count: who was tried, and whether its trunk was judged, in `r.tried`; what is told
  in `r.told`."""
  off = follows if isinstance(follows, dict) else dict.fromkeys(follows, 0.0)
  r = _bare_reach()
  r.posture, r.posture_now = np.array(held), lambda: np.array(held)
  r.d, r.tried, r.told = NS(time=7.0), [], []
  r.on_posture_led, r._led_lean = r.told.append, lambda: None

  def arm(side, posture, h, rot, end, lean, left, judge=False):
    r.tried.append((posture, judge))
    left[0] -= steps
    return off.get(posture)
  r._follows = arm
  return r


def _took(r):
  return r._led("left", FOUND, H, np.eye(3), H + IN)


def test_the_one_found_is_taken_where_the_arm_follows_the_body_into_it():
  r = _asked({FOUND, HELD})
  assert _took(r) == FOUND and r.tried == [(FOUND, False)] and not r.told


def test_else_the_one_held_and_it_is_told():
  r = _asked({HELD, NEAR})
  assert _took(r) == HELD and r.tried == [(FOUND, False), (HELD, False)]
  assert r.told == [{"t": 7.0, "side": "left", "held": True, "found": list(FOUND),
                     "took": list(HELD)}]


def test_else_the_soonest_got_to_its_trunk_judged_and_it_is_told():
  """...by the ramps' own clocks, never the least bent first: that is the order the
  one found came from."""
  order = [tuple(map(float, p)) for p in rc.CARRY_POSTURES]
  assert order.index(LATER) < order.index(NEAR), "the premise: the later one is less bent"
  r = _asked({LATER, NEAR})
  assert _took(r) == NEAR and r.tried[2:] == [(NEAR, True)]
  assert r.told == [{"t": 7.0, "side": "left", "held": False, "found": list(FOUND),
                     "took": list(NEAR)}]


@pytest.mark.parametrize("follows, took, tried", [
  ({HELD: 0.007, NEAR: 0.004, LATER: 0.0}, NEAR, 3),     # the first as near as that, at once
  ({HELD: 0.009, NEAR: 0.006, LATER: 0.007}, NEAR, rc.LED_TRIES),  # none: the nearest it found
  ({FOUND: 0.006, NEAR: 0.007}, FOUND, rc.LED_TRIES),
  ({HELD: 0.011, NEAR: 0.010}, FOUND, rc.LED_TRIES)])    # ...no further off than a plan reaches
def test_the_first_that_ends_by_its_lines_end_else_the_nearest_a_plan_would_take(follows, took, tried):
  assert rc.LED_END_M == 0.005 and rc.REACH_POS_TOL == 0.01
  r = _asked(follows)
  assert _took(r) == took and len(r.tried) == tried
  assert [t["took"] for t in r.told] == ([] if took == FOUND else [list(took)])


def test_none_of_the_few_it_tries_and_it_is_the_one_found_as_ever():
  r = _asked({LAST})
  assert _took(r) == FOUND and not r.told
  assert len(r.tried) == rc.LED_TRIES == len({p for p, _ in r.tried})
  # ...nor any past the steps an ask is given
  r = _asked({NEAR}, steps=rc.LED_STEPS // 2)
  assert _took(r) == FOUND and len(r.tried) == 2 and not r.told


# --- when it is asked -------------------------------------------------------

def _carried(found=FOUND, held=HELD, got_to=None, verb=True, grips=False, reads=0.0,
             other=False, **way):
  """A bare reach's left hand, out from a body in `held`, sent 12 cm back in, its end's
  posture found `found`; `_led`'s asks are in `r.led`, and it answers the one held."""
  r = _bare_reach()
  _out_hand(r, H, np.eye(3))
  r.phase["left"], r.d, r.stand.trunk.rate = "hold", NS(time=7.0), np.zeros(3)
  r.force = {s: np.array([0.0, reads, 0.0]) for s in hm.SIDES}
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.posture, r.posture_now = np.array(held), lambda: np.array(got_to or held)
  r.posture_for = r.path_for = lambda *a, **_: found
  r.grippers["left"].holding = grips
  if other:                                              # ...the other hand at work, holding
    r.phase["right"], r.grippers["right"].holding = "hold", True
    r.goal["right"] = rc.HandGoal(np.array([0.4, -0.2, 0.9]))
  r.led = []
  r._led = lambda side, posture, h, rot, end: r.led.append((side, posture, tuple(end))) or held
  assert r.carry("left", H + IN, verb=verb, **way)
  return r


def test_a_plain_move_back_in_out_of_a_bow_is_asked():
  r = _carried()
  assert r.led == [("left", FOUND, tuple(H + IN))]
  assert r.postures == [HELD] and "postured" not in r.pulls["left"], "...and it goes at once"


@pytest.mark.parametrize("ask", [
  dict(verb=False),                                      # the loop's own: a charge's
  dict(grips=True),                                      # it holds something
  dict(path=[H + IN / 2]),                               # one posture for a whole path
  dict(turns=[None]),                                    # ...or for a turn
  # a load: it takes no other posture at all, its body held where it has got to
  dict(reads=1.1 * rc.PRESSED_ASK_N), dict(reads=1.1 * rc.PRESSED_ASK_N, got_to=(-0.09, 0.15, 0.0)),
  dict(found=HELD), dict(found=(-0.20, 0.55, 0.0)),      # the one held; one lower
  dict(found=(0.0, 0.55, 0.0)),                          # higher and more bowed
  # the other hand holds, the body on its way down: kept where it has got to
  dict(other=True, got_to=(-0.09, 0.15, 0.0), found=(-0.09, 0.15, 0.0))])
def test_nothing_else_is(ask):
  assert not _carried(**ask).led


# --- whether the arm follows ------------------------------------------------

#: An arm half bent, its hand 0.51 m out at 0.96 m, as one that has just let go.
ARM = np.array([-1.25, 0.20, 0.20, 0.80, 0.30, 0.10])
#: Where it fails to follow the body, or its line back in; and one it follows to its end.
ON_ITS_WAY, ON_THE_LINE, AT_ITS_END = FOUND, (-0.22, 0.80, 0.0), (-0.20, 0.55, 0.0)
FOLLOWED = (0.0, 0.30, 0.0)


def _standing():
  """A bare reach whose robot stands in `HELD` with its left arm at `ARM`, and what
  `_follows` is asked: the hand's place and turn there, and its line's end."""
  r = _bare_reach()
  r.head_kind, r._trunk_statues, r._planner, r.trunk_view = "lidar", {}, None, None
  r.posture, r.posture_now, r.q_cmd["left"] = np.array(HELD), lambda: np.array(HELD), ARM.copy()
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  rc.statue(r.self_model, HELD, q0, r._arms())
  h, rot = (np.array(v) for v in r.self_model.grip_pose("left"))
  return r, (h, rot, h + IN)


def _steps(r, posture, asked, most: int = 400, **judge):
  left = [most]
  ends = r._follows("left", posture, *asked, None, left, **judge)
  return ends, most - left[0]


def test_the_arm_is_followed_up_with_the_body_then_along_its_line_to_its_end():
  r, asked = _standing()
  rise = {p: int(np.ceil((np.abs(np.subtract(p, HELD)) / rc.RAMPS).max() / rc.LED_S - 1e-9))
          for p in (ON_ITS_WAY, ON_THE_LINE, AT_ITS_END, FOLLOWED, HELD)}
  line = 12                                              # ...a step a centimetre
  ends, n = _steps(r, HELD, asked)
  assert ends < 0.001 and n == line and rise[HELD] == 0
  ends, n = _steps(r, FOLLOWED, asked)
  assert ends < 0.001 and n == rise[FOLLOWED] + line
  ends, n = _steps(r, ON_ITS_WAY, asked)
  assert ends is None and n <= rise[ON_ITS_WAY]
  ends, n = _steps(r, ON_THE_LINE, asked)
  assert ends is None and rise[ON_THE_LINE] < n < rise[ON_THE_LINE] + line
  # ...within a look's bar to its end, and so far off it
  ends, n = _steps(r, AT_ITS_END, asked)
  assert rc.LED_END_M < ends < rc.REACH_POS_TOL and n == rise[AT_ITS_END] + line
  # ...and no step past those it is given
  assert _steps(r, HELD, asked, line)[0] is not None
  assert _steps(r, HELD, asked, line - 1) == (None, line - 1)


@pytest.mark.parametrize("step, off_m, off_rad, ends", [
  (3, 0.99 * rc.REPLAN_M, 0.99 * rc.REPLAN_ROT, 0.0),    # a look's bars on its way
  (3, 1.01 * rc.REPLAN_M, 0.0, None), (3, 0.0, 1.01 * rc.REPLAN_ROT, None),
  (12, 0.99 * rc.REPLAN_M, 0.99 * rc.REACH_ROT_TOL, 0.99 * rc.REPLAN_M),  # at its end: so far off
  (12, 0.0, 1.01 * rc.REACH_ROT_TOL, None)])             # ...its turn a plan's
def test_how_far_off_it_may_be_and_how_far_turned(monkeypatch, step, off_m, off_rad, ends):
  r, asked = _standing()
  done = []

  def follow(side, pos, rot, turn):
    done.append(turn)
    return ARM, *((off_m, off_rad) if len(done) == step else (0.0, 0.0)), None
  monkeypatch.setattr(r._led_model(), "follow", follow)
  assert _steps(r, HELD, asked)[0] == ends
  assert set(done) == {rc.RAISE_RATE * rc.LED_S}, "...as fast as its loop may turn a joint"


def test_another_than_the_one_held_or_found_keeps_its_trunk_off_what_was_seen():
  r, asked = _standing()
  r._trunk_view, met = lambda: ("tree", "points"), []
  r._trunk = lambda posture, arms, lean, view: met.append((posture, view)) or {"part": "torso"}
  assert _steps(r, FOLLOWED, asked)[0] is not None and not met
  assert _steps(r, FOLLOWED, asked, judge=True)[0] is None
  assert met == [(FOLLOWED, ("tree", "points"))]
  r._trunk = lambda *a: None
  assert _steps(r, FOLLOWED, asked, judge=True)[0] is not None


def test_an_ask_leaves_the_planners_model_and_its_statues_as_they_were():
  """An ask that falls back is the flight it was, to the digit: a plan after it reads
  its own model as it left it."""
  r, asked = _standing()
  mine, plan = r.self_model.d.qpos.copy(), r._planner_model()
  # ...one that has worked out none: a process keeps one set for every model of a drawing,
  # and an earlier plan's may hold those asked here
  plan.statues = {}
  pose, cmd = plan.d.qpos.copy(), r.q_cmd["left"].copy()
  r.d, r.on_posture_led = NS(time=7.0), None
  r.sensed = np.zeros(3)
  assert r._led("left", FOUND, *asked) == HELD
  assert np.array_equal(r.self_model.d.qpos, mine) and np.array_equal(plan.d.qpos, pose)
  assert np.array_equal(r.q_cmd["left"], cmd)
  assert not plan.statues and r._trunk_statues, "...it kept its own"
  # ...but one the planner has worked out is read, never worked out again
  plan.statues["a posture"] = "its legs"
  assert r._led_model().statues["a posture"] == "its legs"
  r.sensed = np.full(3, np.nan)
  assert r._led_lean() is None, "...and before its model is first posed, no lean is read"


#: The let-go of a frame on a shelf (`shelf.checkout`, draw 50500) as its robot read it:
#: its joints and which way is down, its left arm's command, its hand's place and turn,
#: and where the move back in ends.
LET_GO = [np.array(v) for v in (
  [-1.173, -0.008, -0.005, 1.422, -0.555, -0.010, -1.204, 0.045, 0.016, 1.412, -0.509, -0.019,
   -0.002, -1.930, 0.080, 0.773, 0.125, -0.210, 0.804, -0.002, -0.099, -0.001, 0.298, 0.0, 0.002],
  [0.298, -0.010, -0.954], [-1.931, 0.082, 0.769, 0.126, -0.206, 0.808],
  [0.571, 0.210, 1.018], [[-0.008, 0.0, -1.0], [1.0, 0.0, -0.008], [0.0, -1.0, 0.0]],
  [0.420, 0.209, 1.027])]


def test_the_one_posture_a_real_let_go_had_is_taken_though_it_ends_half_a_centimetre_off():
  """Of the 18 tried there the arm can follow the body into one, and it ends 5.4 mm off
  the line's end: passed over, the job was flown as before and the frame pushed off its
  label, every pin green."""
  joints, down, arm, *asked = LET_GO
  r, _ = _standing()
  r.self_model.pose(joints, down)
  r.sensed, r.q_cmd["left"] = np.zeros(3), arm
  r.q_cmd["right"] = np.array([0.0, -0.1, 0.0, 0.3, 0.0, 0.0])
  r.d, r.told = NS(time=80.29), []
  r.on_posture_led = r.told.append
  took = r._led("left", FOUND, *asked)
  assert took == pytest.approx((-0.16, 0.30, -0.262), abs=1e-3) and not r.told[0]["held"]
  ends = r._follows("left", took, *asked, r._led_lean(), [rc.LED_STEPS], judge=True)
  assert rc.LED_END_M < ends < 0.007, "the premise: past what is taken at once"


# --- what is written --------------------------------------------------------

def test_each_reaches_the_rows_both_flyers_write_and_only_where_it_acted(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=_asked({NEAR}), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={},
         press_stops=[], eased_arrivals=[], rise_stops=[], replans_refused=[], postures_led=[],
         solves_again=[], lifts_near=[])
  HumanoidMission._wire_draw(m)
  assert postures_led(m.postures_led) == {}
  _took(m.reach)
  m.reach._follows = lambda side, posture, *a, **k: 0.0 if posture == HELD else None
  _took(m.reach)
  want = [[7.0, "left", "other", list(FOUND), list(NEAR)],
          [7.0, "left", "held", list(FOUND), list(HELD)]]
  body, fly = both_flyers(monkeypatch, postures_led=HumanoidBody.postures_led.fget(NS(mission=m)))
  assert [row["posturesLed"] for row in fly()] == [want, want]
  body.postures_led = []
  assert not any("posturesLed" in row for row in fly())
