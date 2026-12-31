"""The humanoid's hands in a procedure, and practice graded by the world (issue
#493, stages 2 and 3): the vocabulary as stated priors -- the hands' verbs and
sensors through the language's registries, none of them knowing the chest --
the arms' friction calibrated once and kept, a library that admits a
procedure only on its grader's pass, and the practice loop that shows a mind
how its procedure ran and the world's grade, never the grade's secrets.

Every test here is a direct call or the stub body: the flights that measure
the reference and the practice are `scripts/attempts.py`'s.
"""

import functools
import json
import math
import re
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from pluggybot import lifecycle as lc
from pluggybot.body import StubBody, body_for
from pluggybot.evaluation import practice as ep
from pluggybot.home import storeroom as sr
from pluggybot.humanoid import friction
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import parts as hp
from pluggybot.mind import practice as mp
from pluggybot.perception import tags
from pluggybot.procedure import axes, lang
from pluggybot.procedure import steps as st
from pluggybot.procedure.library import Library, LibraryRefused

from test_lid import lift, run, stub_world


# ---- the arms' friction, calibrated once and kept --------------------------------


def test_the_arms_friction_is_kept_as_calibrated_and_matches_their_motors_sheets():
  """The robot's own calibration (`humanoid_spike.py --friction --write`)
  against what its motors' sheets give the model (ours, never the
  robot's): a stale table -- a motor changed, the file left -- fails."""
  table = friction.load()
  assert set(table) == {f"{s}_{j}" for s in hm.SIDES for j in hm.ARM} | set(hm.WAIST)
  for name, row in table.items():
    sheet = hp.friction_nm(hm.CHOSEN.motor(name))
    assert row["coulomb"] == pytest.approx(sheet, rel=0.1), name
    assert abs(row["viscous"]) < 0.1, name


def test_friction_is_taken_off_only_a_joint_that_turns():
  table = {"left_elbow": {"coulomb": 0.1, "viscous": 0.02}}
  k = hm.ARM.index("elbow")
  qd = np.zeros(len(hm.ARM))
  qd[k] = 0.5
  assert friction.taken(table, "left", qd)[k] == pytest.approx(0.1 + 0.01)
  assert friction.taken(table, "left", -qd)[k] == pytest.approx(-0.11)
  # held still, its friction is anything up to its dry friction: none is taken
  qd[k] = friction.MOVING_RAD_S / 2
  assert not friction.taken(table, "left", qd).any()
  # ...and a joint with no row, or the other side, has none taken off
  qd[k] = 0.5
  assert not friction.taken(table, "right", qd).any()


def test_a_single_speed_cannot_tell_dry_friction_from_viscous_and_two_can():
  """The calibration sweeps at two speeds: at one, the two terms are one
  column and their split is anything."""
  dry, visc = 0.3, 0.05
  two = [(s * v, dry * s + visc * s * v, v) for v in (0.15, 0.45) for s in (1, -1)
         for _ in range(20)]
  got = friction.fit(two)
  assert got["coulomb"] == pytest.approx(dry) and got["viscous"] == pytest.approx(visc)
  one = [(s * 0.3, dry * s + visc * s * 0.3, 0.3) for s in (1, -1) for _ in range(20)]
  a = np.column_stack([np.sign([o[0] for o in one]), [o[0] for o in one]])
  assert np.linalg.matrix_rank(a) == 1


# ---- the vocabulary: the hands' verbs and sensors, through the registries -------


def test_a_hands_world_calls_its_own_verbs_and_a_served_world_is_unchanged():
  facts = st.hand_facts()
  table = st.language(facts)
  assert set(table) == set(facts.verbs)
  assert st.language(None) is st.VERBS
  # an unknown verb is refused naming the verbs this body has, never the
  # served robot's
  with pytest.raises(st.Refused) as e:
    lang.compile_procedure("def a():\n    fetch(\"module_claw\")\n", st.hand_facts())
  assert "have: wait, move, spot, watch, reach" in str(e.value) and "drive_to" not in str(e.value)
  # ...and the hands' vocabulary is ONE (#525): every hand verb, a verb as
  # an if's test and the maths wherever there are hands, `measure` alone an
  # arm's to take away
  assert set(st.HAND_VERBS) <= set(facts.verbs) and "measure" in facts.verbs
  assert "pull.moved" in facts.sensors and facts.verb_tests and facts.math
  bare = st.hand_facts(measure=False)
  assert "measure" not in bare.verbs and set(st.HAND_VERBS) <= set(bare.verbs)


def test_a_pull_asks_no_more_than_the_standing_body_holds_and_says_so():
  """#544 (Ben, 2026-10-25): `pull` asks at most what the standing body
  holds at a hand, 20 N -- held 3 s at a counter's height it stood to 30 N
  pulling back and 20 pushing away -- and its text says so, and that
  pushing away holds around two thirds of it. More is refused before a
  step runs, as any bound is."""
  pull = st.language(st.hand_facts())["pull"]
  assert pull.args["force"].hi == st.PULL_MOST_N == 20.0
  assert "your body holds a pull of 20 N at a hand, and pushing away from you around " \
         "two thirds of that" in " ".join(pull.doc.split())
  lang.compile_procedure('def a():\n    pull("left", -1, 0, 0, 20, 0.1)\n', st.hand_facts())
  with pytest.raises(st.Refused, match="force=21.0 is above 20.0"):
    lang.compile_procedure('def a():\n    pull("left", -1, 0, 0, 21, 0.1)\n', st.hand_facts())


def test_no_hand_verb_knows_the_chest():
  """Ben's condition on call 2: every verb generic, for any handle and any
  drawer -- a grip only shuts and says whether it holds, a hand is moved by
  its own verbs, a tag is found where it is -- and no default is the demo's
  grip (half a cube in, the fingers 25 deg down, the jaws across)."""
  for v in st.HANDS_VERBS.values():
    text = v.doc.lower()
    for word in ("lid", "chest", "knob", "hinge", "53", "drop handle", "drawer", "door",
                 "lever", "cupboard", "cabinet", "cube", "mat", "54", "55", "56", "57"):
      assert not re.search(rf"\b{word}\b", text), (v.name, word)
    for name, arg in v.args.items():
      if name in ("fx", "fy", "fz", "jx", "jy", "jz"):
        assert arg.default == 0.0, (v.name, name)


def test_the_hands_axes_and_sensors_are_registered_as_a_body_registers_its_own():
  assert set(axes.BODY_AXES["humanoid"]) == {f"{s}_{j}" for s in hm.SIDES for j in hm.ARM}
  for n in axes.BODY_AXES["humanoid"]:
    lo, hi = hm.joint_range(n)
    assert (axes.AXES[n].lo, axes.AXES[n].hi) == (float(lo), float(hi))
  facts = st.hand_facts()
  assert set(facts.sensors) <= set(axes.SENSORS)
  assert set(facts.axes) == set(axes.BODY_AXES["humanoid"])


class _Life:
  """A procedure's life on the stub body (`ProcedureLife`'s shape)."""

  def __init__(self, body):
    self.body, self.model, self.data = body, body.model, body.data
    self.reports, self.said = {}, []
    self.step_now = self.step_until = None
    self.aborting = False

  def interrupt_due(self):
    return False

  def interrupted_routine(self):
    return False
    yield

  def _say(self, text, detail="", **_):
    self.said.append(text)


def _stub():
  return StubBody(*_bare())


def _bare():
  import mujoco
  m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom name="floor" type="plane" size="3 3 0.1"/></worldbody></mujoco>')
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  return m, d


def _fly(source: str, body=None, measure: bool = True) -> dict:
  body = body or _stub()
  facts = st.hand_facts(measure=measure)
  proc = lang.compile_procedure(source, facts)
  return body.run(lang.run_procedure_routine(_Life(body), proc, facts))


def test_a_reach_that_does_not_hold_says_the_bodys_own_why():
  class Short(StubBody):
    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, refuse=False):
      return False
      yield

    def hand_why(self, side):
      return "stopped short"
  body = Short(*_bare())
  body.stopped["left"] = {"by": "reach"}
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n', body)
  step = ran["steps"][-1]
  assert not step["ok"] and step["why"] == "stopped short"
  # ...and how far from where it was asked its grip was (#711): at its side
  assert step["reason"].startswith(st.REACH_STOPPED_BY["reach"].format(hand="left") + "; as it")


@pytest.mark.parametrize("by, said", [
  ({"by": "pushed", "n": 52.4},
   "your right hand stopped short on its way in: it pushed on something before it got there, 52 N"),
  ({"by": "reach"}, "your right hand stopped short on its way in: out of reach from how you truly "
                    "stand"),
  ({"by": "caught"}, "your right hand stopped on its way out: it caught on something, which would "
                     "have tipped you toward it"),
  ({"by": "pressed"}, "your right hand stopped on its way out: it pressed on something and would "
                      "have tipped you away from it"),
  (None, "your right hand stopped short on its way: out of reach from how you truly stand, or "
         "pushing on something")])
def test_a_reach_that_stopped_short_says_the_cause_its_body_knows(by, said):
  """#743: a reach that stopped short said "out of reach from how you truly
  stand, or pushing on something", though its body knew which rule stopped
  it -- and at the cube Luca read a push on its board (129 of its 140 stops
  the force) as a stance too close, and stepped back. It says the rule its
  body says stopped it (`Body.hand_stopped`): a push on its way in and the
  force it read, out of reach on its way in, or caught on its way out, or
  pressed on what a push stopped it on there (#821) -- each no longer than
  the words before -- then how far its grip was; both, as before, where the
  body does not say."""
  class Short(StubBody):
    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, refuse=False):
      return False
      yield

    def hand_why(self, side):
      return "stopped short"
  body = Short(*_bare())
  if by is not None:
    body.stopped["right"] = by
  step = _fly('def a():\n    reach("right", 0.3, -0.2, 0.9)\n', body)["steps"][-1]
  assert not step["ok"] and step["why"] == "stopped short"
  assert step["reason"].startswith(said + "; as it stopped, its grip was "), step["reason"]
  assert len(said) <= len(st.REACH_WHY["stopped short"].format(hand="right"))


class _Held(StubBody):
  """A stub whose reach ends `short` m back along the fingers asked and
  `aside` m to its left, its hand reading `push` N along them -- or, `holds`
  False, stopped short by that push, or by the rule `cause` names (#743)."""
  short, push, holds, aside, cause = 0.0, 0.0, True, 0.0, "pushed"

  def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                    turns=None, refuse=False):
    # ...asked no turn, as if its arm had turned the fingers down
    fingers = -np.asarray(rot, dtype=float)[:, 2] if rot is not None else np.array([0.0, 0.0, -1.0])
    self.hands[side] = tuple(np.asarray(pos, dtype=float) - self.short * fingers
                             + [0.0, self.aside, 0.0])
    self._fingers = fingers
    self._why[side] = "" if self.holds else "stopped short"
    if not self.holds:
      self.stopped[side] = ({"by": "pushed", "n": self.push} if self.cause == "pushed"
                            else {"by": self.cause})
    return self.holds
    yield

  def hand_force(self, side):
    return tuple(self.push * getattr(self, "_fingers", np.zeros(3)))


def _held(short, push, holds=True, pose=(0.0, 0.0, 0.0)):
  body = _Held(*_bare())
  body.short, body.push, body.holds = short, push, holds
  body.start_at(*pose)
  return body


#: A grip from straight above, its jaws closing along x: Luca's at the cube.
ABOVE = 'def a():\n    reach("right", 0.3, -0.05, 0.79, 0, 0, -1, 1, 0, 0)\n'


def test_a_reach_that_stopped_short_says_how_far_short_its_grip_was_as_it_stopped():
  """#711, #710: a reach that stopped short on its way -- a pad pressing on
  the cube's board at 60-95 N as it went in -- says how far short its grip
  was as it stopped, back along its fingers, wherever the robot stands; one
  asked no turn, its fingers' way the arm's to find, how far from it -- its
  push said first, at the force it read (#743)."""
  pushed = "your right hand stopped short on its way in: it pushed on something before it got there, 45 N"
  assert st.REACH_STOPPED_BY["pushed"].format(hand="right", n=45.0) == pushed
  for pose in ((0.0, 0.0, 0.0), (2.0, 1.0, math.pi / 2)):
    step = _fly(ABOVE, _held(0.054, 45.0, holds=False, pose=pose))["steps"][-1]
    assert not step["ok"] and step["why"] == "stopped short"
    assert step["reason"] == (pushed + "; as it stopped, its grip was 5.4 cm from where you asked "
                              "-- 5.4 cm back along its fingers and 0.0 cm across them")
  # ...and one asked no turn, how far from where it was asked
  step = _fly('def a():\n    reach("right", 0.3, -0.05, 0.79)\n',
              _held(0.054, 45.0, holds=False))["steps"][-1]
  assert step["reason"] == pushed + "; as it stopped, its grip was 5.4 cm from where you asked"
  # ...and one held off across its fingers says so too (#711's reviews: a pad
  # caught on an edge and deflected 4 cm said nothing; 5 cm back and 3.5
  # aside said the 5 alone)
  body = _held(0.005, 45.0, holds=False)
  body.aside = 0.04
  step = _fly(ABOVE, body)["steps"][-1]
  assert step["reason"] == (pushed + "; as it stopped, its grip was 4.0 cm from where you asked "
                            "-- 0.5 cm back along its fingers and 4.0 cm across them")
  body = _held(0.05, 45.0, holds=False)
  body.aside = 0.035
  assert _fly(ABOVE, body)["steps"][-1]["reason"].endswith(
    "was 6.1 cm from where you asked -- 5.0 cm back along its fingers and 3.5 cm across them")


def test_a_hand_caught_on_its_way_out_says_how_far_and_nothing_of_its_fingers():
  """#743's review: a hand caught on its way out never began its line in,
  so asked a turn, it says how far its grip was from where it was asked and
  nothing along or across fingers that had not begun their way -- where one
  stopped on its line in says both (#711) -- nor one that pressed on its way
  out on what a push stopped it on (#821)."""
  for cause in ("caught", "pressed"):
    body = _held(0.054, 45.0, holds=False)
    body.cause = cause
    assert _fly(ABOVE, body)["steps"][-1]["reason"] == (
      st.REACH_STOPPED_BY[cause].format(hand="right")
      + "; as it stopped, its grip was 5.4 cm from where you asked"), cause
  body = _held(0.054, 45.0, holds=False)
  body.cause = "reach"
  assert _fly(ABOVE, body)["steps"][-1]["reason"] == (
    st.REACH_STOPPED_BY["reach"].format(hand="right") + "; as it stopped, its grip was 5.4 cm "
    "from where you asked -- 5.4 cm back along its fingers and 0.0 cm across them")


def test_a_reach_that_holds_claims_nothing_of_what_its_fingers_met():
  """#711: a reach's body routine ends the moment its command arrives, the
  hand still coming in and its force read as a holding hand's, still -- over
  the hands checks at set-outs 0-31, 10 of the 69 grips that then read 1 cm
  short and 10 N along their fingers touched nothing with any part of the
  arm; judged again at rest, the cube check placed 12 of 32 where it placed
  20. So one that holds says nothing of it, however short its hand reads."""
  for short, push in ((0.027, 31.0), (0.055, 38.0)):
    step = _fly(ABOVE, _held(short, push))["steps"][-1]
    assert step["ok"] and "short" not in step and "reason" not in step, step


@pytest.mark.parametrize("why", ["held", "fell"])
def test_a_withdraw_is_ok_only_once_its_arm_is_home(why):
  """#539: `withdraw` said ok as the arm's walk home began, the arm still
  seconds from home; it is ok once the body says home, else says why not."""
  class Away(StubBody):
    def release_routine(self, side, refuse=False):
      return why
      yield
  source = 'def a():\n    reach("left", 0.3, 0.2, 0.9)\n    withdraw("left")\n'
  step = _fly(source, Away(*_bare()))["steps"][-1]
  assert step["verb"] == "withdraw" and not step["ok"] and step["why"] == why
  assert step["reason"] == st.WITHDRAW_WHY[why].format(hand="left")
  assert _fly(source)["ok"]


@pytest.mark.parametrize("verb", ["move_hand", "pull"])
def test_a_hand_a_withdraw_left_held_is_told_why_it_is_not_out(verb):
  """#827 (Luca's tk_0075): a withdraw whose way home something holds leaves
  the arm held where it is (`Reach._ease`, phase "held"), no hand out
  (`Reach.out`), so a `move_hand` or a `pull` with it is refused "not out" --
  told only to `reach` with it first, beside "a hand that is OUT is one you
  have reached with, until you withdraw it", which a withdraw that did not
  get home reads as not over. It says the hand stopped short on its way home
  (`Body.arm_held`) -- never what holds it, nor where: held for the body's
  balance, or raised with the trunk by the stand asked after, neither is
  true on every way into it; a hand never out is told as before."""
  class Held(StubBody):
    def release_routine(self, side, refuse=False):
      # ...as the body leaves it: no hand out, its way home held
      self.hands.pop(side, None)
      self.held_arms.add(side)
      return "held"
      yield
  call = {"move_hand": 'move_hand("left", 0.3, 0.1, 0.9)',
          "pull": 'pull("left", 0, 0, 1, 10, 0.05)'}[verb]
  ran = _fly(f'def a():\n    reach("left", 0.3, 0.2, 0.9)\n    if not withdraw("left"):\n'
             f'        {call}\n', Held(*_bare()))
  withdrew, step = ran["steps"][-2:]
  assert withdrew["reason"] == st.WITHDRAW_WHY["held"].format(hand="left"), withdrew
  assert (step["verb"], step["ok"]) == (verb, False) and not ran["ok"], ran
  assert step["reason"] == ("your left hand is not out: it stopped short on its way home; "
                            "`reach` with it first"), step
  # ...and one never out, as before
  step = _fly(f'def a():\n    {call}\n')["steps"][-1]
  assert step["reason"] == "your left hand is not out: `reach` with it first", step


def test_a_verbs_report_is_read_as_sensors_and_none_before_it_runs():
  """`pull.*` is the last pull's report; read before any pull, the step
  fails and says so, never a 0."""
  ran = _fly('def a():\n    x = read("pull.moved")\n    wait(1)\n')
  assert "failedAt" in ran and "pull" in ran["steps"][-1]["reason"]
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    pull("left", 0, 0, 1, 10, 0.1)\n'
             '    m = read("pull.moved")\n    z = read("pull.dz")\n')
  assert ran["ok"] and ran["locals"]["m"] == pytest.approx(0.1)
  assert ran["locals"]["z"] == pytest.approx(1.0)


def test_a_hand_is_told_and_read_in_its_stance_frame():
  """A place a procedure gives is ahead / left / up of the stance, wherever
  the body stands and whichever way it faces."""
  body = _stub()
  body.start_at(2.0, 1.0, math.pi / 2)
  ran = _fly('def a():\n    reach("left", 0.3, 0.1, 0.9)\n    x = read("left.x")\n'
             '    y = read("left.y")\n', body)
  assert ran["locals"]["x"] == pytest.approx(0.3) and ran["locals"]["y"] == pytest.approx(0.1)
  wx, wy, _ = body.hand_at("left")
  assert (wx, wy) == pytest.approx((2.0 - 0.1, 1.0 + 0.3))


# ---- a library that admits only what its grader passed --------------------------


SOURCE = 'def opener():\n    wait(1)\n'


def test_a_library_admits_a_procedure_only_on_its_graders_pass():
  lib = Library(st.hand_facts())
  with pytest.raises(LibraryRefused, match="no grader's verdict"):
    lib.admit("opener", SOURCE, {"ok": True})
  failed, passed = [], []
  run(lift(up_to=0.5), sealed=failed)
  run(lift(), sealed=passed)
  assert not failed[0].ok and passed[0].ok
  with pytest.raises(LibraryRefused, match="did not pass it"):
    lib.admit("opener", SOURCE, failed[0])
  assert lib.names() == ()
  lib.admit("opener", SOURCE, passed[0])
  assert lib.runnable() == ("opener",)
  assert [r["verb"] for r in lib.refusals] == ["admit", "admit"]


# ---- practice: a mind shown how its procedure ran and the world's grade ----------


class Mind:
  """A stand-in mind: the answers it is given, in turn, and what it was
  asked (`messages.create`'s seam)."""

  def __init__(self, *sources):
    self.messages, self.sources, self.asked = self, list(sources), []

  def create(self, **kw):
    self.asked.append(kw)
    text = json.dumps({"think": "a try", "source": self.sources.pop(0)})
    return NS(content=[NS(type="text", text=text)], usage=NS(input_tokens=100, output_tokens=40))


def _practice(*sources, attempts=2):
  facts = st.hand_facts()
  mind = Mind(*sources)
  pr = mp.Practice(mind, "a-mind", facts, ep.JOB.format(limit=30))
  rows = ep.practice_on(0, pr, attempts, picture=False, budget_s=30.0,
                        build=lambda t: stub_world(t))
  return mind, pr, rows


def test_a_try_is_flown_graded_and_shown_back_and_a_refusal_goes_back_first():
  mind, pr, rows = _practice("def a():\n    nonsense()\n", 'def a():\n    wait(1)\n',
                             'def b():\n    wait(2)\n')
  # the refused source went back with its reasons, costing tokens, no try
  assert [t.kind for t in pr.turns] == ["first", "repair", "after"]
  assert "nonsense" in mind.asked[1]["messages"][-1]["content"]
  assert [r["attempt"] for r in rows] == [1, 2]
  first = rows[0]
  assert first["process"] == "practice" and first["skill"] == "a-mind"
  assert first["practice"]["procedure"] == "a"
  assert first["tokens"] == 2 * 140 and first["steps"] == 1
  assert [s["verb"] for s in first["practice"]["ran"]["steps"]] == ["wait"]
  assert not first["verdict"]["ok"]
  # the next turn is how the try went and the world's grade
  report = mind.asked[2]["messages"][-1]["content"]
  assert "TRY 1" in report and first["verdict"]["reason"] in report
  assert "line 2 wait: ok" in report and "(1 left)" in report


def test_a_try_is_shown_its_grade_never_its_secrets():
  """The catch's force is the grader's secret (`lid`'s): on the row under
  `secret`, never in what the mind is shown."""
  _, _, rows = _practice('def a():\n    wait(1)\n', attempts=1)
  row = rows[0]
  text = mp.report_text(1, row["practice"]["ran"], row["verdict"], row["simS"], row["cut"], 0)
  for name, value in row["secret"].items():
    assert value is not None and f"{value}" not in text, name
  assert "That was your last try." in text


def test_a_try_its_time_cut_is_shown_what_it_ran_never_no_procedure():
  """A procedure its try's limit cuts mid-verb ran, and the mind is shown
  what it ran and where the time ran out -- never "You had no procedure
  that compiled" (#530's review: the record was kept only when the run
  returned, and a cut run never does)."""
  _, _, rows = _practice('def a():\n    wait(1)\n    wait(60)\n', attempts=1)
  row = rows[0]
  assert row["cut"] and row["steps"] == 2
  assert [s["verb"] for s in row["practice"]["ran"]["steps"]] == ["wait"]
  text = mp.report_text(1, row["practice"]["ran"], row["verdict"], row["simS"], row["cut"], 0)
  assert "no procedure that compiled" not in text and "line 2 wait: ok" in text
  assert "was at line 3, wait, when the time ran out" in text
  assert "The try's time ran out after 30 s." in text


def test_the_practice_prompt_prescribes_nothing():
  """Its rules say what the body and the language are, never how to open
  anything; the job is told as its grader measures it."""
  for facts in (st.hand_facts(measure=False), st.hand_facts(), st.hand_facts(step=False)):
    text = mp.system_prompt(facts).lower()
    for word in ("lid", "chest", "knob", "hinge", "arc", "handle", "box", "drawer", "door"):
      assert not re.search(rf"\b{word}\b", text), word
  assert "both grippers start shut" in mp.system_prompt(st.hand_facts()).lower()
  job = ep.JOB.format(limit=300)
  assert "57 degrees" in job and "1.0 rad/s" in job and "tag 53" in job and "300 s" in job
  assert "26 mm" in job


# ---- the reference: the hand turns with the lid past the handle's stop -----------


def test_the_reference_turns_the_hand_with_the_lid_only_past_the_handles_stop():
  """A drop handle hangs free on its pin until its arm lies on the lid's
  front edge, 57 deg up: the arc keeps the hand's turn to `FREE_RAD`, the
  knob moving as the pin does, and turns it as the lid turns past it."""
  from pluggybot.evaluation import opener as op
  from pluggybot.evaluation.opener import Guess, rot_about
  g = Guess(knob=(0.35, 0.2, 0.81), yaw=0.0, top=0.97, hinge=(0.63, 0.2, 0.97),
            pin=(0.36, 0.2, 0.87))
  start, rot = np.array(g.knob), op.grip_turn(g, 0.0)
  ups, downs = op.arc(g, start, rot, top=op.TOP)
  rises = list(np.arange(op.STEP, op.TOP - 1e-9, op.STEP)) + [op.TOP]
  assert len(ups) == len(rises)
  for (p, r), s in zip(ups, rises):
    turned = max(0.0, s - op.FREE_RAD)
    assert r == pytest.approx(rot_about(g.axis, turned) @ rot, abs=1e-9)
    pin = np.array(g.hinge) + rot_about(g.axis, s) @ (np.array(g.pin) - g.hinge)
    assert p == pytest.approx(pin + rot_about(g.axis, turned) @ (start - g.pin), abs=1e-9)
  # ...and back down the same way, to under the grader's shut line
  assert downs[-1][0] == pytest.approx(ups[0][0] + (ups[0][0] - ups[1][0]), abs=0.02)
  assert downs[-1][1] == pytest.approx(rot, abs=1e-9)


def test_the_body_members_the_reference_leans_on_are_the_stubs_too():
  """`gaze_routine`, `hand_why` and a reach or a carry along a path: every
  body answers them (the stub at once)."""
  body = _stub()
  body.run(body.gaze_routine(0.25))
  assert body.hand_why("left") == ""
  assert body.run(body.reach_routine("left", (0.3, 0.2, 0.9), path=[(0.3, 0.2, 1.0)],
                                     turns=[np.eye(3)]))
  got = body.run(body.move_hand_routine("left", (0.3, 0.2, 1.1), path=[(0.3, 0.2, 1.0)],
                                        turns=[np.eye(3), np.eye(3)]))
  assert got["why"] == "arrived"


def test_the_jobs_time_limit_is_its_tasks_and_the_grader_reads_it():
  """Each set-out's own (`attempts.LIMIT_S`: the humanoid's, three times its
  reference's slowest pass at the counter), handed to the grader as
  `limitS`."""
  from pluggybot.challenge import lid
  from pluggybot.evaluation import attempts as at
  task = at.Task(chest=0)
  assert task.limit_s == at.LIMIT_S[("humanoid", "counter")] < at.BUDGET_S
  sealed = []
  row = run(lift(), sealed=sealed)
  # ...judged unrounded and shown to a tenth (`lid.SHOWN`)
  assert sealed[0].ok and sealed[0].metrics["limitS"] == round(task.limit_s, lid.SHOWN["limitS"])
  assert row["run"]["budgetS"] == task.limit_s
  m = dict(sealed[0].metrics, limitS=1.0)
  ok, _, why = lid.eval_lid(m)
  assert not ok and "past the 1 s the job allows" in why


# ---- a hand that is out: the rules its carries were debugged into --------------


def _bare_reach():
  """A `Reach` with no world: its own methods over state a test sets, its
  postures recorded rather than asked of a policy."""
  from pluggybot.humanoid import arms as ha
  from pluggybot.humanoid import reach as rc
  r = object.__new__(rc.Reach)
  r.self_model = ha.SelfModel()
  r.rest = {s: np.zeros(len(hm.ARM)) for s in hm.SIDES}
  r.phase = {s: "rest" for s in hm.SIDES}
  r.goal = {s: None for s in hm.SIDES}
  r.half, r.halves = {s: False for s in hm.SIDES}, dict.fromkeys(rc.HALVES, 0)
  r.cmd = {s: None for s in hm.SIDES}
  r.q_to = {s: np.zeros(len(hm.ARM)) for s in hm.SIDES}
  r.q_cmd = {s: np.zeros(len(hm.ARM)) for s in hm.SIDES}
  r.miss, r._off = {s: 0.0 for s in hm.SIDES}, {s: 0.0 for s in hm.SIDES}
  # ...nor a hand beside its body (`BESIDE_M`)
  r.at_side = {s: False for s in hm.SIDES}
  # ...nor a hand stopped on its way, nor a run behind a stop (#743)
  r.stopped = {s: None for s in hm.SIDES}
  r._pushes = {s: (0, 0, 0.0) for s in hm.SIDES}
  # ...nor what its depth camera saw where its arms swing, nor a swing refused (#747)
  r.seen, r.swung = None, {s: None for s in hm.SIDES}
  r.seen_at = {s: None for s in hm.SIDES}
  r._tree_seen, r._tree_key, r._tree = None, None, (None, None)
  # ...nor what it saw since its feet moved for its trunk, nor a trunk kept out (#763)
  r.trunk_view, r.trunked = None, {s: None for s in hm.SIDES}
  r._tip = {s: 0.0 for s in hm.SIDES}
  r._shove = {s: 0.0 for s in hm.SIDES}
  r._stall = {s: 0.0 for s in hm.SIDES}
  # ...nor a hand a push stopped, nor a move begun from one (#821)
  r.push_stopped, r.from_push = {s: False for s in hm.SIDES}, {s: False for s in hm.SIDES}
  r._drag = {s: 0.0 for s in hm.SIDES}
  # ...nor one caught on its way out from rest, nor a way home it went for that
  r.lineless, r.hand_eased = {s: False for s in hm.SIDES}, {}
  # ...nor one that let go of what it pulled
  r.gave = {s: False for s in hm.SIDES}
  # ...nor one a procedure sent and that ended far from its place
  r.far_for, r._far_run = {s: None for s in hm.SIDES}, {s: (0, 0, 0, 0.0) for s in hm.SIDES}
  r._full = {s: 0.0 for s in hm.SIDES}
  r.touched = {s: False for s in hm.SIDES}
  r.full_outs = {"ways": 0, "mostNm": 0.0, "stops": [], "now": {s: None for s in hm.SIDES}}
  r.slack = {s: True for s in hm.SIDES}
  r.speed = {s: rc.HAND_SPEED for s in hm.SIDES}
  r.pulls = {s: None for s in hm.SIDES}
  r.report = {s: None for s in hm.SIDES}
  r.posture = np.zeros(3)
  r.postures = []
  r.hold_posture = lambda height, pitch, waist=0.0: r.postures.append((height, pitch, waist))
  r.waist_cmd, r.waist_speed = np.zeros(len(hm.WAIST)), np.zeros(len(hm.WAIST))
  # ...its waist's driver commanded as recorded, never a world's
  r.waist_sent = []
  r.waist = NS(command=lambda target, feed: r.waist_sent.append(np.array(target)))
  r.grippers = {s: _Grip() for s in hm.SIDES}
  # ...and no load read at either hand (#699), each read off the whole body's
  # balance, closed
  r.force = {s: np.zeros(3) for s in hm.SIDES}
  r.closed = {s: True for s in hm.SIDES}
  # ...nor a grip its senses have placed: what an arm reads tips the body
  # nowhere (`_tipping`, which a loaded carry reads: #782)
  r.sensed_grip = {s: None for s in hm.SIDES}
  # ...nor a grip begun, nor what it holds raised, nor a pull's push read (#837)
  r.shut_at, r.raised = {s: None for s in hm.SIDES}, {s: False for s in hm.SIDES}
  r._pull_sizes, r.every, r.m = {s: [] for s in hm.SIDES}, 10, NS(opt=NS(timestep=0.002))
  r.homes, r._planner = {s: [] for s in hm.SIDES}, None
  r.outs = {s: [] for s in hm.SIDES}
  # ...and no other robot's body for its ways to keep off (#678)
  r.keep_out, r.kept, r.judged_home = [], {s: None for s in hm.SIDES}, {s: None for s in hm.SIDES}
  # ...nor a way home read on a posture going home beside it (#837)
  r.turned = {s: None for s in hm.SIDES}
  r.homes_turned = {"read": 0, "changed": 0, "ways": []}
  # ...and no carry (#682): home is the rest; nor a stand waiting on one (#693)
  r.carry_q = {s: None for s in hm.SIDES}
  r.stand_home = False
  # ...nor a way home still to be read home by its drivers (#693's family)
  r.homing = {s: False for s in hm.SIDES}
  r.held_for, r.lifted = {s: 0.0 for s in hm.SIDES}, {s: 0 for s in hm.SIDES}
  # ...nor an arm drawn in for a push it read hanging at rest (#798): its
  # arms read at their rest, nobody else about, and nobody told
  r.drawn = {s: None for s in hm.SIDES}
  r._rest_push, r._draw_wait = {s: 0.0 for s in hm.SIDES}, {s: -1.0 for s in hm.SIDES}
  r.rested = {s: True for s in hm.SIDES}
  r.others_look, r.on_draw = None, None
  # ...nor one the trunk carries into something, nor a posture ended for it
  r._trunk_push, r.press_ended, r.posture_must = {s: 0.0 for s in hm.SIDES}, None, False
  r.on_press_stop, r.on_arrival_eased = None, None
  # ...nor a hand whose grip keeps the body in its posture (#719)
  r.kept_by = {s: None for s in hm.SIDES}
  # ...nor a way out refused for its own trunk (#722)
  r.own = {s: None for s in hm.SIDES}
  r.allowed, r.left = {s: [] for s in hm.SIDES}, {s: [] for s in hm.SIDES}
  r.looks, r.looking = {s: 0 for s in hm.SIDES}, {s: False for s in hm.SIDES}
  r.sensed = np.full(len(hm.JOINT_NAMES), np.nan)
  # the whole body's reading off: the senses here are a test's stubs, not a
  # body's (`_feel`'s own tests turn it on) -- and the body taken as still
  # (#631: `arms.Motion`'s own tests are `test_felt`'s)
  r.standing = False
  # ...nor a step's walk (#798's (b'): a push read at rest while walking only then)
  r.stepping = False
  r.arm_force = {s: np.zeros(3) for s in hm.SIDES}
  r.motion = NS(read=lambda sm, qd, stand: None, sample=lambda *a: None)
  # ...its trunk upright by its IMU, at the posture its legs hold (#693's
  # second path: every way home reads how far the trunk leans back, `_leaning_back`)
  r.stand, r.d = NS(trunk=NS(gravity=_UPRIGHT), settled=True, goal=np.zeros(2),
                    posture=np.zeros(2)), NS(time=0.0)
  r.trim = np.zeros(2)
  r._back = {s: 0.0 for s in hm.SIDES}
  # ...nor a hand tied to what a pull pulls (#763): its body's ramps whole
  r.tied, r.pace, r._com_was = {s: False for s in hm.SIDES}, 1.0, []
  # ...nor its trunk held down
  r.trunk_held, r._held_down, r._held_told, r.on_trunk_held = False, 0.0, None, None
  # ...nor its arm, on a stop, solved again (`_follow`): its record, and its clock
  r.on_solve_again, r._again = None, {s: None for s in hm.SIDES}
  return r


def _UPRIGHT():
  """Gravity as an upright trunk's IMU reads it, its own frame."""
  return np.array([0.0, 0.0, -1.0])


def _standing_reach():
  """A bare reach on the robot's model of itself at the stand, its arms'
  rest the stand's and commanded there."""
  r = _bare_reach()
  q = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  r.self_model.pose(q, np.array([0.0, 0.0, -1.0]))
  r.rest = {s: q[r.self_model.arm[s]].copy() for s in hm.SIDES}
  r.q_cmd = {s: r.rest[s].copy() for s in hm.SIDES}
  return r


class _Grip:
  """A gripper as a bare reach reads it: holding what a test says, its jaws
  read open their whole stroke (nothing thin in them: `reach.CARRY_THIN_M`)."""

  holding = False
  gap_mean = hp.GRIPPER.stroke

  def held(self):
    return self.holding

  def sample(self):
    pass


def _turned(deg):
  from pluggybot.evaluation.opener import rot_about
  return rot_about(np.array([0.0, 1.0, 0.0]), math.radians(deg))


@pytest.mark.parametrize("phase", ["joints", "move"])
def test_an_arm_with_no_line_out_withdraws_home_in_joint_space(phase):
  """`move` on an arm's joint, then `withdraw`: there is no line to come
  out along, and unhandled the withdraw waited out the attempt -- nor for an
  arm still walking out to its pre-grasp, whose command is a past hold's;
  and the posture goes back to the stand."""
  from pluggybot.humanoid.arms import HandGoal
  r = _bare_reach()
  r.set_joints("left", r.rest["left"] + 0.3)
  if phase == "move":
    r.cmd["left"] = HandGoal(np.array([0.3, 0.2, 0.9]), None, 1.0)
    r.goal["left"], r.phase["left"] = HandGoal(np.array([0.4, 0.2, 0.9]), None, 1.0), "move"
  r.retreat("left")
  assert r.phase["left"] == "home" and r.goal["left"] is None
  assert np.allclose(([r.q_to["left"]] + r.homes["left"])[-1], r.rest["left"])
  assert r.postures == [(0.0, 0.0, 0.0)]


#: Where the arm's walk home began in #539's flights, raised before its
#: shoulder: the right's (pitch, roll, yaw, elbow, wrist pitch and roll),
#: and the left's mirror.
RAISED = np.array([-1.72, -1.44, 0.95, 1.03, 1.27, -0.05])


def _of(side, q_right):
  """The right arm's joints `q_right` for `side`: the left's mirror them
  (`reach.seed`, its own inverse)."""
  from pluggybot.humanoid import reach as rc
  return q_right if side == "right" else rc.seed("right", q_right)


def _posed_reach(pose: str):
  """`_standing_reach`, or posed as a reach's statue at the stand
  (`reach.plan`): its trunk 2.7 cm further ahead, the hanging hand past the
  toes."""
  from pluggybot.humanoid import reach as rc
  r = _standing_reach()
  if pose == "statue":
    rc._posed(r.self_model, 0.0, 0.0, np.array([hm.stand_qpos().get(n, 0.0)
                                                for n in hm.JOINT_NAMES]))
  return r


def _sent_home(r, side, q0):
  """The arm commanded at `q0` and sent home: the joint targets it walks."""
  r.set_joints(side, q0)
  r.q_cmd[side] = np.asarray(q0, dtype=float).copy()
  r.retreat(side)
  return [r.q_to[side]] + r.homes[side]


def _clear_of_counter(sm, side, q0, ways, front=0.279, top=0.72, turned=0.0) -> float:
  """The least distance from a counter as wide as the world -- its front
  edge `front` ahead of the soles' middle, its top `top` up (chest 0's),
  the robot `turned` deg toward it on the arm's side (its edge nearer
  there) -- to the arm's solid parts, m (negative: into it), as the arm
  walks in joint space from `q0` through `ways`: each capsule's axis less
  its radius, each box's corners."""
  import itertools
  import mujoco
  worst, prev = math.inf, np.asarray(q0, dtype=float)
  for w in ways:
    for t in np.linspace(0.0, 1.0, 41)[1:]:
      sm._set_arm(side, prev + (w - prev) * t)
      for part in ("upper_arm", "forearm", "gripper", "jaw_a_pad", "jaw_b_pad"):
        g = sm.m.geom(f"{side}_{part}").id
        pos, rot, size = sm.d.geom_xpos[g], sm.d.geom_xmat[g].reshape(3, 3), sm.m.geom_size[g]
        if sm.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
          pts, r = [pos + a * size[1] * rot[:, 2] for a in np.linspace(-1, 1, 5)], size[0]
        else:
          pts, r = [pos + rot @ (np.array(c) * size)
                    for c in itertools.product((-1, 1), repeat=3)], 0.0
        for p in pts:
          edge = front - math.tan(math.radians(turned)) * abs(p[1])
          off = (edge - p[0], p[2] - top)          # outside by either
          d = math.hypot(max(off[0], 0), max(off[1], 0)) if max(off) > 0 else max(off)
          worst = min(worst, d - r)
    prev = w
  return worst


@pytest.mark.parametrize("pose", ["stand", "statue"])
@pytest.mark.parametrize("side", hm.SIDES)
def test_an_arm_raised_over_a_counter_goes_home_at_its_side_never_down_onto_it(side, pose):
  """#539: straight home in joint space, a hand raised before its shoulder
  brought a jaw down onto the counter's front edge and rested there 1.3 s;
  judged on the robot's model of itself (straight home, the arm dips ahead
  of the robot's front), it rolls out to its side first and is lowered
  there, clear of any counter so far ahead. ⚠ As a reach's statue stands
  too: its hanging hand past the toes, judged from the toes alone straight
  home tied the side way and took it."""
  r = _posed_reach(pose)
  q0 = _of(side, RAISED)
  ways = _sent_home(r, side, q0)
  assert np.allclose(ways[-1], r.rest[side])
  sm = r.self_model
  assert _clear_of_counter(sm, side, q0, [r.rest[side]]) < 0, "the premise: straight onto it"
  assert _clear_of_counter(sm, side, q0, ways) > 0.05


#: Where the left arm's walk home began in the capability check's drawer
#: (#525, set-out 3), the drawer pulled 17 cm out toward the robot.
PULLED_CLOSE = np.array([0.75, 0.18, 0.11, 1.14, 1.18, 1.76])


def test_an_arm_none_of_it_ahead_of_the_robots_front_goes_straight_home():
  """What the hand worked over lies under it ahead of the robot's front, so
  an arm with none of it there worked over nothing there. Judged as if all
  under it were solid, the check's drawer, pulled close, took the side way:
  its roll-out swept a jaw into the drawer's face and pushed it 4 cm back
  in, and the job failed."""
  from pluggybot.humanoid import reach as rc
  r = _standing_reach()
  sm = r.self_model
  ahead = rc.front(sm, "left", r.rest["left"])
  sm._set_arm("left", PULLED_CLOSE)
  assert not (rc.outline(sm, "left")[:, 0] > ahead).any(), "the premise: none of it ahead"
  _sent_home(r, "left", PULLED_CLOSE)
  assert r.homes["left"] == [] and np.allclose(r.q_to["left"], r.rest["left"])


#: Where the cube check's left arm began its way home at set-out 0, the cube
#: set down (#560): its grip had left its roll at 2.75 rad.
CUBE_DOWN = np.array([0.9433, 2.7543, 0.0736, 2.0231, -0.5382, 1.0559])


@pytest.mark.parametrize("start", ["cube", "raised"])
def test_an_arm_comes_home_behind_a_counter_it_stands_turned_to(monkeypatch, start):
  """#560: the cube check stood 3-4 cm from its counter's face, turned 6
  deg to it; lowered in the hanging arm's line, the side way came down 55
  cm out, where the edge was nearer, and dragged a jaw over its top for
  10 s, the robot turning 20 deg. Its roll comes in pitched back
  (`HOME_BACK`). On the statue, the edge 2 cm nearer: the live arm hangs
  that much further forward."""
  from pluggybot.humanoid import reach as rc
  q0 = CUBE_DOWN if start == "cube" else _of("left", RAISED)
  r = _standing_reach()
  ways = _sent_home(r, "left", q0)
  assert _clear_of_counter(r.self_model, "left", q0, ways, front=0.13, turned=6.0) > 0.005
  monkeypatch.setattr(rc, "HOME_BACK", 0.0)
  r = _standing_reach()
  ways = _sent_home(r, "left", q0)
  assert _clear_of_counter(r.self_model, "left", q0, ways, front=0.13, turned=6.0) < -0.01, \
    "the premise: lowered in its hanging line, onto it"


@pytest.mark.parametrize("side", hm.SIDES)
def test_the_side_way_rolls_an_arm_out_to_its_own_side(side):
  """From a counter's height (the grip 0.30 m ahead, 0.25 out, 0.85 up), its
  roll inside `HOME_ROLL`: rolled out to it, on its own side, held there as
  its other joints come home; from #539's raised arm, rolled out further
  already, its roll kept."""
  from pluggybot.humanoid import reach as rc
  k = hm.ARM.index("shoulder_roll")
  lo, hi = hm.joint_range(f"{side}_shoulder_roll")
  outward = 1.0 if hi > -lo else -1.0
  r = _standing_reach()
  y = 0.25 if side == "left" else -0.25
  q0, miss, _ = rc.solve_seeded(r.self_model, side, np.array([0.30, y, 0.85]), None)
  assert miss < 0.01 and abs(q0[k]) < rc.HOME_ROLL
  ways = _sent_home(r, side, q0)
  assert len(ways) == 4
  assert ways[0][k] * outward == pytest.approx(rc.HOME_ROLL) and ways[1][k] == ways[0][k]
  q0 = _of(side, RAISED)
  ways = _sent_home(_standing_reach(), side, q0)
  assert ways[0][k] == pytest.approx(q0[k]) and ways[1][k] == pytest.approx(q0[k])


def test_an_arm_no_lower_on_its_way_home_ahead_of_its_toes_goes_straight_there():
  """The side way is a detour (its sweep out to the side, 3 s): a hand low
  ahead of the robot's front, whose way home rises, walks straight home."""
  from pluggybot.humanoid import reach as rc
  r = _standing_reach()
  sm = r.self_model
  ahead = rc.front(sm, "right", r.rest["right"])
  q0, miss, _ = rc.solve_seeded(sm, "right", np.array([0.12, -0.2, 0.6]), None)
  sm._set_arm("right", q0)
  assert miss < 0.01 and (rc.outline(sm, "right")[:, 0] > ahead).any(), "the premise: some ahead"
  _sent_home(r, "right", q0)
  assert r.homes["right"] == [] and np.allclose(r.q_to["right"], r.rest["right"])


@pytest.mark.parametrize("straight,aside,taken", [(0.5, 0.0, 1), (5.0, 8.0, 1), (5.0, 0.0, 4)])
def test_the_side_way_is_taken_only_past_the_margin_and_where_it_dips_less(
    monkeypatch, straight, aside, taken):
  """`way_home`'s rule over the dips its judge gives each way, in
  `HOME_DIP_M`s: straight home unless that dips more than the margin, and
  the side way only where it dips less -- a detour that buys nothing is
  not taken."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "dip", lambda sm, side, q0, ways, *a:
                      (straight if len(ways) == 1 else aside) * rc.HOME_DIP_M)
  assert len(_sent_home(_standing_reach(), "right", RAISED)) == taken


def test_an_arm_is_home_once_its_rest_is_commanded_and_its_drivers_read_it_there():
  """`withdraw` is ok on `Reach.home` (#539): the rest commanded -- never an
  arm still on its way, whose command says it hangs -- and every joint read
  within `HOME_RAD` of it."""
  from pluggybot.humanoid import reach as rc
  r = _standing_reach()
  arm = r.self_model.arm["left"]
  r.sensed[arm] = r.rest["left"]
  assert r.home("left")
  r.sensed[arm[3]] += 2 * rc.HOME_RAD
  assert not r.home("left")
  r.sensed[arm[3]] = r.rest["left"][3]
  _sent_home(r, "left", r.rest["left"] + 0.3)
  assert r.phase["left"] == "home" and not r.home("left")


def test_a_second_retreat_partway_home_leaves_the_way_be():
  """`to_walk_routine` sends every arm not at rest home again: one partway
  along its way goes on, never planned afresh from where it is."""
  r = _standing_reach()
  way = [q.copy() for q in _sent_home(r, "right", RAISED)]
  r.q_cmd["right"] = (RAISED + r.rest["right"]) / 2
  r.retreat("right")
  got = [r.q_to["right"]] + r.homes["right"]
  assert len(got) == len(way) == 4 and all(np.allclose(a, b) for a, b in zip(way, got))


def _stepped(r):
  """A bare reach whose loop (`Reach._update`) runs: its senses, its trim and
  its drivers stubbed out, the drivers reading what holding each arm still
  takes as it is posed -- nothing pushing on a hand (read as zero torques, a
  hanging arm's own weight read as a hand pressing down, and #693's live
  family's rule held a way home on it)."""
  from types import SimpleNamespace
  n = len(hm.JOINT_NAMES)
  r.tau, r.qd, r.friction = np.zeros(n), np.zeros(n), {}
  r.force = {s: np.zeros(3) for s in hm.SIDES}

  def drivers(arms=None):
    # ...each arm's drivers reading what holding it still takes, as its model
    # is posed: its own force path (`_feel`) reads no push on either hand
    for s in hm.SIDES:
      r.tau[r.self_model.arm[s]] = r.self_model.gravity(s)
  r._pose = drivers
  r._trim = lambda dt: None
  r.arms = {s: SimpleNamespace(command=lambda *a: None) for s in hm.SIDES}
  return r


def test_the_walk_home_walks_every_target_in_turn_then_rests():
  """The loop walks the way home target by target, `home` until the last
  arrives -- its command at the rest -- and only then `rest`."""
  r = _stepped(_standing_reach())
  way = [q.copy() for q in _sent_home(r, "right", RAISED)]
  seen = [r.q_to["right"].copy()]
  for _ in range(2000):
    r._update(0.01)
    if not np.allclose(r.q_to["right"], seen[-1]):
      seen.append(r.q_to["right"].copy())
    if r.phase["right"] != "home":
      break
  assert r.phase["right"] == "rest" and np.allclose(r.q_cmd["right"], r.rest["right"])
  assert len(seen) == len(way) == 4 and all(np.allclose(a, b) for a, b in zip(seen, way))


def _held_at_rest(r, side, monkeypatch, lifts):
  """The arm sent home from `RAISED` and walked there by the loop, its
  drivers then reading every joint of it 0.3 rad off its rest -- where
  something holds it (`Reach.sensed`, the test's stub of them) -- with
  `lifts` the most a way home may take. Returns that reading."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", lifts)
  _sent_home(r, side, RAISED)
  for _ in range(2000):
    r._update(0.01)
    if r.phase[side] != "home":
      break
  assert r.phase[side] == "rest" and np.allclose(r.q_cmd[side], r.rest[side]), \
    "the premise: its command walked to the rest"
  read = r.rest[side] + 0.3
  r.sensed = np.zeros(len(hm.JOINT_NAMES))
  r.sensed[r.self_model.arm[side]] = read
  return read


def test_a_way_home_its_drivers_read_held_at_the_rest_is_eased_where_it_is_held(monkeypatch):
  """#693's live family (the 11-15 wake's drawer_g22 and drawer_g20, flown on
  73f8daf): a way home was over once its COMMAND reached the rest, whatever
  its drivers read -- an open jaw the way home had brought down on the
  counter's top pressed on toward the rest at 39-69 N for as long as nothing
  else moved the arm: 12 s into a withdraw's 15 s wait the robot went over
  backward, and a walk's hand-over read the arm home and walked it. Read
  off its rest `HELD_S` running with its rest commanded, the arm is held:
  its command where its drivers read it, pressing on nothing, out
  (`Reach.held`) -- never home."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=0)
  ticks = int(round(rc.HELD_S / 0.01))
  for _ in range(ticks - 1):
    r._update(0.01)
  assert r.phase["left"] == "rest" and np.allclose(r.q_cmd["left"], r.rest["left"]), \
    "held before `HELD_S`: an arm a few hundredths of a second behind its command is no hold"
  r._update(0.01)
  assert r.held("left") and not r.home("left")
  assert np.allclose(r.q_cmd["left"], held_at) and np.allclose(r.q_to["left"], held_at), \
    "still pressed on toward its rest"
  assert not r.homing["left"]
  for _ in range(50):
    r._update(0.01)
  assert r.held("left") and np.allclose(r.q_cmd["left"], held_at), "it moved on its own"
  # ...and a way home begins again from where it is held (a withdraw, a walk's hand-over)
  r.retreat("left")
  assert r.phase["left"] == "home" and r.homing["left"]


def test_an_arm_its_drivers_read_home_ends_its_way_home_there(monkeypatch):
  """Read home -- every joint within `HOME_RAD` of the rest -- a way home is
  over: no hold, however long after."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=1)
  assert not r.home_over("left"), "its command at the rest, its drivers not yet read"
  r.sensed[r.self_model.arm["left"]] = r.rest["left"] + 0.5 * rc.HOME_RAD
  r._update(0.01)
  assert r.phase["left"] == "rest" and not r.homing["left"] and r.home_over("left")
  r.sensed[r.self_model.arm["left"]] = held_at
  for _ in range(int(round(2 * rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.phase["left"] == "rest" and np.allclose(r.q_cmd["left"], r.rest["left"]), \
    "an arm at rest moved by something else was taken for a way home held"


def test_a_way_home_held_is_raised_twice_before_it_is_left_held(monkeypatch):
  """#693's withdraw case: held mid-way by a stall (`STALL_S`), a door's
  withdraw raised once stalled on the door's top again and was left by it:
  6 of W1's door_final50 flights at their live draws lost their grade, one
  falling as the stand came with its arm left held; raised again, 4 of them
  passed. A way home held is raised and sent home again twice (`LIFTS`), the
  third time left held."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=rc.LIFTS)
  for k in (1, 2):
    r.lifted["left"] = k - 1
    r.phase["left"], r.homing["left"] = "rest", True
    r._held_home("left")
    assert r.phase["left"] == "retreat" and r.lifted["left"] == k, k
  r.phase["left"], r.homing["left"] = "rest", True
  r._held_home("left")
  assert r.held("left") and r.lifted["left"] == 2 and np.allclose(r.q_cmd["left"], held_at)


def test_what_held_a_way_home_is_a_touch_until_one_is_over(monkeypatch):
  """Through its raise and the way home after it, and again where that one is held; a
  withdraw of an arm left held goes home with it."""
  r = _stepped(_standing_reach())
  _held_at_rest(r, "left", monkeypatch, lifts=1)
  assert not r.touched["left"]
  seen = []
  for _ in range(4000):
    r._update(0.01)
    if [r.phase["left"], r.touched["left"]] not in seen[-1:]:
      seen.append([r.phase["left"], r.touched["left"]])
    if r.held("left"):
      break
  assert seen == [["rest", False], ["retreat", True], ["home", True], ["rest", False], ["held", True]]
  r.retreat("left")
  assert r.phase["left"] == "home" and r.touched["left"] and not r.touched["right"]


def test_a_way_home_held_with_another_robot_by_is_never_raised(monkeypatch):
  """#678: a verb's way home is refused where every way would meet another
  robot's body; one judged from the top of a raise would take the way that
  comes least near it. With a robot by (`keep_out`), a held way home is left
  where it is held at once."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=1)
  r.keep_out = [(0.1, -0.61)]
  for _ in range(int(round(rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.held("left") and r.lifted["left"] == 0 and np.allclose(r.q_cmd["left"], held_at)


def test_an_arm_left_held_keeps_the_stand_from_no_other_arm():
  """The review of #693's family: the stand's return waits on every arm at
  ease (`AT_EASE`) -- an arm left held among them, as a carried one: kept
  out of it, the other arm's way home kept the robot bowed over the counter."""
  from pluggybot.humanoid import reach as rc
  r = _bowed_reach((0.0, 0.3, 0.0))
  r.phase["left"] = "held"
  # ...the right arm where the left was at the lever, mirrored
  asked = _set_off(r, "right", rc.seed("right", AT_THE_LEVER))
  assert r.stand_home and not asked, "the premise: the stand kept for the arm's home"
  assert ((0.0, 0.0, 0.0), "rest") in _homed(r, "right"), "the stand never came back"


def test_a_raise_its_arm_did_not_follow_is_left_held_there(monkeypatch):
  """#693b's second review: a raise runs as a retreat's line, which nothing
  blocks, and arrives by its command -- held from above, or under an edge, its
  arm pressed up at full stiffness and its way home would be judged from a
  command the arm never reached. One whose grip, by its senses, stays more
  than `BLOCKED_M` from where the raise went for `BLOCKED_S` after its
  command arrived is left held there (the third review: judged at the very
  tick, an arm only lagging its command would read held)."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=1)
  for _ in range(int(round(rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1
  top = r.goal["left"].pos.copy()
  r.cmd["left"].pos = top.copy()
  r.sensed_grip["left"] = top - np.array([0.0, 0.0, rc.BLOCKED_M + 0.01])
  assert r._raise_short("left")
  r.sensed_grip["left"] = top - np.array([0.0, 0.0, rc.BLOCKED_M - 0.01])
  assert not r._raise_short("left")
  # ...and the line's end takes the word, `BLOCKED_S` on: a raise held is left there
  monkeypatch.setattr(r, "_raise_short", lambda side: True)
  ticks = int(round(rc.BLOCKED_S / 0.01))
  for _ in range(ticks - 1):
    r._update(0.01)
  assert r.phase["left"] == "retreat", "left held before its arm had `BLOCKED_S` to follow"
  r._update(0.01)
  assert r.held("left") and not r.homing["left"] and np.allclose(r.q_cmd["left"], held_at)


#: The left arm as its drivers read it where the table job's `withdraw` was
#: held (lobby 26, #818's first bar): the open jaw on the plate it had laid,
#: the shoulder's sideways joint at its inner stop.
ON_THE_PLATE = np.array([-0.312, 0.063, -0.414, 1.111, -0.681, 0.017])


def _raised_off_the_plate(roll: float, follows: bool = True, arm=ON_THE_PLATE, pushed=True):
  """The arm held there (or at `arm`) for the push it reads -- or, not
  `pushed`, for another's reason -- and raised to its raise's end, the trunk
  rolling `roll` degrees on the way as it sways back, its drivers reading what
  they are told -- or, not `follows`, the arm where it was held: the reach, how
  far beside its line each tick's joints were told to put the hand, m, and the
  most a joint was told to turn in one, rad."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  sm, drivers = r.self_model, r._pose

  def caught(arms=None):
    sm._set_arm("left", arm if arms is None else arms["left"])
    drivers(arms)
  if not follows:
    r._pose = caught
  r.sensed = sm.q.copy()
  r.sensed[sm.arm["left"]], r.q_cmd["left"] = arm, arm.copy()
  sm._set_arm("left", arm)
  r.phase["left"], r.homing["left"] = "home", True
  r._shove["left"] = rc.HOME_TIP_S if pushed else 0.0
  r._held_home("left")
  return r, *_raise_walked(r, roll)


def _raise_walked(r, roll: float):
  sm, beside, steps = r.self_model, [], []
  for k in range(200):
    a = math.radians(roll * min(1.0, (k + 1) / 25))
    sm.pose(sm.q, np.array([0.0, -math.sin(a), -math.cos(a)]))
    was = r.q_cmd["left"].copy()
    r._update(0.01)
    if r.phase["left"] != "retreat":
      return np.array(beside), max(steps)
    beside.append(sm.grip_pose("left")[0] - r.cmd["left"].pos)
    steps.append(float(np.abs(r.q_cmd["left"] - was).max()))
  raise AssertionError("the raise never ended")


@pytest.mark.parametrize("pushed", [True, False])
def test_a_raise_lets_its_turn_go_where_its_arm_cannot_keep_both(pushed):
  """#818's first bar, the place laid (store 558070279): a hand held with its
  open jaw standing in the plate it had laid was raised 5 cm, its shoulder at
  its inner stop as the trunk swayed back: asked for the place and the turn,
  the solver gave up some of both, the hand went 5 cm aside on its way up, the
  jaw knocked the plate 3 cm by its rim, and the arm, short of its raise, was
  left held. Its turn let go, it goes straight up -- from the tick keeping it
  first costs the place more than the solver's own tolerance, for the rest of
  the raise -- and is sent home. Whatever held it (#825): kept, a stall's, a
  lean's or a rest's raise went as far aside, and the hands' check on door
  50090, its hand 8 cm off its line, was left held with the door at 20 deg
  (let go, the door opened to 87)."""
  from pluggybot.humanoid import reach as rc
  r, beside, step = _raised_off_the_plate(1.0, pushed=pushed)
  assert np.linalg.norm(beside, axis=1).max() <= rc.RAISE_OFF_M, "the hand was told beside its line"
  assert step < 0.02, "a joint's command jumped as the turn was let go"
  assert r.lifted["left"] == 1 and r.phase["left"] == "home"


#: ...and where a door held one (the hands' check, door 50184): pressed past
#: its stops, its upper arm's turn and its elbow 0.05-0.09 rad outside them.
PAST_ITS_STOPS = np.array([-2.820, 1.069, -2.145, 2.145, -0.748, 2.004])


@pytest.mark.parametrize("pushed", [True, False])
def test_a_raise_never_tells_a_joint_to_jump(pushed, monkeypatch):
  """Brought back inside its stops, an arm held past them keeps its place only
  with its wrist 0.34 rad round: told so in one tick, a stiff servo kicks into
  what holds it. It is told no faster than `RAISE_RATE`, its hand 5 mm off its
  line at most meanwhile -- whatever held it: door 50184's was a stall's
  (#825), its hand 35 mm off its line with the turn kept."""
  from pluggybot.humanoid import reach as rc
  _, beside, step = _raised_off_the_plate(0.0, arm=PAST_ITS_STOPS, pushed=pushed)
  off = np.linalg.norm(beside, axis=1)
  assert step <= rc.RAISE_RATE * 0.01 + 1e-9
  assert off.max() < 0.005 and off[-1] <= rc.RAISE_OFF_M
  monkeypatch.setattr(rc, "RAISE_RATE", math.inf)
  assert _raised_off_the_plate(0.0, arm=PAST_ITS_STOPS, pushed=pushed)[2] > 0.3, "the premise: one tick would jump it"


@pytest.mark.parametrize("pushed", [True, False])
def test_a_raise_its_arm_can_make_keeps_its_turn(pushed, monkeypatch):
  """...and a raise whose arm can keep both keeps its turn, every tick solved
  as before, whatever held it: of 216 raises a stall, a lean or a rest began,
  208 kept both within 2.0 mm and each is a flight's whole path from there on
  (#825)."""
  from pluggybot.humanoid import arms
  asked, real = [], arms.SelfModel.solve

  def solve(self, side, pos, rot=None, iters=40):
    asked.append(rot is not None)
    return real(self, side, pos, rot, iters)
  monkeypatch.setattr(arms.SelfModel, "solve", solve)
  r, _, _ = _raised_off_the_plate(-1.0, pushed=pushed)
  assert r.phase["left"] == "home" and len(asked) >= 25 and all(asked)


#: ...and one stretched up, its hand at 1.59 m: 5 cm higher is 4.4 out of its
#: reach, its turn free.
STRETCHED_UP = np.array([-2.5, 0.24, 0.06, 0.06, -0.32, -1.77])


@pytest.mark.parametrize("arm, follows", [(ON_THE_PLATE, False), (STRETCHED_UP, True)])
def test_a_raise_that_cleared_nothing_is_left_held(arm, follows):
  """A raise whose arm stayed where it was held, caught under an edge, or
  whose place is out of its arm's reach with its turn let go, is no start for
  a way home over the same thing: left held, as before. Judged by where its
  joints were told to put the hand, as #818's second round had it, the second
  was sent home again."""
  from pluggybot.humanoid import reach as rc
  r, beside, _ = _raised_off_the_plate(1.0, follows, arm)
  assert r.lifted["left"] == 1 and (np.linalg.norm(beside[-1]) < rc.BLOCKED_M) == (not follows), "the premise"
  assert r.phase["left"] == "held"


def test_the_stand_a_way_home_kept_comes_when_the_last_arm_is_left_held(monkeypatch):
  """#693b's fourth review: the stand a way home kept from the robot
  (`stand_home`) came only at a way home's end at the rest -- an arm left
  held there instead (its raises spent, or held too) left the robot bowed.
  It comes once every arm is at ease, however the last came to it."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  _held_at_rest(r, "left", monkeypatch, lifts=0)
  r.stand_home, r.postures = True, []
  for _ in range(int(round(rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.held("left") and not r.stand_home and r.postures == [(0.0, 0.0, 0.0)]


@pytest.mark.parametrize("by", [False, True])
def test_the_stand_an_arm_left_held_asks_keeps_the_waist_where_it_is(by, monkeypatch):
  """#785's option 1 (C21's flights of Luca's live stance of 11-28, and
  #693's leftover (a)'s fresh key 14): an arm left held -- its raises spent,
  or another robot by -- asked the stand at once, and the torso rose out of
  its crouch and turned its waist home with the held arm fixed to it: the
  held hand swung into the cupboard's door at 36-134 N and the robot went
  over backward. The stand it asks takes the stand's height and pitch alone,
  the waist kept where the posture has it; an arm that comes home takes the
  waist home with the stand, as before."""
  from pluggybot.humanoid import reach as rc
  waist = 0.5236
  r = _stepped(_standing_reach())
  _held_at_rest(r, "left", monkeypatch, lifts=0 if not by else 1)
  if by:
    r.keep_out = [(0.1, -0.61)]
  r.posture = np.array([-0.16, 0.0, waist])
  r.stand_home, r.postures = True, []
  for _ in range(int(round(rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.held("left") and not r.stand_home
  assert r.postures == [(0.0, 0.0, waist)], "the waist turned home with the arm held"
  # ...and an arm read home takes the waist home with the stand
  r = _stepped(_standing_reach())
  _sent_home(r, "left", RAISED)
  r.posture = np.array([-0.16, 0.0, waist])
  r.stand_home, r.postures = True, []
  for _ in range(2000):
    r._update(0.01)
    if r.postures:
      break
  assert r.postures == [(0.0, 0.0, 0.0)] and not r.held("left")


def test_a_new_move_ends_a_way_home_still_to_be_read():
  """A way home cut short by a move of the arm's own (`set_joints`, a
  reach) is over: no later rest reads it held."""
  r = _stepped(_standing_reach())
  r.homing["left"] = True
  r.set_joints("left", r.rest["left"])
  assert not r.homing["left"]


def test_a_carrys_way_ends_at_its_pose_never_waiting_to_be_read_home():
  """A walk's hand-over takes a hand that holds to its carry pose by the way
  home's own walk (#682): that way ends "carried", at its pose, and is no way
  home still to be read home -- left so, a walk's hand-over waited on it for
  good (`HumanoidMission.to_walk_routine`)."""
  r = _stepped(_standing_reach())
  r.set_joints("left", RAISED)
  r.q_cmd["left"] = RAISED.copy()
  r.carry_q["left"] = r.rest["left"] + 0.4
  r.retreat("left")
  assert r.homing["left"] and r.phase["left"] == "home"
  for _ in range(2000):
    r._update(0.01)
    if r.phase["left"] != "home":
      break
  assert r.phase["left"] == "carried" and not r.homing["left"]


def test_a_way_home_held_is_lifted_and_sent_home_again_before_it_is_left_there(monkeypatch):
  """...first lifted `LIFT_M` straight up from where its drivers put it,
  pressing on nothing as it goes, and sent home again from there, judged
  afresh (`_go_home`) -- `LIFTS` times a way home, then left held."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=1)
  for _ in range(int(round(rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1
  sm = r.self_model
  sm._set_arm("left", held_at)
  at, _ = sm.grip_pose("left")
  assert np.allclose(r.q_cmd["left"], held_at), "its command still pressed toward the rest"
  assert np.allclose(r.cmd["left"].pos, at) and np.allclose(r.goal["left"].pos, at + [0, 0, rc.LIFT_M])
  for _ in range(2000):
    r._update(0.01)
    if r.phase["left"] != "retreat":
      break
  assert r.phase["left"] == "home" and r.homing["left"], "not sent home again from the top"
  sm._set_arm("left", r.q_cmd["left"])
  assert sm.grip_pose("left")[0][2] == pytest.approx(at[2] + rc.LIFT_M, abs=0.005)
  # ...and held again there, its lifts spent: left where it is held
  for _ in range(2000):
    r._update(0.01)
    if r.phase["left"] != "home":
      break
  for _ in range(int(round(rc.HELD_S / 0.01))):
    r._update(0.01)
  assert r.held("left") and np.allclose(r.q_cmd["left"], held_at)
  # ...a way home begun anew lifts again
  r.retreat("left")
  assert r.lifted["left"] == 0


def _homed(r, side):
  """The stand's asks (`hold_posture`, recorded) as the loop walks the arm
  home: each with the phase the arm was in when it came."""
  seen = []
  r.hold_posture = lambda height, pitch, waist=0.0: seen.append(
    ((height, pitch, waist), r.phase[side]))
  for _ in range(2000):
    if r.phase[side] not in ("home", "retreat"):
      break
    r._update(0.01)
  return seen


#: The left arm as Luca's `withdraw` began its way home at the cupboard's
#: lever (#693, door draw 8, the judgment's own record): behind the toes, in
#: the bow it worked in.
AT_THE_LEVER = np.array([0.9008, 0.1824, 0.0185, 1.3846, 1.3785, -0.7419])


def _bowed_reach(posture):
  """`_stepped(_standing_reach())`, its model of itself posed as a reach's
  statue at `posture` (height, pitch, waist) and holding it."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  q = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  rc._posed(r.self_model, posture[0], posture[1], q)
  r.posture = np.array(posture, dtype=float)
  r.stand_home = False
  # ...its posture arrived where the policy was asked it, its trunk as bowed
  # as the posture by its IMU (#693's second path: no way home leans back)
  bow = float(posture[1])
  r.stand = NS(settled=True, goal=np.array(posture[:2], dtype=float), posture=np.array(posture[:2], dtype=float),
               trunk=NS(gravity=lambda: np.array([math.sin(bow), 0.0, -math.cos(bow)])))
  return r


def _some_ahead(r, side, q):
  """Whether some part of the arm at `q` stands further ahead than the
  robot's front, on its model as it stands (the judgment's own reading,
  `reach.front`, `outline`); leaves the model's arm at `q`."""
  from pluggybot.humanoid import reach as rc
  sm = r.self_model
  ahead = rc.front(sm, side, r.rest[side])
  sm._set_arm(side, q)
  return bool((rc.outline(sm, side)[:, 0] > ahead).any())


def _set_off(r, side, q0, carry=None):
  """The arm commanded at `q0` and sent home (`retreat`, as a withdraw's
  hand-over does), a carry pose its way's end where given: the stand's asks
  as it sets off (`hold_posture`, recorded)."""
  r.set_joints(side, q0)
  r.q_cmd[side] = np.asarray(q0, dtype=float).copy()
  r.carry_q[side] = carry
  asked = []
  r.hold_posture = lambda height, pitch, waist=0.0: asked.append((height, pitch, waist))
  r.retreat(side)
  return asked


def test_off_the_stand_an_arm_with_none_of_it_ahead_has_the_stand_once_it_is_home():
  """#693: Luca's `withdraw` at the cupboard's lever (11-12, 19:59) fell
  after its way home. The way home is judged on the robot's model of itself
  as it stands, and no part of the arm was ahead of the robot's front, so it
  was judged straight, unchecked; from the bow it worked in it stays behind
  the toes -- but the stand was asked as the arm set off, and on the stand's
  statue the same joints swing 3.4 cm past the toes and down to the
  counter's top: a jaw pressed on it for a second, 29-45 N*s up, and the
  robot went over backward (5 of 33 draws flown, 10 with no step back). Off
  the stand -- bowed, or crouched and turned -- such an arm has the stand
  once it is home, its command at the rest, or at the carry pose a walk
  carries it at (#682). An arm with some of it ahead has the stand as it
  sets off, as before (held, a crouch's side way swept the jaws into a
  cupboard's opened door and a turn held to the end swung the hanging arm
  into a table's leg); at the stand, as before; and with the other hand out,
  never."""
  for posture in ((0.0, 0.3, 0.0), (-0.16, 0.0, 0.52)):
    r = _bowed_reach(posture)
    assert not _some_ahead(r, "left", AT_THE_LEVER), f"{posture}: the premise, none of it ahead"
    assert _set_off(r, "left", AT_THE_LEVER) == [], f"{posture}: asked as the arm set off"
    assert _homed(r, "left") == [((0.0, 0.0, 0.0), "rest")], posture
  # ...carried (#682): at the carry pose
  r = _bowed_reach((0.0, 0.3, 0.0))
  assert _set_off(r, "left", AT_THE_LEVER, np.array([0.15, 0.25, 0.0, 2.0, 0.0, 0.0])) == []
  assert _homed(r, "left") == [((0.0, 0.0, 0.0), "carried")]
  # ...some of it ahead: as it sets off, as before
  r = _bowed_reach((0.0, 0.3, 0.0))
  assert _some_ahead(r, "left", _of("left", RAISED)), "the premise: some of it ahead"
  assert _set_off(r, "left", _of("left", RAISED)) == [(0.0, 0.0, 0.0)]
  assert _homed(r, "left") == []
  # ...at the stand: as it sets off, as before
  r = _bowed_reach((0.0, 0.0, 0.0))
  assert _set_off(r, "left", AT_THE_LEVER) == [(0.0, 0.0, 0.0)]
  assert _homed(r, "left") == []
  # ...with the other hand out (moved joint by joint), never
  r = _bowed_reach((0.0, 0.3, 0.0))
  r.set_joints("right", RAISED)
  assert _set_off(r, "left", AT_THE_LEVER) == []
  assert _homed(r, "left") == []
  # ...with the other arm going home too, judged apart, as they set off (the
  # review of #693: a walk's hand-over sends both)
  r = _bowed_reach((0.0, 0.3, 0.0))
  r.set_joints("right", RAISED)
  r.q_cmd["right"] = RAISED.copy()
  r.retreat("right")
  assert r.phase["right"] == "home"
  assert _set_off(r, "left", AT_THE_LEVER) == [(0.0, 0.0, 0.0)]
  # ...and with the posture still walking to a plan a retreat cut short, as
  # it sets off: not the posture the way was judged in
  r = _bowed_reach((0.0, 0.3, 0.0))
  r.stand = NS(settled=False, posture=r.stand.posture)
  assert _set_off(r, "left", AT_THE_LEVER) == [(0.0, 0.0, 0.0)]


def test_a_posture_asked_ends_the_stand_a_way_home_was_keeping():
  """#693's review: the stand an arm's way home keeps (`stand_home`) waits
  on nothing once another posture is asked -- a reach's, an aside's -- or
  it would stand the robot up later, mid-work."""
  from pluggybot.humanoid import reach as rc
  r = _bowed_reach((0.0, 0.3, 0.0))
  _set_off(r, "left", AT_THE_LEVER)
  assert r.stand_home, "the premise: the stand kept for the arm's home"
  r.stand = NS(settled=True, ask=lambda height, pitch: None)
  r.trim = np.zeros(2)
  rc.Reach.hold_posture(r, -0.08, 0.15)
  assert not r.stand_home


def test_the_joints_an_arm_is_judged_home_by_are_its_drivers_reading():
  """`Reach.sensed` is what the drivers read -- never the command the model
  is posed at after (#539: aliased to it, home was the command's arrival
  again)."""
  from types import SimpleNamespace
  r = _standing_reach()
  read = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES]) + 0.2
  r.d = None
  r.stand = SimpleNamespace(
    joints=SimpleNamespace(read=lambda d: (read.copy(), np.zeros_like(read), np.zeros_like(read))),
    trunk=SimpleNamespace(gravity=lambda: np.array([0.0, 0.0, -1.0])))
  r._pose(r.q_cmd)
  assert np.allclose(r.sensed, read)


def test_the_way_home_is_judged_as_the_robot_stands_and_moves_nothing_of_its_model():
  """Judged on the planner's model posed as the live one stands, whatever the
  planner was left at, and the live model left as it was."""
  from pluggybot.humanoid import reach as rc
  want = [q.copy() for q in _sent_home(_standing_reach(), "right", RAISED)]
  r = _standing_reach()
  rc._posed(r._planner_model(), -0.25, 1.1, np.array([hm.stand_qpos().get(n, 0.0)
                                                      for n in hm.JOINT_NAMES]))
  live = r.self_model.q.copy(), r.self_model.d.qpos.copy()
  got = _sent_home(r, "right", RAISED)
  assert len(got) == len(want) and all(np.allclose(a, b) for a, b in zip(want, got))
  assert np.array_equal(r.self_model.q, live[0]) and np.array_equal(r.self_model.d.qpos, live[1])


#: A table's edge at the robot's front (#560's set-out, 13 cm out): 7 mm
#: ahead of the hanging grip, whose top is at the top's underside.
TABLE_EDGE = 0.116


def _over_table(side):
  """A reach's goal over that table where the set-out's cup stands, 0.42 m
  ahead and 0.30 to its side, fingers down at 45 deg as the cup is taken."""
  from pluggybot.humanoid.arms import HandGoal, frame
  return HandGoal(np.array([0.415, 0.304 if side == "left" else -0.304, 0.78]),
                  frame((0.707, 0.0, -0.707), (0.0, 1.0, 0.0)))


def _pre_grasp(r, side):
  from pluggybot.humanoid import reach as rc
  return r._planned(side, _over_table(side), rc.APPROACH_M, rc.REACH_POSTURES, True)[0][1]


def test_an_arm_reaching_over_a_table_at_its_front_goes_out_at_its_side():
  """#560: standing 13 cm from a 0.72 m table's edge, the left arm's
  straight way out in joint space to a pre-grasp over it drove its forearm
  and gripper into the table at 353-359 N; judged as the way home is, from
  its other end (`way_out`), it pitches back, rolls out to its side, goes
  out with its roll held, then in, clear of a table whose edge is at the
  robot's front."""
  r = _standing_reach()
  q_pre = _pre_grasp(r, "left")
  assert r.reach("left", _over_table("left")) and r.phase["left"] == "move"
  ways = [r.q_to["left"]] + r.outs["left"]
  sm = r.self_model
  assert len(ways) == 4 and np.allclose(ways[-1], q_pre)
  assert _clear_of_counter(sm, "left", r.rest["left"], [q_pre], front=TABLE_EDGE) < -0.05, \
    "the premise: straight into it"
  assert _clear_of_counter(sm, "left", r.rest["left"], ways, front=TABLE_EDGE) > 0.01


def test_a_hand_already_out_reaches_on_straight():
  """The side way is an arm's from its own side: one out ahead of the
  robot's front walks straight to its next pre-grasp, sweeping nothing it
  worked over aside."""
  from pluggybot.humanoid import reach as rc
  r = _standing_reach()
  q0, miss, _ = rc.solve_seeded(r.self_model, "right", np.array([0.35, -0.25, 0.85]), None)
  assert miss < 0.01
  r.q_cmd["right"] = q0
  q_pre = _pre_grasp(_standing_reach(), "right")
  assert len(r.way_out("right", q_pre)) == 1


def test_the_way_out_walks_every_target_in_turn_and_a_stop_ends_it():
  """The loop walks the way out target by target to the pre-grasp, the
  approach waiting on its last (the posture held back here); and a way out
  ended -- withdrawn, stopped (`halt`), or an arm moved joint by joint --
  walks none of what was left of it."""
  from types import SimpleNamespace
  from pluggybot.humanoid.arms import HandGoal
  r = _stepped(_standing_reach())
  r.stand = SimpleNamespace(settled=False)
  q_pre = _pre_grasp(r, "right")
  way = r.way_out("right", q_pre)
  r.goal["right"] = HandGoal(np.zeros(3), None, 1.0)
  r.q_to["right"], r.outs["right"], r.phase["right"] = way[0].copy(), [q.copy() for q in way[1:]], "move"
  seen = [r.q_to["right"].copy()]
  for _ in range(2000):
    r._update(0.01)
    if not np.allclose(r.q_to["right"], seen[-1]):
      seen.append(r.q_to["right"].copy())
  assert r.phase["right"] == "move" and np.allclose(r.q_cmd["right"], q_pre)
  # (a leg whose ends are one pose -- a roll already out -- changes no target)
  legs = [q for k, q in enumerate(way) if not k or not np.allclose(q, way[k - 1])]
  assert len(seen) == len(legs) >= 3 and all(np.allclose(a, b) for a, b in zip(seen, legs))
  for end in ("retreat", "halt", "set_joints"):
    r = _standing_reach()
    r.stand = SimpleNamespace(trunk=SimpleNamespace(gravity=lambda: np.array([0.0, 0.0, -1.0])),
                              posture=np.zeros(2))
    r.goal["right"] = HandGoal(np.zeros(3), None, 1.0)
    r.q_to["right"], r.outs["right"], r.phase["right"] = way[0].copy(), [way[1].copy()], "move"
    if end == "set_joints":
      r.set_joints("right", r.rest["right"])
    else:
      getattr(r, end)("right", *(("until",) if end == "halt" else ()))
    assert r.outs["right"] == [], end


def test_a_carry_that_stops_says_how_short_it_fell_and_holds_the_turn_it_was_asked():
  from pluggybot.humanoid.arms import HandGoal
  r = _bare_reach()
  asked, sagged = np.eye(3), _turned(9.0)
  r.cmd["left"] = HandGoal(np.zeros(3), asked.copy(), 1.0)
  r.goal["left"] = HandGoal(np.array([0.10, 0.0, 0.0]), asked.copy(), 1.0)
  r.pulls["left"] = {"start": np.zeros(3), "t": 1.0, "peak": 0.0}
  r.phase["left"] = "carry"
  h = np.array([0.03, 0.0, 0.0])
  r._end("left", "out of reach", h, sagged)
  assert r.report["left"]["shortM"] == pytest.approx(0.07)
  assert np.allclose(r.goal["left"].pos, h) and np.allclose(r.cmd["left"].pos, h)
  assert np.allclose(r.cmd["left"].rot, asked) and np.allclose(r.goal["left"].rot, asked)


def test_a_carry_keeps_the_turn_it_was_asked_and_a_path_of_turns_keeps_its_posture():
  from pluggybot.humanoid.arms import HandGoal
  r = _bare_reach()
  asked, sagged, h = np.eye(3), _turned(9.0), np.array([0.35, 0.2, 0.9])
  r.cmd["left"] = HandGoal(h.copy(), asked.copy(), 1.0)
  r.goal["left"] = HandGoal(h.copy(), asked.copy(), 1.0)
  r.phase["left"] = "hold"
  r.grip_now = lambda side: (h.copy(), sagged)
  planned = []
  r.posture_for = lambda side, pos, rot=None: planned.append(rot) or (0.0, 0.0, 0.0)
  r.path_for = lambda side, poses, rot=None: planned.append(rot) or (0.0, 0.0, 0.0)
  assert r.carry("left", h + [0.0, 0.0, 0.05])
  assert np.allclose(planned[-1], asked) and np.allclose(r.cmd["left"].rot, asked)
  assert not r.pulls["left"]["fixed"]
  # ...and one given its turns alone is a path: its posture held to its end
  assert r.carry("left", h + [0.0, 0.0, 0.05], path=[], turns=[asked])
  assert r.pulls["left"]["fixed"]


def test_a_two_jaw_grip_is_planned_half_a_turn_round_where_asked_and_never_when_told_not(
    monkeypatch):
  from pluggybot.humanoid import reach as rc
  from pluggybot.humanoid.arms import HandGoal
  asked = _turned(10.0)

  def plan(side, goal, model=None, postures=rc.REACH_POSTURES, approach=rc.APPROACH_M, **kw):
    return None if np.allclose(goal.rot, asked) else ((0.0, 0.0, 0.0), np.zeros(6), np.zeros(6),
                                                      True)
  monkeypatch.setattr(rc, "plan", plan)
  r = _bare_reach()
  r.slack = {s: True for s in hm.SIDES}
  assert r.reach("left", HandGoal(np.array([0.35, 0.2, 0.9]), asked, 1.0))
  assert np.allclose(r.goal["left"].rot, asked @ np.diag([-1.0, -1.0, 1.0]))
  assert not _bare_reach().reach("left", HandGoal(np.array([0.35, 0.2, 0.9]), asked, 1.0),
                                 flip=False)


def test_the_statue_stands_back_with_its_arm_held_out():
  """The planner's statue balanced with the arm where it is going: held out
  forward, its pelvis stands back of the one with arms hanging, as the
  standing policy's does (3-7 cm in front of the robot, balanced hanging)."""
  from pluggybot.humanoid import arms as ha
  from pluggybot.humanoid import reach as rc
  sm = ha.SelfModel()
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  rc._posed(sm, 0.0, 0.0, q0)
  hanging = float(sm.d.qpos[0])
  rc._posed(sm, 0.0, 0.0, q0, rc._arm("left", np.array([-1.4, 0.1, 0.0, 0.3, 0.0, 0.0])))
  assert float(sm.d.qpos[0]) < hanging - 0.005


def test_the_hands_force_stays_bounded_where_the_arm_is_straight():
  """Read off the motors through the grip's Jacobian, a straight arm's
  force blew up on a few hundredths of a N*m: the directions the arm
  cannot tell apart are left out (`arms.FORCE_SIGMA`)."""
  from pluggybot.humanoid import arms as ha
  sm = ha.SelfModel()
  q = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  sm.pose(q, np.array([0.0, 0.0, -1.0]))
  sm._set_arm("left", np.zeros(len(hm.ARM)))
  noise = np.array([0.03, -0.02, 0.02, -0.03, 0.02, -0.01])
  assert float(np.linalg.norm(sm.hand_force("left", sm.gravity("left") + noise))) < 5.0


def test_a_shut_grippers_word_waits_until_its_jaws_have_closed_or_held():
  """A knob swings off a pad and back as the jaws close: read at once, the
  gripper said it held nothing (`body.GRIP_SETTLE_S`)."""
  from pluggybot.humanoid import body as hb
  from pluggybot.humanoid.arms import HELD_GAP_M
  clock = {"t": 0.0}

  class Jaws:
    shut_asked = False

    def shut(self, force=None):
      self.shut_asked = True

    def open(self, width=None):
      self.shut_asked = False

    def held(self):
      return self.shut_asked and clock["t"] >= 1.0

    def read(self):
      return (2 * HELD_GAP_M, 0.0)
  b = object.__new__(hb.HumanoidBody)
  b.mission = NS(to_stand_routine=lambda: iter(()),
                 reach=NS(grippers={"left": Jaws()}, ease=lambda side: False))

  def hold(seconds):
    clock["t"] += seconds
    return
    yield
  b.hold_routine = hold
  routine = b.grip_routine("left", True)
  with pytest.raises(StopIteration) as done:
    next(routine)
  assert done.value.value is True


def test_a_hand_pressed_on_what_it_met_is_eased_before_its_jaws_shut():
  """#560: a cube's grip point, the fingers' middle, held 2-3 cm past where
  their tips met its board, the arm pressing them on it at 40-120 N; the
  jaws dragged across it as they shut and the feet swivelled 4-6 deg.
  Held -- holding, or stopped on its way, pressed hardest -- and pushing on
  along its fingers past `EASE_N`, the hand is held where its senses put
  it, its command walked there at `HAND_SPEED` (a setpoint is ramped);
  under it, or on its way, nothing moves."""
  from pluggybot.humanoid import reach as rc
  from pluggybot.humanoid.arms import HandGoal, frame
  r = _bare_reach()
  rot = frame((0.5, 0.0, -0.866), (0.0, 1.0, 0.0))
  goal = np.array([0.32, 0.17, 0.78])
  at = goal - 0.025 * (-rot[:, 2])                 # its tips met the board 2.5 cm short
  for phase, push, eased in (("hold", rc.EASE_N + 5.0, True), ("blocked", rc.EASE_N + 5.0, True),
                             ("hold", rc.EASE_N - 5.0, False), ("approach", rc.EASE_N + 5.0, False),
                             ("carry", 40.0, False)):
    r.phase["left"], r.speed["left"] = phase, rc.HOLD_SPEED
    r.cmd["left"], r.goal["left"] = HandGoal(goal.copy(), rot, 1.0), HandGoal(goal.copy(), rot, 1.0)
    r.sensed_grip = {"left": at.copy(), "right": None}
    r.force = {"left": push * -rot[:, 2], "right": np.zeros(3)}
    assert r.ease("left") is eased, (phase, push)
    assert np.allclose(r.goal["left"].pos, at if eased else goal) and np.allclose(r.cmd["left"].pos, goal)
    if eased:
      assert r.phase["left"] == "hold" and np.allclose(r.goal["left"].rot, rot)
      # ...its command walked there one command at a time, never put there
      r._line("left", 0.01)
      step = float(np.linalg.norm(r.cmd["left"].pos - goal))
      assert step == pytest.approx(rc.HAND_SPEED * 0.01, rel=1e-6)


@pytest.mark.parametrize("closed", [True, False])
def test_a_shut_eases_its_hand_first_and_an_open_does_not(closed):
  from pluggybot.humanoid import body as hb
  order = []

  class Jaws:
    def shut(self, force=None):
      order.append("shut")

    def open(self, width=None):
      order.append("open")

    def held(self):
      return True

    def read(self):
      return (0.02, 50.0)
  b = object.__new__(hb.HumanoidBody)
  b.mission = NS(to_stand_routine=lambda: iter(()),
                 reach=NS(grippers={"left": Jaws()}, ease=lambda side: order.append("ease")))
  b.hold_routine = lambda seconds: iter(())
  b.run = None
  for _ in b.grip_routine("left", closed):
    pass
  assert order == (["ease", "shut"] if closed else ["open"])


def test_the_mind_is_told_the_time_limit_its_try_is_cut_at():
  from pluggybot.evaluation import attempts as at
  task = at.Task(chest=0, body="humanoid", mount="counter")
  assert f"{task.limit_s:.0f} s at most" in ep.job_for(task)
  facts = st.hand_facts()
  told_300 = mp.Practice(Mind('def a():\n    wait(1)\n'), "a-mind", facts, ep.JOB.format(limit=300))
  with pytest.raises(ValueError, match="another time limit"):
    ep.practice_on(0, told_300, 1, picture=False, budget_s=30.0, build=lambda t: stub_world(t))


def test_the_verbs_speeds_and_slew_are_the_reachs_own():
  """The procedure's verbs state the reach's speeds and its joints' rate,
  copied where the loop's side may not import the body's routines: a
  number moved on one side is moved on both."""
  import inspect
  from pluggybot.body import Body
  from pluggybot.humanoid import reach as rc
  assert st.HAND_V[1] == rc.HOLD_SPEED and st.HAND_V[2] == rc.HAND_SPEED
  assert axes.HUMANOID_SLEW == rc.JOINT_RATE
  for name in ("move_hand_routine", "pull_routine"):
    assert inspect.signature(getattr(Body, name)).parameters["speed"].default == rc.HOLD_SPEED


def _out_hand(r, h, rot):
  """`r`'s left hand out at `h` (stance frame), carried toward 5 cm up, its
  model posed at the stand."""
  from pluggybot.humanoid.arms import HandGoal
  q = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  r.self_model.pose(q, np.array([0.0, 0.0, -1.0]))
  r.cmd["left"] = HandGoal(h.copy(), rot.copy(), 1.0)
  r.goal["left"] = HandGoal(h + [0.0, 0.0, 0.05], rot.copy(), 1.0)
  r.phase["left"] = "carry"
  r.pulls["left"] = {"start": h.copy(), "t": 0.0, "ways": [], "fixed": True, "limit": None,
                     "peak": 0.0}


def test_a_carried_hand_holds_still_while_its_body_takes_a_new_posture():
  """Carried on while the trunk moved, a lid was jerked down at 1.7-2.3
  rad/s and up to 81 deg: the command waits for the posture."""
  r = _bare_reach()
  h, rot = np.array([0.30, 0.20, 0.95]), np.eye(3)
  _out_hand(r, h, rot)
  r.pulls["left"]["postured"] = 0.0
  r._posture_held = lambda: False
  for _ in range(20):
    r._held("left", 0.01, h, rot)
  assert np.allclose(r.cmd["left"].pos, h)
  r._posture_held = lambda: True
  for _ in range(20):
    r._held("left", 0.01, h, rot)
  assert r.cmd["left"].pos[2] > h[2] + 0.005


def test_a_solve_that_diverged_is_never_commanded():
  """A miss of 10-15 cm commanded swung an arm round a chest's knob and out
  of it (`reach.WILD_M`): the arm keeps its last command."""
  from pluggybot.humanoid import reach as rc
  r = _bare_reach()
  h, rot = np.array([0.30, 0.20, 0.95]), np.eye(3)
  _out_hand(r, h, rot)
  r.cmd["left"].pos = np.array([1.5, 0.2, 0.95])        # out of any reach
  r.goal["left"].pos = r.cmd["left"].pos.copy()
  before = r.q_cmd["left"].copy()
  r._held("left", 0.01, h, rot)
  assert np.allclose(r.q_cmd["left"], before)
  assert rc.WILD_M < 1.0


def _walking_out(phase="move"):
  """A reach's left arm walking out to its pre-grasp in joint space, its
  command ahead of where its drivers read it (`sensed`), the hand out to the
  robot's left front by its senses, the loop's reads stubbed: the force its
  arm reads is the test's (`feel`), and what the arms are commanded is
  recorded."""
  from pluggybot.humanoid import reach as rc
  from pluggybot.humanoid.arms import HandGoal
  r = _standing_reach()
  r.posture_now = lambda: np.array([-0.16, 0.0, 0.5])
  r.goal["left"] = HandGoal(np.array([0.45, 0.2, 0.85]), np.eye(3), 0.5)
  r.q_to["left"] = r.rest["left"] + 0.6
  r.q_cmd["left"] = r.rest["left"] + 0.25
  r.phase["left"] = phase
  r.sensed = np.zeros(len(hm.JOINT_NAMES))
  r.sensed[r.self_model.arm["left"]] = r.rest["left"] + 0.2      # behind its command
  r.sensed[r.self_model.arm["right"]] = r.rest["right"]
  r._pose, r._trim, r._feel = (lambda arms=None: None), (lambda dt: None), (lambda: None)
  r.sent = []
  r.arms = {s: NS(command=lambda q, feed, k, s=s: r.sent.append((s, np.array(q), k)))
            for s in hm.SIDES}
  # where its senses put the hand: 0.4 m ahead, 0.3 m to the left -- the
  # level line to the stance's middle is (-0.8, -0.6)
  r.self_model.grip_pose = lambda side: (np.array([0.4, 0.3 if side == "left" else -0.3, 0.9]),
                                         np.eye(3))

  def feel(push, sensed=None):
    r.force = {s: np.zeros(3) for s in hm.SIDES}
    r.sensed_force = {s: np.zeros(3) for s in hm.SIDES}
    r.force["left"] = np.asarray(push, dtype=float)
    r.sensed_force["left"] = np.asarray(push if sensed is None else sensed, dtype=float)
  r.feel = feel
  return r, rc


def test_a_hand_on_its_way_out_stops_where_its_arm_is_once_its_reading_tips_the_body():
  """⚠ A jaw caught on a chest's bracket on its way out was driven on at
  full stiffness, the world pulling the hand 50-80 N toward the chest until
  the robot went over its toes (#708): an arm walking out to its pre-grasp,
  the body in the posture it was asked, stops the tick its own reading
  (`force`, as every loop of the body's reads it) would tip the body toward
  the hand past `OUT_TIP_NM` -- its pull toward the body at the hand's
  height, less its press down at the hand's reach -- `blocked`, out where
  its arm then puts the hand, held where its
  drivers read its joints: held at the command it drove on to, it pulled on
  and the robot fell all the same. ⚠ Never on a push or a press: our door's
  way out drags a jaw back over the door's top pressing down on it, which
  tips the body back, and passes."""
  r, rc = _walking_out()
  r.posture = r.posture_now()                     # in the posture it was asked
  # ...measured on the arm's own reading in `move` (#708's flights, the
  # hands checks): read there off the whole body, it must be measured again
  assert "move" not in rc.FELT_PHASES
  read = r.sensed[r.self_model.arm["left"]].copy()
  ahead = r.q_cmd["left"].copy()
  toward = np.array([-0.8, -0.6, 0.0])           # level, from the hand (0.4, 0.3) to the middle
  height, reach_m = 0.9, 0.5                     # where its senses put the hand
  pull = rc.OUT_TIP_NM / height                  # a pull that tips the body by the line
  down = np.array([0.0, 0.0, -1.0])
  # a press down, however hard; a push away from the body; a pull under the
  # line; a hard pull that a press down holds back -- whatever the
  # motion-taken reading says -- it walks on
  for push in (10.0 * pull * down, -3.0 * pull * toward, 0.95 * pull * toward,
               3.0 * pull * toward + 3.0 * pull * height / reach_m * 1.01 * down):
    r.feel(push, sensed=10.0 * pull * toward)
    r._update(0.01)
    assert r.phase["left"] == "move", push
  assert np.abs(r.q_cmd["left"] - ahead).max() > 0.0, "its command walked on toward q_to"
  # past the line: stopped that tick, held where its drivers read its arm
  r.feel(1.05 * pull * toward)
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.done("left") and r.out("left")
  assert np.allclose(r.q_cmd["left"], read) and np.allclose(r.q_to["left"], read)
  left = [(q, k) for s, q, k in r.sent if s == "left"]
  assert np.allclose(left[-1][0], read) and left[-1][1] == 0.5, "commanded there, at its reach's stiffness"
  assert r.postures[-1] == (-0.16, 0.0, 0.5), "the body held in the posture it has got to"


def test_a_transient_past_the_line_while_the_body_takes_its_posture_walks_on():
  """⚠ A TRANSIENT IS NO CATCH (#708's gate, the loop of 11-16/17): as the
  standing policy stopped a deep bow within 0.01 s (the cube check's
  set-out 38, its waist 0.05 rad short of its posture), the arm's drivers
  caught the arm up and read 44 N at a hand that touched nothing, past the
  line for two of the arm's ticks -- and the way out stopped in free air.
  While the body still takes the posture it was asked (`POSTURE_TOL`), a
  way out past the line for less than `OUT_TIP_S` running walks on, its
  count begun again once the reading falls back under; held past it that
  long, it stops. ⚠ In its posture, the first tick past the line stops it:
  held there 0.02 s longer at the chest's draws 321-336, 3 of 16 fell where
  1 did."""
  r, rc = _walking_out()
  toward = np.array([-0.8, -0.6, 0.0])
  past = 1.05 * rc.OUT_TIP_NM / 0.9 * toward     # past the line at the hand's height, 0.9 m
  ticks = round(rc.OUT_TIP_S / 0.01)
  assert ticks >= 3, "a hold longer than the cube's two ticks"
  taking = r.posture_now() + np.array([0.0, 0.0, 0.05])   # the waist 0.05 rad short of it
  assert (np.abs(r.posture_now() - taking) > rc.POSTURE_TOL).any()
  r.posture = taking
  for _ in range(2):
    # past the line one tick short of the hold, then back under: a transient
    for _ in range(ticks - 1):
      r.feel(past)
      r._update(0.01)
      assert r.phase["left"] == "move"
    r.feel(0.5 * past)
    r._update(0.01)
    assert r.phase["left"] == "move"
  # in its posture now: the first tick past the line stops it
  r.posture = r.posture_now()
  r.feel(past)
  r._update(0.01)
  assert r.phase["left"] == "blocked"
  # ...and still taking it, held past the line the whole hold
  r, rc = _walking_out()
  r.posture = taking
  for k in range(ticks):
    assert r.phase["left"] == "move", k
    r.feel(past)
    r._update(0.01)
  assert r.phase["left"] == "blocked"


def _coming_in(miss, push):
  """`_walking_out`'s left hand on its LINE IN instead (`approach`), 10 cm
  short of its goal, its own solve missing its command by `miss`, m, and
  its arm reading `push` N, as every loop of the body's reads it (`force`)."""
  from pluggybot.humanoid.arms import HandGoal
  r, rc = _walking_out("approach")
  r.cmd["left"] = HandGoal(np.array([0.35, 0.30, 0.90]), np.eye(3), 0.5)
  r.goal["left"] = HandGoal(np.array([0.45, 0.30, 0.90]), np.eye(3), 0.5)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (r.q_cmd[side].copy(), miss, 0.0)
  r.feel(np.array([-push, 0.0, 0.0]))
  return r, rc


@pytest.mark.parametrize("miss, push, said", [
  (0.002, 52.0, {"by": "pushed", "n": 52.0}),     # a pad pressing on the cube's board
  (0.05, 10.0, {"by": "reach"}),                  # out of reach from how it truly stands
  (0.05, 52.0, {"by": "pushed", "n": 52.0})])     # both: its push said
def test_a_hand_stopped_on_its_way_keeps_the_rule_that_stopped_it(miss, push, said):
  """#743: one sentence said all three of `Reach`'s stops on a hand's way --
  "out of reach from how you truly stand, or pushing on something" -- and
  Luca took a push on the cube's board for a stance too close. The stop
  keeps the rule that made it (`stopped`, which `Body.hand_stopped` says): on
  its way in, held `BLOCKED_S` past the force line (`BLOCKED_N`) -- the force
  read, its push said where its own solve missed too -- or past its solve's
  miss (`BLOCKED_M`) alone; on its way out, caught (`_struck`, #708). A stop
  condition's stop is none of them, and a new reach forgets the last."""
  r, rc = _coming_in(miss, push)
  ticks = round(rc.BLOCKED_S / 0.01)
  for _ in range(ticks - 1):
    r._update(0.01)
    assert r.phase["left"] == "approach" and r.stopped["left"] is None
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == said
  # ...its way home told of a push, never of a place out of reach (`touched`)
  assert r.touched["left"] is (said["by"] == "pushed")
  # ...caught on its way out (#708)
  r, rc = _walking_out()
  r.posture = r.posture_now()
  r.feel(1.05 * rc.OUT_TIP_NM / 0.9 * np.array([-0.8, -0.6, 0.0]))
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "caught"} and r.touched["left"]
  # ...a stop condition's, none (#554: its body says "until")
  for phase in ("approach", "move"):
    r, rc = _coming_in(miss, push) if phase == "approach" else _walking_out()
    assert r.halt("left", "until") and r.phase["left"] == "blocked"
    assert r.stopped["left"] is None and not r.touched["left"]
  # ...and a new reach forgets the last, whatever it does
  from pluggybot.humanoid.arms import HandGoal
  r.stopped["left"] = said
  r._planned = lambda side, goal, approach, postures, flip, **kw: (None, goal, None, None)
  assert not r.reach("left", HandGoal(np.array([0.45, 0.30, 0.90]), None, 1.0))
  assert r.stopped["left"] is None


def _arrived(off, push, verb=True):
  """`_coming_in`'s hand with its command at its place, its own reading of
  it `off` m short of there, its arm reading `push` N; a procedure's reach,
  or the loop's own."""
  r, rc = _coming_in(0.0, push)
  r.cmd["left"].pos = r.goal["left"].pos.copy()
  r.far_for["left"] = 0.0 if verb else None
  at = lambda d: setattr(r.self_model, "grip_pose", lambda side: (  # noqa: E731
    np.array([0.45 - (d if side == "left" else 0.0), 0.30 if side == "left" else -0.3, 0.9]),
    np.eye(3)))
  at(off)
  return r, rc, at


def test_a_reach_whose_hand_ended_far_from_its_place_pressing_on_something_is_stopped():
  """A reach read ok once its COMMAND got there: jaws come down on a
  cabinet's top read ok 9 cm from the place, at 35 N for 0.03 s and 26 N
  after, under the push's rule (`BLOCKED_N` for `BLOCKED_S`). A procedure's
  reach whose hand reads over `FAR_M` off is given `FAR_S`, then stopped as
  by a push where it still is and reads a load."""
  r, rc, _ = _arrived(0.09, 26.0)
  ticks = round(rc.FAR_S / 0.01)
  for _ in range(ticks - 1):
    r._update(0.01)
    assert r.phase["left"] == "approach" and r.stopped["left"] is None
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "pushed", "n": 26.0}
  assert r.push_stopped["left"], "...and its way out is a push's (#821)"
  assert np.allclose(r.cmd["left"].pos, [0.36, 0.30, 0.90]), "eased: held where it is (#750)"


@pytest.mark.parametrize("off, push, verb", [
  (0.056, 26.0, True),        # as far as a hand was seen that still came in
  (0.09, 26.0, False)])       # the loop's own reach, a charge's: as it was
def test_a_reach_not_far_or_the_loops_own_holds_as_its_command_arrives(off, push, verb):
  r, _, _ = _arrived(off, push, verb)
  r._update(0.01)
  assert r.phase["left"] == "hold" and r.stopped["left"] is None


def test_a_far_hand_holds_once_it_comes_in_or_where_it_presses_on_nothing():
  """...in its time (one still far is judged at its end alone: a push past
  `BLOCKED_N` meanwhile stops nothing, nor its solve's miss)."""
  r, rc, at = _arrived(0.09, 52.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (r.q_cmd[side].copy(), 0.05, 0.0)
  for _ in range(20):
    r._update(0.01)
    assert r.phase["left"] == "approach"
  at(0.05)
  r._update(0.01)
  assert r.phase["left"] == "hold" and r.stopped["left"] is None
  r, rc, _ = _arrived(0.09, 11.0)           # the most a hand touching nothing read
  for _ in range(round(rc.FAR_S / 0.01)):
    assert r.phase["left"] == "approach"
    r._update(0.01)
  assert r.phase["left"] == "hold" and r.stopped["left"] is None


@pytest.mark.parametrize("last, before, phase", [
  (11.0, 26.0, "blocked"),    # a dip on its last tick is no hand come free
  (26.0, 11.0, "hold")])      # ...nor a spike there a push
def test_a_far_hands_load_is_judged_over_its_wait_never_on_one_tick(last, before, phase):
  r, rc, _ = _arrived(0.09, before)
  r._far_run["left"] = (40, 0, 40, 60.0) if phase == "hold" else (0, 0, 40, 0.0)   # an earlier wait's
  for _ in range(round(rc.FAR_S / 0.01) - 1):
    r._update(0.01)
  r.force["left"] = r.force["left"] * last / before
  r._feel = lambda: None
  r._update(0.01)
  assert r.phase["left"] == phase
  if phase == "blocked":
    assert r.stopped["left"] == {"by": "pushed", "n": 26.0}, "the hardest it read, as a push's stop says"


@pytest.mark.parametrize("misses, push, said", [
  (15, 11.0, {"by": "reach"}),                    # half of its wait
  (14, 11.0, None),                               # under half: it holds, as before
  (30, 26.0, {"by": "pushed", "n": 26.0})])       # both: its push said
def test_a_far_hand_whose_solve_misses_its_place_is_out_of_reach(misses, push, said):
  """#837's lane D, a review: the wait held the out-of-reach stop off, and a
  far hand touching nothing whose arm could not reach the place read ok."""
  r, rc, _ = _arrived(0.09, push)
  for i in range(round(rc.FAR_S / 0.01)):
    miss = 0.05 if i < misses else 0.002
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (r.q_cmd[side].copy(), miss, 0.0)
    assert r.phase["left"] == "approach", i
    r._update(0.01)
  assert r.phase["left"] == ("hold" if said is None else "blocked") and r.stopped["left"] == said


@pytest.mark.parametrize("miss, push, said", [
  (0.05, 10.0, {"by": "reach"}), (0.002, 52.0, {"by": "pushed", "n": 52.0})])
def test_a_stop_due_as_a_far_hands_command_arrives_is_made(miss, push, said):
  """...its last tick on the way, not the first of its wait."""
  r, rc, _ = _arrived(0.09, push)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (r.q_cmd[side].copy(), miss, 0.0)
  n = round(rc.BLOCKED_S / 0.01) - 1
  r._off["left"], r._pushes["left"] = n * 0.01, (n if push > rc.BLOCKED_N else 0, n, push)
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == said


def test_a_far_hands_load_read_with_the_bodys_balance_open_is_none():
  r, rc, _ = _arrived(0.09, 26.0)
  r.closed["left"] = False
  for _ in range(round(rc.FAR_S / 0.01)):
    r._update(0.01)
  assert r.phase["left"] == "hold" and r.stopped["left"] is None


def test_a_procedures_reach_alone_is_judged_far_and_a_restart_carries_it():
  from pluggybot.humanoid.arms import HandGoal
  r = _standing_reach()
  q = r.rest["left"].copy()
  r._planned = lambda side, goal, approach, postures, flip, **kw: (((0.0, 0.0, 0.0), q, q, True),
                                                                    goal, None, None)
  r.way_out, r._returns = (lambda *a, **kw: [q]), (lambda *a, **kw: True)
  for verb, armed in ((True, 0.0), (False, None)):
    r.far_for["left"] = 0.2                 # what the last reach left
    assert r.reach("left", HandGoal(np.array([0.45, 0.30, 0.90]), None, 1.0), verb=verb)
    assert r.far_for["left"] == armed
  assert {"far_for", "_far_run"} <= set(r.KEPT)


def test_a_stop_on_its_way_in_says_the_cause_that_held_through_its_run():
  """#743's review: a stop's cause is judged on the run of ticks behind it
  (`_pushes`), never its last tick alone: a hand that pushed at 45-50 N for
  most of the run, its solve missing too, and read 28 N on its last tick is
  told it pushed, at the hardest it read; one out of reach the whole run
  that read a lone spike past the force line on its last is told out of
  reach; and a run a clean tick broke counts afresh."""
  r, rc = _coming_in(0.05, 0.0)
  ticks = round(rc.BLOCKED_S / 0.01)

  def fly(steps):
    for miss, f in steps:
      r.self_model.solve = lambda side, pos, rot=None, iters=None, m=miss: (r.q_cmd[side].copy(), m, 0.0)
      r.feel(np.array([-f, 0.0, 0.0]))
      r._update(0.01)
  fly([(0.05, 45.0 + 2.5 * (k % 3)) for k in range(ticks - 1)] + [(0.05, 28.0)])
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "pushed", "n": 50.0}
  r, rc = _coming_in(0.05, 0.0)
  fly([(0.05, 10.0)] * (ticks - 1) + [(0.05, 41.0)])
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "reach"}
  # ...14 pushed ticks, a clean one, then 7 pushed and 8 out of reach: the
  # stop's own run pushed 7 of its 15 (counted on from the first, 21 of 29)
  r, rc = _coming_in(0.0, 0.0)
  fly([(0.0, 45.0)] * (ticks - 1) + [(0.0, 5.0)])
  assert r.phase["left"] == "approach"
  fly([(0.05, 45.0)] * 7 + [(0.05, 10.0)] * 8)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "reach"}


def test_the_humanoids_hand_stopped_is_its_reachs_own_rule_where_it_stopped_short():
  """#743, through `Body`: `hand_stopped` is the rule `Reach` kept, and only
  where the reach routine ended "stopped short" -- one that holds says none,
  whatever an earlier stop left."""
  import mujoco
  from pluggybot.body import body_for
  from test_humanoid_body import _Sent
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  for end, why, said in (("blocked", "stopped short", {"by": "pushed", "n": 41.0}),
                         ("hold", "", None)):
    reach = _Sent(end)
    reach.stopped = {"left": {"by": "pushed", "n": 41.0}, "right": None}
    body.mission.reach = reach
    assert body.run(body.reach_routine("left", (0.4, 0.2, 0.9))) is (end == "hold")
    assert body.hand_why("left") == why and body.hand_stopped("left") == said


@functools.lru_cache(maxsize=1)
def _model_of_itself():
  """One model of the robot, posed afresh for each grip read off it."""
  from pluggybot.humanoid.arms import SelfModel
  return SelfModel()


def _grip_at(r, side, q):
  """Where the arm at joints `q` puts `side`'s grip, (pos, rot), stance frame:
  a model of the robot posed as `r`'s stands."""
  sm = _model_of_itself()
  sm.q = r.self_model.q.copy()
  sm.d.qpos[:] = r.self_model.d.qpos
  mujoco.mj_kinematics(sm.m, sm.d)
  sm._set_arm(side, q)
  pos, rot = sm.grip_pose(side)
  return pos.copy(), rot.copy()


def _twisted(rot, rad):
  """`rot` turned `rad` about its own z axis, its fingers' line: a wrist a
  press rolled."""
  c, s_ = math.cos(rad), math.sin(rad)
  return np.asarray(rot, dtype=float) @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def _pressed_stop(push=52.0, goal_turn=True, solve="own"):
  """`_coming_in`'s left hand stopped on its way in -- by a push of `push` N --
  its drivers reading the arm held back off the command it drove on to, its
  senses putting the grip where that arm does, the press having rolled the
  hand 0.15 rad off the turn its command had (its pre-grasp's, as every
  reach's command has on its way in); its goal at that turn (`goal_turn`) or
  at none, a reach asked none. The stop's tick runs on the robot's own model
  of itself ("own") or on `_coming_in`'s ("stub"). Returns (r, rc, the read
  arm, where the hand is, the turn its senses read, the command's turn, the
  goal before the stop)."""
  r, rc = _coming_in(0.05, push)
  read = r.q_cmd["left"] - np.array([0.05, -0.04, 0.03, 0.06, 0.0, 0.02])
  r.sensed[r.self_model.arm["left"]] = read
  at, sagged = _grip_at(r, "left", read)
  turn = _twisted(sagged, 0.15)
  r.cmd["left"].rot = turn.copy()
  r.goal["left"].rot = turn.copy() if goal_turn else None
  r.self_model.grip_pose = lambda side: ((at.copy(), sagged.copy()) if side == "left"
                                         else (np.array([0.4, -0.3, 0.9]), np.eye(3)))
  asked = r.goal["left"]
  for _ in range(round(rc.BLOCKED_S / 0.01) - 1):
    r._update(0.01)
  del r.self_model.grip_pose
  r.self_model._set_arm("left", read)
  if solve == "own":
    del r.self_model.solve
  r._update(0.01)
  return r, rc, read, at, sagged, turn, asked


@pytest.mark.parametrize("push, goal_turn", [(True, True), (True, False), (False, True)])
def test_a_hand_stopped_on_a_push_is_held_where_it_is_at_the_turn_it_was_asked(push, goal_turn):
  """#750 (the lid check's set-out 14 with its fourth try moving nothing): a
  reach stopped on its way in by a push was held at the command it drove on
  to, 6.6 cm across its fingers from its goal, a jaw on a chest's bracket and
  the arm's spring pressing it down; the withdraw's line out from that command
  dragged the jaw back over the bracket at 30-57 N, the robot rolled 5 deg off
  its hand and its soles turned 4 deg, and as the jaw slipped off it went over
  (the base's drawer at set-out 12: pressed on the drawer's top, the next
  reach's way out dragged it). Stopped on a push, it is held where it IS: its
  command the place its senses put the grip at, at the turn the command had,
  never the one the press rolled it to (a carry after keeps the command's
  turn: `carry`, #493), its arm solved there from where its drivers read it,
  pressing on nothing; its goal that place at the reach's own turn -- none
  where it was asked none -- so a withdraw comes out along the way it went in:
  back along the asked fingers, or straight back toward the body (review 2).
  A stop that was no push -- out of reach -- holds its command as before."""
  r, rc, read, at, sagged, turn, asked = _pressed_stop(52.0 if push else 10.0, goal_turn,
                                                       solve="own" if push else "stub")
  assert r.phase["left"] == "blocked"
  assert r.stopped["left"]["by"] == ("pushed" if push else "reach"), "the premise"
  if not push:
    assert r.goal["left"] is asked, "an out-of-reach stop eased"
    return
  assert np.allclose(r.cmd["left"].pos, at) and np.allclose(r.goal["left"].pos, at), \
    "held at the command it drove on to, pressing on what it met"
  assert np.allclose(r.cmd["left"].rot, turn), \
    "held at the turn the press rolled it to, which a carry after would keep"
  if goal_turn:
    assert np.allclose(r.goal["left"].rot, turn)
  else:
    assert r.goal["left"].rot is None, "a turn written into a reach asked none"
  assert r.cmd["left"].stiffness == asked.stiffness
  grip, held_turn = _grip_at(r, "left", r.q_cmd["left"])
  assert np.linalg.norm(grip - at) < 0.005, "its arm not commanded where the hand is"
  assert _angle_of(held_turn.T @ turn) < 0.02, "its arm not at its command's turn"
  assert np.allclose(r.q_to["left"], r.q_cmd["left"]) and r.miss["left"] < 0.005
  left = [(q, k) for s, q, k in r.sent if s == "left"]
  assert np.allclose(left[-1][0], r.q_cmd["left"]) and left[-1][1] == asked.stiffness, \
    "commanded there the tick it stopped, at its reach's stiffness"
  held = r.q_cmd["left"].copy()
  for _ in range(5):
    r._update(0.01)
  assert r.phase["left"] == "blocked" and np.allclose(r.q_cmd["left"], held), "it moved on its own"
  # ...a withdraw comes out along the way it went in -- and the way home
  # judged against another robot before it moves (#678, `home_clear`) begins
  # where that line out ends
  judged_from = r._home_from("left")
  r.retreat("left")
  assert r.phase["left"] == "retreat"
  back = turn[:, 2] if goal_turn else np.array([-1.0, 0.0, 0.0])
  assert np.allclose(r.goal["left"].pos, at + rc.APPROACH_M * back)
  end, _ = _grip_at(r, "left", judged_from)
  assert np.linalg.norm(end - r.goal["left"].pos) <= rc.REPLAN_M, \
    "its way home judged from where its line out would not end"


@pytest.mark.parametrize("miss", ["place", "turn"])
def test_a_hand_stopped_on_a_push_out_of_reach_of_its_turn_eases_nothing(miss):
  """#750 (the walked-in grid's left hand 0.30 m off the counter, turned 10
  deg, its goal 0.20 m to its right, the waist turned 45 deg): where the
  solve from the arm as its drivers read it to where the hand is, at its
  command's turn, misses past `REPLAN_M` or `REPLAN_ROT`, the stop eases
  nothing -- it holds the command it drove on to, solved from the model of
  itself as it stood, as before #750, its goal untouched. Held as read
  there, a jaw pushed onto the cube's board stayed on it where the base's
  slid off, the withdraw's way home dragged it over the counter's top at
  27-79 N, and the robot went over backward."""
  from pluggybot.humanoid import reach as rc
  r, _ = _coming_in(0.05, 52.0)
  arm = r.self_model.arm["left"]
  read = r.q_cmd["left"] - np.array([0.05, -0.04, 0.03, 0.06, 0.0, 0.02])
  r.sensed[arm] = read
  at = np.array([0.38, 0.29, 0.88])
  r.self_model.grip_pose = lambda side: ((at.copy(), np.eye(3)) if side == "left"
                                         else (np.array([0.4, -0.3, 0.9]), np.eye(3)))
  asked = r.goal["left"]
  for _ in range(round(rc.BLOCKED_S / 0.01) - 1):
    r._update(0.01)
  # ...the model of itself as the loop's own solve leaves it, apart from the
  # arm as read
  stood = r.q_cmd["left"].copy()
  r.self_model._set_arm("left", stood)
  held = r.cmd["left"].pos.copy(), np.array(r.cmd["left"].rot, dtype=float)
  aimed = r.q_to["left"].copy()
  off = (1.2 * rc.REPLAN_M, 0.0) if miss == "place" else (0.0, 1.2 * rc.REPLAN_ROT)
  drove = np.linspace(0.1, 0.6, len(hm.ARM))
  calls = []

  def solve(side, pos, rot=None, turn=None, plain=False):
    calls.append((np.array(pos, dtype=float), r.self_model.q[arm].copy()))
    if len(calls) == 2:
      return np.zeros(len(hm.ARM)), off[0], off[1], None
    return drove.copy(), 0.001, 0.0, None
  r.self_model.follow = solve
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"]["by"] == "pushed", "the premise"
  assert np.allclose(calls[1][0], at), "the premise: the ease aims where the hand is"
  assert len(calls) == 3, "a solve that missed eased the stop"
  assert np.allclose(calls[2][0], held[0]) and np.allclose(calls[2][1], stood), \
    "not solved at the command it drove on to from the model as it stood"
  assert np.allclose(r.q_cmd["left"], drove) and r.miss["left"] == 0.001
  assert np.allclose(r.cmd["left"].pos, held[0]) and np.allclose(r.cmd["left"].rot, held[1])
  assert r.goal["left"] is asked, "a stop it did not ease moved its goal"
  assert np.allclose(r.q_to["left"], aimed), "a stop it did not ease moved where its arm was going"


def _angle_of(rot) -> float:
  """How far the rotation `rot` turns, rad."""
  return math.acos(max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) / 2.0)))


def _walking_home(phase="home"):
  """`_walking_out`'s left arm on its way HOME instead, in joint space, its
  command ahead of where its drivers read it, the hand out to the robot's
  left front by its senses (0.4, 0.3, 0.9) -- or its rest commanded and not
  yet read there (`phase` "rest", `homing`)."""
  r, rc = _walking_out(phase)
  r.q_to["left"] = r.rest["left"].copy()
  # ...its command far enough off its rest that no hold a test waits on
  # (`HOME_TIP_S`, three times over) walks it home
  r.q_cmd["left"] = r.rest["left"] + max(1.0, 3.5 * rc.HOME_TIP_S * rc.JOINT_RATE)
  r.homing["left"] = phase in ("home", "rest")
  if phase == "rest":
    r.q_cmd["left"] = r.rest["left"].copy()
  else:
    # ...its drivers just behind its command (further from the rest), as an
    # arm that follows: no stall (`STALL_RAD`) inside any test's wait here
    # (`_stalling_home`'s)
    r.sensed[r.self_model.arm["left"]] = r.q_cmd["left"] + 0.1
    assert 3 * rc.HOME_TIP_S < (rc.STALL_RAD - 0.1) / rc.JOINT_RATE + rc.STALL_S, "the premise"
  return r, rc


#: A push away from the body at the hand (0.4, 0.3, 0.9) -- level, from the
#: stance's middle out through it -- and a press straight down there.
AWAY, DOWN = np.array([0.8, 0.6, 0.0]), np.array([0.0, 0.0, -1.0])


@pytest.mark.parametrize("phase", ["home", "rest"])
def test_a_way_home_whose_reading_tips_the_body_away_from_the_hand_is_held_where_its_arm_is(
    phase, monkeypatch):
  """#693's live family (the 11-18 wake's 171 flights at their live draws,
  T1's, flown on 0fb85dc2: 12 fell in a step's hand-over): after a pull
  toward the body no part of the arm is ahead of the front, its way home is
  judged straight, and the open jaws swung forward and down through the knob
  or lever just pulled and onto the counter's top, the root went 0.15-0.26 m
  back and the robot over backward -- in 10, 1.0-1.7 s after the arm's own
  reading had held past 15 N m away from its hand. On its way to its rest
  -- in joint space, or its rest commanded and not yet read there -- an arm
  whose reading tips the body away from its hand past `HOME_TIP_NM`, for
  `HOME_TIP_S` running, is held where its drivers read it, as a way home
  held at its rest is (`HELD_S`): pressing on nothing, then raised and sent
  home again, its lifts spent left there."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home(phase=phase)
  read = r.sensed[r.self_model.arm["left"]].copy()
  past = 1.05 * rc.HOME_TIP_NM / 0.9 * AWAY       # past the line at the hand's height, 0.9 m
  ticks = round(rc.HOME_TIP_S / 0.01)
  assert ticks >= 3, "a hold longer than a transient's two ticks (#708)"
  for k in range(ticks - 1):
    r.feel(past)
    r._update(0.01)
    assert not r.held("left"), k
  r.feel(past)
  r._update(0.01)
  assert r.held("left") and not r.homing["left"] and r.home_over("left")
  assert np.allclose(r.q_cmd["left"], read) and np.allclose(r.q_to["left"], read), \
    "still pressed on toward its rest"
  left = [q for s, q, k in r.sent if s == "left"]
  assert np.allclose(left[-1], read), "commanded on past where its drivers read it"
  for _ in range(20):
    r.feel(past)
    r._update(0.01)
  assert r.held("left") and np.allclose(r.q_cmd["left"], read), "it moved on its own"


def test_a_withdraws_way_home_is_held_for_its_reading_as_a_walks_hand_overs_is(monkeypatch):
  """#818: on a `withdraw`'s way home the empty hand's jaw came down on a
  counter's edge, its arm walked on, and the robot went over backward (twelve
  falls: ten after a checkout's far set-down, two in the robots' own
  procedures; held at the line from outside, the same flights stood). Whoever
  sends an arm home, its way home is held for what it reads."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home()
  r.phase["left"] = "joints"
  r.retreat("left")                                 # as `release_routine` sends it
  for k in range(round(rc.HOME_TIP_S / 0.01)):
    assert r.phase["left"] == "home", k
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.held("left")


#: Where a hand on its way home is by the robot's side: none of it ahead.
SIDE = np.array([0.0, 0.35, 0.7])


def _at_its_side():
  """`_walking_home`'s arm, its hand by the robot's left side (`SIDE`)."""
  r, rc = _walking_home()
  r.self_model.grip_pose = lambda side: (SIDE * [1.0, 1.0 if side == "left" else -1.0, 1.0],
                                         np.eye(3))
  return r, rc


def test_a_way_home_whose_reading_tips_the_body_back_over_its_heels_is_held_too(monkeypatch):
  """#818: a hand by the robot's side pushed a counter AHEAD as it went home,
  30-37 N at 0.7 m, and the body went over backward with the reading along the
  hand's own bearing (`_tipping`) at -4 to -16 N m, as of a pull toward it:
  what the arm reads is taken about the heels too, and the greater of the two
  holds it -- one count for both, as a push that turns from the one to the
  other is one push."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  ticks = round(rc.HOME_TIP_S / 0.01)
  ahead = np.array([1.05 * rc.HOME_TIP_NM / SIDE[2], -9.0, -8.0])
  aside = np.array([0.0, 1.05 * rc.HOME_TIP_NM / SIDE[2], 0.0])
  for pushes in ([ahead] * ticks, [aside] * (ticks // 2) + [ahead] * (ticks - ticks // 2)):
    r, _ = _at_its_side()
    for k, push in enumerate(pushes):
      assert r.phase["left"] == "home", k
      r.feel(push)
      r._update(0.01)
    assert r._tipping("left") > 0.0, "the premise: toward the hand, along its bearing"
    assert r.held("left")


def test_a_jaw_dragged_off_a_door_never_holds_its_way_home(monkeypatch):
  """...and what tips the body FORWARD never does, however hard: a jaw dragged
  off a door's edge on its way home pulls the robot ahead 14-34 N m, on ways
  home that pass (13 of 22 recorded, #818)."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  line = rc.HOME_TIP_NM / SIDE[2]
  for push in (-10.0 * line * np.array([1.0, 0.0, 0.0]), -10.0 * line * np.array([0.0, 1.0, 0.0]),
               -10.0 * line * DOWN):
    r, _ = _at_its_side()
    for _ in range(3 * round(rc.HOME_TIP_S / 0.01)):
      r.feel(push)
      r._update(0.01)
    assert r.phase["left"] == "home", push


def test_a_hand_backing_out_is_never_held_for_its_reading():
  """...nor does anything a hand reads on its line OUT of what it held
  (`retreat`): a jaw drags off a door or a lid there past the line for up to
  0.4 s, and lets go (24 of the base's 1,024 checks, #818) -- but one backing
  out from a hand a reach stopped on a push (#821, `_dragged`)."""
  from pluggybot.humanoid import reach as rc
  r, _ = _walking_home()
  r.feel(3.0 * rc.HOME_TIP_NM / 0.9 * AWAY)
  r._update(0.01)                                    # ...its grip sensed, one tick counted
  for phase in ("home", "retreat"):
    r.phase["left"] = phase
    told = [r._shoved("left", 0.01) for _ in range(3 * round(rc.HOME_TIP_S / 0.01))]
    assert any(told) == (phase == "home"), phase
  assert r._shove["left"] == 0.0, "its count runs on into the way home"


def _stopped_on_a_push(cause="pushed"):
  """`_coming_in`'s left hand stopped on its line in (`blocked`): by its
  push (`BLOCKED_N`), eased where it is (#750) -- or, `cause` "reach", out of
  its reach (`BLOCKED_M`)."""
  r, rc = _coming_in(0.002, 52.0) if cause == "pushed" else _coming_in(0.05, 10.0)
  for _ in range(round(rc.BLOCKED_S / 0.01)):
    r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"]["by"] == cause, "the premise"
  return r, rc


def _accepting(r):
  """`r`'s next reach for its left hand planned, its ways out and home clear,
  whatever it is asked; and a goal to ask it."""
  from pluggybot.humanoid.arms import HandGoal
  q = r.q_cmd["left"] + 0.3
  r._planned = lambda side, goal, approach, postures, flip, **kw: (((0.0, 0.0, 0.0), q, q, True),
                                                                    goal, None, None)
  r.way_out = lambda side, q_pre, posture, **kw: [q_pre.copy()]
  r._returns = lambda side, q_pre, posture: True
  return HandGoal(np.array([0.45, 0.30, 0.90]), None, 1.0)


def test_a_hand_a_reach_stopped_on_a_push_is_marked_until_its_arm_is_sent():
  """#821: what a way out or a back-out from a hand a reach stopped on a push
  drags on is watched (`_dragged`) while that hand is held where the push
  stopped it: marked at the stop (`push_stopped`) -- refused reaches, which
  forget why the last one stopped (#743), leave it so -- and taken by the
  reach or the withdraw that sends it (`from_push`) as the call is made. A
  hand stopped out of its reach is never marked."""
  from pluggybot.humanoid.arms import HandGoal
  goal = HandGoal(np.array([0.45, 0.30, 0.90]), None, 1.0)
  r, rc = _stopped_on_a_push()
  assert r.push_stopped["left"] and not r.from_push["left"]
  # ...a refused reach forgets why the last one stopped, never that a push did
  r._planned = lambda side, goal, approach, postures, flip, **kw: (None, goal, None, None)
  assert not r.reach("left", goal) and r.stopped["left"] is None
  r._update(0.01)
  assert r.push_stopped["left"] and r.phase["left"] == "blocked"
  # ...the reach that sends it takes it
  goal = _accepting(r)
  r._drag["left"] = rc.HOME_TIP_S                    # ...a count an earlier move left
  assert r.reach("left", goal) and r.phase["left"] == "move" and r.from_push["left"]
  assert not r.push_stopped["left"]
  assert r._drag["left"] == 0.0, "its way out has its whole hold"
  r._update(0.01)
  assert not r.push_stopped["left"] and r.from_push["left"]
  # ...and the withdraw's back-out likewise
  r, rc = _stopped_on_a_push()
  r.retreat("left")
  assert r.phase["left"] == "retreat" and r.from_push["left"] and not r.push_stopped["left"]
  # ...never one stopped out of its reach
  r, rc = _stopped_on_a_push("reach")
  assert not r.push_stopped["left"]
  r.retreat("left")
  assert r.phase["left"] == "retreat" and not r.from_push["left"]


def test_a_hand_a_way_out_stopped_for_pressing_is_marked_as_a_push_marks_it():
  """#821's review: a way out stopped for dragging on what a push stopped its
  hand on (`_struck`, "pressed") leaves the hand pressing where it stopped,
  and unmarked, the withdraw's back-out from there went unwatched -- drawer
  50082's path. The stop marks it as a push does, and the withdraw takes the
  mark. A hand caught (#708) pulls toward the body and is never marked."""
  from pluggybot.humanoid import reach as rc
  r, _, follow = _out_from_a_push(lag=1.5 * rc.TIP_BACK_LAG_RAD)
  for _ in range(round(rc.HOME_TIP_S / 0.01)):
    follow()
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.stopped["left"] == {"by": "pressed"}, "the premise"
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.push_stopped["left"]
  r.retreat("left")
  assert r.phase["left"] == "retreat" and r.from_push["left"] and not r.push_stopped["left"]
  # ...never a hand caught on its way out
  r, _ = _walking_out()
  r.posture = r.posture_now()
  r.feel(1.05 * rc.OUT_TIP_NM / 0.9 * -AWAY)
  r._update(0.01)
  assert r.stopped["left"] == {"by": "caught"}, "the premise"
  assert not r.push_stopped["left"]
  r.retreat("left")
  assert not r.from_push["left"]


@pytest.mark.parametrize("then", ["withdraw", "reach", "stopped out of reach, then withdraw"])
def test_a_shut_that_eases_a_hand_a_push_stopped_leaves_it_marked(then):
  """#821's review: a shut eases a hand a push stopped that presses on along
  its fingers (`ease`): `hold`, held where its senses put it, its arm sent
  nowhere -- and the withdraw or the reach from there drags on what it
  pushed as from `blocked`. The mark stays through the ease, and through a
  stop there out of its reach (`BLOCKED_M`); the move after takes it."""
  r, rc = _stopped_on_a_push()
  r.feel(np.array([0.0, 0.0, -3.0 * rc.EASE_N]))   # ...pressing on along its fingers
  assert r.ease("left") and r.phase["left"] == "hold", "the premise"
  r._update(0.01)
  assert r.phase["left"] == "hold" and r.push_stopped["left"]
  if then.startswith("stopped"):
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (r.q_cmd[side].copy(), 0.05, 0.0)
    for _ in range(round(rc.BLOCKED_S / 0.01)):
      r._update(0.01)
    assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "reach"}, "the premise"
    assert r.push_stopped["left"]
  if then == "reach":
    assert r.reach("left", _accepting(r)) and r.phase["left"] == "move"
  else:
    r.retreat("left")
    assert r.phase["left"] == "retreat"
  assert r.from_push["left"] and not r.push_stopped["left"]


@pytest.mark.parametrize("stop", ["caught", "halt"])
def test_a_way_out_from_a_marked_hand_stopped_on_its_way_leaves_it_marked(stop):
  """#821's review 2: the reach that sends a hand a push stopped takes its
  mark as it is accepted, and a way out stopped on its way -- caught (#708),
  pressed, or by a stop condition (`halt`) -- gives it back as it began: a
  stop condition already true halted it where the push had left the hand,
  and unmarked, the withdraw after it backed out unwatched. A way out from a
  hand never marked, and a way in, leave it unmarked."""
  r, rc = _stopped_on_a_push()
  assert r.reach("left", _accepting(r)) and r.from_push["left"]
  assert not r.push_stopped["left"]
  if stop == "caught":
    r._struck("left")
  else:
    assert r.halt("left", "until")
  assert r.phase["left"] == "blocked" and r.push_stopped["left"]
  r._update(0.01)
  r.retreat("left")
  assert r.phase["left"] == "retreat" and r.from_push["left"]
  # ...never one from a hand stopped out of its reach
  r, rc = _stopped_on_a_push("reach")
  assert r.reach("left", _accepting(r)) and not r.from_push["left"]
  if stop == "caught":
    r._struck("left")
  else:
    assert r.halt("left", "until")
  assert r.phase["left"] == "blocked" and not r.push_stopped["left"]
  # ...nor a way in halted: its way out is over, and the hand where it went
  r, rc = _stopped_on_a_push()
  assert r.reach("left", _accepting(r)) and r.from_push["left"]
  r.phase["left"] = "approach"
  assert r.halt("left", "until") and r.phase["left"] == "blocked"
  assert not r.push_stopped["left"]


@pytest.mark.parametrize("over", ["way out", "back-out"])
def test_a_move_sent_over_one_from_a_marked_hand_begins_from_it_too(over):
  """#821's review 3: a reach sent while the way out or the back-out from a
  hand a push stopped is still under way -- its routine's patience out
  (`REACH_PATIENCE_S`), the arm still going -- begins from that hand as the
  move it cut off did: the hand may not be off what it pushed yet. Taken
  from the hand's mark alone, its way out went unwatched. One sent over the
  way in after such a way out, or over a way out from a hand never marked,
  does not."""
  r, rc = _stopped_on_a_push()
  if over == "way out":
    assert r.reach("left", _accepting(r)) and r.from_push["left"]
    r._update(0.01)
    assert r.phase["left"] == "move", "the premise: still on its way out"
  else:
    r.retreat("left")
    r._update(0.01)
    assert r.phase["left"] == "retreat" and not r.lifted["left"], "the premise: backing out"
  r._drag["left"] = 0.5 * rc.HOME_TIP_S
  assert r.reach("left", _accepting(r)) and r.phase["left"] == "move"
  assert r.from_push["left"] and not r.push_stopped["left"]
  assert r._drag["left"] == 0.0, "its way out has its whole hold"
  # ...never one sent over the way in that a way out from it went on to
  r, rc = _stopped_on_a_push()
  assert r.reach("left", _accepting(r)) and r.from_push["left"]
  r.phase["left"] = "approach"
  assert r.reach("left", _accepting(r)) and not r.from_push["left"]
  # ...nor over a way out from a hand stopped out of its reach
  r, rc = _stopped_on_a_push("reach")
  assert r.reach("left", _accepting(r)) and not r.from_push["left"]
  assert r.reach("left", _accepting(r)) and not r.from_push["left"]


@pytest.mark.parametrize("move", ["carry", "pull", "set_joints", "move_goal"])
def test_a_hand_a_push_stopped_sent_any_other_way_is_marked_no_longer(move):
  """#821's review: every call that sends a hand a push stopped somewhere
  takes its mark as it is made, though the move ends where it began (a
  carry out of reach ends `hold` the tick it starts); one refused leaves it."""
  r, rc = _stopped_on_a_push()
  here = tuple(float(v) for v in r.posture)
  r.posture_for = lambda side, pos, rot=None, **kw: None      # ...no posture reaches
  up = r.cmd["left"].pos + np.array([0.0, 0.0, 0.05])
  assert not r.carry("left", up) and r.push_stopped["left"], "refused"
  r.posture_for = lambda side, pos, rot=None, **kw: here
  r.path_for = lambda side, poses, rot=None, **kw: here
  if move == "carry":
    assert r.carry("left", up)
  elif move == "pull":
    assert r.pull("left", (0.0, 0.0, 1.0), 10.0, 0.05)
  elif move == "set_joints":
    r.set_joints("left", r.q_cmd["left"] + 0.1)
  else:
    r.move_goal("left", up)
  assert not r.push_stopped["left"] and not r.from_push["left"]


def _out_from_a_push(lag):
  """`_walking_out`'s arm on its way out from a hand a reach stopped on a
  push (`from_push`, as `reach` takes it), in the posture it was asked, its
  way out long enough that no hold a test waits on ends it; and `follow`,
  which puts its drivers `lag` rad behind its command, every joint."""
  r, rc = _walking_out()
  r.posture = r.posture_now()
  r.from_push["left"] = True
  r.q_to["left"] = r.q_cmd["left"] + max(1.0, 3.5 * rc.HOME_TIP_S * rc.JOINT_RATE)
  arm = r.self_model.arm["left"]

  def follow():
    r.sensed[arm] = r.q_cmd["left"] - lag
  return r, rc, follow


@pytest.mark.parametrize("posture", ["in the posture it was asked", "still taking it"])
def test_a_way_out_from_a_hand_stopped_on_a_push_stops_where_its_arm_is_once_it_drags_on_it(posture):
  """#821 (drawer set-outs 50118 and 50121): a reach stopped on a push, the
  hand eased onto the cabinet's top (#750), and the next reach's way out
  dragged it there, its arm's reading tipping the body away from the hand
  20 -> 49 N m in half a second as the arm fell 0.10 -> 0.35 rad behind its
  command, and the robot went over 1.2 s in. A way out from a hand a reach
  stopped on a push, not moved since, whose reading tips the body away from
  the hand or back past `HOME_TIP_NM` (`_tipping_off`) with its drivers more
  than `TIP_BACK_LAG_RAD` behind its command, for `HOME_TIP_S` running,
  stops as #708's catch stops one (`_struck`): `blocked`, held where its
  drivers read its arm, the body in the posture it has got to -- and says
  it pressed. ⚠ Whether or not the body has its posture yet (#821's review
  2): the three falls dragged with the body 0.21-0.30 rad off the posture it
  was asked, and #708's own posture clause holds a catch at most 0.03 s
  (`OUT_TIP_S`), under this hold."""
  from pluggybot.humanoid import reach as rc
  r, _, follow = _out_from_a_push(lag=1.5 * rc.TIP_BACK_LAG_RAD)
  if posture == "still taking it":
    r.posture = r.posture_now() + np.array([0.0, 0.25, 0.0])
  past = 1.05 * rc.HOME_TIP_NM / 0.9 * AWAY          # past the line at the hand's height, 0.9 m
  ticks = round(rc.HOME_TIP_S / 0.01)
  for k in range(ticks - 1):
    follow()
    r.feel(past)
    r._update(0.01)
    assert r.phase["left"] == "move", k
  follow()
  read = r.sensed[r.self_model.arm["left"]].copy()
  r.feel(past)
  r._update(0.01)
  assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "pressed"}
  assert np.allclose(r.q_cmd["left"], read) and np.allclose(r.q_to["left"], read)
  left = [q for s, q, k in r.sent if s == "left"]
  assert np.allclose(left[-1], read), "commanded on past where its drivers read it"
  assert r.postures[-1] == (-0.16, 0.0, 0.5), "the body held in the posture it has got to"


@pytest.mark.parametrize("case", ["follows", "not from a push", "under the line"])
def test_a_way_out_that_slides_or_is_not_from_a_push_walks_on(case):
  """#821's ⚠: a way out whose arm follows its command walks on, whatever it
  reads -- drawer set-out 22's second reach slid its jaw off the top at
  16 N m, its arm 0.08 rad behind, and passed (held there, it failed) -- and
  so does one from a hand stopped otherwise, and one under the line."""
  from pluggybot.humanoid import reach as rc
  lag = (0.25 if case == "follows" else 1.5) * rc.TIP_BACK_LAG_RAD
  r, _, follow = _out_from_a_push(lag)
  r.from_push["left"] = case != "not from a push"
  line = rc.HOME_TIP_NM / 0.9
  for k in range(3 * round(rc.HOME_TIP_S / 0.01)):
    follow()
    r.feel((0.95 if case == "under the line" else 3.0) * line * AWAY)
    r._update(0.01)
    assert r.phase["left"] == "move" and r.stopped["left"] is None, k


def test_a_back_out_from_a_hand_stopped_on_a_push_is_held_once_it_drags_on_it(monkeypatch):
  """#821 (drawer set-out 50082): a reach stopped on a push whose eased stop
  could not ease (#750's `REPLAN_M`) left the jaw pressing on the cabinet's
  top at 52-58 N through three refused reaches, and the withdraw's back-out
  dragged it there, 13-53 N m away from the hand as the trunk rolled 2.8 ->
  4.8 deg; its way home then asked the stand's rise, and the robot went
  over. A back-out from a hand a reach stopped on a push, not moved since,
  whose reading tips the body away from the hand or back past `HOME_TIP_NM`
  for `HOME_TIP_S` running -- counted from nothing, whatever an earlier move
  left -- is held as a way home is (`_held_home`): eased, raised and sent
  home again; its raise is never held so. ⚠ Never one from a hand stopped
  otherwise: a jaw drags off a door or a lid on its line out past the line
  for up to 0.4 s, and lets go (`test_a_hand_backing_out_is_never_held_for_its_reading`)."""
  from pluggybot.humanoid import reach as rc
  past = 1.05 * rc.HOME_TIP_NM / 0.9 * AWAY
  ticks = round(rc.HOME_TIP_S / 0.01)
  r, _ = _stopped_on_a_push()
  # ...its raise followed (the test's senses put the grip where they did)
  monkeypatch.setattr(r, "_raise_short", lambda side: False)
  r._drag["left"] = rc.HOME_TIP_S - 0.01           # ...left by an earlier move
  r.retreat("left", 0.3)
  for k in range(ticks - 1):
    r.feel(past)
    r._update(0.01)
    assert r.phase["left"] == "retreat" and r.lifted["left"] == 0, k
  r.feel(past)
  r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1, "held, then raised"
  raised = 0
  while r.phase["left"] == "retreat" and raised < 10 * ticks:
    r.feel(past)
    r._update(0.01)
    raised += 1
  assert raised > ticks and r.phase["left"] == "home", "the premise: a raise longer than the hold"
  assert r.lifted["left"] == 1, "its raise held for what it read"
  # ...and one from a hand stopped out of its reach, never
  r, _ = _stopped_on_a_push("reach")
  r.retreat("left", 0.3)
  for k in range(3 * ticks):
    r.feel(past)
    r._update(0.01)
    assert r.phase["left"] == "retreat" and r.lifted["left"] == 0, k


def test_a_restart_keeps_a_hand_stopped_on_a_push():
  """#821: whether a hand a push stopped has moved since, whether the move
  under way began from one, and its count decide what holds it: a restart
  keeps them (`Reach.KEPT`)."""
  from pluggybot.humanoid import reach as rc
  assert {"push_stopped", "from_push", "_drag"} <= set(rc.Reach.KEPT)


def _full_hand_out(side="left"):
  """`_walking_out`'s arm on its way out with something in its hand, from no
  push; its way long enough that no hold a test waits on ends it. `side`
  "right": the other arm's, its hand 0.4 m ahead and 0.3 m to the right.
  `press(nm)` has its arm read the body tipped that hard away from the hand."""
  r, rc = _walking_out()
  other = "right" if side == "left" else "left"
  if side == "right":
    for held in (r.goal, r.phase):
      held["right"], held["left"] = held["left"], held["right"]
    r.q_cmd["left"] = r.rest["left"].copy()
    r.q_cmd["right"] = r.rest["right"] + 0.25
  r.q_to[side] = r.q_cmd[side] + max(1.0, 3.5 * rc.HOME_TIP_S * rc.JOINT_RATE)
  r.q_to[other] = r.q_cmd[other].copy()
  r.sensed[r.self_model.arm[side]] = r.q_cmd[side] - 0.05
  r.grippers[side].holding = True
  r.d = NS(time=1.0)
  r.stand = NS(trunk=NS(gravity=lambda: np.array([0.0, 0.0, -1.0])))
  away = np.array([0.8, 0.6 if side == "left" else -0.6, 0.0])

  def press(nm):
    r.feel(np.zeros(3))
    r.force[side] = nm / 0.9 * away                  # at the hand's height, 0.9 m
    r._update(0.01)
  return r, rc, press


def _behind(r, side, rad):
  """The arm's joints read `rad` behind what they are commanded."""
  r.sensed[r.self_model.arm[side]] = r.q_cmd[side] - rad


@pytest.mark.parametrize("side, pushed", [("left", False), ("right", False), ("left", True)])
def test_a_full_hands_way_out_stops_where_its_arm_is_once_it_presses_on_what_it_met(side, pushed):
  """#837 (the table cleared from the hall, draw 32405, the camera robot): a
  plate in its hand, a jaw met the tray's side wall on the way out, the arm
  drove on along its joints and the robot went over backward 1 s later. A
  way out of a hand that holds something, by its gripper's reading, stops
  once its arm's reading has tipped the body away past `HOME_TIP_NM` for
  `FULL_TIP_S` running: held where its drivers read its arm, "pressed" --
  its drivers close behind its command, and from no push (`_dragged`'s two
  conditions) -- and marked, with what it read and the room left. `pushed`: a
  push stopped that hand before, its arm 0.08 rad behind: stopped as soon,
  where an empty hand walks on (`_dragged` asks 0.2 rad)."""
  r, rc, press = _full_hand_out(side)
  ticks = round(rc.FULL_TIP_S / 0.01)
  first, last = 1.05 * rc.HOME_TIP_NM, 1.1 * rc.HOME_TIP_NM
  if pushed:
    first = last = 16.0
    empty, _, press_empty = _full_hand_out(side)
    empty.grippers[side].holding = False
    for one in (r, empty):
      one.from_push[side] = True
    for k in range(round(2.5 * rc.HOME_TIP_S / 0.01)):
      _behind(empty, side, 0.08)
      press_empty(first)
      assert empty.phase[side] == "move", k
  for k in range(ticks - 1):
    if pushed:
      _behind(r, side, 0.08)
    press(first)
    assert r.phase[side] == "move" and r.stopped[side] is None, k
  if pushed:
    _behind(r, side, 0.08)
  read = r.sensed[r.self_model.arm[side]].copy()
  press(last)
  assert r.phase[side] == "blocked" and r.stopped[side] == {"by": "pressed"}
  assert np.allclose(r.q_cmd[side], read) and np.allclose(r.q_to[side], read)
  (stop,) = r.full_outs["stops"]
  assert (stop["hand"], stop["tipNm"]) == (side, round(last, 1))
  # ...the room as it reads itself: its model posed at the senses, not at the
  # commands the loop left it at
  sm = r._planner_model()
  sm.pose(r.sensed, r.stand.trunk.gravity())
  com, soles = sm.balance()
  assert stop["roomM"] == round(rc.inside(soles[:, :2].tolist(), com[:2].tolist())[0], 3)


@pytest.mark.parametrize("case", ["empty", "under the line", "toward the hand", "breaks off", "lets go"])
def test_a_way_out_that_holds_nothing_or_does_not_press_on_walks_on(case):
  """...and no other: an empty hand's (our door's drags an open jaw over the
  door's top: stopped there, #708's fresh doors passed fewer), one that reads
  under the line or a tip toward the hand, and one whose reading breaks off,
  or whose gripper reads empty for a tick, before the count is up."""
  r, rc, press = _full_hand_out()
  r.grippers["left"].holding = case != "empty"
  ticks = round(rc.FULL_TIP_S / 0.01)
  nm = {"under the line": 0.95, "toward the hand": -1.0}.get(case, 1.05) * rc.HOME_TIP_NM
  for k in range(1, 3 * ticks):
    gap = k % ticks == 0
    if case == "lets go":
      r.grippers["left"].holding = not gap
    press(0.5 * nm if case == "breaks off" and gap else nm)
    assert r.phase["left"] == "move" and r.stopped["left"] is None, k
  assert not r.full_outs["stops"]


@pytest.mark.parametrize("phase", ["approach", "carry", "retreat", "home"])
def test_only_a_way_out_is_stopped_for_a_full_hands_press(phase, monkeypatch):
  """...nor a full hand on its way in, carried, backing out or going home:
  each has its own stops, and none counts here."""
  if phase == "home":
    r, rc = _walking_home()
  elif phase == "retreat":
    r, rc = _stopped_on_a_push("reach")
    r.retreat("left", 0.3)
  else:
    r, rc = _coming_in(0.002, 0.0)
    r.phase["left"] = phase
  if phase == "carry":
    r.pulls["left"] = {"pull": None}
    monkeypatch.setattr(r, "_held", lambda *a: 1.0)
  r.grippers["left"].holding = True
  for _ in range(round(rc.FULL_TIP_S / 0.01) + 2):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
    assert r.phase["left"] == phase and r._full["left"] == 0.0
  assert r.full_outs["ways"] == 0 and not r.full_outs["stops"]


def test_a_full_hands_count_is_a_moves_own_and_rides_a_restart():
  """...the count begins afresh with each move of the arm (`_sent`), and a
  restart in the middle of it goes on from where it was (`Reach.KEPT`)."""
  from pluggybot.humanoid.arms import kept_value, value_back
  r, rc, press = _full_hand_out()
  short = round(rc.FULL_TIP_S / 0.01) - 1
  for _ in range(short):
    press(1.05 * rc.HOME_TIP_NM)
  again, _, press_on = _full_hand_out()
  assert "_full" in rc.Reach.KEPT
  again._full = value_back(json.loads(json.dumps(kept_value(r._full))))
  press_on(1.05 * rc.HOME_TIP_NM)
  assert again.phase["left"] == "blocked"
  r._sent("left", watched=True)
  press(1.05 * rc.HOME_TIP_NM)
  assert r.phase["left"] == "move"


def test_the_ways_out_of_a_full_hand_are_counted_with_the_most_one_not_stopped_read():
  """`Body.full_outs`, what the stop costs: each way out once, the most read
  on those it did not stop, one still under way included -- never the
  reading a stop ended on."""
  from pluggybot.humanoid.body import HumanoidBody
  r, rc, press = _full_hand_out()
  body = NS(reach=r)
  outs = lambda: HumanoidBody.full_outs.fget(body)      # noqa: E731
  assert outs() == {"ways": 0, "mostNm": 0.0, "stops": []}
  for nm in (4.0, 9.0, 2.0):
    press(nm)
  assert outs() == {"ways": 1, "mostNm": 9.0, "stops": []}
  r._sent("left", watched=True)
  for _ in range(round(rc.FULL_TIP_S / 0.01)):
    press(40.0)
  got = outs()
  assert (got["ways"], got["mostNm"], len(got["stops"])) == (2, 9.0, 1)


def test_a_way_home_begun_anew_has_its_whole_hold(monkeypatch):
  """Review 2 of #693's: a way home counts its hold from nothing, whatever an
  earlier one, cut short where the count is not read, left of it."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home()
  for _ in range(round(rc.HOME_TIP_S / 0.01) - 1):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  r.phase["left"] = "joints"           # ...cut short where the count is not read
  r.retreat("left")
  assert r.phase["left"] == "home"
  for k in range(round(rc.HOME_TIP_S / 0.01) - 1):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
    assert r.phase["left"] == "home", k


def test_an_arm_held_for_a_shove_keeps_none_of_the_way_it_had_left(monkeypatch):
  """Review 3 of #693's: an arm held for a shove partway along its way home
  keeps none of the way it had left to walk (`homes`)."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home()
  r.homes["left"] = [r.rest["left"] + 0.2, r.rest["left"].copy()]
  for _ in range(round(rc.HOME_TIP_S / 0.01)):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.held("left") and r.homes["left"] == []


def test_a_way_home_pressing_down_at_the_hands_reach_is_held_too(monkeypatch):
  """...a press down at the hand's reach tips the body away from it as a
  push does: the drawer's jaw on the knob just pulled read 35-80 N down and
  5-26 N away."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home()
  reach_m = 0.5                                     # the hand's level distance, (0.4, 0.3)
  for _ in range(round(rc.HOME_TIP_S / 0.01)):
    r.feel(1.05 * rc.HOME_TIP_NM / reach_m * DOWN)
    r._update(0.01)
  assert r.held("left")


def test_a_way_home_reading_under_the_line_or_toward_the_body_walks_on(monkeypatch):
  """Under the line, or tipping the body TOWARD the hand however hard -- a
  gripper driven into its own torso on its line out reads a pull toward the
  body, 100-260 N in the drawer's flights, and a press up -- an arm walks
  on home; and a transient past the line shorter than `HOME_TIP_S` is no
  shove (#708's gate), its count begun again once it falls back under."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  line = rc.HOME_TIP_NM / 0.9
  for push in (0.95 * line * AWAY, -10.0 * line * AWAY, 10.0 * line * -DOWN,
               3.0 * line * AWAY + 3.0 * line * 0.9 / 0.5 * 1.01 * -DOWN):
    r, _ = _walking_home()
    ahead = r.q_cmd["left"].copy()
    r.feel(push)
    for _ in range(3 * round(rc.HOME_TIP_S / 0.01)):
      r._update(0.01)
    assert r.phase["left"] == "home" and np.abs(r.q_cmd["left"] - ahead).max() > 0.0, push
  r, _ = _walking_home()
  for _ in range(3):
    for _ in range(round(rc.HOME_TIP_S / 0.01) - 1):
      r.feel(1.05 * line * AWAY)
      r._update(0.01)
    r.feel(0.5 * line * AWAY)
    r._update(0.01)
    assert r.phase["left"] == "home"


def test_a_way_home_sent_again_after_a_shove_has_its_whole_hold(monkeypatch):
  """Review 1: held for its reading, raised and sent home again, the next way
  home has `HOME_TIP_S` of its own before a reading past the line holds it --
  the raise's line never reads the count, and left as it was the first tick
  past the line held the second way home (a drag over a door's top for under
  0.2 s, which must pass)."""
  from pluggybot.humanoid import reach as rc
  r, _ = _walking_home()
  # ...its raise followed (the test's senses put the grip where they did)
  monkeypatch.setattr(r, "_raise_short", lambda side: False)
  for _ in range(round(rc.HOME_TIP_S / 0.01)):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1, "the premise: raised"
  r.feel(np.zeros(3))
  for _ in range(2000):
    r._update(0.01)
    if r.phase["left"] != "retreat":
      break
  assert r.phase["left"] == "home", "not sent home again"
  r.q_cmd["left"] = r.rest["left"] + max(1.0, 3.5 * rc.HOME_TIP_S * rc.JOINT_RATE)
  r.q_to["left"], r.homes["left"] = r.rest["left"].copy(), []
  for k in range(round(rc.HOME_TIP_S / 0.01) - 1):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
    assert r.phase["left"] == "home", k


def test_an_arm_its_drivers_read_home_is_home_whatever_it_reads(monkeypatch):
  """...an arm its drivers read home -- every joint within `HOME_RAD` of its
  rest -- is home, its way over (`_homed`): never held there for what it
  reads, so an arm hanging at its rest is never taken for an arm out
  (`AT_EASE`, `NOT_OUT`: a robot with one held rests for no aside)."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home(phase="rest")
  # ...past the line all but its last tick, its drivers not yet reading it home
  for _ in range(round(rc.HOME_TIP_S / 0.01) - 1):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.phase["left"] == "rest" and r.homing["left"], "the premise: on its way, not held"
  # ...and read home at the tick the hold would come
  r.sensed[r.self_model.arm["left"]] = r.rest["left"] + 0.5 * rc.HOME_RAD
  r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
  r._update(0.01)
  assert r.phase["left"] == "rest" and not r.homing["left"] and r.home("left")


@pytest.mark.parametrize("phase", ["move", "joints", "carry_way", "rest", "held", "carried"])
def test_only_a_way_to_the_rest_is_held_for_tipping_the_body_away(phase, monkeypatch):
  """The rule is a way home's to its REST alone: a way out is #708's (a tip
  toward the hand), an arm walked joint by joint is the motor level's, a
  carry's way to its carry pose (#682) ends at its pose as before, and an
  arm at rest, held or carried has no way home under way."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _ = _walking_home(phase="home" if phase == "carry_way" else phase)
  if phase == "carry_way":
    r.carry_q["left"] = r.rest["left"] + 0.4
    r.q_to["left"] = r.carry_q["left"].copy()
  r.homing["left"] = phase == "carry_way"
  if phase == "held":
    r.q_to["left"] = r.q_cmd["left"].copy()       # held where its drivers read it (`_ease`)
  q0 = r.q_cmd["left"].copy()
  for _ in range(3 * round(rc.HOME_TIP_S / 0.01)):
    r.feel(3.0 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  if phase == "held":
    assert np.allclose(r.q_cmd["left"], q0)
  else:
    assert not r.held("left"), r.phase["left"]


def test_a_way_home_held_for_tipping_the_body_away_is_raised_and_sent_home_again(monkeypatch):
  """...as a way home held at its rest is (`_homed`): raised `LIFT_M`
  straight up from where its drivers put it and sent home again from there,
  judged afresh, `LIFTS` times a way home; with another robot by, left held
  at once (#678)."""
  from pluggybot.humanoid import reach as rc
  r, _ = _walking_home()
  read = r.sensed[r.self_model.arm["left"]].copy()
  for _ in range(round(rc.HOME_TIP_S / 0.01)):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1
  assert np.allclose(r.q_cmd["left"], read), "its command still pressed toward the rest"
  sm = r._planner_model()
  r._pose_planner(sm, None)
  sm._set_arm("left", read)
  at, _ = sm.grip_pose("left")
  assert np.allclose(r.cmd["left"].pos, at) and np.allclose(r.goal["left"].pos, at + [0, 0, rc.LIFT_M])
  # ...and with another robot by: left held where it is, never raised
  r, _ = _walking_home()
  r.keep_out = [(0.1, -0.61)]
  for _ in range(round(rc.HOME_TIP_S / 0.01)):
    r.feel(1.05 * rc.HOME_TIP_NM / 0.9 * AWAY)
    r._update(0.01)
  assert r.held("left") and r.lifted["left"] == 0


def _stalling_home(lag, carry=None):
  """`_walking_home`'s left arm, its drivers reading it `lag` rad further from
  its rest than its command on its first joint -- something holds it there as
  its command walks on -- its way ending at `carry` where given (#682)."""
  r, rc = _walking_home()
  r.carry_q["left"] = carry
  arm = r.self_model.arm["left"]
  r.sensed[arm] = r.q_cmd["left"]
  r.sensed[arm[0]] += lag
  return r, rc, r.sensed[arm].copy()


def test_a_way_home_its_arm_stalls_on_is_held_where_its_drivers_read_it(monkeypatch):
  """#693's withdraw case (the loop of 11-20's V2, through the served runner;
  Luca's two door withdraws of 11-21 and 11-22, flown at their live draws):
  after a back-out over a top's edge, or a door's pulls, the way home is
  judged straight, unchecked, and brought a jaw down on the top's edge or the
  counter; its command walked on to the rest while the arm stood still, 0.04
  -> 0.7 rad behind it over 1.3 s, the press growing 16 -> 57 N and shoving
  the robot 13 cm back -- then the jaw slipped off, the arm snapped home, and
  the robot went over backward (V2's 4 of 4; the stand's timing was no part
  of it: never asked, it fell the same). Any way home in joint space whose
  drivers read the arm more than `STALL_RAD` behind its command for `STALL_S`
  running is held where they read it, as one held at its rest is (`HELD_S`):
  pressing on nothing, then raised and sent home again, its lifts spent left
  there -- whoever sent it home."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  r, _, read = _stalling_home(1.05 * rc.STALL_RAD)
  ticks = round(rc.STALL_S / 0.01)
  for k in range(ticks - 1):
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k
  r.feel(np.zeros(3))
  r._update(0.01)
  assert r.held("left") and not r.homing["left"] and r.home_over("left")
  assert np.allclose(r.q_cmd["left"], read) and np.allclose(r.q_to["left"], read), \
    "still pressed on toward its rest"
  # ...and raised and sent home again, its lifts not spent (as `HELD_S`'s)
  monkeypatch.setattr(rc, "LIFTS", 1)
  r, _, read = _stalling_home(1.05 * rc.STALL_RAD)
  for _ in range(ticks):
    r.feel(np.zeros(3))
    r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1
  assert np.allclose(r.q_cmd["left"], read)


def test_a_way_home_its_arm_follows_or_catches_on_briefly_walks_on(monkeypatch):
  """⚠ HELD, NEVER AT ONCE: the door check's first ways home catch a jaw on
  the door's top up to 0.97 rad behind their command and slip free inside
  0.45 s (Ben's bar, 9ee9298b), and pass. A way home its drivers read under
  `STALL_RAD` behind walks on however long; past it for less than `STALL_S`,
  its count begins again; and a carry's way to its pose (#682) never is."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  ticks = round(rc.STALL_S / 0.01)
  # ...each watched while its command is still on its way (`_walking_home`'s, 1 rad off)
  n = round(1.5 * ticks)
  assert n * 0.01 * rc.JOINT_RATE < 1.0, "the premise: its command not yet at the rest"
  r, _, _ = _stalling_home(0.0)
  arm = r.self_model.arm["left"]
  for k in range(n):
    # ...its drivers following, just under the line behind
    r.sensed[arm] = r.q_cmd["left"]
    r.sensed[arm[0]] += 0.95 * rc.STALL_RAD
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k
  # ...past it, then caught up a tick, then past it again: never `STALL_S` running
  r, _, _ = _stalling_home(0.0)
  for k in range(n):
    r.sensed[arm] = r.q_cmd["left"]
    r.sensed[arm[0]] += 0.0 if k == ticks - 2 else 1.05 * rc.STALL_RAD
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k
  # ...and a carry's way to its pose
  r, _, _ = _stalling_home(1.05 * rc.STALL_RAD, carry=np.array([0.15, 0.25, 0.0, 2.0, 0.0, 0.0]))
  for k in range(n):
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k


def test_each_way_home_begins_its_stall_count_afresh():
  """A way home's count of its arm stalled (`STALL_S`) is its own: one a
  way before it left running holds no new way home early -- and a restart
  keeps a count running (`Reach.KEPT`)."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  r._stall["left"] = rc.STALL_S - 0.01
  _sent_home(r, "left", RAISED)
  assert r.phase["left"] == "home" and r._stall["left"] == 0.0
  assert "_stall" in rc.Reach.KEPT


def _leaning(r, back, bow=0.0):
  """The trunk, as its IMU reads it, pitched `bow` forward (the posture the
  legs hold) less `back`, rad: gravity in its own frame."""
  p = bow - back
  r.stand.trunk.gravity = lambda: np.array([math.sin(p), 0.0, -math.cos(p)])


def _held_back(r, lag):
  """The left arm's drivers reading it `lag` rad further from its rest than
  its command, on its first joint: something holds it there."""
  arm = r.self_model.arm["left"]
  r.sensed[arm] = r.q_cmd["left"]
  r.sensed[arm[0]] += lag
  return r.sensed[arm].copy()


@pytest.mark.parametrize("phase", ["home", "rest"])
def test_a_way_home_held_back_as_the_trunk_tips_back_is_held_where_its_drivers_read_it(
    phase, monkeypatch):
  """#693's second path (C1's flights of the robots' own procedures at their
  live draws, the loop of 11-25; D1's of the walk's hand-over, #753): a way
  home that drags a jaw over a counter's top neither stalls past `STALL_RAD`
  -- a slip resets its count, or its command reaches the rest first -- nor
  reads a shove away from the hand -- the counter pushes the hand up and its
  reading tips the body TOWARD it -- and the robot went over backward, in the
  way or at its rest inside `HELD_S`. What tells is the trunk tipping back off
  the posture its legs hold as its IMU reads it, the arm held back as it
  does. Any way home -- a withdraw's, a walk's hand-over's -- on its way to
  its rest in joint space, or its rest commanded and not yet read there,
  whose drivers read it more than `TIP_BACK_LAG_RAD` off its command while
  the trunk tips back past `TIP_BACK_RAD`, for `TIP_BACK_S` running, is held
  where its drivers read it, as a way home held at its rest is: pressing on
  nothing, then raised and sent home again, its lifts spent left there."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  lag = 1.05 * rc.TIP_BACK_LAG_RAD
  assert lag < rc.STALL_RAD, "the premise: no stall in it"
  r, _ = _walking_home(phase=phase)
  read = _held_back(r, lag)
  _leaning(r, 1.05 * rc.TIP_BACK_RAD)
  ticks = round(rc.TIP_BACK_S / 0.01)
  assert 2 <= ticks < round(rc.HELD_S / 0.01), "the premise: before the rest's own hold"
  for k in range(ticks - 1):
    r.feel(np.zeros(3))
    r._update(0.01)
    assert not r.held("left"), k
  r.feel(np.zeros(3))
  r._update(0.01)
  assert r.held("left") and not r.homing["left"] and r.home_over("left")
  assert np.allclose(r.q_cmd["left"], read) and np.allclose(r.q_to["left"], read), \
    "still pressed on toward its rest"
  # ...and raised and sent home again, its lifts not spent (as `HELD_S`'s)
  monkeypatch.setattr(rc, "LIFTS", 1)
  r, _ = _walking_home(phase=phase)
  read = _held_back(r, lag)
  _leaning(r, 1.05 * rc.TIP_BACK_RAD)
  for _ in range(ticks):
    r.feel(np.zeros(3))
    r._update(0.01)
  assert r.phase["left"] == "retreat" and r.lifted["left"] == 1
  assert np.allclose(r.q_cmd["left"], read)


def test_a_way_home_nothing_holds_or_whose_trunk_tips_under_the_line_briefly_or_forward_walks_on(
    monkeypatch):
  """⚠ NEVER A WAY HOME NOTHING HOLDS (D4's dev flights, `t_0818` side-left
  k10: a lean an earlier drag left held the free way home after its raise,
  then the next, the arm was left out and the robot fell where the base's came
  home and it stood; and the hands checks' free ways home tip back past the
  line): its drivers under `TIP_BACK_LAG_RAD` off its command, it walks on
  however far the trunk tips back. ⚠ HELD, NEVER AT ONCE, AND OFF THE POSTURE
  THE LEGS HOLD: a tip under `TIP_BACK_RAD` walks on however long; past it
  for less than `TIP_BACK_S`, its count begins again; a trunk pitched forward
  (a bow the legs hold, or ahead of the stand it rises to) is no tip back; and
  a carry's way to its pose (#682) never is."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  ticks = round(rc.TIP_BACK_S / 0.01)
  n = 3 * ticks
  lag = 1.05 * rc.TIP_BACK_LAG_RAD
  # ...each watched while its command is still on its way (`_walking_home`'s, 1 rad off)
  assert n * 0.01 * rc.JOINT_RATE < 1.0, "the premise: its command not yet at the rest"
  for held, back in ((0.95 * rc.TIP_BACK_LAG_RAD, 3.0 * rc.TIP_BACK_RAD), (lag, 0.95 * rc.TIP_BACK_RAD),
                     (lag, -0.5)):
    r, _ = _walking_home()
    _leaning(r, back)
    for k in range(n):
      # ...its drivers following its command at that lag, as an arm does
      _held_back(r, held)
      r.feel(np.zeros(3))
      r._update(0.01)
      assert r.phase["left"] == "home", (held, back, k)
  r, _ = _walking_home()
  _held_back(r, lag)
  for k in range(n):
    _leaning(r, 0.0 if k % ticks == ticks - 1 else 1.05 * rc.TIP_BACK_RAD)
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k
  r, _ = _walking_home()
  r.carry_q["left"] = np.array([0.15, 0.25, 0.0, 2.0, 0.0, 0.0])
  _held_back(r, lag)
  _leaning(r, 3.0 * rc.TIP_BACK_RAD)
  for k in range(n):
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k


def test_the_tip_back_is_read_off_the_bow_the_legs_hold(monkeypatch):
  """Off the posture the legs hold (`held_pitch`), never off upright: a way
  home begun in a bow, the trunk as bowed as the posture, tips back none; the
  trunk risen past the line out of that bow, while the legs still hold it, is
  a tip back."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  bow = 0.4
  assert rc.PITCH_RANGE[0] <= bow <= rc.PITCH_RANGE[1], "the premise: a bow the policy holds"
  ticks = round(rc.TIP_BACK_S / 0.01)
  for back, held in ((0.0, False), (1.05 * rc.TIP_BACK_RAD, True)):
    r, _ = _walking_home()
    r.posture = np.array([0.0, bow, 0.0])
    r.stand.goal = np.array([0.0, bow])
    _held_back(r, 1.05 * rc.TIP_BACK_LAG_RAD)
    _leaning(r, back, bow=bow)
    assert abs(r.trunk_back() - back) < 1e-9
    for _ in range(ticks):
      r.feel(np.zeros(3))
      r._update(0.01)
    assert r.held("left") == held, back


def _rolled(r, roll, bow=0.0):
  """The trunk, as its IMU reads it, pitched `bow` forward and its sideways
  axis tilted `roll` rad (+ its left side down) off the horizontal: gravity
  in its own frame."""
  r.stand.trunk.gravity = lambda: np.array([math.sin(bow) * math.cos(roll), math.sin(roll),
                                            -math.cos(bow) * math.cos(roll)])


@pytest.mark.parametrize("way", [1.0, -1.0])
@pytest.mark.parametrize("phase", ["home", "rest"])
def test_a_way_home_held_back_as_the_trunk_rolls_is_held_where_its_drivers_read_it(
    phase, way, monkeypatch):
  """#693's leftover (a) (W1's flights of Luca's live fall of 11-28 from its
  stance, `door_final60` line 99): crouched with the stand kept, a withdraw's
  way home dragged its jaw over the door's edge and the counter's top, the
  arm 0.2-0.38 rad behind its command; the trunk ROLLED first, 2 -> 8.6 deg
  over a second with its pitch within 1.5 deg, then went over backward in 0.3
  s, the back line reading it 0.2 s before the fall. Any way home whose
  drivers read it more than `TIP_BACK_LAG_RAD` off its command while the
  trunk rolls past `TIP_ROLL_RAD` either way off level, its pitch at the
  stand's, for `TIP_BACK_S` running, is held where its drivers read it, as
  one tipped back is: pressing on nothing, its lifts spent left there."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  lag = 1.05 * rc.TIP_BACK_LAG_RAD
  assert lag < rc.STALL_RAD, "the premise: no stall in it"
  r, _ = _walking_home(phase=phase)
  read = _held_back(r, lag)
  _rolled(r, way * 1.05 * rc.TIP_ROLL_RAD)
  assert abs(r.trunk_back()) < 1e-9 and abs(abs(r.trunk_roll()) - 1.05 * rc.TIP_ROLL_RAD) < 1e-9
  ticks = round(rc.TIP_BACK_S / 0.01)
  for k in range(ticks - 1):
    r.feel(np.zeros(3))
    r._update(0.01)
    assert not r.held("left"), k
  r.feel(np.zeros(3))
  r._update(0.01)
  assert r.held("left") and not r.homing["left"] and r.home_over("left")
  assert np.allclose(r.q_cmd["left"], read) and np.allclose(r.q_to["left"], read), \
    "still pressed on toward its rest"


def test_a_way_home_whose_trunk_rolls_under_the_line_or_nothing_holds_walks_on(monkeypatch):
  """⚠ NOT LOWER, AND NEVER A WAY HOME NOTHING HOLDS: the door check's first
  way home begins with the trunk rolled 4-6 deg by its reach's push and comes
  home on its own (a 4 deg line held 10 of Ben's bar's such ways home, 5 deg
  one) -- a roll under `TIP_ROLL_RAD` walks on however long, with the arm
  held back; one past it walks on with its drivers under `TIP_BACK_LAG_RAD`
  off its command, or for less than `TIP_BACK_S`; and a carry's way to its
  pose (#682) never is."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  ticks = round(rc.TIP_BACK_S / 0.01)
  n = 3 * ticks
  lag = 1.05 * rc.TIP_BACK_LAG_RAD
  assert n * 0.01 * rc.JOINT_RATE < 1.0, "the premise: its command not yet at the rest"
  for held, roll in ((lag, 0.95 * rc.TIP_ROLL_RAD), (lag, -0.95 * rc.TIP_ROLL_RAD),
                     (0.95 * rc.TIP_BACK_LAG_RAD, 3.0 * rc.TIP_ROLL_RAD)):
    r, _ = _walking_home()
    _rolled(r, roll)
    for k in range(n):
      _held_back(r, held)
      r.feel(np.zeros(3))
      r._update(0.01)
      assert r.phase["left"] == "home", (held, roll, k)
  r, _ = _walking_home()
  _held_back(r, lag)
  for k in range(n):
    _rolled(r, 0.0 if k % ticks == ticks - 1 else 1.05 * rc.TIP_ROLL_RAD)
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k
  r, _ = _walking_home()
  r.carry_q["left"] = np.array([0.15, 0.25, 0.0, 2.0, 0.0, 0.0])
  _held_back(r, lag)
  _rolled(r, 3.0 * rc.TIP_ROLL_RAD)
  for k in range(n):
    r.feel(np.zeros(3))
    r._update(0.01)
    assert r.phase["left"] == "home", k


def test_the_roll_is_read_off_level_whatever_the_bow(monkeypatch):
  """The roll is the trunk's sideways axis's tilt off the horizontal
  (`trunk_roll`), never the roll after the pitch, which grows by 1/cos(pitch)
  (#693's leftover (a), review round 1: bowed 57 deg, a 3 deg lean read 5.5,
  past the line): bowed as the posture its legs hold, the arm held back, a
  sideways lean under `TIP_ROLL_RAD` walks on however deep the bow; past it,
  it is held."""
  from pluggybot.humanoid import reach as rc
  monkeypatch.setattr(rc, "LIFTS", 0)
  bow = 1.0
  assert rc.PITCH_RANGE[0] <= bow <= rc.PITCH_RANGE[1], "the premise: a bow the policy holds"
  under = 0.6 * rc.TIP_ROLL_RAD
  assert math.atan2(math.sin(under), math.cos(bow) * math.cos(under)) > rc.TIP_ROLL_RAD, \
    "the premise: read after the pitch, this lean is past the line"
  ticks = round(rc.TIP_BACK_S / 0.01)
  for lean, held in ((under, False), (-under, False), (1.05 * rc.TIP_ROLL_RAD, True)):
    r, _ = _walking_home()
    r.posture = np.array([0.0, bow, 0.0])
    r.stand.goal = np.array([0.0, bow])
    _held_back(r, 1.05 * rc.TIP_BACK_LAG_RAD)
    _rolled(r, lean, bow=bow)
    assert abs(r.trunk_back()) < 1e-9 and abs(r.trunk_roll() - lean) < 1e-9
    for _ in range(3 * ticks if not held else ticks):
      _held_back(r, 1.05 * rc.TIP_BACK_LAG_RAD)
      r.feel(np.zeros(3))
      r._update(0.01)
    assert r.held("left") == held, lean


@pytest.mark.parametrize("way", [1.0, -1.0])
def test_a_way_home_the_roll_holds_is_left_held_there_never_raised(way, monkeypatch):
  """#693's leftover (a), round 2 (A14, loop-1126b): a way home the roll held
  was raised 5 cm and sent home again, as #693's holds are, and the next way
  home dragged the jaw over the same counter again -- every fall the roll's
  hold gained began so (the robots' t_0818 door procedure at keys 13 and 14,
  Luca's live stance's key 4, its fresh key 14), and where it left the arm
  held at once, with another robot by, the stance's keys stood. A way home
  held with the trunk rolled past `TIP_ROLL_RAD` either way is left held where
  it is, at once: its lifts unspent, its command where its drivers read it,
  the stand it kept asked."""
  from pluggybot.humanoid import reach as rc
  assert rc.LIFTS >= 1, "the premise: a held way home is raised"
  r, _ = _walking_home()
  read = _held_back(r, 1.05 * rc.TIP_BACK_LAG_RAD)
  _rolled(r, way * 1.05 * rc.TIP_ROLL_RAD)
  r.stand_home, r.postures = True, []
  for _ in range(round(rc.TIP_BACK_S / 0.01)):
    r.feel(np.zeros(3))
    r._update(0.01)
  assert r.held("left") and r.lifted["left"] == 0, "raised and sent home again with the trunk rolled"
  assert np.allclose(r.q_cmd["left"], read) and not r.homing["left"]
  assert not r.stand_home and r.postures == [(0.0, 0.0, 0.0)]


@pytest.mark.parametrize("roll, raised", [(1.05, False), (-1.05, False), (0.95, True), (-0.95, True)])
def test_any_hold_taken_with_the_trunk_rolled_leaves_the_arm_held(roll, raised, monkeypatch):
  """...whichever rule held it -- a way home read held at its rest
  (`HELD_S`), a stall, a shove -- the response reads the body's roll, as
  its IMU reads it: past `TIP_ROLL_RAD` left held at once; under it, raised
  and sent home again, as #693's holds are."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  held_at = _held_at_rest(r, "left", monkeypatch, lifts=rc.LIFTS)
  _rolled(r, roll * rc.TIP_ROLL_RAD)
  r.phase["left"], r.homing["left"] = "rest", True
  r._held_home("left")
  if raised:
    assert r.phase["left"] == "retreat" and r.lifted["left"] == 1
  else:
    assert r.held("left") and r.lifted["left"] == 0 and np.allclose(r.q_cmd["left"], held_at)


def test_the_words_of_a_held_arm_say_it_is_never_raised_with_the_body_leaning():
  """...and what the robots read of a held arm says so -- the `withdraw`'s
  text and YOUR BODY's: told only that another robot near keeps a held arm
  from its raise, they would read a raise that does not come."""
  from pluggybot.humanoid import reach as rc
  from pluggybot.mind import practice
  from pluggybot.procedure import steps
  said = f"or your body leans more than {math.degrees(rc.TIP_ROLL_RAD):.0f} degrees to one side"
  assert said in steps.HELD_SAID
  assert steps.HELD_SAID in steps.HANDS_VERBS["withdraw"].doc
  assert said in " ".join(practice.WALK_LETS_GO.split())


def test_each_way_home_begins_its_tip_back_count_afresh():
  """A way home's count of the trunk tipped back (`TIP_BACK_S`) is its own:
  one a way before it left running holds no new way home early -- and a
  restart keeps a count running (`Reach.KEPT`)."""
  from pluggybot.humanoid import reach as rc
  r = _stepped(_standing_reach())
  r._back["left"] = rc.TIP_BACK_S - 0.01
  _sent_home(r, "left", RAISED)
  assert r.phase["left"] == "home" and r._back["left"] == 0.0
  assert "_back" in rc.Reach.KEPT


@pytest.mark.parametrize("phase", ["joints", "home", "rest"])
def test_an_arm_walked_another_way_is_never_stopped_by_the_ways_out_rule(phase):
  """The rule is a reach's way out's alone: an arm walked joint by joint, or
  home, or hanging walks on whatever its reading says (its own rules are
  `withdraw`'s and the motor level's)."""
  r, rc = _walking_out(phase)
  ahead = r.q_cmd["left"].copy()
  r.feel(3.0 * rc.OUT_TIP_NM * np.array([-0.8, -0.6, 0.0]))
  r._update(0.01)
  assert r.phase["left"] == phase and np.abs(r.q_cmd["left"] - ahead).max() > 0.0


# ---- feedback a procedure can debug by, and what a robot keeps --------------------


def test_a_reach_out_of_reach_says_whether_the_other_hand_could():
  """18 of 27 first tries of #493's flight took the right hand to a knob on
  the robot's left: the refusal says what the body's own model says of the
  other hand, asked the same pose -- either way."""
  body = _stub()
  body.out_of_reach = {"right"}
  step = _fly('def a():\n    reach("right", 0.3, 0.2, 0.9)\n', body)["steps"][-1]
  assert step["reason"] == (st.REACH_WHY["out of reach"].format(hand="right")
                            + "; your left hand could reach it as asked")
  body.out_of_reach = {"right", "left"}
  step = _fly('def a():\n    reach("right", 0.3, 0.2, 0.9)\n', body)["steps"][-1]
  assert step["reason"].endswith("; nor could your left hand, as asked")
  # ...and where the TURN is what is out of reach, it says so, off the same plan
  body = _stub()
  body.unturned = {"left", "right"}
  step = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9, fx=1, jz=1)\n', body)["steps"][-1]
  assert step["reason"] == (st.REACH_WHY["out of reach"].format(hand="left")
                            + " turned as asked; turned another way it can (leave fx..jz at 0"
                            " and your arm finds a turn); nor could your right hand as asked,"
                            " though turned another way it can")
  step = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n', body)["steps"][-1]
  assert step["ok"]
  # ...and so of the OTHER hand: "nor could your left hand, as asked", of a
  # right hand turned toward a knob on the left, was read as out of reach
  # standing, and the robot stepped beside the box 59 tries of 60
  body = _stub()
  body.out_of_reach, body.unturned = {"right"}, {"left"}
  step = _fly('def a():\n    reach("right", 0.3, 0.2, 0.9, fx=1, jz=1)\n', body)["steps"][-1]
  assert step["reason"] == (st.REACH_WHY["out of reach"].format(hand="right")
                            + "; nor could your left hand as asked, though turned another way"
                            " it can (leave fx..jz at 0 and your arm finds a turn)")
  # ...and a hand that stopped short is not out of reach: nothing is said of the other
  class Short(StubBody):
    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, refuse=False):
      return False
      yield

    def hand_why(self, side):
      return "stopped short"
  step = _fly('def a():\n    reach("right", 0.3, 0.2, 0.9)\n', Short(*_bare()))["steps"][-1]
  assert "other" not in step["reason"] and "left" not in step["reason"]


def test_a_pull_takes_a_way_of_any_length():
  """Bounded to 1 a component, two tries ended at a computed 1.03 and 1.001:
  the way is any length, scaled to one, and only no way at all is refused."""
  facts = st.hand_facts()
  assert st.check_arg(st.HANDS_VERBS["pull"], "dz", 1.03, facts) == []
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    pull("left", 0, 0, 2.5, 10, 0.1)\n'
             '    z = read("pull.dz")\n    m = read("pull.moved")\n')
  assert ran["ok"] and ran["locals"]["z"] == pytest.approx(1.0)
  assert ran["locals"]["m"] == pytest.approx(0.1)
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    pull("left", 0, 0, 0, 10, 0.1)\n')
  assert "give the pull a way" in ran["steps"][-1]["reason"]


def test_a_pull_hands_the_body_its_force_and_give_and_one_that_never_ran_reads_nothing():
  """What a pull asks reaches the body as asked; and with a verb an `if`'s
  test, the last pull's readings would read as a failed one's (#525)."""
  body = _stub()
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n'
             '    pull("left", 0, 0, -1, 4, 0.1, give=0)\n    pull("left", 0, 0, 1, 12, 0.05)\n',
             body)
  assert ran["ok"] and [p[2:] for p in body.pulled] == [(4.0, 0.1, False), (12.0, 0.05, True)]
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    pull("left", 0, 0, 1, 10, 0.05)\n'
             '    withdraw("left")\n    if not pull("left", 0, 0, 1, 10, 0.05):\n'
             '        m = read("pull.moved")\n', _stub())
  assert "failedAt" in ran and "pull" in ran["steps"][-1]["reason"]


class _PullEnds(StubBody):
  """A stub whose pull ends the way it is told to, as `Body.pull_routine`
  reports it."""

  ends = "distance"

  def pull_routine(self, side, direction, limit_n, distance_m, speed=0.06, patience=30.0,
                   give=True, verb=False):
    why = self.ends.pop(0) if isinstance(self.ends, list) else self.ends
    return {"why": why, "seconds": 0.5, "moved": 0.02, "along": 0.02, "dx": 0.0,
            "dy": 0.0, "dz": 0.02, "direction": [0.0, 0.0, 1.0], "force": float(limit_n)}
    yield


@pytest.mark.parametrize("ends, reads", [
  ("distance", True), ("held fast", True), ("let go", True), ("out of reach", True),
  ("feet moved", True), ("out of time", True), ("until", True),
  ("not out", False), ("fell", False)])
def test_a_pull_reads_false_only_where_its_text_says(ends, reads):
  """#650: read "ok when it pulled", one robot built its loops on a pull
  held fast reading false and the other was right that it reads ok. Only a
  hand that was not out, or a fall, reads false, however else it stopped (a
  way all 0 is the test above's, an argument refused the next one's); and
  `pull.held` says which of its stops was held fast."""
  body = _PullEnds(*_bare())
  body.ends = ends
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    p = 0\n'
             '    if pull("left", 0, 0, 1, 10, 0.1):\n        p = 1\n'
             '        h = read("pull.held")\n', body)
  assert ran["locals"]["p"] == (1 if reads else 0), ran
  if reads:
    assert ran["locals"]["h"] == (1.0 if ends == "held fast" else 0.0), ran


def test_a_pull_that_reads_false_leaves_no_reading_of_its_own():
  """As its text says: after a pull that went ok, one that read false leaves
  none of its readings, `pull.held` ending the run as `pull.moved` always
  has (#525) -- the first pull's would read as this one's. (A pull that
  fell ends the run there, read by a test or not: the test below.)"""
  body = _PullEnds(*_bare())
  body.ends = ["held fast", "not out"]
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    pull("left", 0, 0, 1, 10, 0.1)\n'
             '    was = read("pull.held")\n    p = 1\n'
             '    if not pull("left", 0, 0, 1, 10, 0.1):\n        p = 0\n'
             '    h = read("pull.held")\n', body)
  assert ran["locals"]["was"] == 1.0 and ran["locals"]["p"] == 0, ran
  assert ran["steps"][-1]["reason"] == "pull.held has no reading: your last `pull` failed", ran


class _LetGo(StubBody):
  """A stub whose every carry ends where its grip read lost (`Reach._held`'s
  "let go"), at once: before any stop condition reads -- the phases of the
  carry's rule and its condition aligned -- each carry's `verb` kept."""

  def __init__(self, *a, **kw):
    super().__init__(*a, **kw)
    self.verbs = []

  def move_hand_routine(self, side, pos, stiffness=1.0, speed=0.06, patience=20.0, path=None,
                        turns=None, verb=False):
    self.verbs.append(verb)
    return {"why": "let go", "seconds": 0.4, "moved": 0.02, "dx": 0.0, "dy": 0.0, "dz": 0.02}
    yield


def test_a_carry_whose_grip_let_go_on_its_way_reads_false_and_says_so():
  """#742: a `move_hand` whose jaws slid off the board's edge they had shut
  on carried an empty hand on and read ok, "arrived" (16 carries of 16 at
  the weekend's live draws), and Luca believed the cube was on the mat. A
  procedure's carry ends where a grip it began with lets go, as a pull does
  (`Reach._held`, "let go"): it reads false, an `if`'s test going on and a
  statement ending the run, and says so in History's words. Its body is
  asked as a procedure's (`verb`), whose carry the rule is."""
  body = _LetGo(*_bare())
  said = "your right hand's grip let go of what it held on the way"
  assert st.MOVE_WHY["let go"].format(hand="right") == said
  ran = _fly('def a():\n    reach("right", 0.3, -0.2, 0.9)\n    close_hand("right")\n    n = 0\n'
             '    if not move_hand("right", 0.3, -0.2, 0.95):\n        n = 1\n'
             '    move_hand("right", 0.3, -0.1, 0.95)\n    n = 2\n', body)
  assert body.verbs == [True, True]
  tested, failed = ran["steps"][-2], ran["steps"][-1]
  assert (tested["ok"], tested["reason"], tested.get("tested")) == (False, said, True), tested
  assert not ran["ok"] and ran["failedAt"] == failed["i"] and failed["reason"] == said, ran
  assert ran["locals"] == {"n": 1.0}, "the test went on, the statement ended the run"
  [history] = lc.procedure_outcome("a", ran)
  assert history.startswith(f"the procedure a did not finish -- it stopped at line 7, move_hand: "
                            f"{said} ("), history
  assert f"1 test read false -- line 5, move_hand: {said}" in history, history


@pytest.mark.parametrize("until, stops", [
  ('until="right.held", below=0.5', True),
  ('until="right.held", below=1', True),
  ('until="right.z", above=2.0', False),
  ('until="left.held", below=0.5', False),
  ('until="right.held", above=0.5', False)])
def test_a_carry_whose_stop_condition_is_its_own_grip_stops_on_it(until, stops):
  """#742's review: a `move_hand` guarded on its own grip (`until=
  "right.held", below=0.5`) stopped on it, ok and `move_hand.stopped` 1; the
  carry's rule reads the same grip inside the physics step and its condition
  between steps, so where their phases align the rule ended it first, and
  it read false. Ended "let go" under a condition on its own hand's grip
  lost, it is that condition's stop; under any other, or none, still false."""
  ran = _fly('def a():\n    reach("right", 0.3, -0.2, 0.9)\n    close_hand("right")\n    s = 2\n'
             f'    if move_hand("right", 0.3, -0.2, 0.95, {until}):\n        s = read("move_hand.stopped")\n',
             _LetGo(*_bare()))
  step = ran["steps"][-1]
  assert step["verb"] == "move_hand" and step["ok"] is stops, step
  if stops:
    assert step["why"] == "until" and ran["locals"]["s"] == 1.0, ran
    assert step["until"] == f"right.held read 0 (below {until.rsplit('=', 1)[1]}) 0.00 s in", step
  else:
    assert step["why"] == "let go" and "until" not in step and ran["locals"]["s"] == 2.0, ran
    assert step["reason"] == "your right hand's grip let go of what it held on the way", step


@pytest.mark.parametrize("verb", ["reach", "pull"])
def test_a_hand_verb_that_fell_ends_the_run_though_an_if_tests_it(verb):
  """#671 (Luca, 11-08 15:29): `chest_free4`'s reach inside an `if` fell,
  read false, and the run went on -- its `withdraw` waited out the get-up,
  the topple and the death, and three more verbs ran on a dead robot. A
  fall ends the run as it fails a job's try, a test or not: the run stops
  at the verb that fell, in that verb's own words, no test counted read
  false for it, and History says "it stopped at line N: you fell...".
  Shown to fail without the fall's exception in `lang`: the `if` read
  false, and both withdraws ran."""
  class Falls(_PullEnds):
    ends = "fell"

    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                      turns=None, refuse=False):
      if verb == "reach":
        self.falls += 1          # the fall watch's count, as the get-up takes the body
        return False
      return True
      yield

    def hand_why(self, side):
      return "fell" if verb == "reach" else ""

    def pull_routine(self, *a, **kw):
      self.falls += 1
      return (yield from super().pull_routine(*a, **kw))
  call = ('reach("left", 0.3, 0.2, 0.9)' if verb == "reach"
          else 'pull("left", 0, 0, 1, 10, 0.1)')
  source = ("def a():\n    n = 0\n"
            + ('    reach("left", 0.3, 0.2, 0.9)\n' if verb == "pull" else "")
            + f"    if not {call}:\n        withdraw(\"left\")\n        n = 1\n"
            "    withdraw(\"left\")\n    n = 2\n")
  ran = _fly(source, Falls(*_bare()))
  line = 3 if verb == "reach" else 4
  said = (st.REACH_WHY if verb == "reach" else st.MOVE_WHY)["fell"].format(hand="left")
  step = ran["steps"][-1]
  assert not ran["ok"] and ran["failedAt"] == len(ran["steps"]) - 1, ran
  assert (step["verb"], step["line"], step["reason"]) == (verb, line, said), step
  assert step["fell"] and "tested" not in step and ran["testsFalse"] == 0, step
  assert ran["locals"] == {"n": 0.0}, "a line past the fall ran"
  [history] = lc.procedure_outcome("a", ran)
  assert history.startswith(f"the procedure a did not finish -- it stopped at line {line}, "
                            f"{verb}: {said} ("), history


def test_a_hand_whose_move_a_death_ended_is_halted_where_it_is():
  """#671's second review: a death closes a hand verb's routine, but the
  reach's own move goes on, on the physics seam -- a pull went on pulling
  for a dead robot. The verb's hand is halted where it is (`Body.stop_hand`,
  as a stop condition halts one), and the run ends `died`. Shown to fail
  without the halt."""
  class Pulling(StubBody):
    def stop_hand(self, side):
      self.halted.append(side)
      return True

    def pull_routine(self, side, direction, limit_n, distance_m, speed=0.06, patience=30.0,
                     give=True, verb=False):
      for n in range(200):
        if n == 50:
          self.life.dead = {"cause": "flat"}  # the death seam's, as the pull goes on
        yield self.STILL
      return {"why": "distance", "seconds": 0.4, "moved": 0.1, "along": 0.1, "dx": 0.0,
              "dy": 0.0, "dz": 0.1, "direction": [0.0, 0.0, 1.0], "force": 5.0}
  body = Pulling(*_bare())
  body.halted = []
  body.life = life = _Life(body)
  facts = st.hand_facts()
  proc = lang.compile_procedure('def a():\n    reach("left", 0.3, 0.2, 0.9)\n'
                                '    pull("left", 0, 0, 1, 10, 0.1)\n    wait(1)\n', facts)
  ran = body.run(lang.run_procedure_routine(life, proc, facts))
  assert ran["stopped"] == "died" and ran["steps"][-1]["verb"] == "pull", ran
  assert body.halted == ["left"], body.halted


def test_a_call_refused_before_it_ran_leaves_its_verb_no_reading():
  """#650's review: a computed argument out of its bounds reads false in an
  `if`'s test and the verb never runs (`lang`). What it last reported must
  not read as this call's -- a retry computes just such a distance, what is
  left of `pull.moved` -- and its stop condition's reading is a move's that
  ended otherwise, so reading it is not reading the last pull's."""
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n'
             '    pull("left", 0, 0, 1, 10, 0.1, until="time", above=1e9)\n'
             '    d = 0.1 - read("pull.moved")\n    p = 1\n'
             '    if not pull("left", 0, 0, 1, 10, d):\n        p = 0\n'
             '    s = read("pull.stopped")\n    m = read("pull.moved")\n')
  assert ran["locals"]["p"] == 0 and ran["locals"]["s"] == 0.0, ran
  assert ran["steps"][-1]["reason"] == "pull.moved has no reading: your last `pull` failed", ran
  # ...every verb's, not the pull's alone: a step's would be taken off a
  # place a second time
  ran = _fly('def a():\n    step(0.2)\n    d = 9 * read("step.dx")\n    p = 1\n'
             '    if not step(d):\n        p = 0\n    x = read("step.dx")\n')
  assert ran["locals"]["p"] == 0, ran
  assert ran["steps"][-1]["reason"] == "step.dx has no reading: your last `step` failed", ran
  # ...and a stop condition's reading is a move's that ended otherwise, off
  # a move that did stop on one; a verb that never read one gets none
  life = _Life(_stub())
  life.reports = {"pull": {"moved": 0.1}, "stopped": {"pull": 1.0, "reach": 1.0}}
  st.forget_readings(life, "pull")
  st.forget_readings(life, "spot")
  assert life.reports["pull"] == {axes.UNREAD: "your last `pull` failed"}
  assert life.reports["stopped"] == {"pull": 0.0, "reach": 1.0}


def test_a_read_after_a_spot_that_failed_says_so_at_its_line():
  """#686 (D5's table practice, set-out 5, tries 2 and 3): `spot(90)` ran
  and failed, then `ez = read("spot.z")` stopped the run, and the robot was
  told "stopped at line ?, expr: spot.z has no reading: `spot` has not
  run". A failed `spot` forgets its report, as it must, but every missing
  report was worded as a verb never run; and a fault in a plain statement
  carried no line. The read says the last `spot` failed, at its own line,
  in the practice's report and in History. Shown to fail, both halves, on
  the tree before it."""
  ran = _fly('def a():\n    if not spot(90):\n        pass\n    ez = read("spot.z")\n')
  step, said = ran["steps"][-1], "spot.z has no reading: your last `spot` failed"
  assert (step["verb"], step.get("line"), step["reason"]) == ("expr", 4, said), step
  report = mp.run_report(2, ran, {"ok": False, "reason": "no"}, 1.0, False)
  assert f"and stopped at line 4, expr: {said}." in report, report
  [history] = lc.procedure_outcome("a", ran)
  assert history.startswith("the procedure a did not finish -- it stopped at line 4, an "
                            f"expression: {said} ("), history


class _SpotsOnce(StubBody):
  """A stub whose `spot` sees its tag once, and then never again."""

  seen = 0

  def spot(self, tag, at_height=None):
    self.seen += 1
    return ({"x": 0.5, "y": 0.0, "z": 0.9, "range": 0.6, "normal": (1.0, 0.0, 0.0),
             "edge": (0.0, 1.0, 0.0)} if self.seen == 1 else None)


@pytest.mark.parametrize("verb, source, sensor", [
  # a `spot` that saw nothing, one handed no whole tag, and one refused
  # before it ran
  ("spot", '    if not spot(90):\n        pass\n', "spot.x"),
  ("spot", '    if not spot(90.5):\n        pass\n', "spot.range"),
  ("spot", '    t = 900\n    if not spot(t):\n        pass\n', "spot.nz"),
  # a `pull` with no hand out, a `step` and a `measure` refused
  ("pull", '    if not pull("left", 0, 0, 1, 10, 0.1):\n        pass\n', "pull.moved"),
  ("step", '    d = 9\n    if not step(d):\n        pass\n', "step.dx"),
  ("measure", '    x = 9\n    if not measure(x, 0):\n        pass\n', "object.top"),
])
def test_a_verb_whose_last_call_failed_reads_so_never_that_it_has_not_run(verb, source, sensor):
  """#686: a failure or a refusal forgets what its verb last reported --
  it would read as this call's -- and reading it says that last call
  failed, where every verb's said it had not run. A verb never called in
  the run still says so. Shown to fail on the words as they were."""
  ran = _fly(f'def a():\n{source}    v = read("{sensor}")\n')
  assert ran["steps"][-1]["reason"] == f"{sensor} has no reading: your last `{verb}` failed", ran
  assert _fly(f'def a():\n    wait(0)\n    v = read("{sensor}")\n')["steps"][-1]["reason"] == (
    f"{sensor} has no reading: `{verb}` has not run")


def test_a_spot_that_saw_and_then_failed_reads_as_failed_not_as_the_last_one():
  """#686, the lie itself: a `spot` that read, then one that failed -- the
  second forgets the first's reading, and says it was the one that failed,
  never that `spot` has not run."""
  ran = _fly('def a():\n    spot(53)\n    x = read("spot.x")\n    if not spot(53):\n'
             '        pass\n    y = read("spot.x")\n', _SpotsOnce(*_bare()))
  assert ran["locals"]["x"] == pytest.approx(0.5), ran
  assert ran["steps"][-1]["reason"] == "spot.x has no reading: your last `spot` failed", ran


def test_a_failed_calls_word_ends_with_its_procedure_and_a_last_report_does_not():
  """#686's second review: a served robot keeps its reports from one
  procedure to the next, and a `spot` that failed in one told the next,
  which never called it, "your last `spot` failed". The words a run's
  failed calls leave end with it, as its watch does: the next run's read
  says `spot` has not run in it. What a verb last reported is kept, as it
  always was. Shown to fail on the tree before it."""
  facts = st.hand_facts()
  body = _SpotsOnce(*_bare())
  life = _Life(body)
  for src, said in (('def a():\n    spot(53)\n', None),
                    ('def b():\n    wait(0)\n    x = read("spot.x")\n', 0.5),
                    ('def c():\n    if not spot(53):\n        pass\n', None),
                    ('def d():\n    wait(0)\n    x = read("spot.x")\n',
                     "spot.x has no reading: `spot` has not run")):
    ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(src, facts), facts))
    if isinstance(said, str):
      assert ran["steps"][-1]["reason"] == said, ran
    elif said is not None:
      assert ran["locals"]["x"] == pytest.approx(said), ran


def test_pull_says_when_it_reads_false_and_spot_which_face_of_a_block_it_reads():
  """#650: the words both robots asked about. `pull`'s text says when it
  reads false -- no "ok when it pulled", held fast being ok too -- and how
  it is told how far it went; `spot`'s and `watch`'s say which face of a
  small block they read. What is true of them is pinned beside: the test
  above, and the next one."""
  pull = " ".join(st.HANDS_VERBS["pull"].doc.split())
  assert "ok when it pulled" not in pull
  assert ("whether it ended held fast by what it pulls or could reach no further, whether "
          "one of your arm's joints was at the end of its range as it stopped and the way it "
          "was going at its end ride `pull.*`, unless it reads false") in pull
  assert ("ok unless an argument was refused, your hand was not out, (dx, dy, dz) are all 0 "
          "or you fell") in pull
  assert "whatever else stopped it, held fast against something too, it is still ok" in pull
  assert "`pull.moved` says how far it went" in pull
  spot = " ".join(st.HANDS_VERBS["spot"].doc.split())
  assert ("A small block carries its tag on every face: the one read is the one you see "
          "most square-on, `spot.nx`..`nz` say which") in spot
  assert "another face, its middle up to the block's width from this one's" in spot
  watch = " ".join(st.HANDS_VERBS["watch"].doc.split())
  assert "the face that picture shows most square-on" in watch
  told = " ".join(mp.system_prompt(st.hand_facts()).split())
  for doc in (pull, spot, watch):
    assert doc in told
  assert "1 if the last `pull` ended held fast by what it pulls, as your hand felt it" in told


def _standing():
  """The robot's body standing at its keyframe, one `mj_forward`: its cameras
  placed as its model draws them."""
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return model, data


def _picture(model, data, camera):
  """`camera`'s picture as the robot stands: how far below level its top and
  its bottom are and how far either side it goes, degrees, its place and
  turn."""
  i = model.camera(camera).id
  rot = data.cam_xmat[i].reshape(3, 3)
  down = math.degrees(math.asin(rot[2, 2]))  # a camera looks along its -z
  half = float(model.cam_fovy[i]) / 2
  side = math.degrees(math.atan(math.tan(math.radians(half)) * tags.PICTURE_W / tags.PICTURE_H))
  return {"top": down - half, "bottom": down + half, "side": side, "half": half,
          "at": data.cam_xpos[i].copy(), "rot": rot}


def _bearing(pic, up):
  """How far to the side of straight ahead `pic`'s right edge reaches at its
  top (`up` 1) or its bottom (-1), degrees, the robot facing along x as at
  its keyframe: its corner turned into the world by the camera's own turn,
  the picture being tilted, never the camera-frame half-angle."""
  x, y, _ = pic["rot"] @ np.array([math.tan(math.radians(pic["side"])),
                                   up * math.tan(math.radians(pic["half"])), -1.0])
  return math.degrees(math.atan2(abs(y), x))


def _in_picture(pic, point):
  """Whether `point`, in the world, is inside `pic` (a camera looks along
  its -z, its y up)."""
  x, y, z = pic["rot"].T @ (np.asarray(point, float) - pic["at"])
  tall, wide = math.tan(math.radians(pic["half"])), math.tan(math.radians(pic["side"]))
  return bool(z < 0 and abs(y / -z) <= tall and abs(x / -z) <= wide)


def test_spot_and_watch_say_which_camera_they_read_and_what_its_picture_takes_in():
  """#660: both robots took `spot` for short-sighted and went on pointing it
  at tags above its picture. `spot`'s and `watch`'s text name the colour
  camera and say what its picture takes in, in the model's numbers, and
  `look`'s and `find`'s name the other camera; nothing calls either of them
  the head camera any more."""
  model, data = _standing()
  colour = _picture(model, data, "color_eye")
  spot = " ".join(st.HANDS_VERBS["spot"].doc.split())
  assert "your colour camera" in spot and "head camera" not in spot
  assert f"runs from {colour['top']:.0f} to {colour['bottom']:.0f} degrees below level" in spot
  assert (f"out to {_bearing(colour, 1):.0f} degrees either side of where your head faces at "
          f"its top and more than {int(_bearing(colour, -1) // 10 * 10)} at its bottom") in spot
  assert _bearing(colour, 1) < _bearing(colour, -1), "the picture is tilted: wider at its bottom"
  assert "bowing only takes it lower" in spot
  # the picture's top in the stance frame, whose origin is the soles' middle
  soles = np.mean([data.geom_xpos[model.geom(f"{s}_sole").id] for s in hm.SIDES], axis=0)
  drop = math.tan(math.radians(colour["top"]))
  at_feet = float(colour["at"][2]) + drop * float(colour["at"][0] - soles[0])
  assert st.SPOT_TOP_AT_FEET_M == pytest.approx(at_feet, abs=1e-5)
  assert ("With your trunk square to your feet, a thing at x in your stance frame is in the "
          f"picture only if it stands lower than ({at_feet:.2f} - {drop:.2f} x) m over the floor") in spot
  assert "a tag reads only with the whole of it inside the picture" in spot
  shoulder = float(data.xanchor[model.joint("left_shoulder_pitch").id][2])
  small = (at_feet - shoulder - tags.BLOCK_TAG_SIZE / 2) / drop
  assert ("the lower a tag is, the further off it reads, a small one level with your shoulders "
          f"only within about {small:.1f} m ahead of you, a larger one nearer still, and nothing "
          "as high as your camera ever") in spot
  assert f"a small block's tag reads from up to about {st.SPOT_BLOCK_READS_M:g} m away" in spot
  watch = " ".join(st.HANDS_VERBS["watch"].doc.split())
  assert "your colour camera" in watch and "head camera" not in watch
  assert (f"the top of whose picture is {colour['top']:.0f} degrees below level as you stand "
          "and lower as you bow") in watch
  assert "navigation camera" in " ".join(st.VERBS["find"].doc.split())
  told = " ".join(mp.system_prompt(st.hand_facts()).split())
  for doc in (spot, watch):
    assert doc in told
  assert "head camera" not in told


def test_a_wall_tag_is_above_spots_picture_from_the_counter_and_in_the_navigation_cameras():
  """#660's premise, one `mj_forward` and no flight. With the camera right
  over the counter's front edge -- no stance gets it nearer the wall -- a
  tag on the wall above the counter is above the colour camera's picture
  (`spot`'s, its text says) and inside the navigation camera's (`find`'s and
  `look`'s). And the wall's own tags, 120 mm at the shoulders' height, come
  whole into the colour camera's picture only with it within 0.2 m of them:
  flown, 11-13 cm off a bare wall read them and 16 cm did not."""
  model, data = _standing()
  colour = _picture(model, data, "color_eye")
  navigation = _picture(model, data, "nav_eye")
  for pic in (colour, navigation):
    camera_x, camera_y = float(pic["at"][0]), float(pic["at"][1])
    tag = (camera_x + sr.COUNTER_D, camera_y, sr.TAG_Z)
    assert _in_picture(pic, tag) is (pic is navigation), pic["top"]
  # the whole of a wall tag, whose black square is 120 mm: its top edge is
  # the last to come in (and the picture's own top only falls off with range)
  drop = float(colour["at"][2]) - (sr.TAG_Z + tags.TAG_SIZES[tags.COUNTER_TAG_IDS[1]] / 2)
  in_from = drop / math.tan(math.radians(colour["top"]))
  assert 0.0 < in_from < 0.2, in_from


def _bowed_eyes(height: float = 0.0):
  """The colour camera at every bow `spot` can look from -- those it asks
  (`SPOT_GAZES`) and those #717's room holds it at instead, `BOW_STEP_RAD`
  short of them down to none (`Body.bow_room`) -- and unbowed: the robot's
  model of itself posed as each bow's statue at `height` off the stand's
  (`reach.statue`; `Body.gaze_routine` bows at the height it stands at, its
  waist square, its arms hanging), its place and turn in the stance frame.
  A statue cache of its own: it fills nobody's."""
  from pluggybot.humanoid import reach as rc
  from pluggybot.humanoid.arms import SelfModel
  from pluggybot.humanoid.body import BOW_STEP_RAD
  bows = sorted({round(down - k * BOW_STEP_RAD, 6) for down in st.SPOT_GAZES
                 for k in range(int(round(down / BOW_STEP_RAD)))} | {0.0})
  sm = SelfModel()
  sm.statues = {}
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  i = sm.m.camera("color_eye").id
  eyes = {}
  for bow in bows:
    rc.statue(sm, (height, bow, 0.0), q0)
    mujoco.mj_camlight(sm.m, sm.d)
    eyes[bow] = (sm.d.cam_xpos[i].copy(), sm.d.cam_xmat[i].reshape(3, 3).copy())
  half = math.radians(float(sm.m.cam_fovy[i]) / 2)
  return eyes, math.tan(half) * tags.PICTURE_W / tags.PICTURE_H, math.tan(half)


def _beside(eye, wide, points):
  """Which of `points` (N, 3) lie ahead of `eye` and past its picture's
  sides, at any height."""
  at, rot = eye
  v = (points - at) @ rot
  with np.errstate(divide="ignore", invalid="ignore"):
    return (v[:, 2] < 0) & (np.abs(v[:, 0] / -v[:, 2]) > wide)


def _highest_brought_in(eyes, wide, tall):
  """The highest anything beside the unbowed picture comes into a bowed one,
  m over the floor, exactly: a height meets a picture in the quadrilateral
  its corners' rays mark, so nothing beside comes in there while every
  bowed corner's ray stays inside the unbowed picture's sides -- read a
  millimetre at a time."""
  heights = np.arange(0.0, eyes[0.0][0][2], 0.001)
  highest = -1.0
  for bow, (at, rot) in eyes.items():
    if not bow:
      continue
    for sx in (-1.0, 1.0):
      for sy in (-1.0, 1.0):
        ray = rot @ np.array([sx * wide, sy * tall, -1.0])
        if ray[2] >= 0:
          continue
        t = (heights - at[2]) / ray[2]
        out = _beside(eyes[0.0], wide, at + t[:, None] * ray[None, :]) & (t > 0)
        if out.any():
          highest = max(highest, float(heights[out].max()))
  return highest


def _in_eye(eye, wide, tall, points):
  """Which of `points` (N, 3) lie inside the picture of `eye` (a camera
  looks along its -z, its x to the robot's right)."""
  at, rot = eye
  v = (points - at) @ rot
  ahead = v[:, 2] < 0
  with np.errstate(divide="ignore", invalid="ignore"):
    return ahead & (np.abs(v[:, 0] / -v[:, 2]) <= wide) & (np.abs(v[:, 1] / -v[:, 2]) <= tall)


def test_no_bow_of_spots_brings_in_a_tag_beside_its_picture_above_the_height_its_text_says():
  """#728's option 2: the weekend's refused `spot`s had their tag beside the
  picture far oftener than above it, and the robots blamed its top. Bowed,
  the head comes forward as it turns down, and a tag beside the standing
  picture stays out of every bowed one unless it lies low -- near its
  bottom's corners a bow takes in some of what stood beside and below it
  (the floor). `spot`'s text says so, off `SPOT_BOW_SIDE_UNDER_M`, and that
  turning is what swings the picture. On the statue at every bow `spot` can
  take: exactly (`_highest_brought_in`), the highest anything beside the
  standing picture comes into a bowed one is under that height and within a
  tenth of it; bowing from a crouch -- every 5 cm a posture's height can
  take (`policy.HEIGHT_RANGE`), the camera lower -- it is lower, but never
  none (0.18 m from the deepest); and on a grid, nothing that stood beside
  it at that height or higher comes in, while on the floor something
  does."""
  from pluggybot.humanoid.policy import HEIGHT_RANGE
  spot = " ".join(st.HANDS_VERBS["spot"].doc.split())
  under = st.SPOT_BOW_SIDE_UNDER_M
  assert ("and bowing only takes it lower: none of `spot`'s bows brings in a tag beside the "
          f"picture if the tag stands higher than {under:g} m over the floor, and turning swings "
          "the picture the way you turn") in spot
  eyes, wide, tall = _bowed_eyes()
  assert sorted(eyes) == pytest.approx([0.05 * k for k in range(10)]), sorted(eyes)
  highest = _highest_brought_in(eyes, wide, tall)
  assert under - 0.1 < highest <= under, highest
  for height in np.arange(HEIGHT_RANGE[1] - 0.05, HEIGHT_RANGE[0] - 1e-9, -0.05):
    crouched = _highest_brought_in(_bowed_eyes(float(height))[0], wide, tall)
    assert 0.0 < crouched < highest, (height, crouched)
  # ...and on a grid, every bow, from that height up to the camera's
  xs, ys = np.meshgrid(np.arange(-0.3, 3.0, 0.02), np.arange(-3.0, 3.0, 0.02), indexing="ij")
  for z in (*np.arange(under, eyes[0.0][0][2], 0.05), 0.0):
    grid = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)])
    side = grid[_beside(eyes[0.0], wide, grid)]
    came = np.zeros(len(side), bool)
    for bow in eyes:
      if bow:
        came |= _in_eye(eyes[bow], wide, tall, side)
    assert bool(came.any()) is bool(z < under), (z, int(came.sum()))


def test_a_practices_first_picture_is_said_to_be_the_navigation_cameras():
  """#660: the picture a practice opens with (`evaluation.practice.head_picture`,
  `Body.head_camera`) is the navigation camera's, by that name."""
  mind = Mind('def a():\n    wait(1)\n')
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), ep.JOB.format(limit=30), retry_wait_s=0.0)
  pr.first(picture=b"\xff\xd8")
  assert "The picture is your navigation camera's" in json.dumps(mind.asked[0]["messages"])


def test_a_tag_on_every_face_is_read_by_the_face_seen_most_square_on():
  """What `spot`'s and `watch`'s text states (#650): of the faces one
  picture decodes, the one seen most square-on (#407: keyed by id, the last
  decoded won, a knob's top seen edge-on) -- whichever order they decode in."""
  model, data = _standing()
  body = body_for(model, data)

  def face(t, normal):
    return {"id": 54, "t": t, "center": (0.0, 0.0), "yaw": 0.0, "normal": normal,
            "edge": (1.0, 0.0, 0.0)}
  square = face((0.0, 0.0, 0.8), (0.0, 0.0, 1.0))
  glancing = face((0.0, 0.013, 0.813), (0.0, 0.96, 0.28))
  for picture in ([square, glancing], [glancing, square]):
    body._detector = lambda: NS(detect_all=lambda _: list(picture))
    assert body._decoded(54)["range"] == pytest.approx(0.8)
  body._detector = lambda: NS(detect_all=lambda _: [])
  assert body._decoded(54) is None


def test_spots_normal_points_into_the_tags_face_and_its_words_say_so():
  """#776: `spot`'s text said `spot.nx`..`nz` were which way a tag's face
  looks, and the sensor list opened them so; the reading is the normal INTO
  the face (`perception.tags.TagDetector.detect`). A tag lying face up on
  the floor, decoded by the standing robot's colour camera, reads nz -1,
  and every text naming the reading -- `watch.n*` read off the same decode
  -- says into, never the way the face looks."""
  tag = tags.COUNTER_TAG_IDS[0]
  half = tags.plate_half_extent(tags.TAG_SIZES[tag])
  spec = mujoco.MjSpec.from_string(hm.body_xml(scenery=(
    f'<geom type="box" size="{half} {half} 0.002" pos="1.1 0 0.002" '
    f'material="tagmat{tag}" contype="0" conaffinity="0"/>'), assets=tags.asset_xml([tag])))
  spec.modelfiledir = "models/"
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  try:
    got = body._decoded(tag)
  finally:
    body.close()
  assert got is not None and got["normal"][2] == pytest.approx(-1.0, abs=0.01), got
  spot = " ".join(st.HANDS_VERBS["spot"].doc.split())
  assert ("the way into it and which way its edges run ride `spot.*`: `spot.nx`..`nz` "
          "point from the face into the thing it is printed on, the opposite of the way "
          "it looks") in spot
  for name in ("spot", "watch"):
    for a in "xyz":
      doc = axes.SENSORS[f"{name}.n{a}"].doc
      assert doc.startswith(f"the way into that face ({a}): a unit vector from it into "), doc
      assert "look" not in doc, doc
  told = " ".join(mp.system_prompt(st.hand_facts()).split())
  assert spot in told and "which way that face look" not in told


class CutMind(Mind):
  """A mind whose first answer runs out of its tokens still thinking."""

  def __init__(self, *sources, cut=1):
    super().__init__(*sources)
    self.cut = cut

  def create(self, **kw):
    if self.cut:
      self.cut -= 1
      self.asked.append(kw)
      return NS(content=[NS(type="text", text="")], stop_reason="max_tokens",
                usage=NS(input_tokens=100, output_tokens=kw["max_tokens"]))
    return super().create(**kw)


def test_an_answer_cut_off_is_asked_again_saying_so():
  """37 of #493's answers ran out of their 64,000 tokens still thinking, and
  were asked again as if nothing had happened: the cap is 128,000 now, the
  mind is told its budget, and an answer cut off is asked again saying so --
  once, however often it is cut."""
  mind = CutMind('def a():\n    wait(1)\n', cut=2)
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), ep.JOB.format(limit=30), retry_wait_s=0.0)
  turn = pr.first()
  assert [t.kind for t in pr.turns] == ["first", "retry", "retry"]
  assert pr.turns[0].cut and "cut off" in pr.turns[0].error
  assert turn.procedure is not None and not turn.cut
  assert all(kw["max_tokens"] == mp.MAX_TOKENS == 128000 for kw in mind.asked)
  for kw in mind.asked[1:]:
    asked = kw["messages"][-1]["content"]
    assert asked.startswith(mp.CUT_NOTE.format(tokens=mp.MAX_TOKENS))
    assert asked.count("ran out of its") == 1
  prompt = mp.system_prompt(st.hand_facts())
  assert "128,000 tokens" in prompt and "64,000" in prompt


def test_an_answer_whose_stream_closed_is_asked_again_saying_so():
  """#560's table smoke: three answers, each still thinking when the
  router closed its stream at 20 minutes, read as "not JSON" and were
  asked again as if nothing had happened. A stream closed mid-answer is a
  cut, and the retry says how long and how much it was."""
  class ClosedMind(Mind):
    def __init__(self, *sources):
      super().__init__(*sources)
      self.closed = 1

    def create(self, **kw):
      if self.closed:
        self.closed -= 1
        self.asked.append(kw)
        return NS(content=[NS(type="text", text="")], stop_reason="closed",
                  usage=NS(input_tokens=100, output_tokens=98703))
      return super().create(**kw)
  mind = ClosedMind('def a():\n    wait(1)\n')
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), ep.JOB.format(limit=30), retry_wait_s=0.0)
  turn = pr.first()
  assert [t.kind for t in pr.turns] == ["first", "retry"]
  cut = pr.turns[0]
  assert cut.cut and cut.closed and cut.error.startswith("cut off: its stream closed after")
  assert cut.as_dict()["closed"] is True and turn.procedure is not None
  asked = mind.asked[1]["messages"][-1]["content"]
  assert asked.startswith(mp.CLOSED_NOTE.format(minutes=cut.wall_s / 60, tokens=98703))
  assert "98,703 tokens" in asked


def test_a_first_answer_lost_to_every_cut_leaves_the_job_ahead_of_the_next_ask():
  """⚠ #560's table arms: the deployed mind's first answer ran out of its
  128,000 tokens and both retries' streams closed at 20 minutes, and the job
  went with them -- a lost reply took what it answered out of the
  conversation -- so every later try was written for a job the mind was
  never shown (tags 1 and 2, a plate slid to "the place"). A lost reply
  loses only itself: what it answered goes ahead of the next ask, said once."""
  mind = CutMind('def a():\n    wait(1)\n', 'def b():\n    wait(2)\n', cut=3)
  job = ep.JOB.format(limit=30)
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), job, retry_wait_s=0.0)
  assert pr.first().answer is None
  assert [t.kind for t in pr.turns] == ["first", "retry", "retry"]
  assert pr.after("TRY 1\n\nYou had no procedure that compiled.").procedure is not None
  sent = mind.asked[-1]["messages"]
  assert [m["role"] for m in sent] == ["user"]
  text = sent[0]["content"]
  assert text.index(job) < text.index(mp.LOST_NOTE) < text.index("TRY 1")
  pr.after("TRY 2\n\nYour procedure ran.")
  sent = mind.asked[-1]["messages"]
  assert [m["role"] for m in sent] == ["user", "assistant", "user"]
  assert json.dumps(sent).count("THE JOB") == 1 and sent[-1]["content"].startswith("TRY 2")
  # ...and a chest's notes, its last ask, are never held: nothing follows them
  mind.cut = 3
  assert pr.carry(None)[1].answer is None and pr._unanswered == []


class _Killed(BaseException):
  """A pool worker killed mid-call (`pool.terminate()`): nothing it was
  doing returns, nor is caught as an error."""


def _answered(source='def a():\n    wait(1)\n'):
  """The router's answer: `source`, 100 tokens in and 40 out."""
  text = json.dumps({"think": "a try", "source": source})
  return 200, {"choices": [{"message": {"content": text}}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 40}}


def _script(monkeypatch):
  """`scripts/practice.py`, loaded."""
  import importlib.util
  from pathlib import Path
  path = Path(__file__).resolve().parents[1] / "scripts" / "practice.py"
  spec = importlib.util.spec_from_file_location("practice_script", path)
  script = importlib.util.module_from_spec(spec)
  monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")     # what its import sets
  spec.loader.exec_module(script)
  return script


def _practice_script(monkeypatch, router, first=()):
  """`scripts/practice.py`, its mind's router `router` (no network, no price
  list) and each set-out flown on the stub world without a picture, in this
  process: the chests in `first` first, and one whose worker was killed
  (`_Killed`) returning nothing."""
  import urllib.request
  from pluggybot import batch
  from pluggybot.mind import llm
  script = _script(monkeypatch)
  monkeypatch.setattr(batch, "watched", lambda: None)   # the runner's, never this process's

  def no_network(*a, **kw):
    raise AssertionError("a test reached the network")
  monkeypatch.setattr(urllib.request, "urlopen", no_network)
  monkeypatch.setattr(llm, "stream_fetch", router)
  monkeypatch.setattr(llm, "_default_fetch", lambda *a, **kw: (503, {}))   # no price list
  monkeypatch.setenv(llm.TOKEN_ENV, "hf_test")
  practice_on = ep.practice_on
  monkeypatch.setattr(ep, "practice_on", lambda k, mind, attempts, **kw: practice_on(
    k, mind, attempts, **{**kw, "picture": False}, build=lambda t: stub_world(t)))

  class Pool:
    def __init__(self, processes, **kw):
      pass

    def __enter__(self):
      return self

    def __exit__(self, *exc):
      return False

    def terminate(self):
      pass

    def imap_unordered(self, fn, jobs):
      for j in sorted(jobs, key=lambda j: j["chest"] not in first):
        try:
          yield fn(j)
        except _Killed:
          pass
  monkeypatch.setattr(script, "get_context", lambda kind: NS(Pool=Pool))
  return script


def test_a_practice_asks_at_the_effort_it_is_given_and_never_pools_two(monkeypatch, tmp_path,
                                                                       capsys):
  """#560's table arms on #626: at its provider's own effort the deployed
  mind thought a median of 95-115k tokens a call, and 97 of 208 answers
  were cut off; the arms fly again asked to think less (Ben, 2026-11-07),
  by its reasoning effort, never a smaller budget. `--effort` goes on every
  request a practice makes, on every row (`run.effort`, the skill), and a
  record read keeps each effort's rows apart; unset, nothing is sent, as
  before. Through the script's `main`, the router faked: no network."""
  bodies = []

  def router(url, body, headers, timeout, **kw):
    bodies.append(body)
    return _answered()
  script = _practice_script(monkeypatch, router)
  low, unset = tmp_path / "low", tmp_path / "unset"
  for into, effort in ((low, ["--effort", "low"]), (unset, [])):
    script.main(["--chests", "0", "--attempts", "1", "--model", "org/m", "--into", str(into),
                 *effort])
  asked = [b.get("reasoning_effort") for b in bodies]
  assert asked == ["low", None] and "reasoning_effort" not in bodies[1]
  rows = {d: [json.loads(line) for line in open(d / "rows.jsonl")] for d in (low, unset)}
  assert [r["run"]["effort"] for d in (low, unset) for r in rows[d]] == ["low", None]
  assert not any("error" in r for d in rows for r in rows[d])
  # read together, the two are two regimes: the per-task record's and the mind's cost
  both = tmp_path / "both"
  both.mkdir()
  (both / "rows.jsonl").write_text("".join(
    json.dumps(r) + "\n" for d in (low, unset) for r in rows[d]))
  capsys.readouterr()
  script.read(str(both))
  said = capsys.readouterr().out
  assert said.count("THE PER-TASK RECORD") == 2 and said.count("THE MIND,") == 2
  assert "org/m at effort low" in said and "org/m at its provider's effort" in said


def test_every_practice_call_is_journaled_as_asked_and_as_answered_the_failed_too(monkeypatch,
                                                                                 tmp_path):
  """#560 (#626's call 6): a set-out's calls are journaled as they go, on
  disk before each goes on -- its ask, then its turn as recorded, a call
  that failed too -- and the journal spends what its rows say it spent."""
  class FailsFirst(Mind):
    def create(self, **kw):
      if not self.asked:
        self.asked.append(kw)
        raise RuntimeError("503 from the router")
      return super().create(**kw)
  script = _script(monkeypatch)
  path = tmp_path / "inflight" / "practice-0.jsonl"
  on_disk = []
  journal = script.journal(path)

  def on_call(turn, answered):
    journal(turn, answered)
    on_disk.append(len(path.read_text().splitlines()))
  pr = mp.Practice(FailsFirst('def a():\n    wait(1)\n', 'def b():\n    wait(2)\n'), "a-mind",
                   st.hand_facts(), ep.JOB.format(limit=30), retry_wait_s=0.0, on_call=on_call)
  rows = ep.practice_on(0, pr, 2, picture=False, budget_s=30.0, build=lambda t: stub_world(t))
  lines = [json.loads(line) for line in path.read_text().splitlines()]
  assert on_disk == [1, 2, 3, 4, 5, 6]
  assert [(ln["kind"], ln["answered"], ln["try"]) for ln in lines] == [
    ("first", False, 1), ("first", True, 1), ("retry", False, 1), ("retry", True, 1),
    ("after", False, 2), ("after", True, 2)]
  assert [ln["tokensIn"] for ln in lines if ln["answered"]] == [0, 100, 100]
  answered = [ln for ln in lines if ln["answered"]]
  assert (sum(ln["tokensIn"] for ln in answered), sum(ln["tokensOut"] for ln in answered),
          len(answered)) == tuple(sum(r["practice"][k] for r in rows)
                                  for k in ("tokensIn", "tokensOut", "calls"))


def test_an_early_stop_writes_what_the_set_outs_it_killed_spent(monkeypatch, tmp_path, capsys):
  """#560 (#626's call 6, Ben, 2026-11-07): the early stop kills the
  set-outs in flight, and their spend reached no row -- #626's table arms
  recorded $8.50 and ~$6.60 more was killed. A killed set-out's spend is
  one record off its journal, apart from the record's rows (a row is an
  attempt): its answered calls summed and priced as a row is, the call it
  had open counted and never priced. A set-out whose rows came has none,
  the per-task record never reads it, and `--read` says it apart. Through
  the script's `main`: chest 1 is in flight, its second call open, when
  chest 0 ends and the bar of 2 is out of reach."""
  from pluggybot.mind import llm
  calls = []

  def router(url, body, headers, timeout, **kw):
    calls.append(body)
    if len(calls) == 2:                  # chest 1's second, still open at the kill
      raise _Killed()
    return _answered()
  script = _practice_script(monkeypatch, router, first=(1,))
  monkeypatch.setattr(llm.HFClient, "pricing", lambda self, model: (0.5, 2.0))
  into = tmp_path / "rec"
  script.main(["--chests", "0-1", "--attempts", "2", "--model", "org/m", "--into", str(into),
               "--early-stop"])
  rows = [json.loads(line) for line in open(into / "rows.jsonl")]
  assert {r["task"]["chest"] for r in rows} == {0} and len(rows) == 2
  assert json.loads((into / "stopped.json").read_text())["after"] == 1
  dead = [json.loads(line) for line in open(into / "killed.jsonl")]
  assert len(dead) == 1
  (gone,) = dead
  assert gone["task"]["chest"] == 1 and gone["killed"] == "stopped early"
  assert gone["process"] == "practice" and gone["skill"] == rows[0]["skill"]
  assert script.regime_of(gone) == script.regime_of(rows[0])
  assert {k: gone["practice"][k] for k in ("tokensIn", "tokensOut", "calls")} == {
    "tokensIn": 100, "tokensOut": 40, "calls": 1}
  assert gone["usd"] == round((100 * 0.5 + 40 * 2.0) / 1e6, 5) == rows[0]["usd"]
  assert [(c["kind"], c["try"]) for c in gone["open"]] == [("after", 2)] and gone["onTry"] == 2
  assert "verdict" not in gone and "attempt" not in gone
  assert not list((into / "inflight").iterdir())
  # read: the killed spend said apart, the per-task record as without it
  capsys.readouterr()
  script.read(str(into))
  said = capsys.readouterr().out
  assert said.count("THE MIND,") == 1
  assert ("  and killed in flight, 1 set-outs (stopped early): 1 answers, 100 tokens in and 40 "
          "out, $0.00, 0.0 h waiting on it; 1 calls cut off uncounted") in said
  script.att.read(str(into))
  record = capsys.readouterr().out
  (into / "killed.jsonl").unlink()
  script.att.read(str(into))
  assert capsys.readouterr().out == record and "THE PER-TASK RECORD" in record


def _pass(name, source, chest, attempt):
  return {"name": name, "source": source, "chest": chest, "attempt": attempt}


def _box(*lines, end="\n"):
  return "def open_box():\n" + "\n".join(f"    {line}" for line in lines) + end


def test_a_robot_keeps_what_passed_the_most_chests_not_its_newest_pass():
  """#535, fixB's practice (#493's stage B): seven passes under one name,
  the first six stepping 6 cm right before the reach, the seventh, on
  chest 14, without the step -- kept as the newest, it was what every
  held-out copy started from, and 0 of 7 passed. Its passes on chests 7 and
  8 were ONE program, the second without the first's last newline: kept by
  the chests passed, that one stays, its step with it."""
  up = 'pull("left", 0, 0, 1, 60, {}, speed=0.05)'
  stepped = ["spot(53)", "step(0, -0.06)", 'reach("left", 0.36, 0.17, 0.82)']
  passes = [_pass("open_box", _box(*stepped, up.format(d)), c, a)
            for d, c, a in ((0.28, 1, 9), (0.03, 3, 2), (0.04, 5, 2))]
  twice = _box(*stepped, up.format(0.05), 'pull("left", -0.5, 0, -0.866, 12, 0.02)')
  passes += [_pass("open_box", twice, 7, 1), _pass("open_box", twice.rstrip("\n"), 8, 1),
             _pass("open_box", _box(*stepped, up.format(0.06)), 10, 5),
             _pass("open_box", _box("spot(53)", 'reach("left", 0.37, 0.16, 0.81)', up.format(0.025)),
                   14, 4)]
  kept, dropped = ep.keep(passes)
  assert kept == [{"name": "open_box", "source": twice.rstrip("\n"), "chest": 8, "attempt": 1,
                   "passed": [[7, 1], [8, 1]]}] and dropped is None
  assert "step(0, -0.06)" in kept[0]["source"]


def test_the_most_passes_wins_under_a_name_the_newest_among_ties_and_the_oldest_name_goes():
  a, b = "def a():\n    wait(1)\n", "def a():\n    wait(2)\n"
  a_again = "def a():\n\n    wait(1)    # once more\n"
  kept, dropped = ep.keep([_pass("a", a, 3, 2)])
  assert kept == [{"name": "a", "source": a, "chest": 3, "attempt": 2, "passed": [[3, 2]]}]
  assert dropped is None
  # a pass each: the newest
  passes = [_pass("a", a, 3, 2), _pass("a", b, 4, 1)]
  assert ep.keep(passes)[0][0]["source"] == b
  # its first program again, laid out and commented otherwise, is one
  # program twice -- counted from before the second took its place -- and
  # carried as its newest text
  passes.append(_pass("a", a_again, 5, 1))
  kept, _ = ep.keep(passes)
  assert kept[0]["source"] == a_again and kept[0]["passed"] == [[3, 2], [5, 1]]
  # ...kept over a newer program passing once
  passes.append(_pass("a", "def a():\n    wait(5)\n", 6, 1))
  assert ep.keep(passes)[0][0]["source"] == a_again
  # ...and a tie of two again goes to the newest
  passes.append(_pass("a", b, 7, 1))
  assert ep.keep(passes)[0][0]["passed"] == [[4, 1], [7, 1]]
  # names in the order they last passed; past the cap the oldest goes
  passes.append(_pass("b", "def b():\n    wait(3)\n", 8, 1))
  kept, dropped = ep.keep(passes)
  assert [k["name"] for k in kept] == ["a", "b"] and dropped is None
  assert [k["name"] for k in ep.keep(passes, cap=3)[0]] == ["a", "b"]
  passes.append(_pass("a", b, 9, 2))
  kept, dropped = ep.keep(passes, cap=2)
  assert [k["name"] for k in kept] == ["b", "a"] and dropped is None
  passes.append(_pass("c", "def c():\n    wait(4)\n", 10, 1))
  kept, dropped = ep.keep(passes, cap=2)
  assert [k["name"] for k in kept] == ["a", "c"] and dropped == "b"
  # one the language cannot read is its own text
  assert ep.program("def (") == "def (" and ep.program(a) == ep.program(a_again)


def test_the_bar_is_out_of_reach_once_more_chests_failed_within_its_tries_than_it_allows():
  """Ben, 2026-10-18: stop once it is plain the bar cannot be met. 80 % of
  32 is 26 within 3: a seventh chest failed puts it out of reach, and a pass
  at the fourth try is a failure within 3."""
  assert not ep.out_of_reach([None] * 6, 32)
  assert ep.out_of_reach([None] * 6 + [4], 32)
  assert not ep.out_of_reach([1, 2, 3] * 8 + [None] * 6, 32)
  assert ep.out_of_reach([None] * 3, 10) and not ep.out_of_reach([None] * 2, 10)


def _chest(first, name="opener", error=False):
  """A chest's rows that first passed at `first` (None: never), admitting
  `name`."""
  if error:
    return [{"error": "it raised"}]
  rows = [{"attempt": n, "verdict": {"ok": n == first}, "practice": {"source": f"def {name}(): ..."}}
          for n in range(1, (first or 5) + 1)]
  if first:
    rows[-1]["admitted"] = name
  return rows


def test_the_practice_first_carries_only_what_passed_and_stops_once_it_holds():
  outcomes = {0: 4, 1: 1, 2: None, 3: 1, 4: 1, 5: 1, 6: 1}
  seen = []

  def run_chest(k, kept, carried):
    seen.append((k, [c["name"] for c in kept]))
    return _chest(outcomes[k], name=f"p{k}")
  kept, how = ep.acquire(run_chest, range(7), until=3)
  # it carried chest 0's pass to chest 1, and stopped at three running passes
  assert seen[:2] == [(0, []), (1, ["p0"])] and len(seen) == 6
  assert how["firsts"][2] == [2, None] and "3 chests running" in how["ended"]
  assert [c["name"] for c in kept] == ["p0", "p1", "p3", "p4", "p5"]
  # ...and gives up with nothing kept, flying no more
  kept, how = ep.acquire(lambda k, kept, carried: _chest(None), range(20), give_up_after=4)
  assert kept == [] and len(how["firsts"]) == 4 and "given up" in how["ended"]
  # ...and a chest whose practice raised is no pass
  kept, how = ep.acquire(lambda k, kept, carried: _chest(1, error=k == 1), range(4), until=3)
  assert how["firsts"][1] == [1, None] and len(how["firsts"]) == 4


def test_the_flight_stops_early_once_the_bar_is_out_of_reach_and_not_without_asking():
  results = [_chest(None)] * 10
  written = []
  stopped = ep.flown(iter(results), 10, True, written.append)
  assert stopped["after"] == 3 and stopped["failedWithin"] == 3 and len(written) == 3
  assert ep.flown(iter(results), 10, False) is None


def test_a_chest_is_shown_what_the_robot_kept():
  kept = [{"name": "opener", "source": "def opener():\n    wait(1)\n", "chest": 7, "attempt": 2}]
  mind = Mind('def b():\n    wait(2)\n')
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), ep.JOB.format(limit=30))
  rows = ep.practice_on(0, pr, 1, kept=kept, picture=False, budget_s=30.0,
                        build=lambda t: stub_world(t))
  first = mind.asked[0]["messages"][0]["content"]
  assert first.startswith("YOUR LIBRARY") and "opener -- passed box 7 on its try 2" in first
  assert "def opener():\n    wait(1)" in first and "THE JOB" in first
  assert rows[0]["kept"] == ["opener"] and rows[0]["practice"]["source"].startswith("def b")


def test_a_hand_reaches_its_own_side_as_the_body_plans_it_nothing_moved():
  """What a reach out of reach says of the other hand is the reach's own
  plan, in the believed world frame (`Body.hand_reaches`, `Reach.plans`):
  the humanoid at its counter, the left hand asked a point 0.5 m to its
  side, which the right reaches no longer -- turned at the waist, it plans
  to 0.4 m past the middle (#560's stage (c3)) -- and nothing moved by
  asking."""
  from pluggybot.evaluation import attempts as at
  world = at.set_out(at.Task(chest=0, body="humanoid", mount="counter"))
  try:
    body = world.body
    left = body.to_world(np.array([0.35, 0.50, 0.85]))
    before = body.reach.phase["left"], tuple(body.reach.posture)
    assert body.hand_reaches("left", left)
    assert not body.hand_reaches("right", left)
    assert (body.reach.phase["left"], tuple(body.reach.posture)) == before
  finally:
    world.close()


# ---- by feel and by sight: what a hand felt, and the depth camera's flat top -----


def test_a_hand_verb_says_what_it_felt_and_the_report_shows_it():
  """The robot's own senses of the hand while each of its verbs ran -- its
  grip's place, the force, whether it holds -- first and last kept: told
  only how a verb ended, a mind shut its jaws on nothing three tries
  running (#493)."""
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    close_hand("left")\n')
  reach, close = ran["steps"]
  for step in (reach, close):
    assert step["felt"][0]["t"] == 0.0 and len(step["felt"]) >= 2
    assert set(step["felt"][0]) == {"t", "at", "force", "held"}
  assert reach["felt"][-1]["at"] == pytest.approx([0.3, 0.2, 0.9])
  assert not close["felt"][0]["held"] and close["felt"][-1]["held"]
  text = mp.report_text(1, ran, {"ok": False, "reason": "no"}, 1.0, False, 1)
  assert "felt -- s: grip x y z, m | force it pushed with x y z, N | holding" in text
  assert "0.300 0.200 0.900 | +0.0 +0.0 +0.0 | yes" in text
  assert '"felt"' not in text


def test_felt_is_thinned_evenly_keeping_its_ends():
  felt = [{"t": i} for i in range(20)]
  kept = st._thinned(felt)
  assert len(kept) == st.FELT_MAX and kept[0]["t"] == 0 and kept[-1]["t"] == 19
  assert st._thinned(felt[:5]) == felt[:5]


def test_what_is_felt_drives_its_routine_as_yield_from_would():
  """A routine run under `_felt_routine` is sent, thrown into and closed as `yield
  from` would: what the driver throws (a hook's `MissionAborted`) reaches
  it, and its `finally` runs."""
  ended = []

  def routine():
    try:
      yield "a"
      try:
        yield "b"
      except KeyError:
        yield "caught"
      return "done"
    finally:
      ended.append(True)
  body = _stub()
  life = _Life(body)
  gen = st._felt_routine(life, "left", routine())
  assert next(gen) == "a" and gen.send(None) == "b"
  assert gen.throw(KeyError("x")) == "caught"
  with pytest.raises(StopIteration) as stop:
    gen.send(None)
  assert stop.value.value[0] == "done" and ended == [True]
  # ...closed, it closes the routine: held here, nothing else would
  inner = routine()
  gen = st._felt_routine(life, "left", inner)
  next(gen)
  gen.close()
  assert ended == [True, True]


#: Where the head's D435 is in the stance frame at the stand, m, and how far
#: it looks down, rad: its `depth_eye` on the robot's model of itself
#: (`arms.SelfModel` posed at `stand_qpos`, 2026-11-07), and its height's
#: vertical field, rad.
D435_AT, D435_PITCH = np.array([0.045, 0.0, 1.26]), math.radians(40.0)
D435_FOVY = math.radians(58.0)


@functools.lru_cache(maxsize=16)
def _stage(boxes: tuple) -> dict:
  """`boxes` and the floor as the D435 sees them, standing, before its
  noise: each `(x0, x1, y0, y1, z0, z1)` in the stance frame. Each pixel's
  ray cast at them (the nearest, as the part sees), the same range gate and
  the same shadow as `DepthCamera`'s."""
  from pluggybot.perception import box, depth
  w, h = box.DEPTH_W, box.DEPTH_H
  focal = (h / 2) / math.tan(D435_FOVY / 2)
  c, s = math.cos(D435_PITCH), math.sin(D435_PITCH)
  # camera to stance frame: its x (right), y (up) and z (back, out of its lens)
  turn = np.column_stack([[0.0, -1.0, 0.0], [s, 0.0, c], [-c, 0.0, s]])
  u, v = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
  rays = np.stack([u / focal, -v / focal, -np.ones_like(u)], axis=-1) @ turn.T
  eye = D435_AT
  with np.errstate(divide="ignore", invalid="ignore"):
    z = np.where(rays[..., 2] < 0, -eye[2] / rays[..., 2], np.inf)
    for (x0, x1, y0, y1, z0, z1) in boxes:
      lo, hi = (np.array([x0, y0, z0]) - eye) / rays, (np.array([x1, y1, z1]) - eye) / rays
      t0, t1 = np.minimum(lo, hi).max(axis=-1), np.maximum(lo, hi).min(axis=-1)
      z = np.where((t1 >= t0) & (t0 > 0.0) & (t0 < z), t0, z)
  z = np.where(np.isinf(z) | (z > depth.MAX_Z), np.nan, z)
  flat = z.reshape(-1)
  shadow = depth.DepthCamera._shadow(
    NS(focal_px=focal, baseline=depth.BASELINE, _u=u.reshape(-1), height=h, width=w),
    flat).reshape(z.shape)
  return {"z": z, "shadow": shadow, "rays": rays, "eye": eye, "turn": turn, "focal": focal}


def _frame(stage: dict, pose, rng):
  """One frame of the stage through the part's noise and dropout, laid in
  the believed world frame the stub stands at (`DepthPicture`)."""
  from pluggybot.perception import box, depth
  z = np.where(stage["shadow"] | (stage["z"] < box.DEPTH_MIN_Z), np.nan, stage["z"])
  z = z + rng.normal(0.0, 1.0, z.shape) * depth.NOISE_K * np.nan_to_num(z) ** 2
  z = np.where(rng.random(z.shape) < depth.DROPOUT, np.nan, z)
  valid = ~np.isnan(z)
  points = stage["eye"] + stage["rays"][valid] * z[valid][:, None]
  x, y, yaw = pose
  yaw_turn = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0],
                       [0.0, 0.0, 1.0]])
  return depth.DepthPicture(z=z, points=points @ yaw_turn.T + [x, y, 0.0],
                            eye=yaw_turn @ stage["eye"] + [x, y, 0.0],
                            turn=yaw_turn @ stage["turn"], focal=stage["focal"],
                            near=box.DEPTH_MIN_Z, reach=depth.MAX_Z, noise_k=depth.NOISE_K)


class Sees(StubBody):
  """A stub whose D435 sees `boxes` and the floor (`_stage`), laid in the
  stance frame it stands in."""
  boxes = ()

  def depth_pictures(self, width, height, min_z, frames=1, apart=0.1):
    yield from self._wait(frames * apart)
    rng = np.random.default_rng(636)
    return [_frame(_stage(tuple(self.boxes)), self.pose, rng) for _ in range(int(frames))]


def _sees(boxes=(), pose=(0.0, 0.0, 0.0)) -> Sees:
  body = Sees(*_bare())
  body.boxes = boxes
  body.start_at(*pose)
  return body


#: A counter's top and, on it, a box's flat top 0.25 m deep and 0.30 m wide.
COUNTER = (0.3, 1.2, -0.6, 0.6, 0.0, 0.72)
BOX_ON_IT = (0.40, 0.65, 0.02, 0.32, 0.72, 0.87)


def test_measure_reads_the_flat_top_at_a_point_and_its_edges_in_the_stance_frame():
  """Sight beside feel (#493, its own arm): the flat top under the point
  named -- never the wider counter it stands on -- and its four edges,
  wherever the body stands and faces; 4 cm in front of the box, the
  counter is what stands there (#704)."""
  for pose in ((0.0, 0.0, 0.0), (2.0, 1.0, math.pi / 2)):
    ran = _fly('def a():\n    measure(0.5, 0.2)\n    t = read("object.top")\n'
               '    n = read("object.near")\n    f = read("object.far")\n'
               '    l = read("object.left")\n    r = read("object.right")\n'
               '    u = read("object.under")\n',
               _sees([COUNTER, BOX_ON_IT], pose), measure=True)
    got = ran["locals"]
    assert got["t"] == pytest.approx(0.87, abs=0.005) and got["u"] == 1.0
    assert (got["n"], got["f"]) == pytest.approx((0.40, 0.65), abs=0.01)
    assert (got["l"], got["r"]) == pytest.approx((0.32, 0.02), abs=0.01)
    ran = _fly('def a():\n    measure(0.36, 0.2)\n    t = read("object.top")\n'
               '    u = read("object.under")\n', _sees([COUNTER, BOX_ON_IT], pose))
    assert ran["locals"]["t"] == pytest.approx(0.72, abs=0.005) and ran["locals"]["u"] == 1.0
  ran = _fly('def a():\n    measure(2.5, 1.5)\n', _sees([COUNTER, BOX_ON_IT]), measure=True)
  assert ran["steps"][-1]["reason"] == "no flat top seen round (2.5, 1.5) from where you stand"
  # ...and a body with no camera looks at nothing, no picture to read past
  ran = _fly('def a():\n    measure(0.5, 0)\n', _stub(), measure=True)
  assert ran["steps"][-1]["reason"] == "no flat top seen round (0.5, 0) from where you stand"
  assert "measure" not in st.hand_facts(measure=False).verbs
  assert "object.top" not in st.hand_facts(measure=False).sensors
  assert "object.near_taller" not in st.hand_facts(measure=False).sensors


#: #704: the storeroom's cube on its board on the counter, as it is set out
#: (`counter.BOARD_H`, a 26 mm cube; the board 0.23 x 0.16 m, as #704's).
CUBE_BOARD = (0.33, 0.56, 0.07, 0.23, 0.72, 0.78)
CUBE_ON_IT = (0.427, 0.453, 0.137, 0.163, 0.78, 0.806)


def test_measure_at_a_cube_reads_the_cube_not_the_counter_its_board_stands_on():
  """#704: read as the window's widest top, `measure` at the cube's middle
  read the counter under its board -- 0.719-0.722 m on all 10 of Luca's cube
  runs that measured, the cube's top 0.806 -- and Luca reached 10 cm under
  the board. The top under the point is the cube's, its ends the cube's;
  at the board beside it, the board's."""
  for pose in ((0.0, 0.0, 0.0), (2.0, 1.0, math.pi / 2)):
    ran = _fly('def a():\n    measure(0.44, 0.15)\n    t = read("object.top")\n'
               '    n = read("object.near")\n    f = read("object.far")\n'
               '    l = read("object.left")\n    r = read("object.right")\n',
               _sees([COUNTER, CUBE_BOARD, CUBE_ON_IT], pose))
    got = ran["locals"]
    assert got["t"] == pytest.approx(0.806, abs=0.004), got
    assert ran["steps"][0]["under"] == 1.0
    assert (got["n"], got["f"]) == pytest.approx((0.427, 0.453), abs=0.006), got
    assert (got["l"], got["r"]) == pytest.approx((0.163, 0.137), abs=0.006), got
    ran = _fly('def a():\n    measure(0.40, 0.10)\n    t = read("object.top")\n',
               _sees([COUNTER, CUBE_BOARD, CUBE_ON_IT], pose))
    assert ran["locals"]["t"] == pytest.approx(0.78, abs=0.004)


def test_measure_in_front_of_a_tall_face_reads_the_counter_not_a_slice_of_the_face():
  """#704's review: under the point, the highest height 30 points stand at --
  and 1 cm in front of a wall too tall to see over, the wall's points filled
  every 2 mm up it, the highest read as the top under the point (1.18 m). A
  flat top's points spread across the plane, a face's slice is a line
  (`box.FLAT_ACROSS`): the top under that point is the counter's."""
  wall = (0.45, 0.47, -0.3, 0.3, 0.72, 1.5)
  ran = _fly('def a():\n    measure(0.44, 0)\n    t = read("object.top")\n', _sees([COUNTER, wall]))
  assert ran["locals"]["t"] == pytest.approx(0.72, abs=0.004), ran["locals"]
  assert ran["steps"][0]["under"] == 1.0


def test_measure_reads_the_window_where_the_top_under_its_point_has_no_ends_to_read(monkeypatch):
  """#704's review: a top under the point too little of which stands in the
  window to read where it ends is read as the window's, as where too little
  stands there -- it read "no flat top seen", a height in hand."""
  from pluggybot.perception import box
  joined = box.joined

  def few(xy, seeds, *a, **k):
    got = joined(xy, seeds, *a, **k)
    got[np.flatnonzero(got)[5:]] = False
    return got
  monkeypatch.setattr(box, "joined", few)
  ran = _fly('def a():\n    measure(0.44, 0.15)\n    t = read("object.top")\n',
             _sees([COUNTER, CUBE_BOARD, CUBE_ON_IT]))
  assert ran["steps"][0]["ok"] and ran["steps"][0]["under"] == 0.0, ran["steps"][0]
  assert ran["locals"]["t"] == pytest.approx(0.72, abs=0.005)


def test_measures_share_of_the_window_is_said_in_words():
  """#704's review: the window's share is said in words, off the constant
  (`SHARE_WORDS`: a share with no words fails the text's build)."""
  from pluggybot.perception import box
  assert f"at least {st.SHARE_WORDS[box.TOP_SHARE]} as much" in st.HANDS_VERBS["measure"].doc
  assert ("too little of a flat top within those 2 cm, or too little of it to read where it ends"
          in st.HANDS_VERBS["measure"].doc)


def test_measure_reads_the_top_under_its_point_alone_not_another_at_its_height():
  """#704: of the tops at the height read under the point, the one standing
  there -- another the same height 12 cm along is another top, and its far
  side is no end of this one."""
  other = (0.427, 0.453, 0.017, 0.043, 0.78, 0.806)
  ran = _fly('def a():\n    measure(0.44, 0.15)\n    t = read("object.top")\n'
             '    l = read("object.left")\n    r = read("object.right")\n',
             _sees([COUNTER, CUBE_BOARD, CUBE_ON_IT, other]))
  got = ran["locals"]
  assert got["t"] == pytest.approx(0.806, abs=0.004)
  assert (got["l"], got["r"]) == pytest.approx((0.163, 0.137), abs=0.006), got


def test_measure_where_its_camera_sees_too_little_at_the_point_reads_the_top_round_it():
  """#704: where too little of the picture stands within `MEASURE_AT_M` of
  the point -- here bare floor, under `box.FLOOR_M` -- it reads the top
  round it as it always did, the highest holding a quarter of the fullest,
  and `object.under` reads 0."""
  ran = _fly('def a():\n    measure(0.27, 0.1)\n    t = read("object.top")\n'
             '    u = read("object.under")\n', _sees([COUNTER, CUBE_BOARD, CUBE_ON_IT]))
  assert ran["locals"]["t"] == pytest.approx(0.72, abs=0.005) and ran["locals"]["u"] == 0.0
  assert ran["steps"][0]["under"] == 0.0
  # ...and a look that saw no top leaves `object.under` no reading, saying why
  ran = _fly('def a():\n    if not measure(2.5, 1.5):\n        pass\n    u = read("object.under")\n',
             _sees([COUNTER]))
  assert ran["steps"][-1]["reason"] == (
    "object.under has no reading: your last `measure` saw no flat top round (2.5, 1.5) from "
    "where you stood")


def test_measure_never_reads_its_windows_rim_as_where_a_top_ends():
  """#630: `measure` looks within `MEASURE_NEAR_M` of its point, and a top
  that runs on past that ends, in its points, at the window's rim -- from
  (0.9, 0) Luca's counter read `object.near` 0.453-0.456 however it
  stepped, and it crept on that toward the counter. An end that is the
  window's is no reading, and reading it says why; an end inside the
  window still reads, wherever the robot stands."""
  for pose in ((0.0, 0.0, 0.0), (2.0, 1.0, math.pi / 2)):
    ran = _fly('def a():\n    measure(0.9, 0)\n    t = read("object.top")\n'
               '    f = read("object.far")\n    n = read("object.near")\n',
               _sees([COUNTER], pose))
    got = ran["locals"]
    assert "n" not in got, f"the rim, read as where the top begins: {got.get('n')}"
    assert ran["steps"][-1]["reason"] == (
      "object.near has no reading: your last `measure` looked within 0.45 m of (0.9, 0), "
      "and the top it saw runs on past that toward you")
    assert (got["t"], got["f"]) == pytest.approx((0.72, 1.2), abs=0.01)
    assert ran["steps"][0]["ok"] and ran["steps"][0]["runsOn"] == ["near", "left", "right"]
  # ...measured nearer, its near end is in the window, and its far end is not
  ran = _fly('def a():\n    measure(0.5, 0)\n    n = read("object.near")\n'
             '    f = read("object.far")\n', _sees([COUNTER]))
  assert ran["locals"]["n"] == pytest.approx(0.3, abs=0.01)
  assert ran["steps"][-1]["reason"].endswith("runs on past that away from you")


def test_an_end_whose_tops_own_pixels_go_on_past_it_is_no_end(monkeypatch):
  """#636: walking out from an end's points, the picture shows more of the
  top past where the end reads (at the chest, the counter going on beside
  it, read a few cm short at 9 of 2,399 ends past the rim's check): the
  camera never saw it stop, so it is no end, and reading it says so.
  `box.past_end` tells it apart (`test_box.py`); here, the verb's branch."""
  from pluggybot.perception import box
  monkeypatch.setattr(box, "past_end", lambda *a, **k: {
    "lower": 0.0, "taller": 0.0, "cut": 0.0, "runs": 1.0, "reach": False, "near": False})
  ran = _fly('def a():\n    measure(0.55, 0)\n    n = read("object.near")\n', _sees([COUNTER]))
  assert "n" not in ran["locals"]
  assert ran["steps"][-1]["reason"] == ("object.near has no reading: your last `measure` saw the "
                                        "top run on past where it read its end toward you")
  assert "near" in ran["steps"][0]["runsOn"]


def test_measure_reads_no_end_its_picture_cut_and_one_it_saw_past():
  """#636: standing where it works at a counter whose front is 0.22-0.24 m
  ahead, the D435's picture meets the counter's height 0.26 m ahead, so the
  counter's points end at the picture's bottom edge: `object.near` read
  0.26 wherever it looked and however near it stood. The end the picture
  cut is no reading, and reading it says why; a top whose near face the
  camera sees reads it."""
  cut_off = (0.22, 1.2, -0.6, 0.6, 0.0, 0.72)
  source = ('def a():\n    measure(0.55, 0)\n    t = read("object.top")\n'
            '    x = read("object.near_taller")\n')
  for pose in ((0.0, 0.0, 0.0), (2.0, 1.0, math.pi / 2)):
    ran = _fly(source.replace("near_taller", "near"), _sees([cut_off], pose))
    assert ran["locals"]["t"] == pytest.approx(0.72, abs=0.005) and "x" not in ran["locals"]
    assert ran["steps"][-1]["reason"] == (
      "object.near has no reading: your last `measure` saw the top run off your depth "
      "camera's picture toward you")
    assert ran["steps"][0]["ok"] and ran["steps"][0]["unseen"] == ["near"]
    # ...its `_taller` reading says the same, for a read with no number has no other word
    ran = _fly(source, _sees([cut_off], pose))
    assert ran["steps"][-1]["reason"].startswith("object.near_taller has no reading: "
                                                 "your last `measure` saw the top run off")
  # ...and a top whose near face it sees reads it, nothing taller standing past it
  ran = _fly('def a():\n    measure(0.55, 0)\n    n = read("object.near")\n'
             '    x = read("object.near_taller")\n', _sees([COUNTER]))
  assert ran["locals"]["n"] == pytest.approx(0.3, abs=0.01) and ran["locals"]["x"] == 0
  assert "unseen" not in ran["steps"][0] and "taller" not in ran["steps"][0]


@pytest.mark.parametrize("saw, reads, taller", [
  ({"lower": 0.66, "cut": 0.34}, True, False),   # the counter's left end at the picture's corner
  ({"lower": 0.09, "taller": 0.465, "runs": 0.445}, True, True),   # beside the chest
  ({"cut": 0.6, "lower": 0.4}, False, False),
  ({"runs": 0.4, "lower": 0.35, "taller": 0.25}, False, False),
  ({"lower": 0.5, "cut": 0.5}, False, False),    # a tie is the cautious word's
  ({"lower": 0.5, "runs": 0.5}, False, False),
  ({"lower": 0.5, "taller": 0.5}, True, True),
])
def test_an_end_takes_the_walks_most_common_word(monkeypatch, saw, reads, taller):
  """#636: a top's end can be seen past along part of it and cut along the
  rest: what it reads is what most of its walks said, and a tie is the word
  that claims less (`steps.MEASURE_WORDS`) -- a fixed share let a right end
  read as one with nine in a hundred walks saying the top stopped there."""
  from pluggybot.perception import box
  monkeypatch.setattr(box, "past_end", lambda *a, **k: {
    "lower": 0.0, "taller": 0.0, "cut": 0.0, "runs": 0.0, "reach": False, "near": False, **saw})
  ran = _fly('def a():\n    measure(0.55, 0)\n    n = read("object.near")\n'
             '    x = read("object.near_taller")\n', _sees([COUNTER]))
  assert ("n" in ran["locals"]) is reads
  assert (ran["locals"].get("x", 0.0) == 1.0) is taller


def test_a_taller_thing_on_a_top_is_where_its_free_surface_ends_and_the_read_says_so():
  """#636, Ben's call: a taller thing standing on a top is the end of the
  top's free surface: it reads as that end -- its near edge where the top
  runs on behind it -- and the read says that is what it is, `object.*_taller`
  and the step's verdict both."""
  counter = (0.3, 1.0, -0.6, 0.6, 0.0, 0.72)
  against = (0.3, 1.0, -0.6, -0.1, 0.72, 1.05)
  source = ('def a():\n    measure(0.65, 0.3)\n    t = read("object.top")\n'
            '    r = read("object.right")\n    x = read("object.right_taller")\n'
            '    l = read("object.left_taller")\n')
  ran = _fly(source, _sees([counter, against]))
  assert ran["locals"]["t"] == pytest.approx(0.72, abs=0.005)
  assert ran["locals"]["r"] == pytest.approx(-0.1, abs=0.01)
  assert (ran["locals"]["x"], ran["locals"]["l"]) == (1.0, 0.0)
  assert ran["steps"][0]["taller"] == ["right"]
  # ...a taller thing that hides the top behind it: the end is where the camera lost it
  behind = (0.42, 0.72, -0.25, 0.1, 0.72, 1.05)
  ran = _fly('def a():\n    measure(0.75, 0.5)\n    r = read("object.right")\n'
             '    x = read("object.right_taller")\n', _sees([counter, behind]))
  assert ran["locals"]["x"] == 1.0 and 0.09 <= ran["locals"]["r"] <= 0.16
  assert ran["steps"][0]["taller"] == ["right"]
  # ...and no taller thing, no taller reading: the same top, its end seen past
  ran = _fly(source, _sees([(0.3, 1.0, -0.1, 0.6, 0.0, 0.72)]))
  assert ran["locals"]["r"] == pytest.approx(-0.1, abs=0.01)
  assert (ran["locals"]["x"], ran["locals"]["l"]) == (0.0, 0.0)
  assert "taller" not in ran["steps"][0]


def test_measure_looks_past_its_cameras_shadow_and_past_the_floor_it_cannot_reach():
  """#636: the D435's shadow is a band of nothing beside a near thing's
  image-left, tens of pixels wide: walked past, what stands behind it says
  the top ended there -- and a table's far edge across a room, the floor
  beyond it past the part's 3 m, reads where it does. Neither is unseen."""
  # a top standing left of the robot's middle: its left end's shadow, on the
  # floor beside it, is in the picture and the floor beyond it reads lower
  ran = _fly('def a():\n    measure(0.75, 0.25)\n    l = read("object.left")\n',
             _sees([(0.3, 1.2, -0.6, 0.55, 0.0, 0.72)]))
  assert ran["locals"]["l"] == pytest.approx(0.55, abs=0.015)
  assert "unseen" not in ran["steps"][0]
  # ...a table across the room: its far edge at 2.3 m, the floor beyond 3 m
  far_table = (1.6, 2.3, -0.5, 0.5, 0.0, 0.72)
  ran = _fly('def a():\n    measure(2.0, 0)\n    f = read("object.far")\n',
             _sees([far_table]))
  assert ran["locals"]["f"] == pytest.approx(2.3, abs=0.03)
  assert "unseen" not in ran["steps"][0]


def test_a_top_past_the_cameras_reach_has_no_end_that_way():
  """#636: a top's points also end at the part's reach, 3 m, and walked past
  there is nothing to see: an end whose points stand there is the camera's,
  and reading it says so."""
  long_low = (1.2, 6.0, -0.5, 0.5, 0.0, 0.3)
  ran = _fly('def a():\n    measure(2.8, 0)\n    f = read("object.far")\n', _sees([long_low]))
  assert "f" not in ran["locals"]
  assert ran["steps"][-1]["reason"] == (
    "object.far has no reading: your last `measure` saw the top run on past your depth "
    "camera's 3 m reach away from you")
  assert ran["steps"][0]["unseen"] == ["far"]


def test_a_top_nearer_than_the_camera_reads_has_no_end_that_way():
  """#636's review: a high top close under the camera ends, in its points,
  where the part's nearest reading does -- nearer, every pixel reads
  nothing, and a walk across them would say the top stopped there."""
  shelf = (0.0, 0.7, -0.5, 0.5, 0.0, 1.16)
  ran = _fly('def a():\n    measure(0.4, 0)\n    t = read("object.top")\n'
             '    n = read("object.near")\n', _sees([shelf]))
  assert ran["locals"]["t"] == pytest.approx(1.16, abs=0.005) and "n" not in ran["locals"]
  assert ran["steps"][-1]["reason"] == (
    "object.near has no reading: your last `measure` saw the top run on nearer than your depth "
    "camera reads, 0.17 m, toward you")
  assert "near" in ran["steps"][0]["unseen"]


def test_a_lower_surface_just_past_a_far_end_is_not_the_top_running_on():
  """#636's review: seen from far off, a surface 1.7 cm under a table's top
  and just past its far end lies inside the noise of a ray, 3 cm at 1.8 m,
  and passed for the top going on. But the ray's noise is along the ray: in
  height it is 3 mm, and the end stands."""
  ran = _fly('def a():\n    measure(1.6, 0)\n    f = read("object.far")\n'
             '    x = read("object.far_taller")\n',
             _sees([(1.3, 1.85, -0.5, 0.5, 0.0, 0.72), (1.9, 2.4, -0.6, 0.6, 0.0, 0.703)]))
  assert ran["locals"]["f"] == pytest.approx(1.85, abs=0.03), ran["steps"][-1]
  assert ran["locals"]["x"] == 0.0 and "far" not in ran["steps"][0].get("runsOn", ())


def test_measure_sees_no_top_in_the_floor_its_camera_lifts():
  """#630: the D435's noise lifts the floor's own points -- 6-9 mm at 1.3-
  1.6 m -- and a window of bare floor read as a flat top 1.2-2.6 cm up
  (Rowan's chest_diag: 0.0168 m, "garbage"). Under `box.FLOOR_M` is the
  floor's, and a real top over it still reads."""
  from pluggybot.perception import box
  for x, y in ((1.2, -0.9), (2.0, -1.5), (2.6, 0.0)):
    source = (f'def a():\n    k = 0\n    if measure({x:g}, {y:g}):\n        k = 1\n'
              '    t = read("object.top")\n')
    ran = _fly(source, _sees())
    assert not ran["steps"][0]["ok"], f"the floor read as a top at ({x}, {y})"
    assert ran["steps"][-1]["reason"] == (
      f"object.top has no reading: your last `measure` saw no flat top round ({x:g}, {y:g}) "
      "from where you stood")
    # ...and a box's top 0.10 m up still reads
    lid = (x - 0.15, x + 0.15, y - 0.15, y + 0.15, 0.0, 0.10)
    ran = _fly(source, _sees([lid]))
    assert ran["steps"][0]["ok"] and ran["locals"]["t"] > box.FLOOR_M
    assert ran["locals"]["t"] == pytest.approx(0.10, abs=0.02)


def test_measures_text_says_where_it_looks_and_what_is_the_floor():
  """#630: the window was in no text, so the rim read as a top's end and a
  robot could not tell. Its words are read off the constants."""
  from pluggybot.perception import box
  doc = st.HANDS_VERBS["measure"].doc
  assert f"within {st.MEASURE_NEAR_M:g} m of (x, y)" in doc
  assert f"past those {st.MEASURE_NEAR_M:g} m, off your camera's picture" in doc
  assert f"its range ({box.DEPTH_MIN_Z:g} to {st.MEASURE_REACH_M:g} m)" in doc
  assert "its end that way has no reading, and reading it says why" in doc
  assert "reads where the free top stops" in doc and "`object.near_taller`" in doc
  assert f"{box.FLOOR_M:g} m or more over the floor" in doc
  # ...and an `object.*` read before any `measure` names the sensor read
  ran = _fly('def a():\n    wait(0)\n    t = read("object.top")\n')
  assert ran["steps"][-1]["reason"] == "object.top has no reading: `measure` has not run"


def test_an_arm_without_step_has_no_step_to_call_read_or_be_told_of():
  """#493's stage B flies the hands' vocabulary without `step` (Ben,
  2026-10-21): told neither hand reached, 5 robots in 7 that had it walked
  away from a knob their left hand could reach. Gone, it is gone from the
  language, the readings and every word of the prompt."""
  facts = st.hand_facts(step=False)
  assert "step" not in facts.verbs and "reach" in facts.verbs
  assert not [s for s in facts.sensors if s.startswith("step.")]
  text = mp.system_prompt(facts)
  assert "step(" not in text and "step.dx" not in text and "`step`" not in text
  with pytest.raises(st.Refused):
    lang.compile_procedure('def a():\n    step(0.1)\n', facts)
  with pytest.raises(st.Refused):
    lang.compile_procedure('def a():\n    x = read("step.dx")\n', facts)
  assert "step" in st.hand_facts().verbs and "step.dx" in st.hand_facts().sensors


def test_a_world_that_names_no_verbs_is_told_its_vocabulary_and_no_step():
  """#669's review: the body asked `"step" in facts.verbs`, and facts that
  name no verbs -- None, every one of `VERBS` as `language` and
  `describe_vocabulary` read it, the walks and no hand's -- raised
  TypeError. Its vocabulary has no `step`, so it is told none: the walk
  sentence goes where the verbs it is told include `step`."""
  from dataclasses import replace
  facts = replace(st.hand_facts(step=False), verbs=None)
  text = mp.system_prompt(facts)
  assert "step" not in st.language(facts) and "drive_to(" in text and "move(" in text
  assert "step(" not in text and "`step`" not in text


class NotesMind(Mind):
  """A mind that answers what it is asked for: a procedure, or what it
  carries on (`notes_schema`)."""

  def __init__(self, *sources, notes="use the left hand", draft="def d():\n    wait(1)\n"):
    super().__init__(*sources)
    self.notes = list(notes) if isinstance(notes, list) else [notes]
    self.draft = draft

  def create(self, **kw):
    if "notes" in kw["output_config"]["format"]["schema"]["properties"]:
      self.asked.append(kw)
      notes = self.notes.pop(0) if len(self.notes) > 1 else self.notes[0]
      text = json.dumps({"think": "done", "notes": notes, "draft": self.draft})
      return NS(content=[NS(type="text", text=text)], usage=NS(input_tokens=50, output_tokens=20))
    return super().create(**kw)


def test_what_a_chest_ends_with_is_carried_and_shown_at_the_next():
  """Ben, 2026-10-18: what a person takes from a failed attempt. The mind
  writes its notes and a draft as a chest ends -- pass or fail -- its
  answer's cost counted on the chest's last row; the next chest opens
  with them."""
  mind = NotesMind('def a():\n    wait(1)\n')
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), ep.JOB.format(limit=30))
  rows = ep.practice_on(0, pr, 1, write_notes=True, picture=False, budget_s=30.0,
                        build=lambda t: stub_world(t))
  assert rows[-1]["carried"] == {"notes": "use the left hand", "draft": "def d():\n    wait(1)"}
  asked = mind.asked[-1]["messages"][-1]["content"]
  assert asked.startswith("THIS BOX IS DONE: none of your tries passed")
  assert rows[-1]["practice"]["calls"] == 2 and rows[-1]["tokens"] == 140 + 70
  # ...shown at the next chest's start, its own words
  mind2 = NotesMind('def b():\n    wait(1)\n')
  pr2 = mp.Practice(mind2, "a-mind", st.hand_facts(), ep.JOB.format(limit=30))
  rows2 = ep.practice_on(1, pr2, 1, carried=rows[-1]["carried"], picture=False, budget_s=30.0,
                         build=lambda t: stub_world(t))
  first = mind2.asked[0]["messages"][0]["content"]
  assert first.startswith("YOUR NOTES, written after your last box:\n\nuse the left hand")
  assert "YOUR DRAFT" in first and "def d():" in first and rows2[0]["carriedIn"]
  assert "carried" not in rows2[-1]
  # ...notes past the cap are asked for again, shorter, once -- cut, a smoke
  # run's lost what it meant to try next
  over = "x" * (mp.NOTES_CHARS + 50)
  again = NotesMind('def a():\n    wait(1)\n', notes=[over, "shorter"])
  pr3 = mp.Practice(again, "a-mind", st.hand_facts(), ep.JOB.format(limit=30))
  rows3 = ep.practice_on(0, pr3, 1, write_notes=True, picture=False, budget_s=30.0,
                         build=lambda t: stub_world(t))
  assert rows3[-1]["carried"]["notes"] == "shorter"
  assert again.asked[-1]["messages"][-1]["content"].startswith(
    f"Your notes are {len(over)} characters, past the {mp.NOTES_CHARS}")
  # ...and still past it, cut, and said so
  long = NotesMind('def a():\n    wait(1)\n', notes=over)
  pr4 = mp.Practice(long, "a-mind", st.hand_facts(), ep.JOB.format(limit=30))
  rows4 = ep.practice_on(0, pr4, 1, write_notes=True, picture=False, budget_s=30.0,
                         build=lambda t: stub_world(t))
  assert rows4[-1]["carried"]["notes"].endswith(f"[cut at {mp.NOTES_CHARS} characters]")


def test_the_practice_first_carries_the_notes_from_chest_to_chest():
  got = []

  def run_chest(k, kept, carried):
    got.append(dict(carried))
    rows = _chest(None)
    rows[-1]["carried"] = {"notes": f"after {k}", "draft": ""}
    return rows
  _, how = ep.acquire(run_chest, range(3), give_up_after=3)
  assert [g["notes"] for g in got] == ["", "after 0", "after 1"]
  assert how["carried"]["notes"] == "after 2"


# ---- the door, learned with no new help (#535) -------------------------------------


def stub_door_world(task):
  """A door's set-out on the stub body (`attempts.set_out`'s shape): the
  cupboard on a bare floor, its latch sensing every step."""
  from pluggybot.activity import door as dr
  from pluggybot.evaluation import attempts as at
  from test_lid import BARE
  spec = mujoco.MjSpec.from_string(BARE)
  dr.attach_cupboard(spec, dr.draw(task.chest), (0.0, 0.0), tags=False)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  body = StubBody(model, data)
  door = dr.Door(model, data, dr.draw(task.chest))
  body.step_hooks.append(lambda: door.sense(model, data))
  return at.World(task=task, model=model, data=data, body=body, chest=None,
                  start=(0.0, 0.0, 0.0), activity=door)


#: The lid's practice texts as #493 flew them: the door's practice may change
#: the job and the thing's name, and nothing of the lid's (#535).
LID_NOTES_ASK = """THIS BOX IS DONE: {how}. Your next box is another like it, and
you will start it as you started this one, with nothing of this
conversation but what you carry. Write what you will carry: "notes" -- what
worked, what did not, what you would try next, at most {cap} characters,
keeping what still holds from any notes you were given -- and "draft": the
procedure you would start the next box from, the whole of it, or "" for
none. A procedure that passed is in your library already."""
LID_SHOWN = ("YOUR LIBRARY\n\nProcedures you kept, each because the world graded a try of it a "
             "pass on a box like this one:\n\nopener -- passed box 7 on its try 2:\n"
             "def opener():\n    wait(1)\n\nYOUR NOTES, written after your last box:\n\nn\n\n\n"
             "YOUR DRAFT, the procedure you meant to start this box from (it never passed):\n\n"
             "def d():\n    wait(1)\n\nTHE JOB\n\n")


def _asked(mind) -> str:
  return "\n".join(m["content"] for kw in mind.asked for m in kw["messages"]
                   if m["role"] == "user" and isinstance(m["content"], str))


def test_the_door_is_practiced_on_its_own_job_and_nothing_else_changes():
  """#535's stage 2, the door learned with no new help: its practice is the
  lid's but for the job -- the door's text, its time limit and its grader
  -- and what the texts call the thing the robot stands at; the lid's
  texts are as #493 flew them, byte for byte."""
  from pluggybot.evaluation import attempts as at
  kept = [{"name": "opener", "source": "def opener():\n    wait(1)\n", "chest": 7, "attempt": 2}]
  carried = {"notes": "n", "draft": "def d():\n    wait(1)\n"}
  task = at.Task(chest=0, body="humanoid", mount="counter", grader="door")
  job = ep.job_for(task)
  mind = NotesMind('def a():\n    wait(1)\n')
  pr = mp.Practice(mind, "a-mind", st.hand_facts(), job, thing=ep.THINGS["door"])
  rows = ep.practice_on(0, pr, 1, kept=kept, carried=carried, write_notes=True, picture=False,
                        build=stub_door_world, job="door")
  # graded as a door, in its own time
  assert rows[0]["task"]["grader"] == "door" and rows[0]["run"]["budgetS"] == task.limit_s
  assert rows[0]["verdict"]["reason"].startswith("the door never opened")
  # every word the mind was sent names the cupboard, never the lid's box
  said = _asked(mind)
  assert "a cupboard like this one" in said and "passed cupboard 7 on its try 2" in said
  assert "your last cupboard" in said and "start this cupboard from" in said
  assert "THIS CUPBOARD IS DONE: none of your tries passed" in said
  assert not re.search(r"\b(box|lid|chest|knob)\b", said.lower())
  # the lid's, as they were
  lid = NotesMind('def a():\n    wait(1)\n')
  pr = mp.Practice(lid, "a-mind", st.hand_facts(), ep.JOB.format(limit=30))
  ep.practice_on(0, pr, 1, kept=kept, carried=carried, write_notes=True, picture=False,
                 budget_s=30.0, build=lambda t: stub_world(t))
  assert lid.asked[0]["messages"][0]["content"].startswith(LID_SHOWN)
  assert lid.asked[-1]["messages"][-1]["content"] == LID_NOTES_ASK.format(
    how="none of your tries passed", cap=mp.NOTES_CHARS)


def test_the_doors_job_is_its_graders_and_names_no_way_to_do_it():
  """Written before any mind flew it, as the lid's was: what stands there
  and the criteria as `challenge/door.py` judges them -- 50 deg at the call
  and the hold's end, nothing of the robot's on the door through the hold,
  in its own time -- and no word of how."""
  from pluggybot.challenge import door
  from pluggybot.evaluation import attempts as at
  task = at.Task(chest=0, body="humanoid", mount="counter", grader="door")
  job = ep.job_for(task)
  assert "cupboard" in job and "lever" in job and "26 mm" in job and "tag 55" in job
  assert f"at least {math.degrees(door.OPEN_RAD):.0f} degrees" in job and "both\ntimes" in job
  assert f"again\n{door.HOLD_S:.0f} s later" in job and f"{task.limit_s:.0f} s at most" in job
  for word in ("press", "latch", "pull", "push", "hinge", "grip", "swing", "turn"):
    assert not re.search(rf"\b{word}", job.lower()), word
  # its time limit is its own; the lid's, the drawer's and the cube's stay
  assert task.limit_s == at.JOB_LIMIT_S["door"] == 3 * at.DOOR_REFERENCE_S
  for grader in ("lid", "drawer", "place"):
    assert at.Task(chest=0, body="humanoid", mount="counter", grader=grader).limit_s == \
      3 * at.REFERENCE_S


#: The jobs as the robots are told them since #544, their templates' sha256:
#: every flight's prompt starts from one, so it changes only on purpose,
#: pinned again here.
JOB_SHA = {"lid": "ab4facadbd286f2e50d36f1fd47c6842b80953d40e5992dc7cc51a7886988b7d",
           "door": "e9e6e4821a092d14137683c9502cfcb0f8ce1b7b407d511f077074793dd49c67",
           "table": "92cd112ee170316c6667f29db651dab898a3e5cd384456dcb75da675fb7e6064"}
#: ...and what each job's fall sentence says ends however it does.
ENDS = {"lid": "lid", "door": "door", "table": "place"}


def test_every_job_tells_the_robot_a_fall_fails_the_try():
  """Ben, 2026-10-25 (#544): a fall fails the try, used or by accident, and
  the robot is told -- in every job a practice flies, over the try and the
  hold its grader reads (`lid.judged`), and never the old rule's lost time.
  The texts are pinned again, deliberately."""
  import hashlib
  from pluggybot.challenge import lid
  from pluggybot.evaluation import attempts as at
  assert set(JOB_SHA) == set(ep.JOBS)
  for grader, template in ep.JOBS.items():
    job = " ".join(ep.job_for(at.Task(chest=0, body="humanoid", mount="counter",
                                      grader=grader)).split())
    assert (f"If you fall during a try or in the {lid.HOLD_S:.0f} s after it, the try fails, "
            f"however the {ENDS[grader]} ends.") in job, grader
    assert "loses you the time" not in job, grader
    assert hashlib.sha256(template.encode()).hexdigest() == JOB_SHA[grader], grader


def test_a_verb_an_if_tests_is_read_and_the_procedure_goes_on():
  """Its failing is the test's answer, recorded and shown -- and a failed
  verb that no `if` tests still ends the procedure there."""
  body = _stub()
  body.out_of_reach = {"left"}
  facts = st.hand_facts()
  src = ('def a():\n    if not reach("left", 0.3, 0.2, 0.9):\n'
         '        reach("right", 0.3, -0.2, 0.9)\n    x = read("right.x")\n')
  ran = body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(src, facts),
                                            facts))
  assert ran["ok"] and "failedAt" not in ran and ran["locals"]["x"] == pytest.approx(0.3)
  left, right = ran["steps"]
  assert not left["ok"] and left["tested"] and right["ok"] and "tested" not in right
  text = mp.report_text(1, ran, {"ok": False, "reason": "no"}, 1.0, False, 1)
  assert "line 2 reach: FAILED, read by its `if`, and the procedure went on" in text
  assert "and ended." in text
  # ...a test that holds runs its body; and an untested failure still stops
  ran = body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(
    'def a():\n    if reach("right", 0.3, -0.2, 0.9):\n        wait(1)\n'
    '    reach("left", 0.3, 0.2, 0.9)\n    wait(2)\n', facts), facts))
  assert [s["verb"] for s in ran["steps"]] == ["reach", "wait", "reach"]
  assert ran["failedAt"] == 2 and not ran["ok"]
  # ...and the mind is told of it wherever it may write one: everywhere the
  # hands' vocabulary is (#525)
  assert "A verb may also stand alone as the test" in mp.system_prompt(facts)


def test_a_run_whose_last_call_is_a_test_that_read_false_reached_its_end_and_says_why():
  """#629: `completed` was the number of the last call that did what it
  said, so a run whose last call was a test that read false said "(1
  step)" in History, nothing of why, and its verdict "1/2 steps, stopped
  (error)" -- the served robots' runs of 82 calls read "2 steps" so, and
  they built theories on it. Its reason is said, and it reached its end."""
  from pluggybot import lifecycle as lc
  from pluggybot.economy import scoring
  body = _stub()
  body.out_of_reach = {"right"}
  facts = st.hand_facts()
  src = 'def a():\n    wait(1)\n    if reach("right", 0.3, -0.2, 0.9):\n        wait(1)\n'
  ran = body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(src, facts),
                                            facts))
  assert ran["ok"] and ran["completed"] == ran["total"] == 2 and ran["testsFalse"] == 1
  why = ran["steps"][-1]["reason"]
  assert "right" in why
  assert lc.procedure_outcome("a", ran) == [
    f"ran the procedure a to its end (2 steps; 1 test read false -- line 3, reach: {why})"]
  ok, _, said = scoring.eval_program(scoring.sample_program(None, None, {"procedure": ran}, {}))
  assert ok and said == "a: ran to its end, 2 steps; 1 test read false"


def test_a_carried_hand_may_turn_as_it_goes_written_as_a_reach_turns_it():
  """The reference's first lesson -- past 50 deg the hand turns as the lid
  does -- had no verb: `move_hand` kept the turn it began with. Given
  fingers and jaws as `reach` takes them, it turns the hand to them as it
  goes; left 0, the turn is kept; half a turn is refused. A pull takes no
  turn (#525): its turn is what what it holds gives it."""
  body = _stub()
  body.start_at(2.0, 1.0, math.pi / 2)
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n'
             '    move_hand("left", 0.3, 0.2, 1.0)\n'
             '    move_hand("left", 0.3, 0.2, 1.1, fx=1, jy=1)\n'
             '    move_hand("left", 0.3, 0.2, 1.15, fz=-1, jy=1)\n', body)
  assert ran["ok"]
  (s1, v1, t1), (s2, v2, t2) = body.turned
  assert (s1, v1, s2, v2) == ("left", "move_hand", "left", "move_hand")
  # the fingers ahead of the stance -- the world's +y, facing up the y axis
  # -- and then straight down: each the turn's third column, reversed
  assert np.allclose(-np.asarray(t1)[:, 2], [0.0, 1.0, 0.0], atol=1e-9)
  assert np.allclose(-np.asarray(t2)[:, 2], [0.0, 0.0, -1.0], atol=1e-9)
  ran = _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n'
             '    move_hand("left", 0.3, 0.2, 1.0, fx=1)\n', _stub())
  assert ran["steps"][-1]["reason"].startswith("give both ways")
  with pytest.raises(st.Refused):
    lang.compile_procedure('def a():\n    pull("left", 0, 0, 1, 10, 0.05, fz=-1, jy=1)\n',
                           st.hand_facts())


def test_the_humanoids_pull_hands_its_way_to_the_reach_in_the_stance_frame():
  """`Body.pull_routine` takes its way in the believed world frame; the
  reach's force move (`Reach.pull`) works in the stance frame, with the
  force, the distance, the speed and whether it gives as they were asked."""
  from pluggybot.evaluation import attempts as at
  world = at.set_out(at.Task(chest=0, body="humanoid", mount="counter"))
  try:
    body = world.body
    got = {}

    def pull(side, way, force, distance_m, speed=0.06, give=True, verb=False):
      got.update(side=side, way=np.asarray(way, dtype=float), force=force,
                 distance=distance_m, speed=speed, give=give)
      return False
    body.reach.out = lambda side: True
    body.reach.pull = pull
    yaw = body.stance[2]
    body.run(body.pull_routine("left", (math.cos(yaw), math.sin(yaw), 0.0), 12.0, 0.1,
                               speed=0.05, give=False))
    assert got["side"] == "left" and np.allclose(got["way"], [1.0, 0.0, 0.0], atol=1e-9)
    assert (got["force"], got["distance"], got["speed"], got["give"]) == (12.0, 0.1, 0.05, False)
    body.run(body.pull_routine("left", (0.0, 0.0, 2.0), 5.0, 0.2))
    assert np.allclose(got["way"], [0.0, 0.0, 1.0]) and got["give"] is True
  finally:
    world.close()


def test_a_path_is_its_points_carried_as_one_motion_each_point_turned_as_it_asks():
  """`via` adds a point and moves nothing; the next `move_hand` carries the
  hand through them all on its way to its own end in one move (the body's
  path, one posture: separate moves set the reference's own arc down on 2
  chests of 8), a point with no turn keeping the one before, and empties
  the path (#525 merged #493's `follow` into it)."""
  body = _stub()
  facts = st.hand_facts()
  src = ('def a():\n    reach("left", 0.3, 0.2, 0.9)\n'
         '    via("left", 0.3, 0.2, 0.95)\n'
         '    via("left", 0.35, 0.2, 1.0, fx=1, jy=1)\n'
         '    move_hand("left", 0.4, 0.2, 1.05)\n    x = read("left.x")\n')
  life = _Life(body)
  ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(src, facts), facts))
  assert ran["ok"] and ran["locals"]["x"] == pytest.approx(0.4)
  assert not life.paths.get("left") and ran["steps"][-1]["points"] == 2
  side, path, pos, turns = body.carried_paths[-1]
  assert side == "left" and len(path) == 2 and pos == pytest.approx((0.4, 0.2, 1.05))
  # the first point keeps the hand's own turn, the second takes the one
  # given, and the end the one before -- None, as `Reach.carry` reads it
  assert len(turns) == 3 and turns[0] is None and turns[1] is not None and turns[2] is None
  # ...a path with no turns keeps the hand's, and a move with no path is a line
  body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(
    'def a():\n    reach("left", 0.3, 0.2, 0.9)\n    via("left", 0.3, 0.2, 1.0)\n'
    '    move_hand("left", 0.3, 0.2, 1.1)\n', facts), facts))
  assert body.carried_paths[-1][3] is None and len(body.carried_paths[-1][1]) == 1
  body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(
    'def a():\n    reach("left", 0.3, 0.2, 0.9)\n    move_hand("left", 0.3, 0.2, 1.0)\n',
    facts), facts))
  assert body.carried_paths[-1][1] == []
  # ...and past the cap, it says so
  life = _Life(body)
  life.paths = {"left": [((0.0, 0.0, 0.0), None)] * st.MAX_VIA}
  ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(
    'def a():\n    via("left", 0.3, 0.2, 0.9)\n', facts), facts))
  assert f"a path holds {st.MAX_VIA} points at most" in ran["steps"][-1]["reason"]
  # ...and the mind is told of the maths and the path wherever there are hands
  prompt = mp.system_prompt(facts)
  assert "`sin(a)`, `cos(a)` (a in radians)" in prompt and "via(" in prompt
  assert "trigonometry." not in prompt and "follow(" not in prompt
