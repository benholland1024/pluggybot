"""A procedure's turn on the spot that is carried away ends (SimNotes, "A turn
that is carried away"): the rule on `HumanoidMission`'s own routines over a
fake that carries what they read, no world."""

import math
from types import SimpleNamespace as NS

import pytest

from pluggybot.evaluation.attempts import face_carried
from pluggybot.humanoid.mission import FACE_CARRIED_M, HumanoidMission

DT = 0.01


def _turning(at, start=(3.0, -2.0), rise=0.0):
  """A body that turns as it is told, its pelvis `at(k)` (x, y) from `start`
  by its own belief after k steps -- and nowhere near by the truth. With a
  `rise` it begins bowed on its standing legs, and its first step's hand-over
  brings the pelvis that far first, m."""
  m = NS(legs="stand" if rise else "walk",
         model=NS(opt=NS(timestep=DT)), data=NS(time=5.0), pose=(*start, 0.0), steps=0,
         FACING_TOLERANCE=HumanoidMission.FACING_TOLERANCE, face_turns=[],
         true_pose=lambda: pytest.fail("the truth was read"))

  def twist(vx, vy, w):
    m.steps, m.legs = m.steps + 1, "walk"
    dx, dy = at(m.steps)
    m.pose = (start[0] - rise + dx, start[1] + dy, m.pose[2] + w * DT)
    yield None
  m._twist_routine = twist
  m.face_routine = lambda *a, **kw: HumanoidMission.face_routine(m, *a, **kw)
  return m


def _ran(routine):
  try:
    while True:
      next(routine)
  except StopIteration as end:
    return end.value


@pytest.mark.parametrize("far, squared", [(FACE_CARRIED_M - 0.001, True), (FACE_CARRIED_M, False)])
def test_a_turn_carried_to_the_line_ends_and_one_just_under_it_goes_on(far, squared):
  m = _turning(lambda k: (-far, 0.0) if k >= 20 else (0.0, 0.0), start=(0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is squared
  assert (abs(m.pose[2] - 2.0) < m.FACING_TOLERANCE) is squared
  [turn] = m.face_turns
  assert turn["t"] == 5.0 and turn["m"] == pytest.approx(far)
  assert turn["ended"] == (None if squared else pytest.approx(far))
  if not squared:
    # ...on the step it was read, then stood still as any turn's end is
    assert m.steps == 20 + round(0.5 / DT)


def test_it_is_measured_straight_from_where_the_turn_began():
  """...never summed along the way, nor from the map's middle: feet that
  shuffle 5 cm out and back go metres and arrive."""
  m = _turning(lambda k: (0.05 * (k % 2), 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.steps * 0.05 > 2.0
  assert m.face_turns[0]["m"] == pytest.approx(0.05)


def test_the_way_up_out_of_a_bow_is_no_carry():
  """...the hand-over comes inside the first step, and the turn is measured
  from after it: 16 cm up and 4 cm of turn is a turn made, 4 cm out; 16 cm up
  and the line's own is ended."""
  m = _turning(lambda k: (-0.04, 0.0) if k >= 20 else (0.0, 0.0), rise=0.16)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns == [{"t": 5.0, "m": pytest.approx(0.04), "ended": None}]
  m = _turning(lambda k: (FACE_CARRIED_M + 0.001, 0.0) if k >= 20 else (0.0, 0.0), rise=0.16)
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False
  assert m.steps == 20 + round(0.5 / DT)


def test_a_turn_carried_sideways_ends_too():
  m = _turning(lambda k: (0.0, -FACE_CARRIED_M - 0.001) if k >= 20 else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is False


def test_the_heading_is_asked_before_the_line():
  """...a turn past the line on the very step it squares up was made."""
  m = _turning(lambda k: (0.0, 0.0))
  _ran(HumanoidMission.face_routine(m, 2.0))
  square = m.steps - round(0.5 / DT)
  m = _turning(lambda k: (0.3, 0.0) if k >= square else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.steps == square + round(0.5 / DT) and m.face_turns[0]["ended"] is None


def test_a_row_tells_the_furthest_a_turn_went_not_where_it_ended():
  m = _turning(lambda k: (0.1, 0.0) if k == 20 else (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 2.0)) is True
  assert m.face_turns[0]["m"] == pytest.approx(0.1)


def test_a_turn_already_square_is_not_ended_by_where_it_stands_still():
  """...carried as it stands after its heading is reached: the turn was made,
  and how far it went is told."""
  m = _turning(lambda k: (0.3, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, 0.0)) is True
  assert m.face_turns == [{"t": 5.0, "m": pytest.approx(0.3), "ended": None}]


def test_the_loops_own_turns_are_not_bound():
  """A charge's, a place's: `face_routine`, told to nobody."""
  m = _turning(lambda k: (0.4, 0.0))
  assert _ran(HumanoidMission.face_routine(m, 2.0)) is True
  assert m.face_turns == []


def test_the_verb_alone_asks_it_and_answers_as_a_turn_that_did_not_arrive():
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.procedure import steps
  m = _turning(lambda k: (0.4, 0.0))
  m.verb_face_routine = lambda heading: HumanoidMission.verb_face_routine(m, heading)
  body = object.__new__(HumanoidBody)
  body.mission = m
  # ...the body's own turn (what the loop, a charge and a place call), then the verb's
  assert _ran(body.face_routine(2.0)) is True and m.face_turns == []
  m.pose = (3.0, -2.0, 0.0)
  life = NS(body=body)
  with pytest.MonkeyPatch.context() as mp:
    mp.setattr(steps, "_arm_out", lambda life, what: None)
    mp.setattr(steps, "_carried", lambda life: {})
    said = _ran(steps._face(life, {"heading": 2.0}))
  assert said == {"ok": False,
                  "reason": "did not square up to heading 2.00 rad within its time"}
  assert len(m.face_turns) == 1


def test_nothing_but_the_verb_asks_for_the_bound_turn():
  """...a `step`'s turn, a charge's, a place's among them: every call in the
  source, by the function it is in."""
  import ast
  from pathlib import Path
  import pluggybot
  calls = []
  for path in sorted(Path(pluggybot.__file__).parent.rglob("*.py")):
    for fn in ast.walk(ast.parse(path.read_text())):
      if isinstance(fn, ast.FunctionDef):
        calls += [(path.name, fn.name) for c in ast.walk(fn) if isinstance(c, ast.Call)
                  and getattr(c.func, "attr", None) == "verb_face_routine"]
  # ...and the body's own handing on to its mission
  assert calls == [("body.py", "verb_face_routine"), ("steps.py", "_face")]


def test_a_row_says_how_far_in_every_flight_and_which_were_ended_only_where_one_was():
  assert face_carried(()) == {"faceCarried": {"turns": 0, "m": 0.0}}
  went = [{"t": 1.0, "m": 0.05, "ended": None}, {"t": 2.0, "m": 0.143, "ended": None}]
  assert face_carried(went) == {"faceCarried": {"turns": 2, "m": 0.143}}
  went.append({"t": 3.0, "m": 0.19, "ended": 0.1812})
  assert face_carried(went) == {"faceCarried": {"turns": 3, "m": 0.19},
                                "faceStopped": [[3.0, 0.1812]]}


def test_the_belief_is_what_is_read():
  """...a turn on a belief that goes nowhere goes on, whatever the body does
  (`_turning`'s truth fails the test if it is asked)."""
  m = _turning(lambda k: (0.0, 0.0))
  assert _ran(HumanoidMission.verb_face_routine(m, -math.pi / 2)) is True
  assert m.face_turns[0]["m"] == 0.0
