"""With no LIDAR the building's walls are remembered from stand to stand, and
say how far the believed place has gone off since each was first read (#837;
`mapping.facehold.KnownWalls`, `HumanoidMission.settle_place`): paid whole at
the day loop's pass, never while a program runs. The rule by runs made by hand
and a direct call; its wiring on one body on a bare floor whose looks are made
up; the loop's part on the stub. docs/SimNotes.md, "The walls it remembers"."""
import json
import math
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot import continuation
from pluggybot.body import RackPose, StubBody
from pluggybot.humanoid import mission as hmm
from pluggybot.lifecycle import HUMANOID_HOME, world_config, world_facts
from pluggybot.mapping import facehold as H
from pluggybot.mapping import placing
from pluggybot.mapping import walls as W
from pluggybot.mission.errand import programmed_errand
from pluggybot.perception.depth import DepthFrame
from pluggybot.procedure.steps import Program, Step, compile_program
from test_body import stub_life
from test_face_hold import _run
from test_wall_heading import _body

HERE = (0.0, 0.0, 0.0)


def _looks(k, *runs, at=HERE, axis=0.0, n=H.LOOKS):
  """`n` looks at these runs from the believed `at`: what the last one's spoke."""
  for _ in range(n):
    spoke = k.see(runs, at, axis)
  return spoke


def _known(*runs, at=HERE):
  """Walls learnt from these in one stand, and that stand over."""
  k = H.KnownWalls()
  assert _looks(k, *runs, at=at) == []
  k.stand()
  return k


def _points(k):
  return [(int(w[0]), pytest.approx(w[1], abs=1e-9), pytest.approx(w[2], abs=1e-9)) for w in k.walls]


# ---- learnt ------------------------------------------------------------------


def test_a_wall_is_learnt_from_three_looks_of_one_stand():
  k = H.KnownWalls()
  for far in (1.00, 1.02):
    k.see([_run(far)], HERE, 0.0)
  assert k.walls == []
  k.stand()                                   # ...a step: the two are forgotten
  for far in (1.00, 1.02):
    k.see([_run(far)], HERE, 0.0)
  assert k.walls == []
  k.see([_run(1.01)], HERE, 0.0)
  assert _points(k) == [(0, 1.01, 0.0)] and k.fresh == [], "their mean, and no look of it left over"
  assert k.walls[0][3:] == [pytest.approx(-0.6), pytest.approx(0.6)], "as far along as it was seen"


def test_it_reaches_as_far_as_any_look_that_taught_it_saw():
  """Something stands before the one end of it, then the other."""
  k = H.KnownWalls()
  for along in (0.0, 0.3, -0.6):
    k.see([_run(1.0, along=along)], HERE, 0.0)
  _, x, y, low, high = k.walls[0]
  assert (x, y) == (pytest.approx(1.0), pytest.approx(-0.1))
  assert (y + low, y + high) == (pytest.approx(-1.2), pytest.approx(0.9))


def test_two_walls_that_meet_are_learnt_apart():
  """The line of the one runs through the middle of the other."""
  k = H.KnownWalls()
  _looks(k, _run(3.0, along=2.0, length=3.0), _run(2.0, way=90.0))
  assert _points(k) == [(0, 3.0, 2.0), (1, 0.0, 2.0)]


@pytest.mark.parametrize("length, learnt", [(0.95, False), (1.0, True)])
def test_only_a_run_of_a_metre_teaches_one(length, learnt):
  """The stock cart moves and has a side of 0.80 m, which is read as a wall."""
  k = H.KnownWalls()
  _looks(k, _run(1.0, length=length), n=10)
  assert bool(k.walls) is learnt


def test_looks_that_do_not_agree_teach_nothing():
  k = H.KnownWalls()
  for far in (1.00, 1.04, 1.08, 1.12):
    k.see([_run(far)], HERE, 0.0)
  assert k.walls == [] and len(k.fresh) == 4


def test_no_run_whose_near_end_is_far_along_it_nor_one_askew_to_the_building_is_read():
  """The stand's own reading (`END_M`, `SAME_RAD`)."""
  k = H.KnownWalls()
  _looks(k, _run(1.0, along=1.25), _run(1.5, way=5.0), _run(0.8, way=45.0))
  assert k.walls == []
  _looks(k, _run(1.0, along=1.15), _run(1.5, way=93.0))
  assert [w[0] for w in k.walls] == [0, 1]


def test_forty_are_remembered_and_one_past_them_is_not_waited_for():
  """A robot that lives for weeks must not gather them; nor may the forty-first
  in view keep those known from speaking."""
  k = H.KnownWalls()
  for n in range(45):
    _looks(k, _run(1.0 + 0.5 * n))
  assert len(k.walls) == 40 and k.fresh == []
  _looks(k, _run(1.0), _run(99.0), at=(0.05, 0.0, 0.0))
  assert k.pay(0.0) == (pytest.approx(-0.05), 0.0)


# ---- known again, said and paid ------------------------------------------------


def test_what_a_wall_says_is_paid_whole_once_three_looks_have_said_it():
  """The belief 5 cm too far on: the wall, a metre off still, stands 5 cm past
  where it did."""
  k, at = _known(_run(1.0)), (0.05, 0.0, 0.0)
  _looks(k, _run(1.0), at=at, n=2)
  assert k.pay(0.0) == (0.0, 0.0)
  assert _looks(k, _run(1.0), at=at, n=1) == [(0, pytest.approx(0.05), [k.walls[0]])]
  assert k.pay(0.0) == (pytest.approx(-0.05), 0.0) and k.paid == [(0, pytest.approx(-0.05))]
  assert k.pay(0.0) == (0.0, 0.0) and k.paid == [], "once"


@pytest.mark.parametrize("off, paid", [(0.14, True), (-0.14, True), (0.16, False), (-0.16, False)])
def test_fifteen_centimetres_is_the_most_a_wall_is_known_again_within(off, paid):
  """...and a run further off it than that is neither it nor a new wall: its way
  is silent till the next pass, whatever the looks after it say."""
  k = _known(_run(1.0))
  _looks(k, _run(1.0), at=(off, 0.0, 0.0))
  if paid:
    assert k.pay(0.0) == (pytest.approx(-off), 0.0)
    return
  _looks(k, _run(1.0), at=(0.05, 0.0, 0.0))
  assert k.pay(0.0) == (0.0, 0.0) and len(k.walls) == 1
  _looks(k, _run(1.0), at=(0.05, 0.0, 0.0))
  assert k.pay(0.0) == (pytest.approx(-0.05), 0.0), "the pass ended its silence"


@pytest.mark.parametrize("before, learnt", [(0.29, False), (0.31, True), (0.6, True)])
def test_past_twice_that_it_is_a_wall_of_its_own(before, learnt):
  """A counter's front before the wall behind it: 0.6 m in the storeroom, and
  0.28 at the restaurant's pass counter, where it silences their way."""
  k = _known(_run(1.6))
  _looks(k, _run(1.6 - before))
  assert [w[1] for w in k.walls] == [pytest.approx(1.6), pytest.approx(1.6 - before)][:1 + learnt]
  assert k.said[0][2] is learnt


def test_the_buildings_two_ways_are_told_and_paid_apart():
  ahead, left = _run(1.0), _run(0.8, way=90.0)
  k = _known(ahead, left)
  _looks(k, ahead, left, at=(0.05, -0.08, 0.0))
  assert k.pay(0.0) == (pytest.approx(-0.05), pytest.approx(0.08))
  assert k.paid == [(0, pytest.approx(-0.05)), (1, pytest.approx(0.08))]
  # ...one of them silent, the other is paid
  _looks(k, ahead, left, at=(0.2, -0.08, 0.0))
  assert k.pay(0.0) == (0.0, pytest.approx(0.08))


def test_it_is_known_by_the_way_it_lies_from_the_robot():
  """Both faces of one wall, from the room at either side of it."""
  k = _known(_run(1.0))
  _looks(k, _run(1.0, way=180.0), at=(2.05, 0.0, 0.0))
  assert [w[0] for w in k.walls] == [0, 2] and k.pay(0.0) == (0.0, 0.0)


@pytest.mark.parametrize("apart, paid", [(0.05, 0.0), (0.028, -0.014)])
def test_two_walls_of_one_way_that_disagree_say_nothing(apart, paid):
  """One of the two was moved, and nobody knows which; within `AGREE_M` their
  mean is paid."""
  k = _known(_run(1.6), _run(1.0))
  _looks(k, _run(1.6), _run(1.0 + apart))
  assert k.pay(0.0) == (pytest.approx(paid), 0.0)


@pytest.mark.parametrize("first, second", [(1.0, 1.2), (1.2, 1.0)])
def test_a_run_that_could_be_either_of_two_walls_says_nothing(first, second):
  """A wall with a step in it, the run 8 cm off the one and 12 off the other."""
  k = _known(_run(first, along=-1.0), _run(second, along=1.0))
  assert len(k.walls) == 2
  _looks(k, _run(1.08, length=2.4))
  assert k.pay(0.0) == (0.0, 0.0)


def test_a_way_silenced_is_heard_again_three_looks_after_the_pass():
  """...and by nothing it read in its silence, the known wall alone or not."""
  k, at = _known(_run(1.6)), (0.06, 0.0, 0.0)
  _looks(k, _run(1.6), _run(1.32), at=at, n=1)
  _looks(k, _run(1.6), at=at)
  assert k.pay(0.0) == k.pay(0.0) == (0.0, 0.0)
  _looks(k, _run(1.6), at=at, n=2)
  assert k.pay(0.0) == (0.0, 0.0)
  _looks(k, _run(1.6), at=at, n=1)
  assert k.pay(0.0) == (pytest.approx(-0.06), 0.0)


@pytest.mark.parametrize("side", [1, -1])
def test_a_run_is_a_known_walls_only_beside_the_stretch_of_it_seen(side):
  """Another wall past either end of it, 5 cm out of line with the first: no
  word of that one."""
  k = _known(_run(1.0))
  further = _run(1.0, length=0.8)
  _looks(k, further, at=(0.05, 1.35 * side, 0.0))   # ...its near end 0.95 along, the first seen to 0.6
  assert k.pay(0.0) == (0.0, 0.0)
  _looks(k, further, at=(0.05, 1.25 * side, 0.0))   # ...and 0.85, which is the first's
  assert k.pay(0.0) == (pytest.approx(-0.05), 0.0)
  assert sorted(k.walls[0][3:], key=abs) == [pytest.approx(-0.6 * side), pytest.approx(1.65 * side)], (
    "and what it was seen to reach goes on")


def test_beside_a_wall_it_does_not_know_a_known_one_waits_till_it_is():
  """...and that one is kept where the known one has it, not where the belief
  does. ⚠ Both in a stand's FIRST looks, nothing said yet: kept 6 cm off, the
  two disagreed from then on and that way was silent for good; and a later
  stand that saw the new one alone moved a belief that was right by 6 cm."""
  k, at = _known(_run(1.6)), (0.06, 0.0, 0.0)
  both = _run(1.6), _run(1.0)
  _looks(k, *both, at=at)
  assert k.pay(0.0) == (0.0, 0.0), "three looks, and it waited"
  assert _points(k) == [(0, 1.6, 0.0), (0, 1.0, 0.0)]
  _looks(k, *both, at=at)
  assert k.pay(0.0) == (pytest.approx(-0.06), 0.0)
  k.stand()
  _looks(k, _run(1.0))
  assert k.pay(0.0) == (0.0, 0.0)
  # ...a run too short to teach one is not waited for
  _looks(k, _run(1.6), _run(0.5, length=0.9), at=at)
  assert k.pay(0.0) == (pytest.approx(-0.06), 0.0)


@pytest.mark.parametrize("looks", ["BBBBBB", "BBNNNN", "KKBNNNN", "NNBBNN", "NNBNBNN", "2KKK7BBNNN", "KKKNNNN",
                                   "ONNNKNNN", "OPNNNKNNN", "OKPNNN", "OKNNN", "KKKONNNBNN"])
def test_the_new_one_is_kept_right_whichever_of_the_two_a_look_sees(looks):
  """K the known wall alone, N the new one alone, B both, O the known one and a
  face 28 cm before it, which silences their way; P the loop's pass; a digit: the
  belief is that many cm off from there on (6 to begin with). The wall behind a
  counter drops under 0.8 m of a turning body's view, and is gone for looks on
  end. ⚠ A way silenced learns nothing new until a wall known has said again what
  it owes, the pass between them or not, nor a restart. ⚠ Not of the new one
  learnt before the known one is seen at all: nothing says then what that way
  owes."""
  k, off = _known(_run(1.6)), 0.06
  for q in looks:
    k.restore_kept(json.loads(json.dumps(k.kept_state())))
    if q.isdigit():
      off = int(q) / 100.0
    elif q == "P":
      assert k.pay(0.0) == (0.0, 0.0)
    else:
      k.see([_run(1.6)] * (q in "KBO") + [_run(1.0)] * (q in "NB") + [_run(1.32)] * (q == "O"), (off, 0.0, 0.0), 0.0)
  k.pay(0.0)
  k.stand()
  assert _points(k) == [(0, 1.6, 0.0), (0, 1.0, 0.0)]
  _looks(k, _run(1.0))
  assert k.pay(0.0) == (0.0, 0.0), "a belief that is right is not moved by it"


def test_two_that_disagree_teach_nothing_new_until_one_of_them_is_read_alone():
  """One of the two was moved by 5 cm: what their way owes nobody knows."""
  k, at = _known(_run(1.6), _run(1.0)), (0.06, 0.0, 0.0)
  _looks(k, _run(1.6), _run(1.05), at=at, n=1)
  _looks(k, _run(2.2), at=at)
  assert k.pay(0.0) == (0.0, 0.0) and len(k.walls) == 2
  _looks(k, _run(1.6), at=at, n=1)
  _looks(k, _run(2.2), at=at)
  assert _points(k)[2:] == [(0, 2.2, 0.0)]


@pytest.mark.parametrize("off, learnt", [(4.9, False), (5.1, True)])
@pytest.mark.parametrize("stands", [((1.0,), (1.0, 1.28)), ((1.0, 1.28), (1.28,))], ids=["front, end", "end, beside"])
def test_a_silence_is_left_behind_in_another_room(stands, off, learnt):
  """The restaurant's pass counter stands 28 cm before its wall: a robot that
  stood before it and then at its end, where both are in view, or there first
  and then beside it, leaves with that way silenced. ⚠ Another room's walls are
  learnt all the same, as the belief has them: the storeroom's two of that way
  were not, 10 m on, until a station. Within 5 m of either none is."""
  k = H.KnownWalls()
  for seen in stands:
    _looks(k, *(_run(far) for far in seen))
    k.stand()
  assert k.pay(0.0) == (0.0, 0.0) and k.said[0][0] is None
  known, (x, y) = len(k.walls), (1.0 - 0.6 * off, 0.8 * off)      # `off` from the front, further from its wall
  _looks(k, _run(0.8, way=90.0), at=(x, y, 0.0))                  # ...a wall known there, of the other way
  _looks(k, _run(1.0), at=(x, y, 0.0))
  assert _points(k)[known + 1:] == [(0, x + 1.0, y)][:learnt]
  _looks(k, _run(1.0), at=(x + 0.05, y, 0.0))
  assert k.pay(0.0) == (pytest.approx(-0.05 * learnt), 0.0), "and it says what is lost there"


def test_a_wall_met_after_another_has_spoken_is_kept_less_what_that_said():
  """The known one out of view by then, its word not yet paid."""
  k, at = _known(_run(1.6), _run(0.8, way=90.0)), (0.06, -0.04, 0.0)
  _looks(k, _run(1.6), _run(0.8, way=90.0), at=at)
  _looks(k, _run(1.0), _run(2.0, way=90.0), at=at)
  assert _points(k)[2:] == [(0, 1.0, -0.04), (1, 0.06, 2.0)]


def test_a_gap_that_jumps_begins_its_three_looks_again():
  """Its feet slid in the stand: what it says from there on counts."""
  k = _known(_run(1.0))
  _looks(k, _run(1.0), at=(0.03, 0.0, 0.0), n=2)
  _looks(k, _run(1.0), at=(0.08, 0.0, 0.0), n=2)
  assert k.pay(0.0) == (0.0, 0.0)
  _looks(k, _run(1.0), at=(0.08, 0.0, 0.0), n=1)
  assert k.pay(0.0) == (pytest.approx(-0.08), 0.0)
  # ...and by less than that, a third of it a look
  _looks(k, _run(1.0), at=(0.03, 0.0, 0.0))
  _looks(k, _run(1.0), at=(0.045, 0.0, 0.0), n=1)
  assert k.pay(0.0) == (pytest.approx(-0.035), 0.0)


def test_a_pass_a_look_pays_it_all_the_same_and_never_under_a_centimetre():
  """An idle loop passes faster than three looks: what it does not pay stays
  said, or a gap would never be."""
  k, paid = _known(_run(1.0)), []
  for _ in range(4):
    k.see([_run(1.0)], (0.05, 0.0, 0.0), 0.0)
    paid.append(round(k.pay(0.0)[0], 6))
  assert paid == [0.0, 0.0, -0.05, 0.0]
  k.said.clear()
  for _ in range(50):
    k.see([_run(1.0)], (0.009, 0.0, 0.0), 0.0)
    assert k.pay(0.0) == (0.0, 0.0)


def test_what_it_said_outlives_the_stand_it_was_said_in():
  """The pass comes after the program's steps and walks."""
  k = _known(_run(1.0))
  _looks(k, _run(1.0), at=(0.05, 0.0, 0.0))
  k.stand()
  k.see([], (7.0, 3.0, 1.0), 0.0)
  assert k.pay(0.0) == (pytest.approx(-0.05), 0.0)


# ---- by the building's axes ----------------------------------------------------


def test_it_is_told_along_the_buildings_own_ways_whatever_the_robot_faces():
  """A building 20 deg askew to the believed world, its walls read from two
  spots, the robot facing another way at each; the belief is off by (4, -7) cm."""
  askew, off = math.radians(20.0), (0.04, -0.07)
  u, v = (math.cos(askew), math.sin(askew)), (-math.sin(askew), math.cos(askew))

  def walls_from(x, y, facing):
    """The walls 3 m out along each way, as seen from the TRUE (x, y)."""
    way = math.degrees(askew - facing)
    return (_run(3.0 - x * u[0] - y * u[1], way=way, length=1.4),
            _run(3.0 - x * v[0] - y * v[1], way=way + 90.0, length=1.4))
  k = H.KnownWalls()
  _looks(k, *walls_from(1.0, 1.5, 0.3), at=(1.0, 1.5, 0.3), axis=askew)
  assert [w[0] for w in k.walls] == [0, 1]
  k.stand()
  _looks(k, *walls_from(1.3, 1.2, 1.1), at=(1.3 + off[0], 1.2 + off[1], 1.1), axis=askew)
  assert k.pay(askew) == (pytest.approx(-off[0]), pytest.approx(-off[1]))


def test_in_an_askew_building_too_a_new_one_is_kept_less_what_its_way_owes():
  """30 deg askew to the believed world, which is off by (6, -4) cm along the
  building's two ways: of each way one wall known, and one not."""
  askew = math.radians(30.0)
  u, v = (math.cos(askew), math.sin(askew)), (-math.sin(askew), math.cos(askew))
  k = H.KnownWalls()
  _looks(k, _run(1.6, way=30.0), _run(1.5, way=120.0), axis=askew)
  k.stand()
  _looks(k, _run(1.6, way=30.0), _run(1.0, way=30.0), _run(1.5, way=120.0), _run(0.9, way=120.0),
         at=(0.06 * u[0] - 0.04 * v[0], 0.06 * u[1] - 0.04 * v[1], 0.0), axis=askew)
  assert [w[0] for w in k.walls] == [0, 1, 0, 1]
  across = [w[1] * d[0] + w[2] * d[1] for w, d in zip(k.walls[2:], (u, v))]
  assert across == [pytest.approx(1.0), pytest.approx(0.9)]


def test_the_axes_learnt_a_little_further_move_no_wall_far_out():
  """0.1 deg of them is 5 cm at the storeroom, 27 m from the world's origin: a
  wall is a point beside the robot, never its distance from there."""
  out = (20.0, -18.0, 0.0)
  k = _known(_run(1.0), _run(0.8, way=90.0), at=out)
  _looks(k, _run(1.0), _run(0.8, way=90.0), at=out, axis=math.radians(0.1))
  assert k.pay(math.radians(0.1)) == (0.0, 0.0)
  assert all(abs(k.said[way][0]) < 2e-3 and k.said[way][1] == H.LOOKS for way in (0, 1))


# ---- lost, forgotten and kept ----------------------------------------------------


def test_after_a_fall_it_learns_says_and_pays_nothing_until_it_is_cleared():
  k = _known(_run(1.0))
  _looks(k, _run(1.0), at=(0.05, 0.0, 0.0))
  k.fell = True
  assert k.pay(0.0) == (0.0, 0.0), "nor what was said before it"
  assert _looks(k, _run(1.0), _run(0.8, way=90.0), at=(0.05, 0.0, 0.0)) == []
  assert k.pay(0.0) == (0.0, 0.0) and len(k.walls) == 1
  # ...nor after a restart
  back = H.KnownWalls()
  back.restore_kept(json.loads(json.dumps(k.kept_state())))
  assert _looks(back, _run(1.0)) == [] and back.fell
  k.clear()
  assert k.kept_state() == H.KnownWalls().kept_state()
  _looks(k, _run(1.0))
  assert len(k.walls) == 1


def test_a_save_in_the_middle_of_a_stand_goes_on_as_if_none_was_taken():
  """At every look of a stand that learns one wall beside another, hears both,
  and is paid."""
  shown = [(_run(1.6), _run(1.0))] * 7 + [(_run(1.6),)] * 2
  for cut in range(len(shown)):
    k, back = _known(_run(1.6)), H.KnownWalls()
    ends = []
    for n, runs in enumerate(shown):
      k.see(runs, (0.06, 0.0, 0.0), 0.0)
      if n == cut:
        back.restore_kept(json.loads(json.dumps(k.kept_state())))
      elif n > cut:
        back.see(runs, (0.06, 0.0, 0.0), 0.0)
    for one in (k, back):
      ends.append((one.pay(0.0), one.paid, one.kept_state()))
    assert ends[0] == ends[1] and ends[0][0][0] == pytest.approx(-0.06), cut


# ---- on the body -----------------------------------------------------------------


@pytest.fixture(scope="module")
def cams():
  return _body("cameras")


@pytest.fixture
def stood(cams, monkeypatch):
  """Its mission at (0, 0), the building's axes taught and no wall known, and
  what its looks read made up: `look(t, runs)` is its next step at `t`, off a
  frame that holds them; `walks(x, t)`: its legs counted `x` m more than it
  went, by the step asked at `t`."""
  mi, was = cams.mission, float(cams.mission.data.time)
  cams.start_at(*HERE)
  mi.walls.x[0], mi.walls.taught = 0.0, True
  mi.odo.corrected[:] = 0.0
  blank, seen = DepthFrame(z=np.zeros((1, 1)), points=np.zeros((1, 3)), self_fraction=0.0), []
  for name, value in (("placing", None), ("last_motion_t", 0.0), ("hung_by", np.zeros(2)), ("walls_paid", []),
                      ("_frame", blank), ("_frame_t", -math.inf),
                      ("_walls_turn", lambda points, stands=False: NS(runs=list(seen)))):
    monkeypatch.setattr(mi, name, value)
  mi.face_hold.restore_kept(None)
  mi.known_walls.restore_kept(None)

  def look(t, *runs):
    seen[:] = runs
    mi._frame_t = mi.data.time = float(t)
    mi._hold_step()

  def walks(x, t):
    mi.odo.x += x
    mi.last_motion_t = float(t)
  yield NS(body=cams, mi=mi, known=mi.known_walls, hold=mi.face_hold, look=look, walks=walks)
  mi.data.time, mi.legs = was, "stand"
  cams.start_at(*HERE)


def _off_by(s, x=0.05):
  """A wall known, and a later stand that has said for three looks that its
  legs have counted `x` too much since."""
  for t in (10.0, 11.0, 12.0):
    s.look(t, _run(1.0))
  s.walks(x, 20.0)
  for t in (21.0, 22.0, 23.0, 24.0):
    s.look(t, _run(1.0))


def test_what_is_owed_moves_nothing_until_the_pass_that_pays_it(stood):
  _off_by(stood)
  mi, events = stood.mi, len(stood.mi.belief_events)
  assert mi.pose == (pytest.approx(0.05), 0.0, 0.0) and stood.hold.faces, "the premise"
  stood.body.settle_place()
  assert mi.pose == (pytest.approx(0.0, abs=1e-9), 0.0, 0.0)
  assert float(mi.odo.corrected[0]) == pytest.approx(-0.05), "a correction, which its legs never walked"
  assert stood.hold.faces == [] and stood.hold.stand is None, "the stand's hold begins again there"
  # ...and who reads the flight is told, by which wall and how far
  by = [{"wall": "+x", "at": [1.0, 0.0], "cm": -5.0}]
  assert stood.body.walls_paid == [{"t": 24.0, "by": by}]
  rec = list(mi.belief_events)[-1]
  assert (rec["why"], rec["walls"], rec["before"]["x"], rec["after"]["x"]) == ("relocated", by, 0.05, 0.0)
  # ...and the same wall, where it stands now, is right
  for t in (25.0, 26.0, 27.0, 28.0):
    stood.look(t, _run(1.0))
    stood.body.settle_place()
  assert len(stood.body.walls_paid) == 1 and len(mi.belief_events) == min(events + 1, mi.belief_events.maxlen)


@pytest.mark.parametrize("way, name, cm", [(0.0, "+x", -5.0), (90.0, "+y", -5.0), (180.0, "-x", 5.0), (270.0, "-y", 5.0)])
def test_a_payment_names_the_wall_by_the_way_it_lies(stood, way, name, cm):
  """...and puts the belief back from it, whichever side it is on."""
  for t in (10.0, 11.0, 12.0):
    stood.look(t, _run(1.0, way=way))
  stood.mi.odo.y += 0.05 * math.sin(math.radians(way))
  stood.walks(0.05 * math.cos(math.radians(way)), 20.0)
  for t in (21.0, 22.0, 23.0):
    stood.look(t, _run(1.0, way=way))
  stood.body.settle_place()
  (paid,) = stood.body.walls_paid
  assert [(b["wall"], b["cm"]) for b in paid["by"]] == [(name, cm)]
  assert stood.mi.pose[:2] == (pytest.approx(0.0, abs=1e-9), pytest.approx(0.0, abs=1e-9))


def test_what_it_saw_at_its_knees_hears_of_the_move_as_of_any_other(stood):
  """Laid by the belief as it was, and its body has not moved: a payment is no
  slide taken back (`_no_jump`), which would leave them where they were."""
  c = stood.mi.odo.corrected
  low = np.array([[0.9, 0.03 * k - 0.6, 0.2] for k in range(40)])
  _off_by(stood, 0.12)
  stood.mi.knee.fold(low, 23.5, stood.mi.pose, c)
  assert len(stood.mi.knee.near(stood.mi.pose, c)), "the premise"
  stood.body.settle_place()
  assert not len(stood.mi.knee.near(stood.mi.pose, c)), "past KNEE_JUMP_M it forgets"


def test_it_is_told_the_sound_runs_and_the_place_as_the_stand_holds_it(stood, monkeypatch):
  """...once a look, and nothing where the axes are not taught."""
  told = []
  monkeypatch.setattr(stood.known, "see", lambda runs, pose, axis: told.append((list(runs), pose, axis)))
  crooked = _run(1.0, way=90.0)._replace(sag=0.5)
  assert W.judge(crooked, None) != "wall", "the premise"
  for t in (10.0, 11.0, 12.0):
    stood.look(t, _run(1.0), crooked)
  stood.look(13.0, _run(0.97))
  stood.look(13.2, _run(0.97))
  assert [len(r) for r, _, _ in told] == [1] * 4
  assert told[-1][1] == stood.mi.pose and stood.mi.pose[0] == pytest.approx(0.01), "after the hold's own move"
  monkeypatch.setattr(stood.mi.walls, "taught", False)
  stood.look(14.0, _run(0.97))
  assert len(told) == 4
  stood.body.settle_place()                   # ...nor is anything paid then


def test_a_wall_half_learnt_goes_with_the_stand(stood):
  for t in (10.0, 11.0):
    stood.look(t, _run(1.0))
  assert stood.known.fresh
  stood.walks(0.0, 20.0)
  for t in (21.0, 22.0):
    stood.look(t, _run(1.0))
  assert stood.known.walls == [] and stood.known.fresh[0][5] == 2
  stood.look(23.0, _run(1.0))
  assert len(stood.known.walls) == 1, "its own move ends no stand, nor do looks"


def test_ten_idle_minutes_before_a_wall_are_paid_once(stood):
  """An idle loop passes again and again, and its soles creep: 0.5 mm a look,
  30 cm in all, each look 3 mm off (sd). The belief is 6 cm off as it comes to
  stand: that is paid, and from then on the stand's own hold holds the place. By
  drips each payment would drop that hold, and what its looks had yet to take."""
  rng, passes = random.Random(837), 0
  for t in (10.0, 11.0, 12.0):
    stood.look(t, _run(1.0))
  stood.walks(0.06, 20.0)
  for k in range(600):
    stood.look(21.0 + k, _run(1.0 - 0.0005 * k + rng.gauss(0.0, 0.003), length=1.4))
    for _ in range(3):
      stood.body.settle_place()
      passes += 1
  assert passes == 1800 and len(stood.body.walls_paid) == 1, stood.body.walls_paid
  assert stood.body.walls_paid[0]["t"] == 23.0 and stood.hold.faces
  assert stood.mi.pose[0] == pytest.approx(0.3, abs=0.01)


@pytest.mark.parametrize("name, then, after", [("plugged_in", lambda: True, lambda: False),
                                               ("_aside", {"by": "r2"}, None)])
def test_with_its_plug_in_or_as_it_steps_aside_nothing_is_paid(stood, monkeypatch, name, then, after):
  """Its place is its station's there, and the spot it steps to was chosen from
  where it believed it stood; the word stays said."""
  _off_by(stood)
  monkeypatch.setattr(stood.mi, name, then)
  stood.body.settle_place()
  assert stood.mi.pose[0] == pytest.approx(0.05) and stood.body.walls_paid == []
  monkeypatch.setattr(stood.mi, name, after)
  stood.body.settle_place()
  assert stood.mi.pose[0] == pytest.approx(0.0, abs=1e-9)


def test_a_fall_silences_them_as_it_is_counted(stood):
  """...so a pass while the get-up has its legs pays nothing either."""
  _off_by(stood)
  stood.mi._fell()
  stood.body.settle_place()
  assert stood.known.fell and stood.mi.pose[0] == pytest.approx(0.05) and stood.body.walls_paid == []


@pytest.mark.parametrize("ticks, lost", [(29, False), (31, True)])
def test_so_does_a_hang_that_lost_its_place(stood, monkeypatch, ticks, lost):
  """Its legs counted `placing.HUNG_M` that its body did not walk: where that
  was pulled to nobody knows, as after a fall -- before any look could open the
  window that searches for it."""
  mi = stood.mi
  monkeypatch.setattr(mi, "_hangs", lambda: True)
  monkeypatch.setattr(mi, "_hold_step", lambda: None)

  def counted(*_):
    mi.odo.x += 0.01
  monkeypatch.setattr(mi.odo, "step", counted)
  for _ in range(ticks):
    monkeypatch.setattr(mi, "_steps", 0)
    mi._after_physics()
  assert math.hypot(*mi.hung_by) == pytest.approx(0.01 * ticks) and placing.HUNG_M == 0.30
  assert stood.known.fell is lost


def _fix(cams, monkeypatch, off):
  """The station seen `off` m further along x than the belief has it."""
  mi = cams.mission
  monkeypatch.setitem(mi.stations, "made", (RackPose(2.0, 0.0, math.pi), (0, 1)))
  monkeypatch.setattr(mi, "station", "made")
  prior = cams._station
  return cams._fix_at(NS(x=prior.x + off, y=prior.y, yaw=prior.yaw), dock=True)


@pytest.mark.parametrize("how", ["a fix that agrees", "a fix that moves it", "the map forgotten", "warped"])
def test_its_place_put_afresh_clears_them_and_ends_a_falls_silence(stood, monkeypatch, how):
  """⚠ A station's fix that agreed with the belief too: a robot that fell and was
  placed right again heard its walls no more."""
  _off_by(stood)
  stood.known.fell = True
  if how == "the map forgotten":
    stood.body.forget_world()
  elif how == "warped":
    stood.body.start_at(1.0, 0.0, 0.0)
  else:
    rec = _fix(stood.body, monkeypatch, 0.05 if how == "a fix that agrees" else 0.2)
    assert (rec is None) == (how == "a fix that agrees")
  assert stood.known.kept_state() == H.KnownWalls().kept_state()


@pytest.mark.parametrize("why", ["fell", "hung", "placed", "bound"])
def test_no_window_of_its_own_looks_gives_them_back(stood, why):
  _off_by(stood)
  stood.known.fell = True
  stood.mi._close_placing(why)
  assert stood.known.fell and len(stood.known.walls) == 1


def test_a_save_keeps_them_with_the_map_they_were_read_beside(stood):
  """...one in the middle of a stand goes on as if none was taken; one from
  before them, or whose map was not put back, knows none."""
  mi = stood.mi
  _off_by(stood)
  stood.look(25.0, _run(1.0), _run(0.8, way=90.0))
  state, arrays = mi.kept_state()
  state = json.loads(json.dumps(state))
  kept = state["knownWalls"]
  assert len(kept["walls"]) == 1 and len(kept["fresh"]) == 1 and kept["said"][0][1:3] == [pytest.approx(0.05), 5]
  stood.known.clear()
  assert mi.restore_kept(state, arrays)
  assert stood.known.kept_state() == kept
  for t in (26.0, 27.0):
    stood.look(t, _run(1.0), _run(0.8, way=90.0))
  assert len(stood.known.walls) == 2, "the half-learnt one's stand went on"
  assert mi.restore_kept({k: v for k, v in state.items() if k != "knownWalls"}, arrays)
  assert stood.known.kept_state() == H.KnownWalls().kept_state()
  assert not mi.restore_kept(state, {**arrays, "grid": np.zeros((2, 2))})
  assert stood.known.kept_state() == H.KnownWalls().kept_state()


def test_with_the_lidar_there_are_none():
  body = _body("lidar")
  before = body.pose, body.mission.odo.corrected.tolist()
  assert body.mission.known_walls is None and "knownWalls" not in body.mission.kept_state()[0]
  body.settle_place()
  body.forget_world()
  assert (body.pose, body.mission.odo.corrected.tolist()) == before and body.walls_paid == []


@pytest.mark.parametrize("changed", [None, "senses", "epoch"])
def test_a_restart_with_other_senses_or_another_epochs_maps_puts_none_back(monkeypatch, changed):
  """They ride in the body's own state, which such a restart leaves behind."""
  def life_with(sensors):
    body = StubBody(grid_bounds=world_config(HUMANOID_HOME)["grid_bounds"])
    body.sensors = sensors
    life = stub_life(body=body)
    life.begin(world_config(HUMANOID_HOME)["start"], max_sim_time=60.0)
    return life
  saved = life_with("cameras")
  snap = continuation.capture([saved], saved.world_fingerprint)
  if changed == "epoch":
    snap.meta["mapEpoch"] = continuation.MAP_EPOCH - 1
  back, asked = life_with("lidar" if changed == "senses" else "cameras"), []
  real = back.body.restore_kept
  monkeypatch.setattr(back.body, "restore_kept", lambda *a: asked.append(1) or real(*a))
  continuation.restore([back], snap)
  assert bool(asked) is (changed is None)


# ---- in the day's loop -------------------------------------------------------------


def test_the_loops_pass_asks_and_a_program_of_two_minutes_is_never_moved_in(monkeypatch):
  """⚠ The board's sweep runs at the same pass AND on every physics step: paid
  in there, a point the program had measured was moved off what it saw."""
  stands = programmed_errand(compile_program(Program.single("stands", [Step("wait", {"seconds": 60.0})] * 2),
                                             world_facts(HUMANOID_HOME)))
  life = stub_life(errands=[stands])
  asked, swept, ran = [], [], []
  sweep, real = life._task_step, life.run_errand_routine
  monkeypatch.setattr(life.body, "settle_place", lambda: asked.append(float(life.data.time)))
  life.body.step_hooks.append(lambda: swept.append(float(life.data.time)))

  def errand(e):
    ran.append(float(life.data.time))
    out = yield from real(e)
    ran.append(float(life.data.time))
    return out
  monkeypatch.setattr(life, "run_errand_routine", errand)
  life.run(start=world_config(HUMANOID_HOME)["start"], max_sim_time=200.0, explore_budget=0.0)
  t0, t1 = ran
  assert t1 - t0 > 119.0 and sweep in life.body.step_hooks, "the premise: two minutes, swept throughout"
  assert sum(t0 < t < t1 for t in swept) > 100
  assert t0 in asked and t1 in asked and not [t for t in asked if t0 < t < t1]


def test_the_mission_keeps_a_hundred_payments_at_most(stood):
  stood.mi.walls_paid.extend({"t": 0.0, "by": []} for _ in range(hmm.PAID_MOST))
  _off_by(stood)
  stood.body.settle_place()
  assert len(stood.body.walls_paid) == hmm.PAID_MOST and stood.body.walls_paid[-1]["t"] == 24.0
