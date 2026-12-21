"""#795: a procedure's pull of a hand that holds nothing takes no posture
both bowed deeper than the posture the body was asked before it and turned
other than toward square from it (further round, or past square) -- at its
ask (`path_for`) and on its way (`_pulled`'s onward `posture_for`) -- the
posture asked, never as sensed (`deepest`, a pitch and a turn). A deeper bow
square is the table's cup's (bounded at the pitch alone, its open hand tipped
the cup: #795's round 3). Unbounded, the shop shelf's fallback pull (its
empty hand left inside the shelf) bowed 0.8 rad turned 60 deg, and the rise
out of it ran the pelvis 0.38 m past its statue and the head into the board
above at 822 N: over backward. A hand that holds something, and the loop's
own pull, are as they were."""

import numpy as np
import pytest

from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal

from test_reach_swing import _floor
from test_reach_trunk import DEEP, LOW, OUT, _stepped


@pytest.fixture(scope="module")
def floor():
  return _floor()


def test_a_bounded_search_takes_no_posture_bowed_deeper_and_turned_further(floor, monkeypatch):
  """`deepest` (a posture asked's pitch and turn): a low place from the
  stand plans only the deepest bow turned 60 deg; bound at the stand -- or a
  hundredth of a radian past its tolerance short of the bow's pitch, and its
  turn short -- or asked turned 60 deg the other way, no posture is found; at
  the bow's own pitch, or asked its own turn, that bow -- for `posture_for`
  and `path_for` alike."""
  short = ((0.0, 0.0, 0.0), DEEP)
  monkeypatch.setitem(floor.q_cmd, "left", OUT)
  assert floor.posture_for("left", LOW.pos, rot=LOW.rot, postures=short) == DEEP, "the premise"
  for bound, want in (((0.0, 0.0), None), ((DEEP[1] - rc.POSTURE_TOL[1] - 0.01, DEEP[2] - 0.03), None), ((0.0, -DEEP[2]), None),
                      ((DEEP[1], 0.0), DEEP), ((0.0, DEEP[2]), DEEP)):
    assert floor.posture_for("left", LOW.pos, rot=LOW.rot, postures=short, deepest=bound) == want, bound
  path = [LOW.pos, LOW.pos + [0.0, 0.0, -0.05]]
  assert floor.path_for("left", path, rot=LOW.rot, postures=(DEEP,)) == DEEP, "the premise"
  assert floor.path_for("left", path, rot=LOW.rot, postures=(DEEP,), deepest=(0.0, 0.0)) is None
  assert floor.path_for("left", path, rot=LOW.rot, postures=(DEEP,), deepest=(0.0, DEEP[2])) == DEEP


def test_the_bound_passes_a_deeper_bow_only_toward_square():
  """`_past_bound`: past it is a posture both bowed deeper than its pitch and
  turned other than toward square from the turn asked -- further round, or
  past square to the other side (a fork's pull asked turned 60 deg one way
  took a deeper bow turned 30 the other). A deeper bow square (the table's
  cup's), or turned back toward square, or a turn at the same bow, is not;
  nor, asked turned 60 deg, the deepest bow turned as far (the choice: the
  fall's pull was asked turned 15 deg); nor one where a stop held the body,
  its turn read a little short (the turn's own tolerance)."""
  pitch = 0.3
  assert not rc._past_bound((-0.2, 0.55, 0.0), (pitch, 0.0))
  assert not rc._past_bound((-0.16, 0.3, 0.262), (pitch, 0.0))
  assert rc._past_bound((-0.2, 0.55, 0.262), (pitch, 0.0))
  assert rc._past_bound((-0.2, 0.55, -0.262), (pitch, 0.0))
  assert rc._past_bound((-0.22, 0.8, 1.047), (0.0, -0.262))
  assert not rc._past_bound((0.0, 0.3 + rc.POSTURE_TOL[1] - 0.001, 1.047), (0.3, 0.0)), "the pitch's own tolerance"
  assert rc._past_bound((-0.22, 0.8, 0.524), (pitch, -1.047))
  assert not rc._past_bound((-0.22, 0.8, -0.524), (pitch, -1.047))
  assert not rc._past_bound((-0.22, 0.8, 0.0), (pitch, -1.047))
  assert not rc._past_bound((-0.25, 1.1, -1.047), (pitch, -1.047))
  assert not rc._past_bound((-0.2, 0.55, 0.262), (pitch, 0.262 - 0.004)), "a stop's turn, read 0.004 short"
  assert not rc._past_bound((-0.22, 0.8, 1.047), None)


@pytest.mark.parametrize("verb,held,sensed", [
  (True, False, None), (True, False, "settling"), (True, False, "rising"), (True, False, "halted"),
  (True, False, "turned"), (True, True, None), (False, False, None)])
def test_a_procedures_empty_hand_pull_hands_its_bound_on_and_no_other_pull_does(monkeypatch, verb, held, sensed):
  """The wiring: a procedure's pull (`verb`) of a hand that holds nothing
  hands its ask's `path_for` a bound, keeps it, and hands it to its onward
  `posture_for` -- one that passes every posture at the pitch of the posture
  the body was asked, turned or not, and a level deeper (0.15 rad on) turned
  as far round as that posture, and none a level deeper turned 15 deg further
  or, asked turned, as far the other way:
  where the body has not settled and its senses read it lower (the IMU's
  noise) or still bowed and turned (a body rising out of a bow), where a stop
  held it as it read itself, a little under that level (`halt`, a back-off),
  and where the posture asked was turned; a hand that holds something, or the
  loop's own pull, hands none."""
  reach = _floor()
  assert reach.reach("left", HandGoal(np.array([0.30, 0.10, 0.80]), None, 0.5), verb=verb)
  assert _stepped(reach, lambda: reach.phase["left"] == "hold", 4.0), "the premise: it holds"
  level = float(reach.posture[1])
  if held:
    monkeypatch.setattr(reach.grippers["left"], "held", lambda: True)
  if sensed == "settling":
    monkeypatch.setattr(reach, "_posture_held", lambda: False)
    monkeypatch.setattr(reach, "posture_now", lambda: np.array([float(reach.posture[0]), level - 0.004,
                                                                float(reach.posture[2])]))
    assert float(reach._standing_in()[1]) < level, "the premise: its senses read it lower"
  if sensed == "rising":
    monkeypatch.setattr(reach, "_posture_held", lambda: False)
    monkeypatch.setattr(reach, "posture_now", lambda: np.array([float(reach.posture[0]), level + 0.4,
                                                                float(reach.posture[2]) + 0.5]))
    assert float(reach._standing_in()[1]) > level + 0.3, "the premise: it reads itself still bowed, turned"
  if sensed == "halted":
    reach.hold_posture(float(reach.posture[0]), level - 0.002, float(reach.posture[2]))
  if sensed == "turned":
    reach.hold_posture(float(reach.posture[0]), level, 0.524)
  asked = []

  def path_for(side, poses, rot=None, postures=None, judge=False, deepest=None):
    asked.append(("ask", deepest))
    return None

  def posture_for(side, pos, rot=None, onward=False, past=(), postures=None, judge=False, deepest=None):
    asked.append(("on", deepest))
    return None
  monkeypatch.setattr(reach, "path_for", path_for)
  monkeypatch.setattr(reach, "posture_for", posture_for)
  assert reach.pull("left", (1.0, 0.0, 0.0), 10.0, 0.6, speed=0.25, verb=verb)
  assert _stepped(reach, lambda: any(k == "on" for k, _ in asked) or reach.phase["left"] != "carry", 2.5)
  assert any(k == "on" for k, _ in asked), f"the premise: an onward search was asked {asked}"
  bound = asked[0][1]
  assert asked[0][0] == "ask" and ("on", bound) in asked, asked
  if not verb or held:
    assert bound is None, asked
    return
  assert bound is not None
  turn = 0.524 if sensed == "turned" else float(reach.posture[2])
  away = 1.0 if turn >= 0.0 else -1.0
  assert not rc._past_bound((0.0, level, turn + away * 0.262), bound), (level, bound)
  assert not rc._past_bound((0.0, level + 0.15, turn), bound), (level, bound)
  assert rc._past_bound((0.0, level + 0.15, turn + away * 0.262), bound), (level, bound)
  if sensed == "turned":
    assert rc._past_bound((0.0, level + 0.15, -turn), bound), (level, bound)
