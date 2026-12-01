"""#795: a procedure's pull of a hand that holds nothing takes no posture
bowed deeper than the posture the body was asked before it -- at its ask
(`path_for`) and on its way (`_pulled`'s onward `posture_for`) -- the posture
asked, never as sensed (`deepest`). Unbounded, the shop shelf's fallback pull
(its empty hand left inside the shelf) bowed 0.8 rad turned 60 deg, and the
rise out of it ran the pelvis 0.39 m past its statue and the head into the
board above at 822 N: over backward. A hand that holds something, and the
loop's own pull, are as they were."""

import numpy as np
import pytest

from pluggybot.humanoid.arms import HandGoal

from test_reach_swing import _floor
from test_reach_trunk import DEEP, K253, SQUARE, _stepped


@pytest.fixture(scope="module")
def floor():
  return _floor()


def test_a_bounded_search_takes_no_posture_bowed_deeper(floor):
  """`deepest`: k253's point from the stand plans only the deepest bow; bound
  at the stand's pitch, or a hundredth of a radian short of the bow's, no
  posture is found, at the bow's own pitch that bow -- for `posture_for` and
  `path_for` alike."""
  short = ((0.0, 0.0, 0.0), DEEP)
  assert floor.posture_for("left", K253.pos, rot=SQUARE, postures=short) == DEEP, "the premise"
  assert floor.posture_for("left", K253.pos, rot=SQUARE, postures=short, deepest=0.0) is None
  assert floor.posture_for("left", K253.pos, rot=SQUARE, postures=short, deepest=DEEP[1] - 0.01) is None
  assert floor.posture_for("left", K253.pos, rot=SQUARE, postures=short, deepest=DEEP[1]) == DEEP
  path = [K253.pos, K253.pos + [0.0, 0.0, -0.05]]
  assert floor.path_for("left", path, rot=SQUARE, postures=(DEEP,)) == DEEP, "the premise"
  assert floor.path_for("left", path, rot=SQUARE, postures=(DEEP,), deepest=0.0) is None
  assert floor.path_for("left", path, rot=SQUARE, postures=(DEEP,), deepest=DEEP[1]) == DEEP


@pytest.mark.parametrize("verb,held,settling", [
  (True, False, False), (True, False, True), (True, True, False), (False, False, False)])
def test_a_procedures_empty_hand_pull_hands_its_bound_on_and_no_other_pull_does(monkeypatch, verb, held,
                                                                               settling):
  """The wiring: a procedure's pull (`verb`) of a hand that holds nothing
  hands its ask's `path_for` the pitch of the posture the body was asked,
  keeps it, and hands it to its onward `posture_for` -- the posture asked, even
  where the body has not settled into it and its senses read it lower (the
  IMU's noise, or a body still rising out of a bow); a hand that holds
  something, or the loop's own pull, hands none."""
  reach = _floor()
  assert reach.reach("left", HandGoal(np.array([0.30, 0.10, 0.80]), None, 0.5), verb=verb)
  assert _stepped(reach, lambda: reach.phase["left"] == "hold", 4.0), "the premise: it holds"
  if held:
    monkeypatch.setattr(reach.grippers["left"], "held", lambda: True)
  if settling:
    asked_pitch = float(reach.posture[1])
    monkeypatch.setattr(reach, "_posture_held", lambda: False)
    monkeypatch.setattr(reach, "posture_now", lambda: np.array([float(reach.posture[0]), asked_pitch - 0.004,
                                                                float(reach.posture[2])]))
    assert float(reach._standing_in()[1]) < asked_pitch, "the premise: its senses read it lower"
  asked = []

  def path_for(side, poses, rot=None, postures=None, judge=False, deepest=None):
    asked.append(("ask", deepest))
    return None

  def posture_for(side, pos, rot=None, onward=False, past=(), postures=None, judge=False, deepest=None):
    asked.append(("on", deepest))
    return None
  monkeypatch.setattr(reach, "path_for", path_for)
  monkeypatch.setattr(reach, "posture_for", posture_for)
  want = float(reach.posture[1]) if verb and not held else None
  assert reach.pull("left", (1.0, 0.0, 0.0), 10.0, 0.6, speed=0.25, verb=verb)
  assert _stepped(reach, lambda: any(k == "on" for k, _ in asked) or reach.phase["left"] != "carry", 2.5)
  assert any(k == "on" for k, _ in asked), f"the premise: an onward search was asked {asked}"
  assert asked[0] == ("ask", want), asked
  assert ("on", want) in asked, asked
