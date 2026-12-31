"""An arm sent home by the way read beside a body coming up, and that rise ended
short by a press or by the body's own toes: its way is judged again, once, on the
body as it stands (`Reach._home_again`; SimNotes, "A way home whose rise was
stopped"). Gone on with, straight dipped up to 25 cm in front of the robot. On
bodies flights recorded, nothing flown."""

import json

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_humanoid_body import _floor
from test_way_home_waist import _put, _same

DT = rc.EVERY_S
STAND = (0.0, 0.0, 0.0)


@pytest.fixture
def going(monkeypatch):
  """`going(name, side)`: the body as recorded sends its `side` arm home, the stand
  asked, and has come up a third of the way to it; its hands read what `push` says."""
  body = body_for(*_floor())
  r = body.mission.reach

  def sent(name, side="left"):
    _put(r, name, side)
    r.sensed, r.standing = r.self_model.q.copy(), True
    r.push = {s: np.zeros(3) for s in hm.SIDES}
    monkeypatch.setattr(r, "_pose", lambda *a: None)     # ...it stays as it was recorded
    monkeypatch.setattr(r, "_feel", lambda: setattr(r, "force", {s: r.push[s].copy() for s in hm.SIDES}))
    monkeypatch.setattr(r, "_trim", lambda dt: None)
    monkeypatch.setattr(r, "_on_itself", lambda side: False)
    was = r.posture.copy()
    monkeypatch.setattr(r, "posture_now", lambda: 0.67 * was)
    r._go_home(side)
    assert tuple(r.posture) == STAND and r.phase[side] == "home"
    return body, r
  yield sent
  body.close()


def _way(r, side):
  return [r.q_to[side], *r.homes[side]]


def _press(r, side):
  """The other arm, at rest, has pushed up as the trunk comes up, a tick short of its hold."""
  other = rc.OTHER_SIDE[side]
  r.push[other] = np.array([0.0, 0.0, 2 * rc.TRUNK_PRESS_N])
  r._trunk_push[other] = rc.TRUNK_PRESS_S - DT


@pytest.mark.parametrize("by", ["press", "toes"])
@pytest.mark.parametrize("side", hm.SIDES)
@pytest.mark.parametrize("name", ["far", "door"])
def test_an_arm_on_its_way_beside_a_rise_that_is_ended_is_judged_again_where_it_is(going, name, side, by):
  body, r = going(name, side)
  assert _same(_way(r, side), [r.rest[side]]) and r.turned[side]["by"] == "turning", "the premise"
  for _ in range(3):
    r._update(DT)
  assert _same(_way(r, side), [r.rest[side]]) and "again" not in body.homes_turned, "...its body still coming"
  q = r.q_cmd[side].copy()
  _press(r, side) if by == "press" else r._stay_short()
  r._update(DT)
  assert r.press_ended == STAND and tuple(r.posture) != STAND, "the premise"
  # ...the way of a body held as it stands, from its command: out to its side (a first
  # part a hair off is walked within the tick)
  way, want = _way(r, side), rc._aside(side, q, r.rest[side], False)
  assert len(want) - len(way) in (0, 1) and len(way) > 1 and _same(way, want[-len(way):])
  assert body.homes_turned["again"] == [[round(float(r.d.time), 3), side, "side"]]


def test_it_is_judged_so_once(going, monkeypatch):
  """...the posture stays ended, and an arm judged at every command would never get on."""
  body, r = going("far")
  r._stay_short()
  asked, judged = [], r._judged
  monkeypatch.setattr(r, "_judged", lambda *a, **kw: asked.append(kw) or judged(*a, **kw))
  for _ in range(5):
    r._update(DT)
  assert r.press_ended == STAND and len(asked) == len(body.homes_turned["again"]) == 1
  assert asked[0]["beside"] is False and asked[0]["out"] is False


def test_a_way_both_judges_gave_is_left_alone(going):
  """Crouched deep at a shelf the body held still sent it straight too: nothing about
  that way was the rise's, and what it dips it dipped before."""
  body, r = going("store")
  assert _same(_way(r, "left"), [r.rest["left"]]) and not r.rise_home["left"]
  _press(r, "left")
  for _ in range(3):
    r._update(DT)
  assert r.press_ended == STAND, "the premise"
  assert _same(_way(r, "left"), [r.rest["left"]]) and "again" not in body.homes_turned


def test_the_next_way_home_is_its_own(going, monkeypatch):
  """Judged on a body held as it stands, no rise ended before or after it is its."""
  body, r = going("far")
  assert r.rise_home == {"left": True, "right": False}
  monkeypatch.setattr(r, "_posture_goes_too", lambda *a: False)
  r._go_home("left")
  assert not r.rise_home["left"] and len(_way(r, "left")) > 1


def test_a_restart_carries_that_the_way_was_the_rises(going):
  body, r = going("far")
  state = json.loads(json.dumps(r.kept_state()))
  other = body_for(*_floor())
  try:
    other.mission.reach.restore_kept(state)
    assert other.mission.reach.rise_home == {"left": True, "right": False}
  finally:
    other.close()
