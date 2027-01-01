"""A procedure's pull of a closed hand ends held fast where it draws the body over
its toes instead of moving what it holds (`reach.DRAWN_ROOM_M`; SimNotes, "A pull
that draws the robot over"): on a bolted door it went on until the robot fell."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.evaluation.attempts import drawn_stopped
from pluggybot.humanoid import reach as rc

from test_reach_swing import _floor
from test_toes import DT, IN, RUN_S, UP, H, _carried, _ends, _moved, both_flyers

UNDER, OVER = 0.059, 0.061
# What the hand pushes with as a bolted door held it in the recorded falls, N:
# toward the body and, its jaws under the lever's tip, up.
DRAWS = 30.0 * IN + 12.0 * UP


# ...a tick after the pull begins: its mean of the force has a reading in it then.
ENDED_S = RUN_S + DT


def _pulled(way=IN, force=DRAWS, room: float = UNDER, verb: bool = True):
  """`test_toes._moved`'s pull with the jaws shut on something, what the arm reads
  it push with `force` and its body's room `room`."""
  r = _moved("pull", way, verb)
  r.pulls["left"]["pull"]["gripped"] = True
  r.grippers["left"].held = lambda: True
  r.force["left"] = np.asarray(force, dtype=float)
  r.room, r.drawn = room, []
  r.on_drawn_stop = r.drawn.append
  return r


@pytest.fixture(scope="module")
def _reach():
  return _floor()


def test_a_pull_that_draws_the_body_over_ends_held_fast():
  r = _pulled()
  r.pulls["left"]["pull"]["went"] = -0.012            # ...backwards, as the falls' hands read
  assert _ends(r) == pytest.approx(ENDED_S)
  assert r.report["left"]["why"] == "held fast" and r.phase["left"] == "hold"
  assert np.allclose(r.goal["left"].pos, H)           # ...held where the hand is
  (told,), tip = r.drawn, H[2] * 30.0 + np.hypot(*H[:2]) * 12.0
  assert told == {"t": 7.0, "side": "left", "room": round(UNDER, 4), "went": -0.012,
                  "tip": pytest.approx(tip, abs=0.1)}
  assert not r.told                                   # ...no stop of an empty hand's
  # ...and asked again while the body still leans, again
  assert r.pull("left", IN, 10.0, 0.2, verb=True)
  assert _ends(r) == pytest.approx(ENDED_S) and len(r.drawn) == 2
  r = _pulled(room=OVER)
  assert _ends(r) is None and not r.drawn


def test_a_pull_asked_at_an_angle_to_what_holds_it_ends_too():
  """As the recorded falls were asked: the ask bounds the force along its way alone,
  here 15 of the 32 N on the hand, and it is the whole that draws the body over."""
  way = 0.5 * IN + np.sqrt(0.75) * np.cross(UP, IN)
  assert _ends(_pulled(way=way)) == pytest.approx(ENDED_S)


def test_it_says_what_a_pull_held_fast_says():
  """The words a robot reads, and the readings its program does, are those of a
  pull that met what it cannot move."""
  fast = _pulled(force=10.0 * IN, room=OVER)
  assert _ends(fast, 1.0) == pytest.approx(rc.FAST_S)
  drawn = _pulled()
  _ends(drawn)
  assert drawn.report["left"].keys() == fast.report["left"].keys()
  assert drawn.report["left"]["why"] == fast.report["left"]["why"] == "held fast"


def test_the_time_under_the_line_is_running():
  r = _pulled()
  for _ in range(4):
    r.room = UNDER
    assert _ends(r, RUN_S - DT) is None
    r.room = OVER
    assert _ends(r, DT) is None
  assert not r.drawn


def test_the_draw_begins_the_time_and_the_room_alone_keeps_it():
  """A body going over its toes reads less and less on the hand that drew it
  there: asked all along, the draw dropped out just as it was needed."""
  r = _pulled()
  assert _ends(r, RUN_S / 2) is None
  r.force["left"], r.room = -2.0 * DRAWS, 0.047       # ...no draw left in its mean in 2 ticks
  assert _ends(r) == pytest.approx(ENDED_S - RUN_S / 2)
  assert r.drawn[0]["room"] == 0.047                  # ...told as it stood at the end
  # ...and asked again once the body has come back over the line
  r = _pulled()
  assert _ends(r, RUN_S / 2) is None
  r.room, r.force["left"] = OVER, np.zeros(3)
  assert _ends(r) is None
  r.room = UNDER
  assert _ends(r) is None and not r.drawn


def test_one_tick_of_a_draw_begins_nothing():
  """A set-down's or a lift's reading spikes as it begins or meets something: a
  time begun on one tick ended it in mid-air, which a program reads as set down."""
  r = _pulled(way=-UP, force=5.0 * IN)
  assert _ends(r, RUN_S) is None
  r.force["left"] = DRAWS
  assert _ends(r, DT) is None
  r.force["left"] = 5.0 * IN
  assert _ends(r) is None and not r.drawn


@pytest.mark.parametrize("force", [
  (0.0, 0.0, 10.0),                                   # a kilogram lifted, far out
  (0.0, 0.0, -6.0),                                   # ...or set down, pressed on
  -30.0 * IN,                                         # a push ahead
  30.0 * IN - 50.0 * UP,                              # a pull its press down outdoes
  10.0 * IN,                                          # a drawer's, going
])
def test_a_full_hand_that_draws_the_body_nowhere_goes_on(force):
  assert _ends(_pulled(way=UP, force=force)) is None


@pytest.mark.parametrize("tip, ended", [(13.0, None), (24.0, ENDED_S)])
def test_the_line_lies_between_a_full_hands_moves_and_the_falls(tip, ended):
  """N m: what a full hand lowered, lifted and pushed far out read 11 at the most
  over the tenth of a second; the recorded falls 24 and more."""
  assert _ends(_pulled(force=tip / H[2] * IN)) == (ended and pytest.approx(ended))


def test_only_a_procedures_pull_of_a_closed_hand_on_a_standing_body(_reach, monkeypatch):
  assert _ends(_pulled(verb=False)) is None           # ...the loop's own
  r = _pulled()
  r.standing = False                                  # ...the walker has the legs
  assert _ends(r) is None
  for held in (False, True):                          # ...one begun with an empty hand, whose
    r = _pulled()                                     # gripper may read held on its way
    r.grippers["left"].held, r.pulls["left"]["pull"]["gripped"] = (lambda: held), False
    assert _ends(r) is None and not r.drawn
  # ...a full hand's carry
  r = _reach
  _carried(r, monkeypatch)
  monkeypatch.setattr(r.grippers["left"], "held", lambda: True)
  monkeypatch.setattr(r, "force", {**r.force, "left": DRAWS})
  monkeypatch.setattr(r, "_own_room", lambda side: UNDER)
  for _ in range(20):
    r._on_toes(DT)
  assert "drawn" not in r.pulls["left"]


def test_a_grip_lost_is_still_let_go():
  r = _pulled()
  r.pulls["left"]["drawn"] = [1.0, UNDER]
  r.grippers["left"].held = lambda: False
  r._pulled("left", DT, H, np.eye(3))
  assert r.report["left"]["why"] == "let go" and not r.drawn


def _drawing(r, monkeypatch, ran: float):
  """The floor's robot in a procedure's pull of a closed hand that has drawn it
  over for `ran` s."""
  _carried(r, monkeypatch)
  at = r.grip_now("left")[0]
  monkeypatch.setattr(r.grippers["left"], "held", lambda: True)
  monkeypatch.setattr(r, "force", {**r.force, "left": DRAWS})
  r.pulls["left"].update(peak=0.0, drawn=[ran, UNDER], pull={
    "way": IN, "force": 20.0, "distance": 0.09, "went": 0.0, "last": at.copy(), "gripped": True,
    "anchor": at.copy(), "still": 0.0, "pinned": 0.0, "trail": [at.copy()], "past": [],
    "beyond": False, "give": True})


def test_the_body_is_kept_where_it_has_got_to(_reach, monkeypatch):
  """A bow on its way as the pull ends is taken no further, and its trim stands
  still while an arm at rest presses on (`_stay_short`)."""
  r = _reach
  _drawing(r, monkeypatch, RUN_S)
  try:
    r.hold_posture(0.0, 0.45)
    monkeypatch.setattr(r, "posture_now", lambda: np.array([0.0, 0.20, 0.0]))
    r._pulled("left", DT, *r.grip_now("left"))
    assert r.report["left"]["why"] == "held fast" and r.phase["left"] == "hold"
    assert r.posture == pytest.approx([0.0, 0.20, 0.0])
    assert r.press_ended == pytest.approx((0.0, 0.45, 0.0))
  finally:
    r.press_ended = None
    r.hold_posture(0.0, 0.0)


def test_a_restart_carries_the_time_it_has_drawn(_reach, monkeypatch):
  r = _reach
  _drawing(r, monkeypatch, 0.05)
  fresh = rc.Reach(r.m, r.d, r.stand)
  fresh.restore_kept(json.loads(json.dumps(r.kept_state())))
  fresh.standing, fresh._own_room = True, lambda side: UNDER
  monkeypatch.setattr(fresh.grippers["left"], "held", lambda: True)
  fresh.force = {**fresh.force, "left": DRAWS}
  fresh._on_toes(DT)
  assert fresh.pulls["left"]["drawn"] == pytest.approx([0.05 + DT, UNDER])


def test_a_stop_reaches_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=NS(), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, press_stops=[],
         eased_arrivals=[], rise_stops=[], drawn_stops=[], solves_again=[])
  HumanoidMission._wire_draw(m)
  assert drawn_stopped(m.drawn_stops) == {}
  m.reach.on_drawn_stop({"t": 1.0, "side": "left", "room": 0.055, "went": -0.01, "tip": 32.1})
  want = [[1.0, "left", 0.055, -0.01, 32.1]]
  body, fly = both_flyers(monkeypatch, drawn_stops=HumanoidBody.drawn_stops.fget(NS(mission=m)))
  assert [row.get("drawnStops") for row in fly()] == [want, want]
  body.drawn_stops = []
  assert not any("drawnStops" in row for row in fly())
