"""A body coming up under a procedure's move of an empty hand stops where its
room to its toes runs short, and the hand goes on (`reach.RISE_ROOM_M`;
SimNotes, "A rise that stops short of the toes"): risen on with the hand held
far out, it went over them."""

import json

import numpy as np
import pytest

from pluggybot.evaluation.attempts import rises_stopped
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_reach_swing import _floor
from test_toes import DT, H, IN, OUT, RUN_S, UP, _carried, _moved, both_flyers

SHORT, ENOUGH, TOES = 0.079, 0.081, 0.044
ASKED, GOT_TO = (0.0, 0.0, 0.0), (-0.12, 0.35, 0.40)    # the stand asked, out of a bow


def _rising(move: str = "carry", way=OUT, verb: bool = True):
  """`test_toes._moved`'s hand, its move's body on its way up to the stand and
  got to `GOT_TO`, its room to its toes `r.room`; each posture asked is in
  `r.postures` and is the one asked from then on, as `hold_posture`'s."""
  r = _moved(move, way, verb)
  r.stand.goal, r.stand.posture = np.zeros(2), np.array([-0.10, 0.30])
  r.stand.trunk.rate = np.zeros(3)
  r.posture, r.posture_now = np.array(ASKED), lambda: np.array(GOT_TO)
  hold = r.hold_posture

  def ask(*p):
    hold(*p)
    r.posture = np.array(p)
    r.stand.goal = r.stand.posture = np.array(p[:2])
  r.hold_posture, r.postures = ask, []
  r.pulls["left"]["postured"] = 0.0                    # ...asked by this move
  r.risen, r.room = [], SHORT
  r.on_rise_stop = r.risen.append
  return r


def _runs(r, seconds: float) -> np.ndarray:
  """Where the hand is after `seconds`, following its command, or as its move
  ends."""
  tick = r._held if r.pulls["left"].get("pull") is None else r._pulled
  h = H.copy()
  for _ in range(round(seconds / DT)):
    r.sensed_grip = {**r.sensed_grip, "left": h.copy()}
    r._on_toes(DT)
    tick("left", DT, h, np.eye(3))
    if r.phase["left"] != "carry":
      break
    h = np.array(r.cmd["left"].pos)
  return h


@pytest.mark.parametrize("way", [OUT, IN, UP], ids=["out", "in", "up"])
@pytest.mark.parametrize("move", ["carry", "pull"])
def test_the_rise_stops_where_it_has_got_to_and_the_hand_goes_on(move, way):
  """A tenth of a second under the line, on its way out, back in or up."""
  r = _rising(move, way)
  h = _runs(r, RUN_S - DT)
  assert r.postures == [] and np.allclose(h, H), "still waiting for its body"
  h = _runs(r, DT)
  assert r.postures == [GOT_TO]
  assert r.risen == [{"t": 7.0, "side": "left", "move": move, "inward": way is IN,
                      "room": SHORT, "at": list(GOT_TO)}]
  h = _runs(r, 5.0)
  assert r.postures == [GOT_TO] and len(r.risen) == 1 and not r.told
  assert r.report["left"]["why"] == ("arrived" if move == "carry" else "distance")
  assert float((h - H) @ way) > 0.04


def test_just_over_the_line_the_body_rises_on():
  r = _rising()
  r.room = ENOUGH
  assert np.allclose(_runs(r, 5 * RUN_S), H)
  assert r.postures == [] == r.risen and "rising" not in r.pulls["left"]


@pytest.mark.parametrize("breaks", ["room", "settled", "full", "walker"])
def test_the_time_under_the_line_is_running(breaks):
  """Any tick without it begins the count again."""
  r = _rising()
  stand, held = (r.stand.goal, r.stand.posture), r.grippers["left"].held
  for _ in range(4):
    r.room, r.standing, r.grippers["left"].held = SHORT, True, held
    r.stand.goal, r.stand.posture = stand
    _runs(r, RUN_S - DT)
    if breaks == "room":
      r.room = ENOUGH
    elif breaks == "settled":
      r.stand.goal = r.stand.posture
    elif breaks == "full":
      r.grippers["left"].held = lambda: True
    else:
      r.standing = False
    _runs(r, DT)
  assert r.postures == [] == r.risen


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_only_under_a_procedures_empty_hand_on_a_standing_body(move):
  for case in ("the loop's own", "a full hand", "the walker has the legs"):
    r = _rising(move, verb=case != "the loop's own")
    r.standing = case != "the walker has the legs"
    if case == "a full hand":
      r.grippers["left"].held = lambda: True
    _runs(r, 3 * RUN_S)
    assert r.postures == [] == r.risen, case
  # ...nor one that is at no such move: a hold, a way home, a way out
  for phase in ("hold", "home", "retreat", "approach", "joints", "rest"):
    r = _rising(move)
    r.phase["left"] = phase
    for _ in range(20):
      r._on_toes(DT)
    assert "rising" not in r.pulls["left"], phase


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_a_body_backing_off_a_load_comes_up_until_it_reads_none(move):
  """It gave the bow up for what its hand came down on (#699): stopped short of its
  toes, it left 31-43 N on the hand where 9 were left."""
  r = _rising(move)
  for backing in (True, False, True):
    r.pulls["left"].update(given=True, backing=backing)
    for _ in range(20):
      r._on_toes(DT)
    assert ("rising" in r.pulls["left"]) is not backing


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_a_body_got_to_the_posture_asked_is_left_to_it_and_no_stop_is_told(move):
  """What its legs are shown is a hair short of it still: told as a rise given up, it
  had stopped nothing, and the move took no posture after it."""
  r = _rising(move)
  r.posture_now = lambda: np.array(ASKED) + 0.9 * np.array(rc.POSTURE_TOL)
  _runs(r, 2 * RUN_S)
  assert r._coming_up() and r.postures == [] == r.risen and not r.pulls["left"].get("given")
  r.posture_now = lambda: np.array(GOT_TO)
  _runs(r, RUN_S)
  assert r.postures == [GOT_TO] and len(r.risen) == 1 and r.pulls["left"]["given"]


@pytest.mark.parametrize("shown, goal", [
  ((-0.10, 0.30), (-0.20, 0.60)),                      # ...going down
  ((-0.10, 0.30), (0.0, 0.60)),                        # ...its pitch deeper as its height comes up
  ((-0.10, 0.30), (-0.10, 0.30)),                      # ...settled
])
def test_never_with_the_body_going_down_or_settled(shown, goal):
  r = _rising()
  r.stand.goal, r.stand.posture = np.array(goal), np.array(shown)
  _runs(r, 3 * RUN_S)
  assert r.postures == [] == r.risen


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_that_move_takes_no_other_posture_and_the_next_may(move):
  """...nor the one its ask withheld for a load, planned again once light."""
  r = _rising(move, OUT)
  asked = []
  r.posture_for = lambda side, pos, **_: asked.append("way") or ASKED
  r.path_for = lambda side, poses, **_: asked.append("ask") or ASKED
  r.pulls["left"].update(fixed=False, recheck=True)
  _runs(r, RUN_S - DT)
  r.pulls["left"]["recheck"] = True
  asked.clear()
  _runs(r, DT)
  # ...its arm out of reach from there
  r.self_model.follow = lambda side, pos, rot, turn: (np.zeros(len(hm.ARM)), 2 * rc.REPLAN_M, 0.0, None)
  _runs(r, 3 * RUN_S)
  assert asked == [] and r.postures == [GOT_TO]
  assert r.pulls["left"] is None or r.pulls["left"]["given"]
  r = _rising(move, OUT)
  r.posture_for = lambda side, pos, **_: asked.append("way") or ASKED
  r.pulls["left"]["fixed"], r.room = False, ENOUGH
  r.self_model.follow = lambda side, pos, rot, turn: (np.zeros(len(hm.ARM)), 2 * rc.REPLAN_M, 0.0, None)
  _runs(r, 3 * RUN_S)
  assert asked, "the premise: without it that arm asks for one"


def test_a_rise_asked_again_is_counted_from_its_start():
  """The other hand's move may ask the body up again: given up a tenth of a
  second on, never on its first tick."""
  r = _rising()
  _runs(r, RUN_S)
  r.posture, r.stand.goal, r.stand.posture = np.array(ASKED), np.zeros(2), np.array(GOT_TO[:2])
  _runs(r, RUN_S - DT)
  assert len(r.risen) == 1
  _runs(r, DT)
  assert len(r.risen) == 2 and r.postures == [GOT_TO] * 2


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_the_move_still_ends_on_its_toes_after_it(move):
  r = _rising(move, OUT)
  _runs(r, RUN_S)
  assert len(r.risen) == 1 and not r.told and r.phase["left"] == "carry"
  r.room = TOES
  _runs(r, RUN_S)
  assert r.report["left"]["why"] == "out of reach" and len(r.told) == 1 == len(r.risen)


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_a_body_on_its_toes_ends_the_move_while_it_still_comes_up(move):
  """The older, shorter line counts on beside this one."""
  r = _rising(move, OUT)
  r.room = TOES
  _runs(r, RUN_S)
  assert r.report["left"]["why"] == "out of reach" and len(r.told) == 1 and r.risen == []


def test_a_restart_carries_the_count(monkeypatch):
  r = _floor()
  _carried(r, monkeypatch)
  r._own_room = lambda side: SHORT
  r.stand.goal, r.stand.posture = np.zeros(2), np.array([-0.10, 0.30])
  for _ in range(5):
    r._on_toes(DT)
  fresh = rc.Reach(r.m, r.d, r.stand)
  fresh.restore_kept(json.loads(json.dumps(r.kept_state())))
  assert fresh.pulls["left"]["rising"] == pytest.approx([5 * DT, SHORT])
  fresh.standing, fresh._own_room = True, lambda side: SHORT
  del fresh.pulls["left"]["rising"]                    # ...a save from before it: from 0
  fresh._on_toes(DT)
  assert fresh.pulls["left"]["rising"][0] == pytest.approx(DT)


@pytest.mark.parametrize("way", [OUT, IN], ids=["out", "in"])
def test_where_it_never_acts_nothing_sent_or_drawn_differs(way, monkeypatch):
  """The gripper read once a tick, as before it."""
  sent = []
  for line in (rc.RISE_ROOM_M, -np.inf):
    monkeypatch.setattr(rc, "RISE_ROOM_M", line)
    r = _rising("carry", way)
    r.room, reads = ENOUGH, []
    held = r.grippers["left"].held
    r.grippers["left"].held = lambda held=held, reads=reads: reads.append(1) or held()
    for _ in range(20):
      r._on_toes(DT)
    assert len(reads) == 20
    r.stand.goal = r.stand.posture                     # ...come to rest, it goes on
    r.posture = np.array(GOT_TO)
    h = _runs(r, 3.0)
    sent.append((h.tobytes(), r.q_cmd["left"].tobytes(), json.dumps(r.report["left"], default=list),
                 len(reads), sorted(r.pulls["left"] or {})))
    assert r.postures == [] == r.risen
  assert sent[0] == sent[1]


def test_each_reaches_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from types import SimpleNamespace as NS
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=_rising("carry", IN), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, press_stops=[],
         eased_arrivals=[], homes_turned={}, rise_stops=[], replans_refused=[], postures_led=[],
         solves_again=[])
  HumanoidMission._wire_draw(m)
  assert rises_stopped(m.rise_stops) == {}
  _runs(m.reach, RUN_S)
  want = [[7.0, "left", "carry", True, SHORT, list(GOT_TO)]]
  body, fly = both_flyers(monkeypatch, rise_stops=HumanoidBody.rise_stops.fget(NS(mission=m)))
  assert [row["risesStopped"] for row in fly()] == [want, want]
  body.rise_stops = []
  assert not any("risesStopped" in row for row in fly())
