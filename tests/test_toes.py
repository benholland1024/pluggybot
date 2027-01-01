"""A procedure's move of an empty hand ends where the body stands on its toes
(`reach.TOES_ROOM_M`; SimNotes, "An empty hand far out, over the toes"): on
out, the next posture tipped it over."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.evaluation.attempts import toes_stopped
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_reach_swing import _floor

DT, H, OUT = 0.01, np.array([0.60, 0.20, 0.95]), np.array([1.0, 0.0, 0.0])
UNDER, OVER, RUN_S = 0.044, 0.046, 0.1


def _moved(move: str, way=OUT, verb: bool = True, distance: float = 0.2):
  """A bare reach whose empty left hand is out at `H`, moved 5 cm along `way`;
  its body's room as a test sets it (`r.room`)."""
  from test_hands import _bare_reach, _out_hand
  r = _bare_reach()
  _out_hand(r, H, np.eye(3))
  r.force = {s: np.zeros(3) for s in hm.SIDES}
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), **_: None
  r.path_for = lambda side, poses, rot=None, **_: None
  r.posture_now = lambda: np.zeros(3)
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.sensed_grip = {s: H.copy() for s in hm.SIDES}
  r.standing, r.d, r.told = True, NS(time=7.0), []
  r.on_toe_stop = r.told.append
  r.goal["left"].pos = H + 0.05 * np.asarray(way)
  if move == "pull":
    r.phase["left"] = "hold"
    assert r.pull("left", way, 10.0, distance, verb=verb)
  elif verb:
    r.pulls["left"]["verb"] = True
  r.room = UNDER
  r._own_room = lambda side: r.room
  return r


def _ends(r, seconds: float = 3 * RUN_S) -> float | None:
  """How long the move goes on, s; None: longer than `seconds`."""
  tick = r._held if r.pulls["left"].get("pull") is None else r._pulled
  for n in range(round(seconds / DT)):
    r._on_toes(DT)
    tick("left", DT, H, np.eye(3))
    if r.phase["left"] != "carry":
      return (n + 1) * DT
  return None


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_a_move_ends_out_of_reach_a_tenth_of_a_second_under_the_line(move):
  r = _moved(move)
  assert _ends(r) == pytest.approx(RUN_S)
  assert r.report["left"]["why"] == "out of reach" and r.phase["left"] == "hold"
  assert np.allclose(r.goal["left"].pos, H)           # ...held where the hand is
  assert r.told == [{"t": 7.0, "side": "left", "move": move, "room": round(UNDER, 4),
                     "out": round(float(np.hypot(*H[:2])), 4)}]
  r = _moved(move)
  r.room = OVER
  assert _ends(r) is None and not r.told


def test_the_time_under_the_line_is_running():
  r = _moved("carry")
  for _ in range(4):
    r.room = UNDER
    assert _ends(r, RUN_S - DT) is None
    r.room = OVER
    assert _ends(r, DT) is None


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_only_a_procedures_empty_hand_on_a_standing_body(move):
  assert _ends(_moved(move, verb=False)) is None      # ...the loop's own
  r = _moved(move)
  r.standing = False                                  # ...the walker has the legs
  assert _ends(r) is None
  r = _moved(move)
  r.grippers["left"].held = lambda: True
  assert _ends(r) is None


@pytest.mark.parametrize("move", ["carry", "pull"])
def test_a_hand_coming_back_in_goes_on(move):
  """By its command against where its senses put it -- and one sideways,
  down or straight up is not coming in: up, the trunk rises with the hand far
  out, which is what tipped it over."""
  back = -H * [1.0, 1.0, 0.0] / np.hypot(*H[:2])
  assert _ends(_moved(move, back)) is None
  for way in (np.array([-H[1], H[0], 0.0]) / np.hypot(*H[:2]), np.array([0.0, 0.0, -1.0]),
              np.array([0.0, 0.0, 1.0])):
    assert _ends(_moved(move, way)) == pytest.approx(RUN_S)


def _asked(r, end, speed: float = 0.1, path=None):
  """`r`'s left hand asked to `end` (through `path`) as a procedure asks it."""
  r.path_for = lambda side, poses, rot=None, **_: tuple(r.posture)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), **_: tuple(r.posture)
  assert r.carry("left", end, speed=speed, path=path, verb=True)


def _goes(r, seconds: float) -> np.ndarray:
  """Where the hand ends, following its command."""
  tick = r._held if r.pulls["left"].get("pull") is None else r._pulled
  h = H.copy()
  for _ in range(round(seconds / DT)):
    r.sensed_grip = {**r.sensed_grip, "left": h.copy()}
    r._on_toes(DT)
    tick("left", DT, h, np.eye(3))
    if r.phase["left"] != "carry":
      return h
    h = np.array(r.cmd["left"].pos)
  raise AssertionError("still going")


IN = -H * [1.0, 1.0, 0.0] / np.hypot(*H[:2])


@pytest.mark.parametrize("speed", [0.02, 0.06, 0.1])
def test_a_hand_on_its_way_back_in_arrives(speed):
  """Judged on what was left of its way, its last centimetre was ended."""
  r = _moved("carry")
  _asked(r, H + 0.03 * IN, speed)
  h = _goes(r, 3.0)
  assert r.report["left"]["why"] == "arrived" and not r.told
  assert np.allclose(h, H + 0.03 * IN, atol=rc.ARRIVE_M)


def test_a_way_in_begins_a_centimetre_nearer_the_body():
  for in_m, ends in ((0.008, RUN_S), (0.012, None), (0.03, None)):
    r = _moved("carry")
    _asked(r, H + in_m * IN, 0.02)
    assert _ends(r) == (pytest.approx(RUN_S) if ends else None)


UP = np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("points, end, legs", [
  ([H + 0.10 * UP], H + 0.10 * UP + 0.25 * IN, None),     # up, then in
  ([H + 0.20 * IN], H + 0.20 * IN + 0.10 * UP, None),     # in, then up from there
  ([H - 0.10 * IN], H + 0.25 * IN, 1),                    # out, then in
  ([H + 0.20 * IN], H + 0.10 * IN, 2),                    # in, then out, its end nearer
  ([H + 0.10 * UP], H + 0.10 * UP, 1),                    # up, and no nearer
  ([H - 0.008 * IN, H - 0.016 * IN], H + 0.25 * IN, 2),   # out a little at a time
])
def test_a_path_is_judged_by_its_end_and_ended_on_a_leg_further_out(points, end, legs):
  r = _moved("carry")
  _asked(r, end, 0.05, path=points)
  h = _goes(r, 9.0)
  if legs is None:
    assert r.report["left"]["why"] == "arrived" and not r.told
    assert np.allclose(h, end, atol=rc.ARRIVE_M)
    return
  assert r.report["left"]["why"] == "out of reach" and len(r.told) == 1
  way = [H, *points, end]                             # ...the leg it ended on
  a, b = way[legs - 1], way[legs]
  assert np.linalg.norm(h - a) + np.linalg.norm(b - h) == pytest.approx(
    np.linalg.norm(b - a), abs=1e-3)


def test_a_move_across_the_front_is_not_on_its_way_in():
  """Nearer is by the hand's distance from the body: along its first bearing
  one swept across at the same distance, or further out, reads as well in."""
  for grow in (1.0, 1.1):
    r = _moved("carry")
    _asked(r, H * [grow, -grow, 1.0], 0.05)
    assert _ends(r) == pytest.approx(RUN_S)


def test_a_pulls_direction_is_the_one_it_was_asked_in():
  """In by under a third of its way is not in; and read again as the hand's
  bearing turned, one asked in would have ended."""
  side = np.array([IN[1], -IN[0], 0.0])
  for share, ends in ((0.25, RUN_S), (0.4, None)):
    r = _moved("pull", share * IN + np.sqrt(1.0 - share**2) * side)
    assert _ends(r) == (pytest.approx(RUN_S) if ends else None)
  r = _moved("pull", IN)
  r._on_toes(DT)
  r.sensed_grip = {**r.sensed_grip, "left": H * [-1.0, -1.0, 1.0]}
  assert _ends(r) is None


@pytest.mark.parametrize("share, ends", [(0.35, True), (0.5, False), (0.8, False), (1.0, False)])
def test_a_pull_partly_in_is_ended_once_it_is_further_out_than_it_began(share, ends):
  """A straight way passes its nearest point: 0.35 in, 0.6 m on, the hand
  ended 7 cm further out than it began, the rule never asked."""
  side = np.array([IN[1], -IN[0], 0.0])
  r = _moved("pull", share * IN + np.sqrt(1.0 - share**2) * side, distance=0.6)
  out = np.hypot(*_goes(r, 60.0)[:2]) - np.hypot(*H[:2])
  assert (r.report["left"]["why"] == "out of reach") == ends == bool(r.told)
  assert 0.0 < out < 0.02 if ends else r.report["left"]["moved"] == pytest.approx(0.6, abs=0.01)


def test_a_pulls_bound_reads_the_hand_never_its_command():
  """Its command runs ahead of a hand that lags: out past where the pull
  began, with the hand still in, the pull goes on."""
  r = _moved("pull", IN)
  r._on_toes(DT)
  began = r.pulls["left"]["start"]
  for hand, command, counted in ((began, 1.1 * began, False), (1.1 * began, began, True)):
    r.sensed_grip = {**r.sensed_grip, "left": hand.copy()}
    r.goal["left"].pos = command.copy()
    r._on_toes(DT)
    assert ("toes" in r.pulls["left"]) == counted


@pytest.mark.parametrize("met", [
  {}, {"loaded": True}, {"trunk": {"part": "head_rim", "m": -0.02, "at": [0.4, 0.0, 0.9], "way": "in"}},
  {"kept_by": "right"}])
def test_a_move_the_toes_ended_is_told_with_the_plain_sentence_alone(met):
  """Whatever it met on its way: told that its other hand's hold ended it, a
  robot would let go of what that hand holds for nothing."""
  from pluggybot.body import StubBody
  from pluggybot.procedure import steps as st
  from test_hands import _bare, _fly
  r = _moved("carry")
  if "kept_by" in met:                                # one hand holding, the other empty
    r.grippers["right"].held = lambda: True
    r.kept_by["left"] = met["kept_by"]
  else:
    r.pulls["left"].update(met)
  assert _ends(r) == pytest.approx(RUN_S)

  class Ended(StubBody):
    def move_hand_routine(self, side, pos, **_):
      return dict(r.report["left"])
      yield

    def posture_kept_by(self, side):
      return r.kept_by[side]

    def hand_reaches(self, side, pos, rot=None, verb=False):
      return True
  body = Ended(*_bare())
  body.hands["left"] = (0.6, 0.2, 0.95)
  step = _fly('def a():\n    move_hand("left", 0.65, 0.2, 0.95)\n', body)["steps"][-1]
  assert not step["ok"] and step["why"] == "out of reach"
  assert step["reason"] == st.MOVE_WHY["out of reach"].format(hand="left")


def test_a_grip_lost_is_still_let_go():
  r = _moved("carry")
  r.pulls["left"].update(gripped=True, toes=[1.0, UNDER])
  r._held("left", DT, H, np.eye(3))
  assert r.report["left"]["why"] == "let go"


# The soles' outline of a robot standing square, m: 11 cm ahead of their middle
# and behind it, 15 cm to each side; and one read on a bare floor, its left foot
# a little ahead (seed 2 of "An empty hand far out, over the toes").
SQUARE = [(x, y) for x in (-0.11, 0.11) for y in (-0.15, 0.15)]
STAGGERED = [(-0.124, -0.144), (0.096, -0.148), (0.124, 0.058), (0.122, 0.148),
             (-0.098, 0.144), (-0.122, -0.054)]


def _stood(com, hand, soles=SQUARE):
  """`_moved`'s pull with the body's centre of mass at `com` over `soles` and
  the hand at `hand`, pulled further out, its room read as built."""
  far = float(np.hypot(*hand))
  r = _moved("pull", np.array([*hand, 0.0]) / far if far else OUT)
  del r._own_room
  r.self_model.balance = lambda: (np.array([*com, 0.9]), np.array([[*p, 0.0] for p in soles]))
  r.sensed_grip = {**r.sensed_grip, "left": np.array([*hand, 0.9])}
  return r


@pytest.mark.parametrize("com, hand, room", [
  ((0.07, 0.0), (0.45, 0.0), 0.04),             # on its toes, the hand ahead
  ((-0.07, 0.0), (0.45, 0.0), 0.18),            # on its heels: not too far out
  ((-0.07, 0.0), (-0.30, 0.0), 0.04),           # ...but behind it, it is
  ((0.0, 0.11), (0.05, 0.60), 0.04),            # out to the side: that side's edge
  ((0.0, -0.11), (0.05, 0.60), 0.26),           # ...and never the other's
  ((0.07, 0.0), (0.05, 0.60), 0.15),            # ...and never the toes'
  ((0.07, 0.0), (0.30, 0.60), 0.04),            # out past both: the lesser
  ((0.07, 0.0), (0.0, 0.0), np.inf),            # over its soles: past none
])
def test_the_room_is_read_toward_the_hand(com, hand, room):
  """A pull pressing ahead leaned the body back to 3.6 cm from its heels, and
  was ended "out of reach" with 18.7 cm left ahead."""
  r = _stood(com, hand)
  assert r._own_room("left") == pytest.approx(room)
  assert _ends(r) == (pytest.approx(RUN_S) if room < rc.TOES_ROOM_M else None)
  assert [s["room"] for s in r.told] == ([room] if room < rc.TOES_ROOM_M else [])


def test_the_room_is_off_every_edge_the_hand_is_past_never_the_one_its_way_crosses():
  """A foot a little ahead makes the soles' front two edges: the body on its
  toes was nearest the slanted one, the way to the hand crossing the other."""
  com, hand = (0.071, -0.006), (0.58, 0.34)
  r = _stood(com, hand, STAGGERED)
  assert r._own_room("left") == rc.inside(STAGGERED, com)[0] < rc.TOES_ROOM_M
  assert 0.122 - com[0] > rc.TOES_ROOM_M            # ...off the edge its way crosses
  assert _ends(r) == pytest.approx(RUN_S)


@pytest.fixture(scope="module")
def _reach():
  return _floor()


def _carried(r, monkeypatch):
  """The floor's robot with its left hand in a procedure's carry, 5 cm out."""
  at = r.grip_now("left")[0]
  monkeypatch.setattr(r, "phase", {**r.phase, "left": "carry"})
  monkeypatch.setattr(r, "goal", {**r.goal, "left": rc.HandGoal(at + 0.05 * OUT, np.eye(3), 1.0)})
  monkeypatch.setattr(r, "cmd", {**r.cmd, "left": rc.HandGoal(at, np.eye(3), 1.0)})
  monkeypatch.setattr(r, "pulls", {**r.pulls, "left": {
    "start": at.copy(), "t": 0.0, "ways": [], "fixed": True, "verb": True}})


def test_the_room_is_read_off_the_senses_never_the_arms_as_commanded(_reach, monkeypatch):
  """`_update` poses its model with the arms where they are commanded, for its
  solves; and the read leaves the balance's memory of its speed alone."""
  r = _reach
  _carried(r, monkeypatch)
  monkeypatch.setattr(r, "q_cmd", {s: r.q_cmd[s] + 0.3 for s in hm.SIDES})
  arms, read = [], r._own_room
  r._pose()
  com, soles = r.self_model.balance()
  ahead = rc.toward(soles[:, :2].tolist(), com[:2].tolist(), r.sensed_grip["left"][:2].tolist())
  assert 0.0 < ahead < 0.2 and read("left") == pytest.approx(ahead)
  was = r._com_was = [np.zeros(2)]
  read("left")
  assert r._com_was is was

  def room(side):
    arms.append(r.self_model.q[r.self_model.arm["left"]].copy())
    return read(side)
  monkeypatch.setattr(r, "_own_room", room)
  want = r.sensed[r.self_model.arm["left"]].copy()
  r._update(DT)
  assert len(arms) == 1 and np.allclose(arms[0], want, atol=0.05)


def test_the_body_is_kept_where_it_has_got_to_and_the_trunks_wait_ends(_reach, monkeypatch):
  """A rise under way ends with the move: a trunk held down (`TRUNK_HELD_RAD`)
  is then asked no higher than it is."""
  r = _reach
  _carried(r, monkeypatch)
  try:
    r.standing = True
    r.hold_posture(0.0, 0.0)
    r.stand.posture = np.array([-0.10, 0.60])
    monkeypatch.setattr(r, "posture_now", lambda: np.array([-0.10, 0.80, 0.0]))
    r._take_pace(DT)
    assert r.trunk_held
    r.pulls["left"]["toes"] = [RUN_S, UNDER]
    r._held("left", DT, *r.grip_now("left"))
    assert r.phase["left"] == "hold"
    assert r.posture == pytest.approx([-0.10, 0.80, 0.0])
    r._take_pace(DT)
    assert not r.trunk_held and r.pace == 1.0
  finally:
    r.hold_posture(0.0, 0.0)
    r.stand.posture = np.zeros(2)
    r.trunk_held, r._held_down, r._held_told, r.pace = False, 0.0, None, 1.0


def test_a_restart_carries_the_time_under_the_line(_reach, monkeypatch):
  r = _reach
  _carried(r, monkeypatch)
  monkeypatch.setattr(r, "_own_room", lambda side: UNDER)
  for _ in range(5):
    r._on_toes(DT)
  kept = json.loads(json.dumps(r.kept_state()))
  fresh = rc.Reach(r.m, r.d, r.stand)
  fresh.restore_kept(kept)
  assert fresh.pulls["left"]["toes"] == pytest.approx([5 * DT, UNDER])
  assert fresh.pulls["left"]["inward"] is False
  fresh.standing, fresh._own_room = True, lambda side: UNDER
  del fresh.pulls["left"]["toes"]                     # ...a save from before it: from 0
  fresh._on_toes(DT)
  assert fresh.pulls["left"]["toes"][0] == pytest.approx(DT)
  # ...and the way it was going, decided as it began: in, over the line for good
  monkeypatch.setitem(r.pulls["left"], "inward", True)
  fresh.restore_kept(json.loads(json.dumps(r.kept_state())))
  fresh._on_toes(DT)
  assert fresh.pulls["left"]["inward"] is True and "toes" not in fresh.pulls["left"]


def both_flyers(monkeypatch, flies=lambda body: None, **records):
  """The body `hands_check.fly` and `solve.hand_job` fly, its records
  `records` and else empty, and a call that flies both: the two rows. What
  `flies(body)` tells it is told as each flight is under way."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check as hc

  def attempt(task, flown, *_, **__):
    for _ in flown(body):
      pass
    return {}
  run = {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}

  def ran(routine):
    routine.close()
    flies(body)
    return run
  body = NS(falls=0, head_kept=[], searches_opened=[], lean_walks=[], hung_s=0.0, middle_m=0.0, walls_paid=[], step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
            true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None),
            **{**{"trunk_waits": [], "toe_stops": [], "press_stops": [], "eased_arrivals": [],
                  "rise_stops": [], "drawn_stops": [], "solves_again": [], "face_turns": [],
                  "half_turns": {}, "full_outs": {}, "homes_turned": {}, "second_ways": {},
                  "lifts_kept": [], "lifts_near": [], "floor_share": None, "low_kept": [],
                  "places_carried": {}, "moves_carried": {}, "face_held": {}, "sway_m": 0.0},
               **records})
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter(flies(body) or ()))
  body.hand_eased = {}
  monkeypatch.setattr(hc.at, "attempt", attempt)
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  life = NS(data=NS(time=5.0), body=body, tasks=NS(seq=0))
  monkeypatch.setattr(solve, "hand_life", lambda *a, **k: (life, None))
  monkeypatch.setattr(solve, "_Record", lambda life: NS(error=lambda: (0.0, 0.0), verbs=[],
                                                        touches=[], more=0))
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  return body, lambda: (hc.fly("drawer", 0),
                        solve.hand_job("drawer", "station", None, noise="t"))


def test_a_stop_reaches_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from pluggybot.humanoid.mission import HumanoidMission
  m = NS(reach=NS(), draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, press_stops=[],
         eased_arrivals=[],
         rise_stops=[], drawn_stops=[], solves_again=[])
  HumanoidMission._wire_draw(m)
  assert toes_stopped(m.toe_stops) == {}
  m.reach.on_toe_stop({"t": 1.0, "side": "left", "move": "pull", "room": 0.044, "out": 0.6})
  want = [[1.0, "left", "pull", 0.044, 0.6]]

  def flies(body):
    # ...each flight's one turn, told as it flies: the check is handed the
    # body's own list before it begins, and a copy of that would say none
    body.face_turns[:] = [{"t": 2.0, "m": 0.2, "rad": 0.06, "ended": {
      "by": "carried", "s": 1.4, "m": 0.19, "hand": "right", "joint": "elbow", "rad": 0.06}}]
  body, fly = both_flyers(monkeypatch, flies, toe_stops=m.toe_stops)
  for row in fly():
    assert row["toesStopped"] == want
    # ...and how far its procedures' turns were carried (`attempts.face_carried`)
    assert row["faceCarried"] == {"turns": 1, "m": 0.2, "rad": 0.06}
    assert row["faceStopped"] == [[2.0, "carried", 1.4, 0.19, "right", "elbow", 0.06]]
  body.toe_stops = []
  assert not any("toesStopped" in row for row in fly())
