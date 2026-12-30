"""The hands' vocabulary (issue #525; docs/Hands.md): the force move and the
verbs around it, each rule pinned by a direct call on a `Reach` with no
world, or on the stub body (docs/Testing.md) -- the flights that measured
them are `scripts/hands_check.py`'s.

  1. along its way a pull's command walks at its speed while the hand
     pushes under half its force, slows as it nears it, stands at its
     force, and backs off past it, faster than it walked in -- while its
     body takes a posture too: the force is CLOSED on what the hand feels
     (admittance), a moment ahead at the rate it rises, and what it reports
     is a slower reading's;
  2. across its way, giving, the command follows the hand, no faster than
     its cap; holding, it keeps its line (hybrid force and position);
  3. its turn gives toward what it holds, but never about the jaws' own
     line;
  4. it takes its posture first and stands meanwhile; it ends at its
     distance, held fast where the hand stays put pushing its whole force
     or goes nowhere with its command as far ahead as it may go, out of
     reach, or -- a grip it began with lost -- where the hand is, and
     reports the way the hand was last going;
  5. a hand going on takes another posture from its arm as it is, never
     from a seed, never one it has left -- and a hand HELD, its arm reaching
     it, takes none: its command stays where the arm last reached, or backs
     off toward the hand, and pinned there it is held fast only pushing its
     force, else out of reach; a hand that holds nothing takes a posture
     only while it reads light, and one that is coming is given up where
     it reads a load, the body backing off until it reads none (#699);
  6. a grip is shut with the force asked, inside the gripper's sheet, and
     judged against it, on its squeeze's running mean;
  7. `spot` bows until it sees and stands up again, and says which way the
     tag's edges run; the humanoid keeps its posture to look with a hand
     out;
  8. a path's point with no turn keeps the one before.
"""

import math

import numpy as np
import pytest

from pluggybot.body import StubBody
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.procedure import steps as st

from test_hands import _bare, _bare_reach, _fly, _out_hand

H = np.array([0.30, 0.20, 0.95])
# a command as long as the slowest reading: every reading is the force as set
DT = max(rc.ADMIT_SMOOTH_S, rc.MEAN_S, rc.RISE_SMOOTH_S)


def _pulling(way, force=10.0, distance=0.2, give=True, rot=None, held=False):
  """A bare reach's left hand out at `H` and pulling along `way`, holding
  something where `held`: its senses answer `H` and `rot` unless a test
  moves them."""
  r = _bare_reach()
  rot = np.eye(3) if rot is None else rot
  _out_hand(r, H, rot)
  r.phase["left"] = "hold"
  r.force = {s: np.zeros(3) for s in hm.SIDES}
  r.grip_now = lambda side: (H.copy(), rot.copy())
  r.path_for = lambda side, poses, rot=None: tuple(float(v) for v in r.posture)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(): None
  r.grippers["left"].holding = held
  # ...and its arm reaching every command: the rules here are the pull's
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  assert r.pull("left", way, force, distance, give=give)
  return r


def _along(r, way):
  return float((r.cmd["left"].pos - H) @ (np.asarray(way) / np.linalg.norm(way)))


def test_a_pull_walks_while_it_pushes_light_stands_at_its_force_and_backs_off_past_it():
  way = np.array([0.0, 0.0, 1.0])
  r = _pulling(way)
  r._pulled("left", DT, H, np.eye(3))
  assert _along(r, way) == pytest.approx(rc.HOLD_SPEED * DT)
  most = 0.0
  for _ in range(40):
    if r.pulls["left"] is None:
      break
    r._pulled("left", DT, H, np.eye(3))
    most = max(most, _along(r, way)) if r.pulls["left"] is not None else most
  assert most == pytest.approx(rc.LEAD_MAX_M)
  r = _pulling(way)
  r.force["left"] = 10.0 * way
  r._pulled("left", DT, H, np.eye(3))
  assert _along(r, way) == pytest.approx(0.0)
  # ...past it faster than it walks in (#547: no faster, a body leaning on
  # a held hand kept the force over its ask)
  for force, pace in ((12.0, -0.4 * rc.BACK_SPEED), (20.0, -rc.BACK_SPEED), (40.0, -rc.BACK_SPEED)):
    r = _pulling(way)
    r.force["left"] = force * way
    r._pulled("left", DT, H, np.eye(3))
    assert _along(r, way) == pytest.approx(pace * rc.HOLD_SPEED * DT), force
  assert rc.BACK_SPEED > 1.0
  # ...at its speed to half its force, and slowing past it
  for share, pace in ((0.5, 1.0), (0.75, 0.5)):
    r = _pulling(way)
    r.force["left"] = share * 10.0 * way
    r._pulled("left", DT, H, np.eye(3))
    assert _along(r, way) == pytest.approx(pace * rc.HOLD_SPEED * DT), share


def test_a_pull_is_closed_on_its_force_a_moment_ahead_at_the_rate_it_rises():
  """Closed on its force as it stood, the move built 100-200 N/s on a
  locked bar and put 1.7 times its ask on it before it read the ask, even
  closed on the bar's true force (#547)."""
  way = np.array([0.0, 0.0, 1.0])
  assert rc.AHEAD_S > 0.0
  # 5 N rising from 3 slows it where 5 stood would not, 8 rising from 2 backs
  # it off under its ask of 10, and 4 falling from 6 walks it on at its speed
  for before, now in ((3.0, 5.0), (2.0, 8.0), (6.0, 4.0)):
    r = _pulling(way)
    r.force["left"] = before * way
    r._pulled("left", DT, H, np.eye(3))
    went = _along(r, way)
    r.force["left"] = now * way
    r._pulled("left", DT, H, np.eye(3))
    ahead = now + rc.AHEAD_S * (now - before) / DT
    x = 2.0 * (10.0 - ahead) / 10.0
    pace = min(1.0, x) if x >= 0.0 else rc.BACK_SPEED * max(-1.0, x)
    assert _along(r, way) - went == pytest.approx(pace * rc.HOLD_SPEED * DT), (before, now)


def test_a_hand_going_along_its_way_is_only_slowed_by_where_its_force_is_going():
  """A hand going along its way builds no force against what holds it: the
  whole body's reading rides 4-5 N on a hand moving in free air, and backed
  off on where that went, a 4 N pull up 0.3 m stopped after 1.1 cm (#547).
  So going, the force a moment ahead stands it at most, and it backs off
  past its force as read, at its speed."""
  way = np.array([0.0, 0.0, 1.0])
  for now, pace in ((8.0, 0.0), (12.0, -0.4)):
    r = _pulling(way, distance=1.0)
    r.force["left"] = 2.0 * way
    step = 1.1 * rc.GO_ON_M / 3.0
    for k in range(1, 4):
      r._pulled("left", DT, H + step * k * way, np.eye(3))
    went = _along(r, way)
    # rising from 2 N to `now` in one command: well past its ask, a moment on
    r.force["left"] = now * way
    r._pulled("left", DT, H + step * 4 * way, np.eye(3))
    assert _along(r, way) - went == pytest.approx(pace * rc.HOLD_SPEED * DT), now


def test_a_pull_reports_a_slower_reading_than_it_is_closed_on():
  """The loop reads the hand over `ADMIT_SMOOTH_S`; the hardest it pushed --
  `pull.force`, a procedure's "it pressed" -- and held fast over `MEAN_S`
  (in free air the whole body's reading rides 3.6 N on a 4 N pull, #547)."""
  assert rc.ADMIT_SMOOTH_S < rc.MEAN_S
  way = np.array([0.0, 0.0, 1.0])
  r = _pulling(way)
  r._pulled("left", rc.ADMIT_SMOOTH_S, H, np.eye(3))
  r.force["left"] = 10.0 * way
  r._pulled("left", rc.ADMIT_SMOOTH_S, H, np.eye(3))
  st = r.pulls["left"]
  assert float(st["f"] @ way) == pytest.approx(10.0)
  assert st["peak"] == pytest.approx(10.0 * rc.ADMIT_SMOOTH_S / rc.MEAN_S)


def test_a_giving_pull_follows_the_hand_across_its_way_and_a_holding_one_keeps_its_line():
  way, moved = np.array([0.0, 0.0, 1.0]), H + [0.0, 0.01, 0.0]
  r = _pulling(way)
  r._pulled("left", DT, moved, np.eye(3))
  assert r.cmd["left"].pos[1] == pytest.approx(moved[1])
  r = _pulling(way, give=False)
  r._pulled("left", DT, moved, np.eye(3))
  assert r.cmd["left"].pos[1] == pytest.approx(H[1])
  # ...no faster than its cap: unbounded, a lid let go of its weight fell
  r = _pulling(way)
  r._pulled("left", DT, H + [0.0, 0.05, 0.0], np.eye(3))
  assert np.linalg.norm(r.cmd["left"].pos - H) == pytest.approx(
    rc.ACROSS_SPEED * rc.HOLD_SPEED * DT)


def test_a_pulls_turn_gives_to_what_it_holds_but_never_about_the_jaws_line():
  """A lid's weight bent the wrist about the jaws' line, and a turn that
  gave there followed it 70 deg down and out of the arm's reach (#525)."""
  from pluggybot.evaluation.opener import rot_about
  for axis, gives in ((np.array([1.0, 0.0, 0.0]), False), (np.array([0.0, 0.0, 1.0]), True)):
    for give in (True, False):
      r = _pulling(np.array([0.0, 0.0, 1.0]), give=give)
      before = r.cmd["left"].rot.copy()
      r._pulled("left", DT, H, rot_about(axis, math.radians(10.0)) @ np.eye(3))
      turned = math.degrees(math.acos(min(1.0, (np.trace(before.T @ r.cmd["left"].rot) - 1) / 2)))
      want = rc.GIVE_RATE * 10.0 if gives and give else 0.0
      assert turned == pytest.approx(want, abs=1e-6), (axis, give)
  # ...toward what it holds, in the world's frame, off a grip turned as a
  # grip is: never away from it, never about its jaws' line
  from pluggybot.humanoid.arms import _rot_error
  tilt = rot_about(np.array([0.0, 1.0, 0.0]), math.radians(30.0))
  r = _pulling(np.array([0.0, 0.0, 1.0]), rot=tilt)
  before = r.cmd["left"].rot.copy()
  sensed = rot_about(np.array([0.0, 0.0, 1.0]), math.radians(10.0)) @ tilt
  r._pulled("left", DT, H, sensed)
  e = _rot_error(sensed, before)
  perp = e - (e @ before[:, 0]) * before[:, 0]
  want = rot_about(perp, rc.GIVE_RATE * float(np.linalg.norm(perp))) @ before
  assert np.allclose(r.cmd["left"].rot, want, atol=1e-9)


def test_a_pull_ends_at_its_distance_or_held_fast_pushing_its_whole_force():
  way = np.array([0.0, 0.0, 1.0])
  r = _pulling(way, distance=0.05)
  for k in range(1, 20):
    if r.pulls["left"] is None:
      break
    r._pulled("left", DT, H + 0.01 * k * way, np.eye(3))
  assert r.report["left"]["why"] == "distance" and r.report["left"]["went"] >= 0.05 - 1e-9
  r = _pulling(way)
  r.force["left"] = 9.0 * way
  for _ in range(int(rc.FAST_S / DT) + 2):
    if r.pulls["left"] is None:
      break
    r._pulled("left", DT, H, np.eye(3))
  assert r.report["left"]["why"] == "held fast" and r.report["left"]["force"] == 9.0
  # ...and a hand that moves, or pushes light, is not held fast
  r = _pulling(way)
  r.force["left"] = 5.0 * way
  for _ in range(int(rc.FAST_S / DT) + 2):
    r._pulled("left", DT, H, np.eye(3))
  assert r.pulls["left"] is not None
  r = _pulling(way, distance=0.5)
  r.force["left"] = 9.0 * way
  for k in range(1, int(rc.FAST_S / DT) + 3):
    r._pulled("left", DT, H + 0.01 * k * way, np.eye(3))
  assert r.pulls["left"] is not None
  # ...it ends out of reach where its arm stays out of reach
  r = _pulling(way)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.05, 0.0)
  for _ in range(int((rc.SETTLE_S + rc.BLOCKED_S) / DT) + 3):
    if r.pulls["left"] is None:
      break
    r._pulled("left", DT, H, np.eye(3))
  assert r.report["left"]["why"] == "out of reach"
  # ...and its report's way is the way the hand was last going, its own
  r = _pulling(way, distance=0.05)
  for k in range(1, 20):
    if r.pulls["left"] is None:
      break
    r._pulled("left", DT, H + 0.01 * k * np.array([1.0, 0.0, 1.0]), np.eye(3))
  assert r.report["left"]["way"] == pytest.approx([0.7071, 0.0, 0.7071], abs=1e-3)


def test_the_reachs_own_loop_runs_a_pull_as_a_force_move(monkeypatch):
  """Every rule above is `_pulled`'s: the loop must hand it a pull, and a
  carry to `_held`."""
  from types import SimpleNamespace as NS
  r = _pulling(np.array([0.0, 0.0, 1.0]))
  monkeypatch.setattr(rc.friction, "taken", lambda *a: 0.0)
  monkeypatch.setattr(rc.friction, "taken_by", lambda *a: 0.0)
  r._pose, r._trim = (lambda arms=None: None), (lambda dt: None)
  r.self_model.hand_force = lambda side, tau, motion=None: np.zeros(3)
  r.tau = r.qd = np.zeros(64)
  r.friction = None
  r.arms = {s: NS(command=lambda *a: None) for s in hm.SIDES}
  r.phase["right"], r.cmd["right"] = "blocked", r.cmd["left"]
  ran = []
  r._pulled = lambda side, dt, h, rot: ran.append("pulled") or 1.0
  r._held = lambda side, dt, h, rot: ran.append("held") or 1.0
  r._update(0.01)
  r.pulls["left"]["pull"] = None
  r._update(0.01)
  assert ran == ["pulled", "held"]


def test_a_pull_takes_its_posture_first_and_stands_still_meanwhile():
  """A posture changed partway jerks what the hand holds: the pull takes
  its first, the hand held still -- and not held fast -- while it comes."""
  r = _bare_reach()
  _out_hand(r, H, np.eye(3))
  r.phase["left"] = "hold"
  r.force = {s: np.zeros(3) for s in hm.SIDES}
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.path_for = lambda side, poses, rot=None: (0.0, 0.15, 0.0)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(): None
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  r._posture_held = lambda: True
  assert r.pull("left", np.array([0.0, 0.0, 1.0]), 10.0, 0.2)
  assert r.postures == [(0.0, 0.15, 0.0)]
  r._posture_held = lambda: False
  r.force["left"] = np.array([0.0, 0.0, 9.0])
  for _ in range(int(rc.FAST_S / DT) + 2):
    r._pulled("left", DT, H, np.eye(3))
  assert np.allclose(r.cmd["left"].pos, H) and r.pulls["left"] is not None


def _reaching_only(hand):
  """A solve that reaches `hand` (a list holding where the hand is) and
  misses every command a millimetre or more off it by 2 cm."""
  def solve(side, pos, rot=None, iters=None):
    off = float(np.linalg.norm(np.asarray(pos) - hand[0]))
    return np.zeros(len(hm.ARM)), (0.02 if off >= 1e-3 else 0.0), 0.0
  return solve


def test_a_held_hand_whose_arm_reaches_it_takes_no_posture_and_ends_held_fast():
  """Against a hand held, the command's lead is the solve's miss: postures
  taken for it bowed, crouched and stood the body up with the hand on a
  locked bar, 30-100 N on it for a pull asked 10-20, and 7 ways in 14 never
  ended (#547). Pinned there pushing its force it is held fast; pushing
  nothing -- in free air, past the arm's reach -- it can reach no further
  (it was "held fast" after 1.2 cm, #547)."""
  way = np.array([0.0, 0.0, 1.0])
  for force, why in ((9.0, "held fast"), (0.0, "out of reach")):
    r = _pulling(way)
    hand = [H.copy()]
    r.posture_for = lambda side, pos, rot=None, onward=False, past=(): (0.0, 0.3, 0.0)
    r._pulled("left", DT, H, np.eye(3))
    reached = r.cmd["left"].pos.copy()
    r.self_model.solve = _reaching_only(hand)
    # pushing a force under its ask that does not move the command (its
    # reading as it stands)
    r.force["left"] = force * way
    r.pulls["left"]["f"] = r.pulls["left"]["fm"] = r.force["left"].copy()
    for _ in range(int((rc.REPLAN_S + rc.FAST_S) / DT) + 2):
      if r.pulls["left"] is None:
        break
      r._pulled("left", DT, H, np.eye(3))
      if r.pulls["left"] is not None:
        assert np.allclose(r.cmd["left"].pos, reached)
    assert r.postures == [] and r.report["left"]["why"] == why, force
    assert r.report["left"]["force"] == force
  # ...but a hand going takes one, as one its arm cannot hold where it is
  for going, reaches in ((True, True), (False, False)):
    r = _pulling(way, distance=1.0)
    r.posture_for = lambda side, pos, rot=None, onward=False, past=(): (0.0, 0.3, 0.0)
    r._posture_held = lambda: True
    for k in range(1, int(rc.REPLAN_S / DT) + 2):
      at = H + (1.1 * rc.GO_ON_M * k * way if going else 0.0)
      hand[0] = at if reaches else at + 1.0
      r.self_model.solve = _reaching_only(hand)
      r._pulled("left", DT, at, np.eye(3))
      if r.postures:
        break
    assert r.postures == [(0.0, 0.3, 0.0)], (going, reaches)


def test_a_held_hand_backs_off_past_its_force_toward_where_it_is():
  """Held where the arm last reached, a pull on a locked bar stood at 21-24
  N for 20 while its body leaned on the hand (#547): backing off, its
  command goes back a share of the way to the hand, and its arm's joints as
  far toward those that reach it."""
  way = np.array([0.0, 0.0, 1.0])
  # (the solve that reaches the hand answers zeros: its arm a joint gap off)
  for gap in (0.01, 1.0):
    r = _pulling(way)
    r._pulled("left", DT, H, np.eye(3))
    lead = _along(r, way)
    reached = r.cmd["left"].pos.copy()
    r.self_model.solve = _reaching_only([H.copy()])
    r.q_cmd["left"] = np.full(len(hm.ARM), gap)
    # 11 N on an ask of 10, its readings as they stand: back off at
    # `BACK_SPEED` times its speed, a fifth of the way past its ask -- no
    # joint faster than `JOINT_RATE` (a setpoint is never written across a
    # gap)
    r.force["left"] = 11.0 * way
    r.pulls["left"]["f"] = r.pulls["left"]["fm"] = r.force["left"].copy()
    r._pulled("left", DT, H, np.eye(3))
    share = min(rc.BACK_SPEED * 0.2 * rc.HOLD_SPEED * DT / lead, rc.JOINT_RATE * DT / gap)
    assert 0.0 < share < 1.0
    assert np.allclose(r.cmd["left"].pos, reached + share * (H - reached)), gap
    assert np.allclose(r.q_cmd["left"], gap * (1.0 - share)), gap
  assert share == pytest.approx(rc.JOINT_RATE * DT)
  # ...and under its ask it stays where the arm last reached
  r.force["left"] = 5.0 * way
  r.pulls["left"]["f"] = r.pulls["left"]["fm"] = r.force["left"].copy()
  r.pulls["left"]["rise"] = 0.0
  at, q = r.cmd["left"].pos.copy(), r.q_cmd["left"].copy()
  r._pulled("left", DT, H, np.eye(3))
  assert np.allclose(r.cmd["left"].pos, at) and np.allclose(r.q_cmd["left"], q)


def test_a_pull_backs_off_past_its_force_while_its_body_takes_a_posture():
  """Stood still, it held on reading 15 times its force as a posture stood
  the body up with the hand on a locked bar (#547)."""
  way = np.array([0.0, 0.0, 1.0])
  for force, pace in ((20.0, -rc.BACK_SPEED), (5.0, 0.0)):
    r = _pulling(way)
    r.pulls["left"]["postured"] = 0.0
    r._posture_held = lambda: False
    r.force["left"] = force * way
    r._pulled("left", DT, H, np.eye(3))
    assert _along(r, way) == pytest.approx(pace * rc.HOLD_SPEED * DT), force


def _loaded(ask, share, way=(0.0, 1.0, 0.0)):
  """A reading `share` of a pull's load line (`PRESSED_SHARE` times its ask,
  of `PRESSED_ASK_N` at least), any way."""
  return share * rc.PRESSED_SHARE * max(ask, rc.PRESSED_ASK_N) * np.asarray(way)


def test_a_hand_that_holds_nothing_takes_a_posture_only_while_it_reads_light():
  """A posture bows, crouches or turns the body over a hand that rests on
  something, and where the arm can no longer follow the body bears on it:
  45-150 N down on a cupboard door's top for a 15-20 N pull, and a fall when
  the open hand slipped off (#699). At its start and on its way: none while
  the hand reads past `PRESSED_SHARE` times its ask, whichever way -- a
  hand that holds nothing; one that grips what it pulls takes its postures
  as it did (our door's lever press leans on its lever: two of its 72
  held-out doors opened only so)."""
  # ...a force the standing body holds, never a share of a small ask: twice
  # the most a procedure's pull asks, whatever it asks (a 10 N press that
  # opens its door read three times its ask while its posture came)
  assert rc.PRESSED_SHARE > 1.0 and rc.PRESSED_ASK_N == st.PULL_MOST_N
  line = rc.PRESSED_SHARE * st.PULL_MOST_N
  # its first posture: across its way, along it, and a small ask's
  for ask, read, grips, takes in (
      (10.0, _loaded(10.0, 1.1), False, False), (10.0, _loaded(10.0, 0.9), False, True),
      (10.0, _loaded(10.0, 1.1, (0.0, 0.0, -1.0)), False, False),
      (4.0, np.array([0.0, 0.9 * line, 0.0]), False, True),
      (4.0, np.array([0.0, 1.1 * line, 0.0]), False, False),
      (30.0, np.array([0.0, 1.1 * line, 0.0]), False, True),
      (30.0, _loaded(30.0, 1.1), False, False),
      (10.0, _loaded(10.0, 3.0), True, True)):
    r = _bare_reach()
    _out_hand(r, H, np.eye(3))
    r.phase["left"] = "hold"
    r.force = {s: np.zeros(3) for s in hm.SIDES}
    r.force["left"] = read
    r.grip_now = lambda side: (H.copy(), np.eye(3))
    r.path_for = lambda side, poses, rot=None: (0.0, 0.15, 0.0)
    r._posture_held = lambda: True
    r.grippers["left"].holding = grips
    assert r.pull("left", np.array([0.0, 0.0, 1.0]), ask, 0.2)
    assert r.postures == ([(0.0, 0.15, 0.0)] if takes else []), (ask, read, grips)
    assert ("postured" in r.pulls["left"]) is takes
  # on its way: a hand its arm cannot hold where it is takes one reading
  # light (`test_a_held_hand_whose_arm_reaches_it...`), none reading a load
  way = np.array([0.0, 0.0, 1.0])
  for share, grips, takes in ((0.9, False, True), (1.1, False, False), (3.0, True, True)):
    r = _pulling(way, distance=1.0, held=grips)
    r.posture_for = lambda side, pos, rot=None, onward=False, past=(): (0.0, 0.3, 0.0)
    r._posture_held = lambda: True
    r.self_model.solve = _reaching_only([H + 1.0])
    r.force["left"] = _loaded(10.0, share)
    for _ in range(int(rc.REPLAN_S / DT) + 2):
      if r.pulls["left"] is None or r.postures:
        break
      r._pulled("left", DT, H, np.eye(3))
    assert r.postures == ([(0.0, 0.3, 0.0)] if takes else []), (share, grips)


def test_a_posture_is_given_up_where_the_hand_reads_a_load_while_it_comes():
  """Not at the ask alone: a hand reading little as its posture is asked is
  loaded as the body moves (the weak form flown on #699: no fall, the loads
  as before). The body backs off toward the posture the pull began in --
  only until the hand reads no more than the ask again, `PRESSED_ASK_N` at
  least -- and is held there, the hand waiting on it, that pull taking no
  other. Held where it had got to, a body 1 cm into its posture stayed
  leant on a lid's knob at 80-92 N; sent all the way back, the waist swung
  a low arm into the counter."""
  way, got_to = np.array([0.0, 0.0, 1.0]), (-0.05, 0.1, 0.2)
  # what the hand may still read, backed off: 20 N, though the pull asks 10
  # (held at 18, it reads past its ask)
  ask = rc.PRESSED_ASK_N * way

  def pulling(held=True, grips=False):
    r = _bare_reach()
    _out_hand(r, H, np.eye(3))
    r.phase["left"] = "hold"
    r.force = {s: np.zeros(3) for s in hm.SIDES}
    r.grippers["left"].holding = grips
    r.grip_now = lambda side: (H.copy(), np.eye(3))
    r.path_for = lambda side, poses, rot=None: (0.0, 0.15, 0.0)
    r.posture_for = lambda side, pos, rot=None, onward=False, past=(): (0.0, 0.3, 0.0)
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
    r.posture_now = lambda: np.array(got_to)
    r._posture_held = lambda: held             # ...the posture the pull begins in
    assert r.pull("left", way, 10.0, 0.2)
    r._posture_held = lambda: False            # ...and its own is coming
    return r

  def read(r, force, commands=2):
    r.force["left"] = np.asarray(force, dtype=float)
    for _ in range(commands):
      r._pulled("left", DT, H, np.eye(3))
    return r.pulls["left"]

  # a light hand waits its posture out, as it always did
  r = pulling()
  st_ = read(r, _loaded(10.0, 0.9), 5)
  assert r.postures == [(0.0, 0.15, 0.0)] and not st_.get("given")
  # a hand that reads a load while it comes: the body backs off toward where
  # the pull began, once, the hand still waiting
  st_ = read(r, _loaded(10.0, 1.1), 5)
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)] and st_["given"] and st_["backing"]
  assert st_["postured"] == pytest.approx(st_["t"] - 4 * DT) and _along(r, way) <= 0.0
  # ...as long as the hand reads more than the ask, whichever way
  st_ = read(r, 1.1 * rc.PRESSED_ASK_N * np.array([0.0, 1.0, 0.0]), 3)
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)] and st_["backing"]
  # ...and held where it has got to once it reads no more
  st_ = read(r, 0.9 * ask)
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0), got_to] and not st_["backing"]
  # ...once: loaded again, it is not sent on or back, and takes no other
  # posture, its arm missing and its hand light again
  read(r, _loaded(10.0, 1.5), 3)
  r.self_model.solve = _reaching_only([H + 1.0])
  st_ = read(r, np.zeros(3), int(rc.SETTLE_S / DT))
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0), got_to]
  # ...nor the time a posture is given to come: an arm that cannot follow
  # from where the body is held is out of reach now -- where one whose
  # posture is still coming, or whose body still backs off, is waited on
  for given, backing, ends in ((True, False, True), (True, True, False), (False, False, False)):
    r = pulling()
    if given:
      read(r, _loaded(10.0, 1.1))
      read(r, (1.1 if backing else 0.9) * ask)
      assert r.pulls["left"]["given"] and r.pulls["left"]["backing"] is backing
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (
      np.zeros(len(hm.ARM)), 1.5 * rc.BLOCKED_M, 0.0)
    for _ in range(int((rc.SETTLE_S + rc.BLOCKED_S) / DT) + 3):
      if r.pulls["left"] is None:
        break
      r._pulled("left", DT, H, np.eye(3))
    assert (r.pulls["left"] is None) is ends, (given, backing)
    assert not ends or r.report["left"]["why"] == "out of reach"
  # a body back where the pull began is there: nothing more is asked of it
  r = pulling()
  read(r, _loaded(10.0, 1.1))
  r._posture_held = lambda: True
  st_ = read(r, _loaded(10.0, 1.1))
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)] and not st_["backing"]
  # one still coming as the pull began: back toward where the body had got to
  r = pulling(held=False)
  read(r, _loaded(10.0, 1.1))
  assert r.postures == [(0.0, 0.15, 0.0), got_to]
  # a posture taken on its way is given up so too, back where it was asked
  r = _pulling(way, distance=1.0)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(): (0.0, 0.3, 0.0)
  r.posture_now = lambda: np.array(got_to)
  r._posture_held = lambda: True
  r.self_model.solve = _reaching_only([H + 1.0])
  for _ in range(int(rc.REPLAN_S / DT) + 2):
    r._pulled("left", DT, H, np.eye(3))
    if r.postures:
      break
  assert r.postures == [(0.0, 0.3, 0.0)]
  r._posture_held = lambda: False
  read(r, _loaded(10.0, 1.1))
  assert r.postures == [(0.0, 0.3, 0.0), (0.0, 0.0, 0.0)]
  # ...and one that has come is the body's: a load then gives nothing up
  r = pulling()
  r._posture_held = lambda: True
  read(r, _loaded(10.0, 3.0))
  assert r.postures == [(0.0, 0.15, 0.0)]
  # ...nor does a hand that grips what it pulls, its posture coming
  r = pulling(grips=True)
  st_ = read(r, _loaded(10.0, 3.0), 5)
  assert r.postures == [(0.0, 0.15, 0.0)] and st_ is not None and not st_.get("given")


#: A carry's load line: `CARRY_PRESSED_SHARE` of `PRESSED_ASK_N`, any way.
CARRY_LINE = rc.CARRY_PRESSED_SHARE * rc.PRESSED_ASK_N


def _carrying_open(read=(0.0, 0.0, 0.0), grips=False, verb=True, start=(0.0, 0.0, 0.0)):
  """A bare reach's left hand out at `H`, carried 5 cm up (`carry`), as a
  procedure's verb where `verb`, reading `read` as it is asked, holding
  something where `grips`; `start` the posture its plan finds for the end."""
  r = _bare_reach()
  _out_hand(r, H, np.eye(3))
  r.phase["left"] = "hold"
  r.force["left"] = np.asarray(read, dtype=float)
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: start
  r._posture_held = lambda: True
  # ...the body in the posture it holds
  r.posture_now = lambda: np.array(r.posture, dtype=float)
  r.grippers["left"].holding = grips
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  assert r.carry("left", H + np.array([0.0, 0.0, 0.05]), verb=verb)
  return r


def test_a_carry_of_a_hand_that_holds_nothing_takes_a_posture_only_while_it_reads_light():
  """#699 on a carry: Rowan's open hand at a cube's board read 25-35 N while
  a `move_hand` took four postures, crouching 0.16-0.22 m and bowing 0.55-0.80
  rad, and the body went over backward (2 of 24 flown at the live draw); the
  pull's 40 N line refused none of them. A procedure's carry of a hand that
  holds nothing takes none while the hand reads past `PRESSED_ASK_N` -- at its
  start and on its way -- a hand that grips what it carries, and the loop's
  own carry (a charge's), as they did."""
  assert CARRY_LINE == rc.PRESSED_ASK_N == st.PULL_MOST_N
  way = np.array([0.0, 1.0, 0.0])
  # its first posture: across its way, along it -- the one it holds, re-asked
  for share, grips, verb, takes in ((0.9, False, True, True), (1.1, False, True, False),
                                    (1.1, True, True, True), (1.1, False, False, True)):
    r = _carrying_open(share * CARRY_LINE * way, grips, verb, start=(0.0, 0.15, 0.0))
    assert r.postures[-1] == ((0.0, 0.15, 0.0) if takes else (0.0, 0.0, 0.0)), (share, grips, verb)
    assert ("postured" in r.pulls["left"]) is takes
    assert r.pulls["left"].get("loaded", False) is not takes
  # on its way: an arm that misses from where the body stands takes another
  # posture reading light, none reading a load
  for share, grips, verb, takes in ((0.9, False, True, True), (1.1, False, True, False),
                                    (1.1, True, True, True), (1.1, False, False, True)):
    r = _carrying_open(grips=grips, verb=verb)
    r.pulls["left"]["fixed"] = False
    r.force["left"] = share * CARRY_LINE * np.array([0.0, 0.0, -1.0])
    r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: (0.0, 0.3, 0.0)
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (
      np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
    for _ in range(int(rc.REPLAN_S / DT) + 2):
      if r.pulls["left"] is None or (0.0, 0.3, 0.0) in r.postures:
        break
      r._held("left", DT, H, np.eye(3))
    assert ((0.0, 0.3, 0.0) in r.postures) is takes, (share, grips, verb)
  # ...and how it ends says it read a load: its words, where another posture
  # would have reached (`steps.MOVE_LOADED`)
  r = _carrying_open(1.1 * CARRY_LINE * way)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.BLOCKED_M, 0.0)
  for _ in range(int((rc.SETTLE_S + rc.BLOCKED_S) / DT) + 3):
    if r.pulls["left"] is None:
      break
    r._held("left", DT, H, np.eye(3))
  assert r.report["left"]["why"] == "out of reach" and r.report["left"]["loaded"]
  assert r.touched["left"], "...and its way home is a touched hand's (#837)"
  r = _carrying_open(0.9 * CARRY_LINE * way)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.BLOCKED_M, 0.0)
  for _ in range(int((rc.SETTLE_S + rc.BLOCKED_S) / DT) + 3):
    if r.pulls["left"] is None:
      break
    r._held("left", DT, H, np.eye(3))
  assert r.report["left"]["why"] == "out of reach" and "loaded" not in r.report["left"]
  assert not r.touched["left"]
  # ...nor is one that got there, whatever it read on its way
  r = _carrying_open(1.1 * CARRY_LINE * way, start=(0.0, 0.15, 0.0))
  r._end("left", "arrived", H, np.eye(3), at_goal=True)
  assert r.report["left"]["loaded"] and not r.touched["left"]


def test_a_carry_refused_a_posture_for_a_load_takes_one_as_soon_as_it_reads_light():
  """On a straight carry's way, none while the hand reads a load, as a
  pull's: asked again at the next command that reads light, never a
  replan's whole second later -- and a posture decided since reading
  light withheld nothing, so how the carry ends says nothing of a load
  (rounds 1 and 2 of #699's carry review). A path's or a turned carry's
  posture is chosen once, as it is asked."""
  def hold(height, pitch, waist=0.0):
    r.postures.append((height, pitch, waist))
    r.posture = np.array([height, pitch, waist])

  r = _carrying_open()
  r.hold_posture = hold
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: (0.0, 0.3, 0.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
  r.force["left"] = 1.1 * CARRY_LINE * np.array([0.0, 0.0, -1.0])
  r._held("left", DT, H, np.eye(3))
  assert (0.0, 0.3, 0.0) not in r.postures and r.pulls["left"]["loaded"]
  r.force["left"] = np.zeros(3)
  r._held("left", DT, H, np.eye(3))
  assert r.postures[-1] == (0.0, 0.3, 0.0) and "loaded" not in r.pulls["left"]
  # ...refused at its ask, then taken reading light: out of reach from there
  # says what it always said
  r = _carrying_open(1.1 * CARRY_LINE * np.array([0.0, 1.0, 0.0]), start=(0.0, 0.15, 0.0))
  r.hold_posture = hold
  assert r.pulls["left"]["loaded"]
  r.force["left"] = np.zeros(3)
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: (0.0, 0.3, 0.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.BLOCKED_M, 0.0)
  for _ in range(int((rc.POSTURE_WAIT_S + rc.BLOCKED_S) / DT) + 5):
    if r.pulls["left"] is None:
      break
    r._held("left", DT, H, np.eye(3))
  assert (0.0, 0.3, 0.0) in r.postures
  assert r.report["left"]["why"] == "out of reach" and "loaded" not in r.report["left"]


def test_a_loaded_carry_the_other_hands_grip_keeps_stays_where_the_body_has_got_to():
  """#719's option 2 first: with the other hand out holding something and
  the body still coming into the posture it was asked, a carry of an open
  hand reading a load takes the posture #719 keeps it in -- where the body
  has got to -- never the one it was going to: a rise and a turn asked with
  the other hand's jaws on a lever tipped the body over backward."""
  got_to = (-0.05, 0.1, 0.0)
  r = _bare_reach()
  _out_hand(r, H, np.eye(3))
  r.phase["left"] = "hold"
  r.goal["right"], r.phase["right"] = rc.HandGoal(np.array([0.4, -0.2, 0.9])), "hold"
  r.grippers["right"].holding = True
  r.posture = np.array([0.0, 0.3, 0.0])
  r.posture_now = lambda: np.array(got_to)
  r._posture_held = lambda: False
  r.force["left"] = 1.1 * CARRY_LINE * np.array([0.0, 1.0, 0.0])
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.posture_for = r.path_for = lambda *a, **kw: (0.0, 0.3, 0.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  assert r.carry("left", H + np.array([0.0, 0.0, 0.05]), verb=True)
  assert r.kept_by["left"] == "right" and r.postures == [got_to]


def test_a_loaded_carry_asks_where_the_body_is_and_refuses_an_end_no_posture_reaches():
  """Round 2 of #699's carry review. Loaded as it is asked, the other hand
  holding nothing: a body still coming into the posture it was asked is
  held where it has got to, the hand waiting on it -- re-asked the posture
  it was going to, it went on bowing over the loaded hand, and no give-up
  could come -- and within `POSTURE_TOL` of it, that posture (a trunk that
  only sways). Its plan is made first, as any carry's: an end no posture
  reaches is refused, nothing moved, as it always was; and the carry is
  `loaded` only where it withheld a posture its plan found."""
  way = np.array([0.0, 1.0, 0.0])
  got_to = (-0.05, 0.1, 0.0)

  def asking(now, plan, read=1.1):
    r = _bare_reach()
    _out_hand(r, H, np.eye(3))
    r.phase["left"] = "hold"
    r.posture = np.array([0.0, 0.3, 0.0])
    r.posture_now = lambda: np.array(now)
    r._posture_held = lambda: False
    r.force["left"] = read * CARRY_LINE * way
    r.grip_now = lambda side: (H.copy(), np.eye(3))
    r.posture_for = r.path_for = lambda *a, **kw: plan
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
    return r, r.carry("left", H + np.array([0.0, 0.0, 0.05]), verb=True)

  # still coming: held where it has got to, waiting on it, a posture withheld
  r, ok = asking(got_to, (0.0, 0.3, 0.0))
  assert ok and r.postures == [got_to] and "postured" in r.pulls["left"] and r.pulls["left"]["loaded"]
  # ...within POSTURE_TOL of the one it holds: that one, nothing new to wait on
  near = tuple(float(v) for v in np.array([0.0, 0.3, 0.0]) + 0.5 * np.array(rc.POSTURE_TOL))
  for plan, withheld in (((0.0, 0.3, 0.0), False), ((0.0, 0.15, 0.0), True)):
    r, ok = asking(near, plan)
    assert ok and r.postures == [(0.0, 0.3, 0.0)] and "postured" not in r.pulls["left"]
    assert r.pulls["left"].get("loaded", False) is withheld, plan
  # an end no posture reaches: refused, nothing moved, loaded or light
  for read in (1.1, 0.9):
    r, ok = asking(near, None, read)
    assert not ok and r.postures == [] and r.report["left"]["why"] == "out of reach"
    assert r.report["left"]["moved"] == 0.0 and r.phase["left"] == "hold"
  # a replan decided reading light, whatever it finds, withheld nothing for a load
  r = _carrying_open()
  r.pulls["left"]["fixed"] = False
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: None
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
  r.force["left"] = 1.1 * CARRY_LINE * way
  r._held("left", DT, H, np.eye(3))
  assert r.pulls["left"]["loaded"]
  r.force["left"] = np.zeros(3)
  r._held("left", DT, H, np.eye(3))
  assert "loaded" not in r.pulls["left"]


def test_a_carrys_posture_is_given_up_where_its_open_hand_reads_a_load_while_it_comes():
  """As a pull's (#699): the body backs off toward the posture the carry
  began in only until the hand reads no more than the line, and is held
  there, the hand waiting on it; that carry takes no other -- and once it
  is held, an arm that cannot follow is out of reach. A hand that grips
  what it carries, and the loop's own carry, wait their postures out."""
  way, got_to = np.array([0.0, 0.0, -1.0]), (-0.05, 0.1, 0.0)

  def carrying(grips=False, verb=True):
    r = _carrying_open(grips=grips, verb=verb, start=(0.0, 0.15, 0.0))
    assert r.postures == [(0.0, 0.15, 0.0)]
    assert r.pulls["left"].get("began") == ((0.0, 0.0, 0.0) if verb and not grips else None)
    r.posture_now = lambda: np.array(got_to)
    r._posture_held = lambda: False             # ...its posture coming
    return r

  def read(r, force, commands=2):
    r.force["left"] = np.asarray(force, dtype=float)
    for _ in range(commands):
      r._held("left", DT, H, np.eye(3))
    return r.pulls["left"]

  # a light hand waits its posture out, the hand still
  r = carrying()
  st_ = read(r, 0.9 * CARRY_LINE * way, 5)
  assert r.postures == [(0.0, 0.15, 0.0)] and not st_.get("given")
  assert np.allclose(r.cmd["left"].pos, H)
  # loaded while it comes: back toward where the carry began, once
  st_ = read(r, 1.1 * CARRY_LINE * way, 5)
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)] and st_["given"] and st_["backing"]
  assert np.allclose(r.cmd["left"].pos, H)
  # ...whichever way it reads it, and held where it has got to once it reads no more
  st_ = read(r, 1.1 * CARRY_LINE * np.array([1.0, 0.0, 0.0]), 3)
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)] and st_["backing"]
  st_ = read(r, 0.9 * CARRY_LINE * way)
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0), got_to] and not st_["backing"]
  # ...and takes no other, its arm missing and its hand light again
  r.pulls["left"]["fixed"] = False
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: (0.0, 0.3, 0.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
  read(r, np.zeros(3), int(2 * rc.REPLAN_S / DT))
  assert r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0), got_to]
  # ...nor the time a posture is given to come: held, an arm that cannot
  # follow is out of reach now, where one still backing off is waited on
  for backing, ends in ((False, True), (True, False)):
    r = carrying()
    read(r, 1.1 * CARRY_LINE * way)
    read(r, (1.1 if backing else 0.9) * CARRY_LINE * way)
    assert r.pulls["left"]["given"] and r.pulls["left"]["backing"] is backing
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (
      np.zeros(len(hm.ARM)), 1.5 * rc.BLOCKED_M, 0.0)
    for _ in range(int((rc.SETTLE_S + rc.BLOCKED_S) / DT) + 3):
      if r.pulls["left"] is None:
        break
      r._held("left", DT, H, np.eye(3))
    assert (r.pulls["left"] is None) is ends, backing
    assert not ends or r.report["left"]["why"] == "out of reach"
  # a hand that grips what it carries, and the loop's own carry, wait it out
  for grips, verb in ((True, True), (False, False)):
    r = carrying(grips, verb)
    st_ = read(r, 3.0 * CARRY_LINE * way, 5)
    assert r.postures == [(0.0, 0.15, 0.0)] and not st_.get("given"), (grips, verb)




def test_a_carrys_posture_is_given_up_only_for_a_load_held_past_mean_s():
  """Review round 3 of #699's carry, its third finding: a give-up reads the
  body's estimate taken as still, while the trunk moves. Flown in free air,
  bowing to 0.95 rad, crouching 0.25 m and turning 30 deg on purpose -- 6,966
  commands with nothing touching the hand -- its `MEAN_S` mean read at most
  16.4 N (its raw reading to 81 N): within a quarter of the line. So a posture
  coming is given up only for a load the hand has read past the line for
  `MEAN_S` running: a shorter knock gives nothing up, the posture comes; a
  load held gives it up after `MEAN_S`."""
  dt = rc.MEAN_S / 10
  way = np.array([0.0, 0.0, -1.0])

  def carrying():
    r = _carrying_open(start=(0.0, 0.15, 0.0))
    r.posture_now = lambda: np.array((-0.05, 0.1, 0.0))
    r._posture_held = lambda: False             # ...its posture coming
    return r

  # a knock: past the line for 0.04 s, its mean 3 commands more -- and again:
  # two knocks are not one load held
  r = carrying()
  for share in (1.5, 3.0):
    r.force["left"] = share * CARRY_LINE * way
    for _ in range(4):
      r._held("left", dt, H, np.eye(3))
    r.force["left"] = np.zeros(3)
    for _ in range(10):
      r._held("left", dt, H, np.eye(3))
  assert not r.pulls["left"].get("given") and r.postures == [(0.0, 0.15, 0.0)]
  # a load held: given up once it has read past the line for MEAN_S
  r = carrying()
  r.force["left"] = 1.5 * CARRY_LINE * way
  n = 0
  while not r.pulls["left"].get("given"):
    r._held("left", dt, H, np.eye(3))
    n += 1
    assert n < 50
  assert n == 10 and r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)]



def test_a_carry_reads_a_load_only_where_the_whole_bodys_balance_closes():
  """Review round 3's third finding, flown: a turned carry from the stand into (-0.2 m, 0.55 rad, waist
  -15 deg) in free air -- nothing touching the robot anywhere but its soles -- read 430 N on 25 commands
  whose whole-body balance did not close (`arms.SelfModel.felt` reads nothing there, and the arm's own
  estimate, which takes the body as still, stands), its mean past the line for 0.21 s, and the posture
  was given up; on the commands that closed it read at most 25 N, its mean at most 10. A carry's load is
  read only off the whole body's balance where it closes (`Reach.closed`): a command whose balance does
  not close reads nothing -- the mean and its run past the line held as they were -- at its ask too."""
  dt = rc.MEAN_S / 10
  way = np.array([0.0, 0.0, -1.0])
  # at its ask: a reading past the line that did not close withholds nothing
  for closes, withheld in ((True, True), (False, False)):
    r = _bare_reach()
    r.closed = {s: closes for s in hm.SIDES}
    r = _asked_loaded((0.0, 0.3, 0.0), reach=r)
    assert bool(r.pulls["left"].get("loaded")) is withheld, closes
    assert r.postures == ([(0.0, 0.3, 0.0)] if withheld else [(-0.2, 0.55, 0.0)])

  def carrying():
    r = _carrying_open(start=(0.0, 0.15, 0.0))
    r.posture_now = lambda: np.array((-0.05, 0.1, 0.0))
    r._posture_held = lambda: False             # ...its posture coming
    return r

  def read(r, force, closes, n):
    r.force["left"], r.closed["left"] = np.asarray(force, dtype=float), closes
    for _ in range(n):
      r._held("left", dt, H, np.eye(3))

  # on its way: a load read only where the balance does not close gives nothing up
  r = carrying()
  read(r, 20.0 * CARRY_LINE * way, False, 30)
  assert not r.pulls["left"].get("given") and r.postures == [(0.0, 0.15, 0.0)]
  # ...and holds the mean and its run as they were: past the line for half of MEAN_S, then not
  # closing, then past it again, it is given up as the run reaches MEAN_S
  r = carrying()
  read(r, 1.5 * CARRY_LINE * way, True, 5)
  read(r, np.zeros(3), False, 20)
  assert not r.pulls["left"].get("given")
  read(r, 1.5 * CARRY_LINE * way, True, 4)
  assert not r.pulls["left"].get("given")
  read(r, 1.5 * CARRY_LINE * way, True, 1)
  assert r.pulls["left"]["given"] and r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)]
  # ...and loaded, it stays loaded through a command that does not close: no posture planned on it
  r = _carrying_open()
  r.pulls["left"]["fixed"] = False
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: (0.0, 0.3, 0.0)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
  read(r, 1.1 * CARRY_LINE * way, True, 1)
  read(r, np.zeros(3), False, 1)
  assert (0.0, 0.3, 0.0) not in r.postures and r.pulls["left"]["loaded"]
  read(r, np.zeros(3), True, 1)
  assert r.postures[-1] == (0.0, 0.3, 0.0)



def test_a_carry_ended_while_it_backs_off_is_held_where_the_body_has_got_to():
  """Review round 4 of #699's carry: a carry that ends from outside -- a stop condition, its
  patience, its feet -- while its body backs off a posture given up left the body walking all the way
  back to where the carry began, the hand held where it was: sent all the way back, a pull's waist
  swung a low arm into the counter (935 N). Ended so, the body is held where it has got to, as the
  back-off itself holds it."""
  way, got_to = np.array([0.0, 0.0, -1.0]), (-0.05, 0.1, 0.0)
  for why in ("out of time", "feet moved", st.UNTIL):
    r = _carrying_open(start=(0.0, 0.15, 0.0))
    r.posture_now = lambda: np.array(got_to)
    r._posture_held = lambda: False
    r.force["left"] = 1.1 * CARRY_LINE * way
    r._held("left", DT, H, np.eye(3))
    assert r.pulls["left"]["backing"] and r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)]
    r.stop("left", why)
    assert r.pulls["left"] is None and r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0), got_to], why
  # ...a carry not backing off ends as it always did, its posture as it was
  r = _carrying_open(start=(0.0, 0.15, 0.0))
  r.posture_now = lambda: np.array(got_to)
  r._posture_held = lambda: False
  r._held("left", DT, H, np.eye(3))
  r.stop("left", "out of time")
  assert r.postures == [(0.0, 0.15, 0.0)]


def test_a_load_withheld_at_the_ask_is_held_through_commands_that_do_not_close():
  """Review round 4 of #699's carry: withheld at its ask for a load, a carry kept no mean, so where
  its next commands' balance did not close it read light, and a replan -- or a path's planning again --
  took the very posture withheld over the loaded hand. The ask's reading is the mean it holds."""
  for turns in (None, [np.eye(3)]):
    r = _asked_loaded((0.0, 0.3, 0.0), turns=turns)
    assert r.pulls["left"]["loaded"] and r.postures == [(0.0, 0.3, 0.0)]
    r.pulls["left"]["fixed"] = turns is not None
    r.self_model.solve = lambda side, pos, rot=None, iters=None: (
      np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
    r.force["left"], r.closed["left"] = np.zeros(3), False
    for _ in range(3):
      r._held("left", DT, H, np.eye(3))
    assert r.postures == [(0.0, 0.3, 0.0)] and r.pulls["left"]["loaded"], turns
    # ...until a command that closes reads it light
    r.closed["left"] = True
    r._held("left", DT, H, np.eye(3))
    assert r.postures == [(0.0, 0.3, 0.0), (-0.1, 0.5, 0.0)], turns



def test_a_carrys_back_off_goes_on_only_while_a_command_that_closes_reads_the_load():
  """The bar of 11-24 (hc door_31): a give-up as the body rose out of a deep bow and turn, then the balance
  stopped closing, and the mean -- held as it was -- kept the back-off going: the body was walked all the way
  back into the bow it had begun in, and the run fell 28 s later. A back-off goes on only while a command
  whose balance closes reads the load; one that does not close, as one that reads light, ends it where the
  body has got to."""
  way, got_to = np.array([0.0, 0.0, -1.0]), (-0.05, 0.1, 0.0)
  for closes_after, backing in ((False, False), (True, True)):
    r = _carrying_open(start=(0.0, 0.15, 0.0))
    r.posture_now = lambda: np.array(got_to)
    r._posture_held = lambda: False             # ...its posture coming
    r.force["left"] = 1.5 * CARRY_LINE * way
    r._held("left", DT, H, np.eye(3))
    assert r.pulls["left"]["backing"] and r.postures == [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)]
    r.closed["left"] = closes_after
    r._held("left", DT, H, np.eye(3))
    assert r.pulls["left"]["backing"] is backing, closes_after
    assert r.postures == ([(0.0, 0.15, 0.0), (0.0, 0.0, 0.0)] if backing
                          else [(0.0, 0.15, 0.0), (0.0, 0.0, 0.0), got_to]), closes_after


def _asked_loaded(now, turns=None, read=1.1, reach=None):
  """A bare reach's left hand out at `H`, an open hand reading `read` times
  the carry's line as a carry 5 cm up is asked (a procedure's), the body
  `now` -- standing where it holds (0, 0.3, 0) or, elsewhere, still coming
  into it -- its plan (-0.2, 0.55, 0), any plan after it (-0.1, 0.5, 0);
  every posture held recorded and held as a `Reach` holds it. Turned where
  `turns` (a path's or a turned carry's); on `reach` where given."""
  r = _bare_reach() if reach is None else reach
  _out_hand(r, H, np.eye(3))
  r.phase["left"] = "hold"
  r.posture = np.array([0.0, 0.3, 0.0])

  def hold(height, pitch, waist=0.0):
    r.postures.append((height, pitch, waist))
    r.posture = np.array([height, pitch, waist])

  r.hold_posture = hold
  r.posture_now = lambda: np.array(now)
  r._posture_held = lambda: tuple(now) == (0.0, 0.3, 0.0)
  r.force["left"] = read * CARRY_LINE * np.array([0.0, 1.0, 0.0])
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.planned = []

  def plan(side, poses, rot=None, **kw):
    r.planned.append([np.array(p, dtype=float) for p in poses])
    return (-0.2, 0.55, 0.0) if len(r.planned) == 1 else (-0.1, 0.5, 0.0)

  r.path_for = r.posture_for = plan
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  assert r.carry("left", H + np.array([0.0, 0.0, 0.05]), turns=turns, verb=True)
  return r


def test_a_posture_withheld_at_a_loaded_ask_is_no_posture_given_up():
  """Review round 3 of #699's carry, its first finding: asked loaded while
  the body still came into a posture, a carry held the body where it had got
  to -- and on its first command, the hand still loaded as the body settled
  there, gave that up as if a posture had come, and so took no posture for
  the rest of the carry, light or not (W1's draws k1, k4 and k20). The body
  held where it stood is no posture coming: nothing is given up there; once
  the hand reads light a posture is asked again, and THAT one, loaded as it
  comes, is given up, back where the carry began."""
  got_to = (-0.05, 0.1, 0.0)
  r = _asked_loaded(got_to)
  assert r.postures == [got_to] and r.pulls["left"]["loaded"]
  for _ in range(5):
    r._held("left", DT, H, np.eye(3))
  st_ = r.pulls["left"]
  assert not st_.get("given") and not st_.get("backing") and r.postures == [got_to]
  # light, its arm missing: a posture is asked again, and taken
  r.force["left"] = np.zeros(3)
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (
    np.zeros(len(hm.ARM)), 2.0 * rc.REPLAN_M, 0.0)
  r._held("left", DT, H, np.eye(3))
  assert r.postures == [got_to, (-0.1, 0.5, 0.0)] and "loaded" not in r.pulls["left"]
  # ...and loaded as it comes, given up: back where the carry began
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  r.force["left"] = 1.1 * CARRY_LINE * np.array([0.0, 1.0, 0.0])
  for _ in range(3):
    r._held("left", DT, H, np.eye(3))
  assert r.pulls["left"]["given"] and r.postures == [got_to, (-0.1, 0.5, 0.0), got_to]


def test_a_path_withheld_at_a_loaded_ask_plans_its_posture_again_once_light():
  """Review round 3 of #699's carry, its second finding: whether the ask
  withholds a posture rests on one reading, and a path's or a turned carry's
  -- which plans no posture on its way -- kept that for the whole move: a
  knock at the ask, or a load just let go of, held the body in a posture the
  path could not be followed from. Withheld so, its posture is planned
  again over what is left of the path -- from the command on -- at the first
  command that reads light, and taken; once: loaded again and light again,
  nothing more is planned. Asked light, a path is planned once, as it always
  was."""
  end = H + np.array([0.0, 0.0, 0.05])
  for now in ((0.0, 0.3, 0.0), (-0.05, 0.1, 0.0)):
    r = _asked_loaded(now, turns=[np.eye(3)])
    st_ = r.pulls["left"]
    assert st_["fixed"] and st_["loaded"] and len(r.planned) == 1 and r.postures == [now]
    for _ in range(3):
      r._held("left", DT, H, np.eye(3))
    assert len(r.planned) == 1 and r.postures == [now], now
    r.force["left"] = np.zeros(3)
    r._held("left", DT, H, np.eye(3))
    assert len(r.planned) == 2 and r.postures == [now, (-0.1, 0.5, 0.0)], now
    assert np.allclose(r.planned[1][0], r.cmd["left"].pos) and np.allclose(r.planned[1][-1], end)
    assert "loaded" not in r.pulls["left"] and r.pulls["left"]["postured"] > 0.0
    r._posture_held = lambda: True
    r.force["left"] = 1.1 * CARRY_LINE * np.array([0.0, 1.0, 0.0])
    r._held("left", DT, H, np.eye(3))
    r.force["left"] = np.zeros(3)
    for _ in range(3):
      r._held("left", DT, H, np.eye(3))
    assert len(r.planned) == 2 and len(r.postures) == 2, now
  # ...asked light: planned once, as it always was
  r = _asked_loaded((0.0, 0.3, 0.0), turns=[np.eye(3)], read=0.9)
  assert r.postures == [(-0.2, 0.55, 0.0)] and "recheck" not in r.pulls["left"]
  r.force["left"] = np.zeros(3)
  for _ in range(3):
    r._held("left", DT, H, np.eye(3))
  assert len(r.planned) == 1


def test_a_move_out_of_reach_whose_open_hand_read_a_load_says_so():
  """Out of reach where another posture would reach, its hand -- holding
  nothing -- having read a load (#699), a `move_hand` says why it kept
  the posture, never that no posture reaches there."""
  class Loaded(StubBody):
    reaches = True

    def move_hand_routine(self, side, pos, stiffness=1.0, speed=0.06, patience=20.0,
                          path=None, turns=None, verb=True):
      return {"why": "out of reach", "seconds": 0.5, "moved": 0.0, "dx": 0.0, "dy": 0.0,
              "dz": 0.0, "loaded": True}
      yield

    def hand_reaches(self, side, pos, rot=None, verb=False):
      return self.reaches
  src = 'def a():\n    reach("left", 0.3, 0.2, 0.9)\n    move_hand("left", 0.35, 0.2, 0.9)\n'
  step = _fly(src, Loaded(*_bare()))["steps"][-1]
  assert not step["ok"] and step["reason"] == st.MOVE_LOADED.format(hand="left") == (
    "your left hand could reach no further that way from the posture you are in: it holds "
    "nothing and read a push of more than 20 N, so your body keeps it")
  body = Loaded(*_bare())
  body.reaches = False
  step = _fly(src, body)["steps"][-1]
  assert step["reason"] == st.MOVE_WHY["out of reach"].format(hand="left")


#: A press straight down at a hand this far ahead of the stance's middle, m:
#: what its arm reads tips the body away from the hand by this times the press
#: (`Reach._tipping`).
PRESS_AT_M = 0.45


def _pressed_down(press, grips=False, verb=True, lag=0.3):
  """`_carrying_open`'s carry with its open hand pressed straight down `press`
  N on a top `PRESS_AT_M` ahead, as its senses place it, every command
  closing; its arm's drivers read where it is commanded but for its first
  joint, `lag` rad behind: something holds it."""
  r = _carrying_open(press * np.array([0.0, 0.0, -1.0]), grips=grips, verb=verb)
  r.sensed_grip = {"left": np.array([PRESS_AT_M, 0.0, H[2]]), "right": None}
  arm = r.self_model.arm["left"]
  r.sensed = np.zeros(len(hm.JOINT_NAMES))
  r.sensed[arm] = r.q_cmd["left"]
  r.sensed[arm[0]] += lag
  return r, r.sensed[arm].copy()


def test_a_carry_whose_open_hands_press_tips_the_body_away_ends_where_its_drivers_read_it():
  """#782: Luca's `cube_seat6` (11-28, t_0920) carried its open hand 20 cm down
  onto the cube's board at 1.5 cm/s; held for its load (#699) the carry went on,
  its arm walking on below the top, the press rising to 48-77 N for up to 15 s,
  and in its last 1.5 s the press shoved the pelvis back 6-16 cm: the carry
  ended out of reach and the robot went over backward, in it or in the withdraw
  after (8 of 24 flown at the live draw). A procedure's carry of a hand that
  holds nothing, reading a load past the carry's line, whose arm's reading --
  on commands whose balance closes -- tips the body away from the hand past
  `HOME_TIP_NM` for `HOME_TIP_S` running (a walk's hand-over's line, `_shoved`)
  ends there: out of reach and loaded, as one its arm cannot follow ends (its
  words `steps.MOVE_LOADED`), its arm held where its drivers read it, pressing
  on nothing -- never on toward the command its arm drove on to. Held, never
  at once."""
  dt = 0.01
  ticks = round(rc.HOME_TIP_S / dt)
  press = 1.5 * rc.HOME_TIP_NM / PRESS_AT_M
  assert press > CARRY_LINE and 2 <= ticks, "the premise: a load, read over more than a tick"
  r, read = _pressed_down(press)
  for k in range(ticks - 1):
    r._held("left", dt, H, np.eye(3))
    assert r.phase["left"] == "carry", k
  r._held("left", dt, H, np.eye(3))
  assert r.phase["left"] == "blocked" and r.pulls["left"] is None
  assert r.report["left"]["why"] == "out of reach" and r.report["left"]["loaded"]
  assert np.allclose(r.q_cmd["left"], read), "still pressed on toward its command"
  # ...where the hand is, at the turn it was asked, as any carry out of reach ends
  assert np.allclose(r.cmd["left"].pos, H) and np.allclose(r.goal["left"].pos, H)
  # ...whichever way the reading tips the body away: a push away at the hand's height, past the load's line
  r, _ = _pressed_down(0.0)
  away = 1.5 * rc.HOME_TIP_NM / H[2]
  r.force["left"] = np.array([away, 0.0, 0.0])
  assert away > CARRY_LINE and r._tipping("left") < -rc.HOME_TIP_NM
  for _ in range(ticks):
    r._held("left", dt, H, np.eye(3))
  assert r.phase["left"] == "blocked" and r.report["left"]["loaded"]


def test_a_carry_whose_press_tips_the_body_under_the_line_or_briefly_or_unread_or_reads_no_load_goes_on():
  """#782's rule, and no more: a press that tips the body under `HOME_TIP_NM`,
  or past it for less than `HOME_TIP_S` (its count begins again), or read on
  commands whose balance does not close (it reads nothing there: #699's
  phantom), carries on however long; and a reading that tips the body past the
  line with no load past the carry's line -- a push away at the hand's height
  of 19 N -- is no load (`MOVE_LOADED`'s "a push of more than 20 N"). A hand
  that grips what it carries, and the loop's own carry (a charge's plug), are
  never held so."""
  dt = 0.01
  ticks = round(rc.HOME_TIP_S / dt)
  n = 3 * ticks
  over = 1.5 * rc.HOME_TIP_NM / PRESS_AT_M

  def carries_on(r, each=None):
    for k in range(n):
      if each is not None:
        each(r, k)
      r._held("left", dt, H, np.eye(3))
      assert r.phase["left"] == "carry", k
    return True

  # under the line, a load all the same
  under = 0.95 * rc.HOME_TIP_NM / PRESS_AT_M
  assert under > CARRY_LINE, "the premise: a load under the tip's line"
  assert carries_on(_pressed_down(under)[0])
  # past it, but a tick under every `HOME_TIP_S`
  r, _ = _pressed_down(over)

  def blink(r, k):
    r.force["left"] = (0.0 if k % ticks == ticks - 1 else over) * np.array([0.0, 0.0, -1.0])
  assert carries_on(r, blink)
  # past it on commands that do not close, every other one
  r, _ = _pressed_down(over)

  def unclosed(r, k):
    r.closed["left"] = k % 2 == 0
  assert carries_on(r, unclosed)
  # a push away at the hand's height that tips the body past the line, no load
  r, _ = _pressed_down(0.0)
  r.force["left"] = np.array([19.0, 0.0, 0.0])
  assert r._tipping("left") < -rc.HOME_TIP_NM and float(np.linalg.norm(r.force["left"])) < CARRY_LINE
  assert carries_on(r)
  # a hand that grips what it carries, and the loop's own carry
  for grips, verb in ((True, True), (False, False)):
    r, _ = _pressed_down(over, grips=grips, verb=verb)
    assert carries_on(r), (grips, verb)


def test_a_carry_ended_for_its_press_holds_the_body_where_it_has_got_to():
  """#782's review, round 1: held at its joints alone, a hand rides a posture
  still coming down into what it pressed (`halt`'s case: an arm stopped 0.15 s
  into a reach rode its plan's crouch 17 cm down). Ended for its press, the
  carry holds the body in the posture it holds where it stands within
  `POSTURE_TOL` of it -- a trunk that only sways asks nothing new -- else
  where it has got to. (Live, a hold with the body off its posture comes
  only where the carry asked none, or past `POSTURE_WAIT_S`: the count's
  gate is the carry's `settling`, its stand stubbed as still here.)"""
  dt = 0.01
  ticks = round(rc.HOME_TIP_S / dt)
  over = 1.5 * rc.HOME_TIP_NM / PRESS_AT_M
  got_to, sway = (-0.05, 0.1, 0.0), (0.01, 0.02, 0.0)
  assert (np.abs(np.array(sway)) <= rc.POSTURE_TOL).all(), "the premise: a sway inside the tolerance"
  assert not (np.abs(np.array(got_to)) <= rc.POSTURE_TOL).all(), "the premise: a posture still coming"
  for now, asked in ((got_to, [got_to]), (sway, [])):
    r, _ = _pressed_down(over)
    before = list(r.postures)                    # the carry's own ask: the posture it holds
    assert tuple(r.posture) == (0.0, 0.0, 0.0) and before == [(0.0, 0.0, 0.0)]
    r.posture_now = lambda now=now: np.array(now)
    for _ in range(ticks):
      r._held("left", dt, H, np.eye(3))
    assert r.phase["left"] == "blocked" and r.postures == before + asked, now


def test_a_carrys_press_is_counted_only_while_its_body_stands_in_its_posture():
  """#782's review, round 1: the whole body's balance takes the body as still,
  and a posture coming reads what is no push (#699's phantom: up to 60 N
  closed, the deepest bow). A press is counted only once the body stands in
  its posture: while one still comes -- held where it has got to at a loaded
  ask (`held_here`), or backed off for its load (#699's `backing`) -- the
  count begins again, and once it stands there, it runs."""
  dt = 0.01
  ticks = round(rc.HOME_TIP_S / dt)
  over = 1.5 * rc.HOME_TIP_NM / PRESS_AT_M
  for given in (False, True):
    r, _ = _pressed_down(over)
    st_ = r.pulls["left"]
    st_["postured"], st_["began"] = 0.0, (0.0, 0.0, 0.0)
    if given:
      st_["given"], st_["backing"] = True, True
    else:
      st_["held_here"] = True
    r._posture_held = lambda: False
    for k in range(3 * ticks):
      r._held("left", dt, H, np.eye(3))
      assert r.phase["left"] == "carry", (given, k)
    r._posture_held = lambda: True
    for k in range(ticks - 1):
      r._held("left", dt, H, np.eye(3))
      assert r.phase["left"] == "carry", (given, k)
    r._held("left", dt, H, np.eye(3))
    assert r.phase["left"] == "blocked", given


def test_a_pinned_pull_is_held_fast_by_how_far_it_goes_along_its_way():
  """Pinned on a locked bar, the hand's sensed place moved 4 mm in a tenth
  of a second and its grip slid 3-7 mm a second: held fast by its place
  alone, such a pull never ended (#547)."""
  way = np.array([0.0, 0.0, 1.0])
  r = _pulling(way)
  for k in range(int(rc.LEAD_MAX_M / (rc.HOLD_SPEED * DT)) + int(rc.FAST_S / DT) + 3):
    if r.pulls["left"] is None:
      break
    # sliding across its way, and along it slower than a hand goes
    r._pulled("left", DT, H + 0.006 * k * np.array([0.0, 1.0, 0.0])
              + 0.3 * rc.GO_ON_M * DT * k * way, np.eye(3))
  assert r.report["left"]["why"] == "held fast"


def test_a_pull_that_loses_its_grip_ends_where_the_hand_is():
  """Ended at its distance alone, a knob slipped from the jaws leaves the
  hand pulling on through the air, its report that free motion's (#525)."""
  way = np.array([0.0, 0.0, 1.0])
  r = _pulling(way, held=True)
  for k in range(1, 6):
    r._pulled("left", DT, H + 0.01 * k * way, np.eye(3))
  assert r.pulls["left"] is not None
  r.grippers["left"].holding = False
  r._pulled("left", DT, H + 0.06 * way, np.eye(3))
  assert r.pulls["left"] is None and r.report["left"]["why"] == "let go"
  assert r.cmd["left"].pos == pytest.approx(H + 0.06 * way)
  # ...one that began holding nothing is not ended for it
  r = _pulling(way)
  r._pulled("left", DT, H, np.eye(3))
  assert r.pulls["left"] is not None
  # ...and a pull pushes with some force
  with pytest.raises(ValueError):
    _pulling(way, force=0.0)


def _carrying(end, held=False, verb=True):
  """`_pulling`'s hand CARRIED toward `end` instead (`carry`, a
  `move_hand`'s), a procedure's (`verb`) or the loop's own, holding
  something where `held`."""
  r = _bare_reach()
  _out_hand(r, H, np.eye(3))
  r.phase["left"], r.pulls["left"] = "hold", None
  r.force = {s: np.zeros(3) for s in hm.SIDES}
  r.grip_now = lambda side: (H.copy(), np.eye(3))
  r.posture_for = lambda side, pos, rot=None, onward=False, past=(), postures=None, judge=False: tuple(
    float(v) for v in r.posture)
  r.grippers["left"].holding = held
  # ...and its arm reaching every command: the rule here is the carry's grip
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.0, 0.0)
  assert r.carry("left", end, verb=verb)
  return r


def test_a_procedures_carry_that_loses_its_grip_ends_where_the_hand_is():
  """#742: a cube procedure's jaws shut on its board's front edge read held,
  and the carry to the mat slid them off it on the way up -- carried on, the
  empty hand "arrived", 16 carries of 16 at the weekend's live draws. A
  procedure's carry (`verb`) that began with its gripper reading held ends
  where that grip is lost, as a pull does (`_pulled`): "let go", held where
  the hand is. ⚠ Never one that began holding nothing, nor the loop's own
  (a charge's plug carried to its port), whose carries are as before."""
  up = np.array([0.0, 0.0, 1.0])
  r = _carrying(H + 0.1 * up, held=True)
  for k in range(1, 4):
    r._held("left", DT, H + 0.01 * k * up, np.eye(3))
  assert r.pulls["left"] is not None and r.phase["left"] == "carry"
  r.grippers["left"].holding = False
  r._held("left", DT, H + 0.04 * up, np.eye(3))
  assert r.pulls["left"] is None and r.report["left"]["why"] == "let go"
  assert r.phase["left"] == "hold" and r.cmd["left"].pos == pytest.approx(H + 0.04 * up)
  for held, verb in ((False, True), (True, False)):
    r = _carrying(H + 0.1 * up, held=held, verb=verb)
    r.grippers["left"].holding = False
    r._held("left", DT, H + 0.01 * up, np.eye(3))
    assert r.pulls["left"] is not None and r.phase["left"] == "carry", (held, verb)


def test_a_held_hand_going_on_takes_another_posture_from_its_arm_as_it_is(monkeypatch):
  """Up a lid's arc an arm stood at its elbow's stop 2 cm short of its way
  for 9 s, while a fresh seed "reached" in the posture it held (#525)."""
  r = _bare_reach()
  posed, starts = [], []
  # each posture (the legs' and the waist's) posed as its statue, in reach
  monkeypatch.setattr(rc, "stands", lambda sm, posture, q0: posed.append(tuple(posture)) or True)
  monkeypatch.setattr(rc, "out_of_reach", lambda sm, side, pos, further=0.0: False)
  monkeypatch.setattr(rc, "statue", lambda *a, **kw: None)

  class Planner:
    def _set_arm(self, side, q):
      starts.append(np.asarray(q, dtype=float).copy())

    def solve(self, side, pos, rot, iters=80):
      return None, (0.0 if posed[-1] == (0.0, 0.15, 0.0) else 1.0), 0.0
  r._planner = Planner()
  r.q_cmd["left"] = np.full(len(hm.ARM), 0.3)
  assert r.posture_for("left", H, onward=True) == (0.0, 0.15, 0.0)
  assert (0.0, 0.0, 0.0) not in posed
  posed.clear()
  starts.clear()
  assert r.posture_for("left", H) == (0.0, 0.15, 0.0)
  assert posed[0] == (0.0, 0.0, 0.0) and len(starts) > len(posed)
  # ...from the arm as it is alone, never a seed: where a seed alone
  # reaches, going on finds nothing
  Planner.solve = lambda self, side, pos, rot, iters=80: (
    None, 1.0 if np.allclose(starts[-1], 0.3) else 0.0, 0.0)
  assert r.posture_for("left", H, onward=True) is None
  assert r.posture_for("left", H) is not None


def test_a_pull_whose_arm_misses_goes_on_and_never_back_to_a_posture_it_left():
  """Free to go back, two postures could take turns, each switch a fresh
  wait, and the pull never end out of reach (#525)."""
  r = _pulling(np.array([0.0, 0.0, 1.0]))
  held, asked = [tuple(float(v) for v in r.posture)], []

  def hold(height, pitch, waist=0.0):
    r.posture = np.array([height, pitch, waist])
    held.append((height, pitch, waist))

  def posture_for(side, pos, rot=None, onward=False, past=()):
    asked.append(onward)
    here = tuple(float(v) for v in r.posture)
    return next((p for p in ((0.0, 0.15, 0.0), (0.0, 0.0, 0.0)) if p != here and p not in past),
                None)
  r.hold_posture, r.posture_for, r._posture_held = hold, posture_for, lambda: True
  r.self_model.solve = lambda side, pos, rot=None, iters=None: (np.zeros(len(hm.ARM)), 0.02, 0.0)
  for _ in range(int(3 * rc.REPLAN_S / DT) + 2):
    if r.pulls["left"] is None:
      break
    r._pulled("left", DT, H, np.eye(3))
  assert asked and all(asked) and held == [(0.0, 0.0, 0.0), (0.0, 0.15, 0.0)]


def test_a_paths_point_with_no_turn_keeps_the_one_before():
  """`via`'s point with no turn keeps the one before -- the hand's own,
  first -- never the next one given (#525)."""
  from pluggybot.evaluation.opener import rot_about
  r = _bare_reach()
  own = rot_about(np.array([0.0, 1.0, 0.0]), math.radians(20.0))
  _out_hand(r, H, own)
  r.phase["left"] = "hold"
  r.grip_now = lambda side: (H.copy(), own.copy())
  r.path_for = lambda side, poses, rot=None: tuple(float(v) for v in r.posture)
  turn = rot_about(np.array([0.0, 0.0, 1.0]), 0.3)
  up = np.array([0.0, 0.0, 0.02])
  assert r.carry("left", H + 3 * up, path=[H + up, H + 2 * up], turns=[None, turn, None])
  assert np.allclose(r.goal["left"].rot, own)
  assert [np.allclose(t, turn) for _, t in r.pulls["left"]["ways"]] == [True, True]


def test_a_grip_is_shut_with_the_force_asked_inside_its_sheet_and_judged_against_it():
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import arms as ha
  from pluggybot.humanoid import parts as hp
  g = object.__new__(ha.Gripper)
  g.m, g.d, g.act = NS(actuator_forcerange=np.zeros((1, 2))), NS(ctrl=np.zeros(1)), 0
  squeeze = [0.0]
  g.read = lambda: (0.02, squeeze[0])
  g.gap_mean = 0.02
  sheet = hp.GRIPPER.grip_force_n
  for asked, gets in ((15.0, 15.0), (1.0, ha.GRIP_MIN_N), (500.0, sheet), (None, sheet)):
    g.shut(asked)
    assert g.force == gets and tuple(g.m.actuator_forcerange[0]) == (-2 * gets, 2 * gets)
  g.shut(15.0)
  squeeze[0] = 0.5 * 15.0 + 0.1
  assert g.held()
  squeeze[0] = 0.5 * 15.0 - 0.1
  assert not g.held()
  g.open()
  assert g.force == sheet
  # ...on its squeeze's running mean, sampled every physics step: one
  # reading's noise, the current sense's 5.1 N, read a 15 N grip as nothing
  # held 7 % of the time (#525)
  g = object.__new__(ha.Gripper)
  g.m, g.d = NS(opt=NS(timestep=0.002)), None
  readings = iter([(0.02, 0.0), (0.02, 30.0)] * 200)
  g.sense = NS(read=lambda d: next(readings))
  g.shut_asked, g.force, g.gap, g.gap_mean, g.squeeze = True, 15.0, 0.02, 0.02, 15.0
  for _ in range(300):
    g.sample()
    assert g.held()
  # ...every physics step, the reach's own
  r = _bare_reach()
  sampled = []
  for side, grip in r.grippers.items():
    grip.sample = lambda side=side: sampled.append(side)
  r.steps, r.every = 1, 10
  r.step()
  assert sorted(sampled) == sorted(hm.SIDES)
  # ...and the verb hands the body the force it was asked, inside the sheet's
  body = StubBody(*_bare())
  _fly('def a():\n    reach("left", 0.3, 0.2, 0.9)\n    close_hand("left", 15)\n', body)
  assert body.squeezes["left"] == 15.0
  assert st.HANDS_VERBS["close_hand"].args["force"].lo == ha.GRIP_MIN_N
  assert st.HANDS_VERBS["close_hand"].args["force"].hi == sheet


def test_a_grip_on_something_thin_is_judged_against_what_its_drive_pushes_there():
  """Shut hard on something under 2 cm, the gripper's drive stalls short of
  the force asked, pushing its spring's (`parts.GRIP_KP`): 60 N a pad at
  120 N and 1 cm. `held` judges the squeeze against that, off its own
  command and encoder, ⚠ at the gap's running mean, as the squeeze is its
  own (#646: against half the force asked, the plate's 8 mm wall read
  nothing held where its jaws stopped 1 cm apart or less and held it)."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import arms as ha
  g = object.__new__(ha.Gripper)
  g.m, g.d, g.act = NS(actuator_forcerange=np.zeros((1, 2))), NS(ctrl=np.zeros(1)), 0
  reading = [(0.0, 0.0)]
  g.read = lambda: reading[0]
  g.gap_mean = 0.010
  g.shut(120.0)
  assert ha.pushes(0.010, 120.0) == pytest.approx(60.0)
  reading[0] = (0.010, 30.1)
  assert g.held()
  reading[0] = (0.010, 29.9)
  assert not g.held()
  # ...never closed
  reading[0] = (ha.HELD_GAP_M, 120.0)
  assert not g.held()
  # ...the force asked where the spring reaches it, at the gap's mean: jaws
  # running shut through 1 cm from a wide grip lost still answer to the force
  assert ha.pushes(0.030, 120.0) == 120.0
  g.gap_mean = 0.030
  reading[0] = (0.030, 59.9)
  assert not g.held()
  reading[0] = (0.010, 59.9)
  assert not g.held()
  reading[0] = (0.010, 60.1)
  assert g.held()
  # ...a mean `sample` keeps over the squeeze's own window
  g = object.__new__(ha.Gripper)
  g.m, g.d = NS(opt=NS(timestep=0.002)), None
  g.sense = NS(read=lambda d: (0.010, 0.0))
  g.gap, g.gap_mean, g.squeeze = 0.030, 0.030, 0.0
  g.sample()
  assert g.gap == 0.010
  assert g.gap_mean == pytest.approx(0.030 + 0.002 / ha.SQUEEZE_S * (0.010 - 0.030))


def test_spot_bows_until_it_sees_stands_up_again_and_says_which_way_the_edges_run():
  class Bowing(StubBody):
    def __init__(self, *a):
      super().__init__(*a)
      self.gazes, self.down = [], 0.0

    def gaze_routine(self, down):
      self.gazes.append(down)
      self.down = down
      return
      yield

    def spot(self, tag, at_height=None):
      if self.down < st.SPOT_GAZES[2] - 1e-9:
        return None
      return {"x": 0.35, "y": 0.2, "z": 0.85, "normal": (-1.0, 0.0, 0.0),
              "edge": (0.0, 1.0, 0.0), "range": 0.6}
  body = Bowing(*_bare())
  ran = _fly('def a():\n    spot(55)\n    ex = read("spot.ex")\n    ey = read("spot.ey")\n',
             body)
  assert ran["ok"] and (ran["locals"]["ex"], ran["locals"]["ey"]) == pytest.approx((0.0, 1.0))
  # ...in the frame it stands in: turned a quarter left, the world's +y is
  # its ahead
  body.gazes, body.down = [], 0.0
  body.start_at(0.0, 0.0, math.pi / 2)
  ran = _fly('def a():\n    spot(55)\n    ex = read("spot.ex")\n    ey = read("spot.ey")\n',
             body)
  assert (ran["locals"]["ex"], ran["locals"]["ey"]) == pytest.approx((1.0, 0.0), abs=1e-9)
  body.start_at(0.0, 0.0, 0.0)
  assert body.gazes == [st.SPOT_GAZES[1], st.SPOT_GAZES[2], 0.0]
  # ...and one it never sees is no reading, the body stood up again
  body.spot = lambda tag, at_height=None: None
  body.gazes = []
  ran = _fly('def a():\n    spot(55)\n', body)
  assert not ran["ok"] and body.gazes[-1] == 0.0


def test_the_humanoids_grip_shuts_with_the_force_asked():
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import body as hb

  class Grip:
    def shut(self, force=None):
      self.force = force

    def held(self):
      return True

    def read(self):
      return 0.026, 15.0
  body = object.__new__(hb.HumanoidBody)
  grip = Grip()
  body.mission = NS(to_stand_routine=lambda: iter(()),
                     reach=NS(grippers={"left": grip}, ease=lambda side: False))
  body.hold_routine = lambda seconds: iter(())
  for _ in body.grip_routine("left", True, 15.0):
    pass
  assert grip.force == 15.0


def test_the_humanoid_keeps_its_posture_to_look_with_a_hand_out():
  """A bow carries a hand that is out with it: a look from a low reach's
  bow lifted the hand 43 cm (#525)."""
  from types import SimpleNamespace as NS

  from pluggybot.humanoid import body as hb
  body = object.__new__(hb.HumanoidBody)
  r = _bare_reach()
  body._d = NS(time=1.0)
  # ...nothing read in front of its head (#717's bow room)
  body.mission = NS(to_stand_routine=lambda: iter(()), reach=r, last_motion_t=0.0,
                    over_returns=(1.0, [], [], (0.0, 0.0)), peer_returns=None, look_peers=None,
                    sensors="lidar")
  r._posture_held = lambda: True
  r.phase["left"] = "hold"
  for _ in body.gaze_routine(st.SPOT_GAZES[2]):
    pass
  assert r.postures == []
  r.phase["left"] = "rest"
  for _ in body.gaze_routine(st.SPOT_GAZES[2]):
    pass
  assert r.postures == [(0.0, st.SPOT_GAZES[2], 0.0)]
