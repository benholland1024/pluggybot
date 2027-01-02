"""The arms' loop solves an arm on its stop again with the stopped joint left
out (`SelfModel.follow`, `Reach._follow`; SimNotes, "A joint on its stop, left
out of the arm's solve"): clipped out of a step the rest of the arm still
takes, it sent the hand the wrong way."""
import ast
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid import arms as ha
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal, SelfModel

from test_hands import _bare_reach
from test_toes import both_flyers

# the right arm a slide 2 cm to the robot's right (`RIGHT`) began to miss from,
# its shoulder's roll on its stop, a cup in the hand (`pass`, the garden's)
SLIDE, RIGHT = np.array([-0.655, -0.05, 0.109, 1.189, -0.753, 1.45]), np.array([0.0, -0.02, 0.0])
TURN = rc.RAISE_RATE * rc.EVERY_S


def _asked(sm, q=SLIDE, by=RIGHT, side="right"):
  """`side`'s arm posed at `q`, and what it is asked: its grip `by` from there."""
  sm._set_arm(side, np.asarray(q, dtype=float))
  pos, rot = sm.grip_pose(side)
  return pos + np.asarray(by, dtype=float), rot


def _stuck(sm):
  """An arm on its stop that no solve brings nearer to what it is asked: its
  joints, and what it is asked."""
  q = np.array([-2.4, -1.34, sm.ranges[sm.arm["right"][2], 1] - ha.RANGE_MARGIN, 0.06, 1.13, 1.2])
  return q, *_asked(sm, q, (-0.055, -0.01, 0.043))


def test_an_arm_on_its_stop_is_solved_again_with_the_stopped_joint_left_out():
  sm = SelfModel()
  pos, rot = _asked(sm)
  _, ep, _ = sm.solve("right", pos, rot)
  assert ep > 0.05, "the premise: asked 2 cm, `solve` ends 5.3 cm off"
  _asked(sm)
  q, ep, er, again = sm.follow("right", pos, rot, TURN)
  assert again == "again" and ep < 0.01 and er < 0.05
  assert float(np.abs(q - SLIDE).max()) <= TURN + 1e-12
  assert sm.q[sm.arm["right"]].tobytes() == q.tobytes(), "the model is left at what is sent"
  # ...and 6 mm on, the stopped joint left out and not only clipped (at its
  # stop, and at `turn`): clipped, no answer is nearer and the hand stands still
  pos, rot = _asked(sm, by=0.3 * RIGHT)
  _, ep, er, again = sm.follow("right", pos, rot, TURN)
  assert again == "again" and ha._miss(ep, er) < 0.004


def test_an_arm_on_its_stop_asked_only_to_turn_its_hand_is_solved_again_too():
  """Its place is there from the first: ended by that alone, the second solve would
  turn nothing."""
  sm = SelfModel()
  pos, rot = _asked(sm, by=np.zeros(3))
  c, s = np.cos(0.1), np.sin(0.1)
  q, ep, er, again = sm.follow("right", pos, np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ rot, TURN)
  assert again == "again" and er < 0.06 and ep < 0.004


def test_a_line_that_folds_the_elbow_onto_its_stop_throws_the_shoulder_no_more():
  """#820's own line, a withdraw's as recorded: the left hand drawn straight
  back 8 cm, 2 mm a tick, its elbow on its stop from the first. The solver's
  answers left the place and then threw the shoulder; solved again, the arm
  follows as near as any answer comes (6.5 cm where the shoulder went)."""
  sm, left = SelfModel(), "left"
  began = np.array([-0.4685, 0.2232, -0.0275, 2.0531, -0.6712, 1.7813])
  sm.d.qpos[:3], lean = (-0.0863, 0.0029, 0.7238), np.array([0.9884, -0.0063, 0.1519, -0.0061])
  sm.d.qpos[3:7], sm.d.qpos[sm.qadr[sm.waist]] = lean / np.linalg.norm(lean), 0.0004
  rot = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
  went = {}
  for how in (sm.solve, lambda *a: sm.follow(*a, TURN)):
    q, steps, misses, did = began, [], [], []
    for k in range(40):
      sm._set_arm(left, q)
      now, ep, _, *again = how(left, np.array([0.3938 - 0.002 * k, 0.2045, 1.0384]), rot)
      steps.append(float(np.abs(now - q).max()))
      misses.append(ep)
      did += again
      q = now
    went[len(did)] = steps, misses, did
  steps, misses, _ = went[0]
  assert np.argmax(steps) == 37 and steps[37] > np.radians(75) and misses[36] > 0.2, "the premise"
  steps, misses, did = went[40]
  assert max(steps) <= TURN and max(misses) < 0.07 and set(did) == {"again"}
  assert misses[37] == pytest.approx(0.065, abs=1e-3)


def test_no_joint_turns_further_in_a_tick_than_it_is_let():
  q, by = [1.62, -1.41, -0.36, 0.05, -0.08, 2.0], (-0.021, 0.033, 0.025)
  sm = SelfModel()
  pos, rot = _asked(sm, q, by)
  free, *_ = sm.follow("right", pos, rot)
  assert float(np.abs(free - q).max()) > 1.0, "the premise: unbounded, a joint turns 1.5 rad"
  _asked(sm, q, by)
  held, _, _, again = sm.follow("right", pos, rot, TURN)
  assert again == "again" and float(np.abs(held - q).max()) <= TURN + 1e-12


def test_an_arm_no_solve_brings_nearer_is_kept_as_it_is():
  sm = SelfModel()
  q, pos, rot = _stuck(sm)
  asked = float(np.linalg.norm(pos - sm.grip_pose("right")[0]))
  other, *miss = sm._solve_free("right", pos, rot, TURN)
  assert float(np.abs(other - q).max()) > 0.04 and ha._miss(*miss) > asked, \
    "the premise: solved again, the arm turns and comes no nearer"
  sm._set_arm("right", q)
  kept, ep, er, again = sm.follow("right", pos, rot, TURN)
  assert again == "kept" and kept.tobytes() == q.tobytes()
  assert ep == pytest.approx(asked) and er == pytest.approx(0.0, abs=1e-6)
  assert sm.q[sm.arm["right"]].tobytes() == q.tobytes(), "the model is left at the arm kept"


def test_any_other_solve_is_the_solvers_own_to_the_bit():
  """...and so is the model it leaves posed: its joints, its frames and what
  its Jacobians and the hands' forces are read off."""
  sm, g, stood = SelfModel(), np.random.default_rng(7), 0

  def posed():
    return [getattr(sm.d, k).tobytes() for k in ("qpos", "site_xpos", "xmat", "cdof")]
  idx = sm.arm["right"]
  lo, hi = sm.ranges[idx, 0] + ha.RANGE_MARGIN, sm.ranges[idx, 1] - ha.RANGE_MARGIN
  for _ in range(120):
    q = np.where(g.random(6) < 0.2, np.where(g.random(6) < 0.5, lo, hi), g.uniform(lo, hi))
    pos, rot = _asked(sm, q, g.normal(0, 0.01, 3))
    was = ha._miss(float(np.linalg.norm(pos - sm.grip_pose("right")[0])), 0.0)
    want, ep, er = sm.solve("right", pos, rot)
    left = posed()
    sm._set_arm("right", q)
    got, ep2, er2, again = sm.follow("right", pos, rot, TURN)
    fair = ((ep < ha.IK_POS_TOL and er < ha.IK_ROT_TOL) or not ((want <= lo) | (want >= hi)).any()
            or ha._miss(ep, er) < was)
    assert fair == (again is None)
    if fair:
      stood += 1
      assert (got.tobytes(), ep2, er2, posed()) == (want.tobytes(), ep, er, left)
  assert stood > 60
  # ...a miss with no joint on its stop too, whatever it is: no stop's fault
  pos, rot = _asked(sm)
  sm.solve = lambda *a: (0.5 * (lo + hi), 0.5, 0.5)
  got, *miss, again = sm.follow("right", pos, rot, TURN)
  assert again is None and miss == [0.5, 0.5] and got.tobytes() == (0.5 * (lo + hi)).tobytes()


def test_every_solve_of_the_arms_loop_goes_through_the_one_place_and_no_plans_does():
  """A solve added to the loop beside `_follow` throws what a hand holds again;
  a plan sent through it would answer otherwise than the plans measured."""
  calls = {}
  for f in ast.walk(ast.parse(inspect.getsource(rc))):
    if isinstance(f, ast.FunctionDef):
      for c in ast.walk(f):
        if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            and c.func.attr in ("solve", "follow", "_follow")
            and "linalg" not in ast.unparse(c.func)):
          calls.setdefault(c.func.attr, []).append(f.name)
  assert sorted(set(calls["solve"])) == ["_home_from", "_ranked", "_reaching", "_swing", "path_for",
                                         "posture_for"]
  assert calls["follow"] == ["_follow"]
  assert sorted(calls["_follow"]) == ["_eased_stop", "_eased_stop", "_held", "_pulled", "_reaching",
                                      "_straight_up", "_update", "_update"]


def _slid(phase):
  """A bare reach whose right hand is out where the slide's arm held it, its
  command 4 cm to its right; its senses read the arm as it is told. What its
  loop's solves did beside the solver is `told`."""
  r = _bare_reach()
  sm = r.self_model
  pos, rot = _asked(sm)
  r.told = []
  r.on_solve_again = r.told.append
  r.q_cmd["right"] = SLIDE.copy()
  r.cmd["right"] = HandGoal(pos - RIGHT, rot.copy(), 1.0)
  r.goal["right"] = HandGoal(pos + RIGHT, rot.copy(), 1.0)
  r.phase["right"] = phase
  r.posture_for = lambda *a, **kw: None
  return r, pos - RIGHT, rot


def _moved(r, move, h, line):
  """`move` (`Reach._held` or `_pulled`) run to its end, or for 2 s, the hand
  where its arm is told: how far it left its line from `h` along `line`, m,
  and the most a joint turned in a tick, rad."""
  sm, most, step = r.self_model, 0.0, 0.0
  for k in range(200):
    if r.pulls["right"] is None:
      break
    r.d.time, was = 0.01 * k, r.q_cmd["right"].copy()
    sm._set_arm("right", was)
    move("right", 0.01, *sm.grip_pose("right"))
    step = max(step, float(np.abs(r.q_cmd["right"] - was).max()))
    sm._set_arm("right", r.q_cmd["right"])
    at = sm.grip_pose("right")[0] - h
    along = float(np.clip(at @ line / (line @ line), 0.0, 1.0))
    most = max(most, float(np.linalg.norm(at - along * line)))
  return most, step


def test_a_slide_past_the_arms_reach_leaves_the_hand_where_it_got_to():
  """The cup's: 2 cm asked past a shoulder on its stop, the hand went 8 the
  other way and the cup in it was thrown."""
  r, h, rot = _slid("carry")
  r.pulls["right"] = {"start": h.copy(), "t": 0.0, "ways": [], "fixed": False, "limit": None,
                      "peak": 0.0}
  most, step = _moved(r, r._held, h, r.goal["right"].pos - h)
  assert most < 0.02, f"the hand left its line by {100 * most:.1f} cm"
  assert step <= TURN + 1e-9 and r.told


def test_an_open_hand_pulled_back_with_its_arm_on_its_stop_keeps_its_line():
  """...and the pull after it, its jaws open round the cup: back along its
  fingers the hand went 3.7 cm off its line, which tips what they stand round."""
  r, h, rot = _slid("hold")
  r.cmd["right"].pos = h.copy()
  r.grip_now = lambda side: (h.copy(), rot.copy())
  r.path_for = lambda *a, **kw: None
  back = 0.1 * -rot[:, 2]
  assert r.pull("right", back, 5.0, 0.1, give=False)
  most, step = _moved(r, r._pulled, h, back)
  assert most < 0.01, f"the hand left its line by {100 * most:.1f} cm"
  assert step <= TURN + 1e-9 and r.told


def test_a_hold_stopped_out_of_reach_turns_no_joint_far_in_its_tick(monkeypatch):
  """The loop's stop solves a second time in its tick, from the first's
  answer: where the slide had ended it sent the arm 0.56 rad and 15 cm off as
  the jaws opened, which is what threw the cup."""
  r, h, rot = _slid("hold")
  sm = r.self_model
  monkeypatch.setattr(rc.friction, "taken", lambda *a: 0.0)
  monkeypatch.setattr(rc.friction, "taken_by", lambda *a: 0.0)
  r._pose = lambda arms=None: sm._set_arm("right", r.q_cmd["right"])
  r._trim, r._feel = (lambda dt: None), (lambda: None)
  r.arms = {s: NS(command=lambda *a: None) for s in hm.SIDES}
  far = HandGoal(h + 4 * RIGHT, rot.copy(), 1.0)
  r.cmd["right"], r.goal["right"], r._off["right"] = far, far, rc.BLOCKED_S
  r._update(0.01)
  assert r.phase["right"] == "blocked" and r.stopped["right"] == {"by": "reach"}
  assert float(np.abs(r.q_cmd["right"] - SLIDE).max()) <= 2 * TURN + 1e-9


def test_a_hand_a_push_stopped_with_its_arm_on_its_stop_is_held_where_it_is():
  """#750 eases nothing where its solve misses, meant for a hand that cannot
  hold its command's turn where it is. Pressed 3 deg off that turn with a joint
  on its stop, this one can: `solve` ended 7 cm off, and the hand was driven on
  to its command."""
  r, at, rot = _slid("approach")
  sm = r.self_model
  r.sensed[sm.arm["right"]] = SLIDE
  z = 0.05
  pressed = np.array([[np.cos(z), -np.sin(z), 0.0], [np.sin(z), np.cos(z), 0.0], [0.0, 0.0, 1.0]]) @ rot
  sm._set_arm("right", SLIDE)
  assert sm.solve("right", at, pressed)[1] > rc.REPLAN_M, "the premise: today's solve misses"
  q, ep = r._eased_stop("right", at, HandGoal(at + 2 * RIGHT, pressed, 1.0))
  assert np.allclose(r.cmd["right"].pos, at) and ep < 0.01, "driven on to its command"
  assert float(np.abs(q - SLIDE).max()) <= TURN + 1e-12


def test_what_it_did_is_told_a_run_at_a_time_and_a_loop_it_left_alone_tells_nothing():
  r, h, rot = _slid("hold")
  r._follow("right", h, rot)
  assert r.told == [], "a solve that hit was booked"
  for t in (0.0, 0.01, 0.1, 0.3):
    r.d.time = t
    r.self_model._set_arm("right", SLIDE)
    r._follow("right", h + RIGHT, rot)
  # ...an arm kept, and another phase's: a run of its own
  _, pos, turn = _stuck(r.self_model)
  r.d.time = 0.31
  r._follow("right", pos, turn)
  r.phase["right"] = "carry"
  r.self_model._set_arm("right", SLIDE)
  r._follow("right", h + RIGHT, rot)
  assert r.told == [
    {"t": 0.0, "to": 0.1, "side": "right", "phase": "hold", "n": 3, "kept": 0},
    {"t": 0.3, "to": 0.31, "side": "right", "phase": "hold", "n": 2, "kept": 1},
    {"t": 0.31, "to": 0.31, "side": "right", "phase": "carry", "n": 1, "kept": 0}]


def test_its_runs_reach_the_rows_both_flyers_write_and_only_where_there_was_one(monkeypatch):
  """Lost there, a flight the rule changed would read as one it did not."""
  from pluggybot.humanoid.body import HumanoidBody
  from pluggybot.humanoid.mission import HumanoidMission
  r, h, rot = _slid("hold")
  m = NS(reach=r, draw_ins=[], trunk_waits=[], toe_stops=[], hand_eased={}, press_stops=[],
         eased_arrivals=[],
         homes_turned={}, rise_stops=[], solves_again=[])
  HumanoidMission._wire_draw(m)
  _, fly = both_flyers(monkeypatch, solves_again=HumanoidBody.solves_again.fget(NS(mission=m)))
  assert not any("solvesAgain" in row for row in fly())
  r._follow("right", h + RIGHT, rot)
  want = [{"t": 0.0, "to": 0.0, "side": "right", "phase": "hold", "n": 1, "kept": 0}]
  assert [row["solvesAgain"] for row in fly()] == [want, want]
  assert not any("solvesBeside" in row for row in fly())
  # ...and one the rule left, told apart from it
  r.d.time = 1.0
  r.cmd["right"].pos[0] = rc.BESIDE_M - 0.001
  r.self_model._set_arm("right", SLIDE)
  r._follow("right", h + RIGHT, rot)
  left = [{"t": 1.0, "to": 1.0, "side": "right", "phase": "hold", "n": 1, "kept": 0, "beside": True}]
  assert [(row["solvesAgain"], row["solvesBeside"]) for row in fly()] == [(want, left), (want, left)]


def _asked_beside(r, h, rot, x):
  """The slide's solve with the hand's command `x` m ahead of the soles' middle,
  the hand itself held 0.2 m ahead of that: what the loop's one place sent, and
  the kind of the run it was told in."""
  r.d.time += 0.01
  r.cmd["right"].pos[0] = x
  r.sensed_grip["right"] = np.array([x + 0.2, *h[1:]])
  r.self_model._set_arm("right", SLIDE)
  out = r._follow("right", h + RIGHT, rot)
  return out, "solver" if r.told[-1].get("beside") else "again"


def test_a_hand_beside_its_body_is_solved_as_the_solver_has_it():
  """Solved again there, a door's pull drew the hand on behind the body and the
  way home from there shoved the robot over."""
  r, h, rot = _slid("hold")
  sm = SelfModel()
  sm._set_arm("right", SLIDE)
  q, ep, er = sm.solve("right", h + RIGHT, rot)
  got, kind = _asked_beside(r, h, rot, rc.BESIDE_M - 0.001)
  assert kind == "solver" and got[0].tobytes() == q.tobytes() and got[1:] == (ep, er)
  assert r.self_model.q[r.self_model.arm["right"]].tobytes() == q.tobytes()
  got, kind = _asked_beside(r, h, rot, rc.BESIDE_M + rc.BESIDE_BAND_M)
  assert kind == "again" and got[1] < 0.01 < 0.05 < ep
  assert _asked_beside(r, h, rot, -0.2)[1] == "solver", "three of the four falls began behind it"
  # a fall's hand stood at 0.07, on the door's lever; the chests' pulls that need
  # the arm solved again have their command 0.36 ahead and more, a drawer's 0.20
  assert 0.07 < rc.BESIDE_M and rc.BESIDE_M + rc.BESIDE_BAND_M < 0.19
  # ...and where the solver's own answer stands, nothing is told as left to it
  sm._set_arm("right", SLIDE)
  assert sm.follow("right", h, rot, TURN, plain=True)[3] is None


def test_a_command_about_the_line_changes_solver_once_and_not_each_tick():
  r, h, rot = _slid("hold")
  line, band = rc.BESIDE_M, rc.BESIDE_BAND_M
  kinds = [_asked_beside(r, h, rot, x)[1] for x in (
    line + 0.001, line - 0.001, line + 0.001, line - 0.001, line + band - 0.001, line + band,
    line + 0.001)]
  assert kinds == ["again"] + ["solver"] * 4 + ["again"] * 2
  # ...and the other hand, beside the body, moves no line of this one's
  r.cmd["left"] = HandGoal(np.array([0.0, 0.25, 0.9]), None, 1.0)
  r._follow("left", r.cmd["left"].pos)
  assert _asked_beside(r, h, rot, line + 0.001)[1] == "again"
  assert "at_side" in rc.Reach.KEPT, "a restart would change solver in the middle of a move"
