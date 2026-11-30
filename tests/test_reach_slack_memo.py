"""A plan makes no goal solve without slack that it saw come back None with
slack (issue #788; SimNotes, "A plan's no-slack pass, remembered"), each
rule pinned on the robot's own drawing, no flight (docs/Testing.md):

  1. a goal solve is a function of its input: the same solve, other solves
     made between, gives the same bits and leaves the model posed the same;
  2. a plan that finds nothing makes no goal solve twice, and its answer
     and the model it leaves are what they are without the memo -- nor is
     anything kept for the next plan;
  3. a plan found only without slack is the same plan, from fewer solves;
  4. a reach's plan as a procedure asks it -- the grip as asked, then half a
     turn round, each its own plan -- answers as it did, from fewer solves.

The asks are the robots' own, refused live (B2s's three, in the stance
frame); the flights that showed the memo exact are the SimNotes section's.
"""

import numpy as np

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import HandGoal, SelfModel, frame

from test_hands import _standing_reach

#: Luca's left hand to the cube on 11-28 (cube_left2), refused live: on the
#: drawing no posture puts it there, nor half a turn round.
CUBE = HandGoal(np.array([0.2579879027759353, 0.1503567238605503, 0.7904458145677711]),
                frame((0.9722479544135956, 0.23393366758275702, -0.0029923752871678293),
                      (-0.23393366758275702, 0.9722479544135956, 0.0)), 1.0)
#: Rowan's left hand to the cupboard's lever on 11-25 (door_p7) half a turn
#: round, moved 8 mm out from the stand's shoulder: the stand puts it in
#: reach at full stretch alone, and the deeper crouch's goal solve finds no
#: arm at all.
LEVER = HandGoal(np.array([0.2662, 0.1773, 0.8908]),
                 frame((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)) @ np.diag([-1.0, -1.0, 1.0]), 1.0)
STAND, CROUCH = rc.REACH_POSTURES[0], (-0.16, 0.0, 0.0)


def _q0():
  return np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])


def _state(sm):
  """The model as a solve leaves it, bit for bit: its joints and everything
  posed from them."""
  d = sm.d
  return b"".join(np.ascontiguousarray(a).tobytes()
                  for a in (sm.q, d.qpos, d.xpos, d.xmat, d.site_xpos, d.subtree_com, d.cdof))


def _counted(monkeypatch):
  """Each goal solve a plan makes, by its pass: (slack, posture) a solve."""
  solves, at = [], {}
  f_rf, f_rq, f_ga = rc._reached_from, rc._reaching, rc._goal_arm

  def reached_from(sm, side, posture, *a, **kw):
    at["posture"], at["slack"] = tuple(posture), a[3]
    return f_rf(sm, side, posture, *a, **kw)

  def goal_arm(sm, side, goal, slack, start=None, seeded=True, **kw):
    # ...a goal solve made, never one the memo answers: on a hit with slack
    # the next solve is the far point's
    memo = kw.get("memo")
    at["goal"] = memo is None or rc._solve_key(sm, side, goal, start, seeded) not in memo
    try:
      return f_ga(sm, side, goal, slack, start, seeded, **kw)
    finally:
      at.pop("goal", None)

  def reaching(*a, **kw):
    if at.pop("goal", False):
      solves.append((at["slack"], at["posture"]))
    return f_rq(*a, **kw)
  monkeypatch.setattr(rc, "_reached_from", reached_from)
  monkeypatch.setattr(rc, "_goal_arm", goal_arm)
  monkeypatch.setattr(rc, "_reaching", reaching)
  return solves


def _without_memo(monkeypatch):
  """`plan` as it was: every goal solve made, none remembered."""
  f_ga = rc._goal_arm
  monkeypatch.setattr(rc, "_goal_arm", lambda *a, memo=None, **kw: f_ga(*a, **kw))


def test_a_goal_solve_is_the_same_bits_whatever_was_solved_between():
  """The memo's premise (`_goal_arm`): the solver keeps nothing from one
  solve to the next -- the goal's own solve, posed again as a pass poses it,
  gives the same answer and leaves the same model, whatever was solved
  between (one that reaches, three that do not)."""
  sm, q0 = SelfModel(), _q0()
  start = q0[sm.arm["left"]].copy()
  cases = ((STAND, LEVER, start, True), (CROUCH, CUBE, start, True),
           (CROUCH, CUBE, start + 0.2, False), (STAND, CUBE, None, True))

  def solve(posture, goal, start, seeded, side="left"):
    rc.statue(sm, posture, q0, {}, None, fast=True)
    posed = sm.d.qpos.tobytes()
    q = rc._reaching(sm, side, goal.pos, goal.rot, start, seeded)
    return posed, None if q is None else q.tobytes(), _state(sm)
  first = [solve(*c) for c in cases]
  assert [f[1] is None for f in first] == [False, True, True, True], "the premise: one reaches"
  # ...other solves between: the other arm, other postures, other starts
  for posture in rc.REACH_POSTURES[3:6]:
    solve(posture, CUBE, start - 0.3, True, side="right")
    solve(posture, LEVER, None, True)
  again = [solve(*c) for c in reversed(cases)][::-1]
  assert again == first


def test_a_plan_that_finds_nothing_makes_no_goal_solve_twice(monkeypatch):
  """A refused plan as `Reach._planned` asks it (`own`): its no-slack pass
  makes none of the goal solves its slack pass saw come back None, and the
  plan's answer and the model it leaves are the plan's without the memo; a
  second plan solves as the first did."""
  sm, q0 = SelfModel(), _q0()
  start = q0[sm.arm["left"]].copy()
  postures = rc.REACH_POSTURES[:3]
  solves = _counted(monkeypatch)
  got = rc.plan("left", CUBE, sm, postures=postures, start=start, own={})
  memo, state = list(solves), _state(sm)
  solves.clear()
  # ...nothing kept for the next plan: it solves as the first did
  assert rc.plan("left", CUBE, sm, postures=postures, start=start, own={}) is None
  assert solves == memo
  solves.clear()
  _without_memo(monkeypatch)
  assert rc.plan("left", CUBE, sm, postures=postures, start=start, own={}) is None
  assert got is None and [s for s in solves if s[0]] == [(True, p) for p in postures], (
    "the premise: every posture's goal solve made with slack")
  assert [s for s in solves if not s[0]] == [(False, p) for p in postures], (
    "the premise: and every one again without it")
  assert memo == [(True, p) for p in postures], "a goal solve made again without slack"
  assert _state(sm) == state


def test_a_plan_found_only_without_slack_is_the_same_plan_from_fewer_solves(monkeypatch):
  """The crouch's goal solve comes back None with slack and is not made
  again; the stand's plan at full stretch is the plan without the memo, its
  arms bit for bit, and so is the model it leaves."""
  sm, q0 = SelfModel(), _q0()
  start = q0[sm.arm["left"]].copy()
  solves = _counted(monkeypatch)
  got = rc.plan("left", LEVER, sm, postures=(CROUCH, STAND), start=start, own={})
  memo, state = list(solves), _state(sm)
  solves.clear()
  _without_memo(monkeypatch)
  was = rc.plan("left", LEVER, sm, postures=(CROUCH, STAND), start=start, own={})
  assert was is not None and was[0] == STAND and was[3] is False, "the premise: at full stretch"
  assert (False, CROUCH) in solves, "the premise: the crouch's goal solve made again"
  assert got[0] == was[0] and got[3] is was[3]
  assert got[1].tobytes() == was[1].tobytes() and got[2].tobytes() == was[2].tobytes()
  assert (False, CROUCH) not in memo and len(memo) == len(solves) - 1
  assert _state(sm) == state


def test_a_refused_reach_plans_as_it_did_from_fewer_solves(monkeypatch):
  """`Reach._planned` on a bare reach at the stand (its lean, its other
  arm, its arm's command as the start): refused as asked and half a turn
  round, the same answer as without the memo, each plan's no-slack goal
  solves gone, and the planner's model left alike."""
  postures = rc.REACH_POSTURES[:3]
  solves = _counted(monkeypatch)
  r = _standing_reach()
  got = r._planned("left", CUBE, rc.APPROACH_M, postures, True)
  memo, state = list(solves), _state(r._planner_model())
  solves.clear()
  _without_memo(monkeypatch)
  r = _standing_reach()
  was = r._planned("left", CUBE, rc.APPROACH_M, postures, True)
  assert was[0] is None and was[2] is None and was[3] is None, "the premise: refused out of reach"
  assert len([s for s in solves if not s[0]]) == 2 * len(postures), "the premise: both grips' no-slack solves"
  assert got[0] is None and got[2] is None and got[3] is None
  assert got[1].pos.tobytes() == was[1].pos.tobytes() and got[1].rot.tobytes() == was[1].rot.tobytes()
  assert memo == [s for s in solves if s[0]] and _state(r._planner_model()) == state
