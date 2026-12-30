"""How often the arm's solve runs into a joint's stop and sends the rest of its step (A127's instrument, loop-1228: a
score for the row alone, never merged). Imported before the flight; `row()` is what it counted.

`SelfModel.solve` (arms.py 309-311) asks a joint on its stop to go further, drops that share of the step and sends the
rest, which moves the hand the wrong way: the answer can be worse than the arm it began from. Every solve is passed
through unchanged. Nothing is drawn, no sensor is sampled, nothing the robot reads is written.

A solve is one of three kinds, told apart by the model it is made on:
- the arm loop's own, made every tick on the live model (`Reach.self_model`, inside `Reach._update`). Its places:
  "reach waits" (a hand held at its pre-grasp while the body takes the look's posture), "reach" (its way in), "carry"
  (`move_hand`, a lift), "pull", "pull asks" (whether it reaches the hand), "hold after X", "stop of P" (a second solve
  in the tick, as a move in phase P is stopped; "stop, pushed" where a push did it), "back-out" (a `withdraw`'s first
  leg: the rest of its way home is joint space, no solve), "raise, turned" and "raise" (its place alone);
- "look's swing": the waiting arm foretold on `swing_model`;
- a plan's ("plan: ..."), on the planner's model.

`row()`:
- `solves`: how many, by place;
- `stops`: "verb|place" -> [solves whose answer has a joint on its stop, those of them that missed (past the solver's
  tolerance), those NO NEARER to the command (place and 0.3 x turn) than the arm they began from, those of these with
  something in the jaws, the farthest one of these missed (cm, deg), the largest step of a joint from the command last
  sent in one of these (rad)]; a plan's rows hold the first two alone;
- `free`: the loop's solves that missed and came no nearer with NO joint on its stop;
- `first`, `worst`: runs of the loop's no-nearer ticks, the first five and the five that lost most: [t, ticks, the
  verb's number, the verb, the place, the hand, 1 with something in its jaws, the miss of the arm it began from (cm,
  deg), the answer's (cm, deg), the largest step (rad)];
- `plans`: for `plan` (a reach's) and `posture_for` (a carry's, a pull's) [goals asked, refused, refused with an arm
  that reaches the goal in a posture tried once the joints on their stops are left out of the step (`solve_again`, on a
  model of its own; slack, way and trunk not asked again), refusals not asked for want of budget], `path_for` its first
  two.

With `SOLVE_AGAIN=1` in the environment A127's rule acts on the loop's own solves: a no-nearer one with a joint on its
stop is solved again with such joints left out, none turned further than `RAISE_RATE` lets it in a tick, and that is
sent where it comes nearer, else the arm it began from (`again`: [ticks, those the arm kept, the largest step sent])."""
import math
import os
import sys

import numpy as np

from pluggybot.humanoid import reach
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.arms import (IK_DAMPING, IK_POS_TOL, IK_ROT_TOL, IK_ROT_WEIGHT, IK_STEP, RANGE_MARGIN,
                                     SelfModel, _rot_error)
from pluggybot.lifecycle import HubLifecycle

AGAIN = bool(os.environ.get("SOLVE_AGAIN"))
BOX = reach.RAISE_RATE * reach.EVERY_S
APART_S = 0.1         # a run of ticks ends once this long passes without one
KEPT = 5
ASK_MOST = 1500       # a flight's refused plans are asked again with this many solves in all
LIVES: list = []
S = {"solves": {}, "stops": {}, "free": 0, "again": [0, 0, 0.0], "err": []}
RUN: dict = {}
FIRST: list = []
WORST: list = []
LAST: dict = {}       # hand -> the move its hold follows
SEEN: dict = {}       # hand -> the tick `_update` last solved it in: a second in one tick is its stop's
TICK: list = [None]   # the `Reach` whose tick it is
PLAN: dict = {}       # kind -> [asked, refused, an arm now, not asked]
ASKED = [0]
OPEN: list = [None]   # the misses of the plan being made
MINE: dict = {}


def miss(ep, er):
  return math.hypot(ep, IK_ROT_WEIGHT * er)


def off(sm, side, pos, rot):
  p, r = sm.grip_pose(side)
  return (float(np.linalg.norm(np.asarray(pos, dtype=float) - p)),
          0.0 if rot is None else float(np.linalg.norm(_rot_error(np.asarray(rot), r))))


def solve_again(sm, side, pos, rot, box=None, iters=40):
  """`SelfModel.solve` from the arm `sm.q` holds, every joint on its stop -- or as far as `box`, rad, lets it turn --
  left out of a step that would push it on."""
  idx = sm.arm[side]
  lo, hi = sm.ranges[idx, 0] + RANGE_MARGIN, sm.ranges[idx, 1] - RANGE_MARGIN
  q = np.clip(sm.q[idx], lo, hi)
  if box is not None:
    lo, hi = np.maximum(lo, q - box), np.minimum(hi, q + box)
  sm._set_arm(side, q)
  pos = np.asarray(pos, dtype=float)
  for _ in range(iters):
    p, r = sm.grip_pose(side)
    e, j, er = pos - p, sm.jacobian(side), 0.0
    near = float(np.linalg.norm(e)) < IK_POS_TOL
    if rot is None:
      j = j[:3]
    else:
      e_r = _rot_error(np.asarray(rot), r)
      er = float(np.linalg.norm(e_r))
      e = np.concatenate([e, IK_ROT_WEIGHT * e_r])
      j[3:] *= IK_ROT_WEIGHT
    if near and er < IK_ROT_TOL:
      break
    free, dq = np.ones(len(q), bool), np.zeros(len(q))
    for _ in range(len(q)):
      jf = j[:, free]
      dq = np.zeros(len(q))
      dq[free] = jf.T @ np.linalg.solve(jf @ jf.T + IK_DAMPING ** 2 * np.eye(len(e)), e)
      out = free & (((q <= lo) & (dq < 0)) | ((q >= hi) & (dq > 0)))
      if not out.any():
        break
      free &= ~out
    went = np.clip(q + np.clip(dq, -IK_STEP, IK_STEP), lo, hi)
    done = float(np.abs(went - q).max()) < 1e-7
    q = went
    sm._set_arm(side, q)
    if done:
      break
  return (q, *off(sm, side, pos, rot))


def place(rc, side, by):
  """Where the arm loop's solve is made: its caller's name, and in `_update` the hand's phase."""
  if by == "_held":
    LAST[side] = name = "carry"
  elif by == "_pulled":
    LAST[side] = name = "pull"
  elif by in ("_reaching", "_straight_up", "_eased_stop"):
    name = {"_reaching": "pull asks", "_straight_up": "raise", "_eased_stop": "stop, pushed"}[by]
  elif by != "_update":
    name = by
  else:
    phase, t = rc.phase[side], float(rc.d.time)
    second, SEEN[side] = SEEN.get(side) == t, t
    if second:
      name = f"stop of {phase}"
    elif phase == "approach":
      name = "reach waits" if rc.looking[side] else "reach"
      LAST[side] = "reach"
    elif phase == "retreat":
      LAST[side] = name = "raise, turned" if rc.lifted[side] else "back-out"
    elif phase == "hold":
      name = "hold after " + LAST.get(side, "?")
    else:
      name = phase
  return name


def now_of(rc):
  life = next((x for x in reversed(LIVES) if rc is None or getattr(x.body, "reach", None) is rc), None)
  return getattr(life, "step_now", None) or {}


def close(side):
  run = RUN.pop(side, None)
  if run is None:
    return
  (where, n, holds), (ep0, er0, ep, er) = run["key"], run["at"]
  told = [round(run["t0"], 2), run["n"], n, run["verb"], where, side, holds, round(100 * ep0, 1),
          round(math.degrees(er0)), round(100 * ep, 1), round(math.degrees(er)), round(run["step"], 2)]
  if len(FIRST) < KEPT:
    FIRST.append(told)
  WORST.append((run["lost"], told))
  WORST.sort(key=lambda r: -r[0])
  del WORST[KEPT:]


def count(rc, where, side, on, missed, back, step, ep0, er0, ep, er):
  """One solve booked: `rc` the `Reach` it is the arm loop's of, None for a foretold arm's or a plan's."""
  S["solves"][where] = S["solves"].get(where, 0) + 1
  if rc is not None:
    S["free"] += missed and back and not on
  if not on:
    return
  now = now_of(rc)
  verb = now.get("verb") or "-"
  b = S["stops"].setdefault(f"{verb}|{where}", [0, 0] if rc is None else [0, 0, 0, 0, 0.0, 0, 0.0])
  b[0] += 1
  b[1] += missed
  if rc is None or not (missed and back):
    return
  holds, t = int(bool(rc.grippers[side].held())), float(rc.d.time)
  b[2] += 1
  b[3] += holds
  b[4], b[5] = max(b[4], round(100 * ep, 1)), max(b[5], round(math.degrees(er)))
  b[6] = max(b[6], round(step, 3))
  key, run = (where, now.get("n"), holds), RUN.get(side)
  if run is None or run["key"] != key or t - run["t1"] > APART_S:
    close(side)
    run = RUN[side] = {"key": key, "verb": verb, "t0": t, "n": 0, "lost": -1.0, "step": 0.0, "at": None}
  run["t1"] = t
  run["n"] += 1
  run["step"] = max(run["step"], step)
  lost = miss(ep, er) - miss(ep0, er0)
  if lost > run["lost"]:
    run["lost"], run["at"] = lost, (ep0, er0, ep, er)


_solve = SelfModel.solve


def solve(self, side, pos, rot=None, iters=40):
  by, rc, idx = sys._getframe(1).f_code.co_name, TICK[0], self.arm[side]
  live = rc is not None and rc.self_model is self
  swing = not live and any(self is m for m in reach._SWING.values())
  start = self.q[idx].copy()
  body = None if live or swing or OPEN[0] is None else self.d.qpos.copy()
  ep0, er0 = off(self, side, pos, rot) if live else (0.0, 0.0)
  q, ep, er = _solve(self, side, pos, rot, iters)
  lo, hi = self.ranges[idx, 0] + RANGE_MARGIN, self.ranges[idx, 1] - RANGE_MARGIN
  on, missed = bool(((q <= lo) | (q >= hi)).any()), not (ep < IK_POS_TOL and er < IK_ROT_TOL)
  back = live and miss(ep, er) >= miss(ep0, er0)
  try:
    where = place(rc, side, by) if live else "look's swing" if swing else f"plan: {by.strip('_')}"
    sent = np.array(rc.q_cmd[side], dtype=float) if live else start
    count(rc if live else None, where, side, on, missed, back, float(np.abs(q - sent).max()), ep0, er0, ep, er)
    if body is not None and on and not (ep < reach.REACH_POS_TOL and er < reach.REACH_ROT_TOL):
      OPEN[0].append((body, start, np.array(pos, dtype=float), None if rot is None else np.array(rot, dtype=float)))
  except Exception as e:                       # a score never ends a flight
    if len(S["err"]) < 3:
      S["err"].append(repr(e)[:80])
  if not (AGAIN and live and on and missed and back):
    return q, ep, er
  self._set_arm(side, start)
  got = solve_again(self, side, pos, rot, BOX, iters)
  kept = not miss(got[1], got[2]) < miss(ep0, er0)
  if kept:
    got = (start, ep0, er0)
    self._set_arm(side, start)
  S["again"][0] += 1
  S["again"][1] += kept
  S["again"][2] = max(S["again"][2], round(float(np.abs(got[0] - sent).max()), 3))
  return got


SelfModel.solve = solve
_update = reach.Reach._update


def update(self, dt):
  TICK[0] = self
  try:
    return _update(self, dt)
  finally:
    TICK[0] = None


reach.Reach._update = update


def refused(kind, side, goal, misses):
  """Of a goal a plan refused: whether an arm reaches it in a posture tried, the joints on their stops left out."""
  head = next((x.body.reach.head_kind for x in reversed(LIVES) if hasattr(x.body, "reach")), "lidar")
  if head not in MINE:
    MINE[head] = SelfModel(hm.spec_for(head))
  sm = MINE[head]
  at = [m for m in misses if float(np.linalg.norm(m[2] - goal)) < 1e-9 and len(m[0]) == sm.m.nq]
  if ASKED[0] + len(at) > ASK_MOST:
    PLAN[kind][3] += 1
    return
  for body, q0, pos, rot in at:
    ASKED[0] += 1
    sm.d.qpos[:] = body
    sm.q = body[sm.qadr].copy()
    sm._set_arm(side, q0)
    _, ep, er = solve_again(sm, side, pos, rot, iters=80)
    if ep < reach.REACH_POS_TOL and er < reach.REACH_ROT_TOL:
      PLAN[kind][2] += 1
      return


def watched(kind, f, side_goal):
  def g(*a, **kw):
    if OPEN[0] is not None:                    # a plan within a plan: the outer one's
      return f(*a, **kw)
    n, OPEN[0] = PLAN.setdefault(kind, [0, 0, 0, 0]), []
    try:
      got = f(*a, **kw)
    finally:
      misses, OPEN[0] = OPEN[0], None
    n[0] += 1
    if got is None:
      n[1] += 1
      try:
        if side_goal is not None:
          refused(kind, *side_goal(a, kw), misses)
      except Exception as e:
        if len(S["err"]) < 3:
          S["err"].append(repr(e)[:80])
    return got
  return g


reach.plan = watched("plan", reach.plan, lambda a, kw: (a[0], np.asarray(a[1].pos, dtype=float)))
reach.Reach.posture_for = watched("posture_for", reach.Reach.posture_for,
                                  lambda a, kw: (a[1], np.asarray(a[2], dtype=float)))
reach.Reach.path_for = watched("path_for", reach.Reach.path_for, None)
_begun = HubLifecycle.__init__


def begun(self, *a, **kw):
  _begun(self, *a, **kw)
  LIVES.append(self)


HubLifecycle.__init__ = begun


def row() -> dict:
  for side in tuple(RUN):
    close(side)
  return {"solves": S["solves"], "stops": S["stops"], "free": int(S["free"]), "first": FIRST,
          "worst": [r for _, r in WORST], "plans": {k: v if k != "path_for" else v[:2] for k, v in PLAN.items()},
          **({"again": S["again"]} if AGAIN else {}), **({"err": S["err"]} if S["err"] else {})}
