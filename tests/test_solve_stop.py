"""`SelfModel.solve` ends where its joints come back bit for bit to joints it
held (#769): an iteration is a function of the joints alone, so from there it
cycles and its cap's joints are known -- returned, and the model posed, as
the cap would leave them (SimNotes, "A solve ended where its joints come
back"). Each rule pinned on the robot's model of itself, against the solve
before #769 copied line for line but for #820's step (`_to_the_cap`), as
cheaply as it fails -- and the cycle's phase on iterations whose cycles are
known (`_Walked`): the model's grid meets a cycle whose cap falls off its
first member only as the machine's last bits fall.
"""

import math
import warnings

import numpy as np
import pytest

from pluggybot.humanoid import arms
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach

TURNS = {"fwd": arms.FORWARD, "down": arms.DOWN, "none": None}

#: Targets on the model of itself posed at the stand afresh, each solved from
#: the arm hanging (40 iterations, a tick's) and from each of `reach.SEEDS`
#: (80, a seeded solve's): among them, as `_to_the_cap` runs them, fixed
#: points, cycles whose cap falls on their first member and on another,
#: solves that converge and solves capped with no return (picked off a grid
#: round the arm's reach, 0.15-0.95 m ahead and 0.25-1.65 m up, the robot
#: posed afresh before each solve). ⚠ The rest of the model is part of the
#: iteration: the other arm posed elsewhere, its last bits part (a Jacobian is
#: read through the body's centre of mass).
TARGETS = [
  ("left", (0.15, -0.45, 1.65), "down"),
  ("left", (0.15, -0.15, 1.65), "down"),
  ("left", (0.15, -0.45, 0.25), "down"),
  ("left", (0.15, -0.45, 0.25), "fwd"),
  ("left", (0.55, -0.15, 0.25), "down"),
  ("left", (0.15, 0.15, 1.3), "fwd"),
  ("left", (0.15, -0.45, 1.65), "none"),
  ("left", (0.15, -0.15, 0.95), "none"),
  ("right", (0.15, -0.15, 0.95), "fwd"),
]
STAND = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
UPRIGHT = np.array([0.0, 0.0, -1.0])


def _step(q, j, e, lo, hi):
  """#820's step, written apart from the solve's: damped least squares over
  every joint but those on an end of `lo`..`hi` that the step over the rest
  would turn past it."""
  free = np.ones(len(q), dtype=bool)
  while True:
    of = j * free
    dq = of.T @ np.linalg.solve(of @ of.T + arms.IK_DAMPING ** 2 * np.eye(len(e)), e)
    past = ((q >= hi) & (dq > 0.0)) | ((q <= lo) & (dq < 0.0))
    if not past.any():
      return dq
    free &= ~past


def _to_the_cap(sm, side, pos, rot, iters):
  """The solve before #769, line for line but for its step (#820's,
  `_step`), to its tolerance or its cap; and the iteration its joints first
  came back to joints it held, with the iteration they came back to (None if
  never), read beside it."""
  idx = sm.arm[side]
  lo, hi = sm.ranges[idx, 0] + arms.RANGE_MARGIN, sm.ranges[idx, 1] - arms.RANGE_MARGIN
  q = np.clip(sm.q[idx], lo, hi)
  sm._set_arm(side, q)
  ep, er = np.inf, np.inf
  seen, back = {q.tobytes(): 0}, None
  for k in range(1, iters + 1):
    have_p, have_r = sm.grip_pose(side)
    e_p = np.asarray(pos, dtype=float) - have_p
    ep = float(np.linalg.norm(e_p))
    if rot is None:
      e, j, er = e_p, sm.jacobian(side)[:3], 0.0
    else:
      e_r = arms._rot_error(np.asarray(rot), have_r)
      er = float(np.linalg.norm(e_r))
      e = np.concatenate([e_p, arms.IK_ROT_WEIGHT * e_r])
      j = sm.jacobian(side)
      j[3:] *= arms.IK_ROT_WEIGHT
    if ep < arms.IK_POS_TOL and er < arms.IK_ROT_TOL:
      break
    dq = np.clip(_step(q, j, e, lo, hi), -arms.IK_STEP, arms.IK_STEP)
    q = np.clip(q + dq, lo, hi)
    if back is None:
      at = seen.setdefault(q.tobytes(), k)
      if at < k:
        back = (k, at)
    sm._set_arm(side, q)
  have_p, have_r = sm.grip_pose(side)
  ep = float(np.linalg.norm(np.asarray(pos) - have_p))
  er = 0.0 if rot is None else float(np.linalg.norm(arms._rot_error(np.asarray(rot), have_r)))
  return q, ep, er, back


@pytest.fixture(scope="module")
def counted():
  """The model of itself, every solve's iterations counted (its Jacobian is
  read once an iteration)."""
  sm = arms.SelfModel()
  ran, read = [0], sm.jacobian

  def jacobian(side):
    ran[0] += 1
    return read(side)
  sm.jacobian = jacobian
  return sm, ran


def _from(sm, side, start):
  """Posed at the stand afresh, the arm hanging or at a seed."""
  sm.pose(STAND, UPRIGHT)
  if start is not None:
    sm.q[sm.arm[side]] = reach.seed(side, reach.SEEDS[start])


def _left(sm, side):
  """What a solve leaves the model posed as: its joints, its qpos and its
  grip's place, bit for bit."""
  return sm.q.tobytes(), sm.d.qpos.tobytes(), sm.d.site_xpos[sm.grip[side]].tobytes()


def _both(sm, ran, side, pos, rot, start, iters, again=False):
  """The solve and the one before #769 from the same arm: each one's answer,
  how it left the model, and its iterations -- `again`, each solved twice,
  the second from where the first left the arm."""
  out = []
  for solver in (lambda *a: _to_the_cap(sm, *a), sm.solve):
    _from(sm, side, start)
    if again:
      solver(side, pos, rot, iters)
    ran[0] = 0
    got = solver(side, pos, rot, iters)
    out.append((got, _left(sm, side), ran[0]))
  return out


def _same(cap, new):
  (q0, ep0, er0, *_), left0, _ = cap
  (q1, ep1, er1), left1, _ = new
  assert q1.tobytes() == q0.tobytes() and ep1 == ep0 and er1 == er0, "its answer is not the cap's"
  assert left1 == left0, "it left the model posed otherwise than the cap does"


@pytest.fixture(scope="module")
def grid(counted):
  """Every target solved from the arm hanging (40 iterations) and from each
  seed (80), the solve and the one before #769 from the same arm: (side,
  pos, turn, start, iters, the old one's, the new one's)."""
  sm, ran = counted
  out = []
  for side, pos, turn in TARGETS:
    for start, iters in [(None, 40)] + [(i, 80) for i in range(len(reach.SEEDS))]:
      cap, new = _both(sm, ran, side, np.array(pos), TURNS[turn], start, iters)
      out.append((side, pos, turn, start, iters, cap, new))
  return out


def test_a_solve_ends_where_its_joints_come_back_with_what_its_cap_would_return(grid):
  """#769: the solve before it ran to its cap long after its joints had come
  back to where they had been -- a fixed point, or a cycle at its step's clip
  -- and every iteration there changed nothing it returns. Now it ends at the
  first return, with the joints the cap would end on (a cycle's member at the
  cap's phase), the model posed as the cap leaves it, its errors read there;
  one that converges or never comes back runs as it did. Every solve of the
  grid is the cap's to the bit and runs to its own first return; which kinds
  the grid meets is the machine's arithmetic, so a kind missing is said, not
  failed (the phase is pinned apart, on cycles that are known:
  `test_a_cycle_ends_on_its_member_at_the_caps_phase`), but a grid where
  nothing came back leaves the rule unflown."""
  kinds = {"fixed": 0, "cycle, first member": 0, "cycle, another": 0, "converges": 0, "capped": 0}
  saved = 0
  for side, pos, turn, start, iters, cap, new in grid:
    _same(cap, new)
    (_, ep, er, back), ran_cap, ran_new = cap[0], cap[2], new[2]
    if back is None:
      assert ran_new == ran_cap, (side, pos, turn, start, ran_new, ran_cap)
      kinds["converges" if ep < arms.IK_POS_TOL and er < arms.IK_ROT_TOL else "capped"] += 1
      continue
    k, at = back
    assert ran_cap == iters and ran_new == k, (
      f"{side} {pos} {turn} from {start}: it ran {ran_new} iterations, its joints back at {k}")
    saved += iters - k
    kinds["fixed" if k - at == 1 else
          "cycle, first member" if (iters - at) % (k - at) == 0 else "cycle, another"] += 1
  assert saved > 0, f"no solve on the grid came back to joints it held: {kinds}"
  missing = [kind for kind, n in kinds.items() if not n]
  if missing:
    warnings.warn(f"the grid met no {missing} in this machine's arithmetic: pick its targets again")


def test_the_stop_at_the_cap_the_start_and_no_iteration_returns_what_the_cap_would(counted, grid):
  """Its edges, on a return the grid met (the shortest cycle first, a fixed
  point where there is one): joints come back on the cap's own iteration
  (nothing left to save); a solve begun where the cap ends it (the same
  target solved again from where the last left the arm: back at the cycle's
  length, to its start); and no iteration at all."""
  sm, ran = counted
  found = [g for g in grid if g[5][0][3] is not None]
  assert found, "no solve on the grid came back: the edges have nothing to stand on"
  side, pos, turn, start, iters, cap, _ = min(found, key=lambda g: g[5][0][3][0] - g[5][0][3][1])
  (k, at), pos, rot = cap[0][3], np.array(pos), TURNS[turn]
  c, n = _both(sm, ran, side, pos, rot, start, k)
  _same(c, n)
  assert c[0][3] == (k, at) and c[2] == n[2] == k, (c[0][3], c[2], n[2])
  c, n = _both(sm, ran, side, pos, rot, start, iters, again=True)
  _same(c, n)
  assert c[0][3] == (k - at, 0) and (c[2], n[2]) == (iters, k - at), (c[0][3], c[2], n[2])
  c, n = _both(sm, ran, side, pos, rot, start, 0)
  _same(c, n)
  assert c[2] == n[2] == 0 and math.isfinite(n[0][1])


#: Corners of three joints' ranges, each joint at its low end (False) or its
#: high (True), all apart: `_Walked` walks the first `n`.
CORNERS = [(False, False, False), (True, False, False), (True, True, False),
           (False, True, True), (True, True, True), (False, False, True),
           (True, False, True), (False, True, False)]


def _next(path, at, corner):
  """The known iteration: the next corner of `path`, and from its last back
  to `path[at]`."""
  i = path.index(corner)
  return path[i + 1] if i + 1 < len(path) else path[at]


class _Walked(arms.SelfModel):
  """A model of itself with no drawing, its iteration KNOWN: three joints,
  each range narrower than a step's clip (`arms.IK_STEP`), so every
  iteration puts each joint on an end of its range EXACTLY, whatever the
  machine's arithmetic -- the grip read pushed past a step toward the next
  corner (`_next`) -- and the joints walk `path`, then come back to
  `path[at]`: a cycle of `len(path) - at` from iteration `at`, its first
  return at iteration `len(path)`. Each corner's error has a size of its
  own; where the model was posed and read, and its iterations, are kept.
  ⚠ It stands in for what `solve` reads today -- `arm`, `ranges`, `q`,
  `_set_arm`, `grip_pose`, `jacobian` -- and nothing else (no drawing, no
  `d`): a solve that reads more fails here by that name, and its stand-in
  goes here."""

  def __init__(self, path, at):
    half = arms.RANGE_MARGIN + arms.IK_STEP / 4
    self.path, self.at = path, at
    self.arm = {"left": np.arange(3)}
    self.ranges = np.array([[-half, half]] * 3)
    self.q = self.corner(path[0])
    self.posed, self.read, self.ran = [], [], 0

  def corner(self, bits):
    """A corner's joints: each on the end of its range `solve` holds it to."""
    lo, hi = self.ranges[:, 0] + arms.RANGE_MARGIN, self.ranges[:, 1] - arms.RANGE_MARGIN
    return np.where(bits, hi, lo)

  def _set_arm(self, side, q_arm):
    self.q[self.arm[side]] = q_arm
    self.posed.append(self.q.copy())

  def grip_pose(self, side):
    self.read.append(self.q.copy())
    now = tuple(bool(b) for b in self.q > 0.0)
    push = np.where(_next(self.path, self.at, now), 1.0, -1.0)
    past = 10.0 * arms.IK_STEP * (1.0 + arms.IK_DAMPING ** 2)   # ...a step's clip, once damped
    return -push * past * (1 + self.path.index(now)), np.eye(3)

  def jacobian(self, side):
    self.ran += 1
    return np.vstack([np.eye(3), np.zeros((3, 3))])


@pytest.mark.parametrize("n, at", [(5, 2), (4, 0), (3, 2), (7, 1)],
                         ids=["3 from 2", "4 from 0", "fixed at 2", "6 from 1"])
def test_a_cycle_ends_on_its_member_at_the_caps_phase(n, at):
  """#769's stop on cycles that are known (`_Walked`): the grid above meets a
  cycle whose cap falls off its first member only as the machine's last bits
  fall, and where it meets none it only warns. Here every cap from none to
  three laps past the first return: the joints the cap would end on -- the
  corner the iteration walks to in that many steps, never the stop's own
  arithmetic -- the model posed and its errors read there, and the solve
  ended at its first return; beside the solve before #769, run to its cap on
  the same iteration, which comes back where it is said to."""
  path = CORNERS[:n]
  for iters in range(n + 3 * (n - at) + 1):
    want = path[0]
    for _ in range(iters):
      want = _next(path, at, want)
    new, old = _Walked(path, at), _Walked(path, at)
    q, ep, er = new.solve("left", np.zeros(3), None, iters)
    joints, where = new.corner(want), f"cap {iters}"
    assert q.tobytes() == joints.tobytes(), f"{where}: not the joints its cap ends on"
    assert new.posed[-1].tobytes() == new.read[-1].tobytes() == joints.tobytes(), (
      f"{where}: not posed and read where its cap leaves it")
    assert new.ran == min(iters, n), f"{where}: {new.ran} iterations, its first return at {n}"
    q0, ep0, er0, back = _to_the_cap(old, "left", np.zeros(3), None, iters)
    assert q0.tobytes() == q.tobytes() and (ep0, er0) == (ep, er), f"{where}: not the cap's"
    assert back == ((n, at) if iters >= n else None) and old.ran == iters, (where, back, old.ran)
