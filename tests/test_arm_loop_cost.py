"""The arm loop's cost on standing robots, cut bit for bit (SimNotes, "The arm
loop's cost, cut bit for bit"): each member below does the arithmetic it
always did -- against its old body, kept here as the oracle -- with none of
numpy's Python around it (the Python-level calls it makes, counted), and an
arm at the command it was just posed at is not posed again."""

import ast
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.humanoid.arms import SelfModel
from pluggybot.perception.encoders import quantised


def _ours(fn, *args) -> list[str]:
  """Where every Python-level function `fn(*args)` runs lives, `fn` itself
  first -- once warmed, a first call may import."""
  fn(*args)
  seen = []

  def prof(frame, event, arg):
    if event == "call":
      seen.append(frame.f_code.co_filename.replace("\\", "/").split("/")[-1])
  sys.setprofile(prof)
  try:
    fn(*args)
  finally:
    sys.setprofile(None)
  return seen


# ---- the old bodies, the oracles ---------------------------------------------

def _old_pose(self, q, gravity_b):
  g = np.asarray(gravity_b, dtype=float)
  g = g / np.linalg.norm(g)
  pitch = math.asin(max(-1.0, min(1.0, g[0])))
  roll = math.atan2(-g[1], -g[2])
  self.q = np.array(q, dtype=float)
  d = self.d
  d.qpos[:] = 0.0
  d.qpos[self.qadr] = self.q
  quat = np.zeros(4)
  mujoco.mju_euler2Quat(quat, np.array([roll, pitch, 0.0]), "XYZ")
  d.qpos[3:7] = quat
  mujoco.mj_kinematics(self.m, d)
  heads = [math.atan2(d.geom_xmat[g_][3], d.geom_xmat[g_][0]) for g_ in self.soles]
  yaw = math.atan2(sum(math.sin(h) for h in heads), sum(math.cos(h) for h in heads))
  bottoms = [d.geom_xpos[g_] - d.geom_xmat[g_].reshape(3, 3)[:, 2] * self.m.geom_size[g_][2]
             for g_ in self.soles]
  mid = np.mean(bottoms, axis=0)
  turn = np.zeros(4)
  mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), -yaw)
  c, s = math.cos(-yaw), math.sin(-yaw)
  rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  d.qpos[0:3] = rz @ (-mid)
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, turn, quat)
  d.qpos[3:7] = out
  mujoco.mj_kinematics(self.m, d)
  mujoco.mj_comPos(self.m, d)


def _old_jacobian(sm, side):
  jp, jr = np.zeros((3, sm.m.nv)), np.zeros((3, sm.m.nv))
  mujoco.mj_jacSite(sm.m, sm.d, jp, jr, sm.grip[side])
  cols = sm.vadr[sm.arm[side]]
  return np.vstack([jp[:, cols], jr[:, cols]])


def _old_turned(at, speed, goal, dt):
  to_go = goal - at
  brake = rc.WAIST_ACCEL * dt * (np.sqrt(0.25 + 2.0 * np.abs(to_go) / (rc.WAIST_ACCEL * dt * dt))
                                 - 0.5)
  want = np.sign(to_go) * np.minimum(brake, rc.WAIST_RATE)
  speed = speed + np.clip(want - speed, -rc.WAIST_ACCEL * dt, rc.WAIST_ACCEL * dt)
  step = speed * dt
  there = (((np.sign(step) == np.sign(to_go)) & (np.abs(step) >= np.abs(to_go)))
           | ((np.abs(to_go) < 1e-9) & (np.abs(speed) <= rc.WAIST_ACCEL * dt)))
  return np.where(there, goal, at + step), np.where(there, 0.0, speed)


def _same(a, b) -> bool:
  a, b = np.asarray(a), np.asarray(b)
  return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


#: Every array a pose leaves, as it is read after (`mj_kinematics`, `mj_comPos`).
POSED = ("qpos", "xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "geom_xpos",
         "geom_xmat", "site_xpos", "site_xmat", "subtree_com", "cinert", "cdof")


def _posed(sm) -> list[bytes]:
  return [np.asarray(getattr(sm.d, f)).tobytes() for f in POSED] + [sm.q.tobytes()]


def _poses(n: int):
  """What a pose is handed: standing and noisy, any joints at any tilt (a
  fall), a statue's exact gravity with its signed zeros, counted joints, a
  list and an unnormalised gravity, gravity along an axis."""
  rng = np.random.default_rng(1202)
  q0 = np.array([hm.stand_qpos().get(n_, 0.0) for n_ in hm.JOINT_NAMES])
  for i in range(n):
    kind = i % 7
    if kind == 0:
      yield q0 + rng.normal(0, 2e-3, len(q0)), np.array([0.01, -0.002, -1.0]) + rng.normal(0, 2e-3, 3)
    elif kind == 1:
      yield rng.uniform(-2, 2, len(q0)), rng.normal(0, 1, 3)
    elif kind == 2:
      yield q0.copy(), np.array([rng.choice([0.0, -0.0]), rng.choice([0.0, -0.0]), -1.0])
    elif kind == 3:
      pitch, roll = rng.uniform(-0.2, 1.2), rng.choice([0.0, -0.0, rng.normal(0, 0.05)])
      yield q0.copy(), np.array([math.sin(pitch), -math.cos(pitch) * math.sin(roll),
                                 -math.cos(pitch) * math.cos(roll)])
    elif kind == 4:
      lsb = 3.836e-4
      yield np.round((q0 + rng.normal(0, 3e-3, len(q0))) / lsb) * lsb, np.array([0.02, 0.001, -0.9998])
    elif kind == 5:
      yield list(q0 + rng.normal(0, 1e-2, len(q0))), [0, 0, -9]
    else:
      g = np.zeros(3)
      g[rng.integers(3)] = rng.choice([1.0, -1.0])
      yield q0 + rng.normal(0, 0.5, len(q0)), g


# ---- each member's arithmetic, to the bit --------------------------------------

def test_a_pose_is_the_arithmetic_it_always_was():
  """Every array a pose leaves, bit for bit as its old body left them: over
  what the arm loop, the odometry and the fall watch hand it, and a statue's
  signed zeros -- and a gravity of four numbers (its first three read off
  the whole one's norm), and a drawing with a third sole (their mean
  `np.mean`'s own)."""
  old, new = SelfModel(), SelfModel()
  for q, g in _poses(350):
    _old_pose(old, q, g)
    new.pose(q, g)
    assert _posed(new) == _posed(old), (q, g)
  q, g = next(_poses(1))
  _old_pose(old, q, np.append(g, 0.3))
  new.pose(q, np.append(g, 0.3))
  assert _posed(new) == _posed(old)
  old, new = SelfModel(), SelfModel()
  for sm in (old, new):
    sm.soles = sm.soles + [sm.soles[0]]
  for q, g in _poses(14):
    _old_pose(old, q, g)
    new.pose(q, g)
    assert _posed(new) == _posed(old), (q, g)


def test_a_jacobian_is_mujocos_into_a_buffer_it_clears():
  """The grip's Jacobian worked out into the model's own buffer -- poisoned
  first, as whatever the last call left there -- is its old body's to the
  bit, and a copy: the next call never moves it (`solve` scales its rows in
  place)."""
  sm = SelfModel()
  rng = np.random.default_rng(7)
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  for _ in range(60):
    sm.pose(q0 + rng.normal(0, 0.5, len(q0)), rng.normal(0, 1, 3))
    for side in hm.SIDES:
      sm._jac[:] = np.nan
      got = sm.jacobian(side)
      assert _same(got, _old_jacobian(sm, side))
      kept = got.copy()
      sm.jacobian(hm.SIDES[0] if side != hm.SIDES[0] else hm.SIDES[1])
      assert _same(got, kept)


def test_a_count_is_np_rounds_to_the_bit():
  """`np.rint` is the ufunc `np.round` calls for no decimals: every half to
  even, every signed zero, and the type each caller hands it back."""
  rng = np.random.default_rng(3)
  for lsb in (3.836e-4, 1e-4, 0.5, 2.0 ** -12):
    xs = [0.0, -0.0, 0.5, -0.5, 1.5, -2.5, 1e-300, -1e-300] + list(rng.normal(0, 1, 40))
    xs += [k * lsb / 2 for k in range(-7, 8)]
    for x in xs:
      for form in (float(x), np.float64(x), np.array(x), np.array([x, -x, 3 * x])):
        want = np.round(np.asarray(form) / lsb) * lsb
        got = quantised(form, lsb)
        assert _same(got, want) and type(got) is type(want), (lsb, form)


def test_a_waist_command_on_its_goal_and_still_is_what_its_walk_would_say():
  """`turned` on its goal and still says where the step's walk would leave
  it -- every signed zero, nan and infinity, and a step of no time, of less,
  of a time whose square vanishes or of an endless one -- and anywhere else
  walks it as before."""
  vals = [0.0, -0.0, 0.3, -0.3, 1e-12, math.pi / 3, np.nan, np.inf, -np.inf]
  for at in vals:
    for speed in vals:
      for goal in vals:
        for dt in (0.01, 0.002, 0.0, -0.01, 1e-200, np.inf, np.nan):
          a, s, g = np.array([at]), np.array([speed]), np.array([goal])
          with np.errstate(all="ignore"):
            want = _old_turned(a, s, g, dt)
            got = rc.turned(a, s, g, dt)
          assert _same(got[0], want[0]) and _same(got[1], want[1]), (at, speed, goal, dt)
          # ...in arrays of its own, as `np.where` makes them: the goal is
          # the posture's, which moves under a command that shares it
          assert not any(np.shares_memory(x, y) for x in got for y in (a, s, g))


# ---- none of numpy's Python around them ------------------------------------------

def test_the_arm_loops_members_run_none_of_numpys_python():
  """A pose (the arm loop's twice a tick, the odometry's once, the fall
  watch's at 50 Hz), a grip's Jacobian (two a tick), a count (every joint
  read, every gripper's sample) and the waist's command at rest run no
  Python-level function but their own: numpy's wrappers round a few
  numbers -- `np.mean`, `np.linalg.norm`, `np.vstack`, `np.round`,
  `np.clip` -- were most of what they cost."""
  sm = SelfModel()
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  assert _ours(sm.pose, q0, np.array([0.01, -0.002, -1.0])) == ["arms.py"]
  assert _ours(sm.jacobian, "left") == ["arms.py"]
  assert _ours(quantised, np.float64(0.3), 1e-4) == ["encoders.py"]
  assert _ours(quantised, np.arange(3.0), 1e-4) == ["encoders.py"]
  assert _ours(rc.turned, np.array([0.0]), np.zeros(1), np.array([0.0]), 0.01) == ["reach.py"]


# ---- the reach's own model, only ever posed whole --------------------------------------

#: Where code outside `SelfModel` may write the reach's own model of itself:
#: `Reach._arm_at_cmd` sets its joints' mirror (`q`) as `_set_arm` would where
#: the model stands at them already. Adding one is a decision made here.
OWN_MODEL_WRITERS = {("humanoid/reach.py", "_arm_at_cmd", "sm.q[arm]")}
#: MuJoCo's own that write nothing a pose leaves: the cameras' frames.
_HARMLESS = {"mj_camlight"}


def _chain(node):
  """An attribute or subscript chain's names, outermost first:
  `self.self_model.d.qpos[3]` -> [self, self_model, d, qpos]; else None."""
  out = []
  while True:
    if isinstance(node, ast.Subscript):
      node = node.value
    elif isinstance(node, ast.Attribute):
      out.append(node.attr)
      node = node.value
    elif isinstance(node, ast.Name):
      return [node.id] + out[::-1]
    else:
      return None


def _writes_own_model(tree) -> list[tuple[str, str]]:
  """Each place a function writes the reach's own model of itself -- into
  `<...>.self_model.<d, m or q>`, or a name bound to `<...>.self_model` in
  the function -- or hands its `m` or `d` to a `mujoco.mj_*` call: (the
  function, what it writes)."""
  found = []
  for fn in ast.walk(tree):
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
      continue
    bound = {n.targets[0].id for n in ast.walk(fn)
             if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
             and (_chain(n.value) or [""])[-1] == "self_model"}

    def own(node):
      c = _chain(node)
      if not c:
        return None
      if "self_model" in c:
        return c[c.index("self_model") + 1:]
      return c[1:] if c[0] in bound else None
    for node in ast.walk(fn):
      if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
          for one in (t.elts if isinstance(t, ast.Tuple) else [t]):
            if (own(one) or [""])[0] in ("d", "m", "q"):
              found.append((fn.name, ast.unparse(one)))
      elif isinstance(node, ast.Call):
        f = _chain(node.func)
        if f and len(f) == 2 and f[0] == "mujoco" and f[1].startswith("mj_") and f[1] not in _HARMLESS:
          if any(own(a) in (["m"], ["d"]) for a in node.args):
            found.append((fn.name, ast.unparse(node.func)))
  return found


def test_the_reachs_own_model_is_only_ever_posed_whole():
  """The arm loop skips posing an arm at the command it was just posed at
  (`Reach._arm_at_cmd`) because its model of itself is only ever posed whole
  -- by `SelfModel.pose`, `_set_arm` and `restore_kept`, each running
  `mj_kinematics` and `mj_comPos` -- so its frames are its joints'. Written
  into in place, or run through MuJoCo by hand (a planner's way: kinematics
  alone, `mj_comPos`'s frames left as they were), a skip would read stale
  frames, and every gravity feed and Jacobian after it would move."""
  src = Path(__file__).resolve().parents[1] / "src" / "pluggybot"
  writers = set()
  for path in sorted(src.rglob("*.py")):
    for fn, what in _writes_own_model(ast.parse(path.read_text(), filename=str(path))):
      writers.add((str(path.relative_to(src)), fn, what))
  assert writers == OWN_MODEL_WRITERS, writers ^ OWN_MODEL_WRITERS


def test_the_fence_sees_a_write_to_the_reachs_own_model():
  def found(code):
    return _writes_own_model(ast.parse("def f(self):\n" + "".join(f"  {line}\n" for line in code)))
  assert found(["self.self_model.d.qpos[3] = 1.0"])
  assert found(["sm = self.self_model", "sm.d.qpos[:] = q"])
  assert found(["sm = body.reach.self_model", "sm.q, x = q, 1"])
  assert found(["sm = self.self_model", "mujoco.mj_kinematics(sm.m, sm.d)"])
  assert found(["mujoco.mj_forward(self.self_model.m, self.self_model.d)"])
  assert not found(["sm = self.self_model", "mujoco.mj_camlight(sm.m, sm.d)"])
  assert not found(["sm = self._planner_model()", "sm.d.qpos[:] = self.self_model.d.qpos",
                    "mujoco.mj_kinematics(sm.m, sm.d)"])
  assert not found(["x = self.self_model.d.qpos[3]", "self.self_model._set_arm('left', q)"])


# ---- an arm at its command, posed once a tick ----------------------------------------

def _standing():
  from pluggybot.humanoid.policy import StandDriver
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  stand = StandDriver(model, data)
  return model, data, stand, rc.Reach(model, data, stand)


def test_an_arm_at_its_command_is_posed_once_a_tick(monkeypatch):
  """Standing with its hands at rest, the arm loop poses its model of itself
  from its senses and again with its arms at their commands -- two
  kinematics each -- and sets no arm to the command it was just posed at
  again (four a tick, never six). An arm going somewhere is posed where its
  command moves it (five), and a skipped pose leaves the model as posing it
  would have, to the bit."""
  model, data, stand, reach = _standing()
  sm = reach.self_model
  counts, ticking = [], [False]
  kinematics = mujoco.mj_kinematics

  def counted(m, d):
    if ticking[0] and m is sm.m:
      counts[-1] += 1
    return kinematics(m, d)
  monkeypatch.setattr(mujoco, "mj_kinematics", counted)
  update = reach._update

  def ticked(dt):
    counts.append(0)
    ticking[0] = True
    try:
      return update(dt)
    finally:
      ticking[0] = False
  reach._update = ticked

  def fly(seconds):
    counts.clear()
    for _ in range(int(round(seconds / model.opt.timestep))):
      stand.step()
      reach.step()
      mujoco.mj_step(model, data)
    return list(counts)

  assert set(fly(0.3)) == {4}
  # ...and what a skip leaves is what a pose would: set again, nothing moves
  before = _posed(sm)
  for side in hm.SIDES:
    sm._set_arm(side, reach.q_cmd[side])
  assert _posed(sm) == before
  # ...an arm walked in joint space is posed where its command moves it
  q = reach.rest["left"].copy()
  q[hm.ARM.index("elbow")] += 0.3
  reach.set_joints("left", q)
  assert set(fly(0.05)) == {5}
