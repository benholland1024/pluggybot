"""What the stations and the joints' drivers read at every physics step, bit
for bit what they always read (SimNotes, "What every step reads, bit for
bit"): the old bodies are kept here as the oracles."""

import types
from pathlib import Path

import mujoco
import numpy as np

from pluggybot.activity import station as st
from pluggybot.activity.station import (
  BREAK_N, CAPTURE_GAP_M, CAPTURE_LATERAL_M, CAPTURE_TILT_DEG, CLEAR_M, CUP_MOUTH_M, PARK_N,
  Station, attach_station,
)
from pluggybot.humanoid.senses import JointSense
from pluggybot.perception.encoders import quantised

MODELS = Path(__file__).resolve().parents[1] / "models"


class _OldStation(Station):
  """The station as it read the step before: every constraint row's type and
  id for each load, each of `data`'s arrays again where it is used."""

  def _load(self, data, eq):
    rows = np.flatnonzero((data.efc_type[:data.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
                          & (data.efc_id[:data.nefc] == eq))
    return data.efc_force[rows[:3]].copy() if len(rows) >= 3 else np.zeros(3)

  def sense(self, model, data):
    mated = ""
    for eq, (root, port) in self.ports.items():
      if data.eq_active[eq]:
        out = data.site_xmat[port].reshape(3, 3)[:, 2]
        self._draw_in(data, eq)
        if self._pull.get(eq) is None and self._off(self._load(data, eq), out) >= BREAK_N:
          self._let_go(data, eq)
          self.breaks += 1
        else:
          mated = model.body(root).name
          continue
      if self._armed[eq] and data.eq_active[self.cup]:
        continue
      gap, lateral, tilt = self._port_offset(data, port)
      if not self._armed[eq]:
        self._armed[eq] = gap > CLEAR_M or lateral > CLEAR_M
      elif (not mated and not data.eq_active[self.cup]
            and -0.002 <= gap <= CAPTURE_GAP_M and lateral <= CAPTURE_LATERAL_M
            and tilt <= CAPTURE_TILT_DEG and not self._held(data)):
        self._take(data, eq)
        mated = model.body(root).name
    cup_out = -data.site_xmat[self.seat].reshape(3, 3)[:, 2]
    if data.eq_active[self.cup]:
      self._draw_in(data, self.cup)
      if (self._pull.get(self.cup) is None
          and float(self._load(data, self.cup) @ -cup_out) >= PARK_N):
        self._let_go(data, self.cup)
    else:
      dist = float(np.linalg.norm(data.site_xpos[self.back] - data.site_xpos[self.seat]))
      if not mated and dist <= CUP_MOUTH_M and not self._held(data):
        self._take(data, self.cup)
    self.set(mated=mated, parked=bool(data.eq_active[self.cup]), breaks=self.breaks)


def _world(cls):
  """Two stations either side of two robots' ports, with other rows before
  and after their welds' (a hinge's equality first, its friction, a ball on
  the floor): (model, data, the two stations as `cls`)."""
  spec = mujoco.MjSpec()
  spec.modelfiledir = str(MODELS)
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
  for i, (root, prefix) in enumerate((("pluggybot", ""), ("r2_pluggybot", "r2_"))):
    arm = spec.worldbody.add_body(name=f"arm{i}", pos=[2.0, i, 1.0])
    arm.add_joint(name=f"arm{i}", type=mujoco.mjtJoint.mjJNT_HINGE, frictionloss=0.1)
    arm.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0], pos=[0.2, 0, 0])
    # a port whose z looks down the room at the first station, and a little aside
    robot = spec.worldbody.add_body(name=root, pos=[-0.5, 0.3 * i, 0.9])
    robot.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.2], pos=[-0.1, 0, 0],
                   contype=0, conaffinity=0)
    robot.add_site(name=f"{prefix}charge_port", zaxis=[1.0, 0.1, 0.05])
  ball = spec.worldbody.add_body(pos=[2.0, 2.0, 0.05])
  ball.add_freejoint()
  ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0])
  spec.add_equality(name="arms", type=mujoco.mjtEq.mjEQ_JOINT, name1="arm0", name2="arm1")
  for name, pose in (("station", (0.0, 0.0, 0.0)), ("other", (0.0, 1.5, 0.3))):
    attach_station(spec, pose, name=name, roots=("pluggybot", "r2_pluggybot"))
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data, [cls(model, data, n) for n in ("station", "other")]


def _put(model, data, station, pos, axis):
  """The plug free, still, its face at `pos`, its nose along `axis`."""
  data.eq_active[station.cup] = 0
  station._pull.pop(station.cup, None)
  station._armed[station.cup] = False
  x = np.asarray(axis, float) / np.linalg.norm(axis)
  y = np.cross((0.0, 0.0, 1.0), x)
  y /= np.linalg.norm(y)
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, np.column_stack([x, y, np.cross(x, y)]).flatten())
  j = model.joint(f"{station.name}_plug")
  data.qpos[j.qposadr[0]:j.qposadr[0] + 7] = [*pos, *q]
  data.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0.0


def _day(cls):
  """A plug's day, every step's whole state: parked; pulled across its cup
  (kept) and straight out of it (let go); set at the first robot's port
  (taken, drawn in), pulled there under the port's hold, pushed into it and
  pulled past the hold (let go), left in its funnel (not taken), carried off
  and set there again under that pull (let go the step it is seated), then at
  the second's; put back in the cup's mouth (taken, drawn in), and there
  again under a pull past the cup's."""
  model, data, stations = _world(cls)
  s, j = stations[0], model.joint("station_plug").dofadr[0]
  plug = s.plug
  rows, seen, loads = [], [], []

  def step(n, pull=(0.0, 0.0, 0.0)):
    for _ in range(n):
      data.xfrc_applied[plug, :3] = pull
      mujoco.mj_step(model, data)
      for x in stations:
        loads.append([x._load(data, e) for e in x.catches])
      for x in stations:
        x.sense(model, data)
      rows.append((repr([(x.flags, x._armed, x.breaks) for x in stations]),
                   repr([{e: p and (p[0], p[1].tobytes(), p[2].tobytes()) for e, p in x._pull.items()}
                         for x in stations]),
                   data.eq_active.tobytes(), model.eq_data.tobytes(), data.qpos.tobytes()))
    seen.append((s.flags["mated"], s.flags["parked"], s.breaks))

  def at_port(prefix, gap, across=0.0):
    port = model.site(f"{prefix}charge_port").id
    out = data.site_xmat[port].reshape(3, 3)[:, 2].copy()
    side = np.cross((0.0, 0.0, 1.0), out)
    _put(model, data, s, data.site_xpos[port] + out * gap + side * across, -out)
    return out
  step(20)
  step(20, (0.0, 12.0, 0.0))             # across the cup
  s._held = lambda data, roots=None: True      # a hand on it: the cup would take it back
  step(20, (-12.0, 0.0, 0.0))            # straight out of it
  del s._held
  out = at_port("", 0.008, 0.012)
  step(20, 60.0 * out)                   # drawn in against a pull past its hold: kept
  step(50)                               # seated
  step(30, 12.0 * out)                   # under the port's hold
  step(10, -60.0 * out)                  # pushed into it, past any hold: kept
  step(3, 60.0 * out)                    # past it
  at_port("", 0.008)
  step(5)                                # ...in its funnel yet: not taken again
  at_port("", 0.2)
  step(3)                                # out of it: armed
  out = at_port("", 0.008)
  step(60, 60.0 * out)                   # pulled past its hold all through its draw-in: let go as it is seated
  at_port("", 0.2)
  step(3)
  at_port("r2_", 0.005)
  step(70)
  data.eq_active[list(s.ports)] = 0
  seat = data.site_xpos[s.seat]
  _put(model, data, s, seat + [-st.PLUG_LEN_M - 0.01, 0.0, 0.0], (-1.0, 0.0, 0.0))
  s._armed[s.cup] = True
  step(60, (-12.0, 0.0, 0.0))            # the cup's own draw-in, pulled as before: kept
  step(110)
  s._let_go(data, s.cup)
  s._armed[s.cup] = True
  step(200, (-12.0, 0.0, 0.0))           # ...and by the cup, as it is seated there; taken again
  assert abs(data.qvel[j:j + 6]).max() < 50.0, "the world was thrown"
  return rows, seen, loads, [len(x.catches) for x in stations]


def test_a_stations_step_is_bit_for_bit_what_it_was():
  """Its flags, its catches, where each weld draws its plug and so the whole
  world, step for step; and every catch's load, read among the equalities'
  rows alone, is the one read among every constraint's."""
  was, seen, old_loads, catches = _day(_OldStation)
  now, same, new_loads, _ = _day(Station)
  assert seen == same and seen == [
    ("", True, 0), ("", True, 0), ("", False, 0),
    ("pluggybot", False, 0), ("pluggybot", False, 0), ("pluggybot", False, 0), ("pluggybot", False, 0),
    ("", False, 1), ("", False, 1), ("", False, 1), ("", False, 2), ("", False, 2),
    ("r2_pluggybot", False, 2), ("", True, 2), ("", True, 2), ("", True, 2)], seen
  for i, (a, b) in enumerate(zip(was, now, strict=True)):
    assert a == b, f"step {i}"
  laid = 0
  for i, (a, b) in enumerate(zip(old_loads, new_loads, strict=True)):
    assert len(a) == len(b) == catches[i % 2]
    for old, new in zip(a, b):
      if new is None:
        assert not old.any(), f"step {i // 2}: a weld's row missed"
      else:
        assert old.tobytes() == new.tobytes(), f"step {i // 2}"
        laid += 1
  assert laid > 600 and any(new is None for b in new_loads for new in b)


def _old_read(self, data):
  """`JointSense.read` as it was: each draw through `uniform` and `normal`."""
  n, k = len(self.qadr), len(self.shared)
  slack, current = np.empty(n), np.empty(n)
  slack[self.shared] = self.rng.uniform(-0.5, 0.5, k)
  current[self.shared] = self.rng.normal(0.0, 1.0, k)
  for i, rng in self.own:
    slack[i], current[i] = rng.uniform(-0.5, 0.5), rng.normal(0.0, 1.0)
  q = data.qpos[self.qadr] + slack * self.backlash
  tau = data.actuator_force[self.act] + current * self.tau_noise
  tau = np.clip(quantised(tau, self.tau_lsb), -self.tau_top, self.tau_top)
  return (quantised(q, self.pos_lsb), quantised(data.qvel[self.vadr], self.vel_lsb), tau)


def test_a_joints_reply_is_bit_for_bit_what_it_was_and_so_is_its_noise():
  """Position, speed and torque, torques past their field's last count and
  none at all among them; and every stream, the shared block's and the
  waist's own, stands where it stood after as many reads."""
  model = mujoco.MjModel.from_xml_path(str(MODELS / "humanoid.xml"))
  was, now = JointSense(model, key="109"), JointSense(model, key="109")
  assert was.own and len(was.shared) > 20
  rng = np.random.default_rng(109)
  top = 0
  for i in range(300):
    # ...what it reads, in arrays of their own: no physics is asked anything
    data = types.SimpleNamespace(qpos=rng.normal(0.0, 1.0, model.nq), qvel=rng.normal(0.0, 3.0, model.nv),
                                 actuator_force=rng.normal(0.0, 60.0, model.nu) * (rng.random(model.nu) < 0.8))
    a, b = _old_read(was, data), now.read(data)
    assert [x.tobytes() for x in a] == [x.tobytes() for x in b], i
    assert repr(was.kept_state()) == repr(now.kept_state()), i
    top += int((np.abs(a[2]) == was.tau_top).sum())
  assert top > 100, "no torque past its field's last count"
