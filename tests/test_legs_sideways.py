"""A sideways walk's planted foot under `sensors="cameras"` (#837, lane C;
`odometry.HEAVIER`): the foot changes by the weight each sole bears, solved
from its leg's six drivers' torques (`StanceOdometry._bearing`), never by
height -- soles fed straight in, a load stubbed, no physics; and one sidestep
flown on the bare floor."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import odometry as od

# a sole's four bottom corners on the floor with the pelvis at the origin, m
LEFT = np.array([[0.152, 0.145, 0.0], [0.152, 0.055, 0.0], [-0.068, 0.145, 0.0], [-0.068, 0.055, 0.0]])
RIGHT = LEFT * [1, -1, 1]
HIGH = 0.73
W = 436.0  # the body's weight, N (the stubbed model's)


def _walk(ticks, lift_from, load_from, sideways=True, exact=True, loads=None, odo=None, start=0):
  """The pelvis walks LEFT 1 cm a tick from tick 1; the right sole stays
  planted; the left one, held at first, lifts 2 mm (a shuffle: under
  `SWAP_M`) and swings with the pelvis from `lift_from`; the right sole bears
  the weight from `load_from` (`loads(i)` overrides: each sole's push, N)."""
  i = [start]
  if odo is None:
    odo = od.StanceOdometry(NS(soles=(0, 1), m=NS(body_subtreemass={0: W / 9.81}, opt=NS(gravity=(0, 0, -9.81))),
                               root=0), NS(yaw=lambda: 0.0), exact=exact)
    odo.sideways = sideways

  def soles(q, g):
    y = 0.01 * i[0]
    left = LEFT + ([0, 0.01 * (i[0] - lift_from + 1), 0.002] if i[0] >= lift_from else 0)
    odo.corners = np.array([left - [0, y, HIGH], RIGHT - [0, y, HIGH]])
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles
  odo._centre_at = lambda tau, f, apart: None
  odo._bearing = lambda tau: (loads(i[0]) if loads else
                              np.array([0.1 * W, 0.9 * W]) if i[0] >= load_from else np.array([W, 0.0]))
  for i[0] in range(start, ticks):
    odo.step(None, None, tau=np.zeros(len(hm.JOINT_NAMES)))
  return odo


def test_a_sidestep_changes_its_planted_foot_by_the_weight_it_bears():
  """The right sole takes the weight at tick 1, both still down; the left
  lifts 2 mm and swings from tick 4. By load the foot changes at tick 3 and
  the walk is whole; by height (no sideways ask) the left is held as it
  swings, the walk read 8 of its 11 cm short -- as a sidestep's shuffle read
  on the bare floor; and under the LIDAR the step is as it stood."""
  odo = _walk(12, lift_from=4, load_from=1)
  assert odo.foot == 1 and odo.y == pytest.approx(0.11, abs=1e-9)
  for kw in ({"sideways": False}, {"exact": False}):
    odo = _walk(12, lift_from=4, load_from=1, **kw)
    assert odo.foot == 0 and odo.y == pytest.approx(0.03, abs=1e-9), kw


def test_a_swinging_legs_spike_changes_no_foot_until_it_has_held_three_ticks():
  """A swinging leg's own torques read up to 500 N on one tick: the other
  sole heavier two ticks running changes nothing; three do."""
  def spike(n):
    return lambda i: np.array([0.1 * W, 0.9 * W]) if 1 <= i <= n else np.array([W, 0.0])
  assert _walk(3, lift_from=99, load_from=99, loads=spike(2)).foot == 0
  assert _walk(4, lift_from=99, load_from=99, loads=spike(3)).foot == 1
  # ...and heavier by under the share is no change
  assert _walk(8, lift_from=99, load_from=99,
               loads=lambda i: np.array([0.5 * W - 40, 0.5 * W + 40])).foot == 0


def test_a_change_by_load_counts_its_tick_off_the_foot_it_takes():
  """The left lifts on the very tick the third heavier reading changes the
  foot: counted off the foot it leaves, that tick is lost; off the one that
  has borne the weight three ticks, the walk is whole."""
  odo = _walk(12, lift_from=3, load_from=1)
  assert odo.foot == 1 and odo.y == pytest.approx(0.11, abs=1e-9)


def test_a_load_not_read_keeps_the_held_foot_a_few_ticks_then_the_heights_rule_decides():
  """A torque reply at its range's end (or none) is no reading (`_bearing`):
  the held foot is kept `UNREAD_TICKS` ticks running -- the left lifting
  5 mm stays held -- then the height's rule decides (the right), so a driver
  that stops replying never freezes the foot; every such tick is counted
  (`unread`)."""
  odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True,
                          torque_top=np.full(len(hm.JOINT_NAMES), 1.0))
  odo.sideways = True
  i = [0]

  def soles(q, g):
    up = 0.005 if i[0] >= 2 else 0.0
    odo.corners = np.array([LEFT + [0, 0, up] - [0, 0, HIGH], RIGHT + [0, 0, 0.001] - [0, 0, HIGH]])
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles
  odo._centre_at = lambda tau, f, apart: None
  feet = []
  for i[0] in range(7):
    odo.step(None, None, tau=np.full(len(hm.JOINT_NAMES), 1.0))
    feet.append(odo.foot)
  # tick 0 takes a foot by height; ticks 1-3 unread, held; tick 4 the height's
  assert od.UNREAD_TICKS == 3 and feet == [0, 0, 0, 0, 1, 1, 1] and odo.unread == 6
  assert odo._bearing(None) is None
  assert odo._bearing(np.full(len(hm.JOINT_NAMES), np.nan)) is None


def test_a_reading_between_unread_ticks_begins_their_run_again():
  """Every other tick not read, each between readings that keep the held
  foot: each is the first of its run, so the left -- lifted 5 mm, which the
  height's rule would leave -- stays held for good."""
  odo = od.StanceOdometry(NS(soles=(0, 1), m=NS(body_subtreemass={0: W / 9.81}, opt=NS(gravity=(0, 0, -9.81))),
                             root=0), NS(yaw=lambda: 0.0), exact=True)
  odo.sideways = True
  i = [0]

  def soles(q, g):
    up = 0.005 if i[0] >= 1 else 0.0
    odo.corners = np.array([LEFT + [0, 0, up] - [0, 0, HIGH], RIGHT + [0, 0, 0.001] - [0, 0, HIGH]])
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles
  odo._centre_at = lambda tau, f, apart: None
  odo._bearing = lambda tau: None if i[0] % 2 else np.array([W, 0.0])
  for i[0] in range(2 * od.UNREAD_TICKS + 3):
    odo.step(None, None, tau=np.zeros(len(hm.JOINT_NAMES)))
    assert odo.foot == 0, i[0]
  assert odo.unread == od.UNREAD_TICKS + 1


def test_a_load_not_read_leaves_the_count_where_it_was():
  """Two heavier readings, a tick not read, and one more: the change comes
  then, the count left where the unread tick found it -- and the run of
  unread ticks rides a restart."""
  reads = {0: None, 1: [0.0, W], 2: [0.0, W], 3: None, 4: [0.0, W]}
  odo = _walk(5, lift_from=99, load_from=0, loads=lambda i: None if reads[i] is None else np.array(reads[i]))
  assert odo.foot == 1 and odo.unread == 1
  odo._unread_run = 2
  back = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
  back.restore_kept(odo.kept_state())
  assert back._unread_run == 2


def test_the_gates_word_is_a_plain_bool_and_its_save_dumps():
  """A command of numpy floats (a step's way off `to_seat`) leaves the
  gate's word a plain bool; and kept, any truthy word dumps as JSON."""
  import json
  from pluggybot.humanoid.mission import HumanoidMission
  me = _mission_stub()
  me.odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
  HumanoidMission._before_step(me, np.array([0.0, 0.3, 0.0]))
  assert type(me.odo.sideways) is bool and me.odo.sideways
  me.odo.sideways = np.True_
  assert json.loads(json.dumps(me.odo.kept_state()))["sideways"] is True


def test_a_sideways_walks_word_its_count_and_last_soles_ride_a_restart():
  """A restart is a continuation: broken two heavier readings in, the change
  comes on the same tick, counted off the soles the save kept."""
  whole = _walk(12, lift_from=3, load_from=1)
  half = _walk(3, lift_from=3, load_from=1)
  assert half._heavier == 2
  back = od.StanceOdometry(NS(soles=(0, 1), m=NS(body_subtreemass={0: W / 9.81}, opt=NS(gravity=(0, 0, -9.81))),
                              root=0), NS(yaw=lambda: 0.0), exact=True)
  back.restore_kept(half.kept_state())
  assert back.sideways
  _walk(12, lift_from=3, load_from=1, odo=back, start=3)
  assert (back.x, back.y, back.foot) == pytest.approx((whole.x, whole.y, whole.foot), abs=1e-12)


def test_each_soles_push_is_read_off_its_legs_drivers_torques():
  """`_bearing` through the model of itself standing: torques that hold the
  legs against their weight and balance a push on each sole's bottom middle
  (tau = held - J^T w, the drivers' replies) give that push back."""
  import mujoco
  from pluggybot.humanoid.arms import SelfModel
  sm = SelfModel()
  odo = od.StanceOdometry(sm, NS(yaw=lambda: 0.0), exact=True)
  stand = hm.stand_qpos()
  odo.step(np.array([stand.get(n, 0.0) for n in hm.JOINT_NAMES]), np.array([0.0, 0.0, -1.0]))
  m, d = sm.m, sm.d
  held = sm._held()
  tau = np.zeros(len(hm.JOINT_NAMES))
  pushes = (np.array([5.0, -3.0, 300.0, 2.0, -4.0, 1.0]), np.array([-2.0, 6.0, 136.0, -1.0, 3.0, 0.5]))
  for i, s in enumerate(hm.SIDES):
    g = sm.soles[i]
    p = d.geom_xpos[g] - d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][2]
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, jacr, p, m.geom_bodyid[g])
    at_v = [m.jnt_dofadr[m.joint(f"{s}_{j}").id] for j in hm.LEG]
    at_q = [hm.JOINT_NAMES.index(f"{s}_{j}") for j in hm.LEG]
    tau[at_q] = held[at_v] - np.vstack((jacp, jacr))[:, at_v].T @ pushes[i]
  assert odo._bearing(tau) == pytest.approx([300.0, 136.0], abs=1e-6)


def test_a_leg_near_straight_is_no_reading():
  """`_bearing` posed with both knees 0.05 rad off straight (its Jacobian's
  smallest singular value about 0.007, under `LEG_SIGMA`) reads nothing
  from torques it would read bent 0.3 rad (about 0.04): along a straight leg
  the push is what its torques cannot tell."""
  from pluggybot.humanoid.arms import SelfModel
  sm = SelfModel()
  odo = od.StanceOdometry(sm, NS(yaw=lambda: 0.0), exact=True)
  stand = hm.stand_qpos()
  q = np.array([stand.get(n, 0.0) for n in hm.JOINT_NAMES])
  tau = np.zeros(len(hm.JOINT_NAMES))
  read = {}
  for knee in (0.3, 0.05):
    for s in hm.SIDES:
      q[hm.JOINT_NAMES.index(f"{s}_knee")] = knee
      q[hm.JOINT_NAMES.index(f"{s}_hip_pitch")] = q[hm.JOINT_NAMES.index(f"{s}_ankle_pitch")] = -knee / 2
    odo.step(q, np.array([0.0, 0.0, -1.0]))
    read[knee] = odo._bearing(tau)
  assert read[0.3] is not None and read[0.05] is None


def _mission_stub():
  return NS(_aside=None, legs="walk", data=NS(time=0.0), odo=NS(sideways=False),
            walker=NS(ask=lambda *a: None, step=lambda carrying: None),
            reach=NS(carried=lambda s: False, step=lambda: None, pace=None),
            stand=NS(step=lambda pace: None), stepping=False, step_walk=False, getup=None,
            _steps=0, _fall_every=1)


def test_the_mission_tells_its_odometry_a_sideways_ask_until_its_legs_stand():
  """The wiring: from the walker's first sideways ask, through its last
  strides (nothing asked), until another move is asked or its legs are the
  walker's no more -- a step aside's too, which asks no sideways part
  (`_aside_twist`): begun on legs a cut step left walking it kept the word."""
  from pluggybot.humanoid.mission import HumanoidMission
  me = _mission_stub()
  for command, legs, want in (((0.3, 0.0, 0.0), "walk", False), ((0.0, 0.3, 0.0), "walk", True),
                              ((0.0, 0.0, 0.0), "walk", True), ((0.3, 0.0, 0.0), "walk", False),
                              ((0.0, 0.3, 0.0), "walk", True), ((0.0, 0.0, 0.5), "walk", False),
                              ((0.0, 0.3, 0.0), "walk", True), ((0.0, 0.0, 0.0), "stand", False),
                              ((0.3, 0.0, 0.0), "walk", False)):
    me.legs = legs
    HumanoidMission._before_step(me, command)
    assert me.odo.sideways is want, (command, legs)
  me._aside, me._aside_command = object(), lambda command, t: command
  for command in ((0.3, 0.0, 0.0), (0.0, 0.0, 0.5)):
    me.odo.sideways = True
    HumanoidMission._before_step(me, command)
    assert me.odo.sideways is False, command


def test_the_mission_tells_its_odometry_a_steps_walk_until_its_legs_stand():
  """...and a step's walk (`step_walk`, the body's word), asked no sideways
  part: from its first tick, through the walk's end, until its legs are the
  walker's no more -- and a walk between places is never told."""
  from pluggybot.humanoid.mission import HumanoidMission
  me = _mission_stub()
  for word, command, legs, want in ((False, (0.3, 0.0, 0.0), "walk", False),
                                    (True, (0.3, 0.0, 0.0), "walk", True),
                                    (False, (0.0, 0.0, 0.0), "walk", True),
                                    (False, (0.0, 0.0, 0.0), "stand", False),
                                    (False, (0.3, 0.0, 0.0), "walk", False),
                                    (True, (0.0, 0.0, 0.0), "stand", False)):
    me.step_walk, me.legs = word, legs
    HumanoidMission._before_step(me, command)
    assert me.odo.sideways is want, (word, command, legs)


@pytest.mark.parametrize("cut", ["closed", "restored"])
def test_a_drive_after_a_step_cut_off_is_not_counted_by_load(cut):
  """A step cut off in its walk -- closed part-way (a stand-up landing in it),
  or saved there and restored, which ends its routine -- leaves its legs
  walking and the word set, and a drive on walking legs hands nothing over:
  the whole drive after it went by load. Flown on the bare floor, through the
  step's own routine and the drive's."""
  import mujoco
  from pluggybot.body import body_for

  def built():
    model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for("cameras")))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return body_for(model, data, grid_bounds=(-5, -5, 5, 5), sensors="cameras", noise="side/0")

  def go(body, routine, n):
    for _ in range(n):
      body.stepper.apply(routine.send(None))
      mujoco.mj_step(body._m, body._d)
      body.stepper.after_step()
  body = built()
  step = body.step_routine(0.4)
  while not body.mission.step_walk:
    go(body, step, 1)
  go(body, step, 100)
  assert body.mission.odo.sideways
  if cut == "closed":
    step.close()
  else:
    kept, saved = body.mission.kept_state(), body._d
    body = built()
    mujoco.mj_copyData(body._d, body._m, saved)
    assert body.mission.restore_kept(*kept)
  mi = body.mission
  assert mi.legs == "walk" and mi.odo.sideways       # cut off mid-stride, the word still set
  x, y, _ = mi.pose
  go(body, mi.drive_to_routine(x + 1.0, y), 5)
  assert mi.legs == "walk" and mi.odo.sideways is False


def test_a_steps_walks_and_only_they_set_the_word_and_a_close_clears_it():
  """`HumanoidBody.step_routine` sets the mission's `step_walk` for each of
  its walks and clears it after, on a close too (a stand-up landing in it):
  never for its hand-over, its turn or its settle."""
  import unittest.mock as um
  from pluggybot.humanoid.body import HumanoidBody
  seen = []

  def walk(a_, l_, over, by_legs, since, back_in, judged):
    for _ in range(3):
      seen.append(("walk", me.step_walk))
      yield (0.3, 0.0, 0.0)
    return "stepped", None, None

  def leg(name):
    def routine(*a, **kw):
      seen.append((name, me.step_walk))
      yield (0.0, 0.0, 0.0)
      return "stepped"
    return routine

  me = NS(step_walk=False, falls=0, held_s=0.0, sensors="lidar", net=False,
          # ...and no hand holding a thing as the step begins (the step over
          # floor it saw reads each grip, `_step_grips`)
          reach=NS(grippers={s: NS(held=lambda: False) for s in hm.SIDES}),
          odo=NS(corrected=np.zeros(3), exact=False), _getup_routine=leg("getup"),
          to_walk_routine=leg("to_walk"), to_stand_routine=leg("to_stand"))
  body = object.__new__(HumanoidBody)
  body.mission, body._d, body._m = me, NS(time=0.0), NS(opt=NS(timestep=0.5))
  body._kept_off = lambda *a, **kw: None
  body._walk_routine, body._turn_routine = walk, leg("turn")

  def drive(r):
    try:
      while True:
        r.send(None)
    except StopIteration as e:
      return e.value
  with um.patch.object(HumanoidBody, "stance", new_callable=um.PropertyMock,
                       return_value=(0.0, 0.0, 0.0)):
    # ...an oblique step, turned first: two walks where the walker would not
    # walk it as one (`_step_walks`), or one
    drive(body.step_routine(0.02, 0.2, 0.5))
    walks = [w for name, w in seen if name == "walk"]
    assert walks and all(walks) and len(walks) % 3 == 0
    assert {name for name, _ in seen} >= {"getup", "to_walk", "turn", "to_stand"}
    assert not any(w for name, w in seen if name != "walk") and me.step_walk is False
    seen.clear()
    r = body.step_routine(0.2, 0.0, 0.0)
    while not seen or seen[-1][0] != "walk":
      r.send(None)
    assert me.step_walk is True
    r.close()
    assert me.step_walk is False


def test_a_restore_mid_walk_brings_back_the_gates_word_and_never_the_steps():
  """A save in a step's walk: the gate's own word (`odo.sideways`) comes back
  and holds the walk's load until its legs stand (the wiring above); the
  body's word (`step_walk`) does not -- the restore ends the routine that
  would have cleared it, and kept it would send every later walk by load."""
  import mujoco
  from pluggybot.body import body_for

  def body():
    model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for("cameras")))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return body_for(model, data, grid_bounds=(-5, -5, 5, 5), sensors="cameras", noise="side/0")
  a, b = body(), body()
  a.mission.step_walk = a.mission.odo.sideways = True
  state, arrays = a.mission.kept_state()
  assert b.mission.restore_kept(state, arrays)
  assert b.mission.odo.sideways is True and b.mission.step_walk is False


def test_a_sidestep_on_the_bare_floor_moves_the_belief_its_length_and_stops_and_reports_by_height():
  """One 0.20 m sidestep to the left, flown on the bare floor by the camera
  head (`hm.body_xml`, noise `side/0`): the belief's move by load within 1 cm
  of how far the soles truly went, while the step stops, settles and reports
  by its count by height (log entry 304) -- the soles' move and the report
  as the step rule alone flew them (7f5e1bc8: 0.2501 and 0.1996 m), the
  report 5 cm short. The truth judges only."""
  import mujoco
  from pluggybot.body import body_for
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for("cameras")))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data, grid_bounds=(-5, -5, 5, 5), sensors="cameras", noise="side/0")
  # ...let go as the unplug's step back is: its look sees nothing in the way here
  body._back_the_way_in = lambda walks, turn: True
  soles = [model.geom(f"{s}_sole").id for s in hm.SIDES]

  def middle():
    return np.mean([data.geom_xpos[g][:2] for g in soles], axis=0)
  body.run(body.hold_routine(1.0))
  m0, b0 = middle(), np.array(body.mission.pose[:2])
  rep = body.run(body.step_routine(0.0, 0.20, way_in=True))
  moved, believed = math.hypot(*(middle() - m0)), math.hypot(*(np.array(body.mission.pose[:2]) - b0))
  assert rep["why"] == "stepped"
  assert believed == pytest.approx(moved, abs=0.01)
  assert moved == pytest.approx(0.2501, abs=5e-4)
  assert math.hypot(rep["dx"], rep["dy"]) == pytest.approx(0.1996, abs=5e-4)


# ---- a step's own count by height (`odometry.HeightCount`, log entry 304) ----


def test_the_belief_counts_by_load_while_the_steps_count_reads_the_heights_rule_on_the_same_ticks():
  """Two reckonings of the same ticks: the belief by load reads the walk
  whole, 11 cm; the step's count holds the left by height as it swings and
  reads what the height's rule alone reads, 3 cm -- `ahead` the difference."""
  both = _walk(12, lift_from=4, load_from=1)
  by_height = _walk(12, lift_from=4, load_from=1, sideways=False)
  assert both.foot == 1 and both.y == pytest.approx(0.11, abs=1e-9)
  assert both.count.foot == by_height.foot == 0
  assert both.y + both.count.ahead[1] == pytest.approx(by_height.y, abs=1e-12)
  assert by_height.y == pytest.approx(0.03, abs=1e-9) and both.count.ahead[0] == pytest.approx(0.0, abs=1e-12)
  # ...and where the two hold one foot and nothing changed it by load, the
  # moves are one: nothing summed, to the bit
  assert not np.any(by_height.count.ahead)


def test_under_the_lidar_the_steps_count_never_runs():
  """Under the LIDAR (`exact` False) the count stays as made: no foot, its
  sum exactly zero, nothing kept for it."""
  odo = _walk(12, lift_from=4, load_from=1, exact=False)
  assert odo.count.foot is None and odo.count.last is None and not np.any(odo.count.ahead)
  assert "count" not in odo.kept_state()


def test_where_the_two_hold_different_feet_the_count_takes_its_corner_off_its_own():
  """The belief takes the right by load at tick 3; the count holds the left,
  its sole turning 5 deg on the floor about the corner its centre of pressure
  names for it (0; the right's is 3, and the left's lowest is 2): held at
  its own corner the count reads no move; at the belief's or at the lowest,
  a turn about the corner read as one."""
  calls = []
  psi = [0.0]
  odo = od.StanceOdometry(NS(soles=(0, 1), m=NS(body_subtreemass={0: W / 9.81}, opt=NS(gravity=(0, 0, -9.81))),
                             root=0), NS(yaw=lambda: 0.0), exact=True)
  odo.sideways = True
  i = [0]
  flat = LEFT * [1, 1, 0] + [[0, 0, 0.0], [0, 0, 0.0], [0, 0, -0.0005], [0, 0, 0.0]]

  def soles(q, g):
    c, s = math.cos(psi[0]), math.sin(psi[0])
    left = flat[0] + (flat - flat[0]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    odo.corners = np.array([left - [0, 0, HIGH], RIGHT - [0, 0, HIGH]])
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles

  def centre_at(tau, f, apart):
    calls.append((f, apart))
    return (0, 3)[f]
  odo._centre_at = centre_at
  odo._bearing = lambda tau: np.array([0.1 * W, 0.9 * W]) if i[0] >= 1 else np.array([W, 0.0])
  for i[0] in range(4):
    odo.step(None, None, tau=np.zeros(len(hm.JOINT_NAMES)))
  assert (odo.foot, odo.count.foot) == (1, 0) and (odo._loaded, odo.count.loaded) == (3, 0)
  # ...the count's own corner asked with its own foot's gap: the right over the left
  assert calls[-1] == (0, pytest.approx(odo.low[1] - odo.low[0]))
  a0 = odo.count.ahead.copy()
  x0, y0 = odo.x, odo.y
  # ...in under half a second: both soles down longer, the belief holds the
  # middle between them (`BOTH_TICKS`), which the turn of one moves
  for i[0] in range(4, 45):
    psi[0] = math.radians(5) * (i[0] - 4) / 40
    odo.step(None, None, tau=np.zeros(len(hm.JOINT_NAMES)))
  # the belief on the still right reads no move; so does the count on its own corner
  assert (odo.x, odo.y) == pytest.approx((x0, y0), abs=1e-12)
  assert odo.count.ahead == pytest.approx(a0, abs=1e-9)


def _swinging_load():
  """An odometry whose left sole is lifted 2 mm (under `SWAP_M`: the step's
  count holds it) while the load swings from sole to sole every three
  ticks, the belief's foot with it; and its tick."""
  odo = od.StanceOdometry(NS(soles=(0, 1), m=NS(body_subtreemass={0: W / 9.81}, opt=NS(gravity=(0, 0, -9.81))),
                             root=0), NS(yaw=lambda: 0.0), exact=True)
  odo.sideways = True
  i = [0]

  def soles(q, g):
    up = 0.002 if i[0] >= 1 else 0.0
    odo.corners = np.array([LEFT + [0, 0, up] - [0, 0, HIGH], RIGHT - [0, 0, HIGH]])
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles
  odo._centre_at = lambda tau, f, apart: None
  odo._bearing = lambda tau: np.array([0.1 * W, 0.9 * W]) if (i[0] // 3) % 2 == 0 else np.array([0.9 * W, 0.1 * W])

  def tick():
    odo.step(None, None, tau=np.zeros(len(hm.JOINT_NAMES)))
    i[0] += 1
  return odo, tick


def test_a_steps_hand_back_reads_both_soles_planted_by_its_counts_foot():
  """The hand-back's window (#740, `to_stand_routine`) reads `apart`, the
  other sole's lowest corner over the planted one's: under `exact` the step's
  count's planted foot (log entry 304), never the belief's by load. By the
  belief's swinging foot the gap's sign flips in every window and the settle
  ran out its bound; by the count's, both soles read planted."""
  from pluggybot.humanoid.mission import HumanoidMission
  odo, tick = _swinging_load()

  def booked(cmd):
    tick()
    yield cmd
  me = NS(_getup_routine=None, _aside=None, legs="walk", model=NS(opt=NS(timestep=0.02)),
          _booked_routine=booked, odo=odo, stand=NS(last_action=np.zeros(1), posture=np.zeros(1)))
  r = HumanoidMission.to_stand_routine(me, getup=False)
  feet = set()
  try:
    while True:
      next(r)
      feet.add((odo.foot, odo.count.foot))
  except StopIteration as e:
    planted = e.value
  assert {(0, 0), (1, 0)} <= feet, "the premise: the belief's foot swings, the count's holds"
  assert planted is True and me.legs == "stand"


def test_the_unplanted_counter_reads_both_soles_planted_by_the_steps_counts_foot():
  """...and #803's counter (`_read_planted`, a reading a tick), whose word
  zeroes a reach's feet: by the count's foot only the window's first
  readings read nothing up."""
  from pluggybot.humanoid.mission import HumanoidMission
  odo, tick = _swinging_load()
  me = NS(legs="walk", planted=od.PlantedRun(5), odo=odo, unplanted=0)
  for _ in range(40):
    tick()
    HumanoidMission._read_planted(me)
  assert me.unplanted == 4, "only the window's first four readings read nothing up"


def test_a_correction_from_outside_is_counted_by_neither():
  """A correction mid-walk (a station's fix, a wall's heading) moves the
  belief, never the count's sum; and a step's reckoning (`_by_legs`) takes it
  out once: across it, what the step reads moved is the count's own moves."""
  from pluggybot.humanoid.body import HumanoidBody
  whole = _walk(12, lift_from=4, load_from=1)
  odo = _walk(7, lift_from=4, load_from=1)
  body = object.__new__(HumanoidBody)
  body.mission = NS(odo=odo)
  by_legs = body._by_legs()
  at = by_legs((odo.x, odo.y, odo.yaw))
  ahead = odo.count.ahead.copy()
  odo.correct(odo.x + 0.3, odo.y - 0.2, odo.yaw)
  assert np.array_equal(odo.count.ahead, ahead)
  _walk(12, lift_from=4, load_from=1, odo=odo, start=7)
  now = by_legs((odo.x, odo.y, odo.yaw))
  assert odo.count.ahead == pytest.approx(whole.count.ahead, abs=1e-12)
  counted = (_walk(12, lift_from=4, load_from=1, sideways=False).y
             - _walk(7, lift_from=4, load_from=1, sideways=False).y)
  assert (now[0] - at[0], now[1] - at[1]) == pytest.approx((0.0, counted), abs=1e-12)


def test_the_steps_count_rides_a_restart_and_a_save_without_it_counts_afresh():
  """A restart is a continuation: broken where the two hold different feet,
  the count goes on from the foot, corners, corner and sum the save kept,
  as the unbroken one -- and a save from before the count counts afresh."""
  import json
  whole = _walk(12, lift_from=4, load_from=1)
  half = _walk(6, lift_from=4, load_from=1)
  assert (half.foot, half.count.foot) == (1, 0), "the premise: the feet differ at the save"
  half.count.loaded = 2
  state = json.loads(json.dumps(half.kept_state()))
  back = od.StanceOdometry(NS(soles=(0, 1), m=NS(body_subtreemass={0: W / 9.81}, opt=NS(gravity=(0, 0, -9.81))),
                              root=0), NS(yaw=lambda: 0.0), exact=True)
  back.restore_kept(state)
  assert (back.count.foot, back.count.loaded) == (0, 2)
  assert np.array_equal(back.count.last, half.count.last) and np.array_equal(back.count.ahead, half.count.ahead)
  back.count.loaded = None
  _walk(12, lift_from=4, load_from=1, odo=back, start=6)
  assert (back.y, back.count.foot) == pytest.approx((whole.y, whole.count.foot), abs=1e-12)
  assert back.count.ahead == pytest.approx(whole.count.ahead, abs=1e-12)
  # ...a save without it: the count made afresh, whatever it held before
  state.pop("count")
  back.restore_kept(state)
  assert back.count.foot is None and back.count.last is None and back.count.loaded is None
  assert not np.any(back.count.ahead)


def test_a_stand_up_reads_the_steps_counts_foot_afresh_too():
  """Stood again its planted foot is read afresh (`HumanoidMission._stood_up`),
  the belief's and the step's count's alike, as the step rule alone read its
  one: the count held through a get-up would count its first tick off a sole
  that was planted before the fall."""
  import mujoco
  from pluggybot.body import body_for
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for("cameras")))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  mi = body_for(model, data, grid_bounds=(-5, -5, 5, 5), sensors="cameras", noise="side/0").mission
  mi.odo.foot = mi.odo.count.foot = 1
  mi._stood_up()
  assert mi.odo.foot is None and mi.odo.count.foot is None
