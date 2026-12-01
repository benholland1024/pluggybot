"""A hand hanging at rest that reads a push is drawn in (issue #798's option
(b); SimNotes, "A hanging hand drawn in"), each rule pinned as cheaply as it
fails for the right reason (docs/Testing.md):

  1. a hanging hand pushed past `PRESS_REST_N` for `PRESS_REST_S` is drawn
     in -- its shoulder commanded and read `DRAWN_BACK` back, and held there
     -- and one pushed under the line, or past it for less than the hold, is
     not (on a bare floor, a few seconds of sim);
  2. the reading: a way home's end is never read (the right arm read 108-121
     N as its withdraw came home in #757's clear), nor a push shorter than the
     hold, nor an arm out; a reading under the line begins the count again;
     once a run;
  3. its way is judged as the ways home are: kept `DRAWN_CLEAR_M` off the
     robot's own parts the arm meets, or begun nearer no nearer (a crouch
     turned away from its side refuses it), and off another robot's body;
  4. watched as a way home is: not read there `HELD_S` after its command
     arrived, left where its drivers read it;
  5. drawn in, `home` reads the drawn rest, a withdraw finds it home, and it
     is left as the arm next goes out -- whose way home ends at its rest;
  6. kept across a restart.
"""

import mujoco
import numpy as np

from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_hands import _standing_reach, _stepped
from test_humanoid import _fly, _standing

PITCH = hm.ARM.index("shoulder_pitch")


def _drawn_q(side: str) -> np.ndarray:
  q = np.array([hm.stand_qpos().get(f"{side}_{j}", 0.0) for j in hm.ARM])
  q[PITCH] += rc.DRAWN_BACK
  return q


# ---- 1: on a bare floor ------------------------------------------------------------------


def _push(model, data, stand, reach, side, newtons, seconds):
  """The world pushes `side`'s hanging hand back along the floor at its grip,
  `newtons` for `seconds`, the robot standing on its policy and its reach."""
  hand = model.body(f"{side}_hand").id
  site = model.site(f"{side}_grip").id
  for _ in range(int(round(seconds / model.opt.timestep))):
    mujoco.mj_applyFT(model, data, np.array([-newtons, 0.0, 0.0]), np.zeros(3),
                      data.site_xpos[site], hand, data.qfrc_applied)
    stand.step()
    reach.step()
    mujoco.mj_step(model, data)
    data.qfrc_applied[:] = 0.0


def test_a_hanging_hand_pushed_past_the_line_for_the_hold_is_drawn_in():
  """Pushed at 15 N for 0.6 s (under the line), then at 30 N for 0.1 s
  (under the hold): its shoulder stays at its rest. At 30 N for 0.4 s: its
  shoulder is commanded `DRAWN_BACK` back, its driver reads it there, and it
  stays there once the push is gone -- the hand drawn in, held."""
  model, data, stand, reach = _standing()
  _fly(model, data, stand, reach, 1.0)
  rest = reach.q_cmd["left"][PITCH]
  for newtons, seconds in ((15.0, 0.6), (30.0, 0.1)):
    _push(model, data, stand, reach, "left", newtons, seconds)
    _fly(model, data, stand, reach, 0.5)
    assert reach.q_cmd["left"][PITCH] == rest, (newtons, seconds)
  _push(model, data, stand, reach, "left", 30.0, 0.4)
  _fly(model, data, stand, reach, 1.5)
  pitch = reach.self_model.arm["left"][PITCH]
  assert abs(reach.q_cmd["left"][PITCH] - (rest + rc.DRAWN_BACK)) < 1e-9
  assert abs(reach.sensed[pitch] - (rest + rc.DRAWN_BACK)) <= rc.HOME_RAD
  # ...and the other hand, never pushed, as it was
  assert np.array_equal(reach.q_cmd["right"], reach.rest["right"])


# ---- 2: the reading ------------------------------------------------------------------------


def _read(r, side, newtons, commands, homing=False, phase="rest"):
  """`_pushed_at_rest` read `commands` times, its arm reading `newtons`."""
  r.phase[side], r.homing[side] = phase, homing
  r.arm_force[side] = np.array([0.0, newtons, 0.0])
  return [r._pushed_at_rest(side, 0.01) for _ in range(commands)]


def test_the_reading_fires_once_a_run_on_a_push_held_past_the_line():
  r = _standing_reach()
  got = _read(r, "left", 21.0, 25)
  assert got.index(True) == 19 and sum(got) == 1           # 0.2 s of commands, once
  assert not any(_read(r, "left", 19.0, 1)) and not any(_read(r, "left", 21.0, 19))


def test_a_way_homes_end_and_a_short_phantom_are_never_read():
  """The right arm read up to 108-121 N for 0.3-0.5 s as its own withdraw
  came home onto the table (#757's clear: its way home's end, `homing`),
  phantoms of 34-78 N for 0.02-0.04 s touching nothing (C4's traces), and a
  hanging arm up to 22 N in single commands: none draws an arm in."""
  r = _standing_reach()
  assert not any(_read(r, "right", 121.0, 50, homing=True))
  assert not any(_read(r, "right", 78.0, 4)) and not any(_read(r, "right", 0.0, 1))
  assert not any(_read(r, "left", 22.0, 1) + _read(r, "left", 5.0, 1) + _read(r, "left", 22.0, 19))
  # ...nor an arm out, at its work or on its way
  for phase in ("move", "hold", "joints", "home", "carried", "held"):
    assert not any(_read(r, "left", 60.0, 40, phase=phase)), phase


# ---- 3: its way judged ---------------------------------------------------------------------


def test_the_way_in_is_clear_at_the_stand_and_refused_into_its_own_thigh():
  """At the stand the way back keeps every part of the arm 2 cm or more off
  the robot's own; in a crouch turned 45 deg away from its side the hanging
  hand lies at its own thigh, and the way back takes it deeper: refused,
  nothing moves."""
  for side, turn in (("left", -0.785), ("right", 0.785)):
    r = _standing_reach()
    assert r._draw_clear(side, r.q_cmd[side].copy(), _drawn_q(side)), side
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    rc.statue(r.self_model, (-0.16, 0.0, turn), q0, fast=True)
    assert not r._draw_clear(side, r.q_cmd[side].copy(), _drawn_q(side)), side
    r._draw_in(side)
    assert r.drawn[side] is None and np.array_equal(r.q_to[side], np.zeros(len(hm.ARM))), side


def test_the_way_in_keeps_off_another_robot_by():
  """Another robot's body (#678) 0.42 m behind the hanging left hand's side:
  the arm begins 6.1 cm off it, and the way back would take it to 2.4 cm,
  under `OTHER_CLEAR_M`, so it is not taken; with that robot a metre away it
  is."""
  r = _standing_reach()
  r.keep_out = [(-0.42, 0.25)]
  sm = rc.draw_model()
  sm.d.qpos[:] = r.self_model.d.qpos
  mujoco.mj_kinematics(sm.m, sm.d)
  assert rc.room(sm, "left", r.q_cmd["left"], [], r.keep_out) >= rc.OTHER_CLEAR_M   # the premise
  assert not r._draw_clear("left", r.q_cmd["left"].copy(), _drawn_q("left"))
  r.keep_out = [(-1.0, 0.25)]
  assert r._draw_clear("left", r.q_cmd["left"].copy(), _drawn_q("left"))


# ---- 4-5: watched, read home, left as it goes out ------------------------------------------


def _loop(r):
  """`_stepped`'s loop, its drivers reading each arm exactly where it is
  commanded, and its arm's reading what the test sets (`arm_force`)."""
  r = _stepped(r)
  stub = r._pose

  def pose(arms=None):
    stub(arms)
    for s in hm.SIDES:
      r.sensed[r.self_model.arm[s]] = r.q_cmd[s]
  r._pose = pose
  r._feel = lambda: None
  return r


def test_the_loop_draws_a_pushed_hand_in_and_leaves_it_drawn_once_it_goes_out():
  r = _loop(_standing_reach())
  r.arm_force["left"] = np.array([0.0, -30.0, 0.0])
  for _ in range(19):
    r._update(0.01)
  assert r.drawn["left"] is None
  r._update(0.01)
  assert np.array_equal(r.drawn["left"], _drawn_q("left"))
  r.arm_force["left"] = np.zeros(3)
  for _ in range(40):
    r._update(0.01)
  assert np.allclose(r.q_cmd["left"], _drawn_q("left")) and r._draw_wait["left"] == -1.0
  assert r.home("left") and r.phase["left"] == "rest"
  # ...a withdraw finds it home, drawn in still
  r.retreat("left")
  assert r.phase["left"] == "rest" and r.drawn["left"] is not None
  # ...a joint moved by hand takes it out: drawn in no longer, and its way
  # home after ends at its rest
  r.set_joints("left", r.q_cmd["left"].copy())
  r._update(0.01)
  assert r.drawn["left"] is None
  r.retreat("left")
  assert np.allclose(([r.q_to["left"]] + r.homes["left"])[-1], r.rest["left"])


def test_a_draw_in_held_back_is_left_where_its_drivers_read_it():
  r = _standing_reach()
  r.drawn["left"], r._draw_wait["left"] = _drawn_q("left"), 0.0
  r.q_cmd["left"] = r.q_to["left"] = _drawn_q("left")
  held = r.rest["left"].copy()
  held[PITCH] += 0.07
  r.sensed[r.self_model.arm["left"]] = held
  for _ in range(49):
    r._drawn_there("left", 0.01)
  assert np.array_equal(r.drawn["left"], _drawn_q("left"))
  r._drawn_there("left", 0.01)
  assert np.array_equal(r.drawn["left"], held) and np.array_equal(r.q_cmd["left"], held)
  assert r._draw_wait["left"] == -1.0 and r.home("left")


# ---- 6: kept ---------------------------------------------------------------------------------


def test_an_arm_drawn_in_is_kept_across_a_restart():
  from pluggybot.humanoid.policy import StandDriver
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  r = rc.Reach(model, data, StandDriver(model, data))
  r.drawn["left"], r._rest_push["left"], r._draw_wait["left"] = _drawn_q("left"), 0.13, 0.2
  again = rc.Reach(model, data, StandDriver(model, data))
  again.restore_kept(r.kept_state())
  assert np.array_equal(again.drawn["left"], _drawn_q("left")) and again.drawn["right"] is None
  assert again._rest_push["left"] == 0.13 and again._draw_wait["left"] == 0.2
