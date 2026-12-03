"""A hand hanging at rest that reads a push is drawn in (issue #798's option
(b); SimNotes, "A hanging hand drawn in"), each rule pinned as cheaply as it
fails for the right reason (docs/Testing.md):

  1. a hanging hand pushed past `PRESS_REST_N` for `PRESS_REST_S` is drawn
     in -- its shoulder commanded and read `DRAWN_BACK` back, and held there
     -- and one pushed under the line, or past it for less than the hold, is
     not (on a bare floor, a few seconds of sim);
  2. the reading: a way home's end is never read (the right arm read 108-121
     N as its withdraw came home in #757's clear), nor a push shorter than the
     hold, nor an arm out, nor an arm its drivers have not yet read at its
     rest since it came there (a fresh reach after a stand-up drives the arms
     home from where the get-up left them); a reading under the line begins
     the count again; once a run;
  3. its way is judged as the ways home are: kept `DRAWN_CLEAR_M` off the
     robot's own parts the arm meets, or begun nearer no nearer (a crouch
     turned away from its side refuses it, said once a run of pushes), and
     then off another robot its ONE look sees (#678) -- alone, or refused for
     its own body, no look at all; nor while the trunk topples;
  4. watched by its drivers: not read there `HELD_S` after its command
     arrived, left where they read it; and a hand moving meanwhile, though a
     step aside goes on;
  5. drawn in, `home` reads the drawn rest, a withdraw finds it home, and it
     is left as the arm next goes out -- whose way home ends at its rest;
  6. kept across a restart, and wired into every reach the body builds;
  7. each one a line of the log alone, never the status;
  8. (b') read only where the robot's model of itself does not put that arm
     on its own body (`PRESS_OWN_M`: on Ben's bar 8 of 12 draw-ins were a
     forearm on its own thigh), and, while the walking policy has the legs,
     only inside a `step` (`stepping`: a walk across a room brushes what it
     passes); and a joint `move` of an arm drawn in walks it back to its rest
     first (a procedure posing an arm joint by joint was left 0.2 rad back).
"""

import math
from types import SimpleNamespace as NS

import mujoco
import numpy as np

from pluggybot.body import KeepClear, StubBody, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc

from test_arms_keep_off import _scanning
from test_body import stub_life
from test_hands import _standing_reach as _bare_standing, _stepped
from test_humanoid import _fly, _standing
from test_humanoid_body import _floor

PITCH = hm.ARM.index("shoulder_pitch")
ROLL = hm.ARM.index("shoulder_roll")


def _standing_reach():
  """test_hands' bare reach at the stand, the standing policy holding its legs
  (`Reach.standing`, which the body says every step): a push at rest is read."""
  r = _bare_standing()
  r.standing = True
  return r


def _drawn_q(side: str) -> np.ndarray:
  q = np.array([hm.stand_qpos().get(f"{side}_{j}", 0.0) for j in hm.ARM])
  q[PITCH] += rc.DRAWN_BACK
  return q


def _read_home(r):
  """The bare reach's drivers reading each arm where it is commanded."""
  for s in hm.SIDES:
    r.sensed[r.self_model.arm[s]] = r.q_cmd[s]
  return r


def _told_to(r) -> list:
  """What the bare reach tells of each draw-in (`on_draw`), its clock at 0."""
  told = []
  r.on_draw, r.d = told.append, NS(time=0.0)
  return told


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
  reach.standing = True                     # as the body says every step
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


def test_a_push_is_read_only_once_the_arm_has_read_home_since_it_came_to_rest():
  """A fresh reach -- after a stand-up -- commands its arms at their rest
  from wherever the get-up left them, and the drive home reads as a hand's
  force: no push counts until the drivers have read the arm at its rest."""
  r = _loop(_standing_reach())
  r.rested = {s: False for s in hm.SIDES}
  off = r.rest["left"].copy()
  off[1] += 0.3
  stub = r._pose

  def pose(arms=None):
    stub(arms)
    r.sensed[r.self_model.arm["left"]] = off
  r._pose = pose
  r.arm_force["left"] = np.array([0.0, 40.0, 0.0])
  for _ in range(60):
    r._update(0.01)
  assert r.drawn["left"] is None and not r.rested["left"]
  r._pose = stub
  for _ in range(21):
    r._update(0.01)
  assert r.rested["left"] and np.array_equal(r.drawn["left"], _drawn_q("left"))


def test_no_push_is_read_while_the_trunk_topples():
  """A body going over before its fall watch takes the legs is no hand at
  rest: past `PRESS_TIP_RAD` off the posture its legs hold, either way, its
  arm's reading counts for nothing (`trunk_back`, `trunk_roll`)."""
  r = _standing_reach()
  for pitch, roll in ((0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)):
    g = np.array([math.sin(pitch), -math.cos(pitch) * math.sin(roll), -math.cos(pitch) * math.cos(roll)])
    r.stand.trunk.gravity = lambda g=g: g
    assert not any(_read(r, "left", 60.0, 40)), (pitch, roll)
  r.stand.trunk.gravity = lambda: np.array([0.0, 0.0, -1.0])
  assert _read(r, "left", 60.0, 20)[-1]


# ---- 3: its way judged ---------------------------------------------------------------------


def _crouched_away(side):
  """A bare reach in the crouch turned 45 deg away from `side`, where the
  hanging hand lies at its own thigh, its drivers reading it at its rest."""
  r = _read_home(_standing_reach())
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  rc.statue(r.self_model, (-0.16, 0.0, -0.785 if side == "left" else 0.785), q0, fast=True)
  return r


def test_the_way_in_is_clear_at_the_stand_and_refused_into_its_own_thigh():
  """At the stand the way back keeps every part of the arm 2 cm or more off
  the robot's own; in a crouch turned 45 deg away from its side the hanging
  hand lies at its own thigh, and the way back takes it deeper: refused,
  nothing moves, and said."""
  for side in hm.SIDES:
    r = _read_home(_standing_reach())
    assert r._draw_clear(side, r.q_cmd[side].copy(), _drawn_q(side)), side
    r = _crouched_away(side)
    assert not r._draw_clear(side, r.q_cmd[side].copy(), _drawn_q(side)), side
    told = _told_to(r)
    r._draw_in(side)
    assert r.drawn[side] is None and np.array_equal(r.q_to[side], np.zeros(len(hm.ARM))), side
    assert [t["did"] for t in told] == ["refused"], side


def test_a_refused_draw_in_is_said_once_a_run_of_pushes_and_judged_again_at_the_next():
  """Refused, nothing moves and it is said once: a push that lasts -- here
  with another robot's body (#678) 0.42 m behind the hanging hand, which
  refuses the way -- is not judged again, nor said, until it has let up and
  a new run reaches the hold."""
  r = _read_home(_standing_reach())
  r.keep_out = [(-0.42, 0.25)]
  told = _told_to(r)
  got = _read(r, "left", 30.0, 20)
  assert got[-1] and sum(got) == 1
  r._draw_in("left")
  assert not any(_read(r, "left", 30.0, 200)), "a lasting push judged again"
  assert not any(_read(r, "left", 5.0, 1))
  assert _read(r, "left", 30.0, 20)[-1]
  r._draw_in("left")
  assert [t["did"] for t in told] == ["refused", "refused"]


def test_the_way_in_is_judged_from_where_the_drivers_read_the_arm_too():
  """Pushed into its thigh's way, the arm's reading is where the way begins:
  a way clear from the command but not from the reading is not taken."""
  r = _read_home(_standing_reach())
  q1, from_cmd = _drawn_q("left"), r.q_cmd["left"].copy()
  judged = []
  real = r._own_clear
  r._own_clear = lambda side, q0, q: judged.append(np.asarray(q0).copy()) or real(side, q0, q)
  r.sensed[r.self_model.arm["left"]] = from_cmd + 0.01
  r._draw_in("left")
  assert len(judged) == 2 and np.allclose(judged[1], from_cmd + 0.01)
  assert np.array_equal(r.drawn["left"], q1)


def test_the_way_in_keeps_off_another_robot_by():
  """Another robot's body (#678) 0.42 m behind the hanging left hand's side:
  the arm begins 6.1 cm off it, and the way back would take it to 2.4 cm,
  under `OTHER_CLEAR_M`, so it is not taken; with that robot a metre away it
  is."""
  r = _read_home(_standing_reach())
  keep = [(-0.42, 0.25)]
  sm = rc.draw_model()
  sm.d.qpos[:] = r.self_model.d.qpos
  mujoco.mj_kinematics(sm.m, sm.d)
  assert rc.room(sm, "left", r.q_cmd["left"], [], keep) >= rc.OTHER_CLEAR_M   # the premise
  assert not r._draw_clear("left", r.q_cmd["left"].copy(), _drawn_q("left"), keep)
  assert r._draw_clear("left", r.q_cmd["left"].copy(), _drawn_q("left"), [(-1.0, 0.25)])


def test_a_draw_in_keeps_off_another_robot_its_look_sees_and_alone_looks_at_nothing():
  """The body's reach is handed ONE look as a draw-in is judged (#678's
  `look_round`, `keep_out`): alone it scans nothing -- drawing nothing on the
  LIDAR's noise, so a robot alone flies as it did -- and with another robot
  seen behind the hanging hand, the draw-in is refused; a stand-up's fresh
  reach is handed the same."""
  body = body_for(*_floor())
  m = body.mission
  q = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  m.reach.self_model.pose(q, np.array([0.0, 0.0, -1.0]))
  _scanning(m, ("r2_",))
  assert m.reach.others_look() == [] and m.scans == 0, "it looked with nobody about"
  # ...where `others` places it: 0.42 m behind the left hand's side
  x, y, yaw = m.pose
  bx, by = x - 0.42 * math.cos(yaw) - 0.25 * math.sin(yaw), y - 0.42 * math.sin(yaw) + 0.25 * math.cos(yaw)
  body.others = [lambda: KeepClear(bx, by, root="r2_")]
  body.data.time += m.model.opt.timestep
  seen = m.reach.others_look()
  assert m.scans == 1 and len(seen) == 1 and np.allclose(seen[0], (-0.42, 0.25), atol=0.05)
  r = m.reach
  r.sensed[r.self_model.arm["left"]] = r.q_cmd["left"]
  told = []
  r.on_draw = told.append
  body.data.time += m.model.opt.timestep
  r._draw_in("left")
  assert r.drawn["left"] is None and [t["did"] for t in told] == ["refused"] and m.scans == 2
  # ...and a way its own body refuses takes no look: none drawn on its LIDAR
  rc.statue(r.self_model, (-0.16, 0.0, -0.785), q, fast=True)
  body.data.time += m.model.opt.timestep
  r._draw_in("left")
  assert [t["did"] for t in told] == ["refused", "refused"] and m.scans == 2
  m._stood_up()
  assert m.reach.others_look is not None and m.reach.on_draw is not None


# ---- 4-5: watched, read home, a hand moving, left as it goes out -----------------------------


def _loop(r):
  """`_stepped`'s loop, its drivers reading each arm exactly where it is
  commanded, and its arm's reading what the test sets (`arm_force`)."""
  r = _stepped(r)
  # ...its arms commanded at their rest, as a real reach's are
  r.q_to = {s: r.q_cmd[s].copy() for s in hm.SIDES}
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
  told = _told_to(r)
  r.arm_force["left"] = np.array([0.0, -30.0, 0.0])
  for _ in range(19):
    r._update(0.01)
  assert r.drawn["left"] is None and not told
  r._update(0.01)
  assert np.array_equal(r.drawn["left"], _drawn_q("left"))
  assert [(t["side"], t["did"], t["n"]) for t in told] == [("left", "drawn", 30.0)]
  # ...a hand moving until its drivers read it in: no way home over, no walk
  assert r.drawing("left") and not r.home_over("left")
  r.arm_force["left"] = np.zeros(3)
  for _ in range(40):
    r._update(0.01)
  assert np.allclose(r.q_cmd["left"], _drawn_q("left")) and not r.drawing("left")
  assert r.home_over("left") and r.home("left") and r.phase["left"] == "rest"
  # ...a withdraw finds it home, drawn in still
  r.retreat("left")
  assert r.phase["left"] == "rest" and r.drawn["left"] is not None
  # ...a joint moved by hand takes it out: drawn in no longer, and its way
  # home after ends at its rest
  r.set_joints("left", r.q_cmd["left"].copy())
  r._update(0.01)
  assert r.drawn["left"] is None and not r.rested["left"]
  r.retreat("left")
  assert np.allclose(([r.q_to["left"]] + r.homes["left"])[-1], r.rest["left"])


def test_an_arm_on_its_way_in_is_a_hand_out_to_the_body():
  """While a draw-in is under way, the body does not rest, nor hold its
  heading, nor hand its legs to the walker (`way._hand_out`, `home_over`) --
  but a step aside goes on (`_aside_ready`)."""
  body = body_for(*_floor())
  m = body.mission
  assert not m._hand_out() and not m._hand_out(still=True)
  m.reach._draw_wait["left"] = 0.0
  assert m._hand_out() and m._hand_out(still=True) and not m.reach.home_over("left")
  # ...though a step aside under way goes on: an aside takes no arm home
  assert m._aside_ready(body.STILL) is None
  m.reach._draw_wait["left"] = -1.0
  assert not m._hand_out()


def test_a_draw_in_held_back_is_left_where_its_drivers_read_it():
  r = _standing_reach()
  told = _told_to(r)
  r.drawn["left"], r._draw_wait["left"] = _drawn_q("left"), 0.0
  r.q_cmd["left"] = r.q_to["left"] = _drawn_q("left")
  held = r.rest["left"].copy()
  held[PITCH] += 0.07
  r.sensed[r.self_model.arm["left"]] = held
  for _ in range(49):
    r._drawn_there("left", 0.01)
  assert np.array_equal(r.drawn["left"], _drawn_q("left")) and not told
  r._drawn_there("left", 0.01)
  assert np.array_equal(r.drawn["left"], held) and np.array_equal(r.q_cmd["left"], held)
  assert r._draw_wait["left"] == -1.0 and r.home("left") and [t["did"] for t in told] == ["held"]


# ---- 6-7: kept, and told -----------------------------------------------------------------------


def test_an_arm_drawn_in_is_kept_across_a_restart():
  from pluggybot.humanoid.policy import StandDriver
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  r = rc.Reach(model, data, StandDriver(model, data))
  r.drawn["left"], r._rest_push["left"], r._draw_wait["left"] = _drawn_q("left"), 0.13, 0.2
  r.rested["left"] = True
  again = rc.Reach(model, data, StandDriver(model, data))
  again.restore_kept(r.kept_state())
  assert np.array_equal(again.drawn["left"], _drawn_q("left")) and again.drawn["right"] is None
  assert again._rest_push["left"] == 0.13 and again._draw_wait["left"] == 0.2
  assert again.rested == {"left": True, "right": False}


def test_each_draw_in_is_a_line_of_the_log_alone():
  """Every record its body keeps (`Body.draw_ins`) is ONE line of the log --
  what the observatory's export keeps of the sim's log -- and never the
  status, the line the wire and the site show, nor the robot's History."""
  body = StubBody()
  body.draw_ins = []
  life = stub_life(body=body)
  assert life._draw_in_step in body.step_hooks, "said on the seam, every step"
  status = life.status
  body.draw_ins.append({"t": 205.57, "side": "left", "did": "drawn", "n": 26.8})
  body.draw_ins.append({"t": 212.0, "side": "left", "did": "refused", "n": 31.0})
  life._draw_in_step()
  life._draw_in_step()
  lines = [ln for ln in life.log if "ARM:" in ln]
  assert lines == ["t= 205.6s  ARM: left hand at rest read a push of 26.8 N -- drawn in",
                   "t= 212.0s  ARM: left hand at rest read a push of 31.0 N -- "
                   "not drawn in: that way meets its own body or another robot"]
  assert life.status == status


# ---- 8: (b') -- its own body, the walk, and the joint move after --------------------------


def test_a_push_on_its_own_body_by_its_model_of_itself_is_never_read():
  """Ben's bar's cube checks read a right forearm on its own thigh, standing
  (contact runs of 55-163 N), and drew in eight hands nothing of the world
  held: where the model of itself, both arms posed as their drivers read
  them, puts the arm within `PRESS_OWN_M` of the robot's own parts, the push
  is its own body's -- at the stand, 3.3 cm off its torso, it is read."""
  for side in hm.SIDES:
    r = _crouched_away(side)                 # its gripper 2.5 mm off its own thigh
    r.standing = True
    judged = []
    real = r._on_itself
    r._on_itself = lambda s, real=real: judged.append(s) or real(s)
    assert not any(_read(r, side, 40.0, 40)), side
    # ...judged as each run reaches the hold, never every command of it (a
    # crouch's forearm rests on its thigh for seconds): on it, the run begins again
    assert judged == [side, side], judged
    r = _read_home(_standing_reach())
    assert _read(r, side, 40.0, 20)[-1], side
    # ...posed as its drivers read it, never as commanded
    r = _read_home(_standing_reach())
    on = r.rest[side].copy()
    on[ROLL] += -0.5 if side == "left" else 0.5          # the arm swung in across the trunk
    r.sensed[r.self_model.arm[side]] = on
    assert r._on_itself(side), side
    r.sensed[r.self_model.arm[side]] = r.q_cmd[side]
    assert not r._on_itself(side), side


def test_while_the_walking_policy_has_the_legs_a_push_is_read_only_in_a_step():
  """Walked across a room a hanging hand brushes what it passes (Ben's bar's
  tours: dining table 3, and 2 of 3 lays lost after the draw-in); in a step at
  the work it is #798's drag (C2's three falls, each inside `step`)."""
  r = _read_home(_standing_reach())
  r.standing = False
  assert not any(_read(r, "left", 40.0, 40))
  r.stepping = True
  assert _read(r, "left", 40.0, 20)[-1]
  r.stepping, r.standing = False, True
  assert not any(_read(r, "left", 0.0, 1)) and _read(r, "left", 40.0, 20)[-1]


def test_a_procedures_step_asks_the_bodys_step_as_a_verbs():
  """The `step` verb asks the body's step as a procedure's
  (`Body.verb_step_routine`): the one walk a hanging hand's push is read in --
  the loop's own steps never are."""
  from test_hands import _bare, _fly as _fly_procedure
  body = StubBody(*_bare())
  stepped, asked = body.verb_step_routine, []

  def step(*a, **kw):
    asked.append(a)
    return (yield from stepped(*a, **kw))
  body.verb_step_routine = step
  ran = _fly_procedure('def a():\n    step(0.2)\n', body)
  assert ran["ok"] and asked == [(0.2, 0.0, 0.0)] and body.stepped == [(0.2, 0.0, 0.0)]


def test_a_step_says_it_holds_the_legs_and_the_reach_hears_it_every_step():
  """A procedure's step (`HumanoidBody.verb_step_routine`) holds
  `HumanoidMission.stepping` for its whole walk, the mission tells the reach
  every physics step, and the flag is down once the step ends -- closed
  early too (a stand-up, a stop); the loop's own step holds none."""
  body = body_for(*_floor())
  m = body.mission
  seen = []
  body.step_hooks.append(lambda: seen.append((m.legs, m.stepping, m.reach.stepping)))
  assert not m.stepping
  # the loop's own step (a charge's to its seat, the lost search's) holds none
  got = body.run(body.step_routine(-0.1))
  assert [x for x in seen if x[0] == "walk"] and not any(x[1] or x[2] for x in seen)
  seen.clear()
  got = body.run(body.verb_step_routine(0.1))
  assert got["why"] == "stepped", got
  walking = [x for x in seen if x[0] == "walk"]
  assert walking and all(x[1] and x[2] for x in walking)
  assert not m.stepping
  body.run(body.hold_routine(0.05))
  assert not m.reach.stepping
  routine = body.verb_step_routine(0.1)
  next(routine)
  assert m.stepping
  routine.close()
  assert not m.stepping


def _drawn_body():
  """A body standing on the bare floor whose left arm is drawn in, its
  drivers reading it there."""
  body = body_for(*_floor())
  r = body.mission.reach
  r.drawn["left"] = _drawn_q("left")
  r.q_to["left"] = _drawn_q("left")
  body.run(body.hold_routine(1.0))
  assert np.allclose(r.q_cmd["left"], _drawn_q("left")) and r.home("left")
  return body, r


def test_a_joint_move_of_an_arm_drawn_in_walks_it_back_to_its_rest_first():
  """A procedure posing its arm joint by joint after a draw-in began 0.2 rad
  back without knowing it (5995's pre-pose after its draw-in no longer
  caught, and its run fell later, elsewhere): the drawn arm walks back to its
  rest first, at the move's own speed, then the joint asked moves."""
  body, r = _drawn_body()
  body.run(body.ramp_routine(body.actuator("left_shoulder_roll"), 0.9, 1.0))
  want = r.rest["left"].copy()
  want[ROLL] = 0.9
  assert np.abs(r.q_cmd["left"] - want).max() < 1e-9, r.q_cmd["left"] - want
  assert r.drawn["left"] is None


def test_a_pitch_move_of_an_arm_drawn_in_goes_where_it_is_asked():
  body, r = _drawn_body()
  body.run(body.ramp_routine(body.actuator("left_shoulder_pitch"), -0.4, 1.0))
  want = r.rest["left"].copy()
  want[PITCH] = -0.4
  assert np.abs(r.q_cmd["left"] - want).max() < 1e-9


def test_a_joint_move_of_an_arm_not_drawn_in_is_as_it_was():
  body = body_for(*_floor())
  r = body.mission.reach
  body.run(body.hold_routine(0.5))
  before = r.q_cmd["left"].copy()
  body.run(body.ramp_routine(body.actuator("left_shoulder_roll"), 0.9, 1.0))
  others = [j for j in range(len(hm.ARM)) if j != ROLL]
  assert np.array_equal(r.q_cmd["left"][others], before[others])
  assert abs(r.q_cmd["left"][ROLL] - 0.9) < 1e-9



def test_a_drawn_arms_walk_back_is_judged_as_its_draw_in_was():
  """The walk back to its rest is the arm's way toward where the push came
  from: judged as the draw-in's way was (`Reach.way_clear`: its own parts,
  then another robot one look sees), from the drawn command to the rest but
  the joint asked; refused, the joint moves from where it was drawn in."""
  body, r = _drawn_body()
  asked = []
  r.way_clear = lambda side, q1: asked.append((side, np.array(q1))) or False
  body.run(body.ramp_routine(body.actuator("left_shoulder_roll"), 0.9, 1.0))
  want = _drawn_q("left")
  want[ROLL] = 0.9
  assert np.abs(r.q_cmd["left"] - want).max() < 1e-9, r.q_cmd["left"] - want
  back = r.rest["left"].copy()
  back[ROLL] = _drawn_q("left")[ROLL]
  assert len(asked) == 1 and asked[0][0] == "left" and np.array_equal(asked[0][1], back)


def test_whether_a_step_holds_the_legs_is_kept_across_a_restart():
  from pluggybot.humanoid.policy import StandDriver
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  r = rc.Reach(model, data, StandDriver(model, data))
  r.stepping = True
  again = rc.Reach(model, data, StandDriver(model, data))
  again.restore_kept(r.kept_state())
  assert again.stepping is True
