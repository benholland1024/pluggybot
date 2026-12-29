"""A way home judged with the waist turning home (#837; docs/SimNotes.md, "A way
home judged with the waist turning home"; `humanoid.reach.Reach._picked_turning`),
on joints a flight recorded: the judge called, nothing flown.

  1. the waist turned and going home beside the arm: each way is read as the
     body will be, and the side way is taken where held still the two tied;
  2. with the waist home, another hand still out, or an arm going to its carry
     pose, the way is the one judged on the waist as it stands;
  3. the waist is read where its own command will be, tick for tick;
  4. what it changed is marked for a flight's row, and decides nothing."""

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.evaluation import hands_check as hc
from pluggybot.humanoid import reach as rc

from test_hands_check import _stub_set_out
from test_humanoid_body import _floor

#: Clearing the table, the second plate just let go in the tray (kitchen 6 at
#: 482.1 s, `model.JOINT_NAMES`' order): the waist 60 deg to the right, the left
#: hand out over the tray. Straight home from here the jaw dragged the plate.
JOINTS = (-0.2654, -0.0153, -0.0291, 0.4911, -0.2306, 0.0066,
          -0.2369, -0.0041, -0.0258, 0.4899, -0.2585, 0.0015, -1.0472,
          -0.2819, 0.4230, 1.0440, 1.8143, -1.5471, -1.6567,
          0.0, -0.1, 0.0, 0.3, 0.0, 0.0)
GRAVITY = np.array([0.00509, 0.00109, -0.99999])


@pytest.fixture
def body():
  b = body_for(*_floor())
  r = b.mission.reach
  r.self_model.pose(np.array(JOINTS), GRAVITY)
  r.q_cmd["left"] = r.self_model.q[r.self_model.arm["left"]].copy()
  r.waist_cmd = np.array([JOINTS[12]])
  r.phase["left"] = "retreat"
  yield b
  b.close()


def _held_still(r, q1):
  """`_picked`'s way: judged on the waist as it stands."""
  sm = r._planner_model()
  r._pose_planner(sm, None)
  return r._picked(sm, "left", r.q_cmd["left"].copy(), q1, False)


def _same(a, b):
  return [w.tolist() for w in a] == [w.tolist() for w in b]


def test_an_arm_goes_home_by_its_side_where_the_turning_waist_makes_room(body):
  r = body.mission.reach
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"]
  aside = rc._aside("left", q0, rest, False)
  way, dips = _held_still(r, rest)
  assert _same(way, [rest]) and abs(dips([rest]) - dips(aside)) < 0.005, "held still, the two ways tie"
  assert _same(r.way_home("left"), aside)
  said = r.homes_turned["ways"][0]
  assert said["turning"][1] < rc.HOME_DIP_M < 0.3 < said["turning"][0]
  # ...and the planner's model is left as the robot stands
  assert said["still"] == [round(dips([rest]), 3), round(dips(aside), 3)]


@pytest.mark.parametrize("why", ["waist home", "other hand out", "to its carry pose"])
def test_else_the_way_is_judged_on_the_waist_as_it_stands(body, why):
  r = body.mission.reach
  q1 = r.rest["left"]
  if why == "waist home":
    q = np.array(JOINTS)
    q[12] = 0.0
    r.self_model.pose(q, GRAVITY)
    r.waist_cmd[:] = 0.0
  elif why == "other hand out":
    r.phase["right"] = "move"       # ...the stand, its waist too, waits for it
  else:
    r.carry_q["left"] = q1 = r.carry_pose("left")
  way = _held_still(r, q1)[0]
  assert _same(r.way_home("left"), way)
  assert r.homes_turned["read"] == 0 and body.homes_turned == {}


@pytest.mark.parametrize("phase", ["rest", "held", "home"])
def test_another_hand_at_ease_or_going_home_holds_no_waist(body, phase):
  r = body.mission.reach
  r.phase["right"] = phase
  assert len(r.way_home("left")) > 1


def test_the_waist_is_read_where_its_own_command_will_be(body, monkeypatch):
  r = body.mission.reach
  r.waist_speed = np.array([0.1])          # ...caught still turning
  joint = r.self_model.qadr[r.self_model.waist][0]
  read, real = [], rc.front

  def front(sm, side, rest):
    read.append(float(sm.d.qpos[joint]))
    return real(sm, side, rest)
  sm = r._planner_model()
  r._pose_planner(sm, None)
  dips = r._dips_turning(sm, "left", r.q_cmd["left"].copy())
  monkeypatch.setattr(rc, "front", front)
  dips([r.rest["left"]])
  tick = r.every * r.m.opt.timestep
  r.posture = np.zeros(3)
  ramp = [float(r.waist_cmd[0])]
  while r.waist_cmd.any():
    r._turn_waist(tick, np.zeros(1))
    ramp.append(float(r.waist_cmd[0]))
  per = round(rc.SWING_DT / tick)
  n = (len(ramp) - 1) // per
  assert n > 10 and read[:n + 1] == pytest.approx(ramp[::per][:n + 1], abs=1e-9)
  assert read[-1] == 0.0


def test_what_it_changed_is_marked_and_outlives_a_get_up_and_a_stand_up(body):
  r = body.mission.reach
  r.way_home("left")
  want = {"read": 1, "changed": 1, "ways": [
    {"t": 0.0, "side": "left", "was": "straight", "still": pytest.approx([0.387, 0.388], abs=0.003),
     "turning": pytest.approx([0.39, 0.0], abs=0.02), "took": "side"}]}
  assert body.homes_turned == want
  # ...read alike on a waist nearly home: counted, not told
  r.waist_cmd = np.array([-0.001])
  q = np.array(JOINTS)
  q[12] = -0.001
  r.self_model.pose(q, GRAVITY)
  r.way_home("left")
  want["read"] = 2
  assert body.homes_turned == want
  for afresh in (body.mission._stood_up, lambda: body.start_at(0.0, 0.0, 0.0)):
    afresh()
    assert body.homes_turned == want


def test_a_way_another_robot_leaves_none_of_is_marked_too(body):
  r = body.mission.reach
  r.keep_out = [(0.3, 0.3)]
  assert r.way_home("left", refuse=True) is None
  assert r.homes_turned["changed"] == 1 and r.homes_turned["ways"][0]["took"] == "none"


def test_a_checks_row_carries_the_mark_and_only_where_there_is_one(monkeypatch):
  """A row with no way home read so is the row it was, key for key."""
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  for kept in ({"read": 1, "changed": 0, "ways": []}, {}):
    def skill(job, out, k):
      def routine(body):
        monkeypatch.setattr(type(body), "homes_turned", kept)
        yield body.STILL
      return routine
    monkeypatch.setattr(hc, "skill", skill)
    row = hc.fly("place", 0)
    assert row.get("homesTurned") == (kept or None) and ("homesTurned" in row) == bool(kept)
