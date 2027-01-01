"""A way home judged on the posture going home beside it (#837; docs/SimNotes.md, "A
way home judged on the posture going home beside it";
`humanoid.reach.Reach._turning_home`), on joints two flights recorded: the judge
called, nothing flown.

  1. the body off the stand and going home beside the arm -- its waist turned, its
     trunk bowed or crouched: each way is read as the body will be, and taken so
     where held still it read the other way, by either arm, the stand asked already
     or not;
  2. with nothing of it off the stand (its trim alone is nothing), another hand
     still out, or an arm going to its carry pose, the way is the one judged on
     the body as it stands, to the bit;
  3. the height, the bow and the waist are read where their own commands will be,
     and the body between two statues where a statue at each look would be;
  4. straight may dip 7 cm where the trunk comes up beside it from a posture a plan
     takes, else 1 cm -- but a hand that a touch stopped, or an arm held on its way
     home, is not sent straight by it, where the body held still would have sent it
     out to its side;
  5. with another robot by, the pick is taken only where it keeps off that robot
     all the way home, else the way the body held still gave, and its words: never
     a refusal or a wait that was not there before;
  6. what it changed is marked for a flight's row as the arm goes, and decides
     nothing;
  7. a hand that let go of what it pulled (tests/test_let_go.py) goes straight
     where the body going home beside it leaves that clear, else elbow first.

Not pinned: `not out` in `_judged`. A way out never ends at the rest, so
`_posture_goes_too` says no to it with or without."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.challenge import solutions
from pluggybot.evaluation import hands_check as hc
from pluggybot.humanoid import model as hm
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


def _mirrored(q):
  """The body's joints seen in a mirror: each side's are the other's, and those
  that turn it out or round (`hm.MIRRORED`) and the waist go the other way."""
  at, other = dict(zip(hm.JOINT_NAMES, q)), {1: "right", -1: "left"}
  return [-at[n] if n in hm.WAIST else
          at[f"{other[hm.side(n)]}_{hm.kind(n)}"] * (-1 if hm.kind(n) in hm.MIRRORED else 1)
          for n in hm.JOINT_NAMES]


#: Bodies as flights recorded them, each about to send its left arm home: its
#: joints, gravity as its trunk reads it, its plan's height and pitch, what its
#: legs were shown, and the trim on that.
RECORDED = {
  "tray": (JOINTS, GRAVITY, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
  # placing on the store's back shelf from a cart at its left (shelf.store.50209 at
  # 528.6 s): crouched, bowed, the waist 60 deg to the right. By its side from here
  # the jaw went under the cart's top as the trunk came up, and the robot fell
  "store": ((-2.0907, -0.0664, -0.0211, 1.6292, -0.4883, 0.0184,
             -2.0569, 0.0480, -0.0215, 1.6491, -0.5405, -0.0242, -1.0492,
             -2.6712, 0.0901, 1.3465, 2.0531, -1.55, -0.7007, 0.0, -0.1, 0.0, 0.3, 0.0, 0.0),
            (0.81227, 0.01225, -0.58316), (-0.25, 0.95), (-0.25, 1.0237), (-0.0209, 0.0738)),
  # crouched and bowed, its waist home (far.station.50208 at 495.5 s)
  "far": ((-1.8864, -0.0321, -0.0283, 1.6368, -0.5412, 0.0066,
           -1.8787, 0.0630, 0.0225, 1.6227, -0.5370, 0.0089, 0.0,
           -0.3746, 0.0679, -0.0026, 1.8644, 0.1451, 1.5350, 0.0, -0.1, 0.0, 0.3, 0.0, 0.0),
          (0.71188, 0.01768, -0.70208), (-0.22, 0.8), (-0.2285, 0.8401), (-0.0085, 0.0401)),
  # as bowed, the arm over the top (shelf.station.50200 at 579.7 s)
  "over": ((-1.8177, 0.0099, -0.0104, 1.6622, -0.6429, -0.0239,
            -1.9009, 0.0986, 0.0366, 1.6164, -0.5123, -0.0186, 0.2618,
            -1.5532, 2.7667, -0.1730, 2.0500, 0.1394, -1.7665, 0.0, -0.1, 0.0, 0.3, 0.0, 0.0),
           (0.71692, -0.00901, -0.69710), (-0.22, 0.8), (-0.2237, 0.8168), (-0.0037, 0.0168)),
  # crouched at a door, the jaw on its top edge (the camera robot's check.door.65, 7.4 s)
  "door": ((-0.6441, 0.0050, 0.0667, 1.4320, -0.7181, -0.0345,
            -0.6740, -0.0031, 0.0675, 1.4443, -0.8033, -0.0234, -0.0004,
            1.1338, 2.9869, -0.0676, 2.0394, -1.55, 0.0803, 0.0, -0.1, 0.0, 0.3, 0.0, 0.0),
           (0.03856, -0.07880, -0.99614), (-0.16, 0.0), (-0.1680, -0.0249), (-0.0081, -0.0252)),
}


def _put(r, name, side="left"):
  """The body as recorded, its left hand out -- or, `side` the right, mirrored."""
  q, down, plan, shown, trim = RECORDED[name]
  if side == "right":
    q, down = _mirrored(q), np.array(down) * (1, -1, 1)
  r.self_model.pose(np.array(q), np.array(down))
  r.waist_cmd, r.posture, r.trim = np.array([q[12]]), np.array([*plan, q[12]]), np.array(trim)
  r.stand.posture = np.array(shown)
  r.stand.ask(*(r.posture[:2] + r.trim))
  for s in hm.SIDES:
    r.q_cmd[s] = r.self_model.q[r.self_model.arm[s]].copy()
    r.phase[s] = "retreat" if s == side else "rest"


def _stood(r, height=0.0, pitch=0.0):
  """The body's posture `height` and `pitch` off the stand, as its legs are shown it."""
  r.posture[:2] = height, pitch
  r.stand.posture = np.array([height, pitch]) + r.trim
  r.stand.ask(*r.stand.posture)


@pytest.fixture
def body():
  b = body_for(*_floor())
  _put(b.mission.reach, "tray")
  yield b
  b.close()


def _held_still(r, q1, side="left"):
  """`_picked`'s way: judged on the waist as it stands."""
  sm = r._planner_model()
  r._pose_planner(sm, None)
  return r._picked(sm, side, r.q_cmd[side].copy(), q1, False)


def _same(a, b):
  return [w.tolist() for w in a] == [w.tolist() for w in b]


@pytest.mark.parametrize("side", hm.SIDES)
def test_an_arm_goes_home_by_its_side_where_the_turning_waist_makes_room(body, side):
  r = body.mission.reach
  _put(r, "tray", side)
  q0, rest = r.q_cmd[side].copy(), r.rest[side]
  aside = rc._aside(side, q0, rest, False)
  way, dips = _held_still(r, rest, side)
  assert _same(way, [rest]) and abs(dips([rest]) - dips(aside)) < 0.005, "held still, the two ways tie"
  assert _same(r.way_home(side), aside)
  said = r.turned[side]
  assert said["turning"][1] < rc.HOME_DIP_M < 0.3 < said["turning"][0]
  # ...the right arm reads what the left does: with its front taken at the left's
  # rest it went the same way, and read straight 7 mm deeper
  assert said["turning"] == pytest.approx([0.389, 0.0], abs=0.003)
  # ...and the planner's model is left as the robot stands
  assert said["still"] == [round(dips([rest]), 3), round(dips(aside), 3)]


@pytest.mark.parametrize("side", hm.SIDES)
@pytest.mark.parametrize("name, was", [("store", "straight"), ("far", "side")])
def test_an_arm_goes_straight_home_where_the_trunk_comes_up_with_it(body, name, was, side):
  """...a dip it makes only in a body bowed for good. Read with the waist alone
  going home, the store's went by the side, and the robot fell."""
  r = body.mission.reach
  _put(r, name, side)
  rest = r.rest[side]
  way, dips = _held_still(r, rest, side)
  assert dips([rest]) > 0.25 and (len(way) > 1) == (was == "side"), "the premise"
  assert _same(r.way_home(side), [rest])
  said = r.turned[side]
  assert (said["was"], said["took"], said["turning"]) == (was, "straight", [0.0, 0.0])


@pytest.mark.parametrize("side", hm.SIDES)
@pytest.mark.parametrize("name", ["store", "far"])
def test_an_arm_is_judged_on_the_same_rise_once_the_stand_is_asked(body, name, side):
  """An arm sent home again finds the stand asked and the trunk still down. A posture
  asked is posed as the body holds it: the stand was the bowed body, straight read 30
  cm of dip on a trunk that never came up, and the arm went out to its side."""
  r = body.mission.reach
  _put(r, name, side)
  r.sensed = r.self_model.q.copy()                     # ...its lean read, as in a flight
  way, said = r.way_home(side), r.turned[side]
  assert _same(way, [r.rest[side]]) and max(said["turning"]) < 0.01
  r.hold_posture(0.0, 0.0)
  assert _same(r.way_home(side), way) and r.turned[side] == said


@pytest.mark.parametrize("side", hm.SIDES)
def test_and_by_its_side_where_straight_dips_under_a_risen_trunk_too(body, side):
  r = body.mission.reach
  _put(r, "over", side)
  assert _same(r.way_home(side), rc._aside(side, r.q_cmd[side], r.rest[side], False))
  assert r.turned[side]["turning"] == pytest.approx([0.456, 0.0], abs=0.003)


@pytest.mark.parametrize("side", hm.SIDES)
def test_a_hand_let_go_low_beside_a_rising_body_goes_straight(body, monkeypatch, side):
  """...and not elbow first and by its side (`gave`): from the store's shelf that
  took the arm under the cart's top as the trunk came up. Elbow first where that
  judge has no answer, and where nothing of the body is off the stand: not asked."""
  r = body.mission.reach
  _put(r, "store", side)
  r.gave[side] = True
  assert _same(r.way_home(side), [r.rest[side]])
  first = rc._elbow_way(side, r.q_cmd[side], r.rest[side])
  monkeypatch.setattr(r, "_dips_turning", lambda *a: None)
  assert _same(r.way_home(side), first)
  monkeypatch.setattr(r, "_dips_turning", lambda *a: pytest.fail("read on the body going home"))
  r.waist_cmd[:] = 0.0
  _stood(r)
  assert _same(r.way_home(side), first)


@pytest.mark.parametrize("name", ["tray", "store", "far"])
@pytest.mark.parametrize("why", ["at the stand", "other hand out", "to its carry pose"])
def test_else_the_way_is_judged_on_the_body_as_it_stands(body, monkeypatch, name, why):
  r = body.mission.reach
  _put(r, name)
  q1 = r.rest["left"]
  if why == "at the stand":
    r.waist_cmd[:] = 0.0
    _stood(r)
  elif why == "other hand out":
    r.phase["right"] = "move"       # ...the stand, its waist too, waits for it
  else:
    r.carry_q["left"] = q1 = r.carry_pose("left")
  way = _held_still(r, q1)[0]
  monkeypatch.setattr(r, "_dips_turning", lambda *a: pytest.fail("read on the body going home"))
  assert _same(r.way_home("left"), way)
  assert r.turned["left"] is None
  r._go_home("left")
  assert body.homes_turned == {}


def test_with_none_of_the_arm_ahead_the_stand_waits_for_it_and_the_way_is_as_it_stands(body, monkeypatch):
  """...which `_go_home` asks of the body as it stands, never of a statue."""
  r = body.mission.reach
  _put(r, "far")
  way = _held_still(r, r.rest["left"])[0]
  monkeypatch.setattr(r, "_dips_turning", lambda *a: pytest.fail("read on the body going home"))
  asked, q0 = [], r.q_cmd["left"].copy()
  monkeypatch.setattr(r, "_ahead", lambda side, q=None: asked.append((side, q)))
  assert _same(r.way_home("left"), way) and r.turned["left"] is None
  assert [s for s, _ in asked] == ["left"] and np.array_equal(asked[0][1], q0)


def test_an_arm_is_ahead_or_not_where_it_is_asked_of(body):
  """`_ahead` of the arm it is given, else of the one commanded."""
  r = body.mission.reach
  _put(r, "store")
  out = r.q_cmd["left"].copy()
  assert r._ahead("left") and not r._ahead("left", r.rest["left"])
  r.q_cmd["left"] = r.rest["left"].copy()
  assert r._ahead("left", out) and not r._ahead("left")


@pytest.mark.parametrize("trim, shown, off", [
  # ...at the stand its trim is no posture, nor what a crouch left on it, which no
  # stand can ask
  ((-0.02, 0.07), (-0.02, 0.07), (0.0, 0.0)), ((0.02, 0.0), (0.0, 0.0), (0.0, 0.0)),
  ((-0.02, 0.07), (-0.024, 0.085), (0.0, 0.0)),
  # ...off it, where the body stands: each of the two alone, and both
  ((-0.02, 0.07), (-0.12, 0.07), (-0.1, 0.0)), ((-0.02, 0.07), (-0.02, 0.37), (0.0, 0.3)),
  ((0.02, 0.0), (-0.08, 0.0), (-0.1, 0.0)), ((-0.02, 0.07), (-0.25, 0.97), (-0.23, 0.9))])
def test_the_body_stands_where_its_legs_are_shown_less_the_trim(body, trim, shown, off):
  r = body.mission.reach
  r.trim, r.stand.posture = np.array(trim), np.array(shown)
  assert r._off_stand() == pytest.approx(off, abs=1e-9)
  r.waist_cmd[:] = 0.0
  assert r._posture_goes_too("left", r.rest["left"]) == any(off)


@pytest.mark.parametrize("phase", ["rest", "held", "home"])
def test_another_hand_at_ease_or_going_home_holds_no_waist(body, phase):
  r = body.mission.reach
  r.phase["right"] = phase
  assert len(r.way_home("left")) > 1


def test_the_posture_is_read_where_its_own_commands_will_be(body):
  """The height and the pitch the legs are shown, less the trim, and the waist's
  command, each look's against the stand's own ramp and the waist's, run."""
  r = body.mission.reach
  _put(r, "store")
  r.waist_speed = np.array([0.1])          # ...caught still turning
  read = [b for b, _ in r._beside(r.q_cmd["left"].copy(), [r.rest["left"]])]
  tick, dt = r.every * r.m.opt.timestep, r.m.opt.timestep
  r.hold_posture(0.0, 0.0)
  ramp = [(*(r.stand.posture - r.trim), float(r.waist_cmd[0]))]
  for k in range(1, round(4.0 / dt) + 1):
    r.stand.step()
    if k % r.every == 0:
      r._turn_waist(tick, np.zeros(1))
    if k % round(rc.SWING_DT / dt) == 0:
      ramp.append((*(r.stand.posture - r.trim), float(r.waist_cmd[0])))
  n = min(len(read) - 1, len(ramp))
  assert n > 40 and read[-1] == (0.0, 0.0, 0.0)
  step = r.stand.policy.period             # ...the legs are shown it a policy step at a time
  for k in range(3):
    ours, theirs = ([b[k] for b in w[:n]] for w in (read, ramp))
    assert ours == pytest.approx(theirs, abs=(0.15 * step, 0.6 * step, 0.0)[k] + 1e-9)
    assert len(set(ours)) > 20


def test_the_body_between_two_statues_stands_as_a_statue_at_each_look_does(body):
  """...at the arm's height, which is what a dip is; ahead it is 2 cm off, midway."""
  r = body.mission.reach
  _put(r, "store")
  sm, statues, walked = r._planner_model(), [], []
  looks = r._beside(r.q_cmd["left"].copy(), [r.rest["left"]])[4:40:8]
  at = r._body_home(sm)
  for pose, out in ((lambda b: at(*b), walked), (lambda b: r._pose_planner(sm, b), statues)):
    for b, q in looks:
      pose(b)
      sm._set_arm("left", q)
      out.append(rc.outline(sm, "left"))
  off = np.abs(np.array(walked) - statues).max(axis=(0, 1))
  assert off[1] < 0.001 and 0.01 < off[0] < 0.03


@pytest.mark.parametrize("straight, side, taken", [
  (0.005, 0.0, 1), (0.3, 0.4, 1), (0.3, 0.3, 1), (0.3, 0.2, 4)])
def test_straight_unless_it_dips_and_the_side_way_dips_less(body, monkeypatch, straight, side, taken):
  r = body.mission.reach
  monkeypatch.setattr(r, "_dips_turning", lambda *a: lambda way: straight if len(way) == 1 else side)
  assert len(r.way_home("left")) == taken


@pytest.mark.parametrize("height, pitch, waist, most", [
  (0.0, 0.0, -1.0, 0.01), (-0.08, 0.0, 0.0, 0.07), (0.0, 0.15, 0.0, 0.07), (-0.2, 0.9, -1.0, 0.07),
  # ...as low, or as bowed, as the least posture a plan takes, or just short of both
  (-0.076, 0.0, 0.0, 0.07), (0.0, 0.131, 0.0, 0.07), (-0.074, 0.129, 0.0, 0.01),
  # ...leaning back, the trunk comes down as it goes
  (0.0, -0.2, 0.0, 0.01)])
def test_straight_may_dip_further_where_the_trunk_comes_up_beside_it(body, monkeypatch, height, pitch,
                                                                    waist, most):
  r = body.mission.reach
  r.waist_cmd = np.array([waist])
  _stood(r, height, pitch)
  for dip, taken in ((most - 0.001, 1), (most + 0.001, 4)):
    monkeypatch.setattr(r, "_dips_turning", lambda *a, dip=dip: lambda way: dip if len(way) == 1 else 0.0)
    assert len(r.way_home("left")) == taken
  assert (rc.HOME_DIP_M, rc.HOME_RISE_DIP_M, rc.LEAST_POSTURE) == (0.01, 0.07, (0.08, 0.15))


@pytest.mark.parametrize("height, pitch, taken", [
  (0.0, 0.0, 4), (-0.006, 0.0, 4), (0.0, 0.025, 4), (-0.08, 0.0, 1), (0.0, 0.15, 1)])
def test_a_body_barely_off_the_stand_sends_its_arm_home_as_the_stand_does(body, height, pitch, taken):
  """An arm over the top (a `pass`'s, head.table.pass.50503 at 99.1 s): straight dips 5
  cm over the work from the stand and as much from 6 mm under it, whose trunk lifts
  nothing; from a plan's own posture the trunk comes up and it dips none."""
  r = body.mission.reach
  arm = np.array([1.2177, 2.8915, 0.1201, 1.3538, 0.0338, 1.3796])
  stand = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  rc.statue(r.self_model, (height, pitch, 0.0), stand, arms=rc._arm("left", arm))
  r.q_cmd["left"], r.waist_cmd, r.posture = arm, np.zeros(1), np.zeros(3)
  _stood(r, height, pitch)
  assert len(r.way_home("left")) == taken
  if taken == 4 and (height or pitch):
    assert 0.04 < r.turned["left"]["turning"][0] < rc.HOME_RISE_DIP_M, "the premise"


#: Another robot, stance frame: far off; in the side way alone, straight clear;
#: in the arc the side way sweeps as the waist turns, clear of it at both ends;
#: in every way; in every way held still, clear of the turning waist's; in
#: the side way at an end of the turn, clear of it all along the turn.
FAR, IN_SIDE, IN_ARC, IN_ALL, IN_HELD, AT_END = (
  (3.0, 3.0), (-0.2, 0.7), (0.5, 0.9), (0.3, 0.5), (0.5, -0.2), (0.5, 0.1))
#: ...and in what the side way sweeps as the "far" body's trunk comes up, clear of
#: it at both ends.
IN_RISE = (0.6, 0.1)


@pytest.mark.parametrize("side", hm.SIDES)
@pytest.mark.parametrize("name", ["door", "far"])
def test_a_hand_a_touch_stopped_still_goes_out_to_its_side(body, name, side):
  """At a door the first reach came down on the door's top edge, read 80 N and
  stopped. Straight dipped 2 cm there on the body coming up, under the 7: the jaw
  went down onto the edge and was held, and the door was lost (#837)."""
  r = body.mission.reach
  _put(r, name, side)
  rest = r.rest[side]
  aside = rc._aside(side, r.q_cmd[side].copy(), rest, False)
  # ...the other hand's touch is its own
  r.touched[rc.OTHER_SIDE[side]] = True
  assert _same(r.way_home(side), [rest])
  said = r.turned[side]
  assert (said["was"], said["took"], said["by"]) == ("side", "straight", "turning")
  r.touched[side] = True
  assert _same(r.way_home(side), aside)
  assert r.turned[side] == {**said, "took": "side", "by": "touched"}


@pytest.mark.parametrize("side", hm.SIDES)
def test_an_arm_something_held_on_its_way_home_is_a_touch(body, side):
  """Held, raised and sent home again, it goes as the body held still sends it: what
  held it is by the way it had taken, and no judge knows of it. Straight again, it
  passed 1 cm under where it had been held."""
  r = body.mission.reach
  _put(r, "far", side)
  r.sensed, rest = r.self_model.q.copy(), r.rest[side]
  r._go_home(side)
  assert _same([r.q_to[side], *r.homes[side]], [rest]) and not r.touched[side]
  r._held_home(side)
  assert r.phase[side] == "retreat" and r.touched[side] and not r.touched[rc.OTHER_SIDE[side]]
  top = r.goal[side]                                   # ...its raise done
  r.q_cmd[side] = r.self_model.solve(side, top.pos, top.rot)[0]
  aside = rc._aside(side, r.q_cmd[side].copy(), rest, False)
  assert _same(_held_still(r, rest, side)[0], aside), "the premise"
  r._go_home(side)
  assert _same([r.q_to[side], *r.homes[side]], aside)
  assert [w["by"] for w in r.homes_turned["ways"]] == ["turning", "touched"]


def test_a_touch_holds_no_other_change(body, monkeypatch):
  """Out to its side where held still it read straight, as ever; and the way another
  robot left it, or none, is not asked of again."""
  r = body.mission.reach
  r.touched["left"] = True
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"]
  assert _same(r.way_home("left"), rc._aside("left", q0, rest, False))
  assert r.turned["left"]["by"] == "turning"
  _put(r, "door")
  asked, tucked = [], rc._tucked_way("left", r.q_cmd["left"].copy(), rest)
  monkeypatch.setattr(r, "keep_out", np.zeros((1, 3)))
  for left in (tucked, None):
    monkeypatch.setattr(r, "_kept_off", lambda *a, left=left, **kw: asked.append(a) or left)
    way = r.way_home("left", refuse=True)
    assert way is None if left is None else _same(way, tucked)
    assert r.turned["left"]["by"] == "touched"
  assert len(asked) == 2


def test_a_hand_sent_on_leaves_its_touch_behind_and_one_sent_home_takes_it(body):
  """Its last move's end alone: a hand that went on, and arrived, was stopped by
  nothing. Kept through a restart, for it decides the way."""
  r = body.mission.reach
  assert not any(r.touched.values()) and "touched" in rc.Reach.KEPT
  for watched in (False, True):                  # a carry's or a pull's, a reach's
    r.touched["left"] = True
    r._sent("left", watched=watched)
    assert not r.touched["left"]
  _put(r, "far")
  for touched in (False, True):
    r.phase["left"], r.touched["left"] = "blocked", touched
    r.goal["left"] = r.cmd["left"] = rc.HandGoal(np.array([0.5, 0.2, 0.9]), None, 1.0)
    r.retreat("left")
    assert r.phase["left"] == "retreat" and r.touched["left"] is touched
  before = r.homes_turned
  r._go_home("left")
  assert r.phase["left"] == "home" and r.homes[
    "left"], "...by its side, a way of more than one part"
  assert r.homes_turned["read"] == before["read"] and r.homes_turned["changed"] == 0
  assert [w["by"] for w in r.homes_turned["ways"]] == ["touched"]


def test_a_touch_outlives_a_stop_that_met_nothing(body):
  """A hand held after a push, its place then out of its reach, is stopped once more:
  what the push met is by it still. Forgotten, its way home could go straight."""
  r, far = body.mission.reach, rc.HandGoal(np.array([1.5, 0.2, 0.9]), None, 1.0)
  for touched in (True, False):
    r.goal["left"], r.cmd["left"], r.phase["left"] = far, far, "hold"
    r.touched["left"], r._off["left"] = touched, rc.BLOCKED_S
    r._update(rc.EVERY_S)
    assert r.phase["left"] == "blocked" and r.stopped["left"] == {"by": "reach"}, touched
    assert r.touched["left"] is touched and not r.touched["right"]


def test_the_scene_of_the_older_rule_answers_as_the_reach_asks(monkeypatch):
  """`humanoid_spike.py --view way_home --stand-at-once` puts its own answer in place of
  `Reach._ahead`, which is asked of a start too: taking none, it raised."""
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import humanoid_spike as sp
  was = rc.Reach._ahead
  scene = sp.way_home_scene(NS(step=lambda: None, m=NS(opt=NS(timestep=0.005))), True)
  next(scene)
  assert rc.Reach._ahead(None, "left") and rc.Reach._ahead(None, "left", np.zeros(6))
  scene.close()
  assert rc.Reach._ahead is was


def _without(r, refuse):
  """The way the tree under the rule gives, and what it leaves said."""
  r.kept["left"] = r.own["left"] = "before"
  way = r._judged("left", r.q_cmd["left"].copy(), r.rest["left"].copy(), out=False,
                  poses=(None, (0.0, 0.0, 0.0)), refuse=refuse, beside=False)
  return way, r.kept["left"], r.own["left"]


@pytest.mark.parametrize("at", [FAR, IN_HELD])
def test_the_turning_waists_way_is_taken_where_it_keeps_off_another_robot(body, at):
  r = body.mission.reach
  r.keep_out = [at]
  way, kept, _ = _without(r, True)
  assert (way is None) == (at == IN_HELD) == (kept is not None), "the premise"
  got = r.way_home("left", refuse=True)
  assert _same(got, rc._aside("left", r.q_cmd["left"], r.rest["left"], False))
  assert r.kept["left"] is None, "a refusal left standing beside a way taken"
  assert r.turned["left"]["by"] == "turning"


@pytest.mark.parametrize("refuse", [True, False])
@pytest.mark.parametrize("at", [IN_SIDE, IN_ARC, IN_ALL, AT_END])
def test_else_the_way_and_the_words_are_those_of_the_waist_held_still(body, at, refuse):
  r = body.mission.reach
  r.keep_out = [at]
  way, kept, own = _without(r, refuse)
  assert (kept is not None) == (at in (IN_ALL, AT_END)), "the premise"
  r.kept["left"] = r.own["left"] = "before"
  got = r.way_home("left", refuse=refuse)
  assert got is None if way is None else _same(got, way)
  assert (r.kept["left"], r.own["left"]) == (kept, own)
  assert r.turned["left"]["by"] == "held"


def test_a_robot_only_the_turn_sweeps_through_is_seen_there_alone(body):
  r = body.mission.reach
  r.keep_out = [IN_ARC]
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  aside, sm = rc._aside("left", q0, rest, False), r._planner_model()
  assert r._kept_off(sm, "left", q0, rest, False, aside, lambda w: 0.0, (None, (0.0, 0.0, 0.0)),
                     True, lambda w: False) is not None, "clear as it stands and stood up"
  assert not r._swept_clear(sm, "left", q0, aside)
  r.keep_out = [FAR]
  assert r._swept_clear(sm, "left", q0, aside)


def test_a_robot_only_the_rising_arm_sweeps_through_is_seen_there_alone(body):
  """...the waist home: it is the trunk that takes the arm there."""
  r = body.mission.reach
  _put(r, "far")
  r.keep_out = [IN_RISE]
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  aside, sm = rc._aside("left", q0, rest, False), r._planner_model()
  assert _same(r._kept_off(sm, "left", q0, rest, False, aside, lambda w: 0.0, (None, (0.0, 0.0, 0.0)),
                           True, lambda w: False), aside), "clear as it stands and stood up"
  assert not r._swept_clear(sm, "left", q0, aside)
  r.keep_out = [FAR]
  assert r._swept_clear(sm, "left", q0, aside)


def test_an_arm_begun_near_another_robot_has_only_to_go_no_nearer(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [FAR]
  for rooms, clear in (([0.02, 0.02, 0.4], True), ([0.02, 0.01, 0.4], False),
                       ([0.4, 0.05, 0.4], True), ([0.4, 0.04, 0.4], False)):
    left = iter(rooms)
    monkeypatch.setattr(r, "_beside", lambda q0, ways: [((0.0, 0.0, 0.0), q0)] * 3)
    monkeypatch.setattr(rc, "room", lambda *a: next(left))
    assert r._swept_clear(r._planner_model(), "left", r.q_cmd["left"], []) == clear


def test_the_second_ask_is_of_the_pick_alone(body, monkeypatch):
  """IN_SIDE, straight is clear: no answer to whether the side way is."""
  r = body.mission.reach
  r.keep_out = [IN_SIDE]
  got, real = [], r._kept_off
  monkeypatch.setattr(r, "_kept_off", lambda *a: (got.append(real(*a)), got[-1])[1])
  r.way_home("left")
  assert _same(got[0], [r.rest["left"]]) and got[1:] == [None]


def test_the_body_going_home_is_read_from_where_it_stands(body, monkeypatch):
  """...whatever posture the ask before it left the planner's model in."""
  r = body.mission.reach
  r.keep_out = [FAR]
  rooms, room, sm = [], rc.room, r._planner_model()
  monkeypatch.setattr(rc, "room", lambda *a: (rooms.append(room(*a)), rooms[-1])[1])
  read, q0, rest = [], r.q_cmd["left"].copy(), r.rest["left"]
  for posture in (None, (0.0, 0.0, 0.0)):
    r._pose_planner(sm, posture)
    r._swept_clear(sm, "left", q0, [rest])
    r._pose_planner(sm, posture)
    read.append(r._dips_turning(sm, "left", q0)([rest]))
  assert rooms[:len(rooms) // 2] == rooms[len(rooms) // 2:] and read[0] == read[1]


def _nearly_home(r):
  """The waist a hair off home: both judges read alike."""
  r.waist_cmd = np.array([-0.001])
  q = np.array(JOINTS)
  q[12] = -0.001
  r.self_model.pose(q, GRAVITY)


def test_where_both_judges_pick_one_way_the_other_robot_is_asked_of_once(body, monkeypatch):
  """...and the way is the one the tree under the rule takes."""
  r = body.mission.reach
  _nearly_home(r)
  r.keep_out = [FAR]
  want = _without(r, True)
  asked, real = [], r._kept_off
  monkeypatch.setattr(r, "_kept_off", lambda *a: (asked.append(a), real(*a))[1])
  assert _same(r.way_home("left", refuse=True), want[0]) and len(asked) == 1
  assert (r.kept["left"], r.own["left"]) == want[1:]
  assert r.turned["left"] is not None and "by" not in r.turned["left"]


def test_a_pick_of_both_judges_another_robot_closed_is_not_asked_of_again(body, monkeypatch):
  """Both pick the side way, the robot stands in it, and the way drawn in is left."""
  r = body.mission.reach
  q = np.array(JOINTS)
  q[12] = np.deg2rad(-59.0)
  q[13:19] += (0.0, 0.3, -0.2, 0.1, 0.2, 0.0)
  r.self_model.pose(q, GRAVITY)
  r.waist_cmd, r.q_cmd["left"] = np.array([q[12]]), q[13:19].copy()
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  assert _same(_held_still(r, rest)[0], rc._aside("left", q0, rest, False)), "the premise"
  r.keep_out = [(0.2, 0.7)]
  asked, real = [], r._kept_off
  monkeypatch.setattr(r, "_kept_off", lambda *a: (asked.append(a), real(*a))[1])
  assert _same(r.way_home("left", refuse=True), rc._tucked_way("left", q0, rest)) and len(asked) == 1
  assert (r.turned["left"]["took"], "by" in r.turned["left"]) == ("tucked", False)


def test_a_way_another_robot_left_that_the_turning_waist_picks_too_is_not_asked_of_again(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [FAR]
  aside = rc._aside("left", r.q_cmd["left"], r.rest["left"], False)
  asked = []
  monkeypatch.setattr(r, "_kept_off", lambda *a: (asked.append(a), aside)[1])
  assert _same(r.way_home("left", refuse=True), aside) and len(asked) == 1
  assert (r.turned["left"]["was"], "by" in r.turned["left"]) == ("side", False)


def test_a_plans_question_is_never_read_on_the_turning_waist(body):
  """`_returns`: IN_HELD, the way home is clear on the turning waist alone."""
  r = body.mission.reach
  r.keep_out = [IN_HELD]
  posture = (0.0, 0.0, JOINTS[12])
  q0, rest = r.q_cmd["left"].copy(), r.rest["left"].copy()
  ask = dict(out=False, poses=(posture, (0.0, 0.0, 0.0)), refuse=True)
  assert r._judged("left", q0, rest, **ask) is not None, "the premise"
  assert r._returns("left", q0, posture) is False and r.kept["left"] is not None
  assert r.turned["left"] is None


def _gone(r):
  """The way an arm sent home walks."""
  r._go_home("left")
  return [r.q_to["left"]] + r.homes["left"]


def test_the_second_of_two_hands_home_is_judged_again_with_the_waist_it_takes(body):
  r = body.mission.reach
  r.keep_out = [FAR]
  aside = rc._aside("left", r.q_cmd["left"], r.rest["left"], False)
  r.phase["right"] = "move"
  assert r.home_clear("left") and _same(r.judged_home["left"][1], [r.rest["left"]]), "the premise"
  assert _same(_gone(r), [r.rest["left"]]), "the first home: the waist waits"
  assert body.homes_turned == {}
  r.phase["left"] = "retreat"
  assert r.home_clear("left")
  r.phase["right"] = "home"
  assert _same(_gone(r), aside)
  assert body.homes_turned["changed"] == 1


def test_the_second_of_two_hands_home_is_judged_again_with_the_trunk_it_takes_up(body):
  r = body.mission.reach
  _put(r, "far")
  r.keep_out, r.phase["right"] = [FAR], "move"
  aside = rc._aside("left", r.q_cmd["left"], r.rest["left"], False)
  assert r.home_clear("left") and _same(r.judged_home["left"][1], aside), "the premise"
  r.phase["right"] = "home"
  assert _same(_gone(r), [r.rest["left"]])
  said = body.homes_turned
  assert [(w["was"], w["took"], w["by"]) for w in said["ways"]] == [("side", "straight", "turning")]


def test_judged_again_and_none_clear_the_way_found_clear_is_gone(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [FAR]
  r.phase["right"] = "move"
  assert r.home_clear("left")
  r.phase["right"] = "home"

  def none(side, refuse=False):
    assert refuse
    r.kept[side], r.turned[side] = {"m": 0.3}, {"by": "held"}
  monkeypatch.setattr(r, "way_home", none)
  assert _same(_gone(r), [r.rest["left"]])
  assert r.kept["left"] is None and body.homes_turned == {}


def test_judged_again_the_turning_waists_pick_alone_takes_the_place_of_the_way_found_clear(body):
  """The other robot read a centimetre nearer as the arm goes: held still, the
  judge would draw the arm in now, and the tree under the rule goes straight."""
  r = body.mission.reach
  r.keep_out = [(0.175, 0.7)]
  r.phase["right"] = "move"
  assert r.home_clear("left") and _same(r.judged_home["left"][1], [r.rest["left"]]), "the premise"
  r.keep_out, r.phase["right"] = [(0.1875, 0.7)], "home"
  tucked = rc._tucked_way("left", r.q_cmd["left"], r.rest["left"])
  assert _same(r.way_home("left", refuse=True), tucked), "the premise"
  assert _same(_gone(r), [r.rest["left"]])
  assert r.kept["left"] is None and body.homes_turned == {}


def test_a_carried_arm_goes_by_the_way_it_was_judged_by(body, monkeypatch):
  """Judged to its carry pose, which no waist goes home beside, and gone to it."""
  r = body.mission.reach
  r.keep_out = [FAR]
  carry = r.rest["left"] + 0.1
  assert r.home_clear("left", carry)
  want = r.judged_home["left"][1]
  r.carry_q["left"] = carry
  monkeypatch.setattr(r, "way_home", lambda *a, **kw: pytest.fail("judged again"))
  assert _same(_gone(r), want) and np.array_equal(want[-1], carry)


def test_what_it_changed_is_marked_and_outlives_a_get_up_and_a_stand_up(body):
  r = body.mission.reach
  _gone(r)
  want = {"read": 1, "changed": 1, "ways": [
    {"t": 0.0, "side": "left", "was": "straight", "still": pytest.approx([0.387, 0.388], abs=0.003),
     "turning": pytest.approx([0.39, 0.0], abs=0.02), "took": "side", "by": "turning"}]}
  assert body.homes_turned == want
  # ...a row's list, and each way on it, is not the robot's own
  body.homes_turned["ways"].pop().clear()
  assert body.homes_turned == want
  # ...read alike on a waist nearly home: counted, not told
  _nearly_home(r)
  _gone(r)
  want["read"] = 2
  assert body.homes_turned == want
  for afresh in (body.mission._stood_up, lambda: body.start_at(0.0, 0.0, 0.0)):
    afresh()
    assert body.homes_turned == want


def test_only_a_way_gone_is_marked_and_a_pick_another_robot_closed_is_told(body, monkeypatch):
  r = body.mission.reach
  r.keep_out = [IN_SIDE]
  for _ in range(3):
    assert r.home_clear("left") and r.way_home("left")
  assert body.homes_turned == {}, "a question counted"
  _gone(r)
  said = body.homes_turned
  assert (said["read"], said["changed"]) == (1, 0)
  assert [(w["was"], w["took"], w["by"]) for w in said["ways"]] == [("straight", "straight", "held")]
  # ...the newest kept
  monkeypatch.setattr(rc, "TURNED_KEPT", 1)
  r.keep_out, r.phase["left"] = [FAR], "retreat"
  assert r.home_clear("left")
  # ...by the way judged, and what was said of it, whatever was asked since
  r.turned["left"] = None
  monkeypatch.setattr(r, "way_home", lambda *a, **kw: pytest.fail("judged again"))
  _gone(r)
  assert [w["by"] for w in body.homes_turned["ways"]] == ["turning"]
  assert (body.homes_turned["read"], body.homes_turned["changed"]) == (2, 1)


def test_a_row_of_either_flyer_carries_the_mark_and_only_where_there_is_one(monkeypatch):
  """A row with no way home read so is the row it was, key for key; and with
  no second plan (`secondWays`, `Body.second_ways`): a check's
  (`hands_check.fly`) and a graded job's (`scripts/solve.py`)."""
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  monkeypatch.setattr(solutions, "job_routine", lambda *a: iter(()))
  monkeypatch.setattr(solve, "_Record", lambda life: NS(error=lambda: (0.0, 0.0), verbs=[],
                                                        touches=[], more=0))

  def ran(routine):
    routine.close()
    return {"secret": {}, "grade": {"ok": True, "reason": ""}, "steps": [], "where": None}
  for kept, ways in (({"read": 1, "changed": 0, "ways": []}, {"secondWays": [[1.0, "second"]]}), ({}, {})):
    def skill(job, out, k):
      def routine(body):
        monkeypatch.setattr(type(body), "homes_turned", kept)
        monkeypatch.setattr(type(body), "second_ways", ways)
        yield body.STILL
      return routine
    monkeypatch.setattr(hc, "skill", skill)
    body = NS(falls=0, step_hooks=[], run=ran, close=lambda: None, pose=(0.0, 0.0, 0.0),
              true_pose=lambda: (0.0, 0.0, 0.0), mission=NS(last_find=None), trunk_waits=[],
              toe_stops=[], hand_eased={}, press_stops=[], eased_arrivals=[], rise_stops=[], drawn_stops=[],
              solves_again=[], face_turns=[], half_turns={}, full_outs={}, homes_turned=kept,
              second_ways=ways, lifts_kept=[], lifts_near=[], floor_share=None, low_kept=[],
              places_carried={}, moves_carried={}, face_held={}, sway_m=0.0, head_kept=[],
              lean_walks=[], searches_opened=[], hung_s=0.0, middle_m=0.0, walls_paid=[])
    life = NS(data=NS(time=5.0), body=body, tasks=NS(seq=0))
    monkeypatch.setattr(solve, "hand_life", lambda *a, life=life, **k: (life, None))
    for row in (hc.fly("place", 0), solve.hand_job("drawer", "station", None, noise="t")):
      assert row.get("homesTurned") == (kept or None) and ("homesTurned" in row) == bool(kept)
      assert {k: v for k, v in row.items() if k.startswith("secondWays")} == ways
