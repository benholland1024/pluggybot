"""#837: a trunk on its way to a posture stands still while a hand a verb moves
presses on something (`reach.PRESS_STILL_N`), and goes on once it does not.
Walked on, six flights' pushes grew until the hand came free and the robot
went over backward (SimNotes, "A trunk that stands still while a hand
presses"). The hands' readings are faked throughout: the rule is what is
pinned, the falls were flown."""

import json
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from pluggybot.body import StubBody, body_for
from pluggybot.evaluation import attempts as at
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import reach as rc
from pluggybot.robot import FIRST

from test_force_move import _bare, _fly
from test_humanoid_body import _floor as _world
from test_reach_swing import _floor

DT = rc.EVERY_S
TICKS = round(rc.PRESS_STILL_S / DT)


@pytest.fixture(scope="module")
def floor():
  return _floor()


@pytest.fixture
def reach(floor, monkeypatch):
  """The robot standing, asked a bow it is not in: `reach.put(phase, ...)`
  sets a hand, `reach.read(n, ticks, side)` its reading for so many ticks of
  the loop, and says the pace after them."""
  monkeypatch.setattr(floor, "standing", True)
  monkeypatch.setattr(floor, "force", {s: np.zeros(3) for s in hm.SIDES})
  monkeypatch.setattr(floor, "on_press", None)

  def put(phase, side="left", verb=True, held=False, homing=False, pull=None):
    floor.phase[side], floor.by_verb[side], floor.homing[side] = phase, verb, homing
    floor.pulls[side] = pull
    monkeypatch.setattr(floor.grippers[side], "held", lambda: held)

  def read(n, ticks=TICKS, side="left"):
    floor.force[side] = np.array([0.6 * n, 0.0, -0.8 * n])
    for _ in range(ticks):
      floor._take_pace(DT)
    return floor.pace

  def clear():
    for s in hm.SIDES:
      put("rest", s, verb=False)
      floor.tied[s], floor.force[s] = False, np.zeros(3)
      floor._press_over[s] = 0.0
    floor._press_own = {s: None for s in hm.SIDES}
    floor.pace, floor.pressing, floor._press_under, floor._press_told, floor._com_was = 1.0, False, 0.0, None, []
  clear()
  floor.hold_posture(-0.1, 0.4)
  monkeypatch.setattr(floor, "put", put, raising=False)
  monkeypatch.setattr(floor, "read", read, raising=False)
  yield floor
  floor.hold_posture(0.0, 0.0)
  clear()


# ---- when it stands still ------------------------------------------------------------------------


def test_the_trunk_stands_still_once_a_verbs_hand_has_pressed_a_tenth_and_goes_on_a_tenth_after(reach):
  """Over 20 N for 0.1 s running, not a tick sooner; under it for 0.1 s
  running, a dip of one tick going on for nothing."""
  reach.put("carry")
  assert reach.read(19.9, 5 * TICKS) == 1.0
  assert reach.read(25.0, TICKS - 1) == 1.0
  assert reach.read(5.0, 1) == 1.0 and reach.read(25.0, TICKS - 1) == 1.0       # ...running
  assert reach.read(25.0, 1) == 0.0
  assert reach.read(25.0, 50 * TICKS) == 0.0                                  # ...as long as it presses
  assert reach.read(5.0, TICKS - 1) == 0.0
  assert reach.read(25.0, 1) == 0.0 and reach.read(5.0, TICKS - 1) == 0.0
  assert reach.read(5.0, 1) == 1.0


@pytest.mark.parametrize("phase, homing, still", [
  ("move", False, True), ("approach", False, True), ("pull", False, True), ("carry", False, True),
  ("hold", False, True), ("blocked", False, True), ("retreat", False, True), ("home", True, True),
  ("rest", True, True), ("rest", False, False), ("carried", False, False), ("held", False, False)])
def test_it_stands_still_for_a_hand_out_or_on_its_way_never_for_one_at_ease(reach, phase, homing, still):
  for side in hm.SIDES:
    reach.put(phase, side, homing=homing)
    assert (reach.read(40.0, side=side) == 0.0) is still, side
    reach.put("rest", side)
    assert reach.read(0.0, side=side) == 1.0


def test_a_full_hand_stops_the_trunk_too_and_one_line_leaves_it_out(reach, monkeypatch):
  """A cube carried down onto its counter by a `move_hand` (lab 30511's
  fall). `PRESS_FULL_HAND` False leaves every hand that holds something out,
  and no other."""
  reach.put("carry", held=True)
  assert rc.PRESS_FULL_HAND and reach.read(40.0) == 0.0
  monkeypatch.setattr(rc, "PRESS_FULL_HAND", False)
  assert reach.read(40.0) == 1.0
  reach.put("carry", held=False)
  assert reach.read(40.0) == 0.0


# ---- what it leaves out --------------------------------------------------------------------------


def test_a_gripped_pull_keeps_the_pace_of_its_balance(reach, monkeypatch):
  """#763's own, to the bit, whatever its hand reads: on, over, and with the
  other hand pressing the trunk stands still all the same."""
  monkeypatch.setattr(reach, "_room", lambda held, dt: (0.10, 0.05))
  reach.put("carry", held=True, pull={"verb": True, "pull": {"gripped": True}})
  own = 0.5
  assert reach.read(60.0, 3 * TICKS) == pytest.approx(own) and not reach.pressing
  reach.put("hold", held=True)
  assert reach.read(60.0, 3 * TICKS) == pytest.approx(own) and not reach.pressing
  reach.put("move", "right")
  assert reach.read(60.0, side="right") == 0.0


def test_only_a_verbs_move_marks_its_hand(reach):
  """`Reach.by_verb`: a verb's reach, carry, pull and joint move mark the
  hand; the loop's own -- a charge's reach and its plug's carry, a walk's
  lift -- take the mark off, and 60 N on them leaves the pace whole."""
  goal = rc.HandGoal(np.array([0.42, 0.2, 1.0]), None, 1.0)
  reach.hold_posture(0.0, 0.0)
  for verb in (True, False):
    asked = {"reach": lambda: reach.reach("left", goal, verb=verb),
             "carry": lambda: reach.carry("left", reach.grip_now("left")[0] + [0.0, 0.0, 0.01], verb=verb),
             "pull": lambda: reach.pull("left", (0.0, 0.0, 1.0), 20.0, 0.02, give=False, verb=verb)}
    for name, ask in asked.items():
      if name != "reach":
        reach.phase["left"] = "hold"
        reach.cmd["left"] = rc.HandGoal(*reach.grip_now("left"), 1.0)
        reach.goal["left"] = rc.HandGoal(*reach.grip_now("left"), 1.0)
      reach.by_verb["left"] = not verb
      assert ask(), name
      assert reach.by_verb["left"] is verb, name
      reach.read(60.0)
      assert reach.pressing is verb, name
      reach.read(0.0)
  reach.set_joints("left", reach.q_cmd["left"])
  assert reach.by_verb["left"]
  reach.goal["left"] = reach.cmd["left"] = None
  reach.pulls["left"] = None


@pytest.fixture(scope="module")
def body():
  return body_for(*_world())


def test_a_way_home_is_whoever_asked_it_and_a_walks_hand_over_is_the_loops(body, monkeypatch):
  """A `withdraw` (`release_routine(refuse=True)`) marks its hand, a charge's
  let-go does not; and a walk's hand-over takes every hand: its lift, its
  let-go and its ways home hold no trunk still, a verb's hand still homing
  among them -- the hand-over ends as it did, whatever that hand reads."""
  m = body.mission
  for refuse in (True, False):
    m.reach.by_verb["left"] = not refuse
    assert body.run(body.release_routine("left", refuse=refuse)) == "home"
    assert m.reach.by_verb["left"] is refuse
  m.reach.by_verb.update(left=True, right=True)
  seen = []
  monkeypatch.setattr(m, "_lift_routine", lambda carry: seen.append(dict(m.reach.by_verb)) or iter(()))
  monkeypatch.setattr(m, "carries", lambda: {"left": np.zeros(6)})
  monkeypatch.setattr(m, "_arms_wait_routine", lambda *a, **k: seen.append(dict(m.reach.by_verb)) or iter(()))
  walk = m.to_walk_routine()
  with pytest.raises((StopIteration, TypeError)):       # ...its stubbed lift returns no carry
    while True:
      next(walk)
  assert seen and seen[0] == {"left": False, "right": False}


def test_a_walk_that_takes_over_a_held_trunk_leaves_it_where_it_is(body, monkeypatch):
  """`to_walk_routine`: its marks cleared, the hold ends, and the body walked on
  to the posture of a verb that is over, its hand still where it pressed (the
  review's round 2: 0.02 to 0.56 rad of bow in the second before the stand was
  asked). Not held, the posture is the hand-over's to change, as before."""
  m, r = body.mission, body.mission.reach
  monkeypatch.setattr(m, "legs", "stand")
  monkeypatch.setattr(r.stand, "posture", np.array([-0.01, 0.05]))
  asked = []
  monkeypatch.setattr(m, "carries", lambda: asked.append(r.posture) or {"left": np.zeros(6)})
  monkeypatch.setattr(m, "_lift_routine", lambda carry: iter([None]))
  for held in (True, False):
    r.hold_posture(-0.15, 0.6, 0.4)
    monkeypatch.setattr(r, "pressing", held)
    walk = m.to_walk_routine()
    next(walk)
    walk.close()
  r.hold_posture(0.0, 0.0)
  assert asked[0] == pytest.approx((*(np.array([-0.01, 0.05]) - r.trim), 0.0)) and asked[1] == pytest.approx((-0.15, 0.6, 0.4))


@pytest.mark.parametrize("asked, home", [((0.0, 0.0, 0.0), False), ((-0.15, 0.6, 0.0), True)])
def test_a_walk_takes_back_no_stand_already_asked_nor_one_an_arm_waits_to_ask(body, monkeypatch, asked, home):
  """The review's round 3: a way home had asked the stand, the hand-over held
  the body in its bow instead, and the walker got the legs with it."""
  m, r = body.mission, body.mission.reach
  monkeypatch.setattr(m, "legs", "stand")
  monkeypatch.setattr(r.stand, "posture", np.array([-0.05, 0.3]))
  monkeypatch.setattr(m, "carries", lambda: {"left": np.zeros(6)})
  monkeypatch.setattr(m, "_lift_routine", lambda carry: iter([None]))
  r.hold_posture(*asked)
  monkeypatch.setattr(r, "stand_home", home)
  monkeypatch.setattr(r, "pressing", True)
  walk = m.to_walk_routine()
  next(walk)
  walk.close()
  was = tuple(r.posture), r.stand_home
  r.hold_posture(0.0, 0.0)
  assert was == (asked, home)


def test_a_walk_that_takes_over_under_a_press_stops_no_trim_with_the_ramps_in(body, monkeypatch):
  """...the narrow form (`_stay`) at the walk's hand-over too."""
  m, r = body.mission, body.mission.reach
  monkeypatch.setattr(m, "legs", "stand")
  monkeypatch.setattr(m, "carries", lambda: {"left": np.zeros(6)})
  monkeypatch.setattr(m, "_lift_routine", lambda carry: iter([None]))
  r.hold_posture(-0.1, 0.4)
  monkeypatch.setattr(r.stand, "posture", r.stand.goal.copy())
  monkeypatch.setattr(r, "waist_cmd", np.zeros(1))
  monkeypatch.setattr(r, "stand_home", False)
  monkeypatch.setattr(r, "stayed", False)
  monkeypatch.setattr(r, "pressing", True)
  assert not r._ramps_going(), "the premise"
  walk = m.to_walk_routine()
  next(walk)
  walk.close()
  was = r.stayed, tuple(r.posture)
  r.hold_posture(0.0, 0.0)
  assert was == (False, (-0.1, 0.4, 0.0))


def test_a_walk_holds_a_waist_still_turning_where_an_arm_waits_to_ask_the_stand(body, monkeypatch):
  """The review's round 4: `_go_home` asks the height and pitch in, never the
  waist, which turned on to the finished verb's posture as the hand-over took
  the hands, the push still there."""
  m, r = body.mission, body.mission.reach
  monkeypatch.setattr(m, "legs", "stand")
  monkeypatch.setattr(m, "carries", lambda: {"left": np.zeros(6)})
  monkeypatch.setattr(m, "_lift_routine", lambda carry: iter([None]))
  r.hold_posture(-0.15, 0.6, 0.6)
  monkeypatch.setattr(r.stand, "posture", r.stand.goal.copy())
  monkeypatch.setattr(r, "waist_cmd", np.array([0.2]))
  monkeypatch.setattr(r, "waist_speed", np.zeros(1))
  monkeypatch.setattr(r, "stand_home", True)
  monkeypatch.setattr(r, "pressing", True)
  walk = m.to_walk_routine()
  next(walk)
  walk.close()
  was = tuple(r.posture), r.stand_home
  r.hold_posture(0.0, 0.0)
  assert was == (pytest.approx((-0.15, 0.6, 0.2)), True)


def test_a_gripped_pull_over_under_a_trunk_the_other_hand_holds_keeps_the_body_there(reach, monkeypatch):
  """`_end`: left coming, the body went on once the other hand read light, the
  pull's hand still closed on what it held (#763's failure by another road; the
  review's round 2). A trunk that had come, or a pull never held, keeps its
  posture."""
  monkeypatch.setattr(reach, "_room", lambda held, dt: (0.10, 0.10))
  for table in (reach.goal, reach.cmd):
    monkeypatch.setitem(table, "left", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setitem(reach.report, "left", None)
  monkeypatch.setattr(reach, "_on_stops", lambda side: [])
  def over(n):
    reach.hold_posture(-0.1, 0.4)
    reach.stand.posture[:] = 0.0
    reach.put("carry", held=True, pull={
      "verb": True, "t": 1.0, "start": np.zeros(3), "peak": 0.0,
      "pull": {"gripped": True, "went": 0.0, "last": np.zeros(3), "way": np.array([1.0, 0, 0]),
               "trail": [np.zeros(3)]}})
    reach.put("move", "right")
    reach.read(n, side="right")
    here = (*(reach.stand.posture - reach.trim), *reach.waist_cmd)
    reach._end("left", "held fast", np.zeros(3), np.eye(3))
    asked = reach.posture
    reach.read(0.0, 3 * TICKS, side="right")
    return asked, here
  asked, here = over(40.0)
  assert asked == pytest.approx(here) and here != pytest.approx((-0.1, 0.4, 0.0))
  assert over(0.0)[0] == pytest.approx((-0.1, 0.4, 0.0))


# ---- what waits on the posture -------------------------------------------------------------------


def test_a_trunk_held_still_has_not_come_to_its_posture(reach, monkeypatch):
  """`_ramps_done`: a reach waiting at its pre-grasp set off for a posture
  the rule held back, a slowed trunk counting as one that has come. Slowed by
  the other hand's pull (#763) it still does; settled, it has come."""
  reach.stand.posture[:] = 0.0
  reach.put("carry")
  assert reach.read(40.0) == 0.0 and not reach._ramps_done()
  assert reach.read(0.0) == 1.0 and not reach._ramps_done()
  monkeypatch.setattr(reach, "_room", lambda held, dt: (0.10, 0.05))
  reach.put("carry", held=True, pull={"verb": True, "pull": {"gripped": True}})
  assert reach.read(40.0) == pytest.approx(0.5) and reach._ramps_done()
  reach.put("move", "right")
  assert reach.read(40.0, side="right") == 0.0 and not reach._ramps_done()
  reach.hold_posture(0.0, 0.0)
  assert reach.stand.settled and reach._ramps_done()
  # ...nor with its waist alone held short of it, which `settled` never reads
  reach.hold_posture(0.0, 0.0, 0.5)
  assert reach.stand.settled and reach.pressing and not reach._ramps_done()


def test_a_posture_that_has_come_is_not_trimmed_while_its_waist_is_held_short(reach, monkeypatch):
  """`_trim` asked on for the sag a push leaves with the ramps at none, and a
  height and pitch already in read as still coming (the review)."""
  reach.hold_posture(0.0, 0.0, 0.5)
  reach.stand.posture[:] = reach.stand.goal
  monkeypatch.setattr(reach, "trim", np.zeros(2))
  monkeypatch.setattr(reach, "posture_now", lambda: (0.0, -0.03, 0.0))
  reach.put("hold")
  assert reach.read(25.0) == 0.0
  for _ in range(100 * TICKS):
    reach._trim(DT)
  assert reach.stand.settled and not reach.trim.any()
  assert reach.read(0.0) == 1.0
  reach._trim(DT)
  assert reach.trim[1] > 0.0


def test_a_press_with_the_trunk_in_its_posture_changes_neither_its_pace_nor_its_trim(reach, monkeypatch):
  """Slowed and untrimmed there too, 29 of 216 development flights parted from
  their pairs with no hold in them (the first: a hand on its way in, cube,
  store 2), and nothing was won by it. The press is told all the same."""
  told = []
  monkeypatch.setattr(reach, "on_press", told.append)
  monkeypatch.setattr(reach, "posture_now", lambda: (0.0, -0.03, 0.0))
  trims = []
  for n in (5.0, 40.0):
    monkeypatch.setattr(reach, "trim", np.zeros(2))
    reach.hold_posture(0.0, 0.0)
    reach.stand.posture[:] = reach.stand.goal
    reach.put("approach")
    paces = []
    for _ in range(3 * TICKS):
      paces.append(reach.read(n, 1))
      reach._trim(DT)
      reach.stand.step(reach.pace)
    assert paces == [1.0] * (3 * TICKS) and reach.pressing is (n > rc.PRESS_STILL_N)
    trims.append(reach.trim.copy())
  assert trims[0][1] > 0.0 and (trims[0] == trims[1]).all()
  assert [p["s"] for p in told] == [0.0] and told[0]["pressS"] == pytest.approx((2 * TICKS + 1) * DT)


# ---- how it ends ---------------------------------------------------------------------------------


def test_a_fall_lets_it_go_and_the_reach_of_the_stand_up_begins_with_none_of_it(body, reach):
  """The get-up has the legs: nothing held, the seconds read before it gone,
  so the hand is read afresh once it stands; and the reach a stand-up builds
  has no hand of a verb's."""
  reach.put("carry")
  assert reach.read(40.0) == 0.0
  reach.standing = False
  assert reach.read(40.0, 1) == 1.0 and not reach.pressing
  reach.standing = True
  assert reach.read(40.0, TICKS - 1) == 1.0 and reach.read(40.0, 1) == 0.0
  m = body.mission
  was, m.reach.pressing = m.reach, True
  m.reach.by_verb["left"], m.reach._press_over["left"] = True, 3.0
  m._stood_up()
  assert m.reach is not was and not m.reach.pressing and m.reach.pace == 1.0
  assert m.reach.by_verb == {"left": False, "right": False} and m.reach._press_over["left"] == 0.0
  assert m.reach.on_press is not None


def test_a_halt_or_a_verbs_end_leaves_the_trunk_still_only_while_the_hand_presses(reach):
  """A hand halted on its way ("until"), and a move at its time limit
  (`stop`), while the trunk is held: the hand is held where it is, no longer
  driven; the trunk goes on 0.1 s after it reads light -- never on while it
  presses, which is the fall."""
  kept = {k: getattr(reach, k)["left"] for k in ("goal", "cmd", "report")}

  def here():
    return rc.HandGoal(*reach.grip_now("left"), 1.0)
  try:
    reach.goal["left"], reach.cmd["left"] = here(), here()
    reach.put("move")
    assert reach.read(40.0) == 0.0
    assert reach.halt("left", "until") and reach.phase["left"] == "blocked"
    assert reach.read(40.0) == 0.0 and reach.read(5.0) == 1.0
    reach.goal["left"], reach.cmd["left"] = here(), here()
    reach.phase["left"] = "hold"
    assert reach.carry("left", reach.grip_now("left")[0] + [0.0, 0.0, 0.05], verb=True)
    assert reach.read(40.0) == 0.0
    reach.stop("left", "out of time")
    assert reach.phase["left"] == "blocked" and reach.report["left"]["why"] == "out of time"
    reach.read(40.0)                              # ...its body asked to stay: nowhere left to go
    assert reach.pressing and not reach._ramps_going() and reach.read(5.0) == 1.0 and not reach.pressing
  finally:
    for k, v in kept.items():
      getattr(reach, k)["left"] = v


def test_a_hold_left_by_a_move_that_is_over_keeps_nobody_waiting_past_their_own_limit(monkeypatch):
  """No verb running, a hand left where its move ended still pressing: the
  other hand's reach, which waits for its posture, ends at its own limit
  ("out of time"), the trunk still held; and a walk takes the hands over,
  the hold with them, and has the legs. (The push fading is the test
  above's.)"""
  body = body_for(*_world())
  r = body.mission.reach
  monkeypatch.setattr(r, "_presses", lambda side: side == "left" and r.by_verb["left"])
  r.by_verb["left"] = True
  t0 = float(body.data.time)
  low = body.to_world(np.array([0.45, -0.2, 0.75]))
  assert body.run(body.reach_routine("right", low, patience=2.0, refuse=True)) is False
  assert body.hand_why("right") == "out of time" and r.pressing and not r.stand.settled
  assert float(body.data.time) - t0 < 2.5
  body.run(body.mission.to_walk_routine())
  assert body.mission.legs == "walk" and not r.by_verb["left"]
  assert float(body.data.time) - t0 < 12.0


def test_a_restart_while_it_is_held_carries_on_with_the_same_tick(reach):
  """Saved part-way to the line, held, and part-way to going on: each goes on
  as the reach not restarted does. A save from before the rule restores."""
  def rows(first, rest):
    out = []
    for again in (False, True):
      reach.put("carry")
      reach.pressing, reach._press_under, reach._press_over["left"] = False, 0.0, 0.0
      for n, ticks in first:
        reach.read(n, ticks)
      if again:
        kept = json.loads(json.dumps(reach.kept_state()))
        reach.pressing, reach._press_under, reach._press_over = False, 0.0, {s: 0.0 for s in hm.SIDES}
        reach.by_verb = {s: False for s in hm.SIDES}
        reach.restore_kept(kept)
      out.append([reach.read(rest, 1) for _ in range(TICKS + 2)])
    return out
  for first, rest in (([(40.0, TICKS - 3)], 40.0), ([(40.0, TICKS)], 40.0), ([(40.0, TICKS), (5.0, TICKS - 3)], 5.0)):
    straight, restarted = rows(first, rest)
    assert straight == restarted and (0.0 in straight), (first, rest)
  old = json.loads(json.dumps(reach.kept_state()))
  for k in ("by_verb", "pressing", "_press_over", "_press_under", "_press_own", "stayed", "press_held", "waited_out"):
    del old["reach"][k]
  reach.restore_kept(old)


# ---- a move that waits on a held trunk: its bound, and its end ------------------------------------


@pytest.fixture
def move(reach, monkeypatch):
  """A verb's carry whose posture is coming and does not come (the stand is
  never stepped), through the arms' own loop: `move(n, s)` reads n for s
  seconds of it, and says the seconds its trunk was held in them. Its solve
  answers a posture far from where the arm is: whatever commands it jumps."""
  arm = reach.self_model.arm["left"]
  far = reach.sensed[arm] + 0.5
  monkeypatch.setattr(reach, "_feel", lambda: None)
  monkeypatch.setattr(reach, "_turn_waist", lambda dt, feed, pace=1.0: None)
  monkeypatch.setattr(reach.self_model, "solve", lambda side, pos, rot: (far.copy(), 0.0, 0.0))
  monkeypatch.setitem(reach.q_cmd, "left", reach.sensed[arm].copy())
  for table in (reach.goal, reach.cmd):
    monkeypatch.setitem(table, "left", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setitem(reach.report, "left", None)
  monkeypatch.setitem(reach.speed, "left", rc.HAND_SPEED)
  reach.stand.posture[:] = 0.0

  def begin(verb=True):
    reach.hold_posture(-0.1, 0.4)
    reach.put("carry", verb=verb, pull={"verb": verb, "t": 0.0, "start": np.zeros(3), "postured": 0.0})
    reach.report["left"] = None

  def go(n, s):
    reach.force["left"], held = np.array([0.0, 0.0, float(n)]), 0
    for _ in range(round(s / DT)):
      if reach.report["left"] is not None:
        break
      reach._update(DT)
      held += reach.pace == 0.0
    return held * DT
  go.begin = begin
  begin()
  return go


def test_a_move_gives_up_a_posture_held_back_three_seconds_in_all(reach, move, monkeypatch):
  """In all, not running, and whatever posture is asked again meanwhile: each
  began the 4 s wait for it again, and one move pressed on for 13.8 s. A row
  counts it (`gaveUp`)."""
  told = []
  monkeypatch.setattr(reach, "on_press", told.append)
  held = move(40.0, 1.5) + move(0.0, 0.5)
  reach.pulls["left"]["postured"] = reach.pulls["left"]["t"]
  held += move(40.0, 1.3)
  assert reach.report["left"] is None and held < rc.PRESS_WAIT_S
  held += move(40.0, 1.0)
  rep = reach.report["left"]
  assert (rep["why"], rep["stilled"]) == ("out of reach", True) and held == pytest.approx(rc.PRESS_WAIT_S, abs=1.5 * DT)
  assert tuple(reach.posture) == pytest.approx(tuple(reach.posture_now()), abs=0.02)
  assert at.held_still(told)["gaveUp"] == 1
  # ...never the loop's own move, nor one whose trunk nothing holds
  for verb, n in ((False, 40.0), (True, 5.0)):
    move.begin(verb)
    reach.pressing, reach._press_over["left"] = False, 0.0
    move(n, 3.6)
    assert reach.report["left"] is None, (verb, n)
  assert at.held_still(told)["gaveUp"] == 1


# ---- a reach whose hand waits at its pre-grasp for a held trunk -------------------------------------


@pytest.fixture
def out(reach, move, monkeypatch):
  """A verb's reach as `move` has a carry: `out(phase, n, s, side)` reads n
  for s seconds on `side`'s hand while the left is on its way out ("move") or
  waits at its pre-grasp ("wait") for a posture that is coming."""
  for table, none in ((reach.stopped, None), (reach.push_stopped, False), (reach.looking, False), (reach.outs, []),
                      (reach.q_to, reach.sensed[reach.self_model.arm["left"]].copy())):
    monkeypatch.setitem(table, "left", none)
  monkeypatch.setitem(reach.cmd, "right", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setitem(reach.goal, "right", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setattr(reach, "press_held", {s: dict(rc.PRESS_HELD) for s in hm.SIDES})
  monkeypatch.setattr(reach, "_tipped", lambda side, dt: False)

  def begin(verb=True):
    move.begin()
    reach.put("approach", verb=verb)
    reach.stopped["left"], reach.press_held["left"] = None, dict(rc.PRESS_HELD)

  def go(phase, n, s, side="left"):
    reach.phase["left"], reach.looking["left"] = ("approach", True) if phase == "wait" else ("move", False)
    reach.force = {h: np.array([0.0, 0.0, float(n if h == side else 0.0)]) for h in hm.SIDES}
    for _ in range(round(s / DT)):
      if reach.stopped["left"] is not None:
        break
      reach._update(DT)
    return reach.stopped["left"]
  go.begin = begin
  begin()
  return go


def test_a_reach_whose_own_press_holds_back_the_posture_it_waits_for_stops_after_three_seconds(reach, out, monkeypatch):
  """Else nothing ends it but its 20 s patience (the door's set-out 65). In
  all, not running; its arm where its drivers read it, its body where it has
  got to, both marked and said as a push on its way in."""
  told = []
  monkeypatch.setattr(reach, "on_press", told.append)
  assert out("wait", 40.0, 1.5) is None and out("wait", 0.0, 0.5) is None
  assert out("wait", 76.0, 1.3) is None and out("wait", 40.0, 1.0) == {"by": "pushed", "n": 76.0}
  assert (reach.phase["left"], reach.looking["left"], reach.push_stopped["left"]) == ("blocked", False, True)
  assert reach.q_cmd["left"] == pytest.approx(reach.sensed[reach.self_model.arm["left"]], abs=0.02)
  # ...its command, from which its next verb's line begins, where it stands
  assert reach.cmd["left"].pos == pytest.approx(reach.sensed_grip["left"], abs=1e-6)
  assert reach.stayed and not reach._ramps_going()
  row = at.held_still(told)
  assert (row["reachGaveUp"], row["gaveUp"]) == (1, 0) and "reachOut" not in row and "reachOther" not in row


def test_a_reach_still_on_its_way_out_or_held_by_the_other_hand_is_counted_and_goes_on(reach, out, monkeypatch):
  """No word a robot has for a stopped reach is true of either: a row counts
  each, once a reach."""
  for phase, side, key in (("move", "left", "reachOut"), ("wait", "right", "reachOther"), ("move", "right", "reachOther")):
    told = []
    out.begin()
    reach.by_verb["right"] = True
    monkeypatch.setitem(reach.phase, "right", "hold" if side == "right" else "rest")
    monkeypatch.setattr(reach, "_press_told", None)
    monkeypatch.setattr(reach, "on_press", told.append)
    assert out(phase, 40.0, 7.0, side) is None, (phase, side)
    row = at.held_still(told)
    assert {k: v for k, v in row.items() if k.startswith("reach")} == {key: 1}, (phase, side)


@pytest.mark.parametrize("verb, n", [(False, 40.0), (True, 5.0)])
def test_the_loops_own_reach_and_one_that_presses_on_nothing_wait_as_before(reach, out, verb, n):
  out.begin(verb)
  assert out("wait", n, 3.6) is None and reach.phase["left"] == "approach"
  # ...nor is the loop's own counted, held by a verb's other hand
  reach.phase["right"], reach.by_verb["right"] = "hold", True
  assert out("wait", 40.0, 3.6, "right") is None and (reach.press_held["left"]["other"] > 3.0) is verb


def test_a_reach_held_on_its_way_out_stops_only_as_it_waits_pressing(reach, out):
  """The 3 s are the waiting's alone: a tenth of a second's press then would
  end a reach that goes on by itself."""
  assert out("move", 40.0, 3.5) is None and out("wait", 0.0, 1.0) is None
  assert out("wait", 21.0, 2.7) is None and reach.press_held["left"]["own"] > 6.0
  assert out("wait", 21.0, 0.5)["by"] == "pushed"


def test_what_the_other_hand_held_it_for_is_not_taken_off_its_own_wait(reach, out, monkeypatch):
  monkeypatch.setitem(reach.phase, "right", "hold")
  monkeypatch.setitem(reach.by_verb, "right", True)
  assert out("wait", 40.0, 2.0, "right") is None and reach.press_held["left"]["other"] > 1.8
  assert out("wait", 21.0, 3.5)["by"] == "pushed"


@pytest.fixture
def off_turn(reach, out, monkeypatch):
  """A reach asked `turn`, stopped by its own press with its hand 0.7 rad off
  the turn it was commanded, which is returned."""
  def stop(turn=None):
    c, s = np.cos(0.7), np.sin(0.7)
    cmd = reach.self_model.grip_pose("left")[1] @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    monkeypatch.setitem(reach.goal, "left", rc.HandGoal(np.array([0.5, 0.2, 1.1]), turn))
    monkeypatch.setitem(reach.cmd, "left", rc.HandGoal(np.array([0.4, 0.2, 1.1]), cmd))
    assert out("wait", 40.0, 3.5)["by"] == "pushed"
    return cmd
  monkeypatch.setattr(reach, "waited_out", {s: False for s in hm.SIDES})
  return stop


@pytest.mark.parametrize("turned", [True, False])
def test_a_reach_its_press_stopped_has_its_pre_grasp_where_the_hand_stands(reach, off_turn, turned):
  """It went in nowhere. At the reach's own turn, none where it was asked
  none; its command at the turn it was commanded, not the read one."""
  c, s = np.cos(0.7), np.sin(0.7)
  turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]) if turned else None
  cmd = off_turn(turn)
  assert reach.cmd["left"].rot == pytest.approx(cmd)
  assert rc.pregrasp(reach.goal["left"]).pos == pytest.approx(reach.sensed_grip["left"], abs=1e-6)
  assert reach.goal["left"].rot is None if turn is None else reach.goal["left"].rot == pytest.approx(turn)


def _most(reach, ticks):
  """The arm's largest one-tick command change over `ticks`, rad."""
  most = 0.0
  for _ in range(ticks):
    was = reach.q_cmd["left"].copy()
    reach._update(DT)
    most = max(most, float(np.abs(reach.q_cmd["left"] - was).max()))
  return most


def test_a_withdraw_after_a_reach_its_press_stopped_never_jumps_its_arm(reach, off_turn):
  """Solved first for its place at the turn it was commanded, the wrist went
  1.2 rad in one tick (the door's set-out 65). Judged from there too, and so
  after a restart."""
  off_turn(np.eye(3))
  kept = json.loads(json.dumps(reach.kept_state()))
  reach.waited_out["left"] = False
  reach.restore_kept(kept)
  assert reach._home_from("left") == pytest.approx(reach.q_cmd["left"], abs=1e-9)
  reach.force = {s: np.zeros(3) for s in hm.SIDES}
  reach.retreat("left")
  assert reach.phase["left"] == "home" and _most(reach, 50) < 0.05


@pytest.mark.parametrize("watched", [False, True])
def test_a_withdraw_after_any_other_end_comes_out_along_its_line_as_before(reach, off_turn, watched):
  """...as after a move from there, which takes the mark (`_sent`), a watched
  one too: it lived on through the next reach."""
  off_turn()
  reach._sent("left", watched=watched)
  assert not reach.waited_out["left"] and reach.phase["left"] == "blocked"
  reach.retreat("left")
  assert reach.phase["left"] == "retreat" and _most(reach, 1) > 0.05


def test_the_mark_is_the_stopped_hands_alone(reach, off_turn):
  """The other hand's way out from a push would skip its back-out."""
  off_turn()
  assert reach.waited_out == {"left": True, "right": False}


def test_a_hand_eased_and_then_out_of_reach_is_not_held_as_read(reach, off_turn, monkeypatch):
  """`ease` sends the command walking, so the mark goes with it: the hold's
  own stop then sets "blocked" again, and a hand that had just shut went home
  with no back-out (the review's round 2). Where nothing is eased it stays."""
  off_turn()
  fingers = -reach.cmd["left"].rot[:, 2]
  reach.force["left"] = 5.0 * fingers
  assert not reach.ease("left") and reach.waited_out["left"]
  reach.force["left"] = 40.0 * fingers
  assert reach.ease("left") and reach.phase["left"] == "hold"
  monkeypatch.setitem(reach.phase, "left", "blocked")
  assert not reach._waits_as_read("left")
  reach.retreat("left")
  assert reach.phase["left"] == "retreat"


def test_a_hand_eased_since_its_press_stopped_it_comes_out_along_its_line(reach, off_turn):
  """Eased (`Reach.ease`, a gripper about to shut) it is held by its command
  again, solved each tick: no longer as its drivers read it."""
  off_turn()
  reach.phase["left"] = "hold"
  assert reach.waited_out["left"] and not reach._waits_as_read("left")
  reach.retreat("left")
  assert reach.phase["left"] == "retreat"


def test_a_reach_whose_posture_has_come_is_neither_counted_nor_stopped(reach, out, monkeypatch):
  """Its ramps in and its body not yet still, the trunk is held back by no press."""
  monkeypatch.setattr(reach, "_ramps_going", lambda: False)
  assert out("wait", 40.0, 3.5) is None and reach.press_held["left"] == rc.PRESS_HELD


def test_a_restart_keeps_the_seconds_a_reach_was_held_back_and_a_new_reach_begins_at_none(reach, out):
  out("wait", 40.0, 2.0)
  kept, was = json.loads(json.dumps(reach.kept_state())), dict(reach.press_held["left"])
  assert was["own"] > 1.8
  reach.press_held["left"] = dict(rc.PRESS_HELD)
  reach.restore_kept(kept)
  assert reach.press_held["left"] == was
  reach.hold_posture(0.0, 0.0)
  assert reach.reach("left", rc.HandGoal(np.array([0.42, 0.2, 1.0]), None, 1.0), verb=True)
  assert reach.press_held["left"] == rc.PRESS_HELD == {"own": 0.0, "out": 0.0, "other": 0.0, "n": 0.0}


def test_a_body_that_stays_under_a_press_has_nowhere_left_to_go(reach, move, monkeypatch):
  """Asked to stay where its senses read it, the waist's backlash read as a
  posture still coming for as long as the hand pressed, and the other hand's
  reach waited its 20 s; within `POSTURE_TOL` nothing was asked, and the trunk
  walked the rest under an arm held at its joints (the review's round 3)."""
  for near in (False, True):
    move.begin()
    reach.pressing = False
    if near:
      monkeypatch.setattr(reach, "posture_now", lambda: reach.posture - 0.01)
    else:
      reach.hold_posture(-0.1, 0.4, 0.6)
    reach.waist_cmd, reach.waist_speed = np.array([0.2 * (not near)]), np.array([0.3 * (not near)])
    reach.stand.posture[:] = (-0.08, 0.35)
    move(40.0, 0.2)
    reach._end("left", "arrived", np.zeros(3), np.eye(3), at_goal=True)
    for _ in range(40):
      reach.waist_cmd, reach.waist_speed = rc.turned(reach.waist_cmd, reach.waist_speed, reach.posture[2:], DT, 0.0)
    assert reach.pressing and not reach._ramps_going() and reach._ramps_done(), near
    assert tuple(reach.stand.goal) == pytest.approx((-0.08, 0.35)), near
  reach.waist_cmd, reach.waist_speed = np.zeros(1), np.zeros(1)


def test_the_trim_stands_for_the_rest_of_a_press_whose_hold_a_move_ended_in(reach, move, monkeypatch):
  """The pressing arm is held at its joints there, and its hand rode the trim
  down into what it pressed, to both limits in 5 s (the review). Kept through a
  restart; the press over, or another posture asked, and it is trimmed again."""
  monkeypatch.setattr(reach, "trim", np.zeros(2))
  move(40.0, 3.6)
  assert reach.report["left"]["why"] == "out of reach" and reach.stayed
  kept = json.loads(json.dumps(reach.kept_state()))
  reach.stayed = False
  reach.restore_kept(kept)
  short = np.asarray(reach.posture) - (0.01, 0.03, 0.0)
  monkeypatch.setattr(reach, "posture_now", lambda: short)
  goal, trim = reach.stand.goal.copy(), reach.trim.copy()

  def held(n, ticks):
    reach.force["left"] = np.array([0.0, 0.0, n])
    for _ in range(ticks):
      reach._update(DT)
  reach.hold_posture(*reach.posture)          # ...the same one, as the other hand's move asks it
  held(40.0, round(5.0 / DT))
  assert reach.pressing and (reach.stand.goal == goal).all() and (reach.trim == trim).all()
  held(5.0, 3 * TICKS)
  assert not reach.stayed and reach.trim[1] > trim[1]
  reach.stayed = True
  reach.hold_posture(-0.1, 0.4)
  assert not reach.stayed
  reach.stayed = True
  monkeypatch.setattr(reach, "standing", False)
  reach._read_press(DT)
  assert not reach.stayed


def test_a_press_over_leaves_a_body_asked_to_stay_where_it_has_got_to(reach, move, monkeypatch):
  """Coming up out of a bow, its trunk held down short of the posture it
  stayed in: the press over, the trim pushed up to its limit (the join's
  review). One within `POSTURE_TOL` of it keeps the posture it stayed in."""
  monkeypatch.setattr(reach, "trim", np.zeros(2))
  for off in (0.2, 0.01):
    move.begin()
    reach.hold_posture(0.0, 0.0)
    reach.stand.posture[:] = (-0.05, 0.3)
    reach.trim[:] = 0.0
    body = np.array([-0.05, 0.3 + off, 0.0])
    monkeypatch.setattr(reach, "posture_now", lambda b=body: b)
    move(40.0, 0.5)
    reach._end("left", "out of reach", np.zeros(3), np.eye(3))
    assert reach.stayed and reach.posture[1] == pytest.approx(0.3)
    reach.force["left"] = np.zeros(3)
    for _ in range(round(2.0 / DT)):
      reach._update(DT)
      reach.stand.posture = reach.stand.goal.copy()
    assert not reach.stayed
    assert reach.posture[1] == pytest.approx(body[1] if off > 0.1 else 0.3)
    assert abs(reach.trim[1]) < 0.03


def test_the_bound_is_for_a_posture_the_move_asked_that_has_not_come(reach, move, monkeypatch):
  """Never a move that asked none, whose arm goes on alone, nor one whose
  posture has come but for its last centimetre."""
  del reach.pulls["left"]["postured"]
  reach.goal["left"].pos = np.array([0.0, 0.0, 5.0])      # ...a line it does not come to the end of
  assert move(40.0, 3.6) > rc.PRESS_WAIT_S and reach.report["left"] is None
  move.begin()
  monkeypatch.setattr(reach, "_posture_held", lambda: True)
  reach.goal["left"].pos = np.array([0.0, 0.0, 5.0])      # ...a line it does not come to the end of
  assert move(40.0, 3.6) > rc.PRESS_WAIT_S and reach.report["left"] is None


def test_a_reading_that_flickers_goes_on_pressing_and_the_bound_comes(reach, move):
  """The review's round 4: short dips under the line added up, the hand read
  as pressing no more with the trunk still held for it, and no bound came."""
  move(40.0, 0.2)
  while reach.report["left"] is None and reach.pulls["left"]["t"] < 4.5:
    assert reach._press_own["left"] is not None and reach.pressing
    move(30.0, 8 * DT)
    move(5.0, 2 * DT)
  assert reach.report["left"]["why"] == "out of reach"
  assert reach.report["left"]["seconds"] == pytest.approx(rc.PRESS_WAIT_S + rc.PRESS_STILL_S, abs=3 * DT)


def test_a_posture_that_is_in_is_asked_nothing_under_a_press_nor_one_still_coming_as_read(reach, monkeypatch):
  """`Reach._stay`, and a carry's end as its body backs off: a body pushed off
  its commands was asked where its senses read it, a posture still coming for
  as long as the hand pressed (the review's round 4). No press, and it is
  asked there as before (a pull its balance slowed, #763)."""
  off = np.array([0.0, 0.08, 0.0])
  monkeypatch.setattr(reach, "posture_now", lambda: np.array([-0.1, 0.4, 0.0]) - off)
  read = pytest.approx((-0.1, 0.32, 0.0))
  for table in (reach.goal, reach.cmd):
    monkeypatch.setitem(table, "left", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setitem(reach.report, "left", None)
  monkeypatch.setitem(reach.q_cmd, "left", reach.q_cmd["left"].copy())

  def backed():
    reach.put("carry", pull={"verb": True, "t": 0.0, "start": np.zeros(3), "backing": True})
    reach._end("left", "out of reach", np.zeros(3), np.eye(3))
  for ends in (reach._stay, backed, lambda: reach._hold_as_read("left")):
    for pressing in (True, False):
      reach.hold_posture(-0.1, 0.4)
      reach.stand.posture[:], reach.waist_cmd = reach.stand.goal, np.zeros(1)
      reach.pressing = pressing
      ends()
      if pressing:
        assert tuple(reach.posture) == (-0.1, 0.4, 0.0) and reach._ramps_done()
      else:
        assert tuple(reach.posture) == read
  reach.hold_posture(-0.1, 0.4)
  reach.stand.posture[:], reach.pressing = (-0.05, 0.2), False
  monkeypatch.setattr(reach, "posture_now", lambda: np.array([-0.06, 0.21, 0.0]))
  reach._stay()                                   # ...one still coming, nothing pressing: as read
  assert tuple(reach.posture) == pytest.approx((-0.06, 0.21, 0.0), abs=1e-9)


def test_a_fall_clears_each_hands_own_press(reach, monkeypatch):
  """Kept, the first move after the get-up began its 3 s with nothing pressing."""
  reach.put("carry")
  reach.read(40.0)
  assert reach._press_own["left"] == 0.0
  monkeypatch.setattr(reach, "standing", False)
  reach._read_press(DT)
  assert reach._press_own == {"left": None, "right": None}


def test_the_other_hands_press_ends_no_move_but_the_body_stays_as_it_ends(reach, move, monkeypatch):
  """It waits 4 s for its posture and goes on by its arm alone, as with no bound; its arm
  is held at its hand's place, pressing on nothing."""
  for table in (reach.goal, reach.cmd):
    monkeypatch.setitem(table, "right", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setitem(reach.q_cmd, "right", reach.q_cmd["right"].copy())
  reach.put("hold", "right", verb=True)
  reach.force["right"] = np.array([0.0, 0.0, 40.0])
  reach.goal["left"].pos = np.array([0.0, 0.0, 0.5])
  held = move(0.0, 3.9)
  assert held > rc.PRESS_WAIT_S and reach.report["left"] is None and not reach.cmd["left"].pos.any()
  move(0.0, 0.5)
  assert reach.cmd["left"].pos[2] > 0.0
  reach._end("left", "out of reach", np.zeros(3), np.eye(3))
  assert reach.phase["left"] == "hold" and tuple(reach.posture) != (-0.1, 0.4, 0.0) and not reach._ramps_going()


def test_each_hands_own_press_begins_and_ends_a_tenth_after_its_reading(reach):
  reach.put("carry")
  reach.put("hold", "right")
  own = lambda: tuple(reach._press_own[s] is not None for s in ("left", "right"))   # noqa: E731
  reach.read(40.0, TICKS - 1)
  assert own() == (False, False)
  reach.read(40.0, 1)
  reach.read(40.0, side="right")
  assert own() == (True, True)
  reach.read(5.0, TICKS - 1)
  assert own() == (True, True)
  reach.read(5.0, 1)
  assert own() == (False, True) and reach.pressing


def test_an_open_hands_pull_over_under_a_held_trunk_is_held_as_it_was(reach, move):
  """`_end`: at its hand's place, its body's posture still asked -- a pull's
  push is what it was asked for."""
  reach.pulls["left"].update(peak=0.0, pull={
    "gripped": False, "went": 0.0, "last": np.zeros(3), "way": np.array([1.0, 0, 0]), "trail": [np.zeros(3)]})
  reach.read(40.0)
  assert reach.pressing
  reach._end("left", "held fast", np.zeros(3), np.eye(3))
  assert reach.phase["left"] == "hold" and tuple(reach.posture) == (-0.1, 0.4, 0.0)


def test_a_restart_keeps_the_seconds_a_moves_trunk_was_held(reach, move):
  held = move(40.0, 2.0)
  kept, own = json.loads(json.dumps(reach.kept_state())), dict(reach._press_own)
  move.begin()
  reach._press_own = {s: None for s in hm.SIDES}
  reach.restore_kept(kept)
  assert reach._press_own == own == {"left": 0.0, "right": None}
  held += move(40.0, 2.0)
  assert reach.report["left"] is not None and held == pytest.approx(rc.PRESS_WAIT_S, abs=1.5 * DT)


@pytest.mark.parametrize("why", ["the bound", "out of reach", "out of time", "arrived", "held back"])
def test_however_a_move_ends_under_a_held_trunk_its_arms_command_does_not_step(reach, move, why):
  """The arm is held where its drivers read it and the body where it has got
  to: solved from a body short of its posture, the cube's command jumped 0.46
  rad as its move ended and the hand read 329 N. A move whose trunk nothing
  holds is held at its hand's place, as before."""
  arm = reach.self_model.arm["left"]
  def end():
    if why == "the bound":
      move(40.0, 3.6)
    elif why == "out of time":
      reach.halt("left", why)
    else:
      reach._end("left", why, np.zeros(3), np.eye(3), at_goal=why in ("arrived", "held back"))
    assert reach.report["left"] is not None
  move(40.0, 0.5)
  if why == "held back":
    reach.goal["left"].pos[2] = reach.cmd["left"].pos[2] = 0.10     # its command got there, its hand not
  end()
  # ...and the next move sets off from where the hand is
  assert why in ("the bound", "out of time") or (reach.cmd["left"].pos == 0.0).all() and (reach.goal["left"].pos == 0.0).all()
  read, body = reach.sensed[arm].copy(), tuple(reach.posture)
  assert body == pytest.approx(tuple(reach.posture_now()), abs=0.02)
  for n in (40.0, 0.0):
    reach.force["left"] = np.array([0.0, 0.0, n])
    for _ in range(3 * TICKS):
      reach._update(DT)
      assert reach.q_cmd["left"] == pytest.approx(read, abs=1e-9)
  assert reach.phase["left"] == "blocked" and tuple(reach.posture) == body
  if why != "the bound":
    move.begin()
    move(5.0, 0.5)
    end()
    assert reach.phase["left"] == "hold" and tuple(reach.posture) != body


# ---- what the body does with it, and what a row says ---------------------------------------------


def test_the_loop_reads_the_press_off_its_senses_and_all_three_ramps_stand(reach, monkeypatch):
  """The wiring: the arms' loop turns the waist at the pace the press leaves,
  and the standing policy's height and pitch move at it (none)."""
  turned = []
  monkeypatch.setattr(reach, "_feel", lambda: None)
  monkeypatch.setattr(reach, "_held", lambda side, dt, h, r: 1.0)
  monkeypatch.setattr(reach, "_arm_at_cmd", lambda side: None)
  monkeypatch.setattr(reach, "_turn_waist", lambda dt, feed, pace=1.0: turned.append(pace))
  reach.put("carry")
  reach.force["left"] = np.array([0.0, 0.0, 30.0])
  for _ in range(TICKS):
    reach._update(DT)
  assert turned == [1.0] * (TICKS - 1) + [0.0]
  was = reach.stand.posture.copy()
  reach.stand.steps = 0
  reach.stand.step(reach.pace)
  assert (reach.stand.posture == was).all() and not reach.stand.settled


def test_a_row_counts_each_time_the_trunk_was_held_and_for_how_long(reach, body, monkeypatch):
  """One record a time, only where the trunk had somewhere to go; a body
  keeps them through its stand-ups (`Body.presses`), and a row says how many
  and how long (`attempts.held_still`)."""
  told = []
  monkeypatch.setattr(reach, "on_press", told.append)
  reach.put("carry")
  reach.read(40.0, TICKS + 4)
  reach.read(0.0)
  reach.read(55.0, TICKS + 9)
  assert [(p["side"], p["phase"], p["n"]) for p in told if p["s"]] == [("left", "carry", 40.0), ("left", "carry", 55.0)]
  assert at.held_still(told) == {"times": 2, "s": round((5 + TICKS - 1 + 10) * DT, 2), "untouched": 0, "gaveUp": 0,
                                 "pressS": round((5 + TICKS - 1 + 10) * DT, 2)}
  reach.read(0.0)
  reach.stand.posture[:] = reach.stand.goal
  reach.waist_cmd = np.array(reach.posture[2:], dtype=float)
  was = at.held_still(told)
  assert reach.read(40.0, 2 * TICKS) == 1.0       # ...in already: nothing held back, the press alone counted
  now = at.held_still(told)
  assert now == {**was, "pressS": round(was["pressS"] + (TICKS + 1) * DT, 2)}
  told[-1]["touched"] = False
  reach.hold_posture(-0.2, 0.6)
  reach.read(40.0, 1)                              # ...and held back from here, the same press
  assert at.held_still(told)["times"] == 3 and told[-1]["s"] == DT and "touched" not in told[-1]
  body.mission.presses.clear()
  body.mission._stood_up()
  body.mission.reach.on_press({"s": 0.25, "pressS": 0.4})
  assert at.held_still(body.presses) == {"times": 1, "s": 0.25, "untouched": 0, "gaveUp": 0, "pressS": 0.4}
  assert at.held_still(()) == {"times": 0, "s": 0, "untouched": 0, "gaveUp": 0, "pressS": 0}


def test_a_checks_row_and_a_jobs_row_say_how_often_the_trunk_was_held(monkeypatch):
  """`trunkHeld`, beside what the row said before."""
  from pluggybot.evaluation import hands_check as hc
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter(()))

  watched = []
  monkeypatch.setattr(hc.at, "PressTouch", lambda body, model, data: (model, data))

  def attempt(task, skill, n, **kw):
    list(skill(NS(trunk_waits=[{"t": 2.0, "s": 0.7, "rise": 0.7}],
                  toe_stops=[{"t": 3.0, "side": "left", "move": "carry", "room": 0.04, "out": 0.6}],
                  presses=[{"s": 0.4, "pressS": 0.5, "touched": True},
                           {"s": 1.1, "pressS": 1.1, "touched": False, "gaveUp": 1}],
                  step_hooks=watched, model="m", data="d", half_turns={}, full_outs={})))
    return {"run": {}}
  monkeypatch.setattr(hc.at, "attempt", attempt)
  row = hc.fly("door", 0)
  assert row["trunkHeld"] == {"times": 2, "s": 1.5, "untouched": 1, "gaveUp": 1, "pressS": 1.6}
  # ...and each of the other two holds' own, beside it
  assert row["trunkWaited"] == {"times": 1, "s": 0.7, "rise": 0.7, "at": [[2.0, 0.7]]}
  assert row["toesStopped"] == [[3.0, "left", "carry", 0.04, 0.6]]
  assert watched == [("m", "d")]


TOUCHES = """<mujoco><option gravity="0 0 0"/><worldbody>
  <geom name="wall" type="box" size="0.1 0.5 1" pos="{wall} 0 0"/>
  <body name="pluggybot"><freejoint/><geom type="sphere" size="0.01" mass="1"/>
    <body name="l"><joint name="left_shoulder_pitch"/><geom name="lg" type="box" size="0.05 0.05 0.05"/></body>
    <body name="r" pos="0 0.9 0"><joint name="right_shoulder_pitch"/><geom name="rg" type="box" size="0.05 0.05 0.05"/></body>
    <body name="leg" pos="0 0 {leg}"><joint/><geom type="box" size="0.05 0.05 0.05" mass="1"/></body>
  </body>
  <body name="cup" pos="{cup} 0 0"><freejoint/><geom name="cg" type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
</worldbody></mujoco>"""


@pytest.mark.parametrize("wall, cup, leg, touched", [
  (3.0, 5.0, -0.099, True),   # the hand on its own leg
  (0.149, 5.0, -0.5, True),        # the hand on the wall
  (3.0, 5.0, -0.5, False),         # on nothing
  (3.0, 0.099, -0.5, False),       # carrying the cup in free air
  (0.248, 0.099, -0.5, True)])     # ...and the cup on the wall
def test_a_hold_says_whether_that_arm_touched_anything_a_carried_thing_alone_not(wall, cup, leg, touched):
  """`PressTouch`, off the contact list: the arm of the record, a loose thing
  in it only where that meets something; the other arm's none of it, and a
  record that is over is left as it was."""
  m = mujoco.MjModel.from_xml_string(TOUCHES.format(wall=wall, cup=cup, leg=leg))
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  body = NS(handle=FIRST, presses=[])
  watch = at.PressTouch(body, m, d)
  watch()
  body.presses.append({"t": 0.0, "side": "left", "s": 0.1})
  watch()
  assert body.presses[0]["touched"] is touched
  body.presses.append({"t": 0.0, "side": "right", "s": 0.1})
  watch()
  assert body.presses[1]["touched"] is False
  body.presses.append({"t": -1.0, "side": "left", "s": 0.1})
  watch()
  assert "touched" not in body.presses[2]


# ---- what a move that ends under it says ---------------------------------------------------------


def test_a_move_ended_with_its_trunk_held_back_is_marked_and_one_whose_trunk_came_is_not(reach, monkeypatch):
  """`_end`'s `stilled`: held during the move and still not come -- never a
  trunk that came to its posture, nor one never held."""
  def ended(n, come):
    reach.hold_posture(-0.1, 0.4)
    reach.stand.posture[:] = 0.0
    reach.put("carry", pull={"t": 1.0, "start": np.zeros(3)})
    reach.read(n)
    if come:
      reach.stand.posture[:] = reach.stand.goal
      reach.waist_cmd = np.array(reach.posture[2:], dtype=float)
    reach._end("left", "out of reach", np.zeros(3), np.eye(3))
    said = reach.report["left"]
    reach.read(0.0, 3 * TICKS)
    return said.get("stilled", False)
  for table, value in ((reach.goal, rc.HandGoal(np.zeros(3), np.eye(3))), (reach.cmd, rc.HandGoal(np.zeros(3), np.eye(3)))):
    monkeypatch.setitem(table, "left", value)
  monkeypatch.setitem(reach.report, "left", None)
  assert ended(40.0, come=False)
  assert not ended(40.0, come=True)
  assert not ended(5.0, come=False)


@pytest.mark.parametrize("stilled, says", [
  (True, "your left hand stopped 4.4 cm short of it, by its own reading"),
  (False, "your left hand could reach no further that way from any posture you hold")])
def test_a_move_out_of_reach_never_says_no_posture_reaches_where_its_trunk_was_held_back(stilled, says):
  """The posture it was on its way to was never tried: today's answer for a
  hand held back, true there; a trunk that came keeps the other."""
  class Held(StubBody):
    def move_hand_routine(self, side, pos, **kw):
      return {"why": "out of reach", "seconds": 0.5, "moved": 0.0, "shortM": 0.044, "dx": 0.0,
              "dy": 0.0, "dz": 0.0, **({"stilled": True} if stilled else {})}
      yield
  src = 'def a():\n    reach("left", 0.3, 0.2, 0.9)\n    move_hand("left", 0.35, 0.2, 0.9)\n'
  step = _fly(src, Held(*_bare()))["steps"][-1]
  assert not step["ok"] and step["reason"] == says


# ---- where it meets the trunk's own wait (`TRUNK_HELD_RAD`) and the toes' end (`TOES_ROOM_M`) ----


@pytest.fixture
def held_down(reach, monkeypatch):
  """The robot coming up out of a bow, its trunk 0.4 rad deeper than the pitch
  it is held at; every record of either hold in `told`."""
  for name, value in (("_held_down", 0.0), ("trunk_held", False), ("_held_told", None)):
    monkeypatch.setattr(reach, name, value)
  reach.hold_posture(0.0, 0.0)
  reach.stand.posture[:] = -0.10, 0.60
  monkeypatch.setattr(reach, "posture_now", lambda: np.array([-0.10, reach.held_pitch() + 0.4, 0.0]))
  told = {"press": [], "trunk": []}
  monkeypatch.setattr(reach, "on_press", told["press"].append)
  monkeypatch.setattr(reach, "on_trunk_held", told["trunk"].append)
  yield told
  reach.stand.posture[:] = 0.0


def test_a_tick_a_press_holds_is_none_of_a_held_down_trunks_ten_seconds(reach, held_down):
  """Both true at once, the press alone holds and is counted; over, the
  trunk's wait goes on from where it was, a time of its own."""
  reach.put("carry")
  assert reach.read(40.0, TICKS - 1) == 0.0 and reach.trunk_held        # ...not yet a press
  spent = reach._held_down
  assert spent == pytest.approx((TICKS - 1) * DT)
  assert reach.read(40.0, 50) == 0.0 and not reach.trunk_held
  assert reach._held_down == spent and at.held_still(held_down["press"])["s"] == pytest.approx(50 * DT)
  assert reach.read(0.0, TICKS + 4) == 0.0 and reach.trunk_held and not reach.pressing
  assert reach._held_down == pytest.approx(spent + 5 * DT)
  assert [w["s"] for w in held_down["trunk"]] == pytest.approx([spent, 5 * DT])


def test_a_hand_at_its_pre_grasp_waits_out_either_hold_and_not_the_balances(reach, held_down):
  """Either one's pace of none read as the balance's, the hand went in from a
  posture that had not come."""
  reach.read(0.0, 1)
  assert reach.trunk_held and not reach._ramps_done()
  reach.put("carry")
  reach.read(40.0)
  assert reach.pressing and not reach.trunk_held and not reach._ramps_done()
  reach.pressing, reach.pace = False, 0.0
  assert reach._ramps_done()


@pytest.fixture
def toes(reach, move, monkeypatch):
  """`move`'s carry, its trunk held for a press and its body on its toes."""
  told = []
  monkeypatch.setattr(reach, "on_toe_stop", told.append)
  move(40.0, 0.5)
  reach.pulls["left"].update(inward=False, toes=[1.0, 0.02])
  monkeypatch.setattr(reach, "_own_room", lambda side: 0.02)
  return told


def test_a_move_its_toes_end_under_a_press_holds_its_arm_as_read_and_its_body(reach, move, toes):
  """The body held first, its trunk read as come, and the pressing arm was
  solved again for its hand's place; and what is said of it is that it
  stopped short, for a posture it was never let come to."""
  arm = reach.self_model.arm["left"]
  move(40.0, DT)
  assert len(toes) == 1 and reach.report["left"]["toes"] and reach.report["left"]["stilled"]
  read, body = reach.sensed[arm].copy(), tuple(reach.posture)
  assert reach.phase["left"] == "blocked" and not reach._ramps_going()
  for n in (40.0, 0.0):
    reach.force["left"] = np.array([0.0, 0.0, n])
    for _ in range(3 * TICKS):
      reach._update(DT)
      assert reach.q_cmd["left"] == pytest.approx(read, abs=1e-9)
  assert tuple(reach.posture) == body


def _in_and_short(reach, monkeypatch, off=0.1):
  """The ramps in, the body read `off` rad short of its posture."""
  reach.trim[:] = 0.0
  reach.stand.goal = np.array(reach.posture[:2])
  reach.stand.posture = np.array(reach.posture[:2])
  body = np.array(reach.posture) - (0.0, off, 0.0)
  monkeypatch.setattr(reach, "posture_now", lambda: body)


def test_a_body_its_toes_stopped_short_under_a_press_is_not_trimmed_on_into_it(reach, move, toes, monkeypatch):
  """Its ramps in, nothing was asked it, and the trim wound up to its limit
  against what the hand pressed: a bench's body went over backward (#837). It
  goes on once the press is over; and a stop that is no toes end asks
  nothing, as before (`halt`, `_end` alone)."""
  _in_and_short(reach, monkeypatch)
  move(40.0, DT)
  told = reach._press_told
  assert reach.report["left"]["toes"] and reach.stayed and "stilled" not in reach.report["left"]
  assert toes[0]["press"] == [40.0, True, 0.0, 0.1]
  asked, trim = reach.stand.goal.copy(), reach.trim.copy()

  def on(n, s):
    reach.force["left"] = np.array([0.0, 0.0, n])
    for _ in range(round(s / DT)):
      reach._update(DT)
  on(40.0, 1.0)
  assert (reach.stand.goal == asked).all() and (reach.trim == trim).all()
  assert at.held_still([told])["short"] == [1, pytest.approx(abs(trim[1]), abs=1e-3)]
  on(0.0, 1.0)
  assert not reach.stayed and not reach.pressing


@pytest.mark.parametrize("bow", ((-0.1, 0.4), (0.0, 0.0)), ids=("the stand kept for the arm", "the stand asked again"))
def test_a_press_over_on_a_way_home_leaves_the_stand_it_asked(reach, move, toes, monkeypatch, bow):
  """A press that ended with the hand on its way home asked the posture the
  body had got to over the stand that way had kept for its arm (`stand_home`),
  or had asked again as the posture it stayed in: the withdraw ended bowed and
  said "home" (the join's second review)."""
  reach.hold_posture(*bow)
  _in_and_short(reach, monkeypatch)
  move(40.0, DT)
  assert reach.report["left"]["toes"] and reach.stayed, "the premise"
  monkeypatch.setattr(reach, "stand_home", False)
  monkeypatch.setattr(reach, "way_home", lambda side: [reach.rest[side]])
  monkeypatch.setattr(reach, "_ahead", lambda side: False)
  reach._go_home("left")
  waits, asked = any(bow), tuple(reach.posture)
  assert reach.stayed and reach.stand_home == waits and asked == (*bow, 0.0), "the premise"
  reach.read(0.0, 3 * TICKS)
  assert not reach.pressing and not reach.stayed
  assert reach.stand_home == waits and tuple(reach.posture) == asked


def test_a_gripped_pull_over_under_the_other_hands_press_stops_no_trim_with_the_ramps_in(reach, monkeypatch):
  """The narrow form (`_stay`): a toes end alone stops the trim of a body
  whose ramps are in."""
  monkeypatch.setattr(reach, "_room", lambda held, dt: (0.10, 0.10))
  for table in (reach.goal, reach.cmd):
    monkeypatch.setitem(table, "left", rc.HandGoal(np.zeros(3), np.eye(3)))
  monkeypatch.setitem(reach.report, "left", None)
  monkeypatch.setattr(reach, "_on_stops", lambda side: [])
  _in_and_short(reach, monkeypatch)
  reach.put("carry", held=True, pull={
    "verb": True, "t": 1.0, "start": np.zeros(3), "peak": 0.0, "slowed": True,
    "pull": {"gripped": True, "went": 0.0, "last": np.zeros(3), "way": np.array([1.0, 0, 0]),
             "trail": [np.zeros(3)]}})
  reach.put("hold", "right")
  reach.read(40.0, side="right")
  asked = tuple(reach.posture)
  assert reach.pressing and reach.tied["left"] and not reach._ramps_going(), "the premise"
  reach._end("left", "held fast", np.zeros(3), np.eye(3))
  assert not reach.stayed and tuple(reach.posture) == asked


@pytest.mark.parametrize("stop", ("halt", "end"))
def test_a_stop_that_is_no_toes_end_leaves_a_posture_that_is_in_to_its_trim(reach, move, monkeypatch, stop):
  """...and a row says how far the trim then wound (`trunkHeld`'s `short`)."""
  monkeypatch.setattr(reach, "trim", np.zeros(2))
  move(40.0, 0.5)
  _in_and_short(reach, monkeypatch)
  asked = tuple(reach.posture)
  reach.halt("left", "x") if stop == "halt" else reach._end("left", "out of reach", np.zeros(3), np.eye(3))
  assert reach.pressing and not reach.stayed and tuple(reach.posture) == asked
  for _ in range(round(1.0 / DT)):
    reach._update(DT)
    reach.stand.posture = reach.stand.goal.copy()
  assert reach.trim[1] > 0.05
  assert at.held_still([reach._press_told])["short"] == [1, pytest.approx(reach.trim[1], abs=2e-3)]


def test_a_move_due_to_end_by_its_toes_and_by_the_bound_is_its_toes(reach, move, toes, monkeypatch):
  told = reach._press_told
  reach.pulls["left"]["stillS"] = rc.PRESS_WAIT_S - DT
  move(40.0, DT)
  assert len(toes) == 1 and reach.report["left"]["toes"] and "gaveUp" not in told
