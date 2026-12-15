"""The humanoid behind `Body` (issue #507, stages 3 and 4): every member
answered as `Body` declares it, the one place a body is chosen choosing it,
and its hands' members flown -- the chest's knob found by its tag, reached
and gripped, the grip judged by the gripper's own reading and graded
against the truth by us. Each as cheap as it fails for the right reason;
SimNotes, "The humanoid behind Body", has the design."""

import inspect
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from pluggybot.body import Body, body_for
from pluggybot.humanoid import model as hm

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def floor_body():
  from pluggybot.humanoid.body import HumanoidBody
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  assert isinstance(body, HumanoidBody)
  return body


def test_the_humanoid_answers_every_body_member_as_body_declares_it(floor_body):
  """No member left abstract, and every one takes what `Body` says it takes:
  the loop calls them by `Body`'s signatures."""
  assert not type(floor_body).__abstractmethods__
  for name, member in vars(Body).items():
    if name.startswith("_") or not getattr(member, "__isabstractmethod__", False):
      continue
    if isinstance(member, property):
      getattr(floor_body, name)
      continue
    want = list(inspect.signature(member).parameters)
    have = list(inspect.signature(getattr(type(floor_body), name)).parameters)
    assert want == have, (name, want, have)


def test_a_world_with_no_humanoid_is_refused_a_body():
  """The humanoid is the one body `body_for` builds (the quadruped left in
  #559): a world with none under this robot's names is refused one."""
  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>')
  with pytest.raises(ValueError, match="no body under"):
    body_for(model, mujoco.MjData(model))


def test_the_humanoid_finds_reaches_and_grips_the_chests_knob_through_body():
  """The `demo` scene's set-out, every act a `Body` member: the knob found
  by its tag in the colour imager (within a centimetre of where it truly
  is), reached with the fingers tilted down onto it, the gripper shut --
  HELD by the gripper's own reading, and the pads truly on the knob (our
  grading), still holding it after a hold. MuJoCo's, in the house's own
  light."""
  sys.path.insert(0, str(ROOT / "scripts"))
  import humanoid_spike as sp
  model, data, body = sp.demo_world()
  records = []
  try:
    for _ in sp.demo_scene(body, model, data, records):
      pass
  finally:
    body.close()
  rec = records[0]
  assert rec["seen_off_m"] < 0.01, rec
  assert rec["reached"] and rec["held"] and rec["pads"] and rec["still_pads"], rec
  # ...and let go, its arm home by its drivers (#539: the walk home stepped
  # and arrived, never only begun)
  assert rec["released"] == "home", rec
  assert not rec["fell"]


def _floor():
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return model, data


class _Sent:
  """A reach that only says where its hand is: sent, the hand goes to
  `end` and stays there. `done` is `Reach.done`'s."""

  def __init__(self, end: str):
    self.end = end
    self.phase = {s: "rest" for s in hm.SIDES}
    self.grippers = {}
    # ...and no hand's grip keeping the body in its posture (#719), nor a
    # hand closed on what a pull pulls (#763)
    self.kept_by = {s: None for s in hm.SIDES}
    self.pace = 1.0

  def reach(self, side, goal, approach=None, postures=None, flip=True, refuse=True,
            verb=False) -> bool:
    self.phase[side] = self.end
    return True

  def done(self, side) -> bool:
    return self.phase[side] in ("hold", "rest", "blocked")

  def keep(self, side, verb=False):
    """No other hand holds anything (#719)."""
    return None

  def keeps(self, side, verb=False):
    return None

  def step(self) -> None:
    pass

  def held_pitch(self) -> float:
    return 0.0


class _Rising:
  """A get-up that stands the body after `n` steps, whatever it does."""

  def __init__(self, n: int):
    self.n, self.steps = n, 0

  def begin(self) -> None:
    pass

  def step(self) -> None:
    self.steps += 1

  @property
  def stood(self) -> bool:
    return self.steps >= self.n


def test_a_reach_says_true_only_of_a_hand_holding_there():
  """`Reach.done` is not arrival (#520): it is also a hand stopped on its
  way (`blocked`: out of reach of the posture truly held, or pushing on
  something) -- the floor's reach stopped 6 cm short of it and said True."""
  for end, said in (("hold", True), ("blocked", False)):
    body = body_for(*_floor())
    body.mission.reach = _Sent(end)
    assert body.run(body.reach_routine("left", (0.4, 0.2, 0.9))) is said, end


def test_a_reach_a_fall_let_go_of_never_arrived():
  """A fall's get-up lets go of the reach, and its stand-up builds a fresh
  one whose hands hang -- which `Reach.done` counts: the reach said True
  (#520). It ends at the fall, False; the next routine waits out the
  get-up."""
  body = body_for(*_floor())
  m = body.mission
  m.reach, m.getup = _Sent("move"), _Rising(50)
  falls = iter([True])
  m.fall.falling = lambda data, pitch=0.0: next(falls, False)
  assert body.run(body.reach_routine("left", (0.4, 0.2, 0.9))) is False
  assert m.falls == 1 and m.legs == "getup"


def test_a_ramp_a_fall_let_go_of_ends_there():
  """A fall lets go of the arm: ramped on through the get-up, `move` wrote
  its target into the stand-up's fresh reach, driving an arm whose phase
  says it hangs -- which a walk's hand-over reads as home (#520)."""
  body = body_for(*_floor())
  m = body.mission
  m.getup = _Rising(50)
  falls = iter([True])
  m.fall.falling = lambda data, pitch=0.0: next(falls, False)
  body.run(body.ramp_routine(body.actuator("left_elbow"), 1.5, 1.0))
  assert m.legs == "getup", "the ramp ran on past the fall"
  body.run(m._getup_routine())
  assert np.allclose(m.reach.q_to["left"], m.reach.rest["left"])


class _Swinging(_Rising):
  """A get-up that swings one leg's hip forward as it rises, `n` steps, the
  other's knee folded up out of the way, and stands that way: the foot it
  stands on moves under its pelvis, as a real get-up's feet do."""

  def __init__(self, n: int, data, hip: int, knee: int):
    super().__init__(n)
    self.d, self.hip, self.knee = data, hip, knee

  def step(self) -> None:
    super().step()
    k = min(1.0, self.steps / self.n)
    self.d.qpos[self.hip], self.d.qpos[self.knee] = -0.5 * k, 1.2 * k


def test_a_get_up_walks_no_belief():
  """#572: the odometry stepped while the get-up had the legs, following a
  tumbling body's feet -- a fall walked the belief 1.7-2.1 m in flights and
  Luca's 3.7 m live, past the wide search's 2 m. It is held through the
  get-up, and stood, it counts from the foot it stands on then: the foot it
  stood on before the fall counted the whole get-up's move at once."""
  model, data = _floor()
  body = body_for(model, data)
  m = body.mission
  body.run(body.settle_routine(model.opt.timestep * 3 * m._odo_every))
  planted, other = hm.SIDES[m.odo.foot], hm.SIDES[1 - m.odo.foot]
  adr = lambda name: model.jnt_qposadr[model.joint(name).id]  # noqa: E731
  m.getup = _Swinging(300, data, adr(f"{planted}_hip_pitch"), adr(f"{other}_knee"))
  falls = iter([True])
  m.fall.falling = lambda data, pitch=0.0: next(falls, False)
  body.run(body.settle_routine(model.opt.timestep * m._fall_every))  # the watch takes a fall
  assert m.legs == "getup"
  before = (m.odo.x, m.odo.y)
  body.run(m._getup_routine())                              # ...and it stands
  assert m.legs == "stand"
  assert (m.odo.x, m.odo.y) == before, "the get-up walked the belief"
  body.run(body.settle_routine(model.opt.timestep * m._odo_every))
  assert math.hypot(m.odo.x - before[0], m.odo.y - before[1]) < 0.05, \
    "stood, it counted the get-up's move off the foot it stood on before"


def _opened(grippers: dict) -> dict:
  """The body's grippers, each opened -- a release first opens one that is
  not (#669) -- for a test of what comes after."""
  for g in grippers.values():
    g.open()
  return grippers


class _Homing:
  """A reach whose arm its drivers read home `n` steps after it is sent,
  its phase saying it hangs from the first: as the walk home's did as it
  began (#539) -- its grippers the body's own, and each hand sent home said
  in `log` beside the sim time `at` gives."""

  def __init__(self, n: int, grippers: dict, log=None, at=None, on_step=None):
    self.n, self.steps, self.sent = n, 0, False
    self.phase = {s: "rest" for s in hm.SIDES}
    self.grippers, self.log, self.at, self.on_step = grippers, log, at, on_step
    #: ...and what a walk carries (#682): none, until `carry_q` says
    self.carry_q = {s: None for s in hm.SIDES}
    #: ...its posture the stand's (#693: off it, the stand may wait for home)
    self.posture = np.zeros(3)
    #: ...and no way home its drivers read held (#693's family): home or not
    self.homing = {s: False for s in hm.SIDES}
    #: ...nor a hand closed on what a pull pulls (#763)
    self.pace = 1.0

  def carried(self, side) -> bool:
    return self.phase[side] == "carried" and self.carry_q[side] is not None

  def held(self, side) -> bool:
    return False

  def home_over(self, side) -> bool:
    return not (self.homing[side] and self.phase[side] == "rest")

  def drawing(self, side) -> bool:
    # ...nor an arm on its way to a rest it was drawn in to (#798)
    return False

  def drop_carry(self, side) -> None:
    self.carry_q[side] = None

  def carry_pose(self, side):
    return np.array([0.15, 0.25, 0.0, 2.0, -1.0, -1.0])

  def retreat(self, side, approach=None, watch=False) -> None:
    self.sent, self.steps = True, 0
    #: ...and whether each way home was a walk's hand-over's, watched for a
    #: shove (#693's live family, `Reach.retreat(watch=)`)
    self.watched = dict(getattr(self, "watched", {}), **{side: watch})
    if self.log is not None:
      self.log.append(("retreat", side, self.at()))

  def home(self, side) -> bool:
    return self.sent and self.steps >= self.n

  def _posture_held(self) -> bool:
    return True

  def step(self) -> None:
    self.steps += 1
    if self.on_step is not None:
      self.on_step(self.steps)

  def hold_waist(self) -> None:
    pass

  def held_pitch(self) -> float:
    return 0.0


class _Out(_Homing):
  """...one whose `out` hands are out (holding), each sent home at once:
  for a walk's hand-over (`to_walk_routine`) -- and each lifted by a pull a
  step long, its end what `lifts` says (#682: "distance", else held fast; a
  whole report where its rise matters, #806)."""

  def __init__(self, grippers: dict, out, log, at, lifts=None):
    super().__init__(0, grippers, log, at)
    self.phase = {s: "hold" if s in out else "rest" for s in hm.SIDES}
    self.lifts, self.report = dict(lifts or {}), {s: None for s in hm.SIDES}

  def out(self, side) -> bool:
    return self.phase[side] == "hold"

  def pull(self, side, way, force, distance_m, speed=None, give=True, verb=False) -> bool:
    self.log.append(("lift", side, self.at()))
    self.phase[side], self.report[side] = "carry", None
    return True

  def step(self) -> None:
    super().step()
    for s in hm.SIDES:
      if self.phase[s] == "carry":
        self.phase[s] = "hold"
        end = self.lifts.get(s, "distance")
        self.report[s] = dict(end) if isinstance(end, dict) else {"why": end}

  def retreat(self, side, approach=None, watch=False) -> None:
    super().retreat(side, approach, watch)
    self.phase[side] = "rest" if self.carry_q[side] is None else "carried"

  def hold_posture(self, height, pitch) -> None:
    pass

  def waist_home(self) -> bool:
    return True


def test_a_release_waits_until_its_drivers_read_the_arm_home(monkeypatch):
  """#539: it returned the moment the walk home began -- the phase already
  the rest's -- and the procedure's next verb, or the grader's hold, began
  with the arm seconds from home. It says "home" once the arm is; "held"
  where it is not by `RELEASE_S`; "fell" at a fall."""
  from pluggybot.humanoid import body as hb
  body = body_for(*_floor())
  m = body.mission
  m.reach = _Homing(300, _opened(m.reach.grippers))
  assert body.run(body.release_routine("left")) == "home" and m.reach.steps >= 300
  monkeypatch.setattr(hb, "RELEASE_S", 0.1)
  m.reach = _Homing(10 ** 6, _opened(m.reach.grippers))
  assert body.run(body.release_routine("left")) == "held"
  m.reach, m.getup = _Homing(10 ** 6, _opened(m.reach.grippers)), _Rising(10 ** 6)
  falls = iter([True])
  m.fall.falling = lambda data, pitch=0.0: next(falls, False)
  t0 = float(body.data.time)
  assert body.run(body.release_routine("left")) == "fell"
  assert float(body.data.time) - t0 < 0.1, "a fall ends it at once"


class _HeldHome(_Homing):
  """...one whose way home its drivers read held `n` steps after it is sent
  (`Reach.held`): never home, and pressing on nothing from then (#693's
  family)."""

  def home(self, side) -> bool:
    return False

  def held(self, side) -> bool:
    return self.sent and self.steps >= self.n


def test_a_release_whose_arm_is_held_ends_there_never_waits_out_its_time(monkeypatch):
  """#693's live family (drawer_g22 at draw 366, flown on 73f8daf): a
  withdraw waited `RELEASE_S` (15 s) for an arm its way home had brought down
  on the counter's top, and 12 s into it the robot went over backward. Held
  -- its drivers reading it off its rest with the rest commanded
  (`Reach.HELD_S`) -- it says "held" there."""
  from pluggybot.humanoid import body as hb
  body = body_for(*_floor())
  m = body.mission
  m.reach = _HeldHome(100, _opened(m.reach.grippers))
  t0 = float(body.data.time)
  assert body.run(body.release_routine("left")) == "held"
  assert float(body.data.time) - t0 < hb.RELEASE_S / 4, "it waited out its time"


class _HomingOut(_Out):
  """...one whose hands, sent home, are over their way home by their
  drivers only `n` steps after their command reached the rest (`homing`)."""

  def __init__(self, grippers, out, log, at, n):
    super().__init__(grippers, out, log, at)
    self.n_home, self.since = n, {}

  def retreat(self, side, approach=None, watch=False) -> None:
    super().retreat(side, approach, watch)
    self.homing[side], self.since[side] = True, self.steps

  def step(self) -> None:
    super().step()
    for s, at in list(self.since.items()):
      if self.steps - at >= self.n_home:
        self.homing[s] = False
        del self.since[s]


def test_a_walk_takes_the_legs_only_once_every_way_home_is_over_by_its_drivers(monkeypatch):
  """#693's live family (drawer_g20 at t_0339, flown on 73f8daf): a walk's
  hand-over handed the legs to the walker once each arm's COMMAND read its
  rest, and walked a jaw its way home had brought down on the counter's top.
  It waits until each way home is over by its drivers (`Reach.homing`: home,
  or held where something holds it, `HELD_S` at most after its command
  reached the rest)."""
  body = body_for(*_floor())
  m = body.mission
  log = []
  m.reach = _HomingOut(_opened(m.reach.grippers), ("left",), log,
                       lambda: float(body.data.time), n=300)
  body.run(m.to_walk_routine())
  assert m.legs == "walk"
  assert not m.reach.homing["left"] and m.reach.steps >= 300, \
    "the walk took the legs while the arm's way home was not over"


def test_a_walk_takes_the_legs_with_an_arm_held_as_it_is(monkeypatch):
  """...and an arm left held (`Reach.held`, phase "held") ends the wait:
  the walk goes with it as it is held -- waited on as an arm still out, a
  walk would wait for good."""
  body = body_for(*_floor())
  m = body.mission
  log = []
  m.reach = _Out(_opened(m.reach.grippers), (), log, lambda: float(body.data.time))
  m.reach.phase["left"] = "held"

  def bounded(steps):
    if steps > 5000:
      raise AssertionError("the walk's hand-over waited on an arm left held")
  m.reach.on_step = bounded
  m.reach.retreat = lambda side, approach=None, watch=False: None
  body.run(m.to_walk_routine())
  assert m.legs == "walk"


def test_a_walks_hand_over_takes_home_the_waist_an_arm_left_held_kept_turned(monkeypatch):
  """#785's option 1 keeps the waist where the posture has it in the stand an
  arm left held asks (`Reach._stand_at_ease`); a walk's hand-over waits for the
  waist to read home, which neither the walker nor the get-up knows -- sent
  home again there and held again at once (another robot by), nothing asked
  it home, and the hand-over waited for good (#693's leftover (a), review
  round 2: a charge's walk never began). Every arm at ease, its way home over,
  the hand-over asks the waist home itself."""
  body = body_for(*_floor())
  m = body.mission
  log = []
  m.reach = _Out(_opened(m.reach.grippers), (), log, lambda: float(body.data.time))
  m.reach.phase["left"] = "held"
  m.reach.posture = np.array([0.0, 0.0, 0.5])
  asked = []

  def hold_posture(height, pitch, waist=0.0):
    asked.append((height, pitch, waist))
    m.reach.posture = np.array([height, pitch, waist])
  m.reach.hold_posture = hold_posture
  m.reach.waist_home = lambda: not m.reach.posture[2:].any()

  def held_again(side, approach=None, watch=False):
    # ...its way home held at once, as with another robot by, and the stand it
    # asks keeping the waist (`_stand_at_ease`, #785's option 1)
    m.reach.phase[side] = "held"
    hold_posture(0.0, 0.0, float(m.reach.posture[2]))
  m.reach.retreat = held_again

  def bounded(steps):
    if steps > 5000:
      raise AssertionError("the walk's hand-over waited on a waist an arm left held kept turned")
  m.reach.on_step = bounded
  body.run(m.to_walk_routine())
  assert m.legs == "walk" and not m.reach.posture.any()
  assert asked[-1] == (0.0, 0.0, 0.0), asked


@pytest.mark.parametrize("stuck", ["waist", "settle"])
def test_a_walks_hand_over_waits_on_the_waist_no_longer_than_on_its_posture(stuck, monkeypatch):
  """...and that wait has a budget (#693's leftover (a), round 2, reviews
  1 and 2: every terminal loop has one): a waist its driver never reads home
  -- an arm held against something turning it back -- or a stand whose
  settle never holds keeps the hand-over `STAND_BACK_S` at most once every
  arm is at ease and its way home over, then the posture's own wait, and the
  walker takes the legs with the waist commanded home; unbounded, a charge's
  walk would never begin."""
  from pluggybot.humanoid import mission as hmi
  body = body_for(*_floor())
  m = body.mission
  if stuck == "settle":
    monkeypatch.setattr(type(m.stand), "settled", property(lambda self: False))
  m.reach = _Out(_opened(m.reach.grippers), (), [], lambda: float(body.data.time))
  m.reach.phase["left"] = "held"
  m.reach.posture = np.array([0.0, 0.0, 0.5])

  def hold_posture(height, pitch, waist=0.0):
    m.reach.posture = np.array([height, pitch, waist])
  m.reach.hold_posture = hold_posture
  m.reach.waist_home = (lambda: False) if stuck == "waist" else (lambda: not m.reach.posture[2:].any())
  most = int(round((hmi.STAND_BACK_S + 1.0) / m.model.opt.timestep))

  def bounded(steps):
    if steps > most:
      raise AssertionError(f"the walk's hand-over waited for good ({stuck})")
  m.reach.on_step = bounded
  t0 = float(body.data.time)
  body.run(m.to_walk_routine())
  assert m.legs == "walk" and not m.reach.posture.any()
  assert float(body.data.time) - t0 >= hmi.STAND_BACK_S - 1e-9, "no wait for the waist at all"


def test_a_get_up_in_the_hand_overs_wait_spends_none_of_its_budget(monkeypatch):
  """...and that budget counts only while the get-up does not have the legs
  (`loop-compose`'s review): a fall in the wait, its reach's phases unread
  while the get-up stands it, spent the budget inside a get-up longer than
  `STAND_BACK_S`; the wait ended there, and the walker took the legs the step
  the get-up stood, the stand never waited on. Counted afresh from the
  stand, the walker takes them only after the wait and the posture's own, as
  before the budget."""
  from pluggybot.humanoid import mission as hmi
  body = body_for(*_floor())
  m = body.mission
  monkeypatch.setattr(type(m.stand), "settled", property(lambda self: False))
  m.reach = _Out(_opened(m.reach.grippers), (), [], lambda: float(body.data.time))
  m.getup = _Rising(int(round((hmi.STAND_BACK_S + 1.0) / m.model.opt.timestep)))
  falls = iter([False] * 20 + [True])
  m.fall.falling = lambda data, pitch=0.0: next(falls, False)
  stood, real = [], m._stood_up

  def stood_up():
    stood.append(float(body.data.time))
    real()
  m._stood_up = stood_up
  body.run(m.to_walk_routine())
  assert m.falls == 1 and len(stood) == 1 and m.legs == "walk"
  assert float(body.data.time) - stood[0] >= hmi.STAND_BACK_S - 1e-9, (
    "the walker took the legs as the get-up stood")


def test_a_walks_hand_over_has_its_ways_home_watched_for_a_shove_and_a_withdraw_never():
  """#693's live family: the 11-18 wake's falls in a `step` right after a pull
  toward the body came in the walk's hand-over, whose way home is held where
  what its arm reads would tip the body away from the hand (`Reach._shoved`)
  -- sent home watched (`retreat(watch=True)`) -- and a withdraw's never,
  its word the arm's: held there, a reference's withdraw read "held" and its
  run ended with the door 28 deg open, where it went on to 94 (the bar's
  door 112)."""
  body = body_for(*_floor())
  m = body.mission
  log = []
  m.reach = _Out(_opened(m.reach.grippers), ("left",), log, lambda: float(body.data.time))
  body.run(m.to_walk_routine())
  assert m.legs == "walk" and m.reach.watched == {"left": True}
  body = body_for(*_floor())
  m = body.mission
  m.reach = _Homing(30, _opened(m.reach.grippers))
  m.reach.phase["left"] = "hold"
  assert body.run(body.release_routine("left")) == "home"
  assert m.reach.watched == {"left": False}


def test_a_walks_hand_over_watches_a_way_home_still_to_be_read_home_at_its_rest():
  """Review 3: the hand-over sent home only the arms not at their rest, so one
  whose rest was commanded and not yet read home (`homing`) -- a way home
  under way that the rule covers -- kept the watch of whoever began it."""
  body = body_for(*_floor())
  m = body.mission
  log = []
  m.reach = _Out(_opened(m.reach.grippers), (), log, lambda: float(body.data.time))
  m.reach.homing["right"] = True

  def over(steps):
    if steps >= 5:
      m.reach.homing["right"] = False
  m.reach.on_step = over
  body.run(m.to_walk_routine())
  assert m.legs == "walk" and m.reach.watched == {"right": True}


def test_a_get_ups_stand_is_read_a_step_before_any_fall_after_it():
  """The step a get-up stands the body counts no fall, whatever the fall
  watch would read: its branch returns before the watch is asked, so the
  lifecycle's hooks read every stand as "standing" before a second fall can
  be counted -- the premise of a told fall's stand line (#793) and of #707's
  rows, which `_fall_read` would otherwise close "stood" unseen."""
  body = body_for(*_floor())
  m = body.mission
  # ...its stand-up in a step whose number the fall watch is read on, were it
  m.reach, m.getup = _Homing(0, _opened(m.reach.grippers)), _Rising(m._fall_every + 1)
  m.fall.falling = lambda data, pitch=0.0: True          # ...it would fall again at once
  m._fell()
  seen = []
  body.step_hooks.append(lambda: seen.append((m.legs, m.falls)))
  body.run(body.hold_routine(0.3))
  first = {}
  for i, (_, f) in enumerate(seen):
    first.setdefault(f, i)
  assert len(first) > 1, "the watch, read again in the stand, counts the next fall"
  for f in sorted(first)[:-1]:
    assert any(legs != "getup" for legs, _ in seen[first[f]:first[f + 1]]), (
      f"fall {f}'s stand never read before fall {f + 1}")


def test_a_release_begun_in_a_get_up_waits_it_out_then_comes_home(monkeypatch):
  """Every hand routine waits out a get-up under way first: begun in one, a
  release spent its `RELEASE_S` on the arm the fall had let go of, and said
  "held" of an arm the stand-up's fresh reach hung at home."""
  from pluggybot.humanoid import body as hb
  monkeypatch.setattr(hb, "RELEASE_S", 0.1)
  body = body_for(*_floor())
  m = body.mission
  m.reach, m.getup = _Homing(10 ** 6, _opened(m.reach.grippers)), _Rising(200)
  m._fell()
  assert body.run(body.release_routine("left")) == "home"
  assert m.legs == "stand"


def test_a_fall_while_the_posture_comes_back_is_a_fall():
  """A release waits for its posture to come back to the stand: a fall then
  said "held" -- the stand-up's fresh reach read nothing yet -- not "fell";
  and it ends there, never waiting on a posture the get-up has taken."""
  body = body_for(*_floor())
  m = body.mission
  m.reach, m.getup = _Homing(0, _opened(m.reach.grippers)), _Rising(200)
  m.stand.ask(-0.15, 0.0)
  falls = iter([True])
  m.fall.falling = lambda data, pitch=0.0: next(falls, False)
  t0 = float(body.data.time)
  assert body.run(body.release_routine("left")) == "fell"
  assert float(body.data.time) - t0 < 0.1, "a fall ends it at once"


def test_a_release_opens_its_gripper_before_its_hand_comes_out(monkeypatch):
  """#669: at 14:25 on 11-08 Rowan's jaws were shut on a door's lever and
  read nothing held, so its procedure never opened them, and the way home
  levered its trunk into the counter (9 of 9 flown). Its gripper is opened
  first, `GRIP_S` before the hand is sent home, whatever it says it holds --
  told to shut, or together as it boots; one already open is left as it is,
  its hand sent home at once as before; and a fall as the jaws open ends it
  there, the hand never sent. The verb's text says so."""
  from pluggybot.humanoid import body as hb
  from pluggybot.humanoid.arms import Gripper
  from pluggybot.procedure.steps import HANDS_VERBS
  body = body_for(*_floor())
  m = body.mission
  log = []
  at = lambda: float(body.data.time)  # noqa: E731
  opened = Gripper.open

  def spied(g, *args, **kwargs):
    log.append(("open", next(s for s, h in m.reach.grippers.items() if h is g), at()))
    opened(g, *args, **kwargs)
  monkeypatch.setattr(Gripper, "open", spied)
  grippers = m.reach.grippers
  dt = m.model.opt.timestep
  m.reach = _Homing(10, grippers, log, at)
  grippers["left"].shut()
  assert not grippers["left"].held(), "the premise: it says it holds nothing"
  assert body.run(body.release_routine("left")) == "home"
  assert [e[:2] for e in log] == [("open", "left"), ("retreat", "left")], log
  assert log[1][2] - log[0][2] == pytest.approx(hb.GRIP_S, abs=1.5 * dt)
  assert grippers["left"].opened()
  # ...together as it boots, never told either way: opened too
  log.clear()
  m.reach = _Homing(10, grippers, log, at)
  assert not grippers["right"].shut_asked and not grippers["right"].opened()
  assert body.run(body.release_routine("right")) == "home"
  assert [e[:2] for e in log] == [("open", "right"), ("retreat", "right")], log
  # ...and one already open is left as it is
  log.clear()
  m.reach = _Homing(10, grippers, log, at)
  t0 = at()
  assert body.run(body.release_routine("right")) == "home"
  assert log == [("retreat", "right", t0)], "an open gripper is left as it is"
  # ...and a fall as the jaws open ends it the step it comes, its last too
  # (#669's review: checked before each step, the last one's fall sent the
  # hand home on a body the get-up had)
  n = int(round(hb.GRIP_S / dt))
  for at_step in (1, n):
    log.clear()
    m.getup = _Rising(10 ** 6)
    m.reach = _Homing(10, grippers, log, at,
                      on_step=lambda k, at_step=at_step: k == at_step and m._fell())
    grippers["left"].shut()
    t0 = at()
    assert body.run(body.release_routine("left")) == "fell"
    assert [e[0] for e in log] == ["open"], (at_step, log)
    assert at() - t0 == pytest.approx(at_step * dt, abs=1.5 * dt), at_step
    m.legs = "stand"
  doc = HANDS_VERBS["withdraw"].doc
  assert doc.startswith("open a hand's gripper, letting go of whatever it holds, then"), doc


def test_a_walk_lets_go_of_a_hand_that_is_out_before_it_comes_home(monkeypatch):
  """#669's review: a walk's hand-over brought an arm that was out home with
  its gripper as it was -- `step` refuses only a grip that reads held, and a
  procedure that ended with a hand out walks after -- so jaws shut on a
  lever that read nothing held levered the trunk over as a withdraw's had.
  An arm that is out lets go first, as a withdraw's does; one at rest is
  left as it is, its gripper too, and its walk begins as before."""
  from pluggybot.humanoid import body as hb
  from pluggybot.humanoid.arms import Gripper
  body = body_for(*_floor())
  m = body.mission
  log = []
  at = lambda: float(body.data.time)  # noqa: E731
  opened = Gripper.open

  def spied(g, *args, **kwargs):
    log.append(("open", next(s for s, h in m.reach.grippers.items() if h is g), at()))
    opened(g, *args, **kwargs)
  monkeypatch.setattr(Gripper, "open", spied)
  grippers = m.reach.grippers
  dt = m.model.opt.timestep
  m.reach = _Out(grippers, ("left",), log, at)
  grippers["left"].shut()
  assert not grippers["right"].opened(), "the premise: the arm at rest boots shut"
  t0 = at()
  body.run(m.to_walk_routine())
  assert m.legs == "walk"
  assert [e[:2] for e in log] == [("open", "left"), ("retreat", "left")], log
  assert log[0][2] == t0 and log[1][2] - t0 == pytest.approx(hb.GRIP_S, abs=1.5 * dt)
  assert grippers["left"].opened() and not grippers["right"].opened()


class _Homeward(_Out):
  """...one bowed, its hands out sent home along a way `n` steps long and
  the stand asked as `Reach._go_home` asks it -- at once, or, off the stand
  with none of the arm `ahead`, once the arms are home (`Reach._update`) --
  each ask said in `log` with the step it came at; and its trunk standing
  still there `still` steps after the arms are home."""

  def __init__(self, grippers, out, log, n, still, posture=(0.0, 0.3, 0.0), ahead=False):
    super().__init__(grippers, out, log, lambda: self.steps)
    self.n, self.still, self.ahead = n, still, ahead
    self.posture = np.array(posture, dtype=float)
    self.waiting = False

  def retreat(self, side, approach=None, watch=False) -> None:
    _Homing.retreat(self, side, approach, watch)
    self.phase[side] = "home"
    if self.posture.any() and not self.ahead:
      self.waiting = True
    else:
      self.hold_posture(0.0, 0.0)

  def step(self) -> None:
    self.steps += 1
    if self.on_step is not None:
      self.on_step(self.steps)
    if self.steps == self.n and "home" in self.phase.values():
      self.phase = {s: "rest" for s in hm.SIDES}
      if self.waiting:
        self.waiting = False
        self.hold_posture(0.0, 0.0)

  def hold_posture(self, height, pitch) -> None:
    self.log.append(("stand", self.steps))
    self.posture = np.zeros(3)

  def _posture_held(self) -> bool:
    return self.steps >= self.n + self.still


def test_a_walks_hand_over_asks_the_stand_as_each_arm_sets_off_home_by_its_own_way():
  """#693: a walk's hand-over asked the stand as its arms set off home,
  whatever their ways. It asks it now as each arm's own way does
  (`Reach._go_home`): off the stand with none of the arm ahead of its
  front, once the arms are home; else as they set off; with no arm out, at
  once, as before. The walker takes the legs once the trunk stands still in
  the stand (`Reach._posture_held`), `STAND_BACK_S` at most: asked late, a
  stand's ramp arrives while the trunk still rises."""
  body = body_for(*_floor())
  m = body.mission
  log = []
  for kw, asked in (({}, 50), ({"ahead": True}, 0), ({"posture": (0.0, 0.0, 0.0)}, 0)):
    m.legs, log[:] = "stand", []
    m.reach = _Homeward(_opened(m.reach.grippers), ("left",), log, n=50, still=200, **kw)
    done, _ = _capped(body, m.to_walk_routine(), 3.0)
    assert done and m.legs == "walk", kw
    assert [e for e in log if e[0] == "stand"] == [("stand", asked)], (kw, log)
    assert m.reach.steps == pytest.approx(250, abs=2), (kw, "the walker took a trunk not yet still")
  # ...a fall as it waits on the trunk goes to the get-up at once (#693's
  # review: a tipped trunk is never still, and it waited out its bound first)
  m.legs, log[:] = "stand", []
  m.reach = _Homeward(_opened(m.reach.grippers), ("left",), log, n=50, still=10 ** 6)
  m.getup = _Rising(10 ** 6)
  m.reach.on_step = lambda k: k == 60 and m._fell()
  waited, real = [], m._getup_routine

  def getup_routine():
    waited.append(float(body.data.time))
    return (yield from real())
  m._getup_routine = getup_routine
  t0 = float(body.data.time)
  _capped(body, m.to_walk_routine(), 6.0)
  assert m.legs == "getup" and len(waited) >= 2, waited
  assert waited[-1] - t0 < 0.5, f"waited {waited[-1] - t0:.2f} s on a fallen trunk"


def _capped(body, routine, seconds, each=None):
  """A routine driven as `Body.run` drives it, `seconds` of sim at most:
  (whether it returned, what it returned). `each` is called before every
  step with the command."""
  from pluggybot import tick
  step = tick.Step(routine, "capped")
  cmd = step.tick()
  for _ in range(int(round(seconds / body.mission.model.opt.timestep))):
    if cmd is None:
      break
    if each is not None:
      each(cmd)
    body.mission.stepper.step(cmd)
    cmd = step.tick()
  if cmd is not None:
    step.routine.close()
  return step.done, step.result


def test_a_release_asked_aside_as_its_arm_comes_home_takes_the_legs_back():
  """#668: Luca's `withdraw` waited 2,191 s. Its arm read home a while after
  its command came to rest (the counter held it), so it was resting, and
  the other robot's walk asked it aside: the walker took its legs, nothing
  gave them back, and the release waited on a standing posture that moves
  only while the standing policy steps. Once the arm is home it takes them
  back, and its posture is waited on `STAND_BACK_S` at most. ⚠ Unchanged,
  this robot's release never returned: its step aside ended at its spot,
  and the walk's trim (`Reach._trim`) had moved the standing goal off the
  posture the walker left standing still."""
  from pluggybot.humanoid import body as hb
  from pluggybot.humanoid.mission import SETTLE_MORE_S, SETTLE_S
  from pluggybot.humanoid.way import REST_S
  from test_humanoid_served import _open_floor
  body = body_for(*_floor())
  m = body.mission
  try:
    x, y, _ = body.pose
    _open_floor(m, x, y)
    m.last_motion_t = float(body.data.time) - REST_S
    # ...its arm read home 6 s after its command rests: a stand-in for an
    # arm the counter held until the step aside walked it free
    free_t, home = float(body.data.time) + 6.0, m.reach.home
    m.reach.home = lambda side: float(body.data.time) >= free_t and home(side)
    seen = {"asked": False, "walked": False}

    def each(cmd):
      if not seen["asked"]:
        seen["asked"] = body.make_way([(x - 1.5, y), (x + 1.5, y)], "r2_pluggybot")
      seen["walked"] = seen["walked"] or m.legs == "walk"
    done, said = _capped(body, body.release_routine("right"), 30.0, each)
    assert seen["asked"] and seen["walked"], "the premise: a step aside took its legs"
    assert done, "the release never returned"
    assert said == "home" and m.legs == "stand" and m._aside is None, (said, m.legs)
    # ...its legs handed back once both soles read planted, or the hold's bound (#740)
    assert float(body.data.time) <= free_t + SETTLE_S + SETTLE_MORE_S + hb.STAND_BACK_S
  finally:
    body.close()


def test_a_release_waits_on_its_posture_a_bounded_time(monkeypatch):
  """#668: a release waited on its standing posture with no bound, a loop
  with no budget and no answer. A posture that never comes back is waited
  on `STAND_BACK_S`, and the arm's own word is the answer."""
  from pluggybot.humanoid import body as hb
  from pluggybot.humanoid.policy import StandDriver
  monkeypatch.setattr(hb, "STAND_BACK_S", 0.2)
  monkeypatch.setattr(StandDriver, "settled", property(lambda self: False))
  body = body_for(*_floor())
  m = body.mission
  m.reach = _Homing(10, _opened(m.reach.grippers))
  t0 = float(body.data.time)
  assert _capped(body, body.release_routine("left"), 2.0) == (True, "home")
  assert float(body.data.time) - t0 == pytest.approx(0.2 + 10 * m.model.opt.timestep, abs=0.005)


class _Bowed(_Homing):
  """...one bowed when its arm is sent home (#693), its trunk standing still
  in the stand `still` steps after the arm reads home, and its drivers
  reading the arm off its rest again `knocked` steps after it came home, as
  a waist turning home swings a hanging arm into a counter's face."""

  def __init__(self, n, grippers, still, knocked):
    super().__init__(n, grippers)
    self.still, self.knocked = still, knocked
    self.posture = np.array([0.0, 0.3, 0.0])

  def home(self, side) -> bool:
    return self.sent and self.n <= self.steps < self.n + self.knocked

  def _posture_held(self) -> bool:
    return self.steps >= self.n + self.still


def test_a_release_waits_for_its_trunk_still_in_the_stand_and_says_its_arm_came_home(
    monkeypatch):
  """#693: off the stand, an arm with none of it ahead of the robot's front
  comes home before the stand is asked (`Reach._go_home`), so the trunk
  rises after it, and the next verb began as it rose: a release waits for
  the trunk to stand still in the stand (`Reach._posture_held`), never the
  posture the policy is shown alone (`settled`), `STAND_BACK_S` at most. Its
  word is the arm's as it came home: a waist turning home after swings the
  hanging arm into a counter's face, and read off its rest then, it said
  "held" of an arm home."""
  from pluggybot.humanoid import body as hb
  body = body_for(*_floor())
  m = body.mission
  dt = m.model.opt.timestep
  m.reach = _Bowed(10, _opened(m.reach.grippers), still=300, knocked=50)
  t0 = float(body.data.time)
  assert _capped(body, body.release_routine("left"), 3.0) == (True, "home")
  assert float(body.data.time) - t0 == pytest.approx(310 * dt, abs=2 * dt)
  # ...its arm read off its rest while the posture came back: still "home"
  from pluggybot.humanoid.policy import StandDriver
  m.reach = _Bowed(10, _opened(m.reach.grippers), still=0, knocked=50)
  monkeypatch.setattr(StandDriver, "settled", property(lambda self: m.reach.steps >= 300))
  assert _capped(body, body.release_routine("left"), 3.0) == (True, "home")
  monkeypatch.undo()
  # ...its trunk never still there: `STAND_BACK_S` at most
  monkeypatch.setattr(hb, "STAND_BACK_S", 0.2)
  m.reach = _Bowed(10, _opened(m.reach.grippers), still=10 ** 6, knocked=10 ** 6)
  t0 = float(body.data.time)
  assert _capped(body, body.release_routine("left"), 3.0) == (True, "home")
  assert float(body.data.time) - t0 == pytest.approx(0.2 + 10 * dt, abs=2 * dt)


def test_a_fall_as_a_release_takes_its_legs_back_ends_it_at_once():
  """#668's review: the walker holding the legs as the arm comes home, a
  fall while the release hands them back to the standing policy ends it
  "fell" at once, as any fall in it does: the get-up is the next routine's
  to wait out (`to_stand_routine(getup=False)`)."""
  body = body_for(*_floor())
  m = body.mission
  m.reach, m.getup = _Homing(10, _opened(m.reach.grippers)), _Rising(10 ** 6)
  home = []

  def falling(data, pitch=0.0):
    # ...the watch's second look with the arm home: the release is past its
    # wait for the arm, handing the legs back
    home.append(m.reach.home("left"))
    return home.count(True) == 2

  def walker(cmd):
    m.legs = "walk" if m.legs == "stand" and not m.reach.home("left") else m.legs
  m.fall.falling = falling
  t0 = float(body.data.time)
  assert _capped(body, body.release_routine("left"), 2.0, walker) == (True, "fell")
  assert home.count(True) == 2, "the premise: it fell as the legs were handed back"
  assert float(body.data.time) - t0 < 0.1, "a fall ends it at once"
  # ...and begun with the get-up under way, the hand-back ends at once too
  assert m.legs == "getup" and _capped(body, m.to_stand_routine(getup=False), 0.1) == (True, None)


def test_an_aside_asked_as_the_legs_come_back_is_ended_and_the_settle_stays_still():
  """#668's review: `to_stand_routine` ended a step aside under way as it
  began, but not one asked during its settle, the walker held still
  `SETTLE_S` before the standing policy takes the legs: the aside walked
  0.6 s of the settle, the legs went over as it walked, and the aside took
  them back. A release hands them back after its robot may have rested on
  the walker's legs: the robot the other's walk asks aside."""
  from pluggybot.humanoid.mission import STILL
  from pluggybot.humanoid.way import REST_S
  from test_humanoid_served import _open_floor
  body = body_for(*_floor())
  m = body.mission
  try:
    x, y, _ = body.pose
    _open_floor(m, x, y)
    body.run(m.to_walk_routine())
    body.run(body.hold_routine(1.0))
    m.last_motion_t = float(body.data.time) - REST_S
    seen = {"steps": 0, "asked": False, "walked": 0}

    def each(cmd):
      seen["steps"] += 1
      if seen["steps"] == 100:                 # 0.2 s into the settle
        seen["asked"] = body.make_way([(x - 1.5, y), (x + 1.5, y)], "r2_pluggybot")

    def walked():
      seen["walked"] += m.legs == "walk" and tuple(m.walker.twist) != STILL
    body.step_hooks.append(walked)
    # ...handed over, both its soles read planted (#740)
    assert _capped(body, m.to_stand_routine(), 2.0, each) == (True, True)
    assert seen["asked"], "the premise: asked aside as it settled"
    assert seen["walked"] <= 1, f"the walker walked {seen['walked']} steps of the settle"
    assert m.legs == "stand" and m._aside is None
    assert body.last_aside["why"] == "its own move"
  finally:
    body.close()


def _settled(planted, fall_at=None, apart=None, spread=None):
  """`to_stand_routine` on a fake mission (#740), a command a physics step:
  the walker held still, its odometry reading both soles down and level
  (`apart` 0) from its step `planted` on (None: never; or a test of the steps
  held so far) and a sole 1 cm up before -- or `apart(steps)` itself, m --
  each sole flat unless `spread(steps)` says how far its corners spread, m,
  the get-up taking the legs after step `fall_at`. Returns (the STILL steps
  held, what it returned, whose the legs are)."""
  from pluggybot.humanoid import mission as hmi
  held = []
  reads = (planted if callable(planted)
           else (lambda n: planted is not None and n >= planted))

  class Odo:
    @property
    def apart(self):
      if apart is not None:
        return apart(len(held))
      return 0.0 if reads(len(held)) else 0.01

    @property
    def spread(self):
      return 0.0 if spread is None else spread(len(held))
  fake = NS(legs="walk", _aside=None, model=NS(opt=NS(timestep=0.002)), odo=Odo(),
            stand=NS(last_action=np.ones(12), posture=np.ones(2)),
            _getup_routine=lambda: iter(()))

  def after():
    if fall_at is not None and len(held) == fall_at:
      fake.legs = "getup"
  fake._after_step = after
  fake._booked_routine = lambda cmd: hmi.HumanoidMission._booked_routine(fake, cmd)
  routine = hmi.HumanoidMission.to_stand_routine(fake)
  try:
    cmd = next(routine)
    while True:
      assert cmd == hmi.STILL, cmd
      held.append(cmd)
      cmd = routine.send(None)
  except StopIteration as stop:
    return len(held), stop.value, fake.legs


def test_the_legs_go_back_to_the_stand_only_once_both_soles_have_read_planted():
  """#740: a `step`'s settle ended with a sole come down from the walker's
  last step unloading and lifting again; the standing policy took the legs
  there and the robot fell forward (W4's lab_3511). The walker is held still
  `SETTLE_S` as before -- and handed over then wherever both soles have
  read planted `PLANTED_S` running, the flight as it was -- else on until
  they have, `SETTLE_MORE_S` at most, then handed over all the same,
  saying so (False). ⚠ Unchanged, every settle handed over at `SETTLE_S`
  whatever its soles read, and said nothing."""
  from pluggybot.humanoid.mission import PLANTED_S, SETTLE_MORE_S, SETTLE_S
  dt = 0.002
  least, need = round(SETTLE_S / dt), round(PLANTED_S / dt)
  most = round((SETTLE_S + SETTLE_MORE_S) / dt)
  up = least + 100
  assert _settled(up)[0] == up + need - 1, "a sole up past the settle's end: held on"
  assert _settled(up)[1:] == (True, "stand")
  late = least - need // 2
  assert _settled(late) == (late + need - 1, True, "stand"), "planted too short a while"
  # ...and lab_3511's: a sole come down and lifted again as the settle ends
  again = least + 50
  assert _settled(lambda n: least - 100 <= n < least - 5 or n >= again) == (
    again + need - 1, True, "stand"), "come down, lifted again: its run starts over"
  assert _settled(None) == (most, False, "stand"), "never planted: the bound, said"
  assert _settled(0) == (least, True, "stand"), "planted all along: at the settle's end"
  # ...a reading that drifts as the soles settle, 3.9 mm over the settle's
  # last 0.2 s and under 2 mm in any 0.1 s of it, is still: at the settle's
  # end -- ⚠ judged since the run began, the drift started it again late and
  # held 270 of the base's 2,098 hand-overs where the window holds 70
  drift = lambda n: 0.000039 * min(max(n - (least - 100), 0), 100)  # noqa: E731
  assert _settled(None, apart=drift) == (least, True, "stand"), "a drift is still"
  # ...and the planted foot itself lifting, before the swap moves to the
  # other (the other sole read 5 mm under it): not planted, either way
  lifting = lambda n: -0.005 if n < least + 50 else 0.0  # noqa: E731
  assert _settled(None, apart=lifting) == (least + 50 + need - 1, True, "stand"), \
    "the planted foot lifting"
  # ...and a sole on its toes, its corners 2 cm apart, is not planted
  # (lab_3511 on the 9654: its heights read level and still): held to the
  # bound, or until it has lain flat a window long
  from pluggybot.humanoid.odometry import SPREAD_M
  toes = SPREAD_M + 0.005
  assert _settled(0, spread=lambda n: toes) == (most, False, "stand"), "on its toes throughout"
  flat_from = least + 50
  assert _settled(0, spread=lambda n: toes if n < flat_from else 0.0) == (
    flat_from + need - 1, True, "stand"), "flat again: a window later"
  # ...and a fall while it holds on is the get-up's, nothing handed over
  assert _settled(None, fall_at=least + 50) == (least + 50, None, "getup")


def test_both_soles_read_planted_off_the_legs_reckoning():
  """#740: the odometry's own reading (`StanceOdometry.apart`), off the
  joints its drivers report and the IMU's gravity through the robot's model
  of itself -- the other sole's lowest corner over the planted one's --
  and whether both soles have read PLANTED (`PlantedRun`): within
  `DOWN_M`, and still, every reading of the window within `STILL_M` of the
  others, over its last readings (a window). Standing, down; a foot drawn
  up by its hip and knee, up; a reading that moves past `STILL_M` inside
  the window is not still, and a slow drift is. Before its first tick it
  reads nothing up."""
  from pluggybot.humanoid.arms import SelfModel
  from pluggybot.humanoid.odometry import DOWN_M, STILL_M, PlantedRun, StanceOdometry
  odo = StanceOdometry(SelfModel(), NS(yaw=lambda: 0.0))
  assert odo.apart is None
  stand = hm.stand_qpos()
  q0 = np.array([stand.get(n, 0.0) for n in hm.JOINT_NAMES])
  names, down = list(hm.JOINT_NAMES), np.array([0.0, 0.0, -1.0])
  odo.step(q0, down)
  assert abs(odo.apart) < 0.001, odo.apart
  lifted = q0.copy()
  for j, d in (("left_hip_pitch", -0.06), ("left_knee", 0.12), ("left_ankle_pitch", -0.06)):
    lifted[names.index(j)] += d
  odo.step(lifted, down)
  assert odo.foot == 1 and odo.apart > DOWN_M, odo.apart
  run = PlantedRun(3)
  assert [run.read(a) for a in (None, 0.0, 0.001)] == [False, False, True]
  assert [run.read(a) for a in (DOWN_M + 0.001, 0.0, 0.0, 0.0)] == [False, False, False, True], \
    "a reading past DOWN_M is up until it leaves the window"
  assert [run.read(a) for a in (0.002, STILL_M + 0.0005, STILL_M + 0.0005, STILL_M)] == \
    [True, False, True, True], "the window's readings within STILL_M of each other"
  run = PlantedRun(3)
  assert [run.read(a) for a in (0.0, 0.0015, 0.003, 0.0035)] == [False, False, True, True], \
    "a drift under STILL_M a window is still"
  run = PlantedRun(2)
  assert [run.read(None), run.read(None)] == [False, True], "no tick yet: nothing read up"
  run = PlantedRun(2)
  assert [run.read(-DOWN_M + 0.0005), run.read(-DOWN_M + 0.0005), run.read(-DOWN_M - 0.001),
          run.read(-DOWN_M - 0.001)] == [False, True, False, False], \
    "the other sole below the planted one past DOWN_M: the planted foot is lifting"
  from pluggybot.humanoid.odometry import SPREAD_M
  run = PlantedRun(2)
  assert [run.read(0.0, 0.0), run.read(0.0, SPREAD_M + 0.001), run.read(0.0, 0.0),
          run.read(0.0, SPREAD_M)] == [False, False, False, True], \
    "a sole on its toes in the window is not planted"
  odo.step(q0, down)
  assert odo.spread < 0.002, odo.spread
  rolled = q0.copy()
  rolled[names.index("left_ankle_roll")] += math.radians(12.0)
  odo.step(rolled, down)
  assert odo.spread > SPREAD_M, "a sole rolled 12 deg onto its edge"


def test_through_body_the_hand_reaches_the_floor_and_the_bow_is_no_fall():
  """The humanoid's deepest reach, flown through `Body` with its get-up
  loaded, as served: the floor by its toes, fingers down, from a deep bow
  turned at the waist (#560's stage (c3): without the waist, the deepest
  its standing policy holds, 1.1 rad). It holds there, the grip truly
  within 1.5 cm of the goal (our grading), and its own watch takes no fall.
  ⚠ Its watch read off upright took the bow for a fall and the get-up took
  the joints; its approach begun as the bow stopped turning was stopped
  6 cm short by the force its currents read (#520)."""
  import math
  from pluggybot.humanoid.arms import DOWN
  from pluggybot.humanoid.body import _rz
  model, data = _floor()
  body = body_for(model, data)
  assert body.rights_itself
  goal = np.array([0.17, 0.2, 0.09])                        # the `reach` scene's floor
  x, y, yaw = body._true_stance()
  truly = _rz(yaw) @ goal + [x, y, 0.0]
  got = body.run(body.reach_routine("left", body.to_world(goal), _rz(body.stance[2]) @ DOWN,
                                    patience=10.0))
  assert got is True and body.falls == 0
  assert body.reach.posture[1] >= 0.95 and body.reach.posture[2] != 0.0
  assert np.linalg.norm(data.site_xpos[model.site("left_grip").id] - truly) < 0.015
  assert math.degrees(math.acos(data.xmat[body.root][8])) > 50.0     # bowed past the old 35


# ---- stage 4: walking ----------------------------------------------------------------


def test_the_walking_policy_walks_and_turns_in_our_physics():
  """The walking policy flown in the served sim's physics, off the robot's
  own senses: it tracks a walk, and from standing it turns -- its heading
  over 4 s of a turn asked 0.5 rad/s. ⚠ Trained with the hips' yaw held as
  tightly as the G1's (0.15 rad), a policy asked 0.5 rad/s turned 0.08
  (`training/humanoid_train/walk.py`, `STD_WALKING`). Turning is still its
  weakest command (SimNotes, "The humanoid walks"): asked 0.5 it turns in
  one of two gaits, 0.22-0.27 or 0.37-0.43 rad/s, by the draw of its
  senses' noise -- on #581's head and the one before it alike (8 draws a
  head and a way; asked 0.4 or 0.6, the heads turned alike)."""
  import math
  from pluggybot.humanoid.policy import StandDriver
  from pluggybot.humanoid.reach import Reach
  from pluggybot.humanoid.walk import WalkDriver

  def robot():
    model, data = _floor()
    stand = StandDriver(model, data)
    reach = Reach(model, data, stand)
    return model, data, reach, WalkDriver(model, data, trunk=stand.trunk, joints=stand.joints)

  def heading(model, data):
    rot = data.xmat[model.body(hm.ROBOT_ROOT).id].reshape(3, 3)
    return math.atan2(rot[1, 0], rot[0, 0])

  def fly(model, data, reach, walk, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
      walk.step()
      reach.step()
      mujoco.mj_step(model, data)

  model, data, reach, walk = robot()
  walk.ask(0.8, 0.0, 0.0)
  fly(model, data, reach, walk, 2.0)
  x0, t0 = float(data.xpos[model.body(hm.ROBOT_ROOT).id][0]), data.time
  fly(model, data, reach, walk, 2.0)
  v = (float(data.xpos[model.body(hm.ROBOT_ROOT).id][0]) - x0) / (data.time - t0)
  assert v == pytest.approx(0.8, rel=0.15)

  model, data, reach, walk = robot()
  walk.ask(0.0, 0.0, 0.5)
  fly(model, data, reach, walk, 1.0)
  h0, turned = heading(model, data), 0.0
  for _ in range(4):
    fly(model, data, reach, walk, 1.0)
    h1 = heading(model, data)
    turned += math.remainder(h1 - h0, 2 * math.pi)
    h0 = h1
  assert turned / 4.0 > 0.2, turned / 4.0
  assert data.xpos[model.body(hm.ROBOT_ROOT).id][2] > 0.6


def test_the_walker_that_sees_the_ground_steps_onto_a_doorstep_and_off_it():
  """Rough ground in our physics (`humanoid_spike.course_flight`): a 5 cm
  doorstep, twice, walked straight ahead at 0.6 m/s from a start drawn
  askew, by the walker that sees the ground, on its own map. ⚠ The flat
  walker -- the served one -- fell on it eight times in eight (SimNotes,
  "The humanoid walks")."""
  sys.path.insert(0, str(ROOT / "scripts"))
  import humanoid_spike as sp
  rec = sp.course_flight("doorstep", 0, str(sp.SEEING_NPZ))
  assert not rec["fell"] and rec["made_m"] > 5.0, rec


def test_the_humanoid_walks_to_a_point_through_the_navigator():
  """`Body.go_to_routine` over the Navigator (`humanoid.mission`): it plans,
  hands its legs to the walking policy and walks there; its belief -- its
  legs' odometry and IMU, nothing on a bare floor to match -- within 8 % of
  the way of where it truly is."""
  import math
  model, data = _floor()
  body = body_for(model, data, grid_bounds=(-3, -3, 7, 7))
  assert body.run(body.go_to_routine(2.5, 0.5, timeout=30.0))
  bx, by, _ = body.pose
  tx, ty, _ = body.true_pose()
  assert math.hypot(tx - 2.5, ty - 0.5) < 0.25
  assert math.hypot(bx - tx, by - ty) < 0.08 * math.hypot(2.5, 0.5)
  assert body.mission.legs == "walk"


def test_the_legs_meet_each_other():
  """The legs' parts collide with each other (`model.LEG_GEOMS`'s pairs):
  the robot's own geoms touch nothing of the robot's, so without the pairs
  a gait could pass one leg through the other. Crossed, they meet."""
  model, data = _floor()
  for name, value in (("left_hip_roll", -0.5), ("right_hip_roll", 0.5)):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
  mujoco.mj_forward(model, data)
  left = {model.geom(f"left_{p}").id for p in hm.LEG_GEOMS}
  right = {model.geom(f"right_{p}").id for p in hm.LEG_GEOMS}
  pairs = {(int(c.geom1), int(c.geom2)) for c in data.contact[:data.ncon]}
  assert any((a in left and b in right) or (a in right and b in left) for a, b in pairs)


# ---- the waist (#560, stage (c3)) ----------------------------------------------------


def test_the_head_sensors_are_laid_through_the_waist_the_odometry_read():
  """The LIDAR's band and the depth camera's frame are each laid through the
  waist's angle as its driver read it -- the reading the odometry posed its
  model of itself with (`HumanoidMission.waist_read`), never the
  simulator's, never a zero."""
  body = body_for(*_floor())
  m = body.mission
  try:
    sm = m.odo.sm
    sm.q[sm.waist] = 0.3
    handed = []
    real_band, real_frame = m.lidar.band, m.depth.frame
    m.lidar.band = lambda data, level, height, **kw: handed.append(kw["joints"]) or real_band(
      data, level, height, **kw)
    m.depth.frame = lambda data, joints=None: handed.append(joints) or real_frame(data, joints)
    m._scan()
    m._frame_t = -1e9
    m.latest_depth()
    assert handed == [{"waist_yaw": 0.3}, {"waist_yaw": 0.3}]
  finally:
    body.close()


def test_a_walk_takes_the_legs_only_once_the_waist_reads_home():
  """The walking policy knows no waist: turned for a reach, the waist is
  walked home first (`Reach.waist_home`: commanded there and read there),
  and only then do the legs go to the walker -- as the arms come home first."""
  body = body_for(*_floor())
  m = body.mission
  try:
    m.reach.hold_posture(0.0, 0.0, 0.6)
    body.run(body.hold_routine(1.5))
    w = m.reach.self_model.waist
    assert m.reach.sensed[w][0] > 0.55 and not m.reach.waist_home()
    gen = m.to_walk_routine()
    for _ in range(int(6.0 / m.model.opt.timestep)):
      try:
        command = next(gen)
      except StopIteration:
        break
      m.stepper.step(command)
    assert m.legs == "walk" and m.reach.waist_home()
    assert abs(m.reach.sensed[w][0]) <= 0.05
  finally:
    body.close()


def test_the_get_up_holds_the_waist_home_and_reads_nothing():
  """The get-up policy drives the legs and the arms, never the waist: while
  it has them the waist is walked home at `WAIST_RATE` and held there
  (`Reach.hold_waist`), a command each `EVERY_S` -- nothing read, no model
  posed, while it tumbles."""
  from pluggybot.humanoid import reach as rc
  from test_hands import _bare_reach
  r = _bare_reach()
  r.m = NS(opt=NS(timestep=0.002))
  r.every, r.steps = 5, 0
  r.posture[2], r.waist_cmd = 0.5, np.array([0.5])
  r._pose = lambda *a, **k: (_ for _ in ()).throw(AssertionError("read while it tumbles"))
  for _ in range(5 * 200):
    r.hold_waist()
  assert len(r.waist_sent) == 200
  steps = np.array([float(v[0]) for v in r.waist_sent])
  assert np.all(np.diff(steps) <= 1e-12) and np.all(np.diff(steps) >= -rc.WAIST_RATE * 0.01 - 1e-12)
  assert steps[-1] == 0.0 and r.posture[2] == 0.0
