"""A robot beside a station's seat that the dock's steps keep off holds the
station, with no LIDAR (B49, #837 lane B; SimNotes, "The other robot by
camera").

B48's probe stood the other robot 0.45-0.60 m beside the seat: outside every
point's disc the charge's wait reads (`_bay_holder`, 0.50 m round each point
of the way in) and inside the 0.54 m the seat steps keep off one standing
(`SEAT_STEP_KEEP_M`), so the station read free, the robot walked in, and
every step to the seat was refused -- six, "not lined up", the dock again,
six more. ONE predicate now answers both: the station is held while a step
from the standoff to the seat would be refused for that robot
(`Body.seat_kept`, the steps' own keep in closed form), and a dock whose
last step was refused for it anyway (begun off the standoff, or kept off by
the body's own returns), not lined up there, holds the station while that
robot stays, up and alive (`Body.seat_refused`,
`HubLifecycle._seat_held_by`) -- waited for, and one at rest asked off, as
one on the way in is; one with a later step that goes in docks. Under
"lidar" none of it runs.
"""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.activity import station as st
from pluggybot.body import SEAT_HELD_M, SEAT_KEPT, KeepClear, RackPose, StubBody, kept_on_way
from pluggybot.humanoid import charge
from pluggybot.humanoid.body import HumanoidBody

from test_station_taken import LOBBY, SEATS, _pair, _said, _SeatBody  # noqa: I001 -- tests/ is on sys.path

#: The lobby's station faces +y: its standoff 0.40 m out from the seat.
SEAT = SEATS[LOBBY]
STANDOFF = (SEAT[0], SEAT[1] + 0.40)


# ---- 1. the predicate: the seat steps' own keep -----------------------------------


def _fake(bodies, sensors="cameras", pose=(0.0, 0.0, 0.0)):
  """A humanoid body's keep without its world: the other robots as placed
  (`_bodies`), the planner's discs (`_cells`), and a seat step's keep."""
  me = NS(mission=NS(sensors=sensors, net=False, pose=pose, _bodies=lambda: list(bodies),
                     _cells=lambda b: 24 if b.down else 13, grid=NS(resolution=0.05),
                     peer_returns=None, FRONT_STOP_RANGE=0.40),
          _seat_keep=True)
  me._step_keep = lambda b, seat: HumanoidBody._step_keep(me, b, seat)
  return me


def test_the_seat_predicate_is_the_steps_own_keep_in_closed_form():
  """From the standoff to where the steps aim (the seat's window's middle,
  `_seat_step_routine`): held just inside a body's width of the way, never
  just outside it, never by one behind the standoff however near -- and,
  body by body, exactly where the step's own check (`_kept_off`, sampled
  every mm of the way) refuses. ⚠ BUT NEVER BY ONE DOWN OR DEAD (B49's
  review; #731 holds a station by one alive): neither waited for nor asked
  (`KeepClear`), its disc still refuses the steps (out to 1.20 m round one
  down), and the trip ends as it did before this rule."""
  aim = (SEAT[0], SEAT[1] + 0.5 * (charge.SEAT_TOL_M - charge.SEAT_IN_M))
  side = SEAT_HELD_M
  cases = [(KeepClear(SEAT[0] + side - 0.005, SEAT[1] + 0.2), True, True),        # just inside
           (KeepClear(SEAT[0] + side + 0.005, SEAT[1] + 0.2), False, False),      # just outside
           (KeepClear(SEAT[0] + 0.30, STANDOFF[1] + 0.02), False, False),         # behind the start
           (KeepClear(SEAT[0] + 1.15, SEAT[1] + 0.2, down=True), False, True),    # down, its disc
           (KeepClear(SEAT[0] + 1.25, SEAT[1] + 0.2, down=True), False, False),   # ...and past it
           (KeepClear(SEAT[0] + side - 0.005, SEAT[1] + 0.2, dead=True), False, True),  # dead on its feet
           (KeepClear(SEAT[0] + 0.50, SEAT[1] - 0.10), True, True),               # past the seat
           (KeepClear(SEAT[0] + 0.50, SEAT[1] - 0.25), False, False)]             # ...the way ends short
  for b, held, refuses in cases:
    me = _fake([b])
    got = HumanoidBody.seat_kept(me, *STANDOFF, SEAT)
    assert (got is not None) == held, (b, got)
    if held:
      assert got[:2] == (b.x, b.y)
    # ...the step's own check, standing on each mm of its straight way
    length = math.dist(STANDOFF, aim)
    heading = math.atan2(aim[1] - STANDOFF[1], aim[0] - STANDOFF[0])
    me.mission.pose = (*STANDOFF, heading)
    refused = any(HumanoidBody._kept_off(me, 1.0, 0.0, 0.0, math.inf, (k / 1000.0, 0.0)) is not None
                  for k in range(int(length * 1000)))
    assert refused == refuses, (b, refused)
  # ...and with the LIDAR, never
  assert HumanoidBody.seat_kept(_fake([cases[0][0]], sensors="lidar"), *STANDOFF, SEAT) is None
  # ...and the stub, standing in for the body in the loop's tests, as the body
  stub = StubBody()
  stub.sensors = "cameras"
  for b, held, _ in cases[:1] + cases[5:6]:
    stub.others = [lambda b=b: b]
    assert (stub.seat_kept(*STANDOFF, SEAT) is not None) == held, b
  assert kept_on_way([cases[0][0]], STANDOFF, STANDOFF, lambda b: 1.0) is None, "no way, no keep"


def _drive(gen):
  """A routine driven to its end with nothing stepped: what it returned."""
  try:
    while True:
      next(gen)
  except StopIteration as stop:
    return stop.value


_WORD = (-0.30, 0.62)
_OTHER = KeepClear(-0.35, 0.6, root="r2_pluggybot", word=_WORD)
_SIX, _NAMED = ["keep"] * charge.SEAT_STEPS, ("r2_pluggybot", -0.35, 0.6, _WORD)
#: Each dock: the robot placed, its steps to the seat in turn (kept off "keep"
#: that robot, "body" by returns 0.36 m off it, "unnamed" by returns no
#: robot's disc holds, "low" a wall; "free" a step not lined up, "in" one
#: onto the seat, "keep-in" one kept off that robot that ends there), how it
#: ends, whom it says.
DOCKS = {
  "six-kept": ("cameras", _OTHER, _SIX, SEAT_KEPT, _NAMED),
  "six-body": ("cameras", _OTHER, ["body"] * 6, SEAT_KEPT, _NAMED),
  "2nd-kept-3rd-in": ("cameras", _OTHER, ["low", "keep", "in"], "docked", None),
  "unnamed-then-kept": ("cameras", _OTHER, ["unnamed"] * 5 + ["keep"], SEAT_KEPT, _NAMED),
  "kept-then-unnamed": ("cameras", _OTHER, ["keep"] * 5 + ["unnamed"], "not lined up", None),
  "kept-then-free": ("cameras", _OTHER, ["keep"] * 5 + ["free"], "not lined up", None),
  "kept-then-free-in": ("cameras", _OTHER, ["keep"] * 5 + ["in"], "not lined up", None),
  "last-kept-ends-in": ("cameras", _OTHER, ["keep"] * 5 + ["keep-in"], "docked", None),
  "six-wall": ("cameras", _OTHER, ["low"] * 6, "not lined up", None),
  "far": ("cameras", _OTHER._replace(y=1.3), ["body"] * 6, "not lined up", None),
  "behind": ("cameras", _OTHER._replace(x=1.0, y=0.0), ["body"] * 6, "not lined up", None),  # 0.6 m behind, facing -x
  "dead": ("cameras", _OTHER._replace(dead=True), _SIX, "not lined up", None),
  "down": ("cameras", _OTHER._replace(down=True), ["body"] * 6, "not lined up", None),
  "lidar": ("lidar", _OTHER, _SIX, "not lined up", None),
}


@pytest.mark.parametrize("case", list(DOCKS))
def test_a_dock_with_no_lidar_takes_its_steps_and_one_kept_off_a_robot_ends_held_by_it(monkeypatch, case):
  """Six refused steps were "not lined up", and the loop's dock again six
  more. With no LIDAR a step kept off another robot ("keep", or its
  returns, "body") no longer ends the dock (B49's batch: a later step went
  in, and a dock stopped at its first refusal never plugged in): the steps
  go on, and one that gets in docks with no word of the refusal. A dock
  whose LAST step was refused for a robot it can name reads where it
  stands once more, off the look after that step: lined up, it plugs in;
  not, it ends `SEAT_KEPT` -- the loop's alone -- saying whom
  (`seat_refused`: its root, where it was placed and its word then). A
  last step that went, or was refused by a wall, by returns that no
  robot's disc holds the nearest of (furniture kept off unnamed, a robot
  behind it), or for a robot down or dead (neither waited for nor asked),
  ends "not lined up" with no read, as before (#572's case goes again from
  the standoff: B49's review), and with the LIDAR every one does."""
  seen = RackPose(0.0, 0.0, 0.0)
  seat = (*seen.to_world(st.SEAT_X, st.SEAT_Y), seen.yaw)

  def look(body):
    return seen
    yield

  def plug_in(body, seen, trace):
    body.plugged = True
    return "plugged in"
    yield
  monkeypatch.setattr(charge, "look_routine", look)
  monkeypatch.setattr(charge, "look_low_routine", look)
  monkeypatch.setattr(charge, "plug_in_routine", plug_in)
  ret = (-0.15, 0.4)                                                 # the nearest return: 0.36 m off `_OTHER`
  sensors, at, plan, want, whom = DOCKS[case]
  me = _fake([at], sensors=sensors, pose=(0.4, 0.0, math.pi))
  steps = []

  def step(ahead, left, turn, placed):
    by = plan[len(steps)]
    steps.append(by)
    if by in ("in", "free"):
      me.pose = seat if by == "in" else me.pose
      return {"why": "stepped"}
    if by == "keep-in":
      me.pose, by = seat, "keep"
    me._step_kept = ({"by": "keep", "of": 0} if by == "keep" else {"by": "body", "at": ret} if by == "body"
                     else {"by": "body", "at": (5.0, 5.0)} if by == "unnamed" else None)
    return {"why": "blocked", "keptOff": {"by": "body" if by == "unnamed" else by}}
    yield
  vars(me).update(_charge_trace=[], _station=seen, pose=me.mission.pose, seat_refused="stale",
                  _by_legs=lambda: (lambda pose: pose),
                  face_routine=lambda h: iter(()), _seat_step_routine=step, plugged=False,
                  _d=NS(time=5.0))
  me.charging = lambda: me.plugged
  me._refuser = lambda kept: HumanoidBody._refuser(me, kept)
  me.mission.plugged_t = 0.0
  assert _drive(HumanoidBody.dock_routine(me)) == want
  assert steps == plan
  assert me.seat_refused == whom
  # ...where it stands read before each step, and once after the last only
  # where that step was kept off a robot it names (or the loop broke in)
  assert len(me._charge_trace) == len(plan) + (want in ("docked", SEAT_KEPT))


def test_a_step_kept_off_returns_keeps_where_the_nearest_lies_and_says_nothing_new():
  """A step refused by returns in its front box ("body", `_kept_off`) keeps
  where the nearest of them lies in its map, for the dock to name whose body
  made it (`_refuser`) -- the step's own business: what it returns, which
  its record says (`_kept_said`), is what it always was, `by` and `m`."""
  from pluggybot.humanoid.mission import HumanoidMission
  me = _fake([], pose=(1.0, 2.0, math.pi / 2))
  mi = me.mission
  mi.FRONT_HALF_M = HumanoidMission.FRONT_HALF_M
  mi.in_front = lambda a, r, reach=None: HumanoidMission.in_front(mi, a, r, reach)
  mi.front_box = lambda a, r, reach=None: HumanoidMission.front_box(mi, a, r, reach)
  # ...three returns: one in the box 0.30 m out at 0.2 rad, one nearer but wide, one past its reach
  mi.peer_returns = (5.0, np.array([0.2, 1.3, 0.0]), np.array([0.30, 0.35, 0.80]))
  kept = HumanoidBody._kept_off(me, 1.0, 0.0, 0.0, 5.0)
  assert kept == {"by": "body", "m": round(0.30 * math.cos(0.2), 3)}
  assert HumanoidBody._kept_said(kept) == kept
  assert me._step_kept["at"] == pytest.approx((1.0 + 0.30 * math.cos(math.pi / 2 + 0.2),
                                               2.0 + 0.30 * math.sin(math.pi / 2 + 0.2)))


# ---- 2. the loop: the station held, waited for, asked off ---------------------


def _beside(luca, rowan, side: float) -> None:
  """Rowan at rest `side` m beside the lobby's seat, off its way in, plug
  out; Luca without a LIDAR, its camera placing Rowan at its word."""
  at = (SEAT[0] + side, SEAT[1])
  rowan.body.x, rowan.body.y = at
  rowan.body.body_xy = at
  luca.body.sensors = "cameras"


def _goes_home_at(luca, rowan, t: float):
  def hook():
    if float(luca.data.time) >= t and rowan.body.body_xy is not None:
      rowan.body.x, rowan.body.y = rowan.home_pose[0], rowan.home_pose[1]
      rowan.body.body_xy, rowan.body.resting = None, False
  luca.body.step_hooks.append(hook)


def test_a_robot_beside_the_seat_the_steps_keep_off_holds_the_station_and_is_asked_off():
  """0.50 m beside the seat: outside every point's disc (the stub's 0.45),
  inside a body's width of the steps' way. Held "by" the station -- the
  wait's words, an existing clause -- asked off at its place, and docked once
  it has gone; 0.56 m off, outside the keep, docked at once; and with the
  LIDAR, at once, as before."""
  luca, rowan = _pair(rowan_at=None)
  _beside(luca, rowan, 0.50)
  luca.body.choose_station()
  sx, sy, _ = luca.body.charge_standoff()
  assert luca.body.peer_on_the_goal(*SEAT) is None, "the premise: no point's disc holds it"
  assert luca._bay_holder(sx, sy, SEAT)[3] == "by"
  t0 = float(luca.data.time)
  _goes_home_at(luca, rowan, t0 + 60.0)
  assert luca.body.run(luca.go_charge_routine()) is True, luca.log[-4:]
  assert _said(luca, "WAIT: Rowan is standing at rest by the charging station -- waiting up to"), luca.log
  assert luca.body.asked_off[0] == pytest.approx((SEAT[0] + 0.50, SEAT[1]))
  assert rowan.root in luca.body.reached, "one at rest asked off its place"
  assert [t >= t0 + 60.0 for t, _ in luca.body.docks] == [True]
  for side, sensors in ((0.56, "cameras"), (0.50, "lidar")):
    luca, rowan = _pair(rowan_at=None)
    _beside(luca, rowan, side)
    luca.body.sensors = sensors
    t0 = float(luca.data.time)
    _goes_home_at(luca, rowan, t0 + 60.0)
    assert luca.body.run(luca.go_charge_routine()) is True
    assert [t < t0 + 60.0 for t, _ in luca.body.docks] == [True], (side, sensors, luca.log[-3:])


class _KeptBody(_SeatBody):
  """...and a dock whose steps are refused for a robot whose body stands
  within `REFUSED_M` of the seat, never lined up -- the camera's own
  returns, or a dock begun off the standoff -- whatever the predicate read
  from the standoff."""

  REFUSED_M = 0.70
  MAX_DOCKS = 8

  def dock_routine(self):
    if len(self.docks) > self.MAX_DOCKS:
      # ...a refused dock gone round with no wait: the stub's docks take no
      # time, so the bound would never come
      raise AssertionError(f"{len(self.docks)} docks and no wait between them")
    seat = self.charge_seat()
    near = [b for b in self.world if b is not self and math.dist(b.footprint_centre(), seat) < self.REFUSED_M]
    if near:
      self.docks.append((float(self.data.time), seat))
      self.seat_refused = (near[0].handle.root, *near[0].footprint_centre(), near[0].pose_xy())
      return SEAT_KEPT
    return (yield from super().dock_routine())


def _kept_pair():
  luca, rowan = _pair(rowan_at=None)
  luca.body.__class__ = _KeptBody
  return luca, rowan


def test_a_dock_refused_for_a_robot_waits_while_it_stays_and_never_says_not_lined_up():
  """0.60 m beside the seat, outside the predicate's keep from the standoff,
  yet its first step was refused: the station is held by that robot while
  its word stays (`SEAT_HELD_MOVED_M`), waited for, asked off at its place;
  gone, the memory goes with it and the dock goes again. Never "not lined
  up", never the dock again from the standoff, and the dock's own word
  nowhere."""
  luca, rowan = _kept_pair()
  _beside(luca, rowan, 0.60)
  luca.body.choose_station()
  sx, sy, _ = luca.body.charge_standoff()
  assert luca._bay_holder(sx, sy, SEAT) is None, "the premise: the predicate reads it free"
  t0 = float(luca.data.time)
  _goes_home_at(luca, rowan, t0 + 60.0)
  assert luca.body.run(luca.go_charge_routine()) is True, luca.log[-4:]
  assert _said(luca, "WAIT: Rowan is standing at rest by the charging station -- waiting up to"), luca.log
  assert luca.body.asked_off[0] == pytest.approx((SEAT[0] + 0.60, SEAT[1]))
  assert [t >= t0 + 60.0 for t, _ in luca.body.docks] == [False, True]
  assert not any(w in line for line in luca.log for w in ("not lined up", "again from the standoff", SEAT_KEPT))
  assert luca._seat_held is None, "gone, forgotten"


class _MovedBody(_KeptBody):
  """...refused once, its refuser's word at the last refused step `MOVED_M`
  m off where it says it is at the dock's end (None: no word then)."""

  MOVED_M: float | None = 0.0
  #: ...and what befalls it once the dock has ended, or None
  AFTER = None

  def dock_routine(self):
    if self.docks:
      return (yield from _SeatBody.dock_routine(self))
    got = yield from super().dock_routine()
    root, x, y, (wx, wy) = self.seat_refused
    self.seat_refused = (root, x, y, None if self.MOVED_M is None else (wx + self.MOVED_M, wy))
    if self.AFTER is not None:
      self.AFTER()
    return got


@pytest.mark.parametrize("moved, held", [(0.09, True), (0.11, False), (None, False)])
def test_a_refuser_that_moved_on_since_its_refused_step_is_not_lined_up_by_the_memorys_own_test(moved, held):
  """At the dock's end, the refuser still standing there is the memory's
  own test (`_seat_held_by`, `SEAT_HELD_MOVED_M`): its word moved under
  0.10 m since the step refused for it holds the station, waited for; moved
  on (0.11 m), or no word of it then, the dock's old end, "not lined up",
  and the dock again from the standoff, with no wait -- in the words those
  ends always had."""
  luca, rowan = _pair(rowan_at=None)
  luca.body.__class__ = _MovedBody
  luca.body.MOVED_M = moved
  _beside(luca, rowan, 0.60)
  t0 = float(luca.data.time)
  _goes_home_at(luca, rowan, t0 + 60.0)
  assert luca.body.run(luca.go_charge_routine()) is True, luca.log[-4:]
  waited = _said(luca, "WAIT: Rowan is standing at rest by the charging station -- waiting up to")
  again = _said(luca, "GO_CHARGE again from the standoff -- it never got in: not lined up")
  assert (waited, again) == (held, not held), luca.log[-6:]
  assert [t >= t0 + 60.0 for t, _ in luca.body.docks] == [False, held]
  assert luca._seat_held is None


@pytest.mark.parametrize("how", ["down", "dead"])
def test_a_refuser_down_or_dead_since_its_refused_step_holds_nothing(how):
  """Rowan fell or died after the step refused for it, its word as good as
  where it was (B49's review): neither waited for nor asked (#731's alive,
  `KeepClear`), so the dock's old end, "not lined up", and the dock again
  from the standoff -- read off what Rowan tells the others
  (`HubLifecycle.down`, `dead`), never the sim's truth."""
  luca, rowan = _pair(rowan_at=None)
  luca.body.__class__ = _MovedBody
  _beside(luca, rowan, 0.60)

  def fell():
    if how == "down":
      rowan.body.attitude = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)
      assert rowan.down()
    else:
      rowan.dead = {"t": float(rowan.data.time), "cause": "flat", "why": ""}
  luca.body.AFTER = fell
  t0 = float(luca.data.time)
  _goes_home_at(luca, rowan, t0 + 60.0)
  assert luca.body.run(luca.go_charge_routine()) is True, luca.log[-4:]
  assert not _said(luca, "WAIT: "), luca.log[-6:]
  assert _said(luca, "GO_CHARGE again from the standoff -- it never got in: not lined up")
  assert [t >= t0 + 60.0 for t, _ in luca.body.docks] == [False, False]
  assert luca._seat_held is None


def test_a_dock_refused_for_a_robot_that_never_goes_waits_its_bound_in_words_it_had():
  """Rowan never goes: the wait runs its bound (1,386 s), and the trip ends
  in the words a wait that gave up always had -- what the site counts a
  failed approach off (`GO_CHARGE: `) and the mind reads back -- with no
  dock tried again, and none of the dock's own word."""
  luca, rowan = _kept_pair()
  _beside(luca, rowan, 0.60)
  t0 = float(luca.data.time)
  assert luca.body.run(luca.go_charge_routine()) is False
  waited = float(luca.data.time) - t0
  assert luca.charge_failure == ("never reached the charging station -- Rowan was standing at rest by it; "
                                 f"I waited {luca.last_bay_wait['s']:.0f} s for it to leave, 3x how long one "
                                 "charge usually takes"), luca.charge_failure
  assert luca.last_bay_wait["why"] == "bound" and waited >= luca.last_bay_wait["bound"]
  assert len(luca.body.docks) == 1
  assert _said(luca, "GO_CHARGE: never reached the charging station -- Rowan was standing at rest by it")
  assert not any(SEAT_KEPT in line or "not lined up" in line for line in luca.log)


def test_a_refuser_whose_word_moves_while_it_stays_in_the_way_ends_the_trip_at_the_stations_bound():
  """The trip's loop -- dock, refused, wait, dock -- where the memory lets go
  every time: Rowan's word moves 0.12 m every 1.5 s while its body stays in
  the steps' way, so each wait finds the station free within a poll and the
  next dock is refused again. Every refusal comes back to the loop's top in
  the same instant, held by the robot it just named, so every turn is a wait
  counted on THIS station's clock (from its first wait or refusal, as #346's
  wait counts): the trip ends at that bound, in the words a wait that gave up
  always had -- never on the pack."""
  luca, rowan = _kept_pair()
  luca.body.REFUSED_M, luca.body.MAX_DOCKS = 0.80, 5000
  _beside(luca, rowan, 0.60)
  at = rowan.body.body_xy
  flick = {"next": float(luca.data.time) + 1.5, "out": False}

  def hook():
    if float(luca.data.time) >= flick["next"]:
      flick["next"] += 1.5
      flick["out"] = not flick["out"]
      rowan.body.x = rowan.body.body_xy[0] = at[0] + (0.12 if flick["out"] else 0.0)
  rowan.body.body_xy = list(at)
  luca.body.step_hooks.append(hook)
  t0 = float(luca.data.time)
  assert luca.body.run(luca.go_charge_routine()) is False
  docks = [t for t, _ in luca.body.docks]
  assert len(docks) > 100, "the memory let go, and the dock went again"
  bound = luca.last_bay_wait["bound"]
  assert luca.last_bay_wait["why"] == "bound" and float(luca.data.time) - docks[0] <= bound + 2.0
  assert float(luca.data.time) - t0 >= bound
  assert luca.charge_failure.startswith("never reached the charging station -- Rowan was standing at rest by "
                                        "it; I waited "), luca.charge_failure
  assert _said(luca, "WAIT: gave up on the charging station after")
  assert not any(SEAT_KEPT in line or "not lined up" in line for line in luca.log)
  # ...said once: a wait, the station free once, given up -- never a line a turn
  waits = [line for line in luca.log if "WAIT: " in line]
  assert [sum(w in line for line in waits) for w in ("waiting up to", "is free after", "gave up on")] == [1, 1, 1]
  assert len(waits) == 3, waits[:6]
