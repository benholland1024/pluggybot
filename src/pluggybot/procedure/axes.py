"""The motor-and-sensor level: named AXES a program may move and named
SENSORS it may read (issue #166).

A real servo takes a setpoint, a lead screw takes a target at a bounded
speed, a motor controller takes (v, w). That is the finest grain an agent's
program can honestly reach on real hardware, and it is the grain here:
`move(axis, target)` walks ONE actuator's setpoint through
`Body.ramp_routine` (the ramping rule, inside the primitive), and
`read(sensor)` is one scalar off the world. Nothing below this level is
reachable from a program -- the fence in tests/test_procedure.py lists who
writes `data.ctrl`, and this module is not on it.

Both are REGISTRIES, not constants: a new tool or body adds its entries
and the language does not change. A body's own axes are always present --
the humanoid's arm joints (`BODY_AXES`) -- and its senses.
"""

import math
from dataclasses import dataclass
from typing import Callable

from pluggybot.perception.watch import WATCH_HZ
from pluggybot.tick import Routine


@dataclass(frozen=True)
class Axis:
  """One position setpoint a program may move, with its envelope."""

  name: str
  lo: float
  hi: float
  speed: float                  # units per second, the setpoint's ceiling
  unit: str
  doc: str
  #: how to run it: (life, target) -> Routine. Default: one actuator by name.
  actuator: str = ""
  run: Callable[..., Routine] | None = None
  #: what it is commanded to, where that is not one actuator's ctrl:
  #: (life) -> float, in the axis's own units (`setpoints`)
  setpoint: Callable[..., float] | None = None


@dataclass(frozen=True)
class Sensor:
  """One scalar a program may read, measured off the world. ⚠ AS THE BODY
  LAST MEASURED IT: a read draws on no part's noise and poses nothing, so a
  read nobody acts on moves the flight not at all (#554, #721)."""

  name: str
  read: Callable[..., float]    # (life) -> float
  doc: str
  #: how often its part measures it afresh while the body moves, s -- a read
  #: takes the part's last measurement; what a hand's move may stop on, read
  #: no oftener (#554) -- or None for what a verb last reported, which no
  #: move changes, and for the feet's heading (`FEET_SENSORS`)
  every_s: float | None = None
  #: how far into a move a stop condition first reads it, s: a hand's force
  #: as a move begins reads the move (`FORCE_FROM_S`, #631)
  from_s: float = 0.0


#: How often a hand's readings are fresh while it moves, s: once a command
#: of its arm's (`humanoid.reach.EVERY_S`, which a test holds this to) --
#: its place off its encoders through its model of itself, its force off
#: the whole body's balance (#547), its gripper's word -- and the clock
#: they are read by.
HAND_EVERY_S = 0.01
#: A HAND'S FORCE AS A MOVE BEGINS READS THE MOVE (#631): a stop condition on
#: one reads it from this far into the move, s. A carry or a pull is read as
#: still (`humanoid.reach.HELD_PHASES`), and its first commands read 13-16 N
#: in free air -- it starts from where the hand IS, a step off its hold --
#: and 9 or under from 0.1 s on.
FORCE_FROM_S = 0.1
#: ...and after that a hand moving through free air reads up to this, N, on
#: any one axis: flown on a bare floor (`humanoid_spike.py --moving`), 18
#: reaches, carries and pulls, either hand, read 9.9 at most (a reach to the
#: floor in a deep bow; a carry 8.9) and 6 or under on every other reach.
#: Taken as still, the same reaches read 11-14 N as they swung out, and a
#: stop at 3 N stopped one by the robot's side (Luca's, from 11-03 on).
MOVING_N = 12.0


def _ramp(actuator: str, settle: float = 0.5):
  def run(life, target: float) -> Routine:
    axis = next(a for a in AXES.values() if a.actuator == actuator)
    # THIS robot's (issue #167): the handle says which
    act = life.model.actuator(life.body.handle.el(actuator)).id
    return (yield from life.body.ramp_routine(act, float(target), axis.speed,
                                              settle=settle))
  return run


def _held(actuator: str):
  """What the body holds one of its joints to (`Body.setpoint`): a torque
  motor's `ctrl` is no setpoint."""
  return lambda life: life.body.setpoint(life.body.actuator(actuator))


#: Every axis a program may move, by name: the humanoid's arm joints
#: (`_humanoid_axes`, below).
AXES: dict[str, Axis] = {}


SENSORS: dict[str, Sensor] = {
  "battery.frac": Sensor("battery.frac", lambda life: float(life.battery.fraction),
                         "pack fraction, 0..1"),
  "battery.wh": Sensor("battery.wh", lambda life: float(life.battery.energy_wh),
                       "pack energy, Wh"),
  "points": Sensor("points", lambda life: float(life.ledger.balance())
                   if life.ledger is not None else 0.0, "the balance"),
  "time": Sensor("time", lambda life: float(life.data.time), "sim seconds",
                 every_s=HAND_EVERY_S),
}
#: What every body reads (issue #387): its pack, its wallet and the clock.
#: (The quadruped's bumper read the contact list, a stand-in no sense of the
#: humanoid's took up: #502.)
BODY_SENSORS = ("battery.frac", "battery.wh", "points", "time")


# ---- the humanoid's hands (issue #493) -------------------------------------------
#
# A hand's place and force are said in the body's STANCE frame (`Body.
# stance`): from the floor between its feet, x ahead, y to its left, z up, m
# -- what a procedure reaches in, so it needs no trigonometry to say "in
# front of me". A verb's report is read as sensors too (`life.reports`, the
# last of each verb's): the language returns numbers only through `read`.

#: The humanoid's two hands, by the names a verb takes them by.
HANDS = ("left", "right")


def in_stance(life, p, point: bool = True) -> tuple[float, float, float]:
  """A believed world point (or, `point` False, a direction) in the body's
  stance frame."""
  x, y, yaw = life.body.stance
  c, s = math.cos(yaw), math.sin(yaw)
  dx, dy = (p[0] - x, p[1] - y) if point else (p[0], p[1])
  return c * dx + s * dy, -s * dx + c * dy, float(p[2])


def from_stance(life, p, point: bool = True) -> tuple[float, float, float]:
  """A stance-frame point (or direction) in the believed world frame."""
  x, y, yaw = life.body.stance
  c, s = math.cos(yaw), math.sin(yaw)
  wx, wy = c * p[0] - s * p[1], s * p[0] + c * p[1]
  return (wx + x, wy + y, float(p[2])) if point else (wx, wy, float(p[2]))


class NoReading(LookupError):
  """A sensor read before anything gave it a value: a verb's report read
  before the verb ran or after its last call failed, or a number it could
  not give (#630). The language stops the run, saying which."""


#: Why a verb's report holds no reading (#630, #686): one word for the
#: whole of it -- its last call failed (`steps.forget_readings`) -- or, a
#: `measure`'s, each end's own.
UNREAD = "unread"


def unread(verb: str, key: str, life) -> str:
  """Why `verb`'s last report holds no `key`: what that report says
  (`UNREAD`), or, where no call of it left one, that it has not run --
  never that after a call of it that failed (#686)."""
  why = ((getattr(life, "reports", None) or {}).get(verb) or {}).get(UNREAD)
  if isinstance(why, dict):
    why = why.get(key)
  return why or f"`{verb}` has not run"


def reported(verb: str, key: str, life) -> float:
  """One number of a verb's last report (`life.reports`), or why it has none."""
  rep = (getattr(life, "reports", None) or {}).get(verb)
  if rep is None or key not in rep:
    raise NoReading(f"{verb}.{key} has no reading: {unread(verb, key, life)}")
  return float(rep[key])


def measured(key: str, taller: bool = False):
  """An `object.*` sensor's read: the last `measure`'s number -- or, with
  `taller` (#636), 1 where something taller stood past that end, the free
  surface's, and 0 where the camera saw the top stop -- or why it gave none
  (#630, its report's `unread`): it saw no top, or the look at that end
  stopped short of it."""
  name = f"object.{key}_taller" if taller else f"object.{key}"

  def read(life) -> float:
    rep = (getattr(life, "reports", None) or {}).get("measure")
    if rep is not None and key in rep:
      return float(key in rep.get("taller", ())) if taller else float(rep[key])
    raise NoReading(f"{name} has no reading: {unread('measure', key, life)}")
  return read


def _hand_sensed(side: str, k: int):
  """`<side>.<x|y|z>`: the hand's place as its arm's loop last read it
  (`Body.hand_sensed`, at most `HAND_EVERY_S` old), never read afresh
  (#721) -- and where that loop is not reading (before its first reading,
  or while a get-up has the legs), no reading."""
  def read(life) -> float:
    at = life.body.hand_sensed(side)
    if at is None:
      why = ("you are getting up, and your arm reads where its hand is again once you "
             "stand" if life.body.posture == "getting_up" else
             f"your {side} arm has not read where its hand is yet")
      raise NoReading(f"{side}.{'xyz'[k]} has no reading: {why}")
    return in_stance(life, at)[k]
  return read


def _hand_force(side: str, k: int):
  return lambda life: in_stance(life, life.body.hand_force(side), point=False)[k]


for _s in HANDS:
  for _k, _a in enumerate("xyz"):
    SENSORS[f"{_s}.{_a}"] = Sensor(
      f"{_s}.{_a}", _hand_sensed(_s, _k),
      f"where your {_s} hand's grip is, m, your stance frame ({_a})", every_s=HAND_EVERY_S)
    SENSORS[f"{_s}.f{_a}"] = Sensor(
      f"{_s}.f{_a}", _hand_force(_s, _k),
      f"the force your {_s} hand pushes with, N, your stance frame ({_a}), off your "
      "motor currents less your own weight, your joints' friction and your body's own "
      "motion -- your whole body's while that hand is out and you stand, else its arm's "
      f"alone; it reads truest held still, and moving through the air up to {MOVING_N:g} "
      "N with nothing touched", every_s=HAND_EVERY_S, from_s=FORCE_FROM_S)
  SENSORS[f"{_s}.held"] = Sensor(
    f"{_s}.held", (lambda side: lambda life: 1.0 if life.body.gripped(side) else 0.0)(_s),
    f"1 while your {_s} gripper says it holds something: its jaws stopped short of "
    "closed, squeezing", every_s=HAND_EVERY_S)
  SENSORS[f"{_s}.gap"] = Sensor(
    f"{_s}.gap", (lambda side: lambda life: life.body.grip_gap(side))(_s),
    f"how far apart your {_s} gripper's jaws are, m: what it holds, how wide",
    every_s=HAND_EVERY_S)
for _k, _a in enumerate("xyz"):
  SENSORS[f"spot.{_a}"] = Sensor(
    f"spot.{_a}", (lambda key: lambda life: reported("spot", key, life))(_a),
    f"where the tag the last `spot` saw is, m, your stance frame ({_a}): the middle "
    "of the face it read")
  SENSORS[f"spot.n{_a}"] = Sensor(
    f"spot.n{_a}", (lambda key: lambda life: reported("spot", key, life))(f"n{_a}"),
    f"the way into that face ({_a}): a unit vector from it into the thing it is "
    "printed on")
  SENSORS[f"spot.e{_a}"] = Sensor(
    f"spot.e{_a}", (lambda key: lambda life: reported("spot", key, life))(f"e{_a}"),
    f"which way that face's edges run ({_a}): a unit vector along one of them, the "
    "other at right angles to it and to the face's look")
SENSORS["spot.range"] = Sensor(
  "spot.range", lambda life: reported("spot", "range", life),
  "how far that tag was from the camera, m")
#: What the humanoid's procedures read (#493): the clock, each hand's place,
#: its force and its gripper's word, and the last `spot`'s tag.
HAND_SENSORS = (("time",) + tuple(f"{s}.{k}" for s in HANDS
                                  for k in ("x", "y", "z", "fx", "fy", "fz", "held", "gap"))
                + tuple(f"spot.{k}" for k in ("x", "y", "z", "nx", "ny", "nz", "ex", "ey", "ez",
                                              "range")))

#: A tag WATCHED while the body moves (#554's stage 2, `Body.watch`): the
#: newest reading the robot has -- whether its picture shows the tag -- and
#: where the newest picture that showed it put the tag, how its face looked
#: and how long ago; fresh at the camera's rate (`perception.watch`).
WATCH_EVERY_S = 1.0 / WATCH_HZ


def _sighting(name: str, life) -> dict:
  got = life.body.sighting()
  if got is None:
    raise NoReading(f"{name} has no reading: {unread('watch', name, life)}")
  return got


def _last_seen(name: str, life) -> dict:
  got = _sighting(name, life)
  if got["last"] is None:
    raise NoReading(f"{name} has no reading: tag {got['tag']} has not been seen since "
                    "`watch` began")
  return got["last"]


def _watched(name: str, k: int, key: str | None):
  """`watch.<a>` off the newest picture that showed the tag: its place
  (`key` None), or its `normal` or `edge`, in the stance frame now."""
  def read(life) -> float:
    last = _last_seen(name, life)
    if key is None:
      return in_stance(life, (last["x"], last["y"], last["z"]))[k]
    return in_stance(life, last[key], point=False)[k]
  return read


for _k, _a in enumerate("xyz"):
  SENSORS[f"watch.{_a}"] = Sensor(
    f"watch.{_a}", _watched(f"watch.{_a}", _k, None),
    f"where the tag you watch was in the newest picture that showed it, m, your stance "
    f"frame ({_a}): the middle of the face it read", every_s=WATCH_EVERY_S)
  SENSORS[f"watch.n{_a}"] = Sensor(
    f"watch.n{_a}", _watched(f"watch.n{_a}", _k, "normal"),
    f"the way into that face ({_a}): a unit vector from it into the thing it is "
    "printed on", every_s=WATCH_EVERY_S)
  SENSORS[f"watch.e{_a}"] = Sensor(
    f"watch.e{_a}", _watched(f"watch.e{_a}", _k, "edge"),
    f"which way that face's edges ran ({_a}): a unit vector along one of them",
    every_s=WATCH_EVERY_S)
SENSORS["watch.range"] = Sensor(
  "watch.range", lambda life: float(_last_seen("watch.range", life)["range"]),
  "how far that tag was from the camera then, m", every_s=WATCH_EVERY_S)
SENSORS["watch.seen"] = Sensor(
  "watch.seen", lambda life: 1.0 if _sighting("watch.seen", life)["seen"] else 0.0,
  "1 while your newest picture shows the tag you watch, 0 while it does not: out of "
  "view, or hidden -- by your own hand too", every_s=WATCH_EVERY_S)
SENSORS["watch.age"] = Sensor(
  "watch.age", lambda life: float(life.data.time) - _last_seen("watch.age", life)["at"],
  "how long ago the newest picture that showed it was taken, s: how old `watch.x` and "
  "the rest are", every_s=WATCH_EVERY_S)
#: ...what a procedure with a watch reads.
WATCH_SENSORS = tuple(f"watch.{k}" for k in ("x", "y", "z", "nx", "ny", "nz", "ex", "ey", "ez",
                                             "range", "seen", "age"))

# The humanoid's arm joints: each an axis (the motor level a hand's verbs
# are built from), walked by `Body.ramp_routine`. ⚠ No sensor reads one:
# the quadruped's arm's read the simulator's `qpos`, a stand-in no new sense
# extended -- a hand's place is read off its encoders through the robot's
# model of itself (`left.x`, `Body.hand_sensed`).
#: How fast a humanoid's arm joint is walked, rad/s (`humanoid.reach.JOINT_RATE`).
HUMANOID_SLEW = 1.0


def _humanoid_axes() -> tuple[str, ...]:
  from pluggybot.humanoid import model as hm
  names = []
  for s in HANDS:
    for j in hm.ARM:
      name = f"{s}_{j}"
      lo, hi = hm.joint_range(name)
      AXES[name] = Axis(name, float(lo), float(hi), HUMANOID_SLEW, "rad",
                        f"your {s} arm's {j.replace('_', ' ')} joint", actuator=name,
                        run=_ramp(name), setpoint=_held(name))
      names.append(name)
  return tuple(names)


HUMANOID_JOINTS = _humanoid_axes()
#: Each body's own axes, present whatever it holds.
BODY_AXES = {"humanoid": HUMANOID_JOINTS}
#: ...and how far short of where it was going the last `move_hand` ended,
#: by the hand's own reading, however it ended (#774 (b): its words had
#: named a cause, "what it holds or pushes on", that nothing measured).
MOVE_HAND_SENSORS = ("move_hand.short",)
SENSORS["move_hand.short"] = Sensor(
  "move_hand.short", lambda life: reported("move_hand", "short", life),
  "how far short of where it was going your hand's grip ended in the last `move_hand`, "
  "m, as your hand reads its place")
#: ...and the reports of a pull (#493, the force move #525): how far it
#: went, the hardest it pushed, whether it ended held fast by what it pulls
#: (#650: until it, nothing a served robot reads told that from out of
#: reach), out of reach (#744: Rowan asked which), or with one of its own
#: arm's joints on its stop (#744: held fast there, Luca read the lid's open
#: stop), and the way the hand was going at its end.
PULL_SENSORS = ("pull.moved", "pull.force", "pull.held", "pull.reach", "pull.joint_end",
                "pull.dx", "pull.dy", "pull.dz")
SENSORS["pull.moved"] = Sensor(
  "pull.moved", lambda life: reported("pull", "moved", life),
  "how far the last `pull` took the hand from where it began, m")
SENSORS["pull.force"] = Sensor(
  "pull.force", lambda life: reported("pull", "force", life),
  "the hardest the last `pull` pushed along its way, N, as your hand felt it")
SENSORS["pull.held"] = Sensor(
  "pull.held", lambda life: reported("pull", "held", life),
  "1 if the last `pull` ended held fast by what it pulls, as your hand felt it -- none of "
  "your arm's joints at the end of its range -- 0 if something else stopped it")
SENSORS["pull.reach"] = Sensor(
  "pull.reach", lambda life: reported("pull", "reach", life),
  "1 if the last `pull` stopped because your hand could reach no further that way, 0 if "
  "something else stopped it")
SENSORS["pull.joint_end"] = Sensor(
  "pull.joint_end", lambda life: reported("pull", "joint_end", life),
  "1 if one of your arm's joints read at the end of its range as the last `pull` stopped -- "
  "that joint turns no further that way, so your own arm can hold your hand there as fast "
  "as what it pulls -- 0 if none did")
#: ...and where the last step took the stance (#525), in the stance frame
#: it stood in before: what a place read before it is turned into.
STEP_SENSORS = ("step.dx", "step.dy", "step.turn")
SENSORS["step.dx"] = Sensor(
  "step.dx", lambda life: reported("step", "dx", life),
  "how far ahead your feet went in the last `step`, m, in the stance frame you stood in "
  "before it")
SENSORS["step.dy"] = Sensor(
  "step.dy", lambda life: reported("step", "dy", life),
  "how far to your left your feet went in the last `step`, m, in that frame")
SENSORS["step.turn"] = Sensor(
  "step.turn", lambda life: reported("step", "turn", life),
  "how far you turned in the last `step`, rad (left, +)")
#: ...and the way the feet face, as the robot believes it (`Body.stance`), in
#: the heading `face` and `find.facing` are told in: `face` closes on the
#: pelvis, and the feet a `step`'s turn is counted from stood 3-12 deg off it.
#: ⚠ LIVE, YET NO MOVE STOPS ON IT (`steps.guard_sensor`): a reach's posture
#: can turn the feet (#746), but it wraps at +-pi and a stop condition
#: compares plain numbers (`steps._guarded_routine`).
FEET_SENSORS = ("stance.heading",)


def _feet_heading(life) -> float:
  h = life.body.stance[2]
  return math.atan2(math.sin(h), math.cos(h))


SENSORS["stance.heading"] = Sensor(
  "stance.heading", _feet_heading,
  "which way your feet face, rad, in your map, as you believe it: the heading a `step`'s "
  "`turn` turns from")
#: ...and where the stance went while the last `reach` and `withdraw` ran
#: (#746: a posture swivelled Luca's feet 15-26 deg, and nothing it read
#: said so), as `step.*` say it: in the frame it stood in before, by its
#: legs' reckoning (`Body.reckoned`).
STANCE_SENSORS = tuple(f"{v}.{k}" for v in ("reach", "withdraw") for k in ("dx", "dy", "turn"))
for _v in ("reach", "withdraw"):
  SENSORS[f"{_v}.dx"] = Sensor(
    f"{_v}.dx", (lambda verb: lambda life: reported(verb, "dx", life))(_v),
    f"how far ahead your feet went while your last `{_v}` ran, m, in the stance frame you "
    "stood in before it")
  SENSORS[f"{_v}.dy"] = Sensor(
    f"{_v}.dy", (lambda verb: lambda life: reported(verb, "dy", life))(_v),
    f"how far to your left your feet went while your last `{_v}` ran, m, in that frame")
  SENSORS[f"{_v}.turn"] = Sensor(
    f"{_v}.turn", (lambda verb: lambda life: reported(verb, "turn", life))(_v),
    f"how far your feet turned while your last `{_v}` ran, rad (left, +)")
#: ...and where the last `find` found its place (#559, a served humanoid's:
#: what it walks up to with `drive_to` and `face`), in its MAP, as the
#: address it searched round is -- never the stance frame a hand's are in.
FIND_SENSORS = ("find.x", "find.y", "find.facing")
SENSORS["find.x"] = Sensor(
  "find.x", lambda life: reported("find", "x", life),
  "where the tag the last `find` found is, m, in your map (x), as its address was given")
SENSORS["find.y"] = Sensor(
  "find.y", lambda life: reported("find", "y", life),
  "where that tag is, m, in your map (y)")
SENSORS["find.facing"] = Sensor(
  "find.facing", lambda life: reported("find", "facing", life),
  "which way that tag's face looks, rad, in your map: out of it, toward where it is read "
  "from")
#: ...and what `measure` saw (#493, the arm with sight): a flat top's height
#: and where it ends, the stance frame.
OBJECT_ENDS = ("near", "far", "left", "right")
MEASURE_SENSORS = (("object.top", "object.under") + tuple(f"object.{k}" for k in OBJECT_ENDS)
                   + tuple(f"object.{k}_taller" for k in OBJECT_ENDS))
for _k, _doc in (("top", "the height of the flat top `measure` last saw, m"),
                 ("under", "1 if that top is the one under the point `measure` looked at; 0 if "
                  "its camera saw too little of a flat top there, or too little of it to read "
                  "where it ends, and that top is the one `measure` reads round that point "
                  "instead"),
                 ("near", "how far ahead that top begins, m"),
                 ("far", "how far ahead that top ends, m"),
                 ("left", "how far to your left that top reaches, m"),
                 ("right", "how far to your left its right edge is (negative: to your right), m")):
  SENSORS[f"object.{_k}"] = Sensor(f"object.{_k}", measured(_k), _doc)
for _k in OBJECT_ENDS:
  SENSORS[f"object.{_k}_taller"] = Sensor(
    f"object.{_k}_taller", measured(_k, taller=True),
    f"1 if something taller stands just past that top's {_k} end, where its free surface "
    "stops (the top may go on behind it); 0 if your camera saw the top stop there")
for _k, _a in enumerate("xyz"):
  SENSORS[f"pull.d{_a}"] = Sensor(
    f"pull.d{_a}", (lambda key: lambda life: reported("pull", key, life))(f"d{_a}"),
    f"the way your hand was going at the end of the last `pull` ({_a}), your stance "
    "frame: a unit vector, where what it held let it go")


#: ...and the store's register, where a world has a checkout (#764, the
#: checkout's call 3a): what a networked store tells its robot of the sale
#: its scanner feeds -- how many lines it holds, each a code the scanner read
#: (`activity.scanner.Scanner.reads`) since the job was taken, never where
#: anything is. Fresh at each of the scanner's checks.
REGISTER_SENSORS = ("register.lines",)


def _register_lines(life) -> float:
  """The register's lines for this sale: the checkout's scanner's, among the
  world's activities (`HubLifecycle.activities`, a pair's both robots'),
  counted from the job's take as its grade counts them
  (`HubLifecycle.sale_since`), or why there are none."""
  from pluggybot.home.checkout import COUNTER
  for act in (getattr(life, "activities", None) or ()):
    if getattr(act, "name", None) == COUNTER and hasattr(act, "lines"):
      since = life.sale_since(COUNTER) if hasattr(life, "sale_since") else None
      return float(act.lines if since is None
                   else sum(len(ts) for ts in act.reads(since=since).values()))
  raise NoReading("register.lines has no reading: this world has no register")


def _scanner_check_s() -> float:
  from pluggybot.activity.scanner import CHECK_S
  return CHECK_S


SENSORS["register.lines"] = Sensor(
  "register.lines", _register_lines,
  "how many lines the store's register holds for the sale at its checkout: one for each "
  "time its scanner read a code since the job there was taken, or since the items were "
  "set out while nobody has taken it",
  every_s=_scanner_check_s())


#: ...and whether the last of each hand's move stopped on its reading
#: (#554, `until`): 1 where it did, 0 where it ended otherwise.
STOPPED_SENSORS = ("reach.stopped", "move_hand.stopped", "pull.stopped")


def _stopped(verb: str):
  def read(life) -> float:
    got = ((getattr(life, "reports", None) or {}).get("stopped") or {}).get(verb)
    if got is None:
      raise NoReading(f"{verb}.stopped has no reading: {unread(verb, 'stopped', life)}")
    return float(got)
  return read


for _v in ("reach", "move_hand", "pull"):
  SENSORS[f"{_v}.stopped"] = Sensor(
    f"{_v}.stopped", _stopped(_v),
    f"1 if your last `{_v}` stopped on its `until`, 0 if it ended otherwise")


def setpoints(life) -> dict[str, float]:
  """What every axis is COMMANDED to, the body's own. What a death reads
  (issue #362). A setpoint, not a position: a joint stalled against
  something reads what it was asked for, and the gap is the finding. An
  axis the body has no actuator for (the stub's) is left out."""
  out: dict[str, float] = {}
  for axis in AXES.values():
    try:
      value = (axis.setpoint(life) if axis.setpoint is not None
               else life.body.setpoint(life.body.actuator(axis.actuator)))
    except KeyError:
      continue
    out[axis.name] = round(value, 4)
  return out


def describe() -> dict:
  """The registries as data, for a prompt and for a validator's message."""
  return {"axes": [{"name": a.name, "lo": a.lo, "hi": a.hi, "speed": a.speed,
                    "unit": a.unit, "doc": a.doc}
                   for a in AXES.values()],
          "sensors": [{"name": s.name, "doc": s.doc} for s in SENSORS.values()]}
