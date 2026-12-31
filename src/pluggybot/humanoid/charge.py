"""Charging by its cable (issue #559, stage 2; SimNotes, "The humanoid's
charging station"): how a humanoid plugs itself in at a station
(`activity.station`) and unplugs. OUR routine, never one it learns (Ben's
call 1: charging is how it survives), off its own senses alone -- the
station off its two tags (`fit`), its port off its model of itself
(`port`), whether the connector mated off its pack's charge current
(`Body.charging`).

THE PLUG-IN (`plug_in_routine`), its right hand, standing at the seat:
  each try off a look of its own, taken standing still, the station carried
  from that instant as its feet would carry it (`_carried`, #596) and the
  port read afresh at each move;
  the hand on the parked plug's line short of its grip, jaws upright, the
  fingers across it (`GRIPS`, the first that gets round it);
  open, slid along the plug's axis over the parked plug to its grip --
  ⚠ NEVER IN FROM ITS SIDE: the arm's swing up to a grasp beside the
    station read 35-49 N of force it was not feeling, and stopped short;
  shut on it, carried to 5 cm off the port as the body then stands, and
  pushed to the body (`PUSH_N`): the funnel round the port takes it within
  15 mm, and a miss is fetched again and pushed a step to one side.
THE UNPLUG (`unplug_routine`), from its seat -- backed off to it first
  where a charge crept it in (`UNPLUG_IN_M`), after a charge its own clock
  says was long enough to creep, first a step straight back and a look of
  its own (`crept`, #703's option 2) --: the open jaws slid along
  the seated plug from behind its back, shut, pulled straight off past the
  connector's 20 N (`UNPLUG_N`), carried to the cup's mouth -- the balancer
  takes it from there -- and let go; tried again once from a look of its own.
LOST (`HumanoidBody.lost_routine`): no station where the belief puts it; it
  looks for its tags by its head's camera, round where it stands and then
  outward from where it believes the station is, and seen, walks nearer by
  what it saw (`rough`) until a look fits the station near enough to fix the
  belief by (`LOST_*`, `NEAR_*`).
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity import station as st
from pluggybot.body import RackPose
from pluggybot.humanoid.arms import GRIP_MIN_N, frame
from pluggybot.perception.imu import TAU_S
from pluggybot.perception.tags import STATION_TAG_IDS

#: The hand that plugs in: the port is right of the trunk's middle.
SIDE = "right"
#: The squeeze, N, of the Dex1-1's 5-120: the plug weighs 0.5 N and the
#: balancer pulls 2; and to unplug it, past the connector's 20 N (at 40 the
#: plug slipped out of the jaws).
GRIP_N, UNPLUG_GRIP_N = 40.0, 80.0
#: How the hand takes the parked plug, tried in turn until one gets round
#: it: the fingers swung this far forward of straight across, rad, about the
#: jaws' line -- the pads still pinch it from above and below -- and the
#: grip this far behind its face, m. MEASURED, 140 seats over what the seat
#: check accepts (`SEAT_*`), each started there: straight across at the
#: jack's back end the plug went in from 110 -- 3 cm and more behind the
#: seat the arm reached the plug only bowed, the wrist bent past 90 deg, and
#: the hand stopped short of it -- swung 20 deg from 140. ⚠ THE SWUNG GRIP
#: FURTHER BACK, 45 MM: at the jack's back end the gripper's housing met the
#: belly with the plug 21 mm off the port, past the catch's 15; at 50 the
#: pads' far edge came 4 mm off the station's boss, and walked in from
#: across the house, 12 first pushes in 15 were made with a hand that had
#: shut on the boss. ⚠ STRAIGHT ACROSS AFTER IT: of the seats the swung hand
#: missed, 3 cm in and 4-6 cm to the right, its way in along the fingers
#: pressed on the trunk.
GRIPS = ((math.radians(20.0), 0.045), (0.0, st.GRIP_BACK_M))
#: A squeeze holds the plug only where its jaws stop this near the jack's
#: width, m (the gripper's encoder reads the gap to about a millimetre):
#: on the boss, 40 mm across, a squeeze held and the hand pushed nothing.
#: Shut wider, the hand opens, draws back this far along the plug, m, and
#: shuts again, once: the station's fit is 1-2 cm off along the plug (its
#: tags' range off the colour camera), and the grip's pads end 12 mm off
#: the boss.
PLUG_GAP_TOL_M, BOSS_BACK_M = 0.004, 0.025
#: Nearer the station than its seat the tags are under the colour camera's
#: view (54 deg below level at the seat itself), so a look there that sees
#: no pair is taken again bowed this far, rad: fitted on the look from
#: before its last step instead, the step's odometry put the hand 2-3 cm off
#: along the plug, and both grips shut on the boss.
LOW_LOOK_RAD = 0.2
#: Where the hand takes the plug's line, m short of its grip on it, and
#: where it carries it to, m off the port.
LINE_BACK_M, OUT_M = 0.10, 0.05
#: The push to the body, N and m: from 1 cm off the port, until the hand
#: feels this or has gone this far. ⚠ LET GO WHERE IT STOPS, PRESSED ON THE
#: BODY: the arm's spring slides the hand 6-11 mm to the right and 4-6 mm
#: down as it pushes, the plug well inside the port's 22 mm all the same;
#: put back on its line after, or pushed again from as far across, the plug
#: was let go 9-12 mm off the body, near the port's 15, and of 140 seats'
#: let-goes the port missed 20 and 26 where it missed 1 (#596).
PUSH_N, PUSH_M, PUSH_FROM_M = 10.0, 0.03, 0.010
#: ...and a miss -- the balancer takes the plug home, and the hand fetches
#: it again -- pushed this far to one side, m, along the fingers: the one
#: way the jaws leave the plug free (they centre it across the other).
SEARCH_M = (-0.012, 0.012, -0.024)
TRIES = 4
#: The balancer's walk home with the plug, s (0.25 m at 0.25 m/s, its swing
#: and its cup's draw-in): at 2.5 the hand closed on the plug's place before
#: it was there, 2 tries in 15.
PARK_WAIT_S = 4.0
#: The first try's look is taken standing still this long, s (a later one's
#: after `PARK_WAIT_S`): the trunk's tilt is its IMU's filter's, which for a
#: second or two after a step read it 0.4-0.6 deg off, and through the 0.9 m
#: from its soles up to the station's tags that put the station 5-12 mm off;
#: three of the filter's time constants on, 0.05 deg (#596).
LOOK_SETTLE_S = 3.0 * TAU_S
#: The pull that unplugs it, N, past the connector's hold (`st.BREAK_N`):
#: standing, the robot pulls about 35 N.
UNPLUG_N = 30.0
#: ...and where it lets the plug go, m short of its seat in the cup: the
#: cup's mouth (`st.CUP_MOUTH_M`) and the station's fit, 1-2 cm off along
#: the plug.
CUP_SHORT_M = 0.025
#: The seat's tolerance, m and rad: off it further, the robot steps again.
#: Its walker's least step is a stride (`step_routine`), and the carry takes
#: a plug a few cm across. ⚠ NEARER THE STATION ONLY
#: `SEAT_IN_M`: 4.9 cm in from its seat, a robot's hand swung into the
#: station's box on its way to the plug.
SEAT_TOL_M, SEAT_IN_M, SEAT_TOL_RAD = 0.06, 0.03, math.radians(6.0)
#: ...in at most this many looks and steps (the last a look alone).
SEAT_STEPS = 6
#: The unplug begins at its seat too, and further in than this, m, it backs
#: off to it first: plugged in, the balancer's 2 N on the port creeps a
#: standing robot in toward the station, 7.5 mm a minute and turning it left
#: (SimNotes, "The unplug after a long charge"), until its plug meets the
#: station `CREEP_MOST_M` past its seat after 20-25 minutes, where the arm's way out
#: behind the plug drove its jaw into the wall beside the station (304 N) and
#: the station's box (#703). Its hand got behind the plug from 9 cm in, never
#: from 10.4 (`CREPT_AFTER_S`); nearer than
#: this its walker's step back would not move it
#: (`humanoid.body.STEP_SHORT_M`). It backs off without turning, in this many
#: steps at most: turned on the spot first, as the dock's line-up turns, a
#: robot pinned there would swing its plug across the box's face, which the
#: port lets go to past 20 N; one step back came 14.9 cm out to its seat.
#: Its look after a step is never bowed: bowing presses the trunk toward a
#: box the plug may still be against.
UNPLUG_IN_M, UNPLUG_STEPS = 0.06, 2
#: ...and a step whose word is one of these is the last: kept off the other
#: robot, fallen, or out of its time, the same ask goes the same way.
BACK_OFF_ENDS = ("blocked", "fell", "out of time")
#: ...and it tries this many times, each from its seat as a look of its own
#: places it, taken standing still (`LOOK_SETTLE_S`).
UNPLUG_TRIES = 2
#: The creep its own clock plugged in tells (#703's option 2, Ben's call of
#: 2026-11-23: never its belief, which drifted 0.13-0.21 m live through such
#: charges and hid it), m/s, and the most it can carry it, m: until its plug
#: meets the box 18.3 cm past its seat -- docked past its seat, the creep
#: stops that much sooner and its step back ends further behind the seat.
#: MEASURED at the lobby's station, every noise alike: 7.5 mm a minute from
#: where it docked (SimNotes, "The unplug after a long charge").
CREEP_M_S, CREEP_MOST_M = 0.0075 / 60.0, 0.183
#: ...so a charge longer than this, s, may have crept it past where its hand
#: gets behind the plug, and its first try steps back first; shorter, its
#: unplug is as it was. MEASURED (its belief drifted as live, a fresh
#: process): docked 1.6-3.6 cm past its seat, its hand got behind the plug
#: from 5.4-9.1 cm in, never from 10.4-14.1 -- 300 s of creep leaves it
#: within 7.4 cm.
CREPT_AFTER_S = 300.0
#: ...that step going this much past the creep its clock gives, m: a plain
#: look fits both tags only from 2 cm in front of its seat or further back,
#: and turned the creep's 11 deg only from its seat or further back (from 4 cm
#: in, never) -- and it docks up to 3.6 cm past its seat.
CREPT_PAST_M = 0.05
#: ...and only standing as it docked, facing its station within this, rad
#: (the creep turns it up to 17 deg, its belief's heading 10 more): after a
#: failed unplug the undock's turn leaves it facing away, its plug in, and a
#: step back by its clock would walk its back into the station -- or, the
#: turn ended short, diagonally across its line.
CREPT_FACING_RAD = math.radians(35.0)
#: A LOST robot looks for its station by its head's camera (#572), which
#: reads the station's 60 mm tags much further than the colour imager's
#: 1.07 m. MEASURED (`station_spike.py --reach`): both square-on to 4.5 m,
#: one from 30 deg off the station's face to 5 m -- the parked plug hides
#: the far tag past about 20 deg -- and from 50 deg off within 1.5 m. It
#: looks round where it stands, then from viewpoints outward from where it
#: believes the station is (`humanoid.places`' search), for this long at
#: most, s -- or until `stop`, the pack's (`HubLifecycle.go_charge`).
LOST_PATIENCE_S = 600.0
#: ...and seen, it walks this far out of the station's face, m, as `rough`
#: places it -- the colour imager reads the pair from there -- faces it and
#: looks, in this many tries at most. ⚠ NEARER BY WHAT IT SAW, NEVER A FIX
#: OFF A FAR LOOK: past 2 m the head's camera places a tag to 0.2-13 cm, but
#: the pair is 18 cm across, and its facing came out 1-14 deg off at 2-2.5 m
#: and up to 40 deg at 3-4.5 m (66 in a probe; once both tags 0.26 m long).
NEAR_M, NEAR_TRIES = 1.0, 4
#: ...and seen again after tries that never fitted it, nearer by that look
#: again, this many times in all.
NEAR_ROUNDS = 2
#: A look of the head's camera fits the station to fix by once both its tags
#: are this near, m: within 1.5 m -- both read only within 15 deg of its
#: face -- the pair's facing came out within 2.4 deg, its place 8 mm.
NEAR_FIT_M = 1.6
#: ...and a far look's facing is taken only within this of the way it was
#: seen from, rad (a sign is read only from in front of it): else the robot
#: walks in along its line of sight.
VIEW_RAD = math.radians(60.0)


def fit(spots: dict, tags=STATION_TAG_IDS) -> RackPose | None:
  """The station's frame (`activity.station`'s: +x into the wall) off its
  two tags' places in the believed world -- `tags`, the station's pair, the
  house's by default -- or None without both: its facing is their
  baseline's (#88)."""
  a, b = (spots.get(i) for i in tags)
  if a is None or b is None:
    return None
  a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
  y = a - b
  if np.linalg.norm(y) < 0.5 * st.TAG_Y:
    return None
  y = y / np.linalg.norm(y)
  mid = (a + b) / 2
  return RackPose(float(mid[0]), float(mid[1]), math.atan2(-y[0], y[1]))


def look(body) -> RackPose | None:
  """Both of its chosen station's tags (`HumanoidBody.station_tags`) spotted
  from where it stands, and the station fitted."""
  spots = {}
  for tag in body.station_tags:
    s = body.spot(tag)
    spots[tag] = None if s is None else (s["x"], s["y"], s["z"])
  return fit(spots, body.station_tags)


def look_low_routine(body, then=None):
  """`look`, and where it sees no pair, a look bowed `LOW_LOOK_RAD`,
  standing again after it: the station's frame, or None -- or what `then`
  makes of it at the look's own instant (`_carried`: standing up again
  moves the belief)."""
  def seen():
    s = look(body)
    return s if s is None or then is None else then(body, s)
  got = seen()
  if got is not None:
    return got
  yield from body.gaze_routine(LOW_LOOK_RAD)
  got = seen()
  yield from body.gaze_routine(0.0)
  return got


def look_routine(body):
  """`look`, and where it spots one tag of the two, facing that one and
  looking again: the other is beside it, past the edge of the view. The
  station's frame, or None."""
  spots = {t: body.spot(t) for t in body.station_tags}
  seen = fit({t: None if s is None else (s["x"], s["y"], s["z"]) for t, s in spots.items()},
             body.station_tags)
  one = [s for s in spots.values() if s is not None]
  if seen is not None or len(one) != 1:
    return seen
  x, y, _ = body.pose
  yield from body.face_routine(math.atan2(one[0]["y"] - y, one[0]["x"] - x))
  return look(body)


def to_seat(body, seen: RackPose) -> tuple[float, float, float]:
  """Its seat at the station `seen` (its frame in the believed world) from
  where it believes it stands: how far ahead and to its left, m, and the turn
  that faces it the station's way, rad."""
  sx, sy = seen.to_world(st.SEAT_X, st.SEAT_Y)
  x, y, yaw = body.pose
  c, s = math.cos(seen.yaw), math.sin(seen.yaw)
  return ((sx - x) * c + (sy - y) * s, -(sx - x) * s + (sy - y) * c,
          math.remainder(seen.yaw - yaw, 2 * math.pi))


def _unseen_left(unseen: list, asked: float) -> bool:
  """Is a step back `asked` m long given the way in (`step_routine`'s
  `way_in`)? Only while the unplug's earlier steps given it, as its legs
  counted them (`unseen[0]`, m), and the step asked stay within
  `PLUGGED_BACK_M`: a walk nothing sees rests on no look's word of its seat
  (#837's second review)."""
  from pluggybot.humanoid.body import PLUGGED_BACK_M
  return unseen[0] + asked <= PLUGGED_BACK_M


def _count_unseen(unseen: list, given: bool, r, asked: float):
  """A step given the way in added to the unplug's count (`unseen`): as far
  as its legs counted (its `dx`, `dy`), or where its word carries none, as
  far as it was asked."""
  if given:
    went = r if isinstance(r, dict) and "dx" in r else None
    unseen[0] += asked if went is None else math.hypot(float(went["dx"]), float(went["dy"]))


def _back_off_routine(body, station: RackPose, trace: list, unseen: list):
  """Backed off to its seat for the unplug (`unplug_seat`) by `station`, its
  feet as they stand -- never turned on the spot first: pinned at the box, a
  turn swings the plug across the port's face, which the catch lets go to --
  in `UNPLUG_STEPS` at most, each step's word in `trace`, then a plain look
  taken standing still (`LOOK_SETTLE_S`), never bowed toward the box -- and
  none after a step that went nowhere it could go again (`BACK_OFF_ENDS`):
  (the station as last seen, the last step's word or ""). Each step is
  given the way in while the unplug's count allows (`_unseen_left`)."""
  said = ""
  for _ in range(UNPLUG_STEPS):
    ahead, left, turn = to_seat(body, station)
    trace.append({"seat": [round(float(v), 3) for v in (ahead, left, turn)]})
    if unplug_seat(ahead):
      break
    # ...the station's way into the frame it stands in
    c, s = math.cos(turn), math.sin(turn)
    asked = math.hypot(ahead, left)
    given = _unseen_left(unseen, asked)
    r = yield from body.step_routine(c * ahead - s * left, s * ahead + c * left, 0.0, way_in=given)
    _count_unseen(unseen, given, r, asked)
    said = str(r.get("why", "")) if isinstance(r, dict) else str(r)
    trace.append({"step": said})
    if said in BACK_OFF_ENDS:
      break
    yield from body.hold_routine(LOOK_SETTLE_S)
    station = look(body) or station
  return station, said


def crept(plugged_s: float | None) -> float | None:
  """How far a charge `plugged_s` long by its own clock (#703's option 2)
  steps it back before anything else, m: None for one too short to have
  crept it past where its hand gets behind the plug (`CREPT_AFTER_S`) -- its
  unplug as it was -- else the creep its clock gives, no further than a
  creep goes (`CREEP_MOST_M`), and `CREPT_PAST_M` more; a charge whose
  length it does not know (None: a save from before the clock), as far as a
  creep goes."""
  if plugged_s is not None and plugged_s <= CREPT_AFTER_S:
    return None
  creep = CREEP_MOST_M if plugged_s is None else min(CREEP_M_S * plugged_s, CREEP_MOST_M)
  return creep + CREPT_PAST_M


def _step_back_routine(body, station: RackPose, back: float, trace: list, unseen: list,
                       docked: float | None = None):
  """A charge long enough to have crept it in (`crept`): it steps `back` m
  straight back along its own facing first, whatever its belief says --
  never turned on the spot first (`_back_off_routine`'s pin) -- then, its
  plug still in, a plain look taken standing still (`LOOK_SETTLE_S`) places
  the station, as no look could from where the creep left it, and with no
  LIDAR puts the belief right by it (`HumanoidBody.fix_at_unplug`): (the
  station so seen, else `station`; the step's word). Whatever that word, the
  back-off goes on after it as before (`unplug_routine`). Its step counted
  in the unplug's way back unseen (`unseen`, `_unseen_left`), and given it
  by how it faced its station as its dock put the plug in (`docked`, rad, or
  None) as well as by its facing now."""
  from pluggybot.humanoid.body import STEP_VIEW_RAD, UNPLUG_FIX_MAX_RAD
  trace.append({"crept": round(back, 3)})
  # ...the way in (`way_in`) only facing its station, as it believes, within
  # what a look sees, now or as its dock put the plug in: turned further, its
  # back is not the way it walked in (#837's reviews). Plugged in, the creep
  # turns the body up to 18.8 deg and with no LIDAR its gyro follows most of
  # it, so its facing now counts that turn against the 10 deg. By its dock's
  # only while its belief turned no more than a creep explains since
  # (`UNPLUG_FIX_MAX_RAD`, 25 deg; a fall forgets it): the body then faces
  # at most the docked 10 deg and the creep's own turn off the way in, and
  # the step (23.3 cm at most) ends up to 11 cm across it (13 cm at 35 deg).
  # 6 of 94 docks stood more than 10 deg off as the plug went in: by their
  # facing now alone, as before.
  now = to_seat(body, station)[2]
  by_dock = (docked is not None and abs(docked) <= STEP_VIEW_RAD
             and abs(math.remainder(now - docked, 2 * math.pi)) <= UNPLUG_FIX_MAX_RAD)
  given = (abs(now) <= STEP_VIEW_RAD or by_dock) and _unseen_left(unseen, back)
  r = yield from body.step_routine(-back, 0.0, 0.0, way_in=given)
  _count_unseen(unseen, given, r, back)
  said = str(r.get("why", "")) if isinstance(r, dict) else str(r)
  trace.append({"step": said})
  if not body.charging():
    return station, said
  yield from body.hold_routine(LOOK_SETTLE_S)
  seen = look(body)
  trace.append({"looked": seen is not None})
  if seen is None:
    return station, said
  # ...and, with no LIDAR, puts the belief right by it first (#837)
  return body.fix_at_unplug(seen, trace), said


def unplug_seat(ahead: float) -> bool:
  """At its seat to unplug, `ahead` m short of it: no further in than
  `UNPLUG_IN_M`, the way a charge creeps it; its seat's every other way, its
  hand reaches the plug wherever its body stands, the port being its own."""
  return ahead >= -UNPLUG_IN_M


def rough(seen: dict) -> RackPose:
  """The station as one look of the head's camera places it (`HumanoidPlaces.
  see_station`), to walk nearer by: the pair fitted where both tags are in
  it, else the one tag where it is, facing as its own rotation says --
  either facing only within `VIEW_RAD` of the way it was seen from, and
  otherwise that way."""
  tags = seen["tags"]
  ex, ey = seen["eye"]
  pair = seen.get("ids", STATION_TAG_IDS)
  fitted = fit({t: p for t, (p, _) in tags.items()}, pair) if len(tags) == 2 else None
  if fitted is not None:
    x, y, out = fitted.x, fitted.y, fitted.yaw + math.pi
  else:
    t, (p, out) = next(iter(tags.items()))
    x, y = p[0], p[1]
  view = math.atan2(ey - y, ex - x)
  if abs(math.remainder(out - view, 2 * math.pi)) > VIEW_RAD:
    out = view
  if fitted is None:
    # ...the one tag where its drawing puts it either side of the cup
    ly = st.tag_layout(pair)[t][1]
    x, y = x - math.sin(out) * ly, y + math.cos(out) * ly
  return RackPose(float(x), float(y), math.remainder(out + math.pi, 2 * math.pi))


def near_fit(seen: dict | None) -> RackPose | None:
  """The station fitted off one look of the head's camera where both its
  tags were in it within `NEAR_FIT_M` of its eye -- near enough to fix the
  belief by -- else None."""
  if seen is None or len(seen["tags"]) != 2:
    return None
  ex, ey = seen["eye"]
  if any(math.hypot(p[0] - ex, p[1] - ey) > NEAR_FIT_M for p, _ in seen["tags"].values()):
    return None
  return fit({t: p for t, (p, _) in seen["tags"].items()}, seen.get("ids", STATION_TAG_IDS))


def _carried(body, seen: RackPose):
  """The station a look saw (`seen`, the believed world) as a function of
  the instant, for a try's hand moves: moved as far as the belief has moved
  its stance since the look -- standing, its feet stay where they stood, so
  a stance moved is the belief's own doing (with no LIDAR it may be a slide of
  the feet put right, `HumanoidMission._hold_step`: the hand is off by the
  slide either way) -- and never turned with it: the
  body turns on its feet, and the belief's turn is that turn, its gyro's.
  Each target is taken off it at its move's instant, which a move takes
  straight back into the frame of its feet (`to_stance`). ⚠ NEITHER THE
  BELIEVED WORLD NOR THE FRAME OF THE FEET (#596): from a look to the push
  the feet turned 1.6-7.7 deg where they stood, their middle under 1 mm,
  while the belief moved its stance 5-25 mm -- the matcher's corrections,
  and its legs reading the turn as a walk. Through the believed world the
  hand went with that move, four tries the same way; held in the frame of
  its feet, with the turn, 18 mm at the plug."""
  x0, y0, _ = body.stance

  def now() -> RackPose:
    x, y, _ = body.stance
    return RackPose(seen.x + x - x0, seen.y + y - y0, seen.yaw)
  return now


def port(body) -> tuple[np.ndarray, np.ndarray]:
  """Its port's place and outward normal in the believed world, off its
  model of itself posed by its senses (the encoders, the IMU): read at the
  instant a move goes to it, which takes it straight back into the frame
  of its feet."""
  body.reach._pose()
  sm = body.reach.self_model
  sid = sm.m.site("charge_port").id
  p = body.to_world(sm.d.site_xpos[sid].copy())
  out = sm.d.site_xmat[sid].reshape(3, 3)[:, 2]
  c, s = math.cos(body.stance[2]), math.sin(body.stance[2])
  return (np.asarray(p, float),
          np.array([c * out[0] - s * out[1], s * out[0] + c * out[1], out[2]]))


def _grip(out: np.ndarray, swing: float = 0.0) -> np.ndarray:
  """The hand on a plug lying along `out`, its nose the other way: fingers
  to the robot's left of it, swung `swing` toward `out`, jaws upright
  (`arms.frame`)."""
  left = np.cross((0.0, 0.0, 1.0), out)
  left = left / np.linalg.norm(left)
  return frame(math.cos(swing) * left + math.sin(swing) * out, (0.0, 0.0, 1.0))


def parked_grip(station: RackPose, back: float = st.GRIP_BACK_M) -> np.ndarray:
  """Where the parked plug is gripped `back` behind its face, in the world."""
  x, y = st.to_world((station.x, station.y, station.yaw),
                     -st.BOSS_M - 0.003 - st.PLUG_LEN_M + back, 0.0)
  return np.array([x, y, st.CUP_Z])


def _squeeze_routine(body, force: float):
  """Shut on a plug a catch holds: at the least the gripper squeezes, until
  both pads are on it, and then at `force`. ⚠ SHUT AT ONCE, the first pad to
  meet a seated plug pushed it across the port with the whole squeeze, past
  the connector's 20 N, and it broke away: from 110 seats, 46 unplugs could
  not grip it, 45 of them having knocked it off its catch."""
  yield from body.grip_routine(SIDE, True, force=GRIP_MIN_N)
  return (yield from body.grip_routine(SIDE, True, force=force))


def _take_routine(body, line):
  """Shut on the plug, the hand at its grip: None, or why not -- shut wider
  than its jack (`PLUG_GAP_TOL_M`), on the station's boss, opened, drawn
  `BOSS_BACK_M` back along the plug (`line`, `_fetch_routine`'s) and shut
  again, once."""
  for k in range(2):
    if not (yield from _squeeze_routine(body, GRIP_N)):
      return "it could not grip the plug"
    gap = body.grip_gap(SIDE)
    if abs(gap - 2.0 * st.PLUG_R_M) <= PLUG_GAP_TOL_M:
      return None
    if k or gap < 2.0 * st.PLUG_R_M:
      return f"its jaws shut {gap * 1000:.0f} mm apart, on something not the plug"
    yield from body.grip_routine(SIDE, False)
    r = yield from body.move_hand_routine(SIDE, line(BOSS_BACK_M)[0], speed=0.04)
    if r["why"] != "arrived":
      return f"its hand did not draw back off the station's boss ({r['why']})"


def _fetch_routine(body, station, swing: float, back: float):
  """The open jaws onto the parked plug along its axis (`GRIPS`' one) and
  shut on it, `station` where `_carried` has it at each instant: None, or
  why not -- the hand let go and home again."""
  def line(short):
    """The plug's line `short` back from its grip, now; and into the wall."""
    s = station()
    into = np.array([math.cos(s.yaw), math.sin(s.yaw), 0.0])
    return parked_grip(s, back) - into * short, into
  yield from body.grip_routine(SIDE, False)
  # ...on the plug's line LINE_BACK_M short of its grip, wherever the
  # robot stands: 5 cm off the port, a robot standing 5 cm in from its
  # seat swung its jaws into the parked plug's nose
  why = None
  at, into = line(LINE_BACK_M)
  if not (yield from body.reach_routine(SIDE, at, _grip(into, swing))):
    why = f"its hand did not get to the plug's line ({body.hand_why(SIDE)})"
  else:
    r = yield from body.move_hand_routine(SIDE, line(0.0)[0], speed=0.06)
    if r["why"] == "arrived":
      # ...and there again as the station is once it has slid there: its
      # feet turned meanwhile, 7.7 mm at the grip (#596) -- or as near as
      # its arm goes: at the seat check's furthest corner, out of reach
      yield from body.move_hand_routine(SIDE, line(0.0)[0], speed=0.02)
    why = (f"its hand did not get round the plug ({r['why']})" if r["why"] != "arrived"
           else (yield from _take_routine(body, line)))
  if why is not None:
    yield from body.grip_routine(SIDE, False)
    yield from body.release_routine(SIDE)
  return why


def plug_in_routine(body, station: RackPose, trace: list):
  """The plug-in (the module docstring): "plugged in", or why not --
  `station` the look it came to its seat by, which a try that sees no
  station goes on."""
  for k, aside in enumerate((0.0, *SEARCH_M)[:TRIES]):
    # ...standing still before its look (`LOOK_SETTLE_S`), and after a miss
    # while the balancer takes the plug home
    yield from body.hold_routine(PARK_WAIT_S if k else LOOK_SETTLE_S)
    carried = yield from look_low_routine(body, then=_carried)
    looked = carried is not None
    carried = carried or _carried(body, station)
    for swing, back in GRIPS:
      why = yield from _fetch_routine(body, carried, swing, back)
      if why is None:
        break
    else:
      return why

    def to_port(off, aside=0.0):
      """The hand `off` out of the port with the plug on it, `aside` to the
      port's left, and the port's way out -- the port read at this instant:
      a posture taken to carry the plug moved it 6 mm before the push (#596)."""
      p, out = port(body)
      left = np.cross((0.0, 0.0, 1.0), out)
      return p + out * (back + off) + left / np.linalg.norm(left) * aside, out
    at, out = to_port(OUT_M)
    yield from body.move_hand_routine(SIDE, at, speed=0.06, turns=[_grip(out, swing)])
    yield from body.move_hand_routine(SIDE, to_port(PUSH_FROM_M, aside)[0], speed=0.04)
    pushed = yield from body.pull_routine(SIDE, -port(body)[1], PUSH_N, PUSH_M, speed=0.02,
                                          give=False)
    # ...let go in the funnel: the magnet and the funnel draw it home, as
    # they never could against the hand
    yield from body.grip_routine(SIDE, False)
    yield from body.hold_routine(0.3)
    trace.append({"try": k, "looked": looked, "aside": aside, "swing": round(math.degrees(swing)),
                  "push": pushed["why"], "along": pushed.get("along"),
                  "mated": body.charging()})
    yield from body.release_routine(SIDE)
    if body.charging():
      return "plugged in"
  return "it pushed the plug in and the port never took it"


def unplug_routine(body, station: RackPose, trace: list, back: float | None = None,
                   docked: float | None = None):
  """The unplug (the module docstring): "unplugged", or why not -- each try
  begun at its seat, backed off to it first from further in than
  `UNPLUG_IN_M` (`_back_off_routine`) by the station as it last saw it, and
  a later try's off a plain look of its own taken standing still,
  `UNPLUG_TRIES` in all -- the first, where a charge long by its clock may
  have crept it in (`crept`) and it faces its station as it docked
  (`CREPT_FACING_RAD`), after a step `back` m straight back and a look of
  its own (`_step_back_routine`, #703's option 2; `docked`, how it faced its
  station as its dock put the plug in, rad, or None), then as before."""
  why = ""
  # ...the way back it has walked unseen in this unplug, m, by its legs' own
  # count: begun again by a restart inside the unplug
  unseen = [0.0]
  for k in range(UNPLUG_TRIES):
    stepped = ""
    if k:
      yield from body.hold_routine(LOOK_SETTLE_S)
      station = look(body) or station
    elif back is not None and abs(to_seat(body, station)[2]) <= CREPT_FACING_RAD:
      station, stepped = yield from _step_back_routine(body, station, back, trace, unseen, docked)
    how = "stepped straight back" if stepped else "stepped back to its seat"
    # ...from wherever its steps left it: from partway in it unplugged too
    # (9 cm in), and a step the other robot keeps it from goes nowhere
    if body.charging():
      station, more = yield from _back_off_routine(body, station, trace, unseen)
      stepped, how = (more, "stepped back to its seat") if more else (stepped, how)
    if not body.charging():
      why = f"it came off its port as it {how}" + (f" ({stepped})" if stepped else "")
    else:
      why = yield from _unplug_try_routine(body, station, trace)
      if why != "unplugged" and not body.charging():
        why += "; it came off its port all the same"
    trace.append({"unplugTry": k, "why": why})
    if why == "unplugged" or not body.charging():
      break
  return why


def _unplug_try_routine(body, station: RackPose, trace: list):
  """One try of the unplug, from where it stands: "unplugged", or why not,
  the hand home."""
  p, out = port(body)
  seat = p + out * st.GRIP_BACK_M
  turn = _grip(out)
  yield from body.grip_routine(SIDE, False)
  # ...3 cm behind the plug's back: further out, from a robot standing in
  # from its seat the jaws swung into the station's boss
  behind = seat + out * (st.PLUG_LEN_M - st.GRIP_BACK_M + 0.03)
  # ...its own port's place, not the house's: it turns with the body (#837)
  if not (yield from body.reach_routine(SIDE, behind, turn, carry=False)):
    yield from body.release_routine(SIDE)
    return f"its hand did not get behind the plug ({body.hand_why(SIDE)})"
  yield from body.move_hand_routine(SIDE, seat, speed=0.05)
  if not (yield from _squeeze_routine(body, UNPLUG_GRIP_N)):
    yield from body.grip_routine(SIDE, False)
    yield from body.release_routine(SIDE)
    return "it could not grip the plug"
  pulled = yield from body.pull_routine(SIDE, out, UNPLUG_N, 0.05, speed=0.03, give=False)
  trace.append({"unplug": pulled["why"], "along": pulled.get("along"),
                "mated": body.charging()})
  if body.charging():
    yield from body.grip_routine(SIDE, False)
    yield from body.release_routine(SIDE)
    return f"it could not pull the plug off ({pulled['why']})"
  # ...carried to its cup's mouth short of the seat, let go, and the jaws
  # slid back off it along its line: carried to the seat as the station was
  # fitted, the plug was driven into the boss at up to 59 N, and the robot
  # fell, 5 unplugs in 140 -- the balancer takes it home from the mouth
  into = np.array([math.cos(station.yaw), math.sin(station.yaw), 0.0])
  yield from body.move_hand_routine(SIDE, parked_grip(station) - into * CUP_SHORT_M,
                                    speed=0.06, turns=[_grip(into)])
  yield from body.hold_routine(0.4)
  yield from body.grip_routine(SIDE, False)
  yield from body.move_hand_routine(SIDE, parked_grip(station) - into * LINE_BACK_M,
                                    speed=0.06)
  yield from body.release_routine(SIDE)
  return "unplugged"
