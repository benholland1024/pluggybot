"""Fly named routes under either sensor stack (#837; SimNotes, "The switch"):
one trace a flight, for either robot of the served pair in `home_humanoid`,
and every measure scored from the traces alone (`--score`).

A flight is the served pair as `serve.py` builds it (`build_pair`, every
setting where it differs said in `SERVED_DIFFERENCES`), the flying robot put
at its route's start and the other at its own, standing; then ONE routine
of the flier's, bounded by the route's budget: a walk to the route's end
(`walk`), a charge at the station nearest (`charge`), that charge held past
the creep and left by the day's own unplug and a walk back to the start
(`leave`), or an explore from nothing (`explore`). Paired: under each arm the same start and the same
noise key (`noise_of`: the route and the draw `k`, never the arm), so two
flights differ by the stack and by what it draws.

A trace (`NAME.ARM.K.trace.jsonl.gz`, `.HEAD` before `.trace` for a head
not the LIDAR's, then `.d435-PRESET` for a D435 not the part as built,
`--d435`; `Trace`) is the TRUTH beside the
belief: a head (the route, the arm, the draw, the commit, each robot's D435
by its numbers, `d435`), a sample every
`SAMPLE_S` (the true pose, the believed pose, the falls, the pack charging),
an event for each touch (`contacts.contact_pairs`, the floor left out),
fall, front stop, plan (`Navigator._plan_near`), dock and safety-net answer,
and an end (the routine's result, sim and wall seconds, the walk's record
and its failure words, a charge's words); an explore's map beside it
(`.grid.npz`, with the floor's truth under it). `--score DIR` reads them and
nothing else (`score_trace`, `MEASURES`).

    MUJOCO_GL=osmesa uv run python scripts/stack_routes.py --list
    ... --route d_garden --arm cameras --out DIR
    ... --set dev --arm lidar cameras --k 0 1 2 --jobs 30 --out DIR
    uv run python scripts/stack_routes.py --score DIR
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from pluggybot.humanoid.mission import FIX_KEEPS, HumanoidMission
from pluggybot.perception.depth import PRESETS as D435_PRESETS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

WORLD = "home_humanoid"
#: How often the truth and the belief are sampled, sim s.
SAMPLE_S = 0.1
#: Names of what a sole stands on: a touch of one is no touch.
FLOOR_HINTS = ("floor", "ground", "sidewalk", "street", "floor_plate", "grass", "path")


@dataclass(frozen=True)
class Route:
  """A flight's ends: `start` (x, y, heading deg) for robot `robot` (1 or
  2), and for a `walk` its `end` (x, y), arrived within `tol_m` by the
  truth; `budget_s` of sim time; `what` it tests."""
  kind: str
  robot: int
  start: tuple
  end: tuple | None
  budget_s: float
  what: str
  tol_m: float = 0.5
  sets: tuple = field(default_factory=tuple)


#: The robots' own starts in the served house (`world_config`'s `start`,
#: `start2`): the one not flying stands at its own.
STARTS = {1: (1.5, 0.5, 90.0), 2: (-3.5, 1.0, 0.0)}


def _walk(robot, start, end, what, sets, budget_s=None):
  return Route("walk", robot, start, end, budget_s or 0.0, what, sets=sets)


#: The set (`--list` measures each over the floor). Every start and end on
#: free floor, the robot standing still 2 m or more from both. `dev` or
#: `held` is its half (PROPOSED, main stamps it): a development route is
#: studied flight by flight, a held-out one flown only for a round's numbers
#: and never opened to tune. Split within each kind, alternating by length
#: with robot 2 in both halves; d_garden, c_house_1 and e_start_1 were flown
#: at home before the split, so they are development routes.
ROUTES: dict[str, Route] = {
  # the served pair's own walks: from where each robot stands to a job's room
  "s_kitchen": _walk(1, STARTS[1], (-8.5, 4.0), "the house's length, two doorways", ("served", "held")),
  "s_workshop": _walk(2, STARTS[2], (-8.5, -3.5), "out of the hall into the workshop", ("served", "dev")),
  "s_store": _walk(1, STARTS[1], (25.0, -3.0), "house to facility: a garden, the street, two doorways", ("served", "dev")),
  "s_shop": _walk(2, STARTS[2], (22.0, -21.0), "house to mall, the longest", ("served", "held")),
  "s_park": _walk(1, STARTS[1], (0.0, -15.0), "out through the south door to open ground", ("served", "dev")),
  # #817's probe routes (`visual_route.ROUTES`): room to room through a
  # doorway with a turn, the routes its image navigators were scored on
  "p_store_from_garden": _walk(1, (17.2, 1.0, 48.6), (25.2, -2.6), "#817 probe: garden to store", ("probe", "held")),
  "p_workshop_from_living": _walk(1, (0.8, -0.5, 175.8), (-7.0, -0.9), "#817 probe: living to workshop", ("probe", "held")),
  "p_lab_from_store": _walk(1, (25.0, -2.0, -164.8), (24.8, 2.2), "#817 probe: store to lab", ("probe", "dev")),
  "p_bedroom_from_living": _walk(1, (2.0, 1.0, 113.6), (-0.8, 3.0), "#817 probe: living to bedroom", ("probe", "dev")),
  "p_lab_from_lobby": _walk(1, (20.5, -2.0, 75.4), (24.8, 2.4), "#817 probe: lobby to lab", ("probe", "dev")),
  "p_garden_from_living": _walk(1, (2.0, 1.8, -13.0), (5.9, 3.3), "#817 probe: living to garden", ("probe", "dev")),
  "p_study_from_lobby": _walk(1, (20.5, 2.0, -104.6), (17.3, -0.9), "#817 probe: lobby to study", ("probe", "held")),
  "p_kitchen_from_hall": _walk(2, (-3.4, -1.6, 104.0), (-7.4, 3.0), "#817 probe: hall to kitchen", ("probe", "held")),
  "p_hall_from_bedroom": _walk(2, (3.0, 4.0, -136.5), (-3.6, 2.2), "#817 probe: bedroom to hall", ("probe", "dev")),
  "p_east_room_from_living": _walk(1, (2.0, -0.4, -78.4), (4.3, -3.2), "#817 probe: living to east room", ("probe", "held")),
  "p_west_room_from_living": _walk(2, (-1.3, 0.4, -69.7), (-1.5, -4.0), "#817 probe: living to west room", ("probe", "dev")),
  # one doorway each, short, straight through or turned into
  "d_bedroom": _walk(1, (0.5, 1.0, 60.0), (2.0, 4.5), "the living room's north door, turned into", ("doorway", "dev")),
  "d_kitchen": _walk(2, (-3.5, 3.0, 150.0), (-7.0, 4.5), "hall to kitchen, turned into", ("doorway", "held")),
  "d_room_east": _walk(1, (2.5, 0.0, -90.0), (3.0, -4.0), "the living room's south-east door, straight", ("doorway", "held")),
  "d_garden": _walk(1, (3.5, 0.0, 0.0), (7.0, 1.0), "out to the garden, straight", ("doorway", "dev")),
  "d_lab": _walk(1, (20.5, 1.0, 45.0), (24.0, 3.5), "lobby to lab", ("doorway", "held")),
  "d_shop": _walk(2, (17.5, -20.0, -30.0), (21.5, -21.5), "concourse to shop", ("doorway", "dev")),
  # a sharp turn just past a doorway, where #817's image navigators failed:
  # the way over the floor turns 50-65 deg within 1 m of the door
  "t_hall_left": _walk(1, (0.3, -0.5, 180.0), (-2.5, -1.6), "living room to hall, then left", ("turn", "dev")),
  "t_facility_right": _walk(1, (17.5, 3.1, 0.0), (20.4, 1.4), "into the facility's west door, then right", ("turn", "dev")),
  "t_kitchen_left": _walk(2, (-3.5, 4.0, 180.0), (-6.0, 2.4), "hall to kitchen, then left", ("turn", "held")),
  "t_room_east_left": _walk(1, (2.15, 0.0, -90.0), (3.8, -2.8), "living room to the east room, then left", ("turn", "held")),
  # charge trips: to the station nearest, the plug in
  "c_house_1": Route("charge", 1, STARTS[1], None, 240.0, "house station from robot 1's start", sets=("charge", "dev")),
  "c_house_2": Route("charge", 2, STARTS[2], None, 300.0, "house station from the hall, a doorway", sets=("charge", "held")),
  "c_house_garden": Route("charge", 1, (7.5, 2.0, 180.0), None, 300.0, "house station from the garden, a door", sets=("charge", "dev")),
  "c_facility": Route("charge", 1, (20.5, 2.0, -90.0), None, 240.0, "facility station from the lobby", sets=("charge", "held")),
  "c_mall": Route("charge", 2, (17.5, -15.0, -90.0), None, 300.0, "mall station from the concourse", sets=("charge", "dev")),
  # version 2: each charge trip held past the creep, then left -- the day's
  # unplug and a walk back to its start (`_leave_routine`); its budget the
  # charge's and `LEAVE_S`, its half the charge's
  "l_house_1": Route("leave", 1, STARTS[1], None, 720.0, "house station, then back to robot 1's start", sets=("leave", "dev")),
  "l_house_2": Route("leave", 2, STARTS[2], None, 780.0, "house station, then back into the hall", sets=("leave", "held")),
  "l_house_garden": Route("leave", 1, (7.5, 2.0, 180.0), None, 780.0, "house station, then back out to the garden",
                          sets=("leave", "dev")),
  "l_facility": Route("leave", 1, (20.5, 2.0, -90.0), None, 720.0, "facility station, then back to the lobby",
                      sets=("leave", "held")),
  "l_mall": Route("leave", 2, (17.5, -15.0, -90.0), None, 780.0, "mall station, then back to the concourse",
                  sets=("leave", "dev")),
  # an explore from nothing, the served explore's budget
  "e_start_1": Route("explore", 1, STARTS[1], None, 240.0, "explore from nothing, robot 1", sets=("explore", "dev")),
  "e_start_2": Route("explore", 2, STARTS[2], None, 240.0, "explore from nothing, robot 2", sets=("explore", "held")),
}
#: THE STAMP (version 2 of #837's comparison set, 12-25: version 1's 33
#: routes, 44c028d7, and the five `leave` rows): the sha1 of
#: `canonical_routes()`. A route is never edited or dropped, only added under
#: a new version and a new stamp; nothing flies while the two differ.
ROUTES_SHA1 = "d96c8f2d1117e6ad923d4dce232d3687087570b3"
#: A walk's budget: `BUDGET_S` and `BUDGET_S_M` a metre of its way over the
#: floor, measured by `--list` (version 1: lidar's d_garden took 4.0 s a
#: metre, and the reference must never lose a route to the clock).
BUDGET_S, BUDGET_S_M = 60.0, 6.0
#: Both robots stand this long, through their bodies' own holds, before the
#: route's routine: no served routine starts on a robot that has sensed
#: nothing (an explore begun on a map no scan had reached found no frontier
#: and ended at its first look round).
STAND_S = 2.0
#: ...and past it, whatever the routine's own bounds, the flight ends (a
#: charge trip's waits and searches have their own).
BOUND_PAST_S = 60.0
#: A leave holds the plug `LEAVE_HOLD_S` before it unplugs: past the creep's
#: 300 s (`humanoid.charge.CREPT_AFTER_S`), as a served charge from low does,
#: where the hand's way behind the plug may be gone. Its walk back is bounded
#: `LEAVE_WALK_S`; its route's budget is the charge's and `LEAVE_S` (the hold,
#: the unplug's tries -- 25 s at home -- and the walk).
LEAVE_HOLD_S, LEAVE_WALK_S, LEAVE_S = 330.0, 90.0, 480.0
#: Each walk's way over the floor, m, by the truth (`--list`, 12-25): its
#: budget's measure.
LENGTH_M = {"s_kitchen": 12.9, "s_workshop": 7.4, "s_store": 28.9, "s_shop": 45.7, "s_park": 37.2,
            "p_store_from_garden": 12.9, "p_workshop_from_living": 9.0, "p_lab_from_store": 12.3,
            "p_bedroom_from_living": 4.2, "p_lab_from_lobby": 8.4, "p_garden_from_living": 6.2,
            "p_study_from_lobby": 8.1, "p_kitchen_from_hall": 8.9, "p_hall_from_bedroom": 10.0,
            "p_east_room_from_living": 4.3, "p_west_room_from_living": 5.2, "d_bedroom": 4.1,
            "d_kitchen": 4.1, "d_room_east": 4.3, "d_garden": 3.9, "d_lab": 4.8, "d_shop": 4.6,
            "t_hall_left": 3.5, "t_facility_right": 3.7, "t_kitchen_left": 3.5, "t_room_east_left": 3.9}


def budget_of(name: str) -> float:
  """A flight's sim-time budget: a walk's off its way's length."""
  r = ROUTES[name]
  return BUDGET_S + BUDGET_S_M * LENGTH_M[name] if r.kind == "walk" else r.budget_s


def canonical_routes() -> str:
  """The routes as the stamp reads them: each name's kind, robot, start,
  end, tolerance, budget and sorted sets, as compact sorted JSON."""
  return json.dumps({n: [r.kind, r.robot, list(r.start), None if r.end is None else list(r.end),
                         r.tol_m, r.budget_s, sorted(r.sets)] for n, r in ROUTES.items()},
                    sort_keys=True, separators=(",", ":"))


def check_stamp() -> None:
  """Refuse to fly routes that are not the stamped ones."""
  sha = hashlib.sha1(canonical_routes().encode()).hexdigest()
  if sha != ROUTES_SHA1:
    raise SystemExit(f"the routes are not the stamped set: sha1 {sha}, stamp {ROUTES_SHA1}")


def noise_of(route: str, k: int) -> str:
  """The flight's noise key: its route and draw, never its arm."""
  return f"stack/{route}/{k}"


#: Where a flight's pair differs from the served pair (`serve.py`'s
#: `build_pair` call) and why: every other setting is the served one.
SERVED_DIFFERENCES = {
  "overseer": "none: the instrument drives the routine itself; a mind chooses what to do, never how a walk walks",
  "tasks, producer, metabolism, ledger file, thoughts root, inboxes, mode, spend": "none: they move no body",
  "world state": "fresh from the XML at t=0, never a carried-on save: every flight starts alike",
  "start": "the flier put at its route's start (`Body.start_at`), the other robot at its own",
  "noise": "keyed by the flight (`noise_of`), never the robot's own: paired draws per route",
  "realtime": "free-running, never paced to the wall: the pace is measured, not imposed",
  "restart_after_s": "none: a flight is shorter than a death's 300 s, and a stand-up would end it",
  "the other robot": "held at its start through its body's own hold (`run_many`'s waits), as a robot whose day ended first",
  "telemetry": "no stream, no recorder",
  "the day": "set up where each robot stands (`begin`) and never run: the route's routine is the flier's only one",
  "the day's first look round": "a 2 s stand by both robots in its place (`STAND_S`): a served day spins on the spot "
                                "(`look_around_routine`, about 6 s) before it decides anything",
}

#: The arms: today's stack; the camera skeleton; the skeleton with a passive
#: LIDAR beside it that steers nothing (`HumanoidMission.judge`: it must fly
#: as `cameras` does, step for step); and the skeleton with an instrument's
#: safety net (`HumanoidMission.net`).
ARMS = ("lidar", "cameras", "cameras+judge", "cameras+net")


def commit() -> str:
  """What flew: a pod's `COMMIT` (`pod.sh setup-sim`), else the checkout's
  HEAD, `+dirty` where `src/` or `scripts/` differ from it."""
  root = pathlib.Path(__file__).resolve().parent.parent
  if (root / "COMMIT").exists():
    return (root / "COMMIT").read_text().strip()
  git = ["git", "-C", str(root)]
  try:
    c = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ["status", "--porcelain", "--untracked-files=no", "--", "src", "scripts"],
                           capture_output=True, text=True).stdout.strip()
  except OSError:
    return "unknown"
  return (c or "unknown") + ("+dirty" if dirty else "")


def life_start(life) -> tuple[float, float, float]:
  """Where a robot of the pair stands as built: its world start."""
  x, y, deg = STARTS[1 if life.body.handle.prefix == "" else 2]
  return x, y, math.radians(deg)


#: The remembered views (C75; `HumanoidMission.view_plan`, `--views`): `off`,
#: or a left picture re-placed every this many metres walked, each picture of
#: the pair drawn at `VIEW_SIZES[--views-size]` by the camera head's eye at
#: `EYE_URL` (`a57-head`'s, this machine's GPU), only what the robot asks.
VIEW_SIZES = {"full": (728, 544), "half": (364, 272), "quarter": (182, 136)}
EYE_URL = "http://127.0.0.1:5260"
VIEWS = ("off", "full", None)


def set_views(views: str = "off", size: str = "full", gain=None) -> None:
  """`--views`, `--views-size` and `--views-gain` (none: the plan's own,
  `perception.views.GAIN_M`) set for every flight of this process."""
  from pluggybot.humanoid.mission import HumanoidMission
  from pluggybot.perception import views as pviews
  global VIEWS
  if views != "off":
    try:
      import cv2  # noqa: F401
    except ImportError:
      raise SystemExit("--views needs OpenCV (cv2), which is not installed here: the views stay off") from None
  gain = pviews.GAIN_M if gain is None else float(gain)
  VIEWS = (str(views), str(size), gain)
  HumanoidMission.view_plan = None if views == "off" else pviews.Plan(float(views), VIEW_SIZES[size], gain)


def views_head() -> dict:
  """The trace head's word on the views, said whether on or off (C75's
  counters refuse a trace that does not say it)."""
  v, s, g = VIEWS
  return {"views": "off" if v == "off" else {"queryM": float(v), "size": list(VIEW_SIZES[s]), "gainM": g,
                                             "eye": EYE_URL}}


def views_tag() -> str:
  """A flight's name's part for the views: none when off."""
  v, s, g = VIEWS
  return "" if v == "off" else f".views{v}{'' if s == 'full' else s[0]}a{g:g}"


class ViewsLog:
  """With the views on (C75), every belief event and every lay, query and
  fix of the views into the trace as they come (off, none is written: an
  off flight's trace is today's)."""

  def __init__(self, life, trace):
    self.life, self.trace, self.seen = life, trace, 0

  def __call__(self) -> None:
    events = self.life.body.belief_events
    for r in events:
      if r["seq"] > self.seen:
        self.trace.write(e="belief", **{k: v for k, v in r.items() if k != "seq"}, seq=r["seq"])
    self.seen = max([self.seen] + [r["seq"] for r in events])
    log = self.life.body.mission.views_log
    while log:
      self.trace.write(e="views", **log.pop(0))


def build(arm: str, noise: str, head: str = "lidar", d435=None):
  """The served pair (`build_pair` as `serve.py` calls it, `SERVED_DIFFERENCES`
  aside), each body on `arm`'s stack and keyed `noise`, wearing `head`
  (`--head`, #837), its D435 the robot's of `d435` (`perception.depth.Units`;
  none, the part as built: `--d435`), and with the views on (`set_views`) an
  eye that draws what each robot asks."""
  from pluggybot.pair import build_pair
  sensors, extra = (arm.split("+") + [""])[:2]
  kw = {"sensors": sensors, "noise": noise}
  if d435 is not None:
    kw["d435"] = d435
  if extra:
    kw.update(judge=True, net=extra == "net")
  if VIEWS[0] != "off":
    from pluggybot.perception.eye_frames import EyeSpec
    from pluggybot.telemetry.scene import head_model_name
    kw["eye"] = EyeSpec(EYE_URL, head_model_name(WORLD, head) + "_pair", profile="asked")
  return build_pair(WORLD, pack="hosting", errands=("none", "none"), mortal=True,
                    near_field=True, overseer=False, body_kw=kw, head=head)


class Trace:
  """A flight's trace file: one JSON object a line, gzipped, flushed after
  its head and every `FLUSH_EVERY` lines, so a flight killed part-way
  leaves a trace that reads to its last flush (`score_trace`)."""

  FLUSH_EVERY = 200

  def __init__(self, path: pathlib.Path):
    self.f = gzip.open(path, "wt")
    self.lines = 0

  def write(self, **obj) -> None:
    self.f.write(json.dumps(obj, default=str, separators=(",", ":")) + "\n")
    self.lines += 1
    if self.lines == 1 or self.lines % self.FLUSH_EVERY == 0:
      self.f.flush()

  def close(self) -> None:
    self.f.close()


class Recorder:
  """Every step's truth beside the flier's belief, into its trace: a sample
  every `SAMPLE_S`; an event for each touch, fall and front stop."""

  def __init__(self, life, trace: Trace):
    import mujoco
    from pluggybot.perception.lidar import robot_geoms
    self.life, self.body, self.trace = life, life.body, trace
    m, self.d = life.model, life.data
    self.mine = np.zeros(m.ngeom, bool)
    self.mine[list(robot_geoms(m, life.root))] = True
    self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(m.ngeom)]
    self.floorish = np.array([m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                              or any(h in self.names[g].lower() for h in FLOOR_HINTS)
                              for g in range(m.ngeom)])
    #: ...and a charge's designed contacts: a station's plug (`{station}_plug`
    #: and its geoms), met by a hand that takes it or the port that seats it
    bodies = {m.body(b).name for b in range(m.nbody)}
    self.designed = np.array([m.body(int(m.geom_bodyid[g])).name.endswith("_plug")
                              and m.body(int(m.geom_bodyid[g])).name[:-len("_plug")] in bodies
                              for g in range(m.ngeom)])
    self.t0 = float(self.d.time)
    self.falls0 = self.falls = self.body.falls
    self.touching: set[int] = set()
    self.next_sample = self.t0
    self.backoff_seen = float(self.body.mission.backoff_until)

  def now(self) -> float:
    return round(float(self.d.time) - self.t0, 3)

  def sample(self) -> None:
    bx, by, bth = self.body.pose
    tx, ty, tth = self.body.true_pose()
    self.trace.write(s=[self.now(), round(tx, 4), round(ty, 4), round(tth, 5), round(bx, 4),
                        round(by, 4), round(bth, 5), int(self.body.falls - self.falls0),
                        int(bool(self.body.charging()))])

  def __call__(self):
    from pluggybot.contacts import contact_pairs
    mi = self.body.mission
    b = float(mi.backoff_until)
    if b > self.backoff_seen:
      self.trace.write(e="front", t=self.now())
      self.backoff_seen = b
    if self.body.falls > self.falls:
      self.falls = self.body.falls
      self.trace.write(e="fall", t=self.now())
    pairs = contact_pairs(self.d)
    now = set()
    if len(pairs):
      mine = self.mine[pairs]
      one = mine[:, 0] ^ mine[:, 1]
      other = np.where(mine[:, 0], pairs[:, 1], pairs[:, 0])[one]
      now = {int(g) for g in other[~self.floorish[other]]}
    for g in sorted(now - self.touching):
      # ...an ONSET: a geom met after a step without it
      self.trace.write(e="touch", t=self.now(), what=self.names[g], designed=bool(self.designed[g]))
    self.touching = now
    if float(self.d.time) + 1e-9 >= self.next_sample:
      self.next_sample += SAMPLE_S
      self.sample()


def _watch_dock(body, rec: Recorder) -> None:
  """Each dock a charge trip tries (`Body.dock_routine`), into the trace: a
  `dock` as it begins (the standoff reached) and a `dockEnd` with its word
  and its seat entries and plug tries (`_charge_trace`)."""
  orig = body.dock_routine

  def dock_routine():
    tx, ty, _ = body.true_pose()
    sx, sy, _ = body.charge_standoff()
    rec.trace.write(e="dock", t=rec.now(), standoffTrueM=round(math.hypot(tx - sx, ty - sy), 3))
    why = yield from orig()
    trace = list(getattr(body, "_charge_trace", []))
    rec.trace.write(e="dockEnd", t=rec.now(), why=str(why),
                    seatEntries=sum(1 for e in trace if "seat" in e),
                    plugTries=sum(1 for e in trace if "seat" not in e))
    return why

  body.dock_routine = dock_routine


def _watch_plans(mission, rec: Recorder) -> None:
  """Each plan the walk made (`Navigator._plan_near`: `_plan_to`'s held plan
  missed), into the trace, and whether it found none."""
  orig = mission._plan_near

  def _plan_near(*a, **kw):
    planned = orig(*a, **kw)
    rec.trace.write(e="plan", t=rec.now(), none=planned is None)
    return planned

  mission._plan_near = _plan_near


def _leave_routine(life, rec: Recorder, start: tuple):
  """A leave: the charge trip; docked, the plug held `LEAVE_HOLD_S`, then the
  day's own unplug (`HubLifecycle.unplug_routine`) and a walk back to
  `start`. A `held` event as the unplug begins, an `unplug` as it ends;
  "never docked", "still plugged in", or the walk's result."""
  yield from life.go_charge_routine()
  if not life.body.charging():
    return "never docked"
  yield from life.body.hold_routine(LEAVE_HOLD_S)
  rec.trace.write(e="held", t=rec.now(), charging=bool(life.body.charging()))
  yield from life.unplug_routine("leaving, for the instrument")
  rec.trace.write(e="unplug", t=rec.now(), unplugged=not life.body.charging(),
                  trace=life.body.charge_trace())
  if life.body.charging():
    return "still plugged in"
  return (yield from life.body.go_to_routine(start[0], start[1], timeout=LEAVE_WALK_S))


def floor_truth(m, d, prefixes, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
  """What stands on the floor over [x0, x1] x [y0, y1]
  (`visual_memory.floor_grid`'s heights, never widened by the body) with the
  robots of `prefixes` away -- standing there, each one's head read as an
  obstacle 1.5 m up -- and every one put back as it stood."""
  import mujoco
  from depth_spike import AWAY_M
  from visual_memory import floor_grid, stand_as
  kept = d.qpos.copy(), d.qvel.copy(), d.act.copy()
  for i, prefix in enumerate(prefixes):
    stand_as(m, d, prefix, AWAY_M + 5.0 * i, AWAY_M, 0.0)
  try:
    top, _ = floor_grid(m, d, x0, y0, x1, y1)
  finally:
    d.qpos[:], d.qvel[:], d.act[:] = kept
    mujoco.mj_forward(m, d)
  return top


def _save_grid(life, prefixes, path: pathlib.Path) -> None:
  """An explore's map, and the floor's truth under what it holds free, the
  robots away (`floor_truth`)."""
  from pluggybot.mapping.frontier import FREE_THRESH
  from visual_memory import CELL_M
  g = life.body.grid
  iy, ix = np.nonzero(g.grid < FREE_THRESH)
  res = g.resolution
  top, x0, y0 = np.zeros((0, 0)), 0.0, 0.0
  if len(ix):
    xs, ys = g.x_min + (ix + 0.5) * res, g.y_min + (iy + 0.5) * res
    x0, y0 = float(xs.min()), float(ys.min())
    top = floor_truth(life.model, life.data, prefixes, x0, y0, float(xs.max()), float(ys.max()))
  np.savez_compressed(path, grid=g.grid.astype(np.float32), res=res, x_min=g.x_min, y_min=g.y_min,
                      free_thresh=FREE_THRESH, top=top.astype(np.float32), top_x0=x0, top_y0=y0,
                      top_cell=CELL_M)


def trace_path(out: pathlib.Path, name: str, arm: str, k: int, head: str = "lidar",
               d435: str = "part") -> pathlib.Path:
  """A flight's trace; one of another head (#837) or another D435 (`--d435`)
  named so, never over the LIDAR head's or the part's."""
  return out / f"{name}.{arm}.{k}{'' if head == 'lidar' else '.' + head}{views_tag()}{d435_tag(d435)}.trace.jsonl.gz"


def d435_tag(d435: str) -> str:
  """A trace name's part for a D435 preset (`--d435`): none for the part."""
  return "" if d435 == "part" else f".d435-{d435}"


def preset_of(head: dict) -> str:
  """The D435 preset a trace's head says it flew (`--d435`): the part where
  it says none (a trace from before the setting)."""
  return (head.get("d435") or {}).get("preset", "part")


def refuse_mixed_presets(out: pathlib.Path, rows: list) -> None:
  """An arm's totals are one D435's: a folder of flights at two presets is
  refused, never scored as one arm (its flights would key alike)."""
  presets = {r.get("d435", "part") for r in rows}
  if len(presets) > 1:
    raise SystemExit(f"{out} holds flights of {len(presets)} D435 presets ({', '.join(sorted(presets))}): "
                     "score each apart")


def d435_units(d435: str, flier: int = 1):
  """The preset `d435` (`perception.depth.PRESETS`), its first unit the
  FLIER's (`flier`, the robot's number): what an arm's sign names."""
  units = D435_PRESETS[d435]
  return units if flier == 1 else units.swapped()


def fly(name: str, arm: str, k: int, out: pathlib.Path, head: str = "lidar",
        keep: str = HumanoidMission.fix_keeps, d435: str = "part") -> pathlib.Path:
  """One flight, one trace (the module's doc); `keep` what a camera robot's
  dock fix does with its map (`HumanoidMission.fix_keeps`, `--keep`);
  `d435` the preset its robots' D435s are (`--d435`), the first unit the
  flier's."""
  from pluggybot import tick
  from pluggybot.humanoid.mission import HumanoidMission
  HumanoidMission.fix_keeps = keep
  route = ROUTES[name]
  noise = noise_of(name, k)
  path = trace_path(out, name, arm, k, head, d435)
  units = d435_units(d435, route.robot)
  trace = Trace(path)
  budget = budget_of(name)
  trace.write(head={"route": name, "kind": route.kind, "robot": route.robot, "arm": arm, "k": k,
                    "noise": noise, "commit": commit(), "world": WORLD, "start": route.start,
                    "end": route.end, "tolM": route.tol_m, "budgetS": budget,
                    "boundPastS": BOUND_PAST_S, "standS": STAND_S, "budgetRule": [BUDGET_S, BUDGET_S_M],
                    "sampleS": SAMPLE_S, "routesSha1": ROUTES_SHA1,
                    "samples": ["t", "tx", "ty", "tth", "bx", "by", "bth", "falls", "charging"],
                    **({} if head == "lidar" else {"head": head}),
                    **({} if keep == "drop" else {"keep": keep}), "d435": units.numbers(), **views_head()})
  wall0 = time.time()
  try:
    lives = build(arm, noise, head, units)
    me, other = (lives[0], lives[1]) if route.robot == 1 else (lives[1], lives[0])
    sx, sy, sdeg = route.start
    me.body.start_at(sx, sy, math.radians(sdeg))
    # ...each lifecycle's day set up where its robot stands (`begin`: its home,
    # its blacklist, its clocks), and its day routine never driven
    for life, at in ((me, (sx, sy, math.radians(sdeg))), (other, life_start(other))):
      life.begin(at, max_sim_time=STAND_S + budget + 2 * BOUND_PAST_S).close()
    built_s = time.time() - wall0
    # ...both standing `STAND_S` first, sensing, through their bodies' own holds
    tick.run_many([(me.body.stepper, me.body.hold_routine(STAND_S)),
                   (other.body.stepper, other.body.hold_routine(STAND_S))], name=f"stand:{name}")
    rec = Recorder(me, trace)
    me.body.step_hooks.append(rec)
    if VIEWS[0] != "off":
      me.body.step_hooks.append(ViewsLog(me, trace))
    _watch_plans(me.body.mission, rec)
    t0 = float(me.data.time)
    if route.kind == "walk":
      routine = me.body.go_to_routine(*route.end, timeout=budget)
    elif route.kind == "charge":
      _watch_dock(me.body, rec)
      routine = me.go_charge_routine()
    elif route.kind == "leave":
      _watch_dock(me.body, rec)
      routine = _leave_routine(me, rec, route.start)
    elif route.kind == "explore":
      routine = me.explore_routine(budget=route.budget_s, mark_done=False)
    else:
      raise ValueError(route.kind)
    # ...bounded past the budget whatever the routine's own bounds, the other
    # robot held through its body's own hold
    routine = _until(routine, lambda: float(me.data.time) - t0 >= budget + BOUND_PAST_S)
    pairs = [(me.body.stepper, routine), (other.body.stepper, tick.result(None))]
    w0 = time.time()
    result, _ = tick.run_many(pairs, name=f"stack:{name}",
                              waits=[None, lambda: other.body.hold_routine(1.0)])
    wall = time.time() - w0
    rec.sample()
    end = {"result": result if isinstance(result, (bool, str, type(None))) else str(result),
           "simS": round(float(me.data.time) - t0, 3), "wallS": round(wall, 2), "buildS": round(built_s, 2),
           "charging": bool(me.body.charging())}
    drive = me.body.last_drive
    walked = route.kind == "walk" or (route.kind == "leave"
                                      and result not in ("never docked", "still plugged in", "budget"))
    if walked:
      end["drive"] = None if drive is None else {k_: v for k_, v in drive.items()
                                                 if isinstance(v, (int, float, str, bool, type(None)))}
      end["words"] = "" if drive is None or not drive.get("why") else me.body.gave_up(drive)
    elif route.kind in ("charge", "leave"):
      end["words"] = me.charge_failure
    else:
      grid = path.with_name(path.name.replace(".trace.jsonl.gz", ".grid.npz"))
      _save_grid(me, [life.body.handle.prefix for life in (me, other)], grid)
      end["grid"] = grid.name
    mi = me.body.mission
    if mi.judge is not None:
      # ...what the passive LIDAR cast (`judge_log`: the nearest return in the
      # front stop's box, or none)
      end["judgeCasts"] = len(mi.judge_log)
      end["judgeBoxCasts"] = sum(1 for _, near, _ in mi.judge_log if near is not None)
    for r in mi.net_log:
      trace.write(e="net", **r)
    trace.write(end=end)
  except Exception as e:                          # a flight's crash is its end
    import traceback
    trace.write(end={"crashed": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
  finally:
    trace.close()
  return path


#: Every measure `--score` gives a flight, and what it is computed from.
MEASURES = {
  "arrived": "walk: the last sample's TRUE pose within the head's tolM of its end",
  "endM": "walk: that distance, m",
  "tookS": "walk, arrived: the end's simS; charge or leave, docked: the first sample charging",
  "result / words": "the end's routine result and failure words, verbatim",
  "touches / touched": "touch events (contact_pairs, floor left out), each an ONSET (a geom met after a step "
                       "without it, never a step in contact), a charge's designed contacts left out: how many, and what",
  "designedTouches": "touch onsets of a station's plug (a hand taking it, the port seating it), counted apart",
  "falls": "fall events",
  "driftEndM / driftEndDeg": "the last sample's belief off its truth",
  "driftWorstM / driftWorstDeg": "the worst sample's",
  "frontStops": "front events (backoff_until moved later)",
  "plans / noPlan": "plan events (a real plan, never the held one's memo), and those that found none",
  "standoff / tagsFixed / seated / docked": "charge: a dock event begun; a dockEnd not 'station not seen'; "
                                            "one past 'not lined up'; the end's pack charging. leave: docked is "
                                            "any sample charging",
  "left / unplugged / backM / leaveS / leaveTouches": "leave: docked, unplugged (charging seen, then not at the "
                                                      "end) and the last TRUE pose within the head's tolM of its "
                                                      "start (backM), None where it never docked (the charge "
                                                      "route counts docks); the seconds from the unplug's start "
                                                      "(`held`) to the end; the touches from then, apart from "
                                                      "the dock's (also in touches)",
  "freeM2 / wrongM2": "explore: the grid's free cells over the floor's truth beside it (.grid.npz)",
  "wallPerSim": "the end's wallS over its simS",
  "sign test": "each arm against lidar, one-sided, by ROUTE (quoted: a route won where more of the arm's draws "
               "succeeded than lidar's, lost where fewer) and by flight (route and draw; never quoted alone)",
  "net": "net events by what they answered (front, step, bow)",
  "crashed / unfinished": "a crash (the flight's own exception, its end says so) is a walk or charge that failed; "
                          "a trace that ends before its flight did (killed) has no outcome, and is counted",
}


def score_trace(path: pathlib.Path) -> dict:
  """A flight's measures (`MEASURES`), from its trace (and an explore's
  grid) and nothing else."""
  from pluggybot.body import NOT_SEEN
  head, end, samples, ev = None, None, [], []
  try:
    with gzip.open(path, "rt") as f:
      for line in f:
        o = json.loads(line)
        if "s" in o:
          samples.append(o["s"])
        elif "e" in o:
          ev.append(o)
        elif "head" in o:
          head = o["head"]
        elif "end" in o:
          end = o["end"]
  except (EOFError, OSError, zlib.error, json.JSONDecodeError):
    pass                                            # a flight killed part-way: read to its cut
  if head is None:
    name, arm, k = path.name.split(".")[:3]
    head = {"route": name, "kind": ROUTES[name].kind, "robot": ROUTES[name].robot, "arm": arm,
            "k": int(k), "commit": None}
  row = {k: head[k] for k in ("route", "kind", "robot", "arm", "k", "commit")}
  if "head" in head:                             # ...another head than the LIDAR's (#837)
    row["head"] = head["head"]
  if preset_of(head) != "part":                  # ...another D435 than the part (`--d435`)
    row["d435"] = preset_of(head)
  if end is None:
    # ...killed, never ended: no outcome (`_outcome`)
    row["unfinished"] = "the trace ends before its flight did"
    return row
  if "crashed" in end:
    row["crashed"] = end["crashed"]
    return row
  S = np.array(samples, float)
  row["samplesSha1"] = hashlib.sha1(json.dumps(samples).encode()).hexdigest()
  t, tx, ty, tth, bx, by, bth = (S[:, i] for i in range(7))
  dm = np.hypot(bx - tx, by - ty)
  dd = np.abs(np.degrees(np.remainder(bth - tth + math.pi, 2 * math.pi) - math.pi))
  of = lambda e: [x for x in ev if x["e"] == e]   # noqa: E731
  touched = [x["what"] for x in of("touch") if not x.get("designed")]
  row.update(result=end["result"], words=end.get("words"), simS=end["simS"],
             wallPerSim=round(end["wallS"] / end["simS"], 3) if end["simS"] > 0 else None,
             touches=len(touched), touched=sorted(set(touched)),
             designedTouches=sum(1 for x in of("touch") if x.get("designed")), falls=len(of("fall")),
             driftEndM=round(float(dm[-1]), 3), driftEndDeg=round(float(dd[-1]), 2),
             driftWorstM=round(float(dm.max()), 3), driftWorstDeg=round(float(dd.max()), 2),
             frontStops=len(of("front")), plans=len(of("plan")),
             noPlan=sum(1 for x in of("plan") if x["none"]))
  if head["kind"] == "walk":
    ex, ey = head["end"]
    to_end = np.hypot(tx - ex, ty - ey)
    row["endM"] = round(float(to_end[-1]), 3)
    row["arrived"] = bool(to_end[-1] <= head["tolM"])
    row["tookS"] = end["simS"] if row["arrived"] else None
    row["drive"] = end.get("drive")
  elif head["kind"] == "charge":
    ends = [x["why"] for x in of("dockEnd")]
    row.update(standoff=bool(of("dock")),
               tagsFixed=any(w not in (NOT_SEEN, "no station") for w in ends),
               seated=any(w not in (NOT_SEEN, "no station", "not lined up") for w in ends),
               docked=bool(end["charging"]), docks=ends)
    on = np.nonzero(S[:, 8] > 0)[0]
    row["tookS"] = round(float(t[on[0]]), 2) if len(on) else None
  elif head["kind"] == "leave":
    on = np.nonzero(S[:, 8] > 0)[0]
    sx, sy = head["start"][:2]
    back = float(np.hypot(tx[-1] - sx, ty[-1] - sy))
    docked = bool(len(on))
    unplugged = docked and not S[-1, 8] > 0
    held = of("held")
    since = held[-1]["t"] if held else None
    leaving = [x["what"] for x in of("touch") if not x.get("designed") and since is not None and x["t"] >= since]
    row.update(docks=[x["why"] for x in of("dockEnd")], docked=docked, unplugged=unplugged, backM=round(back, 3),
               left=None if not docked else bool(unplugged and back <= head["tolM"]),
               tookS=round(float(t[on[0]]), 2) if docked else None,
               leaveS=round(end["simS"] - since, 2) if since is not None else None,
               leaveTouches=len(leaving), leaveTouched=sorted(set(leaving)), drive=end.get("drive"))
  else:
    g = np.load(path.with_name(end["grid"]))
    iy, ix = np.nonzero(g["grid"] < g["free_thresh"])
    res, top = float(g["res"]), g["top"]
    if len(ix) and top.size:
      from visual_memory import BLOCK_Z_M
      xs, ys = g["x_min"] + (ix + 0.5) * res, g["y_min"] + (iy + 0.5) * res
      cx = np.clip(np.round((xs - g["top_x0"]) / g["top_cell"]).astype(int), 0, top.shape[1] - 1)
      cy = np.clip(np.round((ys - g["top_y0"]) / g["top_cell"]).astype(int), 0, top.shape[0] - 1)
      wrong = top[cy, cx] > BLOCK_Z_M
    else:
      wrong = np.zeros(0, bool)
    row.update(freeM2=round(float((~wrong).sum()) * res * res, 2),
               wrongM2=round(float(wrong.sum()) * res * res, 2))
  net: dict = {}
  for x in of("net"):
    net[x["net"]] = net.get(x["net"], 0) + 1
  if net or "judgeCasts" in end:
    row["net"] = net
  return row


#: Printed above every score: how a flight's start differs from a day's.
READING = ("A served day starts with a full turn on the spot, the instrument with a 2 s stand, as a robot "
           "has after a stand-up: under cameras a flight starts with the forward view only.")


def half_of(route: str) -> str:
  """The stamped half a route is in: `dev` or `held`."""
  return "held" if "held" in ROUTES[route].sets else "dev"


def score(out: pathlib.Path) -> list[dict]:
  """Every trace in `out` scored, each half's rows into its own file
  (`score_dev.jsonl`, `score_held.jsonl`: the held-out half's are never
  opened by whoever flew it), and for each half apart printed: each arm's
  totals (walks arrived, charges docked, touches, falls, drift, front stops,
  the pace: wall seconds a sim second on that machine), the sign tests
  against lidar (`sign_tests`), and whether the judge's check flights flew
  as the cameras' did."""
  rows = [score_trace(p) for p in sorted(out.glob("*.trace.jsonl.gz"))]
  heads = {r.get("head", "lidar") for r in rows}
  if len(heads) > 1:                             # ...an arm's totals are one head's (#837)
    raise SystemExit(f"{out} holds flights of {len(heads)} heads ({', '.join(sorted(heads))}): score each apart")
  refuse_mixed_presets(out, rows)
  print(READING)
  for half in ("dev", "held"):
    mine = [r for r in rows if half_of(r["route"]) == half]
    (out / f"score_{half}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mine))
    print(f"== {half}: {len(mine)} flights")
    for line in totals(mine) + sign_tests(mine) + judge_check(mine):
      print(line)
  return rows


def totals(rows: list[dict]) -> list[str]:
  """Each arm's totals over `rows`."""
  out = []
  for arm in dict.fromkeys(r["arm"] for r in rows):
    mine = [r for r in rows if r["arm"] == arm]
    ok = [r for r in mine if "crashed" not in r and "unfinished" not in r]
    # ...a crashed walk or charge is one that failed (`_outcome`)
    walks = [_outcome(r) for r in mine if r["kind"] == "walk" and _outcome(r) is not None]
    charges = [_outcome(r) for r in mine if r["kind"] == "charge" and _outcome(r) is not None]
    leaves = [r for r in mine if r["kind"] == "leave"]
    left = [_outcome(r) for r in leaves if _outcome(r) is not None]
    sim = sum(r["simS"] for r in ok)
    wall = sum(r["wallPerSim"] * r["simS"] for r in ok if r["wallPerSim"])
    out.append(f"{arm}: {len(mine)} flights ({sum('crashed' in r for r in mine)} crashed, "
               f"{sum('unfinished' in r for r in mine)} unfinished); walks arrived "
               f"{sum(walks)}/{len(walks)}; charges docked "
               f"{sum(charges)}/{len(charges)}; "
               + (f"leaves left {sum(left)}/{len(left)} (of {len(leaves)}: docked "
                  f"{sum(bool(r.get('docked')) for r in leaves)}, unplugged "
                  f"{sum(bool(r.get('unplugged')) for r in leaves)}, touches leaving "
                  f"{sum(r.get('leaveTouches', 0) for r in leaves)}); " if leaves else "")
               + f"touches {sum(r['touches'] for r in ok)} "
               f"(and {sum(r['designedTouches'] for r in ok)} designed); falls {sum(r['falls'] for r in ok)}; "
               f"front stops {sum(r['frontStops'] for r in ok)}; drift worst median "
               f"{np.median([r['driftWorstM'] for r in ok]) if ok else float('nan'):.3f} m; "
               f"pace {wall / sim if sim else float('nan'):.3f} wall s a sim s")
  return out


def _outcome(row: dict) -> bool | None:
  """A flight's outcome for the sign test: a walk arrived, a charge docked,
  a leave got away (`left`); a crash did neither (under "cameras" a reader
  somebody forgot raises, and that is the arm's failure); a flight killed
  before it ended, an explore, or a leave that never docked (a dock is the
  charge route's to count) has none."""
  if "unfinished" in row or row["kind"] not in ("walk", "charge", "leave"):
    return None
  if "crashed" in row:
    return False
  if row["kind"] == "leave":
    return row["left"]
  return bool(row["arrived"] if row["kind"] == "walk" else row["docked"])


def _sign_p(won: int, lost: int) -> tuple[float, float]:
  """The one-sided sign test's p each way: the chance a fair coin gives at
  least `won` (better), or at least `lost` (worse), of `won + lost`."""
  n = won + lost
  tail = lambda x: sum(math.comb(n, i) for i in range(x, n + 1)) / 2 ** n  # noqa: E731
  return tail(won), tail(lost)


def sign_tests(rows: list[dict], ref: str = "lidar") -> list[str]:
  """Each arm against `ref`, one-sided, two ways (#837's reading; the stamp's
  section 4). BY ROUTE, the one quoted: over the draws both flew to an
  outcome, a route is won where more of the arm's succeeded than `ref`'s,
  lost where fewer, a tie otherwise -- three draws of one route are one
  place. BY FLIGHT (route and draw), printed beside it, never quoted alone."""
  by = {(r["route"], r["k"], r["arm"]): _outcome(r) for r in rows}
  out = []
  for arm in dict.fromkeys(a for _, _, a in by):
    if arm == ref or arm.endswith("+judge"):
      continue
    pairs: dict[str, list[tuple[bool, bool]]] = {}
    for (route, k, a), o in by.items():
      o_ref = by.get((route, k, ref))
      if a == arm and o is not None and o_ref is not None:
        pairs.setdefault(route, []).append((o, o_ref))
    rw = sum(1 for ps in pairs.values() if sum(o for o, _ in ps) > sum(o for _, o in ps))
    rl = sum(1 for ps in pairs.values() if sum(o for o, _ in ps) < sum(o for _, o in ps))
    fw = sum(1 for ps in pairs.values() for o, oref in ps if o and not oref)
    fl = sum(1 for ps in pairs.values() for o, oref in ps if oref and not o)
    nf = sum(len(ps) for ps in pairs.values())
    (rb, rwo), (fb, fwo) = _sign_p(rw, rl), _sign_p(fw, fl)
    out.append(f"{arm} against {ref}, BY ROUTE: {len(pairs)} routes, won {rw}, lost {rl}, tied "
               f"{len(pairs) - rw - rl}; one-sided sign test p = {rb:.3g} (better), {rwo:.3g} (worse)")
    out.append(f"  by flight (never quoted alone): {nf} paired flights, won {fw}, lost {fl}, alike "
               f"{nf - fw - fl}; p = {fb:.3g} (better), {fwo:.3g} (worse)")
  return out


def judge_check(rows: list[dict]) -> list[str]:
  """The passive LIDAR steers nothing: each `cameras+judge` flight's samples
  are the `cameras` flight's of its route and draw, byte for byte."""
  bare = {(r["route"], r["k"]): r.get("samplesSha1") for r in rows if r["arm"] == "cameras"}
  checks = [(r["route"], r["k"], r.get("samplesSha1")) for r in rows if r["arm"] == "cameras+judge"]
  if not checks:
    return []
  same = [c for c in checks if c[2] is not None and bare.get(c[:2]) == c[2]]
  differ = [f"{route}/{k}" for route, k, sha in checks if (route, k, sha) not in same]
  return [f"judge check: {len(same)} of {len(checks)} cameras+judge flights flew as cameras did"
          + (f"; NOT: {', '.join(differ)}" if differ else "")]


def measure() -> dict:
  """Each route's ends and its way's length over the floor, by the truth
  (`visual_memory.floor_grid`, `Ways`), and the other robot's distance from
  them."""
  from visual_memory import Ways, floor_grid, pair_world
  from pluggybot.lifecycle import world_config
  m, d = pair_world()[:2]
  x0, y0, x1, y1 = world_config(WORLD)["grid_bounds"]
  _, blocked = floor_grid(m, d, x0, y0, x1, y1)
  ways = Ways(blocked, x0, y0)
  out = {}
  for name, r in ROUTES.items():
    sx, sy, _ = r.start
    ox, oy, _ = STARTS[3 - r.robot]
    row = {"kind": r.kind, "robot": r.robot, "start": r.start, "end": r.end, "what": r.what,
           "sets": list(r.sets), "otherStartM": round(math.hypot(sx - ox, sy - oy), 2)}
    if r.end is not None:
      src, dist, _ = ways.from_(sx, sy, limit_m=80.0)
      dst = ways.cell(*r.end)
      row["lengthM"] = (None if src is None or dst is None or not np.isfinite(dist[dst])
                        else round(float(dist[dst]), 1))
      row["otherEndM"] = round(math.hypot(r.end[0] - ox, r.end[1] - oy), 2)
    out[name] = row
  return out


def _until(routine, stop):
  """`routine` driven until `stop()` reads true, then closed: its result,
  or "budget" where the bound ended it."""
  try:
    cmd = next(routine)
    while True:
      if stop():
        routine.close()
        return "budget"
      cmd = routine.send((yield cmd))
  except StopIteration as e:
    return e.value


def _job(args) -> None:
  name, arm, k, out, head, keep, d435 = args[:7]
  if len(args) > 7:
    set_views(*args[7])
  path = fly(name, arm, k, pathlib.Path(out), head, keep, d435)
  row = score_trace(path)
  print(json.dumps({**{k_: row.get(k_) for k_ in ("route", "arm", "k", "arrived", "docked", "result",
                                                   "simS", "wallPerSim", "crashed")}, "d435": d435}), flush=True)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--route", action="append", default=[], help="a route by name (repeat)")
  ap.add_argument("--set", action="append", default=[], help="every route of a set: served, "
                  "probe, doorway, turn, charge, leave, explore; dev or held (the halves); all")
  ap.add_argument("--arm", nargs="+", default=["lidar"], choices=ARMS, help="the arms (`ARMS`)")
  ap.add_argument("--k", nargs="+", type=int, default=[0], help="the draws: each its own noise")
  ap.add_argument("--jobs", type=int, default=1, help="flights at once, each its own process")
  ap.add_argument("--out", default=None, help="DIR: one trace a flight")
  ap.add_argument("--list", action="store_true", help="the set, measured over the floor")
  ap.add_argument("--score", metavar="DIR", help="score DIR's traces (and nothing else)")
  ap.add_argument("--head", default="lidar", choices=("lidar", "cameras"),
                  help="every robot wears this head (#837): with no LIDAR, a cameras arm")
  ap.add_argument("--keep", default=HumanoidMission.fix_keeps, choices=FIX_KEEPS,
                  help="what a camera robot's dock fix does with its map (`humanoid.mission.FIX_KEEPS`; "
                  "default the robot's own, `HumanoidMission.fix_keeps`): "
                  "one a run, its traces named as any other's (give each its own --out)")
  ap.add_argument("--d435", default="part", choices=tuple(D435_PRESETS),
                  help="every robot's depth camera's error (`perception.depth.PRESETS`): part, as built; "
                  "datasheet, the sheet's bounds (the flier's bias +, the other robot's -); one a run")
  ap.add_argument("--views", default="off", choices=("off", "1", "2", "4"),
                  help="the remembered views (C75, `HumanoidMission.view_plan`): off, or a left picture "
                  "re-placed every N m walked; the camera head's eye at EYE_URL draws what is asked")
  ap.add_argument("--views-size", default="full", choices=tuple(VIEW_SIZES),
                  help="the pictures' size with the views on: the stream's 728 x 544, half, a quarter")
  ap.add_argument("--views-gain", type=float, default=None,
                  help="with the views on, re-place only against views laid at least this many m of walk nearer "
                  "a placing than the belief (default `perception.views.GAIN_M`; 0 is C75's first rule)")
  args = ap.parse_args()
  if args.score:
    score(pathlib.Path(args.score).expanduser())
    return
  from pluggybot.batch import watched
  watched()
  if args.list:
    print(json.dumps(measure(), indent=1))
    return
  names = list(args.route)
  for s in args.set:
    names += [n for n, r in ROUTES.items() if s == "all" or s in r.sets]
  if not names or args.out is None:
    ap.error("name a --route or a --set, and --out")
  check_stamp()
  out = pathlib.Path(args.out).expanduser()
  out.mkdir(parents=True, exist_ok=True)
  set_views(args.views, args.views_size, args.views_gain)    # ...refused here, before any flight, where cv2 is missing
  jobs = [(n, a, k, str(out), args.head, args.keep, args.d435, (args.views, args.views_size, args.views_gain))
          for n in dict.fromkeys(names) for k in args.k for a in args.arm]
  if args.jobs <= 1:
    for j in jobs:
      _job(j)
    return
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
    for _ in pool.imap_unordered(_job, jobs):
      pass


if __name__ == "__main__":
  main()
