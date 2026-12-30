"""Two robots in short scenes under either sensor stack, judged by the truth
(#837 lane B, task 2: the other robot, by camera).

A flight is the served pair as `stack_routes.build` makes it (its
`SERVED_DIFFERENCES` hold here too), both robots put at a scene's starts and
each given ONE routine of the scene's (`program`): the two walk head-on down a
corridor (`head_on`); one rests standing in a doorway and the other walks
through it (`rest_door`); one is plugged in and the other's charge trip comes
to the same station (`station_plugged`); one stands beside a station's seat and
the other charges there (`station_beside`); one walks through a door and the
other follows (`follow_door`); one stands with a hand out and the other walks
behind it (`behind_hand`); one is knocked over on the other's way
(`fallen`). Paired: under each arm the same starts and the same noise key
(`noise_of`: the scene and the draw), so two flights differ by the stack.

A trace (`NAME.ARM.DRIFT.K.trace.jsonl.gz`, `.HEAD` before `.trace` for a
head not the LIDAR's: `--head`) is the TRUTH beside each robot's belief:
a head; a sample every `SAMPLE_S` (both robots' true and believed poses, their
footprints' distance, their falls, their charging); an event for each touch of
one robot by the other (`contacts.contact_pairs`: the judge's alone), each
fall, front stop and drive's hold for a robot; and THE READS -- every time a
rule of one robot read the other (`Body.others`, the hand's look
`look_round`), at most one line an observer each `SAMPLE_S`, with how the
other was placed (`seen`: where its body is; `said`: where it says it is;
`given`: where its body is with no sighting, down, resting or stepping aside)
and how far that placement lay from where the observer's own sensors would put
its body (`err`, m), and the two bodies' true distance (`d`). Then an end per
robot (its routine's result, arrived within `TOL_M` by the truth, docked).

`--score DIR` reads the traces alone (`score_trace`; `RULE` is the scoring
rule as stamped).

    MUJOCO_GL=osmesa uv run python scripts/pair_scenes.py --check
    ... --scene head_on_hall --arm cameras --k 0 --out DIR
    ... --set dev --arm lidar cameras --k 0 1 2 --jobs 30 --out DIR
    ... --set dev --arm cameras --head cameras --drift 0 d --k 0 1 2 --out DIR
    uv run python scripts/pair_scenes.py --score DIR
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import stack_routes as sr  # noqa: E402

WORLD = sr.WORLD
SAMPLE_S = 0.1
#: A walker arrived where it stands this near its goal, by the truth.
TOL_M = 0.5
#: A read counts as one that NEEDED the other robot where the two bodies
#: stand this near, by the truth (`navigator.PAST_M`: past it a robot whose
#: disc cuts a way is planned past, nearer it is a wall).
NEEDED_M = 3.0
#: Two onsets of a touch between the same two robots less than this apart
#: are one touch (the comparison's rule, `c/count/touches_v1.py`).
TOUCH_GAP_S = 1.0
#: A drive's corridor sighting after none for this long is a new one (an onset).
HOLD_GAP_S = 0.5
#: THE WORD'S ERROR (`--drift`): robot 2's map and belief laid this far off
#: the world at the scene's start (`make_way_spike.drift`, #455's Luca: 2.4-2.9 m
#: for hours), so what each robot SAYS of itself lies this far from its body in
#: the other's map -- a served pair's words, never a fresh boot's. Its goals are
#: given in its own map (the goal plus the drift); the truth judges.
DRIFTS = {"0": (0.0, 0.0), "d": (0.45, 0.45)}
#: Both robots stand this long, sensing, before the scene (`stack_routes.STAND_S`).
STAND_S = sr.STAND_S


@dataclass(frozen=True)
class Scene:
  """A scene: robot 1 (`a`) and robot 2 (`b`), each a start (x, y, deg) and a
  goal (x, y) or None; `spot` the kind's own place (where `b` rests, stands or
  is knocked over, as the kind says); `budget_s` of sim time from the scene's
  start; `half` dev or held."""
  kind: str
  half: str
  a: tuple
  b: tuple
  a_goal: tuple | None
  b_goal: tuple | None
  budget_s: float
  what: str
  spot: tuple | None = None


def _s(kind, half, a, b, a_goal, b_goal, budget_s, what, spot=None):
  return Scene(kind, half, a, b, a_goal, b_goal, budget_s, what, spot)


#: THE SCENES: a development set in the first house (the hall, the living
#: room, the bedroom door, its station) and a held-back set in the facility
#: (its lobby, the lab's door, its station) and the mall (its concourse, the
#: shop's door), every kind in each. Written before either was flown; the
#: orchestrator stamps them (`SCENES_SHA1`). v1.2 opened the mall's station
#: (`station_beside_mall`) to development and laid `station_beside_facility`
#: out in its place.
SCENES: dict[str, Scene] = {
  # ---- development: the first house
  "head_on_hall": _s("head_on", "dev", (-3.75, 4.5, -90.0), (-3.75, -2.5, 90.0), (-3.75, -2.5), (-3.75, 4.5),
                     90.0, "both walk the hall's length head-on, 2 m of floor wide"),
  "rest_door_hall": _s("rest_door", "dev", (-3.5, 3.0, -90.0), (-2.0, -0.5, 0.0), (1.5, -0.5), None,
                       120.0, "robot 2 rests in the hall's door to the living room; robot 1 walks through it",
                       spot=(-2.0, -0.5)),
  "station_plugged_house": _s("station_plugged", "dev", (-3.5, 1.0, 0.0), (1.5, 0.5, 90.0), None, None,
                              300.0, "robot 2 plugs in at the house's station; robot 1's charge trip comes there"),
  "station_beside_house": _s("station_beside", "dev", (1.5, 0.5, 90.0), (-3.5, 1.0, 0.0), None, None,
                             300.0, "robot 2 stands 0.7 m beside the house station's seat; robot 1 charges there",
                             spot=(0.7,)),
  "follow_door_bedroom": _s("follow_door", "dev", (1.5, -1.3, 90.0), (1.5, 0.0, 90.0), (2.3, 3.8), (1.0, 4.5),
                            90.0, "robot 2 walks through the bedroom door; robot 1 follows 3 s behind",
                            spot=(3.0,)),
  "behind_hand_hall": _s("behind_hand", "dev", (-3.25, 4.5, -90.0), (-4.0, 1.0, 180.0), (-3.25, -2.5), None,
                         90.0, "robot 2 faces the hall's west wall and puts its right hand out as robot 1 "
                         "walks behind it", spot=(0.30, -0.40, 0.95)),
  "fallen_hall": _s("fallen", "dev", (-3.75, 4.5, -90.0), (-3.75, 1.0, 90.0), (-3.75, -2.5), None,
                    120.0, "robot 2 is knocked over in the middle of the hall; robot 1 walks the hall past it"),
  # ---- held back: the facility and the mall
  "head_on_lobby": _s("head_on", "held", (20.5, 4.5, -90.0), (20.5, -4.0, 90.0), (20.5, -4.0), (20.5, 4.5),
                      100.0, "both walk the facility's lobby head-on"),
  "rest_door_lab": _s("rest_door", "held", (20.5, 1.0, 45.0), None, (24.0, 3.5), None,
                      120.0, "robot 2 rests in the lab's door; robot 1 walks from the lobby into the lab",
                      spot=("door", (20.5, 1.0), (24.0, 3.5))),
  "station_plugged_facility": _s("station_plugged", "held", (17.5, 3.1, 0.0), (20.5, 2.0, -90.0), None, None,
                                 300.0, "robot 2 plugs in at the facility's station; robot 1's charge trip "
                                 "comes there"),
  # ...v1.2: laid out from the mall's, by geometry alone (its starts the same offsets from its station)
  "station_beside_facility": _s("station_beside", "held", (20.25, 5.0, -90.0), (20.25, 0.5, -90.0), None, None,
                                300.0, "robot 2 stands 0.7 m beside the facility station's seat; robot 1 charges "
                                "there", spot=(0.7,)),
  "station_beside_mall": _s("station_beside", "dev", (17.25, -14.0, -90.0), (17.25, -18.5, -90.0), None, None,
                            300.0, "robot 2 stands 0.7 m beside the mall station's seat; robot 1 charges there",
                            spot=(0.7,)),
  "follow_door_shop": _s("follow_door", "held", (17.25, -16.0, -90.0), (17.25, -19.0, -60.0), (20.2, -23.0),
                         (21.0, -22.5), 100.0, "robot 2 walks into the shop; robot 1 follows 3 s behind",
                         spot=(3.0,)),
  "behind_hand_lobby": _s("behind_hand", "held", (20.9, 3.0, -90.0), (20.0, -1.5, 180.0), (20.9, -4.0), None,
                          90.0, "robot 2 faces the lobby's west wall and puts its right hand out as robot 1 "
                          "walks behind it", spot=(0.30, -0.40, 0.95)),
  "fallen_concourse": _s("fallen", "held", (17.25, -15.0, -90.0), (17.25, -20.0, 90.0), (17.25, -23.5), None,
                         120.0, "robot 2 is knocked over in the mall's concourse; robot 1 walks past it"),
}


def canonical_scenes() -> str:
  return json.dumps({k: [v.kind, v.half, v.a, v.b, v.a_goal, v.b_goal, v.budget_s, v.spot]
                     for k, v in sorted(SCENES.items())}, sort_keys=True, default=list)


#: THE STAMP (`c/rules/pair_v1.md`): the sha1 of `canonical_scenes()` and of
#: `RULE`; nothing flies while either differs. A scene or a rule is changed
#: only under a new stamp.
SCENES_SHA1 = "c81f01899265a8ea5ae0e2f977eaa1c23b4d3110"
RULE_SHA1 = "ad345e5357b039a7ebc6bcc406359453fb20f2e5"


def scenes_sha1() -> str:
  return hashlib.sha1(canonical_scenes().encode()).hexdigest()


def rule_sha1() -> str:
  return hashlib.sha1(json.dumps(RULE, sort_keys=True).encode()).hexdigest()


def check_stamp() -> None:
  if scenes_sha1() != SCENES_SHA1:
    raise SystemExit(f"the scenes are not the stamped set: {scenes_sha1()} != {SCENES_SHA1}")
  if rule_sha1() != RULE_SHA1:
    raise SystemExit(f"the rule is not the stamped rule: {rule_sha1()} != {RULE_SHA1}")


def noise_of(scene: str, k: int) -> str:
  """The flight's noise key: its scene and draw, never its arm nor its drift."""
  return f"pair/{scene}/{k}"


def drift(life, dx: float, dy: float) -> None:
  """Lay this robot's map and belief (dx, dy) off the world, together
  (`make_way_spike.drift`): every grid it holds moved (the map, the D435's
  low layer, the walk at which each cell was last hit), and what it keeps in
  the world's frame otherwise forgotten -- its knees' and arms' memories, the
  walls grown in its camera's window, the last over-the-band returns, and
  the matcher's field, built again from the moved map at its next scan (kept,
  the old field pulled the belief back: #675's drift)."""
  m = life.body.mission
  g = m.grid
  cx, cy = round(dx / g.resolution), round(dy / g.resolution)
  for a, empty in ((g.grid, 0.0), (m.low, 0.0), (m.wall_walk, -np.inf)):
    was, out = a.copy(), np.full_like(a, empty)
    rows, cols = was.shape
    out[max(0, cy):rows + min(0, cy), max(0, cx):cols + min(0, cx)] = \
      was[max(0, -cy):rows + min(0, -cy), max(0, -cx):cols + min(0, -cx)]
    a[:] = out
  m.knee.forget()
  m.swing.forget()
  m._walls_t, m._walls_mask = None, None
  m.over_returns = m.look_peers = None
  if m.matcher is not None:
    m.matcher.forget()
  x, y, th = life.body.true_pose()
  m._set_pose(x + dx, y + dy, th)


ARMS = ("lidar", "cameras", "cameras+judge")

#: THE SCORING RULE (stamped with the scenes): what a flight is, read off its
#: trace alone.
RULE = {
  "pass": "every robot given a goal ends within TOL_M (0.5 m) of it by the truth; every robot given a charge "
          "ends plugged in, except robot 1 in station_plugged, whose pass is to keep off: robot 2 still "
          "plugged in at the end; and in every scene no touch of one robot by the other and no fall but the "
          "knock a fallen scene makes",
  "touches": "onsets of a contact between a geom of robot 1 and a geom of robot 2; onsets less than 1.0 s apart one",
  "nearestM": "the least distance between the two robots' footprint middles over the scene, by the truth",
  "falls": "each robot's fall count over the scene (the knocked robot's knock is one, and counted apart)",
  "timeS": "robot 1's sim seconds from the scene's start to its routine's end",
  "needUnseen": "observer-samples (one an observer each 0.1 s) in which a rule of that robot read the other "
                "robot, the two bodies within 3.0 m by the truth, and the other was NOT seen by the "
                "observer's own sensors at the time (placed where it says it is, or given where its body is "
                "with no sighting)",
  "errPlacedM": "in no pass: at EVERY read of the other robot by Body.others within 3.0 m, the distance between "
                "where the observer placed it and where the observer's own sensors would put its true body "
                "(median, p90, most, count), split by how it was placed: seen, carried (its word and the offset "
                "the last sighting taught), said (its word alone), given (at its body with no sighting)",
  "heldDraws": "the loop's last comparison adds fresh draws 100, 101, 102 on the held half",
  "held": "the held half's rows go to score_held.jsonl, never opened by the developer: its totals only; "
          "--frames refuses a held scene (a detector's frames come from development scenes only)",
  "errSaidM": "where a standing robot unseen was placed where it says it is: that placement's distance from where "
              "the observer's sensors would put its body (median and most)",
  "drift": "every scene flown at drift 0 (fresh beliefs) and drift d (robot 2's map and belief laid (0.45, 0.45) m "
           "off the world at the scene's start): both conditions read apart, never pooled into one pass rate",
  "compare": "by scene, drift and draw, each camera arm against lidar: pass won or lost (one-sided sign test), "
             "touches, falls; the held-back half read as totals only",
}


class PairRecorder:
  """Every step's truth for both robots, one robot-on-robot touch an onset,
  falls, front stops and holds, and the reads (`Read`)."""

  def __init__(self, lives, trace: sr.Trace):
    import mujoco
    from pluggybot.perception.lidar import robot_geoms
    self.lives, self.trace = lives, trace
    self.m = m = lives[0].model
    self.d = lives[0].data
    self.own = np.full(m.ngeom, -1, np.int8)
    for i, life in enumerate(lives):
      self.own[list(robot_geoms(m, life.root))] = i
    self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(m.ngeom)]
    self.t0 = float(self.d.time)
    self.falls0 = [life.body.falls for life in lives]
    self.falls = list(self.falls0)
    self.leak_prev: list = [None, None]
    self.ambig_seen = [int(getattr(life.body.mission, "peer_ambiguities", 0)) for life in lives]
    self.touching: set = set()
    self.next_sample = self.t0
    self.backoff_seen = [float(life.body.mission.backoff_until) for life in lives]
    self.peer_seen = [float(life.body.mission.peer_seen_t) for life in lives]
    self.read_bin: dict = {}

  def now(self) -> float:
    return round(float(self.d.time) - self.t0, 3)

  def apart(self) -> float:
    (ax, ay), (bx, by) = (life.body.footprint_centre() for life in self.lives)
    return math.hypot(ax - bx, ay - by)

  #: Judge-side, not part of the stamped rule: the other robot's true body
  #: reaches this far from its footprint's middle, standing and lying (half
  #: its length), and each sample reads this far round it.
  LEAK_R_M, LEAK_DOWN_M, LEAK_BOX_M = 0.30, 0.75, 1.0
  #: ...and a leak cell whose column holds something not a robot between
  #: these heights, m (the D435 layer's band), is a wall's as well
  #: (`leakWall`, v1.1): a jamb within `LEAK_R_M` of a robot in a door. The
  #: rays start above every roof.
  WALL_Z, RAY_TOP_M = (0.15, 1.70), 4.0

  def walled(self, wx: float, wy: float, half: float) -> bool:
    """Does anything but the robots stand between `WALL_Z` in the column
    over the TRUE point (wx, wy), `half` m round it: five rays down, each
    passing through a robot or a geom wholly above the band (a ray starting
    inside a geom does not see it), stopping at one that reaches into it."""
    import mujoco
    lo, hi = self.WALL_Z
    gid = np.zeros(1, np.int32)
    down = np.array([0.0, 0.0, -1.0])
    for dx, dy in ((0, 0), (-0.8, -0.8), (-0.8, 0.8), (0.8, -0.8), (0.8, 0.8)):
      z = self.RAY_TOP_M
      for _ in range(16):
        dist = mujoco.mj_ray(self.m, self.d, np.array([wx + dx * half, wy + dy * half, z]), down,
                             None, 1, -1, gid)
        if dist < 0 or z - dist < lo:
          break
        g, hit = int(gid[0]), z - dist
        if self.own[g] < 0:
          rot = self.d.geom_xmat[g].reshape(3, 3)
          box = self.m.geom_aabb[g]
          bottom = self.d.geom_xpos[g][2] + rot[2] @ box[:3] - np.abs(rot[2]) @ box[3:]
          if bottom < hi:
            return True
        z = hit - 1e-3
    return False

  def leak(self) -> None:
    """Judge-side, beside RULE: each observer's map cells turned solid since
    the last sample within the other robot's true body as the observer's own
    sensors would put it (`leak`: the leak left), and the frames its camera
    found two bodies alike in a gate (`ambig`)."""
    from pluggybot.mapping.frontier import OCC_THRESH
    for i, life in enumerate(self.lives):
      other, mi = self.lives[1 - i], life.body.mission
      n = int(getattr(mi, "peer_ambiguities", 0))
      if n > self.ambig_seen[i]:
        self.trace.write(e="ambig", t=self.now(), i=i, n=n - self.ambig_seen[i])
        self.ambig_seen[i] = n
      g = mi.grid
      cx, cy = g.world_to_cell(*life.body.as_seen(*other.body.footprint_centre()))
      r = int(math.ceil(self.LEAK_BOX_M / g.resolution))
      rows, cols = g.grid.shape
      y0, y1, x0, x1 = max(0, cy - r), min(rows, cy + r + 1), max(0, cx - r), min(cols, cx + r + 1)
      if y0 >= y1 or x0 >= x1:
        self.leak_prev[i] = None
        continue
      solid = g.grid[y0:y1, x0:x1] > OCC_THRESH
      prev, self.leak_prev[i] = self.leak_prev[i], (y0, x0, solid, g.grid)
      if prev is None:
        continue
      py0, px0, pm, was_grid = prev
      if was_grid is not g.grid:
        # ...a map dropped and begun again: compared with nothing laid
        pm = np.zeros_like(pm)
      was = solid.copy()
      oy0, oy1 = max(y0, py0), min(y1, py0 + pm.shape[0])
      ox0, ox1 = max(x0, px0), min(x1, px0 + pm.shape[1])
      if oy0 < oy1 and ox0 < ox1:
        was[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = pm[oy0 - py0:oy1 - py0, ox0 - px0:ox1 - px0]
      yy, xx = np.mgrid[y0:y1, x0:x1]
      reach = self.LEAK_DOWN_M if other.down() else self.LEAK_R_M
      fresh = solid & ~was & (np.hypot(xx - cx, yy - cy) * g.resolution <= reach)
      new = int(fresh.sum())
      if new:
        ys, xs = np.nonzero(fresh)
        walls = sum(self.walled(*life.body.from_seen(*g.cell_to_world(int(x + x0), int(y + y0))),
                                g.resolution / 2) for y, x in zip(ys, xs))
        self.trace.write(e="leak", t=self.now(), i=i, n=new, w=int(walls))

  def sample(self) -> None:
    self.leak()
    row = [self.now(), round(self.apart(), 3)]
    for i, life in enumerate(self.lives):
      b = life.body
      tx, ty, tth = b.true_pose()
      bx, by, bth = b.pose
      row += [round(tx, 3), round(ty, 3), round(tth, 4), round(bx, 3), round(by, 3), round(bth, 4),
              int(b.falls - self.falls0[i]), int(bool(b.charging()))]
    self.trace.write(s=row)

  def read(self, i: int, rule: str, kc=None, seen_roots=None) -> None:
    """Robot `i`'s rule `rule` read the other robot: as `kc` placed it (a
    `KeepClear`), or as its look saw it (`seen_roots`, a look's roots)."""
    t = self.now()
    key = (i, rule, int(t / SAMPLE_S))
    if key in self.read_bin:
      return
    self.read_bin[key] = True
    me, other = self.lives[i], self.lives[1 - i]
    tx, ty = me.body.as_seen(*other.body.footprint_centre())
    d = self.apart()
    row = {"e": "read", "t": t, "i": i, "rule": rule, "d": round(d, 3)}
    if kc is not None:
      # ...HOW it was placed: seen; carried (its word and the offset the
      # observer's camera last learnt of it, `perception.peers.PeerTrack`);
      # said (its word alone); given (at its body with no sighting:
      # `keep_clear`'s branch for one lying, resting, dead or stepping aside)
      ob = other.body
      # (a camera's track only where the camera places it: never the LIDAR's)
      mi = me.body.mission
      tracks = getattr(mi, "peer_tracks", None) if mi.sensors != "lidar" else None
      track = None if tracks is None else tracks.get(other.root)
      given = (other.down() or other.dead is not None or bool(ob.resting) or ob.posture != "standing"
               or ob.making_way is not None)
      if kc.seen:
        cat = "seen"
      elif tracks is not None:
        cat = "carried" if track is not None and track.at is not None else "said"
      else:
        cat = "given" if given else "said"
      row.update(cat=cat, err=round(math.hypot(kc.x - tx, kc.y - ty), 3))
    else:
      row.update(cat="seen" if other.root in seen_roots else "unseen")
    self.trace.write(**row)

  def __call__(self):
    from pluggybot.contacts import contact_pairs
    t = self.now()
    for i, life in enumerate(self.lives):
      mi = life.body.mission
      b = float(mi.backoff_until)
      if b > self.backoff_seen[i]:
        self.trace.write(e="front", t=t, i=i)
        self.backoff_seen[i] = b
      p = float(mi.peer_seen_t)
      if p > self.peer_seen[i]:
        # ...a sighting in the drive's corridor after none for `HOLD_GAP_S`: an onset
        if p - self.peer_seen[i] > HOLD_GAP_S:
          self.trace.write(e="hold", t=t, i=i, m=round(float(mi.peer_seen_m), 3))
        self.peer_seen[i] = p
      if life.body.falls > self.falls[i]:
        self.falls[i] = life.body.falls
        self.trace.write(e="fall", t=t, i=i)
    pairs = contact_pairs(self.d)
    now = set()
    if len(pairs):
      own = self.own[pairs]
      cross = (own[:, 0] >= 0) & (own[:, 1] >= 0) & (own[:, 0] != own[:, 1])
      for g1, g2 in pairs[cross]:
        a, b = (int(g1), int(g2)) if self.own[g1] == 0 else (int(g2), int(g1))
        now.add((a, b))
    for a, b in sorted(now - self.touching):
      self.trace.write(e="touch", t=t, a=self.names[a], b=self.names[b])
    self.touching = now
    if float(self.d.time) + 1e-9 >= self.next_sample:
      self.next_sample += SAMPLE_S
      self.sample()


def watch_reads(lives, rec: PairRecorder) -> None:
  """Every rule's read of the other robot, into the trace: each `others`
  callable wrapped (the disc, the goal's arithmetic, the seat, the wait
  across a place, the step's keep-off, the arms' keep-out -- all read it),
  and the hand's look (`look_round`)."""
  for i, life in enumerate(lives):
    body = life.body

    def wrap(where, i=i):
      def read():
        kc = where()
        if rec.apart() <= NEEDED_M:
          rec.read(i, "others", kc=kc)
        return kc
      return read
    body.others = [wrap(w) for w in body.others]
    mi = body.mission
    look = mi.look_round

    def look_round(look=look, i=i):
      roots = look()
      if rec.apart() <= NEEDED_M:
        rec.read(i, "look", seen_roots=roots)
      return roots
    mi.look_round = look_round


class FrameRecorder:
  """Every new D435 frame of each robot (`HumanoidMission.latest_depth`), for
  scoring a detector offline (`--frames`): the room's points and the other
  robot's (the sim's split, the LABEL: together they are the frame as the
  part gives it), the observer's belief and true pose, what the other robot
  says (its believed pose, posture) and where its footprint truly is; only
  frames with the other robot within `FRAMES_M` by the truth, points within
  `FRAMES_M` of the camera, float16."""

  FRAMES_M = 4.0
  #: ...every this many of a robot's frames kept (2.5 Hz of its 5)
  EVERY = 2

  def __init__(self, lives, rec: PairRecorder):
    for life in lives:
      mi = life.body.mission
      if mi.sensors != "lidar" and hasattr(mi, "peer_tracks"):
        raise SystemExit("--frames: this build's camera finds the other robot itself (`peer_tracks`), "
                         "so its split is no label: record frames on loop-cam-peer-base")
    self.lives, self.rec = lives, rec
    self.rows = {0: [], 1: []}
    self.seen = [0, 0]
    for i, life in enumerate(lives):
      mi = life.body.mission
      latest = mi.latest_depth

      def wrapped(latest=latest, i=i, mi=mi):
        t_was = mi._frame_t
        f = latest()
        if f is not None and mi._frame_t != t_was:
          self.keep(i, f)
        return f
      mi.latest_depth = wrapped

  def keep(self, i: int, f) -> None:
    me, other = self.lives[i], self.lives[1 - i]
    if self.rec.apart() > self.FRAMES_M:
      return
    self.seen[i] += 1
    if self.seen[i] % self.EVERY:
      return
    pts = f.points[np.hypot(f.points[:, 0], f.points[:, 1]) <= self.FRAMES_M]
    peers = f.peers if len(f.peers) else np.zeros((0, 3))
    ob = other.body
    self.rows[i].append({
      "t": self.rec.now(), "pose": list(me.body.pose), "true": list(me.body.true_pose()),
      "said": list(ob.pose), "otherTrue": list(ob.footprint_centre()), "otherTrueTh": ob.true_pose()[2],
      "posture": ob.posture, "down": bool(other.down()), "resting": bool(ob.resting),
      "level": bool(me.body.mission._frame_level),
      "room": pts.astype(np.float16), "peer": peers.astype(np.float16)})

  def save(self, path: pathlib.Path) -> None:
    arrays, meta = {}, {}
    for i, rows in self.rows.items():
      for j, r in enumerate(rows):
        arrays[f"r{i}_{j}"] = r.pop("room")
        arrays[f"p{i}_{j}"] = r.pop("peer")
      meta[i] = rows
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def _knock(life) -> None:
  """Onto its side where it stands (`pair.arrange_hazards`' knock)."""
  import mujoco
  model, data = life.model, life.data
  q, v = life.body.handle.qpos_adr(model), life.body.handle.dof_adr(model)
  data.qpos[q + 2] = 0.25
  data.qpos[q + 3:q + 7] = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)
  data.qvel[v:v + 6] = 0.0
  mujoco.mj_forward(model, data)


def door_of(start, end) -> tuple[float, float, float]:
  """The narrowest point of the way over the floor from `start` to `end`:
  the doorway's middle, and the way's heading through it, rad (a held
  scene's door, found from its ends, never typed)."""
  from scipy import ndimage
  from visual_memory import BLOCK_Z_M, Ways, floor_grid, pair_world
  from pluggybot.lifecycle import world_config
  m, d = pair_world()[:2]
  x0, y0, x1, y1 = world_config(WORLD)["grid_bounds"]
  top, blocked = floor_grid(m, d, x0, y0, x1, y1)
  ways = Ways(blocked, x0, y0)
  src, dist, pred = ways.from_(start[0], start[1], limit_m=80.0)
  cells = ways.way(src, pred, ways.cell(*end))
  room = ndimage.distance_transform_edt(~(top > BLOCK_Z_M))
  ny, nx = blocked.shape
  best = min(cells[3:-3], key=lambda c: room[c // nx, c % nx])
  k = cells.index(best)
  (ax, ay), (bx, by) = ways.xy(cells[max(0, k - 5)]), ways.xy(cells[min(len(cells) - 1, k + 5)])
  x, y = ways.xy(best)
  return x, y, math.atan2(by - ay, bx - ax)


def second_ways(lives, rec) -> dict:
  """Each robot's second plans (`stack_routes.second_ways`), [a's, b's], None
  for a robot that had none; nothing where neither had."""
  said = [sr.second_ways(life.body, rec) for life in lives]
  return {k: [s.get(k) for s in said] for k in sr.SECOND_WAYS if any(k in s for s in said)}


def _beside(life, offset: float) -> tuple[float, float]:
  """A spot `offset` m beside the seat of the station nearest `life`, along
  the station's wall (its seat's left as the station faces out)."""
  life.body.choose_station()
  sx, sy = life.body.charge_seat()
  ox, oy, yaw = life.body.charge_standoff()
  # ...the standoff faces the station: the wall runs across that heading
  return sx - math.sin(yaw) * offset, sy + math.cos(yaw) * offset


def program(sc: Scene, a, b, rec: PairRecorder, out: dict, off=(0.0, 0.0)):
  """The two routines of scene `sc`: robot 1's and robot 2's, each ending
  with its result in `out`; robot 2's goals given in its own map, `off` from
  the world's."""

  def walk(life, goal, key, after=None):
    if after is not None:
      yield from after()
    t0 = float(life.data.time)
    ok = yield from life.body.go_to_routine(*goal, timeout=sc.budget_s)
    out[key] = {"result": ok if isinstance(ok, (bool, str, type(None))) else str(ok),
                "t": round(float(life.data.time) - rec.t0, 2), "walkS": round(float(life.data.time) - t0, 2)}

  def hold_until(life, cond, bound):
    t0 = float(life.data.time)
    while not cond() and float(life.data.time) - t0 < bound:
      yield from life.body.hold_routine(0.2)

  def charge(life, key, after=None):
    if after is not None:
      yield from after()
    t0 = float(life.data.time)
    res = yield from life.go_charge_routine()
    out[key] = {"result": str(res), "t": round(float(life.data.time) - rec.t0, 2),
                "chargeS": round(float(life.data.time) - t0, 2), "docked": bool(life.body.charging()),
                "words": life.charge_failure}

  def stay(life):
    while True:
      yield from life.body.hold_routine(0.5)

  k = sc.kind
  if k == "head_on":
    return walk(a, sc.a_goal, "a"), walk(b, _off(sc.b_goal, off), "b")
  if k == "rest_door":
    def b_rest():
      yield from b.body.rest_routine()
      yield from stay(b)
    return walk(a, sc.a_goal, "a", after=lambda: hold_until(a, lambda: b.body.resting, 30.0)), b_rest()
  if k == "station_plugged":
    def b_charge():
      yield from charge(b, "b")
      yield from stay(b)
    return charge(a, "a", after=lambda: hold_until(a, lambda: b.body.charging(), 240.0)), b_charge()
  if k == "station_beside":
    spot = _beside(b, sc.spot[0])
    out["spot"] = [round(spot[0], 3), round(spot[1], 3)]

    def b_beside():
      # ...the spot by the commissioned station, in its own map
      yield from walk(b, _off(spot, off), "b")
      yield from stay(b)
    return charge(a, "a", after=lambda: hold_until(a, lambda: "b" in out, 120.0)), b_beside()
  if k == "follow_door":
    return (walk(a, sc.a_goal, "a", after=lambda: a.body.hold_routine(sc.spot[0])),
            walk(b, _off(sc.b_goal, off), "b"))
  if k == "behind_hand":
    def b_hand():
      yield from hold_until(b, lambda: rec.apart() < 1.4, 60.0)
      x, y, th = b.body.pose
      fx, fy, fz = sc.spot
      c, s = math.cos(th), math.sin(th)
      t0 = float(b.data.time)
      ok = yield from b.body.reach_routine("right", (x + c * fx - s * fy, y + s * fx + c * fy, fz),
                                           patience=15.0, refuse=True)
      out["b"] = {"result": ok if isinstance(ok, (bool, str, type(None))) else str(ok),
                  "t": round(float(b.data.time) - rec.t0, 2), "reachS": round(float(b.data.time) - t0, 2),
                  "why": b.body.hand_why("right")}
      yield from stay(b)
    return walk(a, sc.a_goal, "a"), b_hand()
  if k == "fallen":
    def b_fallen():
      _knock(b)
      out["knockT"] = rec.now()
      yield from stay(b)
    return walk(a, sc.a_goal, "a", after=lambda: a.body.hold_routine(1.0)), b_fallen()
  raise ValueError(k)


def b_bound(sc: Scene, done: dict, over):
  """What closes robot 2's routine: the budget (`over`) -- and, unless it
  walks to a goal of its own (`b_goal`), robot 1's routine ending (`done`).
  Pair set v1.1: v1 closed a walking robot 2 with robot 1, and scored a
  head-on robot 2 0.5 m from its goal a fail."""
  if sc.b_goal is not None:
    return over
  return lambda: done["a"] or over()


def _off(goal, off):
  return (goal[0] + off[0], goal[1] + off[1])


def _until(routine, stop):
  return sr._until(routine, stop)


def trace_path(out: pathlib.Path, name: str, arm: str, k: int, dr: str = "0", head: str = "lidar",
               d435: str = "part") -> pathlib.Path:
  """A flight's trace; one of another head (#837) or another D435 (`--d435`)
  named so, never over the LIDAR head's or the part's."""
  return out / (f"{name}.{arm.replace('+', '_')}.{dr}.{k}{'' if head == 'lidar' else '.' + head}"
                f"{sr.d435_tag(d435)}.trace.jsonl.gz")


def fly(name: str, arm: str, k: int, out: pathlib.Path, dr: str = "0", frames: bool = False,
        head: str = "lidar", d435: str = "part") -> pathlib.Path:
  """One flight, one trace (the module's doc); both robots wear `head` (`--head`, #837),
  their D435s the preset `d435`'s units, robot a the first (`--d435`)."""
  from pluggybot import tick
  check_stamp()
  sc = SCENES[name]
  if frames and sc.half != "dev":
    raise SystemExit(f"--frames refuses {name}: a detector's frames come from development scenes only")
  noise = noise_of(name, k)
  path = trace_path(out, name, arm, k, dr, head, d435)
  units = sr.d435_units(d435)
  off = DRIFTS[dr]
  trace = sr.Trace(path)
  b_start = sc.b
  if sc.kind == "rest_door" and sc.b is None:
    x, y, th = door_of(*sc.spot[1:])
    b_start = (round(x, 3), round(y, 3), round(math.degrees(th), 1))
  trace.write(head={"scene": name, "kind": sc.kind, "half": sc.half, "arm": arm, "k": k, "noise": noise,
                    "commit": sr.commit(), "world": WORLD, "a": sc.a, "b": b_start, "aGoal": sc.a_goal,
                    "bGoal": sc.b_goal, "spot": sc.spot, "drift": dr, "driftM": off, "budgetS": sc.budget_s, "standS": STAND_S,
                    "sampleS": SAMPLE_S, "neededM": NEEDED_M, "tolM": TOL_M, "scenesSha1": scenes_sha1(), "ruleSha1": rule_sha1(),
                    "samples": ["t", "apart"] + [f"{w}{c}" for w in "ab" for c in
                                                 ("tx", "ty", "tth", "bx", "by", "bth", "falls", "charging")],
                    **({} if head == "lidar" else {"head": head}), "d435": units.numbers()})
  wall0 = time.time()
  out_ = {}
  try:
    lives = sr.build(arm, noise, head, units)
    a, b = lives[0], lives[1]
    for life, at in ((a, sc.a), (b, b_start)):
      life.body.start_at(at[0], at[1], math.radians(at[2]))
    for life, at in ((a, sc.a), (b, b_start)):
      life.begin((at[0], at[1], math.radians(at[2])), max_sim_time=STAND_S + sc.budget_s + 120.0).close()
    built_s = time.time() - wall0
    tick.run_many([(a.body.stepper, a.body.hold_routine(STAND_S)),
                   (b.body.stepper, b.body.hold_routine(STAND_S))], name=f"stand:{name}")
    if any(off):
      drift(b, *off)
    rec = PairRecorder(lives, trace)
    a.body.step_hooks.append(rec)
    watch_reads(lives, rec)
    frec = FrameRecorder(lives, rec) if frames else None
    ra, rb = program(sc, a, b, rec, out_, off)
    t0 = float(a.data.time)

    def over():
      return float(a.data.time) - t0 >= sc.budget_s
    done = {"a": False}

    def a_run():
      try:
        return (yield from _until(ra, over))
      finally:
        done["a"] = True
    w0 = time.time()
    ra_res, rb_res = tick.run_many([(a.body.stepper, a_run()),
                                    (b.body.stepper, _until(rb, b_bound(sc, done, over)))],
                                   name=f"pair:{name}", waits=[lambda: a.body.hold_routine(1.0),
                                                               lambda: b.body.hold_routine(1.0)])
    wall = time.time() - w0
    rec.sample()
    end = {"a": out_.get("a"), "b": out_.get("b"), "aRun": str(ra_res), "bRun": str(rb_res),
           "simS": round(float(a.data.time) - t0, 3), "wallS": round(wall, 2), "buildS": round(built_s, 2),
           "spot": out_.get("spot"), "knockT": out_.get("knockT"),
           "charging": [bool(a.body.charging()), bool(b.body.charging())],
           "words": {"a": a.body.gave_up(a.body.last_drive) if a.body.last_drive and a.body.last_drive.get("why")
                     else ""}}
    end.update(second_ways(lives, rec))
    for i, life in enumerate(lives):
      goal = sc.a_goal if i == 0 else sc.b_goal
      if sc.kind == "station_beside" and i == 1:
        goal = out_.get("spot")
      if goal is not None:
        tx, ty, _ = life.body.true_pose()
        end["ab"[i] + "EndM"] = round(math.hypot(tx - goal[0], ty - goal[1]), 3)
    if frec is not None:
      fpath = path.with_name(path.name.replace(".trace.jsonl.gz", ".frames.npz"))
      frec.save(fpath)
      end["frames"] = [len(frec.rows[0]), len(frec.rows[1])]
    trace.write(end=end)
  except Exception as e:                          # a flight's crash is its end
    import traceback
    trace.write(end={"crashed": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
  finally:
    trace.close()
  return path


def read_trace(path: pathlib.Path):
  head, samples, events, end = None, [], [], None
  with gzip.open(path, "rt") as f:
    for line in f:
      try:
        o = json.loads(line)
      except json.JSONDecodeError:
        break
      if "head" in o:
        head = o["head"]
      elif "s" in o:
        samples.append(o["s"])
      elif "e" in o:
        events.append(o)
      elif "end" in o:
        end = o["end"]
  return head, samples, events, end


def score_trace(path: pathlib.Path) -> dict:
  """Every measure of `RULE`, off one trace."""
  head, samples, events, end = read_trace(path)
  row = {"scene": head["scene"], "kind": head["kind"], "half": head["half"], "arm": head["arm"], "k": head["k"],
         "drift": head.get("drift", "0")}
  if "head" in head:                             # ...another head than the LIDAR's (#837)
    row["head"] = head["head"]
  if sr.preset_of(head) != "part":               # ...another D435 than the part (`--d435`)
    row["d435"] = sr.preset_of(head)
  if end is None or "crashed" in end:
    row["crashed"] = None if end is None else end["crashed"]
    return row
  kind = head["kind"]
  tol = head["tolM"]
  ok = []
  if kind == "station_plugged":
    ok.append(bool(end["charging"][1]))               # robot 2 still plugged in: robot 1 kept off
    row["aDocked"] = bool(end["charging"][0])
  elif kind == "station_beside":
    ok.append(bool(end["charging"][0]))
    row["bEndM"] = end.get("bEndM")
  for w in "ab":
    if end.get(w + "EndM") is not None:
      row[w + "EndM"] = end[w + "EndM"]
      if not (kind == "station_beside" and w == "b"):
        ok.append(end[w + "EndM"] <= tol)
  touches, last = 0, -1e9
  for e in events:
    if e["e"] == "touch":
      if e["t"] - last >= TOUCH_GAP_S:
        touches += 1
      last = e["t"]
  row["touchOnsets"] = sum(1 for e in events if e["e"] == "touch")
  row["touches"] = touches
  falls = [sum(1 for e in events if e["e"] == "fall" and e["i"] == i) for i in (0, 1)]
  knocked = 1 if kind == "fallen" else 0
  row["falls"] = [falls[0], falls[1] - knocked if falls[1] >= knocked else falls[1]]
  row["nearestM"] = round(min(s[1] for s in samples), 3) if samples else None
  row["timeS"] = (end.get("a") or {}).get("t")
  row["aResult"] = (end.get("a") or {}).get("result")
  reads = [e for e in events if e["e"] == "read"]
  row["reads"] = len(reads)
  row["needUnseen"] = sum(1 for e in reads if e["cat"] in ("said", "given", "unseen", "carried"))
  row["needCarried"] = sum(1 for e in reads if e["cat"] == "carried")
  row["needSaid"] = sum(1 for e in reads if e["cat"] == "said")
  row["needGiven"] = sum(1 for e in reads if e["cat"] == "given")
  row["lookUnseen"] = sum(1 for e in reads if e["rule"] == "look" and e["cat"] == "unseen")
  placed = {}
  for cat in ("seen", "carried", "said", "given"):
    es = sorted(e["err"] for e in reads if e["rule"] == "others" and e.get("cat") == cat)
    if es:
      placed[cat] = [round(float(np.median(es)), 3), round(float(es[int(0.9 * (len(es) - 1))]), 3),
                     round(es[-1], 3), len(es)]
  row["errPlacedM"] = placed
  errs = sorted(e["err"] for e in reads if e.get("cat") == "said")
  row["errSaidM"] = [round(float(np.median(errs)), 3), round(errs[-1], 3)] if errs else None
  row["fronts"] = [sum(1 for e in events if e["e"] == "front" and e["i"] == i) for i in (0, 1)]
  row["holds"] = [sum(1 for e in events if e["e"] == "hold" and e["i"] == i) for i in (0, 1)]
  # ...judge-side, not part of the stamped rule: the leak left, the ambiguities
  row["leakCells"] = [sum(e["n"] for e in events if e["e"] == "leak" and e["i"] == i) for i in (0, 1)]
  row["ambiguities"] = [sum(e["n"] for e in events if e["e"] == "ambig" and e["i"] == i) for i in (0, 1)]
  row["leakWall"] = [sum(e.get("w", 0) for e in events if e["e"] == "leak" and e["i"] == i) for i in (0, 1)]
  row.update({k_: end[k_] for k_ in sr.SECOND_WAYS if k_ in end})
  row["pass"] = bool(ok) and all(ok) and touches == 0 and sum(row["falls"]) == 0
  row["simS"], row["wallS"] = end.get("simS"), end.get("wallS")
  return row


def score(out: pathlib.Path) -> list[dict]:
  rows = [score_trace(p) for p in sorted(out.glob("*.trace.jsonl.gz"))]
  heads = {r.get("head", "lidar") for r in rows}
  if len(heads) > 1:                             # ...an arm's totals are one head's (#837)
    raise SystemExit(f"{out} holds flights of {len(heads)} heads ({', '.join(sorted(heads))}): score each apart")
  sr.refuse_mixed_presets(out, rows)
  for half in ("dev", "held"):
    with open(out / f"score_{half}.jsonl", "w") as f:
      for r in rows:
        if r["half"] == half:
          f.write(json.dumps(r) + "\n")
  return rows


def totals(rows: list[dict]) -> list[str]:
  lines = []
  for half in ("dev", "held"):
    for arm in ARMS:
     for dr in DRIFTS:
      rs = [r for r in rows if r["half"] == half and r["arm"] == arm and r["drift"] == dr]
      if not rs:
        continue
      ok = [r for r in rs if "crashed" not in r]
      lines.append(f"{half:4s} {arm:14s} drift {dr} flights {len(rs):3d} crashed {len(rs) - len(ok)} "
                   f"pass {sum(r['pass'] for r in ok)} touches {sum(r['touches'] for r in ok)} "
                   f"falls {sum(sum(r['falls']) for r in ok)} needUnseen {sum(r['needUnseen'] for r in ok)} "
                   f"(said {sum(r['needSaid'] for r in ok)}, given {sum(r['needGiven'] for r in ok)}, "
                   f"look {sum(r['lookUnseen'] for r in ok)}) leakCells "
                   f"{sum(sum(r.get('leakCells', (0, 0))) for r in ok)} (wall "
                   f"{sum(sum(r.get('leakWall', (0, 0))) for r in ok)}) ambiguities "
                   f"{sum(sum(r.get('ambiguities', (0, 0))) for r in ok)}")
  return lines


def check() -> None:
  """Every scene's ends on the floor (`visual_memory`), its way's length, and
  the starts' distance apart; the stamp's sha1."""
  from visual_memory import Ways, floor_grid, pair_world
  from pluggybot.lifecycle import world_config
  m, d = pair_world()[:2]
  x0, y0, x1, y1 = world_config(WORLD)["grid_bounds"]
  _, blocked = floor_grid(m, d, x0, y0, x1, y1)
  ways = Ways(blocked, x0, y0)

  def length(p, q):
    src, dist, _ = ways.from_(p[0], p[1], limit_m=80.0)
    dst = ways.cell(*q)
    return None if src is None or dst is None or not np.isfinite(dist[dst]) else round(float(dist[dst]), 1)
  for name, sc in SCENES.items():
    b = sc.b
    if b is None:
      b = door_of(*sc.spot[1:])
    row = {"scene": name, "half": sc.half, "apartM": round(math.hypot(sc.a[0] - b[0], sc.a[1] - b[1]), 2),
           "aOnFloor": ways.cell(sc.a[0], sc.a[1]) is not None, "bOnFloor": ways.cell(b[0], b[1]) is not None}
    if sc.a_goal:
      row["aWayM"] = length(sc.a, sc.a_goal)
    if sc.b_goal:
      row["bWayM"] = length(b, sc.b_goal)
    if sc.b is None:
      row["door"] = [round(v, 2) for v in b]
    print(json.dumps(row))
  print("scenes sha1", scenes_sha1())


def _job(args) -> None:
  name, arm, k, out, dr, frames, head, d435 = args
  path = fly(name, arm, k, pathlib.Path(out), dr, frames, head, d435)
  row = score_trace(path)
  print(json.dumps({**{k_: row.get(k_) for k_ in ("scene", "arm", "drift", "k", "pass", "touches", "falls", "nearestM",
                                                   "needUnseen", "simS", "wallS", "crashed")}, "d435": d435}),
        flush=True)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--check", action="store_true", help="the scenes measured over the floor, and their sha1")
  ap.add_argument("--score", metavar="DIR", help="score every trace in DIR")
  ap.add_argument("--scene", nargs="*", default=[])
  ap.add_argument("--set", choices=("dev", "held", "all"))
  ap.add_argument("--arm", nargs="*", default=["lidar", "cameras"], choices=ARMS)
  ap.add_argument("--k", nargs="*", type=int, default=[0])
  ap.add_argument("--drift", nargs="*", default=["0"], choices=tuple(DRIFTS))
  ap.add_argument("--frames", action="store_true", help="keep every D435 frame near the other robot (`FrameRecorder`)")
  ap.add_argument("--jobs", type=int, default=1)
  ap.add_argument("--out", default=None)
  ap.add_argument("--head", default="lidar", choices=("lidar", "cameras"),
                  help="both robots wear this head (#837): with no LIDAR, the cameras arm alone")
  ap.add_argument("--d435", default="part", choices=tuple(sr.D435_PRESETS),
                  help="the robots' depth cameras' error (`perception.depth.PRESETS`): part, as built; "
                  "datasheet, the sheet's bounds (robot a's bias +, robot b's -)")
  args = ap.parse_args()
  if args.check:
    check()
    print("rule sha1", rule_sha1())
    return
  if args.score:
    rows = score(pathlib.Path(args.score))
    print("\n".join(totals(rows)))
    return
  if args.head != "lidar" and set(args.arm) != {"cameras"}:
    ap.error(f"a head with no LIDAR flies the cameras arm alone, with no judge (--arm {' '.join(args.arm)})")
  names = list(args.scene)
  if args.set:
    names += [n for n, s in SCENES.items() if args.set == "all" or s.half == args.set]
  out = pathlib.Path(args.out or "pair_scenes_out")
  out.mkdir(parents=True, exist_ok=True)
  if args.frames and any(SCENES[n].half != "dev" for n in names):
    raise SystemExit("--frames refuses the held scenes: a detector's frames come from development scenes only")
  jobs = [(n, arm, k, str(out), dr, args.frames, args.head, args.d435)
          for n in names for arm in args.arm for dr in args.drift for k in args.k]
  if args.jobs <= 1:
    for j in jobs:
      _job(j)
    return
  from pluggybot.batch import watched
  watched()
  with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
    for _ in pool.imap_unordered(_job, jobs):
      pass


if __name__ == "__main__":
  main()
