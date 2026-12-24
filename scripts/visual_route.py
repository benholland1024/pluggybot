"""#817's closed-loop probe, a reduced stage 2: GNM and ViNT steer the
humanoid along remembered routes through doorways, against today's
Navigator, measured and never served (docs/SimNotes.md, "Remembered routes
in a closed loop"; the plan and its bars are on #817, posted before any
flight).

A route (`ROUTES`) is remembered once: its map laid from LIDAR scans along
its shortest way at true poses, today's Navigator's walk on that map from
its start, and a view kept every `KEEP_M` moved or `KEEP_DEG` turned, drawn
by the site's eye page through both lenses (`LENSES`). Its fairness is
judged and its starts drawn before any trial. Then each arm (`ARMS`) flies
each start, one flight to a process. The eye page (one picture at a time)
and the models (one decision at a time) are served from outside the repo,
as stage 1's runners were: `--eye` and `--models` are their addresses.

The steps, in order (DIR is --out; R a route, or `all`):
  --routes          every candidate's shortest way: its length, its turns,
                    its doorways (DIR/routes.json)
  --memory R...     each route's map, and the Navigator's walk on it
                    (DIR/R/walk.npz, DIR/R/memory.json)
  --draw R...       its views through both lenses, their cues, and the
                    eye's depth against MuJoCo's (DIR/R/eye/, cues.json)
  --fair R...       its views' fairness and its starts, and a contact sheet
                    (DIR/R/fair.json, DIR/R/sheet.png)
  --choose          the routes flown: the first `FLOWN` fair ones
                    (DIR/flown.json)
  --fly R ARM K     one trial (DIR/R/trials/ARM_K.npz)
  --batch           every trial not yet flown, a process each (`--jobs`,
                    `--arms`); run it under a memory cap
  --score           the arms against the bars (DIR/score.json, score.md,
                    DIR/R/paths.png)
  --view R ARM K    a trial in MuJoCo's viewer as recorded (`--strip`: a
                    filmstrip, DIR/R/trials/ARM_K.png)

A run folder may hold DIR/settings.json, read by --fair and --batch: the
fairness rule (`RULES`), the lenses every route and its starts must be fair
through, and lenses a model arm also flies through on the routes fair
through them (`route_lenses`), the plan's (`PLAN_SETTINGS`) when it is
absent.
"""
import argparse
import base64
import io
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from fractions import Fraction

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from visual_memory import CELL_M, DOORWAY_M, THING_FRAC, WIDE_FOVY, Ways, shared, thing_of  # noqa: E402
from visual_memory import things_in, wrap_deg  # noqa: E402

#: The candidate routes, in the order they are tried (the plan's table): a
#: start (x, y, and the heading of its shortest way's first leg, deg) and an
#: end (x, y), each on free floor, every end `END_PAST_M` or more past its
#: last doorway in a straight line, each turning `TURN_DEG` or more at one
#: of its doorways (`--routes` measures all of it). The first `FLOWN` that
#: pass the fairness check are flown, or every one that passes if fewer, at
#: least `MIN_ROUTES`.
ROUTES = {
  "store_from_garden": ((17.2, 1.0, 48.6), (25.2, -2.6)),
  "workshop_from_living": ((0.8, -0.5, 175.8), (-7.0, -0.9)),
  "lab_from_store": ((25.0, -2.0, -164.8), (24.8, 2.2)),
  "bedroom_from_living": ((2.0, 1.0, 113.6), (-0.8, 3.0)),
  "lab_from_lobby": ((20.5, -2.0, 75.4), (24.8, 2.4)),
  "garden_from_living": ((2.0, 1.8, -13.0), (5.9, 3.3)),
  "study_from_lobby": ((20.5, 2.0, -104.6), (17.3, -0.9)),
  "kitchen_from_hall": ((-3.4, -1.6, 104.0), (-7.4, 3.0)),
  "hall_from_bedroom": ((3.0, 4.0, -136.5), (-3.6, 2.2)),
  "east_room_from_living": ((2.0, -0.4, -78.4), (4.3, -3.2)),
  "west_room_from_living": ((-1.3, 0.4, -69.7), (-1.5, -4.0)),
}
FLOWN, MIN_ROUTES = 6, 3
#: Routes for trying the steps out (two living-room points that pair into no
#: candidate), never chosen or flown as the plan's: `choose` reads `ROUTES`.
DEBUG_ROUTES = {"debug_living": ((2.0, -0.4, 166.4), (-1.3, 0.4))}
ALL_ROUTES = ROUTES | DEBUG_ROUTES
#: A route's turn at a doorway: its shortest way's heading `TURN_M` after
#: the doorway against `TURN_M` before, deg; and how far past its last
#: doorway it must end, m.
TURN_DEG, TURN_M, END_PAST_M = 45.0, 2.0, 2.0
#: The route's map: a LIDAR scan every `MAP_EVERY_M` along its shortest way,
#: at the true pose; the floor's grid reaches `MAP_MARGIN_M` past its ends.
MAP_EVERY_M, MAP_MARGIN_M = 0.5, 3.0
#: The memory walk's patience, s (the Navigator's default is 90).
WALK_TIMEOUT_S = 120.0
#: A view is kept at the walk's start, then each time the robot has moved
#: `KEEP_M` from where the last was kept (a straight line) or turned
#: `KEEP_DEG` since, and at the walk's end. ⚠ NOT BY PATH WALKED: a turn on
#: the spot sways the pelvis, and stage 1's views bunched there.
KEEP_M, KEEP_DEG = 0.5, 30.0
#: The lenses: the navigation camera's own and the Raspberry Pi Camera 3
#: Wide on the same mount (stage 1's `WIDE_FOVY`), pictures `look`'s size.
LENSES = ("nav", "wide")
CAMERA = "nav_eye"
#: The arms (the plan's table). A model's: its model, its lens, and the
#: point of its path it steers by (navigate.py's `--waypoint`, 2 by
#: default: the third of five; 4 the last).
ARMS = {"navigator": None, "replay": None,
        "gnm_wide": ("gnm", "wide", 2), "vint_wide": ("vint", "wide", 2),
        "gnm_nav": ("gnm", "nav", 2), "gnm_wide_end": ("gnm", "wide", 4)}
MODEL_ARMS = tuple(a for a, v in ARMS.items() if v is not None)
#: A decision every `DECIDE_S` of sim time, the model reading its frames
#: before the newest a decision apart: as its training footage was sampled
#: and stage 1 fed it (navigate.py takes every camera frame, 9 a second on
#: the makers' robot). Its context is the models' server's (5 frames).
DECIDE_S = 0.25
#: navigate.py's search, views each side of the one the robot is placed at,
#: and its threshold, in the model's steps (a quarter second of footage).
RADIUS, CLOSE_THRESHOLD = 4, 3
#: The models' top speed and turn rate: the Navigator's cruise, and the
#: makers' robot's sharpest turn (0.2 m/s over 0.4 rad/s, 0.5 m).
MAX_V, MAX_W = 0.4, 0.8
PD_EPS = 1e-8
#: Each route's starts: `STARTS` fair ones, within `START_M` of its first
#: view and turned up to `START_DEG`, drawn `MAX_DRAWS` times at most; a
#: start's first picture shares a cue with one of the first `START_VIEWS`.
STARTS, START_M, START_DEG, MAX_DRAWS, START_VIEWS = 5, 0.3, 10.0, 50, 3
#: A trial's limit: `LIMIT_X` times the memory walk's time, plus `LIMIT_S`.
LIMIT_X, LIMIT_S = 2.0, 10.0
#: Each flight's noise is drawn by its route and start, never its arm.
NOISE = "817probe"
#: Arrival: within `ARRIVE_M` of the end, every doorway passed in order. A
#: view is fair by the view `FAIR_AHEAD_M` on (a straight line) within
#: `FAIR_DEG` of ahead, no doorway's middle within `DOORWAY_M` of the walk
#: between, or by a cue they share.
ARRIVE_M, FAIR_AHEAD_M, FAIR_DEG = 1.0, 1.0, 30.0
#: A run's fairness (DIR/settings.json, the plan's when absent): its rule,
#: "plan", or "next" -- a view the plan's check fails passes by a cue it
#: shares with the very next view, the one the loop steers toward -- the
#: lenses every route and its starts are judged fair through, and `also`,
#: lenses a model arm flies through only on the routes whose views and
#: starts are fair through them too (`route_lenses`).
RULES = ("plan", "next")
PLAN_SETTINGS = {"rule": "plan", "lenses": list(LENSES), "also": []}
#: Progress: the furthest point of the walk the track came within this, m.
PROGRESS_M = 0.5
#: A crossing counts inside an opening this far past its ends, m (sampled).
EDGE_M = 0.05
#: The track and the robot's joints are kept every this, s.
TRACK_S, POSE_S = 0.02, 0.04
#: The eye against MuJoCo: over the middle `CHECK_MIDDLE` of each picture's
#: width and height, nearer than `CHECK_FAR_M` in both, a pixel agrees
#: within `CHECK_M`; a view under `CHECK_SHARE` is looked at.
CHECK_MIDDLE, CHECK_M, CHECK_SHARE, CHECK_FAR_M = 0.6, 0.05, 0.9, 10.0
#: The bars (the plan's, posted before any flight). Practical: `BAR_ARRIVE`
#: of 30 trials (`BAR_SHARE_FEWER` of them, rounded up, if fewer routes
#: fly), `BAR_PER_ROUTE` of each route's 5, falls in at most `FALLS_MORE`
#: more trials than the Navigator, and the replay beaten by a one-sided
#: exact sign test at `BAR_ALPHA` counted BY ROUTE (a route's five starts
#: are near-repeats: counted as five, stage 1's tests of chance were
#: overstated, #817's correction). Strict: `STRICT_SHARE` of the
#: Navigator's arrivals, rounded up; the median time ratio at most
#: `STRICT_TIME`; no more falls or touches than the Navigator.
BAR_ARRIVE, BAR_SHARE_FEWER, BAR_PER_ROUTE, FALLS_MORE, BAR_ALPHA = 24, Fraction(80, 100), 3, 1, 0.05
STRICT_SHARE, STRICT_TIME = Fraction(95, 100), 1.25
#: What a sole stands on: touching it is no contact (`depth_path`'s hints).
FLOOR_HINTS = ("floor", "ground", "sidewalk", "street", "floor_plate")
#: The trials' pictures, kept at the models' own size.
THUMB = (85, 64)


# ---- the makers' loop (navigate.py and pd_controller.py) -----------------

def window(placed: int, goal: int, radius: int = RADIUS) -> tuple[int, int]:
  """The remembered views searched, first and last both in (navigate.py:
  cut off at the first view and at the goal)."""
  return max(placed - radius, 0), min(placed + radius + 1, goal)


def localize(dists, lo: int, goal: int, threshold: float = CLOSE_THRESHOLD) -> tuple[int, int]:
  """navigate.py's choice over the window's predicted distances: (the view
  steered toward, as an index into the window; the view the robot is placed
  at). The nearest view more than `threshold` away is steered for and
  placed at; one nearer, the view after it."""
  i = int(np.argmin(dists))
  if dists[i] > threshold:
    return i, lo + i
  return min(i + 1, len(dists) - 1), min(lo + i + 1, goal)


def scaled(point, max_v: float = MAX_V, rate: float = 1.0 / DECIDE_S) -> np.ndarray:
  """A path's point in metres (navigate.py's `normalize`: x and y times the
  top speed over the decision rate)."""
  out = np.array(point, dtype=float)
  out[:2] *= max_v / rate
  return out


def clip_angle(theta: float) -> float:
  """pd_controller.py's."""
  theta %= 2 * np.pi
  if -np.pi < theta < np.pi:
    return theta
  return theta - 2 * np.pi


def pd(point, max_v: float = MAX_V, max_w: float = MAX_W, dt: float = DECIDE_S) -> tuple[float, float]:
  """pd_controller.py's law: the speed the point's distance ahead over `dt`,
  the turn its arctangent over `dt` (never atan2: a point behind turns the
  robot the wrong way, as on the makers' robot), each clipped."""
  dx, dy = float(point[0]), float(point[1])
  if len(point) == 4 and abs(dx) < PD_EPS and abs(dy) < PD_EPS:
    v, w = 0.0, clip_angle(math.atan2(point[3], point[2])) / dt
  elif abs(dx) < PD_EPS:
    v, w = 0.0, float(np.sign(dy)) * math.pi / (2 * dt)
  else:
    v, w = dx / dt, math.atan(dy / dx) / dt
  return float(np.clip(v, 0.0, max_v)), float(np.clip(w, -max_w, max_w))


# ---- a route, remembered and judged fair ---------------------------------

def kept(poses: np.ndarray, every_m: float = KEEP_M, turn_deg: float = KEEP_DEG) -> list[int]:
  """The rows of a walk (x, y, heading rad) where a view is kept: its first,
  each where it has moved `every_m` in a straight line from the last kept
  or turned `turn_deg` since, and its last."""
  out = [0]
  for i in range(1, len(poses)):
    x, y, th = poses[out[-1]]
    if (math.hypot(poses[i, 0] - x, poses[i, 1] - y) >= every_m
        or abs(wrap_deg(math.degrees(poses[i, 2] - th))) >= turn_deg):
      out.append(i)
  if out[-1] != len(poses) - 1:
    out.append(len(poses) - 1)
  return out


def door_middle(dw: dict) -> tuple[float, float]:
  mid = [0.0, 0.0]
  mid[dw["axis"]], mid[1 - dw["axis"]] = (dw["lo"] + dw["hi"]) / 2, dw["c"]
  return mid[0], mid[1]


def door_name(dw: dict) -> str:
  x, y = door_middle(dw)
  return f"doorway({x:.2f},{y:.2f})"


def cues_of(label: np.ndarray, thing_by_id: list, door_masks: dict) -> dict[str, float]:
  """A picture's cues, each with its share of the pixels: the things it
  shows (stage 1's `things_in`) and each doorway seen through (a mask a
  doorway, `doorway_counted`'s), on `THING_FRAC` of them or more."""
  out = dict(things_in(label, thing_by_id))
  for name, mask in door_masks.items():
    share = float(np.mean(mask))
    if share >= THING_FRAC:
      out[name] = share
  return out


def view_verdicts(xy: np.ndarray, heading: np.ndarray, rows: list[int], walk_xy: np.ndarray,
                  middles: np.ndarray, cues: list[dict], end, rule: str = "plan") -> list[dict]:
  """Each remembered view's fairness through one lens (`rule`, `RULES`).
  Within `ARRIVE_M` of the end it needs nothing. Else take the first later
  view `FAIR_AHEAD_M` or more away (the last if none is): the view needs
  nothing if the straight line there runs within `FAIR_DEG` of ahead and
  the walk between (`walk_xy`, rows `rows[i]` to `rows[j]`) comes within
  `DOORWAY_M` of no doorway's middle; otherwise it shares a cue with it,
  or by the rule "next" with the very next view."""
  out = []
  for i in range(len(xy)):
    if math.dist(xy[i], end) <= ARRIVE_M:
      out.append({"fair": True, "why": "at the end"})
      continue
    far = np.nonzero(np.hypot(*(xy[i + 1:] - xy[i]).T) >= FAIR_AHEAD_M)[0]
    j = i + 1 + int(far[0]) if len(far) else len(xy) - 1
    if j == i:
      out.append({"fair": False, "why": "no view ahead"})
      continue
    bearing = wrap_deg(math.degrees(math.atan2(xy[j, 1] - xy[i, 1], xy[j, 0] - xy[i, 0]) - heading[i]))
    seg = walk_xy[rows[i]:rows[j] + 1]
    near_door = bool(len(middles)) and bool(
      (np.hypot(seg[:, None, 0] - middles[None, :, 0], seg[:, None, 1] - middles[None, :, 1]) < DOORWAY_M).any())
    row = {"ahead": j, "bearingDeg": round(bearing, 1), "nearDoorway": near_door}
    if abs(bearing) <= FAIR_DEG and not near_door:
      out.append(row | {"fair": True, "why": "straight"})
      continue
    common = shared(cues[i], cues[j])
    if not common and rule == "next" and (nxt := shared(cues[i], cues[i + 1])):
      out.append(row | {"fair": True, "shared": nxt, "why": "next view's cue"})
      continue
    out.append(row | {"fair": bool(common), "shared": common,
                      "why": "cue" if common else "doorway, no cue" if near_door else "turn, no cue"})
  return out


def start_fair(start_cues: dict, view_cues: list[dict], first: int = START_VIEWS) -> bool:
  """A start's first picture shares a cue with one of the first views."""
  return any(shared(start_cues, c) for c in view_cues[:first])


def settings(out: pathlib.Path) -> dict:
  """The run's fairness: DIR/settings.json over `PLAN_SETTINGS`; an unknown
  key, rule or lens, no lens, or a lens both needed and `also`, is refused."""
  f = out / "settings.json"
  s = PLAN_SETTINGS | (json.loads(f.read_text()) if f.exists() else {})
  if (set(s) != set(PLAN_SETTINGS) or s["rule"] not in RULES or not s["lenses"]
      or not set(s["lenses"]) | set(s["also"]) <= set(LENSES) or set(s["lenses"]) & set(s["also"])):
    raise SystemExit(f"{f}: {s} (rules {RULES}, lenses {LENSES})")
  return s


def judged(memory: dict, cues: dict, walk_xy: np.ndarray, s: dict) -> tuple[dict, bool]:
  """Each lens's verdicts (`view_verdicts`) by the settings' rule, and
  whether the route is fair: walked (`walk_ok`), and every view fair
  through each of the settings' lenses."""
  views = memory["views"]
  xy = np.array([v["pose"][:2] for v in views])
  heading = np.array([v["pose"][2] for v in views])
  rows = [v["row"] for v in views]
  middles = np.array(memory["allDoorways"])
  verdicts = {lens: view_verdicts(xy, heading, rows, walk_xy, middles, cues[lens], memory["end"], s["rule"])
              for lens in LENSES}
  return verdicts, walk_ok(memory) and all(v["fair"] for lens in s["lenses"] for v in verdicts[lens])


def start_ok(fair_by_lens: dict, lenses) -> bool:
  """A start is fair through each of `lenses` (`start_fair`, lens by lens)."""
  return all(fair_by_lens[lens]["fair"] for lens in lenses)


def chosen_starts(draws: list[dict], lenses) -> list[dict]:
  """The draws chosen as starts: the first `STARTS` on free floor and fair
  through each of `lenses` (`start_ok`)."""
  return [row for row in draws if row["free"] and start_ok(row["fair"], lenses)][:STARTS]


def route_lenses(verdicts: dict, chosen: list[dict], s: dict) -> list[str]:
  """The lenses a fair route flies through: the settings' own, and each of
  their `also` lenses that every one of its views (`verdicts`) and every
  start chosen (`chosen`, each `fair` by lens) is fair through as well."""
  return list(s["lenses"]) + [lens for lens in s["also"] if all(v["fair"] for v in verdicts[lens])
                              and all(row["fair"][lens]["fair"] for row in chosen)]


def lenses_of(out: pathlib.Path, flown: list[str]) -> dict[str, list[str]]:
  """Each route flown's lenses, as `fair` judged them (`route_lenses`)."""
  return {r: json.loads((out / r / "fair.json").read_text())["lenses"] for r in flown}


def arms_for(arms, s: dict) -> list[str]:
  """`arms` (None: every arm the settings allow) in `ARMS`' order; a model
  arm whose lens the run's routes were not judged fair through is refused."""
  allowed = set(s["lenses"]) | set(s["also"])
  if arms is None:
    arms = [a for a, v in ARMS.items() if v is None or v[1] in allowed]
  off = [a for a in arms if ARMS[a] is not None and ARMS[a][1] not in allowed]
  if off:
    raise SystemExit(f"{off}: no route was judged fair through {sorted({ARMS[a][1] for a in off})} ({s})")
  return [a for a in ARMS if a in arms]


def arm_routes(arm: str, flown: list[str], lenses: dict) -> list[str]:
  """The routes flown that `arm` flies: every one for the Navigator and the
  replay, and for a model arm each one flown through its lens (`lenses`,
  `route_lenses` by route)."""
  return [r for r in flown if ARMS[arm] is None or ARMS[arm][1] in lenses[r]]


def trials_to_fly(out: pathlib.Path, arms: list[str], flown: list[str], lenses: dict) -> list[tuple[str, str, int]]:
  """Each trial of `arms` not yet recorded, arm by arm, on the routes it
  flies (`arm_routes`): (route, arm, start)."""
  return [(r, a, k) for a in arms for r in arm_routes(a, flown, lenses) for k in range(STARTS)
          if not (out / r / "trials" / f"{a}_{k}.npz").exists()]


def flown_arms(out: pathlib.Path, flown: list[str], lenses: dict) -> tuple[list[str], list[str]]:
  """The arms flown, in `ARMS`' order -- the Navigator, the replay and each
  model arm with any trial recorded -- and the trials they miss: an arm
  flown flies every start of every route it flies (`arm_routes`)."""
  def has(arm, r, k):
    return (out / r / "trials" / f"{arm}_{k}.npz").exists()
  arms = [a for a, v in ARMS.items() if v is None or any(has(a, r, k) for r in flown for k in range(STARTS))]
  return arms, [f"{r}/{a}_{k}" for a in arms for r in arm_routes(a, flown, lenses) for k in range(STARTS)
                if not has(a, r, k)]


def verdict_groups(arms: list[str], flown: list[str], lenses: dict) -> list[tuple[list[str], list[str], list[str]]]:
  """The arms judged together: for each set of routes an arm flies
  (`arm_routes`; every route flown first), those routes, every arm flown on
  all of them (counted beside, from the same starts), and the model arms
  that fly exactly those routes (judged there, and only there)."""
  out: list = []
  for a in arms:
    rs = arm_routes(a, flown, lenses)
    if rs and all(rs != g[0] for g in out):
      out.append((rs, [b for b in arms if set(rs) <= set(arm_routes(b, flown, lenses))],
                  [b for b in arms if ARMS[b] is not None and arm_routes(b, flown, lenses) == rs]))
  return out


def start_rng(route: str) -> np.random.Generator:
  """Each route's starts, from a seed of their own: the same for every arm."""
  return np.random.default_rng(zlib.crc32(f"{NOISE}/starts/{route}".encode()))


def draw_start(rng: np.random.Generator, start) -> tuple[float, float, float]:
  """A start uniformly over the disc within `START_M` of `start`, turned
  uniformly up to `START_DEG` either way: (x, y, heading deg)."""
  x, y, yaw = start
  r, a = START_M * math.sqrt(rng.random()), 2 * math.pi * rng.random()
  return x + r * math.cos(a), y + r * math.sin(a), yaw + rng.uniform(-START_DEG, START_DEG)


# ---- a trial, measured ---------------------------------------------------

def crossings(t: np.ndarray, xy: np.ndarray, dw: dict) -> list[tuple[float, int, float]]:
  """Each time the track crossed a doorway's line inside its opening: (when,
  +1 toward the line's greater side or -1, how far off its middle, m)."""
  along, across = dw["axis"], 1 - dw["axis"]
  s = xy[:, across] - dw["c"]
  mid = (dw["lo"] + dw["hi"]) / 2
  out = []
  for i in np.nonzero((s[:-1] < 0) != (s[1:] < 0))[0]:
    f = s[i] / (s[i] - s[i + 1])
    a = xy[i, along] + f * (xy[i + 1, along] - xy[i, along])
    if dw["lo"] - EDGE_M <= a <= dw["hi"] + EDGE_M:
      out.append((float(t[i] + f * (t[i + 1] - t[i])), 1 if s[i + 1] > s[i] else -1, float(a - mid)))
  return out


def passed(events: list[tuple[float, int, int]], route_doors: list[tuple[int, int]]) -> list[tuple[float, int]]:
  """How many of the route's doorways the track has passed in order, after
  each crossing of one: (when, how many). `events`: (when, doorway, way);
  `route_doors`: the route's (doorway, way), in order. A crossing back
  through the last one passed takes it back."""
  k, out = 0, []
  for t, i, way in sorted(events):
    if k < len(route_doors) and (i, way) == tuple(route_doors[k]):
      k += 1
    elif k > 0 and (i, -way) == tuple(route_doors[k - 1]):
      k -= 1
    out.append((t, k))
  return out


def arrived_at(t: np.ndarray, xy: np.ndarray, end, counts: list[tuple[float, int]], n_doors: int,
               fell_t: float | None, limit_s: float | None = None) -> float | None:
  """When the robot arrived: the first moment within `ARRIVE_M` of `end`
  with all `n_doors` passed (`counts`, from `passed`), before any fall and
  by the trial's limit (the Navigator's walk adds a hand-over's wait to its
  own deadline)."""
  k_at = np.zeros(len(t), dtype=int)
  for tc, k in counts:
    k_at[t >= tc] = k
  ok = (np.hypot(xy[:, 0] - end[0], xy[:, 1] - end[1]) <= ARRIVE_M) & (k_at == n_doors)
  if fell_t is not None:
    ok &= t < fell_t
  if limit_s is not None:
    ok &= t <= limit_s + 1e-9
  idx = np.nonzero(ok)[0]
  return float(t[idx[0]]) if len(idx) else None


def resample(xy: np.ndarray, every: float) -> np.ndarray:
  """A path's points every `every` along it, its ends in."""
  s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
  at = np.append(np.arange(0.0, s[-1], every), s[-1])
  return np.stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])], axis=1)


def progress(xy: np.ndarray, walk_xy: np.ndarray, near_m: float = PROGRESS_M) -> float:
  """The share of the memory walk's length to the furthest point of it the
  track came within `near_m` of."""
  w = resample(walk_xy, 0.05)
  s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(w, axis=0).T))])
  best = 0.0
  for chunk in np.array_split(xy, max(1, len(xy) // 400)):
    near = (np.hypot(chunk[:, None, 0] - w[None, :, 0], chunk[:, None, 1] - w[None, :, 1]) <= near_m).any(axis=0)
    if near.any():
      best = max(best, float(s[np.nonzero(near)[0][-1]]))
  return best / s[-1] if s[-1] > 0 else 0.0


def placed_right(decisions: list[dict], t: np.ndarray, xy: np.ndarray, view_xy: np.ndarray) -> float | None:
  """The share of a model's decisions that placed the robot within one view
  of the view truly nearest it (straight-line, at the decision's moment)."""
  ready = [r for r in decisions if "placed" in r]
  if not ready:
    return None
  good = 0
  for r in ready:
    px, py = np.interp(r["t"], t, xy[:, 0]), np.interp(r["t"], t, xy[:, 1])
    good += abs(r["placed"] - int(np.argmin(np.hypot(view_xy[:, 0] - px, view_xy[:, 1] - py)))) <= 1
  return good / len(ready)


def sign_test(wins: int, losses: int) -> float:
  """The exact sign test, one-sided: the chance of `wins` or more of the
  `wins + losses` starts where only one arm arrived going to the first by
  chance alone."""
  n = wins + losses
  if n == 0:
    return 1.0
  return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def judge(results: dict, routes: list[str], arms=MODEL_ARMS) -> dict:
  """The bars, for each model arm of `arms` in `results`:
  `results[arm][(route, start)]` -> {"arrived", "time", "fell", "touched"},
  the Navigator's and the replay's among them."""
  trials = [(r, k) for r in routes for k in range(STARTS)]
  need = BAR_ARRIVE if len(routes) == FLOWN else math.ceil(BAR_SHARE_FEWER * len(trials))

  def count(arm: str, key: str) -> int:
    return sum(bool(results[arm][t][key]) for t in trials)

  def by_route(a: str, b: str) -> dict:
    """The routes `a` arrived from more starts of than `b`, and fewer: the
    sign test's split (ties left out)."""
    ahead = behind = 0
    for r in routes:
      na, nb = (sum(bool(results[x][(r, k)]["arrived"]) for k in range(STARTS)) for x in (a, b))
      ahead, behind = ahead + (na > nb), behind + (na < nb)
    return {"ahead": ahead, "behind": behind, "p": sign_test(ahead, behind)}

  def by_start(a: str, b: str) -> dict:
    """The starts only `a` arrived from, and only `b`: reported, never judged."""
    only_a = sum(bool(results[a][t]["arrived"]) and not results[b][t]["arrived"] for t in trials)
    only_b = sum(bool(results[b][t]["arrived"]) and not results[a][t]["arrived"] for t in trials)
    return {"onlyFirst": only_a, "onlySecond": only_b, "p": sign_test(only_a, only_b)}

  nav_vs = by_route("navigator", "replay")
  testable = nav_vs["p"] <= BAR_ALPHA
  out = {"routes": list(routes), "trials": len(trials), "need": need, "navigatorVsReplay": nav_vs,
         "navigatorVsReplayByStart": by_start("navigator", "replay"), "replayTestable": testable,
         "counts": {arm: {k: count(arm, k) for k in ("arrived", "fell", "touched")} for arm in results}}
  for arm in arms:
    if arm not in results:
      continue
    arrivals = count(arm, "arrived")
    per_route = {r: sum(bool(results[arm][(r, k)]["arrived"]) for k in range(STARTS)) for r in routes}
    vs = by_route(arm, "replay")
    practical = {"arrivals": arrivals >= need and min(per_route.values()) >= BAR_PER_ROUTE,
                 "falls": count(arm, "fell") <= count("navigator", "fell") + FALLS_MORE,
                 "beatsReplay": (vs["p"] <= BAR_ALPHA) if testable else None}
    passes = practical["arrivals"] and practical["falls"] and practical["beatsReplay"] is not False
    row = {"arrivals": arrivals, "perRoute": per_route, "againstReplay": vs,
           "againstReplayByStart": by_start(arm, "replay"), "practical": practical,
           "passesPractical": passes, "strict": None, "passesStrict": None}
    if passes:
      both = [t for t in trials if results[arm][t]["arrived"] and results["navigator"][t]["arrived"]]
      ratio = (statistics.median(results[arm][t]["time"] / results["navigator"][t]["time"] for t in both)
               if both else None)
      strict = {"arrivals": arrivals >= math.ceil(STRICT_SHARE * count("navigator", "arrived")),
                "time": ratio is not None and ratio <= STRICT_TIME,
                "falls": count(arm, "fell") <= count("navigator", "fell"),
                "touches": count(arm, "touched") <= count("navigator", "touched")}
      row.update(strict=strict, timeRatio=ratio, passesStrict=all(strict.values()))
    out[arm] = row
  return out


# ---- the arms' routines ----------------------------------------------------

#: What `until` returns when its `done` ended the routine.
ENDED = "ended"


def until(routine, done):
  """`routine`, closed after the first step at which `done()` is true:
  its own result, or `ENDED`. A step's exception goes into it, so its
  `finally` blocks run."""
  try:
    command = next(routine)
  except StopIteration as stop:
    return stop.value
  while True:
    try:
      yield command
    except GeneratorExit:
      routine.close()
      raise
    except BaseException as exc:
      try:
        command = routine.throw(exc)
      except StopIteration as stop:
        return stop.value
      continue
    if done():
      routine.close()
      return ENDED
    try:
      command = routine.send(None)
    except StopIteration as stop:
      return stop.value


def logged_twists(mission, log: list) -> None:
  """Each step the mission walks (`_twist_routine`: the walk's, the front
  stop's back-off's, a hold's), logged as asked, for the replay; `del
  mission._twist_routine` gives the mission its own back."""
  plain = mission._twist_routine

  def twist(vx, vy, w):
    log.append((float(vx), float(vy), float(w)))
    return (yield from plain(vx, vy, w))
  mission._twist_routine = twist


def replay_routine(mission, steps, rec, t_end: float):
  """The blind replay: the memory walk's own steps, one each, from wherever
  the trial starts, with the front stop's back-off as every arm has it."""
  d = mission.data
  for vx, vy, w in steps:
    while d.time < mission.backoff_until and rec.fell_t is None and d.time < t_end:
      yield from mission._backoff_routine()
    if rec.fell_t is not None:
      return "fell"
    if d.time >= t_end:
      return "limit"
    yield from mission._twist_routine(float(vx), float(vy), float(w))
  return "stopped"


def model_routine(mission, see, decide, n_views: int, steer: int, rec, t_end: float, log: list):
  """A model's arm (the plan's steps 1-8): every `DECIDE_S` of sim time a
  picture from where the camera is (`see()`) and the model's answer over
  the window (`decide(picture, (lo, hi))`), placed and steered as
  navigate.py and pd_controller.py do; between decisions the command is
  walked, the front stop's back-off over it. Ends at the model's stop (the
  robot placed at the last view), a fall, or `t_end`."""
  d = mission.data
  goal, placed, command = n_views - 1, 0, (0.0, 0.0)
  while True:
    if rec.fell_t is not None:
      return "fell"
    if d.time >= t_end:
      return "limit"
    t = float(d.time)
    picture = see()
    lo, hi = window(placed, goal)
    answer = decide(picture, (lo, hi))
    if answer.get("ready"):
      sg, placed = localize(answer["dists"], lo, goal)
      point = scaled(answer["waypoints"][sg][steer])
      command = pd(point)
      log.append({"t": t, "window": [lo, hi], "dists": [round(float(v), 3) for v in answer["dists"]],
                  "steer": lo + sg, "placed": placed, "point": [round(float(v), 4) for v in point],
                  "command": [round(v, 4) for v in command]})
      if placed == goal:
        return "stopped"
    else:
      log.append({"t": t, "ready": False})
    while d.time < t + DECIDE_S - 1e-9:
      if rec.fell_t is not None:
        return "fell"
      if d.time >= t_end:
        return "limit"
      if d.time < mission.backoff_until:
        yield from mission._backoff_routine()
      else:
        yield from mission._nav_routine(*command)


# ---- the served pieces: the eye and the models ---------------------------

def _ask(url: str, body: dict | None = None, timeout: float = 180.0):
  req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                               headers={"content-type": "application/json"})
  try:
    with urllib.request.urlopen(req, timeout=timeout) as r:
      return json.loads(r.read())
  except urllib.error.HTTPError as e:
    raise RuntimeError(f"{url}: {e.read()[:500]!r}") from e


class Eye:
  """The site's eye page, one picture at a time: `POST /shoot {camera,
  passes}` -> a PNG, and with `passes` its axial depth (float32) and each
  pixel's mesh label (uint16), rows top-down; `GET /table`, the labels."""

  def __init__(self, url: str):
    self.url = url.rstrip("/")

  def shoot(self, camera: dict, passes: bool = False) -> dict:
    cam = {k: camera[k] for k in ("pos", "forward", "up", "fovy", "width", "height")}
    r = _ask(f"{self.url}/shoot", {"camera": cam, "passes": passes})
    out = {"png": base64.b64decode(r["png"]), "ms": r.get("ms")}
    if passes:
      h, w = r["height"], r["width"]
      out["depth"] = np.frombuffer(base64.b64decode(r["depth"]), np.float32).reshape(h, w)
      out["label"] = np.frombuffer(base64.b64decode(r["label"]), np.uint16).reshape(h, w)
    return out

  def things(self) -> list:
    """Each label id's thing (stage 1's `thing_of`), None if none."""
    table = _ask(f"{self.url}/table")
    by_id: list = [None] * (max(e["id"] for e in table) + 1)
    for e in table:
      by_id[e["id"]] = thing_of(e)
    return by_id


class Models:
  """The models, one decision at a time: a session holds a route's memory
  (its pictures) and the frames seen so far (`/session`, `/decide`,
  `/close`)."""

  def __init__(self, url: str):
    self.url = url.rstrip("/")

  def session(self, name: str, model: str, pngs: list[str]) -> dict:
    return _ask(f"{self.url}/session", {"session": name, "model": model, "memory": pngs})

  def decide(self, name: str, png: bytes, win: tuple[int, int]) -> dict:
    return _ask(f"{self.url}/decide", {"session": name, "png": base64.b64encode(png).decode(),
                                       "window": [int(win[0]), int(win[1])]})

  def close(self, name: str) -> None:
    _ask(f"{self.url}/close", {"session": name})


# ---- the simulation ------------------------------------------------------

def life(noise: str):
  """The served house and a lifecycle on it, its body drawing `noise`'s
  noise (`station_spike._life`): (life, body)."""
  from station_spike import _life
  lf, body, _ = _life(noise)
  return lf, body


def house():
  """The served house alone, the robot away: (model, data)."""
  import mujoco
  from depth_spike import AWAY_M, _stand
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  from pluggybot.robot import world_spec
  m = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
  d = mujoco.MjData(m)
  _stand(m, d, AWAY_M, AWAY_M, 0.0)
  return m, d


def camera_now(m, d, cid: int) -> dict:
  """The camera where it is (MuJoCo's axes: x right, y up, looking down
  -z), at its own field."""
  mat = np.asarray(d.cam_xmat[cid], dtype=float).reshape(3, 3)
  return {"pos": [float(v) for v in d.cam_xpos[cid]], "forward": (-mat[:, 2]).tolist(),
          "up": mat[:, 1].tolist(), "right": mat[:, 0].tolist(), "fovy": float(m.cam_fovy[cid])}


def through(cam: dict, lens: str) -> dict:
  """A camera through a lens, at the pictures' size."""
  from pluggybot.mind import look
  return cam | {"fovy": WIDE_FOVY if lens == "wide" else cam["fovy"], "width": look.WIDTH, "height": look.HEIGHT}


def pinhole(cam: dict) -> dict:
  f = (cam["height"] / 2) / math.tan(math.radians(cam["fovy"]) / 2)
  return {"fx": f, "fy": f, "cx": (cam["width"] - 1) / 2, "cy": (cam["height"] - 1) / 2}


def heading_at(corners: np.ndarray, s: float) -> float:
  """The heading of a polyline's leg at `s` along it, deg (its first and
  last legs before and past its ends)."""
  seg = np.diff(corners, axis=0)
  cum = np.concatenate([[0.0], np.cumsum(np.hypot(*seg.T))])
  k = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1))
  return math.degrees(math.atan2(seg[k, 1], seg[k, 0]))


def along(corners: np.ndarray, every: float) -> list[tuple[float, float, float]]:
  """Poses every `every` along a polyline, its ends in: (x, y, heading rad)."""
  seg = np.diff(corners, axis=0)
  cum = np.concatenate([[0.0], np.cumsum(np.hypot(*seg.T))])
  out = []
  for s in np.append(np.arange(0.0, cum[-1], every), cum[-1]):
    k = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1))
    p = corners[k] + (s - cum[k]) / max(cum[k + 1] - cum[k], 1e-9) * seg[k]
    out.append((float(p[0]), float(p[1]), math.atan2(seg[k, 1], seg[k, 0])))
  return out


def route_way(m, route: str) -> dict:
  """A route's shortest way over stage 1's floor grid round it (the robot
  away, in an `MjData` of its own), pulled taut; whether a point is free
  floor; the world's doorways; and the turn at each doorway the way passes
  within `DOORWAY_M` of."""
  import mujoco
  from depth_spike import AWAY_M, _stand
  from depth_spike import doorways as world_doorways
  from visual_memory import floor_grid
  (sx, sy, _), (ex, ey) = ALL_ROUTES[route]
  x0, y0 = math.floor(min(sx, ex) - MAP_MARGIN_M), math.floor(min(sy, ey) - MAP_MARGIN_M)
  x1, y1 = math.ceil(max(sx, ex) + MAP_MARGIN_M), math.ceil(max(sy, ey) + MAP_MARGIN_M)
  d = mujoco.MjData(m)
  _stand(m, d, AWAY_M, AWAY_M, 0.0)
  _, blocked = floor_grid(m, d, x0, y0, x1, y1)
  ways = Ways(blocked, x0, y0)
  src, _, pred = ways.from_(sx, sy, limit_m=80.0)
  dst = ways.cell(ex, ey)
  cells = [] if src is None or dst is None else ways.way(src, pred, dst)
  if len(cells) < 2:
    raise ValueError(f"{route}: no way over the floor from {(sx, sy)} to {(ex, ey)}")
  corners = ways.taut(cells)
  doors = world_doorways(m, d)
  dense = resample(corners, 0.01)
  dense_s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
  turns = []
  for k, dw in enumerate(doors):
    mx, my = door_middle(dw)
    dd = np.hypot(dense[:, 0] - mx, dense[:, 1] - my)
    if dd.min() < DOORWAY_M:
      s = float(dense_s[int(np.argmin(dd))])
      turn = wrap_deg(heading_at(corners, s + TURN_M) - heading_at(corners, s - TURN_M))
      turns.append({"doorway": k, "name": door_name(dw), "s": round(s, 2), "turnDeg": round(turn, 1)})
  turns.sort(key=lambda r: r["s"])

  def free(x: float, y: float) -> bool:
    ix, iy = int(round((x - x0) / CELL_M)), int(round((y - y0) / CELL_M))
    return 0 <= iy < blocked.shape[0] and 0 <= ix < blocked.shape[1] and not bool(blocked[iy, ix])
  last = door_middle(doors[turns[-1]["doorway"]]) if turns else None
  return {"corners": corners, "lengthM": float(dense_s[-1]), "doors": doors, "turns": turns, "free": free,
          "blocked": blocked, "origin": (x0, y0), "startFree": free(sx, sy), "endFree": free(ex, ey),
          "endPastM": None if last is None else math.dist((ex, ey), last), "firstLegDeg": heading_at(corners, 0.0)}


def lay(m, route: str, corners: np.ndarray, grid) -> np.ndarray:
  """The route's map: a LIDAR band every `MAP_EVERY_M` along its way at
  the true pose (stage 1's `lidar_at`), laid into a grid of `grid`'s
  bounds, in an `MjData` of its own."""
  import mujoco
  from depth_spike import AWAY_M, _floor_under, _stand
  from pluggybot.mapping.occupancy_grid import GRAZE_M, OccupancyGrid
  from pluggybot.perception.lidar import MAX_RANGE
  from visual_memory import lidar_at
  d = mujoco.MjData(m)
  band_at = lidar_at(m, d)
  laid = OccupancyGrid(x_min=grid.x_min, y_min=grid.y_min, x_max=grid.x_max, y_max=grid.y_max,
                       resolution=grid.resolution)
  for i, (x, y, th) in enumerate(along(corners, MAP_EVERY_M)):
    _stand(m, d, AWAY_M, AWAY_M, 0.0)
    fz, _ = _floor_under(m, d, x, y)
    sc = band_at(x, y, th, fz, zlib.crc32(f"{NOISE}/map/{route}/{i}".encode()))
    laid.update((x, y, th), np.asarray(sc.angles, dtype=float), np.asarray(sc.ranges, dtype=float), MAX_RANGE,
                origin=tuple(sc.origin), free_from=np.asarray(sc.free_from, dtype=float), graze_m=GRAZE_M)
  return laid.grid.copy()


def install(mission, grid: np.ndarray) -> None:
  """The route's map, as laid, the map the Navigator plans on and matches
  against: nothing it mapped before, nothing derived from it kept."""
  assert mission.grid.grid.shape == grid.shape, (mission.grid.grid.shape, grid.shape)
  mission.grid.grid[:] = grid
  if mission.matcher is not None:
    mission.matcher.forget()
  mission._walls_t = mission._walls_mask = mission._plan_memo = None


def robot_qadr(m, el=lambda name: name) -> np.ndarray:
  """The robot's own qpos addresses in model `m`, by name (`el`: its
  handle's, the first robot's by default): its root's seven, then each
  joint's in `qpos_order`."""
  from pluggybot.humanoid import model as hm
  root = m.jnt_qposadr[m.joint(el(f"{hm.ROBOT_ROOT}_root")).id]
  joints = [m.jnt_qposadr[m.joint(el(n)).id] for n in hm.qpos_order()]
  return np.array(list(range(root, root + 7)) + joints, dtype=int)


class Recorder:
  """What a flight's truth says, step by step (a step hook, for measuring
  only: nothing steers by it): the pelvis's track, the falls, the front
  stop's back-offs, what the body touched, the robot's joints for the
  viewer -- and on a memory walk, the pose and camera at every step."""

  def __init__(self, body, every_step: bool = False):
    import mujoco
    self.body, self.mission = body, body.mission
    m, d = self.m, self.d = self.mission.model, self.mission.data
    self.cid = m.camera(self.mission.handle.el(CAMERA)).id
    self.robot = m.body_rootid[m.geom_bodyid] == self.mission.root
    self.names = [f"{m.geom(g).name}/{m.body(m.geom_bodyid[g]).name}" for g in range(m.ngeom)]
    self.floorish = np.array([m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                              or any(h in self.names[g].lower() for h in FLOOR_HINTS) for g in range(m.ngeom)])
    self.qadr = robot_qadr(m, self.mission.handle.el)
    self.every_step = every_step
    self.t0 = float(d.time)
    self.track, self.poses, self.pose_t, self.rows = [], [], [], []
    self.next_track = self.next_pose = self.t0
    self.falls0, self.fell_t, self.fell_at = body.falls, None, None
    self.backoff_seen, self.front_stops = float(self.mission.backoff_until), []
    self.touching, self.touches = set(), []
    self()

  def __call__(self) -> None:
    from pluggybot.contacts import contact_pairs
    d, t = self.d, float(self.d.time)
    x, y, th = self.body.true_pose()
    if t + 1e-9 >= self.next_track:
      self.track.append((t - self.t0, x, y, th))
      self.next_track += TRACK_S
    if self.every_step:
      c = camera_now(self.m, d, self.cid)
      self.rows.append([t - self.t0, x, y, th, *c["pos"], *c["forward"], *c["up"], *c["right"]])
    if self.fell_t is None and self.body.falls > self.falls0:
      self.fell_t, self.fell_at = t - self.t0, (x, y, th)
    b = float(self.mission.backoff_until)
    if b > self.backoff_seen:
      self.front_stops.append(round(t - self.t0, 3))
      self.backoff_seen = b
    pairs = contact_pairs(d)
    now = set()
    if len(pairs):
      mine = self.robot[pairs]
      one = mine[:, 0] ^ mine[:, 1]
      other = np.where(mine[:, 0], pairs[:, 1], pairs[:, 0])[one]
      now = {int(g) for g in other[~self.floorish[other]]}
    for g in sorted(now - self.touching):
      self.touches.append((t - self.t0, g))
    self.touching = now
    if t + 1e-9 >= self.next_pose:
      self.poses.append(d.qpos[self.qadr].astype(np.float32))
      self.pose_t.append(t - self.t0)
      self.next_pose += POSE_S

  def touched(self) -> list[dict]:
    return [{"t": round(t, 3), "what": self.names[g]} for t, g in self.touches]


def walk_doors(rows: np.ndarray, doors: list[dict]) -> list[dict]:
  """The doorways a walk crossed, in order: a crossing straight back
  through the last one undoes it."""
  t, xy = rows[:, 0], rows[:, 1:3]
  events = sorted((c[0], k, c[1], c[2]) for k, dw in enumerate(doors) for c in crossings(t, xy, dw))
  out: list[dict] = []
  for when, k, way, off in events:
    if out and out[-1]["doorway"] == k and out[-1]["way"] == -way:
      out.pop()
      continue
    out.append({**doors[k], "doorway": k, "way": way, "t": round(when, 3), "offM": round(off, 3),
                "name": door_name(doors[k])})
  return out


def remember(out: pathlib.Path, route: str) -> dict:
  """Route `route`'s memory: its map laid, the Navigator's walk on it from
  its start, the views kept, and the walk's own steps for the replay."""
  from depth_spike import _floor_under
  lf, body = life(f"{NOISE}/{route}/memory")
  mission = body.mission
  m = mission.model
  wall = time.time()
  way = route_way(m, route)
  grid = lay(m, route, way["corners"], mission.grid)
  install(mission, grid)
  (sx, sy, syaw), (ex, ey) = ALL_ROUTES[route]
  body.start_at(sx, sy, math.radians(syaw))
  rec = Recorder(body, every_step=True)
  body.step_hooks.append(rec)
  steps: list = []
  logged_twists(mission, steps)
  try:
    arrived = body.run(until(body.go_to_routine(ex, ey, timeout=WALK_TIMEOUT_S), lambda: rec.fell_t is not None))
  finally:
    del mission._twist_routine
    body.step_hooks.remove(rec)
  rows = np.array(rec.rows)
  _, far = house_far(m)
  views = []
  for i in kept(rows[:, 1:4]):
    r = rows[i]
    cam = {"pos": r[4:7].tolist(), "forward": r[7:10].tolist(), "up": r[10:13].tolist(),
           "right": r[13:16].tolist(), "fovy": float(m.cam_fovy[rec.cid])}
    views.append({"row": int(i), "t": float(r[0]), "pose": r[1:4].tolist(), "camera": cam,
                  "floorZ": _floor_under(m, far, float(r[1]), float(r[2]))[0]})
  memory = {"route": route, "start": ALL_ROUTES[route][0], "end": ALL_ROUTES[route][1],
            "arrived": arrived is True, "result": str(arrived), "lastDrive": body.last_drive,
            "walkS": float(rows[-1, 0]), "fellT": rec.fell_t, "touched": rec.touched(),
            "frontStops": rec.front_stops, "views": views, "doorways": walk_doors(rows, way["doors"]),
            "allDoorways": [door_middle(dw) for dw in way["doors"]],
            "way": {"corners": way["corners"].tolist(), "lengthM": way["lengthM"], "turns": way["turns"]},
            "steps": len(steps), "physicsSteps": len(rows) - 1, "wallS": round(time.time() - wall, 1)}
  rdir = out / route
  rdir.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(rdir / "walk.npz", rows=rows[:, :4], steps=np.array(steps), grid=grid)
  (rdir / "memory.json").write_text(json.dumps(memory, default=str))
  body.close()
  return memory


def house_far(m):
  """An `MjData` of the model's own, the robot away: (model, data)."""
  import mujoco
  from depth_spike import AWAY_M, _stand
  d = mujoco.MjData(m)
  _stand(m, d, AWAY_M, AWAY_M, 0.0)
  return m, d


def roll_of(cam: dict) -> float:
  """How far the camera is turned about its axis from level, rad (positive:
  its right side up)."""
  f, u = np.asarray(cam["forward"], dtype=float), np.asarray(cam["up"], dtype=float)
  r = np.cross(f, u)
  r0 = np.cross(f, [0.0, 0.0, 1.0])
  r0 /= np.linalg.norm(r0)
  return math.atan2(float(r @ np.cross(r0, f)), float(r @ r0))


def unroll(depth: np.ndarray, roll: float) -> np.ndarray:
  """The depth a camera turned `roll` about its axis sees, from what it sees
  level: the picture turned about its middle, the depth along the axis
  unchanged (MuJoCo's free camera cannot roll; the walk's sway rolls the
  robot's by a degree, enough to put up to 24 % of a view's middle more than
  `CHECK_M` off). Pixels the level picture does not hold are infinitely far."""
  h, w = depth.shape
  rows, cols = np.mgrid[0:h, 0:w]
  x, y = cols + 0.5 - w / 2, h / 2 - 0.5 - rows
  c, s = math.cos(roll), math.sin(roll)
  c0 = np.rint(x * c - y * s + w / 2 - 0.5).astype(int)
  r0 = np.rint(h / 2 - 0.5 - (x * s + y * c)).astype(int)
  inside = (c0 >= 0) & (c0 < w) & (r0 >= 0) & (r0 < h)
  out = np.full(depth.shape, np.inf)
  out[inside] = depth[r0[inside], c0[inside]]
  return out


def agreement(eye_depth: np.ndarray, mj_depth: np.ndarray) -> float:
  """The share of the picture's middle (`CHECK_MIDDLE` of each side), both
  depths nearer than `CHECK_FAR_M`, that agree within `CHECK_M`."""
  h, w = eye_depth.shape
  y0, y1 = int(h * (1 - CHECK_MIDDLE) / 2), int(h * (1 + CHECK_MIDDLE) / 2)
  x0, x1 = int(w * (1 - CHECK_MIDDLE) / 2), int(w * (1 + CHECK_MIDDLE) / 2)
  a, b = eye_depth[y0:y1, x0:x1], mj_depth[y0:y1, x0:x1]
  both = (a < CHECK_FAR_M) & (b < CHECK_FAR_M)
  return float((np.abs(a - b)[both] <= CHECK_M).mean()) if both.any() else 0.0


def picture_cues(eye: Eye, cam: dict, floor_z: float, doors: list[dict], things: list | None = None) -> dict:
  """A picture through the eye, its depth and labels, and its cues."""
  from depth_path import doorway_counted
  from depth_path import MAX_RANGE_M
  shot = eye.shoot(cam, passes=True)
  near = [dw for dw in doors if math.dist(door_middle(dw), cam["pos"][:2]) <= MAX_RANGE_M + 5]
  masks = {door_name(dw): doorway_counted(cam, pinhole(cam), shot["depth"], [dw], floor_z) for dw in near}
  shot["cues"] = None if things is None else cues_of(shot["label"], things, masks)
  shot["masks"] = masks
  return shot


def draw(out: pathlib.Path, route: str, eye: Eye) -> dict:
  """The route's views through both lenses (PNG, depth, labels), each one's
  cues, and the eye's depth against MuJoCo's over the picture's middle."""
  import mujoco
  from depth_spike import _render_depth
  from depth_spike import doorways as world_doorways
  rdir = out / route
  memory = json.loads((rdir / "memory.json").read_text())
  m, d = house()
  doors = world_doorways(m, d)
  size = through(memory["views"][0]["camera"], "nav")
  renderer = mujoco.Renderer(m, height=size["height"], width=size["width"])
  shots, checks = {}, {}
  try:
    for lens in LENSES:
      (rdir / "eye" / lens).mkdir(parents=True, exist_ok=True)
      checks[lens] = []
      for i, v in enumerate(memory["views"]):
        cam = through(v["camera"], lens)
        shot = picture_cues(eye, cam, v["floorZ"], doors)
        (rdir / "eye" / lens / f"{i:03d}.png").write_bytes(shot["png"])
        np.savez_compressed(rdir / "eye" / lens / f"{i:03d}.npz", depth=shot["depth"], label=shot["label"])
        shots[(lens, i)] = shot
        level = _render_depth(renderer, m, d, cam)
        checks[lens].append(round(agreement(shot["depth"], unroll(level, roll_of(cam))), 4))
  finally:
    renderer.close()
  things = eye.things()                 # after the pictures: every label they hold is in it
  cues = {lens: [cues_of(shots[(lens, i)]["label"], things, shots[(lens, i)]["masks"])
                 for i in range(len(memory["views"]))] for lens in LENSES}
  result = {"cues": cues, "checks": checks,
            "looked": {lens: [i for i, c in enumerate(checks[lens]) if c < CHECK_SHARE] for lens in LENSES}}
  (rdir / "cues.json").write_text(json.dumps(result))
  return result


def fair(out: pathlib.Path, route: str, eye: Eye) -> dict:
  """The route's fairness by the run's settings (`settings`, `judged`) --
  a route whose memory walk did not arrive, or fell, is not -- its starts:
  drawn (`draw_start`) until `STARTS` are on free floor and fair through
  the settings' lenses (`chosen_starts`), `MAX_DRAWS` at most, their first
  pictures kept -- and the lenses it flies through (`route_lenses`)."""
  from depth_spike import _floor_under
  from depth_spike import doorways as world_doorways
  rdir = out / route
  memory = json.loads((rdir / "memory.json").read_text())
  cues = json.loads((rdir / "cues.json").read_text())["cues"]
  walk = np.load(rdir / "walk.npz")
  cfg = settings(out)
  verdicts, route_fair = judged(memory, cues, walk["rows"][:, 1:3], cfg)
  walked = walk_ok(memory)
  draws = []
  if route_fair:
    lf, body = life(f"{NOISE}/{route}/starts")
    mission = body.mission
    m, d = mission.model, mission.data
    cid = m.camera(mission.handle.el(CAMERA)).id
    way = route_way(m, route)
    _, far = house_far(m)
    doors = world_doorways(m, far)
    things = eye.things()
    rng = start_rng(route)
    (sdir := rdir / "starts").mkdir(exist_ok=True)
    while len(chosen_starts(draws, cfg["lenses"])) < STARTS and len(draws) < MAX_DRAWS:
      s = draw_start(rng, ALL_ROUTES[route][0])
      row = {"start": [round(v, 4) for v in s], "free": way["free"](s[0], s[1])}
      if row["free"]:
        body.start_at(s[0], s[1], math.radians(s[2]))
        cam0 = camera_now(m, d, cid)
        fz = _floor_under(m, far, s[0], s[1])[0]
        row["fair"] = {}
        for lens in LENSES:
          shot = picture_cues(eye, through(cam0, lens), fz, doors, things)
          (sdir / f"{len(draws):02d}_{lens}.png").write_bytes(shot["png"])
          row["fair"][lens] = {"fair": start_fair(shot["cues"], cues[lens]), "cues": shot["cues"]}
      draws.append(row)
    body.close()
  chosen = chosen_starts(draws, cfg["lenses"])
  starts = [row["start"] for row in chosen]
  ok = route_fair and len(starts) == STARTS
  result = {"route": route, "fair": ok, "walked": walked, "routeFair": route_fair, "settings": cfg,
            "lenses": route_lenses(verdicts, chosen, cfg) if ok else [], "verdicts": verdicts,
            "starts": starts, "draws": draws}
  (rdir / "fair.json").write_text(json.dumps(result))
  sheet(out, route)
  return result


def walk_ok(memory: dict) -> bool:
  """Whether the memory walk is a memory of the route: it arrived, without
  a fall, through the doorways its shortest way passes, in that order."""
  return (memory["arrived"] and memory["fellT"] is None
          and [dw["name"] for dw in memory["doorways"]] == [t["name"] for t in memory["way"]["turns"]])


def sheet(out: pathlib.Path, route: str, per: int = 8) -> None:
  """The route's contact sheet: each lens's views in order, each with its
  verdict and the cue it shared, then the starts' first pictures."""
  from PIL import Image, ImageDraw
  rdir = out / route
  fairj = json.loads((rdir / "fair.json").read_text())
  memory = json.loads((rdir / "memory.json").read_text())
  n = len(memory["views"])
  tw, th, cap = 200, 150, 30
  rows_per_lens = math.ceil(n / per)
  starts = [(k, r) for k, r in enumerate(fairj["draws"]) if r.get("fair")]
  srows = math.ceil(len(starts) * 2 / per) if starts else 0
  img = Image.new("RGB", (per * tw, (2 * rows_per_lens + srows) * (th + cap) + 3 * 24), "white")
  dr = ImageDraw.Draw(img)
  y = 0
  for lens in LENSES:
    dr.text((4, y + 4), f"{route}: {lens} lens", fill=(0, 0, 0))
    y += 24
    for i in range(n):
      x, yy = (i % per) * tw, y + (i // per) * (th + cap)
      img.paste(Image.open(rdir / "eye" / lens / f"{i:03d}.png").convert("RGB").resize((tw, th)), (x, yy))
      v = fairj["verdicts"][lens][i]
      colour = (0, 120, 0) if v["fair"] else (200, 0, 0)
      dr.text((x + 2, yy + th + 1), f"{i}: {v['why']}", fill=colour)
      if v.get("shared"):
        dr.text((x + 2, yy + th + 14), ", ".join(v["shared"])[:34], fill=(60, 60, 60))
    y += rows_per_lens * (th + cap)
  if starts:
    dr.text((4, y + 4), f"{route}: the starts' first pictures (nav, wide)", fill=(0, 0, 0))
    y += 24
    for j, (k, r) in enumerate(starts):
      for li, lens in enumerate(LENSES):
        c = 2 * j + li
        x, yy = (c % per) * tw, y + (c // per) * (th + cap)
        img.paste(Image.open(rdir / "starts" / f"{k:02d}_{lens}.png").convert("RGB").resize((tw, th)), (x, yy))
        ok = r["fair"][lens]["fair"]
        dr.text((x + 2, yy + th + 1), f"draw {k} {lens}: {'fair' if ok else 'unfair'}",
                fill=(0, 120, 0) if ok else (200, 0, 0))
  img.save(rdir / "sheet.png")


def choose(out: pathlib.Path) -> dict:
  """The routes flown: the first `FLOWN` fair ones, in `ROUTES`' order --
  every one that passes if fewer, none if fewer than `MIN_ROUTES`."""
  judged, chosen = {}, []
  for r in ROUTES:
    f = out / r / "fair.json"
    if not f.exists():
      judged[r] = None
      break                          # a route not yet judged: no later one is chosen past it
    judged[r] = json.loads(f.read_text())["fair"]
    if judged[r]:
      chosen.append(r)
      if len(chosen) == FLOWN:
        break
  complete = len(chosen) == FLOWN or all(v is not None for v in judged.values()) and len(judged) == len(ROUTES)
  result = {"flown": chosen if complete and len(chosen) >= MIN_ROUTES else [], "judged": judged,
            "complete": complete}
  (out / "flown.json").write_text(json.dumps(result, indent=1))
  return result


def thumb(png: bytes) -> np.ndarray:
  from PIL import Image
  return np.asarray(Image.open(io.BytesIO(png)).convert("RGB").resize(THUMB), dtype=np.uint8)


def fly(out: pathlib.Path, route: str, arm: str, k: int, eye: Eye, models: Models) -> dict:
  """One trial: arm `arm` from route `route`'s start `k`, on the route's
  map as laid, with that start's own noise; its record into
  DIR/R/trials/ARM_K.npz."""
  rdir = out / route
  memory = json.loads((rdir / "memory.json").read_text())
  x, y, yaw = json.loads((rdir / "fair.json").read_text())["starts"][k]
  walk = np.load(rdir / "walk.npz")
  lf, body = life(f"{NOISE}/{route}/{k}")
  mission = body.mission
  m, d = mission.model, mission.data
  install(mission, walk["grid"])
  body.start_at(x, y, math.radians(yaw))
  rec = Recorder(body)
  body.step_hooks.append(rec)
  t0, wall = float(d.time), time.time()
  t_end = t0 + LIMIT_X * memory["walkS"] + LIMIT_S
  ex, ey = memory["end"]
  decisions, pictures, last_drive = [], [], None
  try:
    if arm == "navigator":
      result = body.run(until(body.go_to_routine(ex, ey, timeout=t_end - t0),
                              lambda: rec.fell_t is not None or float(d.time) >= t_end))
      last_drive = body.last_drive
    elif arm == "replay":
      result = body.run(replay_routine(mission, walk["steps"], rec, t_end))
    else:
      model, lens, steer = ARMS[arm]
      name = f"{route}/{arm}/{k}/{os.getpid()}"
      pngs = [str((rdir / "eye" / lens / f"{i:03d}.png").resolve()) for i in range(len(memory["views"]))]
      models.session(name, model, pngs)

      def see() -> bytes:
        shot = eye.shoot(through(camera_now(m, d, rec.cid), lens))
        pictures.append(thumb(shot["png"]))
        return shot["png"]
      try:
        result = body.run(model_routine(mission, see, lambda png, win: models.decide(name, png, win),
                                        len(memory["views"]), steer, rec, t_end, decisions))
      finally:
        models.close(name)
  finally:
    body.step_hooks.remove(rec)
  reason = ("fell" if rec.fell_t is not None else "limit" if float(d.time) >= t_end - 1e-9
            else "stopped")
  info = {"route": route, "arm": arm, "start": k, "pose": [x, y, yaw], "t0": t0, "result": str(result),
          "reason": reason, "fellT": rec.fell_t, "fellAt": rec.fell_at, "frontStops": rec.front_stops,
          "touched": rec.touched(), "simS": round(float(d.time) - t0, 3), "wallS": round(time.time() - wall, 1),
          "lastDrive": last_drive, "limitS": round(t_end - t0, 3)}
  (rdir / "trials").mkdir(exist_ok=True)
  np.savez_compressed(rdir / "trials" / f"{arm}_{k}.npz", track=np.array(rec.track),
                      poses=np.array(rec.poses), pose_t=np.array(rec.pose_t), qadr=rec.qadr,
                      pictures=np.array(pictures, dtype=np.uint8).reshape(-1, THUMB[1], THUMB[0], 3),
                      decisions=json.dumps(decisions), info=json.dumps(info, default=str))
  body.close()
  return info


def batch(out: pathlib.Path, jobs: int, arms: list[str], eye_url: str, models_url: str) -> None:
  """Every trial of the routes flown not yet flown, in the arms' order, each
  in a process of its own (#469: never bare on the dev box; run under a
  memory cap). A trial's output goes to DIR/R/trials/ARM_K.log."""
  from concurrent.futures import ThreadPoolExecutor

  from pluggybot.batch import watched
  watched()
  arms = arms_for(arms, settings(out))
  flown = json.loads((out / "flown.json").read_text())["flown"]
  todo = trials_to_fly(out, arms, flown, lenses_of(out, flown))
  print(f"{len(todo)} trials to fly, {jobs} at a time", flush=True)

  def run(job):
    r, a, k = job
    (out / r / "trials").mkdir(exist_ok=True)
    t = time.time()
    with open(out / r / "trials" / f"{a}_{k}.log", "w") as log:
      p = subprocess.run([sys.executable, __file__, "--out", str(out), "--fly", r, a, str(k),
                          "--eye", eye_url, "--models", models_url], stdout=log, stderr=subprocess.STDOUT)
    print(f"{r} {a} {k}: exit {p.returncode} in {time.time() - t:.0f} s", flush=True)
    return p.returncode

  with ThreadPoolExecutor(max(1, jobs)) as pool:
    codes = list(pool.map(run, todo))
  print(f"done: {sum(c == 0 for c in codes)} of {len(codes)} flew", flush=True)


def measure(memory: dict, walk_xy: np.ndarray, z) -> dict:
  """One trial's measures (the plan's), from its record."""
  info = json.loads(str(z["info"]))
  track = z["track"]
  t, xy = track[:, 0], track[:, 1:3]
  doors = memory["doorways"]
  events, passes = [], {}
  for i, dw in enumerate(doors):
    cs = crossings(t, xy, dw)
    events += [(c[0], i, c[1]) for c in cs]
    fwd = [c for c in cs if c[1] == dw["way"]]
    passes[dw["name"]] = round(fwd[0][2], 3) if fwd else None
  counts = passed(events, [(i, dw["way"]) for i, dw in enumerate(doors)])
  arrived = arrived_at(t, xy, memory["end"], counts, len(doors), info["fellT"], info.get("limitS"))
  decisions = json.loads(str(z["decisions"]))
  for r in decisions:
    r["t"] -= info["t0"]
  view_xy = np.array([v["pose"][:2] for v in memory["views"]])
  return {"arrived": arrived is not None, "time": arrived, "fell": info["fellT"] is not None,
          "touched": bool(info["touched"]), "touches": sorted({x["what"] for x in info["touched"]}),
          "frontStops": len(info["frontStops"]), "reason": info["reason"],
          "stoppedM": round(math.dist(xy[-1], memory["end"]), 3), "passes": passes,
          "progress": round(progress(xy, walk_xy), 3),
          "placedRight": placed_right(decisions, t, xy, view_xy), "simS": info["simS"], "wallS": info["wallS"]}


def score(out: pathlib.Path) -> dict:
  """Every trial measured, each group of arms against the bars on its own
  routes (`verdict_groups`, `judge`), a table, and each route's paths
  drawn."""
  flown = json.loads((out / "flown.json").read_text())["flown"]
  lenses = lenses_of(out, flown)
  arms, missing = flown_arms(out, flown, lenses)
  if missing:
    print(f"{len(missing)} trials missing: {missing[:8]}")
    return {"missing": missing}
  results: dict = {arm: {} for arm in arms}
  for r in flown:
    memory = json.loads((out / r / "memory.json").read_text())
    walk_xy = np.load(out / r / "walk.npz")["rows"][:, 1:3]
    for arm in arms:
      if r in arm_routes(arm, flown, lenses):
        for k in range(STARTS):
          results[arm][(r, k)] = measure(memory, walk_xy, np.load(out / r / "trials" / f"{arm}_{k}.npz"))
  verdict = [judge({a: {t: v for t, v in results[a].items() if t[0] in rs} for a in counted}, rs, judged_arms)
             | {"enoughRoutes": len(rs) >= MIN_ROUTES}
             for rs, counted, judged_arms in verdict_groups(arms, flown, lenses)]
  rows = {arm: {f"{r}/{k}": v for (r, k), v in res.items()} for arm, res in results.items()}
  (out / "score.json").write_text(json.dumps({"verdict": verdict, "trials": rows}, indent=1, default=str))
  lines = ["| arm | arrived | per route | falls | touched | front stops | median time, s |", "|---|---|---|---|---|---|---|"]
  for arm, res in results.items():
    times = [v["time"] for v in res.values() if v["time"] is not None]
    per = " ".join(str(sum(res[(r, k)]["arrived"] for k in range(STARTS))) if (r, 0) in res else "-" for r in flown)
    lines.append(f"| {arm} | {sum(v['arrived'] for v in res.values())} | {per} | {sum(v['fell'] for v in res.values())} | "
                 f"{sum(v['touched'] for v in res.values())} | {sum(v['frontStops'] for v in res.values())} | "
                 f"{statistics.median(times) if times else '-'} |")
  (out / "score.md").write_text("\n".join(lines) + "\n\n```\n" + json.dumps(verdict, indent=1, default=str) + "\n```\n")
  print("\n".join(lines))
  for r in flown:
    paths(out, r)
  return verdict


ARM_COLOURS = {"navigator": (0, 90, 200), "replay": (130, 130, 130), "gnm_wide": (220, 60, 30),
               "vint_wide": (150, 50, 170), "gnm_nav": (230, 150, 0), "gnm_wide_end": (20, 150, 60)}


def paths(out: pathlib.Path, route: str, px_m: int = 40) -> None:
  """Every trial's track on route `route`, an arm a colour, over the floor
  (stage 1's grid), the memory walk black, its views dots, its doorways
  red: DIR/R/paths.png."""
  from PIL import Image, ImageDraw
  rdir = out / route
  memory = json.loads((rdir / "memory.json").read_text())
  m, _ = house()
  way = route_way(m, route)
  blocked, (x0, y0) = way["blocked"], way["origin"]
  scale = px_m * CELL_M
  h, w = blocked.shape
  img = Image.fromarray(np.where(blocked[::-1], 200, 255).astype(np.uint8)).convert("RGB")
  img = img.resize((int(w * scale), int(h * scale)), Image.NEAREST)
  dr = ImageDraw.Draw(img)

  def p(x, y):
    return ((x - x0) * px_m, img.height - 1 - (y - y0) * px_m)
  for dw in memory["doorways"]:
    a, b = [0.0, 0.0], [0.0, 0.0]
    a[dw["axis"]], b[dw["axis"]], a[1 - dw["axis"]], b[1 - dw["axis"]] = dw["lo"], dw["hi"], dw["c"], dw["c"]
    dr.line([p(*a), p(*b)], fill=(220, 0, 0), width=3)
  walk = np.load(rdir / "walk.npz")["rows"][:, 1:3]
  dr.line([p(*q) for q in walk[::10]], fill=(0, 0, 0), width=2)
  for v in memory["views"]:
    cx, cy = p(*v["pose"][:2])
    dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(0, 0, 0))
  ex, ey = memory["end"]
  cx, cy = p(ex, ey)
  dr.ellipse([cx - ARRIVE_M * px_m, cy - ARRIVE_M * px_m, cx + ARRIVE_M * px_m, cy + ARRIVE_M * px_m],
             outline=(0, 0, 0))
  for arm, colour in ARM_COLOURS.items():
    for k in range(STARTS):
      f = rdir / "trials" / f"{arm}_{k}.npz"
      if f.exists():
        tr = np.load(f)["track"]
        dr.line([p(*q) for q in tr[::5, 1:3]], fill=colour, width=1)
  for j, (arm, colour) in enumerate(ARM_COLOURS.items()):
    dr.text((6, 6 + 14 * j), arm, fill=colour)
  img.save(rdir / "paths.png")


def view(out: pathlib.Path, route: str, arm: str, k: int, strip: bool = False) -> None:
  """A trial as recorded: the robot's joints every `POSE_S` in the house, in
  MuJoCo's viewer at real time and looped (`MUJOCO_GL` unset), or 8 frames
  of it in a filmstrip (`strip`, DIR/R/trials/ARM_K.png)."""
  import mujoco
  from pluggybot.humanoid import model as hm
  z = np.load(out / route / "trials" / f"{arm}_{k}.npz")
  poses, pose_t = z["poses"], z["pose_t"]
  m, d = house()
  qadr = robot_qadr(m)
  root = m.body(hm.ROBOT_ROOT).id

  def pose(i: int) -> None:
    d.qpos[qadr] = poses[i]
    mujoco.mj_forward(m, d)
  cam = mujoco.MjvCamera()
  cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, root
  cam.distance, cam.elevation, cam.azimuth = 4.5, -65.0, 90.0
  if strip:
    from PIL import Image
    frames = []
    with mujoco.Renderer(m, height=360, width=480) as r:
      for i in np.linspace(0, len(poses) - 1, 8).astype(int):
        pose(int(i))
        r.update_scene(d, camera=cam)
        frames.append(Image.fromarray(r.render()))
    sheet_img = Image.new("RGB", (480 * 4, 360 * 2))
    for j, f in enumerate(frames):
      sheet_img.paste(f, ((j % 4) * 480, (j // 4) * 360))
    sheet_img.save(out / route / "trials" / f"{arm}_{k}.png")
    return
  import mujoco.viewer
  with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.type, v.cam.trackbodyid = cam.type, root
    v.cam.distance, v.cam.elevation, v.cam.azimuth = cam.distance, cam.elevation, cam.azimuth
    while v.is_running():
      t = time.time()
      for i in range(len(poses)):
        if not v.is_running():
          break
        pose(i)
        v.sync()
        lag = float(pose_t[i]) - (time.time() - t)
        if lag > 0:
          time.sleep(lag)
      time.sleep(1.0)


def routes(out: pathlib.Path) -> dict:
  """Every candidate's shortest way (`route_way`): its length, its turns at
  its doorways, whether its start and end are free floor, how far past its
  last doorway it ends, and whether its start faces its first leg."""
  m, _ = house()
  rows = {}
  for r, ((sx, sy, syaw), _) in ROUTES.items():
    way = route_way(m, r)
    rows[r] = {"lengthM": round(way["lengthM"], 2), "turns": way["turns"], "startFree": way["startFree"],
               "endFree": way["endFree"], "endPastM": None if way["endPastM"] is None else round(way["endPastM"], 2),
               "firstLegDeg": round(way["firstLegDeg"], 1),
               "ok": bool(way["startFree"] and way["endFree"] and way["endPastM"] is not None
                          and way["endPastM"] >= END_PAST_M and any(abs(t["turnDeg"]) >= TURN_DEG for t in way["turns"])
                          and abs(wrap_deg(way["firstLegDeg"] - syaw)) <= 1.0)}
    turns = ", ".join(f"{t['turnDeg']:+.0f}" for t in way["turns"])
    print(f"{r:24s} {rows[r]['lengthM']:5.1f} m  turns {turns:14s} end past {rows[r]['endPastM']} m  "
          f"first leg {rows[r]['firstLegDeg']:7.1f} deg  ok {rows[r]['ok']}", flush=True)
  out.mkdir(parents=True, exist_ok=True)
  (out / "routes.json").write_text(json.dumps(rows, indent=1))
  return rows


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out", type=pathlib.Path, required=True, help="the probe's folder (keep it under ~)")
  step = ap.add_mutually_exclusive_group(required=True)
  step.add_argument("--routes", action="store_true")
  step.add_argument("--memory", nargs="+", metavar="R")
  step.add_argument("--draw", nargs="+", metavar="R")
  step.add_argument("--fair", nargs="+", metavar="R")
  step.add_argument("--choose", action="store_true")
  step.add_argument("--fly", nargs=3, metavar=("R", "ARM", "K"))
  step.add_argument("--batch", action="store_true")
  step.add_argument("--score", action="store_true")
  step.add_argument("--view", nargs=3, metavar=("R", "ARM", "K"))
  ap.add_argument("--eye", default="http://127.0.0.1:5195", help="the eye page's server")
  ap.add_argument("--models", default="http://127.0.0.1:5196", help="the models' server")
  ap.add_argument("--jobs", type=int, default=2)
  ap.add_argument("--arms", nargs="+", choices=list(ARMS), help="--batch: these (default: all the settings allow)")
  ap.add_argument("--strip", action="store_true", help="--view: a filmstrip, no window")
  a = ap.parse_args(argv)
  out = a.out.expanduser()

  def named(rs: list[str]) -> list[str]:
    rs = list(ROUTES) if rs == ["all"] else rs
    unknown = [r for r in rs if r not in ALL_ROUTES]
    if unknown:
      ap.error(f"no such route: {unknown}")
    return rs
  if a.routes:
    rows = routes(out)
    return 0 if all(r["ok"] for r in rows.values()) else 1
  if a.memory:
    for r in named(a.memory):
      mem = remember(out, r)
      print(f"{r}: arrived {mem['arrived']} in {mem['walkS']:.1f} s, {len(mem['views'])} views, "
            f"doorways {[dw['name'] for dw in mem['doorways']]}, touched {len(mem['touched'])}, "
            f"front stops {len(mem['frontStops'])} ({mem['wallS']} s wall)", flush=True)
    return 0
  if a.draw:
    eye = Eye(a.eye)
    for r in named(a.draw):
      res = draw(out, r, eye)
      print(f"{r}: eye against MuJoCo, least {min(min(c) for c in res['checks'].values()):.3f}; "
            f"looked at {res['looked']}", flush=True)
    return 0
  if a.fair:
    eye = Eye(a.eye)
    for r in named(a.fair):
      res = fair(out, r, eye)
      bad = {lens: [i for i, v in enumerate(res["verdicts"][lens]) if not v["fair"]] for lens in LENSES}
      print(f"{r}: fair {res['fair']} (walked {res['walked']}, unfair views {bad}); "
            f"{len(res['starts'])} starts in {len(res['draws'])} draws; lenses {res['lenses']}", flush=True)
    return 0
  if a.choose:
    res = choose(out)
    print(json.dumps(res, indent=1))
    return 0
  if a.fly:
    r, arm, k = a.fly
    if arm not in ARMS:
      ap.error(f"no such arm: {arm}")
    info = fly(out, named([r])[0], arm, int(k), Eye(a.eye), Models(a.models))
    print(json.dumps({k2: info[k2] for k2 in ("route", "arm", "start", "reason", "fellT", "simS", "wallS")}))
    return 0
  if a.batch:
    batch(out, a.jobs, a.arms, a.eye, a.models)
    return 0
  if a.score:
    score(out)
    return 0
  r, arm, k = a.view
  view(out, named([r])[0], arm, int(k), strip=a.strip)
  return 0


if __name__ == "__main__":
  sys.exit(main())
