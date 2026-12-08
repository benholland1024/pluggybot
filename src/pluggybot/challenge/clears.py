"""Clear several tables (issue #758, #560's bussing task, its second rung,
stage 1): two places after a meal -- table 0's, at card 93, and table 1's,
at card 100, each a plate, a fork and a drink can -- cleared into one bus
tray on table 1 and one bin in the aisle: the dishes into the tray, the
plates one stack, and the trash into the bin. A predicate written before any
procedure flies it (docs/Challenges.md §15; #758's criteria, Ben's call 4 of
2026-11-30); the cups are a round of their own (call 7).

The pieces are `activity/dishware.py`'s and `activity/clearing.py`'s, each
one's weight and sliding friction hidden and drawn; the bus tray and the bin
are bodies the job sets out. Code measures the pieces and the robot off the
true state, and the verdict goes through `scoring.evaluate` like every
other. Graded and unpaid -- its row in `challenges.json` is base 0 -- and
shown to no mind.

Where each piece is, is read in the BUS TRAY's frame or the BIN's, off their
true poses, as #757's grader reads its tray's (`challenge.clear`). THE
CRITERIA, written first. An attempt passes when:

  1. CLEARED: `HOLD_S` after the call every piece of trash rests in the bin
     -- its middle inside the bin's walls, its lowest point under the bin's
     rim, any way up -- and every dish in the bus tray -- its middle inside
     the tray's walls, its lowest point under its rim: nothing the job set
     out is left on a table or on the floor;
  2. STACKED: the plates in the tray are one stack -- the lowest flat on the
     tray's floor (its bottom within `RESTING_M` of the floor's top, within
     `FLAT_RAD` of flat), each other one flat on the one under it (its
     bottom within `RESTING_M` of that plate's rim, within `FLAT_RAD` of
     flat, its middle within `STACK_M` of that plate's);
  3. DISHES SET DOWN, NEVER DROPPED: at no moment, through the attempt and
     the hold, did a dish (a plate, a fork) nothing of the robot touched come
     down faster than `DROP_M_S` -- the table's line and its watch
     (`table.Watch`); trash may be let fall into its bin;
  4. LET GO: nothing of the robot touches a piece, the bus tray or the bin at
     any moment of the hold;
  5. IN TIME: the call came within the job's time limit of the attempt's
     start (`limitS`; `lid.TIME_LIMIT_S` where none is given);
  6. NEVER FELL: the body's own watch took no fall from the attempt's start
     to the end of the hold, the lid's criterion 6 (`lid.judged`).

Said beside, gating nothing: each piece's distance from its container's
middle at the call and after the hold, how high each was ever lifted, each
plate's offset from the one under it and the body's worst tilt. Each piece is
named by its place's card and its own tag. How the pieces get there is the
robot's business. What it cannot grade: the tables' cleanliness beyond their
pieces (no crumbs or spills are modelled), and how the tray is packed beyond
the stack.
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity import clearing as cl
from pluggybot.activity import dishware as dw
from pluggybot.activity.dishware import PLATE_H
from pluggybot.challenge import clear, lid, table
from pluggybot.contacts import contact_pairs

#: Each place's pieces by its card's tag: table 0's (#757's drawings and
#: tags) and table 1's (`clearing.TABLES_PIECES`).
PLACES = {dw.CARD_TAG_ID: ("plate", "fork", "can"),
          cl.TABLES_TAG_OF[cl.TABLES_CARD]: cl.TABLES_PIECES}
#: The pieces, in the order a reason names them: the dishes (which go into
#: the bus tray), then the trash (which goes into the bin), each table 0's
#: before table 1's.
PLATES = ("plate", "plate_t1")
DISHES = ("plate", "fork", "plate_t1", "fork_t1")
TRASH = ("can", "can_t1")
PIECES = (*DISHES, *TRASH)
CONTAINERS = (cl.BUS_TRAY, "bin")
#: Each piece's container.
CONTAINER = {**{p: cl.BUS_TRAY for p in DISHES}, **{p: "bin" for p in TRASH}}
#: Each piece's tag, its own.
TAG = {**dw.TAG_OF, **cl.TAG_OF, **cl.TABLES_TAG_OF}
#: 2: the plates' bottoms within this of what they rest on, m; flat within
#: this, rad; each plate's middle within this of the one under it's, m:
#: #757's.
RESTING_M, FLAT_RAD, STACK_M = clear.RESTING_M, clear.FLAT_RAD, clear.STACK_M
#: 3: a free dish coming down no faster than this, m/s: the table's line.
DROP_M_S = table.DROP_M_S
#: The hold and the default time, the lid's.
HOLD_S, TIME_LIMIT_S = lid.HOLD_S, lid.TIME_LIMIT_S
#: Each container's inside half-extents, its floor's top and its rim's top
#: over its body's origin, m: the bus tray's floor and rim are #757's tray's.
INSIDE = {cl.BUS_TRAY: cl.BUS_IN, "bin": cl.BIN_IN}
FLOOR = {cl.BUS_TRAY: cl.TRAY_FLOOR, "bin": cl.BIN_FLOOR}
RIM = {cl.BUS_TRAY: cl.TRAY_FLOOR + cl.TRAY_RIM, "bin": cl.BIN_H}
#: Each container as a reason names it.
CALLED = {cl.BUS_TRAY: "bus tray", "bin": "bin"}


def _named(piece: str) -> str:
  """A piece as a reason names it: by its place's card and its own tag, as
  the job's words do."""
  card = next(c for c, ps in PLACES.items() if piece in ps)
  what = {"plate": "plate", "fork": "fork", "can": "can"}[piece.removesuffix("_t1")]
  return f"{what} at card {card} (tag {TAG[piece]})"


def measure(model, data, target: str | None = None) -> dict:
  """One snapshot of the pieces against their containers, as the grader
  sees it (`clear.measure`'s readings): for each piece its middle across
  its container's floor from the container's middle, m, how far that middle
  is inside its walls (negative: outside), how far its lowest point is
  under its container's rim and over its floor, m, and its tilt, deg; and
  each plate's middle (x, y) and bottom, which the stack is judged off.
  `target`, a job's, names the table its kind is offered at."""
  frames = {c: clear._frame(model, data, c) for c in CONTAINERS}
  out: dict = {"t": float(data.time)}
  for p in PIECES:
    c = CONTAINER[p]
    origin, rot = frames[c]
    b = model.body(p).id
    local = rot.T @ (data.xipos[b] - origin)
    inside = INSIDE[c]
    bottom = table._bottom(model, data, p)
    out[p] = {"offM": math.hypot(local[0], local[1]),
              "inM": min(inside[0] - abs(local[0]), inside[1] - abs(local[1])),
              "underRimM": float(origin[2]) + RIM[c] - bottom,
              "overFloorM": bottom - float(origin[2]) - FLOOR[c],
              "tiltDeg": math.degrees(table.resting_tilt(data.xquat[b]))}
    if p in PLATES:
      out[p]["at"] = [float(data.xipos[b][0]), float(data.xipos[b][1])]
      out[p]["bottomZ"] = bottom
  return out


class Watch(table.Watch):
  """OUR reading of an attempt, every physics step (a step hook): the
  table's (`table.Watch`) over every piece -- each one's fastest fall while
  nothing of the robot touched it and how high it was ever lifted, the
  robot's worst tilt and its falls, and once `hold` what of the robot
  touched a piece -- and what of it touched the bus tray or the bin in the
  hold. Off the true state; the robot never sees it."""

  pieces = PIECES

  def __init__(self, model, data, body=None, table: str | None = None) -> None:
    super().__init__(model, data, body, table)
    self.container = np.isin(model.geom_bodyid, [model.body(n).id for n in CONTAINERS])

  def __call__(self) -> None:
    super().__call__()
    if not self.holding or self.mine is None:
      return
    g = contact_pairs(self.data)
    if not g.shape[0]:
      return
    a, b = g[:, 0], g[:, 1]
    for x, y in g[(self.container[a] & self.mine[b]) | (self.container[b] & self.mine[a])].tolist():
      mine = y if self.mine[y] else x
      self.touched.add(self.model.geom(mine).name or f"geom {mine}")


def _stack(end: dict) -> dict:
  """The plates as one stack, off their readings after the hold: lowest
  first, and each one over the one under it -- its bottom over that one's
  rim and its middle off that one's, m. None where a plate was not read."""
  plates = [end.get(p) or {} for p in PLATES]
  if not all("bottomZ" in q and "at" in q for q in plates):
    return {"order": None, "overRimM": None, "offsetM": None}
  order = sorted(range(len(PLATES)), key=lambda i: plates[i]["bottomZ"])
  pairs = list(zip(order, order[1:]))
  return {"order": [PLATES[i] for i in order],
          "overRimM": [plates[u]["bottomZ"] - (plates[lo]["bottomZ"] + PLATE_H)
                       for lo, u in pairs],
          "offsetM": [math.hypot(plates[u]["at"][0] - plates[lo]["at"][0],
                                 plates[u]["at"][1] - plates[lo]["at"][1]) for lo, u in pairs]}


def measurements(at_call: dict | None, settled: dict | None, watch: Watch | None,
                 started: float | None = None, limit_s: float | None = None) -> dict:
  """The evaluator's input, UNROUNDED: each piece against its container, the
  stack off the plates' readings. Absences stay absent."""
  call, end, w = at_call or {}, settled or {}, watch
  out = {
    "robotTiltDeg": (math.degrees(w.worst_tilt)
                     if w is not None and w.worst_tilt is not None else None),
    "falls": w.falls() if w is not None else None,
    "touchedDuringHold": sorted(w.touched) if w is not None else [],
    "holdS": (end["t"] - call["t"]) if "t" in call and "t" in end else None,
    "elapsedS": (call["t"] - started) if "t" in call and started is not None else None,
    "limitS": None if limit_s is None else float(limit_s),
  }
  for p in PIECES:
    c, e = call.get(p) or {}, end.get(p) or {}
    out[p] = {"liftedM": w.highest[p] if w is not None else None,
              "fastestFreeMS": w.fastest_free[p] if w is not None else None,
              "offAtCallM": c.get("offM"), "offM": e.get("offM"), "inM": e.get("inM"),
              "underRimM": e.get("underRimM"), "overFloorM": e.get("overFloorM"),
              "tiltDeg": e.get("tiltDeg")}
  out["stack"] = _stack(end)
  return out


#: What a verdict shows of each number, decimal places: judged unrounded.
SHOWN, PIECE_SHOWN = clear.SHOWN, clear.PIECE_SHOWN
STACK_SHOWN = {"overRimM": 4, "offsetM": 3}


def _shown(raw: dict) -> dict:
  metrics = {k: (round(float(v), SHOWN[k]) if k in SHOWN and v is not None else v)
             for k, v in raw.items() if k not in PIECES and k != "stack"}
  for p in PIECES:
    metrics[p] = {k: (round(float(v), PIECE_SHOWN[k]) if v is not None else None)
                  for k, v in raw[p].items()}
  metrics["stack"] = {k: ([round(float(x), STACK_SHOWN[k]) for x in v]
                          if k in STACK_SHOWN and v is not None else v)
                      for k, v in raw["stack"].items()}
  metrics["touchedDuringHold"] = list(raw.get("touchedDuringHold") or ())
  return metrics


def eval_clears(m: dict) -> tuple[bool, dict, str]:
  """The pre-declared predicate: pure, judged on the numbers as measured
  and shown rounded, a fall first."""
  raw = {k: m.get(k) for k in ("robotTiltDeg", "falls", "touchedDuringHold", "holdS",
                               "elapsedS", "limitS")}
  for p in PIECES:
    raw[p] = dict(m.get(p) or {})
  raw["stack"] = dict(m.get("stack") or {})
  metrics = _shown(raw)
  missing = [k for k in ("holdS", "elapsedS") if raw[k] is None] + [
    p for p in PIECES for k in ("fastestFreeMS", "offM", "inM", "underRimM", "overFloorM",
                                "tiltDeg")
    if raw[p].get(k) is None]
  if missing or raw["stack"].get("offsetM") is None:
    return False, metrics, "the tables were never measured"
  ok, reason = lid.judged(raw["falls"], *_cleared(raw, metrics))
  return ok, metrics, reason


_listed, _cm = table._listed, clear._cm


def _cleared(raw: dict, metrics: dict) -> tuple[bool, str]:
  """Criteria 1 to 5 on measurements all there: the verdict and its
  reason. EVERY PIECE AT FAULT IS NAMED, ONCE, BY ITS FIRST FAULT IN THE
  CRITERIA'S ORDER -- its drop, else where it ended, how far over its
  container's rim, the stack -- each rule said once over the pieces it
  names, as the table's reason is (#687), each reading against its line as
  `lid.against` prints it (#737). What still touched something is said of
  tables otherwise cleared."""
  if float(raw["holdS"]) + 1e-6 < HOLD_S:
    held, asked = lid.against(float(raw["holdS"]), HOLD_S, 1, 0)
    return False, f"measured {held} s after the call, not the {asked} s the job asks for"
  said = []
  limit = TIME_LIMIT_S if raw["limitS"] is None else float(raw["limitS"])
  if float(raw["elapsedS"]) > limit + 1e-6:
    took, allows = lid.against(float(raw["elapsedS"]), limit)
    said.append(f"called {took} s after the start, past the {allows} s the job allows")
  dropped = [p for p in DISHES if float(raw[p]["fastestFreeMS"]) > DROP_M_S]
  if dropped:
    said.append(_listed([f"the {_named(p)} came down at "
                         f"{lid.against(float(raw[p]['fastestFreeMS']), DROP_M_S, 1)[0]} m/s"
                         for p in dropped])
                + (" with" if len(dropped) == 1 else ", each with")
                + " nothing holding it -- dropped or knocked over, not set down (no faster "
                f"than {DROP_M_S:.1f})")
  out_of = {c: [] for c in CONTAINERS}
  over = {c: [] for c in CONTAINERS}
  for p in (p for p in PIECES if p not in dropped):
    c, q = CONTAINER[p], raw[p]
    if float(q["inM"]) <= 0.0:
      out_of[c].append(f"the {_named(p)} ended {100 * float(q['offM']):.0f} cm from the "
                       f"{CALLED[c]}'s middle, {_cm(-float(q['inM']), 0.0, 1)} cm past its "
                       "walls")
    elif float(q["underRimM"]) <= 0.0:
      over[c].append(f"the {_named(p)} rests {_cm(-float(q['underRimM']), 0.0, 1)} cm over "
                     f"the {CALLED[c]}'s rim")
  for c, what in ((cl.BUS_TRAY, "each dish"), ("bin", "each piece of trash")):
    if out_of[c] or over[c]:
      said.append(_listed(out_of[c] + over[c]) + f": {what} must rest in the {CALLED[c]}, its "
                  "middle inside its walls and its lowest point under its rim")
  placed = {p for p in PIECES if p not in dropped and float(raw[p]["inM"]) > 0.0
            and float(raw[p]["underRimM"]) > 0.0}
  if set(PLATES) <= placed:
    said += _stacked(raw)
  if said:
    return False, "; ".join(said)
  if metrics["touchedDuringHold"]:
    touched = ", ".join(metrics["touchedDuringHold"])
    return False, f"the tables cleared, but {touched} still touched them after the call -- let go"
  offsets = " and ".join(f"{100 * float(x):.1f}" for x in raw["stack"]["offsetM"])
  return True, (f"the tables cleared in {float(raw['elapsedS']):.0f} s -- the plates stacked "
                f"{offsets} cm apart, the forks in the bus tray, the cans in the bin -- and "
                "let go")


def _stacked(raw: dict) -> list[str]:
  """The stack's faults, every plate in the tray: the lowest flat on the
  tray's floor, each other flat on the rim of the one under it, its middle
  within `STACK_M` of that one's -- the first fault from the bottom up."""
  s = raw["stack"]
  order = s["order"]
  flat = math.degrees(FLAT_RAD)
  lo = raw[order[0]]
  if abs(float(lo["overFloorM"])) > RESTING_M:
    return [f"the lowest plate, the {_named(order[0])}, rests "
            f"{_cm(abs(float(lo['overFloorM'])), RESTING_M, 1)} cm "
            f"{'over' if float(lo['overFloorM']) > 0 else 'under'} the bus tray's floor: it must "
            f"lie flat on the floor, within {100 * RESTING_M:.1f} cm"]
  if float(lo["tiltDeg"]) > flat:
    tipped, within = lid.against(float(lo["tiltDeg"]), flat)
    return [f"the lowest plate, the {_named(order[0])}, is tipped {tipped} deg: it must lie "
            f"flat on the bus tray's floor, within {within} deg"]
  for under, upper, over_rim, offset in zip(order, order[1:], s["overRimM"], s["offsetM"]):
    if abs(float(over_rim)) > RESTING_M:
      return [f"the plates are not one stack: the {_named(upper)}'s bottom is "
              f"{_cm(abs(float(over_rim)), RESTING_M, 1)} cm "
              f"{'over' if float(over_rim) > 0 else 'under'} the {_named(under)}'s rim: it must "
              f"lie flat on that rim, within {100 * RESTING_M:.1f} cm"]
    if float(raw[upper]["tiltDeg"]) > flat:
      tipped, within = lid.against(float(raw[upper]["tiltDeg"]), flat)
      return [f"the {_named(upper)} is tipped {tipped} deg: it must lie flat on the "
              f"{_named(under)}'s rim, within {within} deg"]
    if float(offset) > STACK_M:
      return [f"the {_named(upper)} is stacked {_cm(float(offset), STACK_M, 1)} cm off the "
              f"{_named(under)}'s middle: each plate's middle must be within "
              f"{100 * STACK_M:.0f} cm of the one under it"]
  return []


def sample_clears(life, errand, result: dict | None, before: dict) -> dict:
  """MEASURE, in the registry's shape (`scoring.SAMPLERS`), as the table's.
  `result`, the skill's own word, is unread."""
  return measurements(before.get("at_call"), measure(life.model, life.data), before.get("watch"),
                      started=before.get("started"), limit_s=before.get("limitS"))
