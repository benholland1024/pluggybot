"""Clear a table (issue #757, #560's bussing task, stage 1): the place at the
restaurant's table 0 after a meal -- two plates, a cup and a fork used, the
trash among them (a drink can, a crumpled napkin) -- cleared: the dishes into
the tray on the table, the plates stacked, and the trash into the bin on the
floor. A predicate written before any procedure flies it (docs/Challenges.md
§14; #757's criteria, Ben's call 4 of 2026-11-30).

The pieces are `activity/dishware.py`'s and `activity/clearing.py`'s, each
one's weight and sliding friction hidden and drawn; the tray and the bin are
bodies the job sets out. Code measures the pieces and the robot off the
true state, and the verdict goes through `scoring.evaluate` like every
other. Graded and unpaid -- its row in `challenges.json` is base 0 -- and
shown to no mind.

Where each piece is, is read in the TRAY's frame or the BIN's, off their
true poses: a piece's middle (its centre of mass) across the floor from the
container's, and its lowest point against the container's floor and rim.
THE CRITERIA, written first. An attempt passes when:

  1. CLEARED: `HOLD_S` after the call every piece of trash rests in the bin
     -- its middle inside the bin's walls, its lowest point under the bin's
     rim, any way up -- and every dish rests in the tray -- its middle
     inside the tray's walls, its lowest point under the tray's rim; the
     plates STACKED, one flat on the tray's floor (its bottom within
     `RESTING_M` of the floor's top, within `FLAT_RAD` of flat) and the
     other flat on it (its bottom within `RESTING_M` of the lower plate's
     rim, within `FLAT_RAD` of flat, its middle within `STACK_M` of the
     lower's); and the cup upright within `FLAT_RAD`;
  2. DISHES SET DOWN, NEVER DROPPED: at no moment, through the attempt and
     the hold, did a dish (a plate, the cup, the fork) nothing of the robot
     touched come down faster than `DROP_M_S` -- the table's line and its
     watch (`table.Watch`); trash may be let fall into its bin;
  3. LET GO: nothing of the robot touches a piece, the tray or the bin at
     any moment of the hold;
  4. IN TIME: the call came within the job's time limit of the attempt's
     start (`limitS`; `lid.TIME_LIMIT_S` where none is given);
  5. NEVER FELL: the body's own watch took no fall from the attempt's start
     to the end of the hold, the lid's criterion 6 (`lid.judged`).

Said beside, gating nothing: each piece's distance from its container's
middle at the call and after the hold, how high each was ever lifted, the
stack's offset and the body's worst tilt. How the pieces get there is the
robot's business. What it cannot grade: the table's cleanliness beyond its
pieces (no crumbs or spills are modelled), and how neatly the tray is
packed beyond the stack.
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity import clearing as cl
from pluggybot.activity.dishware import PLATE_H
from pluggybot.challenge import lid, table
from pluggybot.contacts import contact_pairs

#: The pieces, in the order a reason names them: the dishes (which go into
#: the tray), then the trash (which goes into the bin).
PIECES = (*cl.DISHES, *cl.TRASH)
PLATES = ("plate", "plate_2")
#: Each piece's container.
CONTAINER = {**{p: "tray" for p in cl.DISHES}, **{p: "bin" for p in cl.TRASH}}
#: 1: the plates' bottoms within this of what they rest on, m; flat (the
#: plates), upright (the cup) within this, rad; the stacked plates' middles
#: within this of each other, m (#757: a plate set on another rested flat on
#: its rim from 0.7 to 7.7 cm off its middle, so the 3 cm is the robot's care).
RESTING_M, FLAT_RAD, STACK_M = 0.004, math.radians(10.0), 0.03
#: 2: a free dish coming down no faster than this, m/s: the table's line.
DROP_M_S = table.DROP_M_S
#: The hold and the default time, the lid's.
HOLD_S, TIME_LIMIT_S = lid.HOLD_S, lid.TIME_LIMIT_S
#: Each container's inside half-extents, its floor's top and its rim's top
#: over its body's origin, m.
INSIDE = {"tray": cl.TRAY_IN, "bin": cl.BIN_IN}
FLOOR = {"tray": cl.TRAY_FLOOR, "bin": cl.BIN_FLOOR}
RIM = {"tray": cl.TRAY_FLOOR + cl.TRAY_RIM, "bin": cl.BIN_H}


def _frame(model, data, name: str) -> tuple[np.ndarray, np.ndarray]:
  """A container's origin (the middle of its floor's underside) and its
  rotation, off its true pose."""
  b = model.body(name).id
  return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()


def measure(model, data, target: str | None = None) -> dict:
  """One snapshot of the pieces against their containers, as the grader
  sees it: for each piece its middle across its container's floor from the
  container's middle, m, how far that middle is inside its walls (negative:
  outside), how far its lowest point is under its container's rim and over
  its floor, m, and its tilt, deg; and each plate's middle (x, y) and
  bottom, which the stack is judged off. `target`, a job's, names the table
  the place is at; its tray and bin are `activity.clearing`'s."""
  frames = {c: _frame(model, data, c) for c in cl.CONTAINERS}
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
  touched a piece -- and what of it touched the tray or the bin in the
  hold. Off the true state; the robot never sees it."""

  pieces = PIECES

  def __init__(self, model, data, body=None, table: str | None = None) -> None:
    super().__init__(model, data, body, table)
    self.container = np.isin(model.geom_bodyid, [model.body(n).id for n in cl.CONTAINERS])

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
  plates = [end.get(p) or {} for p in PLATES]
  if all("bottomZ" in q and "at" in q for q in plates):
    lower, upper = sorted(range(2), key=lambda i: plates[i]["bottomZ"])
    lo, up = plates[lower], plates[upper]
    out["stack"] = {"lower": PLATES[lower], "upper": PLATES[upper],
                    "upperOverRimM": up["bottomZ"] - (lo["bottomZ"] + PLATE_H),
                    "offsetM": math.hypot(up["at"][0] - lo["at"][0], up["at"][1] - lo["at"][1])}
  else:
    out["stack"] = {"lower": None, "upper": None, "upperOverRimM": None, "offsetM": None}
  return out


#: What a verdict shows of each number, decimal places: judged unrounded.
SHOWN = {"robotTiltDeg": 1, "holdS": 2, "elapsedS": 2, "limitS": 1}
PIECE_SHOWN = {"liftedM": 3, "fastestFreeMS": 3, "offAtCallM": 3, "offM": 3, "inM": 3,
               "underRimM": 4, "overFloorM": 4, "tiltDeg": 1}
STACK_SHOWN = {"upperOverRimM": 4, "offsetM": 3}


def _shown(raw: dict) -> dict:
  metrics = {k: (round(float(v), SHOWN[k]) if k in SHOWN and v is not None else v)
             for k, v in raw.items() if k not in PIECES and k != "stack"}
  for p in PIECES:
    metrics[p] = {k: (round(float(v), PIECE_SHOWN[k]) if v is not None else None)
                  for k, v in raw[p].items()}
  metrics["stack"] = {k: (round(float(v), STACK_SHOWN[k]) if k in STACK_SHOWN and v is not None
                          else v)
                      for k, v in raw["stack"].items()}
  metrics["touchedDuringHold"] = list(raw.get("touchedDuringHold") or ())
  return metrics


def eval_clear(m: dict) -> tuple[bool, dict, str]:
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
    return False, metrics, "the table was never measured"
  ok, reason = lid.judged(raw["falls"], *_cleared(raw, metrics))
  return ok, metrics, reason


_listed = table._listed


def _cm(reading_m: float, line_m: float, places: int = 0) -> str:
  """A reading in cm, printed against its line in cm (`lid.against`)."""
  return lid.against(100 * reading_m, 100 * line_m, places)[0]


def _cleared(raw: dict, metrics: dict) -> tuple[bool, str]:
  """Criteria 1 to 4 on measurements all there: the verdict and its
  reason. EVERY PIECE AT FAULT IS NAMED, ONCE, BY ITS FIRST FAULT IN THE
  CRITERIA'S ORDER -- its drop, else where it ended, how far over its
  container's rim, how it stands, the stack -- each rule said once over the
  pieces it names, as the table's reason is (#687), each reading against its
  line as `lid.against` prints it (#737). What still touched something is
  said of a table otherwise cleared."""
  if float(raw["holdS"]) + 1e-6 < HOLD_S:
    held, asked = lid.against(float(raw["holdS"]), HOLD_S, 1, 0)
    return False, f"measured {held} s after the call, not the {asked} s the job asks for"
  said = []
  limit = TIME_LIMIT_S if raw["limitS"] is None else float(raw["limitS"])
  if float(raw["elapsedS"]) > limit + 1e-6:
    took, allows = lid.against(float(raw["elapsedS"]), limit)
    said.append(f"called {took} s after the start, past the {allows} s the job allows")
  dropped = [p for p in cl.DISHES if float(raw[p]["fastestFreeMS"]) > DROP_M_S]
  if dropped:
    said.append(_listed([f"the {_named(p)} came down at "
                         f"{lid.against(float(raw[p]['fastestFreeMS']), DROP_M_S, 1)[0]} m/s"
                         for p in dropped])
                + (" with" if len(dropped) == 1 else ", each with")
                + " nothing holding it -- dropped or knocked over, not set down (no faster "
                f"than {DROP_M_S:.1f})")
  out_of = {"tray": [], "bin": []}
  over = {"tray": [], "bin": []}
  for p in (p for p in PIECES if p not in dropped):
    c, q = CONTAINER[p], raw[p]
    if float(q["inM"]) <= 0.0:
      out_of[c].append(f"the {_named(p)} ended {100 * float(q['offM']):.0f} cm from the "
                       f"{c}'s middle, {_cm(-float(q['inM']), 0.0, 1)} cm past its walls")
    elif float(q["underRimM"]) <= 0.0:
      over[c].append(f"the {_named(p)} rests {_cm(-float(q['underRimM']), 0.0, 1)} cm over "
                     f"the {c}'s rim")
  for c, what in (("tray", "each dish"), ("bin", "each piece of trash")):
    if out_of[c] or over[c]:
      said.append(_listed(out_of[c] + over[c]) + f": {what} must rest in the {c}, its middle "
                  f"inside its walls and its lowest point under its rim")
  placed = {p for p in PIECES if p not in dropped and float(raw[p]["inM"]) > 0.0
            and float(raw[p]["underRimM"]) > 0.0}
  if set(PLATES) <= placed:
    said += _stacked(raw)
  if "cup" in placed and float(raw["cup"]["tiltDeg"]) > math.degrees(FLAT_RAD):
    tipped, within = lid.against(float(raw["cup"]["tiltDeg"]), math.degrees(FLAT_RAD))
    said.append(f"the cup rests in the tray tipped {tipped} deg: it must stand upright, within "
                f"{within} deg")
  if said:
    return False, "; ".join(said)
  if metrics["touchedDuringHold"]:
    touched = ", ".join(metrics["touchedDuringHold"])
    return False, f"the table cleared, but {touched} still touched it after the call -- let go"
  return True, (f"the table cleared in {float(raw['elapsedS']):.0f} s -- the plates stacked "
                f"{100 * float(raw['stack']['offsetM']):.1f} cm apart, the cup and the fork in "
                "the tray, the trash in the bin -- and let go")


def _named(piece: str) -> str:
  """A piece as a reason names it: the second plate by its tag, as the job's
  words do."""
  return {"plate": "plate (tag 90)", "plate_2": "plate (tag 94)"}.get(piece, piece)


def _stacked(raw: dict) -> list[str]:
  """The stack's faults, both plates in the tray: the lower flat on the
  tray's floor, the upper flat on its rim, their middles within `STACK_M`."""
  s = raw["stack"]
  lower, upper = s["lower"], s["upper"]
  lo, up = raw[lower], raw[upper]
  flat = math.degrees(FLAT_RAD)
  if abs(float(lo["overFloorM"])) > RESTING_M:
    return [f"the lower plate rests {_cm(abs(float(lo['overFloorM'])), RESTING_M, 1)} cm "
            f"{'over' if float(lo['overFloorM']) > 0 else 'under'} the tray's floor: it must lie "
            f"flat on the floor, within {100 * RESTING_M:.1f} cm"]
  if float(lo["tiltDeg"]) > flat:
    tipped, within = lid.against(float(lo["tiltDeg"]), flat)
    return [f"the lower plate is tipped {tipped} deg: it must lie flat on the tray's floor, "
            f"within {within} deg"]
  if abs(float(s["upperOverRimM"])) > RESTING_M:
    return [f"the plates are not stacked: the upper one's bottom is "
            f"{_cm(abs(float(s['upperOverRimM'])), RESTING_M, 1)} cm "
            f"{'over' if float(s['upperOverRimM']) > 0 else 'under'} the lower one's rim: it must "
            f"lie flat on that rim, within {100 * RESTING_M:.1f} cm"]
  if float(up["tiltDeg"]) > flat:
    tipped, within = lid.against(float(up["tiltDeg"]), flat)
    return [f"the upper plate is tipped {tipped} deg: it must lie flat on the lower one's rim, "
            f"within {within} deg"]
  if float(s["offsetM"]) > STACK_M:
    return [f"the plates are stacked {_cm(float(s['offsetM']), STACK_M, 1)} cm apart: their "
            f"middles must be within {100 * STACK_M:.0f} cm"]
  return []


def sample_clear(life, errand, result: dict | None, before: dict) -> dict:
  """MEASURE, in the registry's shape (`scoring.SAMPLERS`), as the table's.
  `result`, the skill's own word, is unread."""
  return measurements(before.get("at_call"), measure(life.model, life.data), before.get("watch"),
                      started=before.get("started"), limit_s=before.get("limitS"))
