"""A checkout (issue #764, #560's checkout task, easy mode): the store's
candle and desk frame taken off the checkout counter's near edge, each
code held to the scanner's window until it reads, and each set upright on
the bagging mat -- a predicate written before any procedure flies it
(docs/Challenges.md §15, #764's criteria as drafted; Ben took them 11-30).

The products, the mat and the scanner are `home.checkout`'s, each product's
weight and its sliding friction hidden and drawn; what the scanner read is
its own log (`activity.scanner.Scanner`), sensed as the part reads -- never
the robot's word. Code measures the products and the robot off the true
state, and the verdict goes through `scoring.evaluate` like every other.
Graded and unpaid -- its row in `challenges.json` is base 0 -- and shown to
no mind.

Where each product belongs is on the MAT, in its frame off its true pose:
into the counter and to the left of one facing it, and up. THE CRITERIA,
written first. An attempt passes when:

  1. READ ONCE: from the attempt's start to the hold's end, the scanner read
     each product's code exactly once -- a code never read fails, and so
     does one read twice: a real register charges twice;
  2. BAGGED: `HOLD_S` after the call each product rests on the mat -- its
     middle within the mat with `SPARE_M` to spare each way, its bottom
     within `RESTING_M` of the mat's top -- upright within `UPRIGHT_RAD` (the
     frame as its strut stands it);
  3. SET DOWN, NEVER DROPPED: at no moment, through the attempt and the
     hold, did a product nothing of the robot touched come down faster than
     `DROP_M_S` (the table's line, `table.Watch`);
  4. LET GO: nothing of the robot touches a product at any moment of the
     hold;
  5. IN TIME: the call came within the task's time limit of the attempt's
     start (`limitS`; `lid.TIME_LIMIT_S` where none is given);
  6. NEVER FELL: the body's own watch took no fall from the attempt's start
     to the end of the hold, the lid's criterion 6 (`lid.judged`).

Said beside, gating nothing: each product's reads and their times, how far
out of the window and how turned its code was at each, how high it was ever
lifted, where it ended on the mat and its tilt, and the body's worst tilt.
What it cannot grade: whether a read came from the robot's presentation or
from a product passed through the window's field (a read is a read, as at a
real register), and whether the bag is packed well. So no set-out reads
anything where a product waits or where it goes (a test).
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.challenge import lid, table

#: 2: a product's middle at least this far inside the mat's edges, m; its
#: bottom within this of the mat's top, m; upright within this, rad.
SPARE_M, RESTING_M = 0.02, 0.004
UPRIGHT_RAD = math.radians(10.0)
#: 3: a free product coming down no faster than this, m/s: the table's line.
DROP_M_S = table.DROP_M_S
#: The hold and the default time, the lid's.
HOLD_S, TIME_LIMIT_S = lid.HOLD_S, lid.TIME_LIMIT_S
#: The counter a job is worked at: `home.checkout`'s target.
COUNTER = "shop_checkout"


def _products():
  from pluggybot.home import checkout
  return tuple(checkout.PRODUCTS)


def _kind(product: str) -> str:
  from pluggybot.home import checkout
  return checkout.PRODUCTS[product]


def mat_frame(model, data) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
  """The mat's frame off its true pose: its middle, the way into the
  counter, the way to the left of one facing it, and its top, m."""
  from pluggybot.home import checkout
  b = model.body(checkout.MAT).id
  rot = np.array(data.xmat[b], dtype=np.float64).reshape(3, 3)
  g = int(model.body_geomadr[b])
  top = float(data.geom_xpos[g][2] + model.geom_size[g][2])
  return np.array(data.xpos[b], dtype=np.float64), rot[:, 0].copy(), rot[:, 1].copy(), top


def measure(model, data, counter: str = COUNTER) -> dict:
  """One snapshot of the products against the mat, as the grader sees it:
  for each product its middle along the mat's two ways from its middle (m),
  its bottom over the mat's top (m) and its tilt (deg) -- and the mat's half
  extents."""
  from pluggybot.challenge.shelf import _extent, _solid
  from pluggybot.home import checkout
  middle, into, left, top = mat_frame(model, data)
  up = np.array([0.0, 0.0, 1.0])
  snap: dict = {"t": float(data.time), "matHalf": list(checkout.MAT_HALF)}
  for p in _products():
    b = model.body(p).id
    geoms = _solid(model, b)
    if not geoms:
      continue
    rel = np.array(data.xpos[b], dtype=np.float64) - middle
    snap[p] = {"intoM": float(rel @ into), "leftM": float(rel @ left),
               "aboveM": min(float(data.geom_xpos[g][2]) - _extent(model, data, g, up)
                             for g in geoms) - top,
               "tiltDeg": math.degrees(table.resting_tilt(data.xquat[b]))}
  return snap


class Watch(table.Watch):
  """OUR reading of an attempt, every physics step: the table's
  (`table.Watch`) over the checkout's products -- each one's fastest fall
  while nothing of the robot touched it and how high it was ever lifted, the
  robot's worst tilt and its falls, and once `hold` what of the robot
  touched a product. Off the true state; the robot never sees it."""

  @property
  def pieces(self) -> tuple[str, ...]:
    return _products()


def measurements(at_call: dict | None, settled: dict | None, watch: Watch | None,
                 reads: dict | None = None, started: float | None = None,
                 limit_s: float | None = None) -> dict:
  """The evaluator's input, UNROUNDED: each product on the mat, and the
  scanner's reads of it (`reads`, {product: [times]}: its log from the
  attempt's start to the hold's end). Absences stay absent."""
  call, end, w = at_call or {}, settled or {}, watch
  out = {
    "robotTiltDeg": (math.degrees(w.worst_tilt)
                     if w is not None and w.worst_tilt is not None else None),
    "falls": w.falls() if w is not None else None,
    "touchedDuringHold": sorted(w.touched) if w is not None else [],
    "holdS": (end["t"] - call["t"]) if "t" in call and "t" in end else None,
    "elapsedS": (call["t"] - started) if "t" in call and started is not None else None,
    "limitS": None if limit_s is None else float(limit_s),
    "matHalf": end.get("matHalf") or call.get("matHalf"),
  }
  for p in _products():
    e = end.get(p) or {}
    times = None if reads is None else [float(t) for t in reads.get(p) or ()]
    out[p] = {"reads": times,
              "liftedM": w.highest[p] if w is not None else None,
              "fastestFreeMS": w.fastest_free[p] if w is not None else None,
              "intoM": e.get("intoM"), "leftM": e.get("leftM"), "aboveM": e.get("aboveM"),
              "tiltDeg": e.get("tiltDeg")}
  return out


#: What a verdict shows of each number, decimal places: judged unrounded.
SHOWN = {"robotTiltDeg": 1, "holdS": 2, "elapsedS": 2, "limitS": 1}
PRODUCT_SHOWN = {"liftedM": 3, "fastestFreeMS": 3, "intoM": 3, "leftM": 3, "aboveM": 4,
                 "tiltDeg": 1}


def _shown(raw: dict) -> dict:
  metrics = {k: (round(float(v), SHOWN[k]) if k in SHOWN and v is not None else v)
             for k, v in raw.items() if k not in _products()}
  for p in _products():
    metrics[p] = {k: (round(float(v), PRODUCT_SHOWN[k]) if k in PRODUCT_SHOWN and v is not None
                      else ([round(float(t), 2) for t in v] if k == "reads" and v is not None
                            else v))
                  for k, v in raw[p].items()}
  metrics["touchedDuringHold"] = list(raw.get("touchedDuringHold") or ())
  return metrics


def eval_checkout(m: dict) -> tuple[bool, dict, str]:
  """The pre-declared predicate: pure, judged on the numbers as measured
  and shown rounded, a fall first."""
  raw = {k: m.get(k) for k in ("robotTiltDeg", "falls", "touchedDuringHold", "holdS",
                               "elapsedS", "limitS", "matHalf")}
  for p in _products():
    raw[p] = dict(m.get(p) or {})
  metrics = _shown(raw)
  missing = ([k for k in ("holdS", "elapsedS", "matHalf") if raw[k] is None]
             + [p for p in _products() for k in ("reads", "fastestFreeMS", "intoM", "leftM",
                                                 "aboveM", "tiltDeg")
                if raw[p].get(k) is None])
  if missing:
    return False, metrics, "the checkout was never measured"
  ok, reason = lid.judged(raw["falls"], *_checked_out(raw, metrics))
  return ok, metrics, reason


_listed = table._listed


def _checked_out(raw: dict, metrics: dict) -> tuple[bool, str]:
  """Criteria 1 to 5 on measurements all there: the verdict and its reason.
  EVERY PRODUCT AT FAULT IS NAMED, ONCE, BY ITS FIRST FAULT IN THE
  CRITERIA'S ORDER -- its reads, its drop, where it ended, how it stands --
  each rule said once over the products it names, as the shelf's reason is.
  What still touched a product is said of a checkout otherwise done."""
  if float(raw["holdS"]) + 1e-6 < HOLD_S:
    held, asked = lid.against(float(raw["holdS"]), HOLD_S, 1, 0)
    return False, f"measured {held} s after the call, not the {asked} s the job asks for"
  said = []
  limit = TIME_LIMIT_S if raw["limitS"] is None else float(raw["limitS"])
  if float(raw["elapsedS"]) > limit + 1e-6:
    took, allows = lid.against(float(raw["elapsedS"]), limit)
    said.append(f"called {took} s after the start, past the {allows} s the job allows")
  names = {p: _kind(p) for p in _products()}
  unread = [p for p in _products() if len(raw[p]["reads"]) == 0]
  twice = [p for p in _products() if len(raw[p]["reads"]) > 1]
  if unread:
    said.append(_listed([f"the {names[p]}'s code" for p in unread])
                + (" was" if len(unread) == 1 else " were") + " never read")
  if twice:
    said.append(_listed([f"the {names[p]}'s code {len(raw[p]['reads'])} times" for p in twice])
                + ": the scanner read " + ("it" if len(twice) == 1 else "each")
                + " more than once, each read a line on the sale -- each code must be read "
                "exactly once")
  dropped = [p for p in _products() if p not in unread + twice
             and float(raw[p]["fastestFreeMS"]) > DROP_M_S]
  if dropped:
    said.append(_listed([f"the {names[p]} came down at "
                         f"{lid.against(float(raw[p]['fastestFreeMS']), DROP_M_S, 1)[0]} m/s"
                         for p in dropped])
                + (" with" if len(dropped) == 1 else ", each with")
                + " nothing holding it -- dropped or knocked over, not set down (no faster "
                f"than {DROP_M_S:.1f})")
  half_in, half_left = (float(v) for v in raw["matHalf"])
  room_in, room_left = half_in - SPARE_M, half_left - SPARE_M
  off, askew = [], []
  for p in (p for p in _products() if p not in unread + twice + dropped):
    q = raw[p]
    into, left, above = float(q["intoM"]), float(q["leftM"]), float(q["aboveM"])
    tilt = float(q["tiltDeg"])
    if abs(into) > room_in or abs(left) > room_left or abs(above) > RESTING_M:
      words = []
      if abs(into) > room_in:
        cm = lid.against(100 * (abs(into) - half_in), -100 * SPARE_M, 1)[0]
        words.append(f"{cm} cm {'past the mat' if into > 0 else 'short of the mat'}'s "
                     f"{'far' if into > 0 else 'near'} edge" if abs(into) > half_in
                     else f"{lid.against(100 * (half_in - abs(into)), 100 * SPARE_M, 1)[0]} cm "
                     f"inside its {'far' if into > 0 else 'near'} edge")
      if abs(left) > room_left:
        side = "left" if left > 0 else "right"
        words.append(f"{lid.against(100 * (abs(left) - half_left), -100 * SPARE_M, 1)[0]} cm "
                     f"off its {side} edge" if abs(left) > half_left
                     else f"{lid.against(100 * (half_left - abs(left)), 100 * SPARE_M, 1)[0]} cm "
                     f"inside its {side} edge")
      if abs(above) > RESTING_M:
        words.append(f"{lid.against(100 * abs(above), 100 * RESTING_M, 1)[0]} cm "
                     f"{'over' if above > 0 else 'under'} the mat's top")
      off.append(f"the {names[p]} ended " + ", ".join(words))
    elif tilt > math.degrees(UPRIGHT_RAD):
      tipped, within = lid.against(tilt, math.degrees(UPRIGHT_RAD))
      askew.append(f"the {names[p]} stands tipped {tipped} deg: it must stand upright, within "
                   f"{within} deg")
  if off:
    said.append(_listed(off) + (": it" if len(off) == 1 else ": each")
                + f" must rest on the mat, its middle at least {100 * SPARE_M:.0f} cm inside "
                "its edges")
  said += askew
  if said:
    return False, "; ".join(said)
  if metrics["touchedDuringHold"]:
    touched = ", ".join(metrics["touchedDuringHold"])
    return False, f"checked out, but {touched} still touched it after the call -- let go"
  return True, (f"checked out in {float(raw['elapsedS']):.0f} s -- each code read once, each "
                "set upright on the mat -- and let go")


def sample_checkout(life, errand, result: dict | None, before: dict) -> dict:
  """MEASURE, in the registry's shape (`scoring.SAMPLERS`), as the shelf's.
  `result`, the skill's own word, is unread; `before["reads"]` is the
  scanner's log ({product: [times]}, `Scanner.reads`) from the attempt's
  start to now, the hold's end."""
  return measurements(before.get("at_call"), measure(life.model, life.data), before.get("watch"),
                      reads=before.get("reads"), started=before.get("started"),
                      limit_s=before.get("limitS"))
