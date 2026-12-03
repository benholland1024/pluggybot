"""The store's checkout scanner (issue #764, #560's checkout task): a Zebra
DS9308-SR presentation imager standing on the shop's checkout counter, its
window toward the one who works the counter -- an ACTIVITY
(docs/ActivityPattern.md): its box, and a code's read SENSED AS THE PART READS
ONE, off the code's geometry, never the robot's word.

THE PART'S SHEET (Zebra's DS9300 Series spec sheet, dated 08/12/2026, and the
DS9308 Product Reference Guide; #764's stage 0): 14.5 cm tall, 8.6 wide, 8.3
deep; its field of view 52 deg across and 33 up and down; a retail code
(UPC-A, 13 mil, at 100 %) read from its window out to 22.4 cm; skew and pitch
+-60 deg, any roll; in its presentation mode it decodes whatever code is
presented in its field, the same symbol again only once it has been out of
view 0.5 s ("timeout between decodes, same symbol", its default), and a
different symbol 0.1 s after the last decode ("different symbols").

A CODE IS READ (`Scanner.sense`, every `CHECK_S`) when
  1. every point of a printed copy of it (`stock.codes`: its corners and its
     middle) is inside the window's field -- its apex the window's middle --
     and no further than `FAR_M` out along the window's axis;
  2. that copy's face is turned toward the window within `SKEW_DEG`;
  3. every point is SEEN: one `mj_ray` from the window to it meets the
     product the code is printed on first, at the point -- a finger, a jaw,
     another product or the counter in the way hides it;
  4. 1-3 have held `DWELL` checks running, a copy or another of the same
     symbol.
A product's copies are ONE SYMBOL (the candle's band prints its code four
times): it is read once, a LINE on the register's sale (`lines`, what a
procedure's `register.lines` reads), and again only once no copy of it has
passed 1-3 for `SAME_S` running. Nothing stands in for the part: a code
facing away, under a finger or out of the field is not read, however near.
`CHECK_S` and the field's apex at the window's middle are ours, not the
sheet's (it gives no frame rate). ⚠ ONE `mj_ray` A RAY, never `mj_multiRay`
(the cage's reason, `activity.cage.Cage.seen`: MuJoCo 3.10's cull misplaces a
body whose inertial frame is turned, as a held product's may be).

What it costs: a check casts rays only for a copy that passed 1-2, 5-9 a copy;
nothing while no product is out (`Scanner.out`: its products put away between
jobs), and nothing for a product further than `NEAR_M` from the window.
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity.base import Activity

#: The part's box, m: its depth (its window's way), its width and its height
#: -- the DS9308-SR's 8.3 x 8.6 x 14.5 cm -- and its window's middle over
#: what it stands on, and the window's half width and half height, m (a dark
#: film on its face, drawn for the eye: the read comes off `window`).
BOX = (0.083, 0.086, 0.145)
WINDOW_Z, WINDOW_HALF = 0.100, (0.030, 0.025)
#: THE SHEET'S NUMBERS: its field of view across and up, deg; how far out of
#: its window a 13 mil UPC-A at 100 % is read, m; how far a code's face may
#: be turned off the window and still read, deg (skew and pitch alike; any
#: roll); and its timeouts between decodes -- the same symbol once out of
#: view, a different symbol after the last -- s (its defaults).
HFOV_DEG, VFOV_DEG = 52.0, 33.0
FAR_M = 0.224
SKEW_DEG = 60.0
SAME_S, DIFFERENT_S = 0.5, 0.1
#: OURS, not the sheet's (it gives no frame rate): a check this often, s,
#: and a symbol read once 1-3 have held this many checks running.
CHECK_S = 1.0 / 30.0
DWELL = 2
#: A ray meets the product "at the point" within these of the point's own
#: distance, m: nearer, something of the product itself stands before it
#: (the candle's near side before a copy on its far side); further, the ray
#: slid past its edge. The points stand `stock.CODE_INSET` inside the face.
SEEN_BEFORE_M, SEEN_PAST_M = 0.005, 0.003
#: A product further than this from the window, its body's origin, m, is
#: not checked at all: no copy of it can be within `FAR_M` (the frame's back
#: label is 10 cm up its body).
NEAR_M = FAR_M + 0.15
#: The rays leave this far out of the window, m, off its own face.
RAY_OUT_M = 0.002
#: The geom groups a ray meets: what the cameras draw (the cage's
#: `DRAWN_GROUPS`) -- never the put-away group.
RAY_GROUPS = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)


def window_frame(model, data, body: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """The scanner `body`'s window off its true pose: its middle, the way out
  of it (its axis), the way to its right as one faces it and up (world)."""
  b = model.body(body).id
  rot = np.array(data.xmat[b], dtype=np.float64).reshape(3, 3)
  out = rot[:, 0].copy()
  up = rot[:, 2].copy()
  # ...one facing it looks along -out: their right is up x out
  right = np.cross(up, out)
  middle = np.array(data.xpos[b], dtype=np.float64) + rot @ np.array([BOX[0] / 2, 0.0, WINDOW_Z])
  return middle, out, right, up


def tag_face(on: str, size: float) -> tuple[float, float]:
  """The middle of the scanner's tag (`size` m, `attach_scanner`'s) in its
  body's frame, m: how far out of its middle along its window's way -- its
  face's, as the window's middle is read (`window_frame`) -- and how far up
  from what it stands on: a film under the window on its face ("front"), or
  flat on its top ("top")."""
  from pluggybot.activity import dishware as dw
  from pluggybot.perception.tags import plate_half_extent
  if on == "top":
    return 0.0, BOX[2] + dw.FILM
  return BOX[0] / 2, WINDOW_Z - WINDOW_HALF[1] - plate_half_extent(size) - 0.002


def attach_scanner(spec, at, yaw: float, z: float, name: str = "checkout_scanner",
                   tag: int | None = None, tag_size: float = 0.040, tag_on: str = "front") -> object:
  """The scanner standing at `at` (x, y) on the surface `z` up, its window
  looking along `yaw` -- its body's +x -- a static box (the counter's
  scenery, put in at load), its window a dark film on its face and, where
  given, its tag a film where `tag_on` puts it (`tag_face`), a static body's
  inertial unturned at its middle (`perception.cull.static_inertials`, a
  ray's cull)."""
  import mujoco
  from pluggybot.activity import dishware as dw
  from pluggybot.perception.tags import plate_half_extent
  body = spec.worldbody.add_body(name=name, pos=[float(at[0]), float(at[1]), float(z)],
                                 quat=dw._yaw_quat(yaw))
  body.add_geom(name=f"{name}_box", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[BOX[0] / 2, BOX[1] / 2, BOX[2] / 2], pos=[0.0, 0.0, BOX[2] / 2],
                rgba=[0.12, 0.12, 0.13, 1])
  body.add_geom(name=f"{name}_window", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[dw.FILM / 2, WINDOW_HALF[0], WINDOW_HALF[1]],
                pos=[BOX[0] / 2 + dw.FILM / 2, 0.0, WINDOW_Z], contype=0, conaffinity=0,
                rgba=[0.10, 0.25, 0.12, 1])
  if tag is not None and tag_on == "top":
    half = plate_half_extent(tag_size)
    body.add_geom(name=f"{name}_tag", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[half, half, dw.FILM / 2], pos=[0.0, 0.0, BOX[2] + dw.FILM / 2],
                  contype=0, conaffinity=0, material=dw._material(spec, tag))
  elif tag is not None:
    half = plate_half_extent(tag_size)
    body.add_geom(name=f"{name}_tag", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dw.FILM / 2, half, half],
                  pos=[BOX[0] / 2 + dw.FILM / 2, 0.0, WINDOW_Z - WINDOW_HALF[1] - half - 0.002],
                  contype=0, conaffinity=0, material=dw._material(spec, tag))
  return body


class Scanner(Activity):
  """The scanner's state machine (the module docstring), over the products
  `products` ({body name: product, `stock.PRODUCTS`'}) -- read off their
  true poses and the world's geoms, never the robot's senses:

    lines   the register's lines for this sale: every read since the job
            set the products out (`renew`), what `register.lines` reads

  `log` is each read, in order: the time, the product, the copy of its code
  and how far out of the window and how turned it was. ⚠ A REREAD IS A LINE
  TOO: a real register charges twice."""

  def __init__(self, model, data, products: dict[str, str], body: str = "checkout_scanner",
               name: str = "checkout_scanner") -> None:
    super().__init__(name)
    import mujoco
    from pluggybot.activity import stock
    from pluggybot.perception.cull import PARKED_GROUP
    self.body = body
    self.products = dict(products)
    self._ids = {p: int(model.body(p).id) for p in self.products}
    self._first_geom = {p: int(model.body_geomadr[b]) for p, b in self._ids.items()}
    self._parked = PARKED_GROUP
    self._scanner_id = int(model.body(body).id)
    self.window, self.axis, self.right, self.up = window_frame(model, data, body)
    self._tan = (math.tan(math.radians(HFOV_DEG / 2)), math.tan(math.radians(VFOV_DEG / 2)))
    self._cos_skew = math.cos(math.radians(SKEW_DEG))
    self._codes = {p: stock.codes(kind) for p, kind in self.products.items()}
    self._geomid = np.zeros(1, dtype=np.int32)
    self._ray = mujoco.mj_ray
    self.rays = 0
    self.renew(model)

  # ---- a sale -------------------------------------------------------------------

  def renew(self, model, load=None) -> None:
    """A new sale: the products set out by a job's offer (`load` is its
    draw's truth, the stock's: nothing of it is the scanner's)."""
    self.log: list[dict] = []
    #: each symbol (product): checks running it passed 1-3, whether it is
    #: read and waiting to be out of view, and since when it has been out
    self.run = {p: 0 for p in self.products}
    self.locked = {p: False for p in self.products}
    self.out_since: dict[str, float | None] = {p: None for p in self.products}
    self.next_t = -math.inf
    self.last_read: tuple[float, str] | None = None
    self.set(lines=0)

  @property
  def lines(self) -> int:
    """The register's lines for this sale."""
    return len(self.log)

  def kept_state(self) -> dict:
    return {**super().kept_state(), "log": [dict(r) for r in self.log],
            "run": dict(self.run), "locked": dict(self.locked),
            "outSince": dict(self.out_since), "nextT": self.next_t,
            "lastRead": None if self.last_read is None else list(self.last_read)}

  def restore_kept(self, state: dict) -> None:
    super().restore_kept(state)
    self.log = [dict(r) for r in state.get("log") or ()]
    for key, into in (("run", self.run), ("locked", self.locked), ("outSince", self.out_since)):
      for p, v in (state.get(key) or {}).items():
        if p in into:
          into[p] = v
    self.next_t = float(state.get("nextT", -math.inf))
    last = state.get("lastRead")
    self.last_read = None if last is None else (float(last[0]), str(last[1]))

  # ---- the part's read ------------------------------------------------------------

  def out(self, model, p: str) -> bool:
    """Whether product `p` is out: set out by a job, never put away."""
    return int(model.geom_group[self._first_geom[p]]) != self._parked

  def judge(self, model, data, p: str, copy) -> tuple[bool, str, dict]:
    """Criteria 1-3 for one printed copy of product `p`'s code (`stock.Code`)
    as the product stands now: whether it passes, why not, and how far out
    of the window and how turned its middle is."""
    b = self._ids[p]
    rot = np.array(data.xmat[b], dtype=np.float64).reshape(3, 3)
    origin = np.array(data.xpos[b], dtype=np.float64)
    pts = origin + np.asarray(copy.points) @ rot.T
    middle = origin + rot @ np.asarray(copy.middle)
    normal = rot @ np.asarray(copy.normal)
    rel = pts - self.window
    depth = rel @ self.axis
    to_window = self.window - middle
    dist = float(np.linalg.norm(to_window))
    cos_turn = float(normal @ to_window) / max(dist, 1e-9)
    info = {"depthM": float((middle - self.window) @ self.axis),
            "turnDeg": math.degrees(math.acos(max(-1.0, min(1.0, cos_turn))))}
    if (depth <= 0.0).any():
      return False, "behind the window", info
    if (depth > FAR_M).any():
      return False, "too far", info
    if ((np.abs(rel @ self.right) > self._tan[0] * depth).any()
        or (np.abs(rel @ self.up) > self._tan[1] * depth).any()):
      return False, "out of the field", info
    if cos_turn < self._cos_skew:
      return False, "turned away", info
    start = self.window + RAY_OUT_M * self.axis
    for q in pts:
      v = q - start
      far = float(np.linalg.norm(v))
      self.rays += 1
      hit = self._ray(model, data, start, v / far, RAY_GROUPS, 1, self._scanner_id, self._geomid)
      g = int(self._geomid[0])
      if g < 0 or int(model.geom_bodyid[g]) != b or not (far - SEEN_BEFORE_M <= hit <= far + SEEN_PAST_M):
        return False, "hidden", info
    return True, "", info

  def sense(self, model, data) -> None:
    t = float(data.time)
    if t < self.next_t:
      return
    self.next_t = t + CHECK_S
    for p in self.products:
      seen = None
      if self.out(model, p) and float(np.linalg.norm(data.xpos[self._ids[p]] - self.window)) <= NEAR_M:
        for copy in self._codes[p]:
          ok, _, info = self.judge(model, data, p, copy)
          if ok:
            seen = (copy.copy, info)
            break
      if seen is None:
        self.run[p] = 0
        if self.out_since[p] is None:
          self.out_since[p] = t
        if self.locked[p] and t - self.out_since[p] >= SAME_S - 1e-9:
          self.locked[p] = False
        continue
      self.out_since[p] = None
      self.run[p] += 1
      if (self.run[p] >= DWELL and not self.locked[p]
          and (self.last_read is None or self.last_read[1] == p
               or t - self.last_read[0] >= DIFFERENT_S - 1e-9)):
        copy, info = seen
        self.log.append({"t": round(t, 3), "product": p, "kind": self.products[p], "copy": copy,
                         "depthM": round(info["depthM"], 4), "turnDeg": round(info["turnDeg"], 1)})
        self.locked[p] = True
        self.last_read = (t, p)
        self.set(lines=len(self.log))

  def reads(self, since: float | None = None, until: float | None = None) -> dict[str, list[float]]:
    """Each product's reads' times, from `since` to `until` (s), by its body
    name: what the grader counts."""
    out: dict[str, list[float]] = {p: [] for p in self.products}
    for r in self.log:
      if (since is None or r["t"] >= since - 1e-9) and (until is None or r["t"] <= until + 1e-9):
        out.setdefault(r["product"], []).append(float(r["t"]))
    return out
