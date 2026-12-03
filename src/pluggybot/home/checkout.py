"""The shop's checkout (issue #764, #560's checkout task, easy mode): its
counter by the shop's door (`home.world`'s `shop_checkout`), the scanner
standing on it (`activity.scanner`), a pair of tags on its face, the bagging
mat and the two products a job sets out on it -- #736's candle and desk
frame, bodies of their own (`stock.CHECKOUT_BODIES`), their codes printed as
data (`stock.codes`) -- put into a world's spec, the products and the mat PUT
AWAY until a job sets them out, as the restaurant's dishware is.

NOT IN THE SERVED HOUSE (`SERVED`): no job of its is offered (#764's stage
1). Put into a house here alone, its scanner, tags, mat and products move the
house's geometry fingerprint (`continuation.fingerprint`: both robots' maps
dropped at the deploy that brings them) and the scenes the site vendors; so a
flight puts them into its own house (`scripts/solve.py --feature checkout`).

The counter's own frame here, C: from its face toward the store, `a` into
the counter and `b` along it to the left of one facing it (south), from the
counter's middle; heights over the floor. Nothing here is the robot's: it
finds the counter by its pair (87, 88), the scanner's window by its tag (89),
the mat by its own (106) and the products by theirs (76, 77).

The area's members (`home.jobs`), as the store's: a lifecycle sets it out
for an offer, puts it back after a restart and keeps an offer off it while a
robot touches it -- in a world that has it (`present`).
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity import dishware as dw
from pluggybot.activity import scanner as sc
from pluggybot.activity import stock as st
from pluggybot.home import world as home
from pluggybot.perception.tags import (BAG_TAG_IDS, CHECKOUT_TAG_IDS, SCANNER_TAG_IDS, TAG_SIZES,
                                       plate_half_extent)

#: The counter a job is worked at (`home.world.COUNTERS`): its middle, its
#: half-extents (across it, along it, up) and its top, m.
COUNTER = "shop_checkout"
_ENTRY = next(c for c in home.COUNTERS if c[0] == COUNTER)
CX, CY, HALF = _ENTRY[1], _ENTRY[2], _ENTRY[3]
TOP = 2 * HALF[2]
#: Its face toward the store, the one a robot works it from: x, m.
FACE_X = CX + HALF[0]
#: The job's target: the counter's own body, and a `checkout`.
TARGETS = {COUNTER: "checkout"}
#: ...and whether a served house has it (`home.jobs.targets`, `home_spec`):
#: not yet (this module's docstring).
SERVED = False

#: THE LAYOUT (#764's call 4, a sidestep each): the scanner's box's middle
#: (a, b) -- its window toward the store -- and the bagging mat's middle and
#: half-extents (along a, along b), m: the products wait at the counter's
#: left end as one faces it, the scanner in its middle, the mat at its right,
#: each near enough the edge to be worked from 0.40 m off it
#: (`counter.CHECKOUT_GAP`, SimNotes "A checkout at the store").
#: ⚠ THE MAT NEARER THE COUNTER'S FACE (#764's design change M, measured for
#: Ben's call): its middle 0.07 m in, 0.14 m deep, its near edge on the face
#: as before -- 0.10 m in and 0.20 deep, the set-down stood 0.32 m off the
#: counter and the empty hand's way home passed near its edge; so the
#: grader's room into it is 5 cm either way of its middle, not 8.
#: ⚠ THE SCANNER NEARER THE COUNTER'S FACE (#764's design change W, measured
#: for Ben's call): its box's middle 0.15 m in, its window's face 10.85 cm
#: in from the counter's, so a code held 0.17 m off it puts the grip where
#: the carry pose carries it, 0.29-0.34 m ahead of the soles' middle in
#: round 10's timelines. 0.25 m in, the hand went 0.40 m out, where loaded
#: reaches stopped short; 0.06 m in (W'), it was held 0.21 m ahead, and the
#: reach turned the waist 60 deg and swung the code through the field twice
#: (draw 7399: three reads).
SCANNER_AT = (0.15, 0.0)
#: Where the scanner's tag (89) lies (`scanner.tag_face`): FLAT ON ITS TOP
#: (#764's W', the change W makes): on the face, under a window brought
#: nearer, the product carried at the hips stood between it and the colour
#: camera from the scanner's stance -- 0.06 m in, draw 7399's candle hid two
#: of its corners, the look read nothing, and the step taken instead lost
#: the candle.
SCANNER_TAG_ON = "top"
MAT_AT, MAT_HALF = (0.07, -0.45), (0.07, 0.15)
#: The mat's tag (106) on its back corner on the right as one faces it, its
#: plate this far in from both edges, m.
MAT_TAG_IN = 0.01
#: The pair on the counter's face, this far either side of its middle, its
#: plates' middles this far under its top, m: both in the colour camera's
#: picture from 1 m out in front of the middle (25 deg either side; at 0.6
#: they were 32, at its 34 deg edge).
PAIR_B, PAIR_UNDER = 0.45, 0.085
#: THE FRAME AT THE CHECKOUT, its panel's half width, m (#764's design change
#: N, measured for Ben's call): #736's frame (`stock.PANEL`) narrowed from
#: 7.5 cm to 6 cm, so the jaws' 9 cm opening leaves it 1.5 cm either side,
#: not 0.75 -- its thickness, height and strut, its weight, its code and its
#: tag as they are (the tag's 7 cm plate, a film, over its edges). Put in at
#: load (`attach`); the shop shelf's frame is #736's.
FRAME_HALF_WIDTH = 0.030
#: The bodies a job sets out and puts away: the products and the mat.
MAT = "checkout_mat"
PRODUCTS = dict(st.CHECKOUT_BODIES)
BODIES = (*PRODUCTS, MAT)
#: The scanner's body, and its activity's name: the job's target.
SCANNER = "checkout_scanner"
#: The tags it puts up, what a `find` may name where a house has it: the
#: counter's pair, the scanner's and the mat's.
TAGS = (*CHECKOUT_TAG_IDS, *SCANNER_TAG_IDS, *BAG_TAG_IDS)


def to_world(a: float, b: float) -> tuple[float, float]:
  """A point of C in the world: `a` into the counter, `b` to the left."""
  return FACE_X - a, CY - b


def facing() -> float:
  """The heading of one facing the counter, rad: into it, west."""
  return math.pi


def pair_tags() -> list[tuple[int, float, float, float]]:
  """The pair as (tag, x, y, facing), as `home.areas.area_tags` gives an
  area's: on the counter's face, looking out of it, the left one first as one
  faces them."""
  return [(tag, FACE_X, CY - side * PAIR_B, 0.0)
          for tag, side in zip(CHECKOUT_TAG_IDS, (1, -1))]


def mat_tag() -> tuple[float, float]:
  """The mat's tag's middle in C (a, b): on its back corner, right."""
  half = plate_half_extent(TAG_SIZES[BAG_TAG_IDS[0]])
  return (MAT_AT[0] + MAT_HALF[0] - MAT_TAG_IN - half,
          MAT_AT[1] - MAT_HALF[1] + MAT_TAG_IN + half)


def attach_fixtures(spec) -> None:
  """What stays on the counter: the scanner (its tag where `SCANNER_TAG_ON`
  puts it) and the pair on the counter's face, each a film 2 mm off it."""
  sx, sy = to_world(*SCANNER_AT)
  sc.attach_scanner(spec, (sx, sy), 0.0, TOP, name=SCANNER, tag=SCANNER_TAG_IDS[0],
                    tag_size=TAG_SIZES[SCANNER_TAG_IDS[0]], tag_on=SCANNER_TAG_ON)
  import mujoco
  for tag, x, y, face in pair_tags():
    half = plate_half_extent(TAG_SIZES[tag])
    body = spec.worldbody.add_body(name=f"checkout_tag{tag}", pos=[x + 0.002, y, TOP - PAIR_UNDER],
                                   quat=dw._yaw_quat(face))
    body.add_geom(name=f"checkout_tag{tag}", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[0.001, half, half], contype=0, conaffinity=0,
                  material=dw._material(spec, tag))


def attach_mat(spec, name: str = MAT):
  """The bagging mat: a mocap body of films lying on the counter's top at
  its place, its tag on its back corner -- no contact (a film), set out and
  put away with a job's products."""
  import mujoco
  x, y = to_world(*MAT_AT)
  body = spec.worldbody.add_body(name=name, pos=[x, y, TOP], quat=dw._yaw_quat(facing()),
                                 mocap=True)
  # ...in the mat's body x looks into the counter, y to the left of one facing it
  body.add_geom(name=f"{name}_film", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[MAT_HALF[0], MAT_HALF[1], dw.FILM / 2], pos=[0.0, 0.0, dw.FILM / 2],
                contype=0, conaffinity=0, rgba=[0.30, 0.45, 0.32, 1])
  ta, tb = mat_tag()
  half = plate_half_extent(TAG_SIZES[BAG_TAG_IDS[0]])
  body.add_geom(name=f"{name}_tag", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, dw.FILM / 2],
                pos=[ta - MAT_AT[0], tb - MAT_AT[1], 1.5 * dw.FILM], contype=0, conaffinity=0,
                material=dw._material(spec, BAG_TAG_IDS[0]))
  return body


def attach(spec, so=None, parked: bool = True) -> None:
  """The checkout into a world's `spec` (`home_spec`, where `SERVED`): its
  fixtures, the mat and the products where set-out `so` puts them
  (`counter.checkout_set_out`, draw 0 where none is given) at its hidden
  weights and friction -- the mat and the products PUT AWAY
  (`dishware.park_body`) unless `parked` is False, as an offline set-out's
  own world has them out."""
  from pluggybot.evaluation import counter as ct
  so = so if so is not None else ct.checkout_set_out(0)
  attach_fixtures(spec)
  bodies = {MAT: attach_mat(spec)}
  for name, (x, y, yaw) in so.products.items():
    kind = PRODUCTS[name]
    bodies[name] = st.ATTACH[kind](spec, (x, y), yaw, TOP, getattr(so.load, f"{kind}_kg"),
                                   so.load.friction, name=name)
    if kind == "frame":
      panel = spec.geom(f"{name}_panel")
      panel.size = [panel.size[0], FRAME_HALF_WIDTH, panel.size[2]]
  if parked:
    for name, body in bodies.items():
      dw.park_body(body, PARK_AT[name])


def _middles() -> dict:
  """Where each body waits put away, (x, y): under the counter's middle."""
  return {name: (CX, CY) for name in BODIES}


PARK_AT = _middles()


def present(model) -> bool:
  """Whether this world has the checkout, its products and mat put away to
  be set out."""
  import mujoco
  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MAT) >= 0


def _ours(target: str) -> None:
  if target not in TARGETS:
    raise KeyError(target)


def drawn(target: str, k: int) -> st.Load:
  """The products' hidden parameters at draw `k` (`stock.draw`) -- kept as
  `Task.secret` is, never a flag."""
  _ours(target)
  return st.draw(k)


def redraw(model, data, target: str, k: int) -> None:
  """The products' hidden weights and friction at draw `k` set into the
  compiled world, as the store's are (`store.redraw`), the derived constants
  recomputed (`dishware.set_const`, which counts their hold too)."""
  _ours(target)
  load = st.draw(k)
  for name, kind in PRODUCTS.items():
    b = model.body(name).id
    kg = float(getattr(load, f"{kind}_kg"))
    model.body_inertia[b] *= kg / float(model.body_mass[b])
    model.body_mass[b] = kg
    for g in range(int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b])):
      if not dw._is_film(model, g):
        model.geom_friction[g][0] = float(load.friction)
  dw.set_const(model)


def _show_mat(model, live: bool) -> None:
  """The mat's films drawn (group 0) or put away (the parked group): a film
  never collides, live or not (`dishware._switch` would make it solid)."""
  from pluggybot.perception.cull import PARKED_GROUP
  b = model.body(MAT).id
  for g in range(int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b])):
    model.geom_group[g] = 0 if live else PARKED_GROUP


def set_out(model, data, target: str, k: int, kind: str = "checkout") -> None:
  """The checkout set out for an offer drawing `k`: each product where
  set-out k puts it on the counter, and the mat at its place, live and
  still, the hidden parameters drawn (`redraw`)."""
  from pluggybot.evaluation import counter as ct
  _ours(target)
  so = ct.checkout_set_out(k)
  redraw(model, data, target, k)
  for name, (x, y, yaw) in so.products.items():
    b = model.body(name).id
    dw._switch(model, b, True)
    dw._pose(model, data, b, (x, y, TOP), dw._yaw_quat(yaw))
  b = model.body(MAT).id
  _show_mat(model, True)
  mx, my = to_world(*MAT_AT)
  dw._pose(model, data, b, (mx, my, TOP), dw._yaw_quat(facing()))


def put_away(model, data, target: str) -> None:
  """The products and the mat parked again: no job holds the counter."""
  _ours(target)
  dw.park(model, data, {name: PARK_AT[name] for name in PRODUCTS})
  b = model.body(MAT).id
  _show_mat(model, False)
  dw._pose(model, data, b, (*PARK_AT[MAT], dw.PARK_Z))


def away(model, data, target: str) -> bool:
  """Whether the products and the mat are put away where `put_away` puts
  them."""
  _ours(target)
  return dw.parked(model, data, PARK_AT)


def placed_away(model, data, target: str) -> bool:
  """Whether they are placed where `put_away` puts them, whatever their
  geoms: a save's put-away read back by a restart."""
  _ours(target)
  return dw.parked(model, data, PARK_AT, placed=True)


def activity_for(model, data, target: str, k: int = 0):
  """The checkout's activity, named by its target: its scanner
  (`scanner.Scanner`) over the products, its sale begun afresh."""
  _ours(target)
  return sc.Scanner(model, data, PRODUCTS, body=SCANNER, name=target)


def activities(model, data) -> list:
  """The checkout's activity where the world has it, or none."""
  return [activity_for(model, data, COUNTER)] if present(model) else []


#: How near where a product is set out a part of a robot keeps an offer
#: from setting it down, m: the part's bounding sphere this far from the box
#: each product stands in on the counter's top, up to its top (`STOCK_TOP`'s
#: rule, `home.store`): set down where a hand rests, it would come up inside
#: it.
CLEAR_M = 0.05


def in_the_way(model, data, target: str, geoms) -> bool:
  """Whether anything of `geoms` (a robot's) stands where an offer sets the
  products down: a part whose bounding sphere comes within `CLEAR_M` of the
  box each product's set-outs stand in, up to its top. Put away, the
  products touch nothing (`touched_by` reads contacts alone), so its offer
  waits on this too."""
  from pluggybot.evaluation import counter as ct
  _ours(target)
  ids = np.fromiter(geoms, dtype=int)
  if not ids.size:
    return False
  at = data.geom_xpos[ids]
  tall = max(st.CANDLE_H, 2 * st.PANEL[2])
  for (a, b), (da, db), _ in ct.CHECKOUT_SOURCES.values():
    x, y = to_world(a, b)
    off = np.stack([np.maximum(np.abs(at[:, 0] - x) - (da + 0.06), 0.0),
                    np.maximum(np.abs(at[:, 1] - y) - (db + 0.06), 0.0),
                    np.maximum(at[:, 2] - (TOP + tall), 0.0)], axis=1)
    if bool((np.linalg.norm(off, axis=1) <= model.geom_rbound[ids] + CLEAR_M).any()):
      return True
  return False


def touched_by(model, data, target: str, geoms) -> bool:
  """Whether anything of `geoms` (a robot's) touches a product: products a
  hand is on are not set out or put away from under it."""
  from pluggybot.contacts import contact_pairs
  _ours(target)
  own = np.isin(model.geom_bodyid, [model.body(n).id for n in PRODUCTS])
  g = contact_pairs(data)
  if not g.shape[0]:
    return False
  other = np.isin(np.arange(model.ngeom), list(geoms))
  a, b = g[:, 0], g[:, 1]
  return bool(((own[a] & other[b]) | (own[b] & other[a])).any())
