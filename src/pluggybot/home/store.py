"""The store's back shelf (issue #736, #560's first store task: stocking a
shelf, easy mode): where its slots' labels are on the shop's shelf
(`home.world`'s `shop_shelf`), where the cart stands beside them, and the
stock -- a candle, a desk frame, the cart and the labels (`activity/stock.py`)
-- put into a world's spec PUT AWAY until a job sets it out, as the
restaurant's dishware is (`home.restaurant`): every free body costs the
physics and every geom a ray, and a world is compiled once.

IN THE SERVED HOUSE SINCE ITS JOB IS OFFERED (#736's stage 1; Ben, 11-30):
`humanoid.world.home_spec` calls `attach` where `SERVED`. Its bodies moved
the served world's geometry fingerprint (`continuation.fingerprint`: both
robots' maps and bodies were dropped at the deploy that brought it) and the
scenes the site vendors (`telemetry.scene`). The offline check
(`evaluation.counter.stock_set_out`) puts it into a world of its own. So
are the loading zone's rack's tags (`LOADING`), since the shelf stocked from
the cart standing there is offered (#761's stage 1; Ben, 12-07).

The shelf's own frame here, S: from the middle of its boards' front edge on
the floor, `s` along it to the right as one faces it and `d` out of its
front toward the aisle. Nothing here is the robot's: it finds the slots by
their labels (79-84) and the products by theirs (76, 77).

The store's members (`home.jobs`): a lifecycle sets it out for an
offer, puts it back after a restart and keeps an offer off it while a
robot touches it -- in a world that has it (`present`): `stock_shelf`'s
and `stock_shelf_far`'s (`economy.tasks`), one at a time on its one shelf.
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity import dishware as dw
from pluggybot.activity import stock as st
from pluggybot.home import world as home
from pluggybot.perception.tags import LOADING_TAG_IDS

#: The shelf the job stocks (`home.world.SHELVES`), and its entry: its
#: middle, its length and depth, m, and its turn (its front faces its
#: frame's +y turned by it).
SHELF = "shop_shelf"
_ENTRY = next(s for s in home.SHELVES if s[0] == SHELF)
SHELF_XY, SHELF_LEN, SHELF_DEPTH, SHELF_YAW = (_ENTRY[1], _ENTRY[2]), _ENTRY[3], _ENTRY[4], _ENTRY[5]
#: The job's target: the shelf's own body, and a `shelf`.
TARGETS = {SHELF: "shelf"}
#: ...and whether a served house has it (`home.jobs.targets`, `home_spec`):
#: since its job is offered (this module's docstring). False takes the
#: stock out of the house and its job off every producer.
SERVED = True
#: The slots, along the shelf: the middle one this far to the right of the
#: shelf's middle, m, and the others this far either side of it -- three a
#: board, each label at its slot's middle (#736's call 3), the products 7-8
#: cm wide.
SLOTS_AT, SLOT_GAP = 0.40, 0.25
#: The cart (#736's call 4, easy mode): its middle this far along (to the
#: left of the slots), its back this far out of the shelf's front, m -- at
#: the shelf beside the slots, a sidestep a product.
CART_AT, CART_BACK_GAP = -0.45, 0.02


def axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The shelf's frame S in the world, off its drawing: its origin (x, y),
  the way out of its front, and the way to the right as one faces it."""
  out = np.array([-math.sin(SHELF_YAW), math.cos(SHELF_YAW)])
  right = np.array([-out[1], out[0]])
  return np.array(SHELF_XY) + out * SHELF_DEPTH / 2, out, right


def to_world(s: float, d: float) -> tuple[float, float]:
  """A point of S in the world: `s` along to the right, `d` out of the front."""
  origin, out, right = axes()
  x, y = origin + s * right + d * out
  return float(x), float(y)


def facing_in() -> float:
  """The heading of one facing the shelf, rad: into it."""
  _, out, _ = axes()
  return math.atan2(-out[1], -out[0])


def board_top(board: int) -> float:
  """A board's top over the floor, m."""
  return home.SHELF_BOARDS_Z[board] + home.SHELF_T / 2


def label_along(label: int) -> float:
  """A label's middle along the shelf, `s`, m: left to right as one faces it."""
  k = st.LABEL_IDS.index(label) % 3
  return SLOTS_AT + (k - 1) * SLOT_GAP


def label_places() -> dict[int, tuple[float, float]]:
  """Each label in the labels' body (`stock.attach_labels`): (its middle
  along the body's y, its top), the body standing at S's origin facing in --
  its y the left hand's way, so a label `s` to the right is at -s."""
  return {i: (-label_along(i), board_top(st.BOARD_OF[i])) for i in st.LABEL_IDS}


def cart_place() -> tuple[float, float, float]:
  """The cart's middle (x, y) and its turn: facing in, its x out of the shelf."""
  x, y = to_world(CART_AT, CART_BACK_GAP + st.CART_HALF[0])
  return x, y, facing_in()


def labels_place() -> tuple[float, float, float]:
  """The labels' body (x, y) and its turn: at S's origin, facing in."""
  x, y = to_world(0.0, 0.0)
  return x, y, facing_in()


# ---- the loading zone (#761: the shelf stocked from it, easy mode) -------------------
#: The rack in the loading zone (`home.world.SHELVES`) the cart stands in front
#: of, and its entry, as `SHELF`'s. Its frame L as S is the shelf's: from the
#: middle of its boards' front edge on the floor, `s` along it to the right as
#: one faces it and `d` out of its front.
RACK = "loading_rack"
_RACK = next(s for s in home.SHELVES if s[0] == RACK)
RACK_XY, RACK_LEN, RACK_DEPTH, RACK_YAW = (_RACK[1], _RACK[2]), _RACK[3], _RACK[4], _RACK[5]
#: #736's cart in the loading zone (Ben's default of 11-30 on #761): its middle
#: this far along the rack (to the right as one faces it), its back this far
#: out of the rack's front, m -- where #761's stage 0 flew it (C2c, 11-26).
LOADING_AT, LOADING_GAP = 0.34, 1.2


def rack_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The rack's frame L in the world, as `axes` gives the shelf's."""
  out = np.array([-math.sin(RACK_YAW), math.cos(RACK_YAW)])
  right = np.array([-out[1], out[0]])
  return np.array(RACK_XY) + out * RACK_DEPTH / 2, out, right


def rack_to_world(s: float, d: float) -> tuple[float, float]:
  """A point of L in the world: `s` along to the right, `d` out of the front."""
  origin, out, right = rack_axes()
  x, y = origin + s * right + d * out
  return float(x), float(y)


def facing_rack() -> float:
  """The heading of one facing the rack, rad: into it."""
  _, out, _ = rack_axes()
  return math.atan2(-out[1], -out[0])


def loading_cart_place() -> tuple[float, float, float]:
  """The cart's middle (x, y) and its turn in the loading zone: turned as
  one facing the rack, as `cart_place` turns it at the shelf."""
  x, y = rack_to_world(LOADING_AT, LOADING_GAP + st.CART_HALF[0])
  return x, y, facing_rack()


#: The pair of tags marking where the products wait (#761, Ben's default 5):
#: 85 on the left and 86 on the right as one faces the rack, on its back's
#: face between its two highest boards, at the areas' height
#: (`home.areas.NEW_TAG_Z`) and spacing (`PAIR_HALF_M` either side of the
#: cart's middle).
LOADING_TAGS = LOADING_TAG_IDS
#: ...and whether a SERVED house has them, and so the loading zone's job:
#: since it is offered (the docstring). Put into a world here alone
#: (`attach_loading`), they are in its geometry's fingerprint: flipping this
#: drops both robots' maps. False takes them out of the served house, and the
#: far kind's cadence row goes with them: an offer of it in a world without
#: them is said and sets nothing (`sets_out`).
LOADING = True


def loading_tags() -> list[tuple[int, float, float, float]]:
  """The pair as (tag, x, y, facing), as `home.areas.area_tags` gives an
  area's: each on the rack's back's face, looking out of the rack, the left
  one first as one faces them."""
  from pluggybot.home.areas import PAIR_HALF_M
  d = -RACK_DEPTH + home.SHELF_T                 # the back's face: its thickness in from the wall
  facing = facing_rack() + math.pi
  return [(tag, *rack_to_world(LOADING_AT + side * PAIR_HALF_M, d), facing)
          for tag, side in zip(LOADING_TAGS, (-1, 1))]


def attach_loading(spec) -> None:
  """The loading zone's tags into a world's `spec`, each a film 2 mm off the
  rack's back as an area's tag is off its wall (`home.areas.area_tags_xml`)."""
  import mujoco
  from pluggybot.home.areas import NEW_TAG_Z
  from pluggybot.perception.tags import AREA_TAG_SIZE, plate_half_extent
  half = plate_half_extent(AREA_TAG_SIZE)
  for tag, x, y, facing in loading_tags():
    body = spec.worldbody.add_body(
      name=f"loading_tag{tag}", pos=[x + 0.002 * math.cos(facing), y + 0.002 * math.sin(facing),
                                     NEW_TAG_Z], quat=dw._yaw_quat(facing))
    body.add_geom(name=f"loading_tag{tag}", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[0.001, half, half], contype=0, conaffinity=0,
                  material=dw._material(spec, tag))


def loading_present(model) -> bool:
  """Whether this world has the loading zone's tags, and so its job's cart."""
  import mujoco
  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"loading_tag{LOADING_TAGS[0]}") >= 0


def attach(spec, so, parked: bool = True) -> None:
  """The stock into a world's `spec`: the cart, the labels and each product
  where the set-out `so` (`counter.stock_set_out`) puts it, at its hidden
  weights and friction -- PUT AWAY (`dishware.park_spec`) unless `parked`
  is False, as an offline set-out's own world has it out (its cart where
  the set-out stands it, `so.cart`: the shelf's, or the loading zone's)."""
  cx, cy, cyaw = so.cart or cart_place()
  lx, ly, lyaw = labels_place()
  bodies = {st.CART: st.attach_cart(spec, (cx, cy), cyaw),
            st.LABELS: st.attach_labels(spec, (lx, ly), lyaw, label_places())}
  for name, (x, y, yaw) in so.products.items():
    bodies[name] = st.ATTACH[name](spec, (x, y), yaw, st.CART_TOP,
                                   getattr(so.load, f"{name}_kg"), so.load.friction)
  if parked:
    # ...by the bodies themselves: a house with a robot in it finds none of
    # them by name until it is compiled (`dishware.park_body`)
    for name, body in bodies.items():
      dw.park_body(body, PARK_AT[name])


def _middles() -> dict:
  """Where each body waits put away, (x, y): under the cart's middle."""
  x, y, _ = cart_place()
  return {name: (x, y) for name in st.BODIES}


PARK_AT = _middles()


def present(model) -> bool:
  """Whether this world has the stock, put away to be set out."""
  try:
    return int(model.body(st.CART).mocapid[0]) >= 0
  except KeyError:
    return False


def _ours(target: str) -> None:
  if target not in TARGETS:
    raise KeyError(target)


def drawn(target: str, k: int) -> st.Load:
  """The stock's hidden parameters at draw `k` (`stock.draw`) -- kept as
  `Task.secret` is, never a flag -- with the labels set-out k names."""
  from dataclasses import replace
  _ours(target)
  return replace(st.draw(k), slots=tuple(sorted(labels(k).items())))


def words(target: str, k: int) -> dict[str, int]:
  """What an offer at draw `k` names (`home.jobs.words`): its labels."""
  _ours(target)
  return labels(k)


def labels(k: int) -> dict[str, int]:
  """Which label each product goes over at draw `k`, as its offer says it
  (`{candle}`, `{frame}`): set-out k's."""
  from pluggybot.evaluation import counter as ct
  return dict(ct.stock_set_out(k).slots)


def redraw(model, data, target: str, k: int) -> None:
  """The products' hidden weights and friction at draw `k` set into the
  compiled world -- each one's mass and inertia (its shape's, scaled), every
  solid geom of it the drawn friction -- the derived constants recomputed
  (`dishware.set_const`, which counts the products' hold too)."""
  _ours(target)
  load = st.draw(k)
  for p in st.PRODUCTS:
    b = model.body(p).id
    kg = float(getattr(load, f"{p}_kg"))
    model.body_inertia[b] *= kg / float(model.body_mass[b])
    model.body_mass[b] = kg
    for g in range(int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b])):
      if not dw._is_film(model, g):
        model.geom_friction[g][0] = float(load.friction)
  dw.set_const(model)


def set_outs() -> dict:
  """Each kind's set-out of the stock: its cart at the shelf beside the
  slots (#736's, `counter.stock_set_out`), or in the loading zone in front
  of its rack (#761's, `counter.loading_set_out`) -- the labels at the shelf
  either way."""
  from pluggybot.evaluation import counter as ct
  return {"stock_shelf": ct.stock_set_out, "stock_shelf_far": ct.loading_set_out}


def sets_out(model, kind: str) -> bool:
  """Whether this world has what an offer of `kind` sets out: the stock, and
  for the far kind the loading zone's tags its cart is found by
  (`attach_loading`), which a world compiled without them lacks."""
  from pluggybot.evaluation import counter as ct
  return present(model) and (set_outs().get(kind) is not ct.loading_set_out
                             or loading_present(model))


def set_out(model, data, target: str, k: int, kind: str = "stock_shelf") -> None:
  """The stock set out for an offer of `kind` drawing `k`: the products
  where that kind's set-out k puts them on the cart, the cart where it
  stands it (`set_outs`) and the labels at the shelf, live and still, the
  hidden parameters drawn (`redraw`)."""
  _ours(target)
  so = set_outs()[kind](k)
  redraw(model, data, target, k)
  st.place(model, data, so.products, so.cart or cart_place(), labels_place())


def put_away(model, data, target: str) -> None:
  """The stock parked again: no job holds the shelf."""
  _ours(target)
  dw.park(model, data, PARK_AT)


def away(model, data, target: str) -> bool:
  """Whether the stock is put away where `put_away` puts it."""
  _ours(target)
  return dw.parked(model, data, PARK_AT)


def placed_away(model, data, target: str) -> bool:
  """Whether the stock is placed where `put_away` puts it, whatever its
  geoms: a save's put-away read back by a restart, whose set-out of the open
  offer switched them live (`HubLifecycle.set_out_unseen`)."""
  _ours(target)
  return dw.parked(model, data, PARK_AT, placed=True)


def activity_for(model, data, target: str, k: int):
  """The stock's activity over draw `k`, named by its shelf
  (`stock.Stock`), its slots set-out k's."""
  from pluggybot.evaluation import counter as ct
  _ours(target)
  return st.Stock(model, data, st.draw(k), ct.stock_set_out(k).slots, name=target)


def activities(model, data) -> list:
  """The stock's activity where the world has it, or none."""
  return [activity_for(model, data, SHELF, 0)] if present(model) else []


#: How near the cart's footprint a part of a robot keeps an offer from
#: setting it down, m: the part's bounding sphere (`model.geom_rbound`: the
#: humanoid's torso's is 0.23 m, a shank's 0.16) this far from the box the
#: cart and its stock stand in. The cart stands on the aisle's floor, and set
#: down where a robot stands it would come up inside it.
CLEAR_M = 0.05
#: That box's top, m: the tallest product's (the frame's panel, 0.115 m) on
#: the cart's top. Up to the cart's top alone, a hand held over the cart was
#: let through, and the stock set out round it (the offering's review, round 3).
STOCK_TOP = st.CART_TOP + max(st.CANDLE_H, 2 * st.PANEL[2])


def in_the_way(model, data, target: str, geoms) -> bool:
  """Whether anything of `geoms` (a robot's) stands where an offer at
  `target` sets the stock down: a part whose bounding sphere comes within
  `CLEAR_M` of the box the cart stands in, its footprint up to the top of
  its stock (`STOCK_TOP`). Put
  away, the cart touches nothing (`touched_by` reads contacts alone), so its
  offer waits on this too (`HubLifecycle._unoffered_props`) -- its put-away
  never does, which takes it off a robot, never onto one."""
  _ours(target)
  ids = np.fromiter(geoms, dtype=int)
  if not ids.size:
    return False
  at = data.geom_xpos[ids]
  # ...every kind's cart at once, as the table's spots are (`restaurant.
  # in_the_way`): asked before a kind is picked -- the loading zone's where
  # this world has it (`loading_present`)
  for x, y, yaw in (cart_place(), *((loading_cart_place(),) if loading_present(model) else ())):
    rel = at[:, :2] - (x, y)
    along = rel @ np.array([math.cos(yaw), math.sin(yaw)])
    across = rel @ np.array([-math.sin(yaw), math.cos(yaw)])
    off = np.stack([np.maximum(np.abs(along) - st.CART_HALF[0], 0.0),
                    np.maximum(np.abs(across) - st.CART_HALF[1], 0.0),
                    np.maximum(at[:, 2] - STOCK_TOP, 0.0)], axis=1)
    if bool((np.linalg.norm(off, axis=1) <= model.geom_rbound[ids] + CLEAR_M).any()):
      return True
  return False


def touched_by(model, data, target: str, geoms) -> bool:
  """Whether anything of `geoms` (a robot's) touches a product or the cart:
  stock a hand is on is not set out or put away from under it."""
  from pluggybot.contacts import contact_pairs
  _ours(target)
  own = np.isin(model.geom_bodyid, [model.body(n).id for n in st.BODIES])
  g = contact_pairs(data)
  if not g.shape[0]:
    return False
  other = np.isin(np.arange(model.ngeom), list(geoms))
  a, b = g[:, 0], g[:, 1]
  return bool(((own[a] & other[b]) | (own[b] & other[a])).any())
