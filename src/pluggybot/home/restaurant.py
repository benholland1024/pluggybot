"""The restaurant's table (issue #560, the table set served): the place a job
lays at the dining room's table 0 (`home.world.SET_TABLE`), its south side,
and its dishware -- a plate, a cup, a fork and the place card
(`activity/dishware.py`) -- compiled into the humanoids' house at load, as
the storeroom's counter is (`home.storeroom`), and PUT AWAY until an offer
sets it out: every free body costs the physics and every geom a ray, and a
world is compiled once.

The table and the place are the offline set-out's (`evaluation.counter.
table_set_out`): a job's draw k sets the pieces out where set-out k does,
each drawn off its own stream, their hidden weights and friction
`dishware.draw(k)`'s -- so the practice's and the job's place are one.
Nothing here is the robot's: it finds the place by the card's tag (93), and
the pieces by theirs (90-92).

The storeroom's members, so the lifecycle sets either out, puts it back
after a restart and keeps an offer off it while a robot touches it
(`home.jobs`); and one the counter has no need of: `put_away`, the dishware
parked again once no job holds the table.

A table cleared (#757, stage 1) adds a second plate, the trash, a tray and
a bin (`activity.clearing`), set out by its kind and put away with the
dishware -- in a world that has them (`attach_clearing`): the served house
(`CLEAR_SERVED`; Ben, 12-07), where they stay put away while its kind is out
of the rotation (`cadence.json`).
"""

from __future__ import annotations

import math

import numpy as np

from pluggybot.activity import clearing as cl
from pluggybot.activity import dishware as dw
from pluggybot.evaluation import counter as ct
from pluggybot.home import world as home

#: The table the place is laid at: the job's target, its own body in the
#: house (so a page's marker for the job stands over it), and a `table`.
TABLE = f"dining_table_{home.SET_TABLE}"
TARGETS = {TABLE: "table"}
#: The dishware's bodies: the pieces and the card.
BODIES = (*dw.PIECES, "place_card")
#: The pieces rest on the table's top, m.
SURFACE_Z = ct.TABLE_H
#: What a table cleared adds (#757, `activity.clearing`): a second plate, the
#: trash, the tray and the bin -- in the served house (`humanoid.world.home_spec`;
#: the docstring), its kind out of the rotation (`cadence.json`: its bar did not
#: hold on the release's code), so they stay put away. Its bodies are in the
#: world's geometry fingerprint (`continuation.fingerprint`): flipping this
#: drops both robots' maps. False takes them out of the served house: an offer
#: of its kind in a world without them is said and sets nothing (`sets_out`).
CLEAR_SERVED = False


def _middles() -> dict:
  """Where each body waits put away, (x, y): under where it is set out --
  a piece's set-outs' middle, the card's place."""
  out = {p: ct.place_to_world(*ct.TABLE_SOURCES[p][0]) for p in dw.PIECES}
  out["place_card"] = ct.place_to_world(ct.CARD_IN, 0.0)
  return out


PARK_AT = _middles()


def _clear_middles() -> dict:
  """Where each of a table cleared's bodies waits put away, (x, y): under
  where its set-outs stand it."""
  def middle(p):
    x, y = ct.CLEAR_SOURCES[p][0]
    under = ct.CLEAR_ON.get(p)
    if under is not None:
      x, y = x + ct.CLEAR_SOURCES[under][0][0], y + ct.CLEAR_SOURCES[under][0][1]
    return x, y
  out = {p: ct.place_to_world(*middle(p)) for p in cl.PIECES}
  out["tray"] = ct.place_to_world(*ct.CLEAR_TRAY[0])
  out["bin"] = ct.place_to_world(*ct.CLEAR_BIN[0])
  return out


CLEAR_PARK_AT = _clear_middles()


def attach(spec, draw: int = 0) -> None:
  """The dishware into a world's `spec`, put away (`dishware.park_spec`):
  the pieces at draw `draw`'s weights and friction -- what an offer draws
  afresh into the compiled world (`redraw`) -- the card a mocap body the
  job moves."""
  so = ct.table_set_out(draw)
  dw.attach_card(spec, so.card[:2], so.card[2], SURFACE_Z, mocap=True)
  for name, (x, y, yaw) in so.pieces.items():
    dw.ATTACH[name](spec, (x, y), yaw, SURFACE_Z, getattr(so.load, f"{name}_kg"),
                    so.load.friction)
  dw.park_spec(spec, BODIES, PARK_AT)


def attach_clearing(spec, draw: int = 0) -> None:
  """What a table cleared adds into a world's `spec`, put away
  (`dishware.park_body`, by the bodies themselves: a house with a robot in
  it finds none added after it by name until it is compiled): the second
  plate and the trash at draw `draw`'s weights and friction, the tray and
  the bin -- each where a clear's set-out puts it, then parked."""
  so = ct.clear_set_out(draw)
  bodies = {}
  for name in cl.PIECES:
    x, y, yaw = so.pieces[name]
    bodies[name] = cl.attach_piece(spec, name, (x, y), yaw, so.heights[name], so.clear_load)
  x, y, yaw = so.containers["tray"]
  bodies["tray"] = cl.attach_tray(spec, (x, y), yaw, SURFACE_Z)
  x, y, yaw = so.containers["bin"]
  bodies["bin"] = cl.attach_bin(spec, (x, y), yaw)
  for name, body in bodies.items():
    dw.park_body(body, CLEAR_PARK_AT[name])


def present(model) -> bool:
  """Whether this world has the place's dishware, put away to be set out
  (the set-out's own world has its pieces fixed in place, no card to move)."""
  try:
    return int(model.body("place_card").mocapid[0]) >= 0
  except KeyError:
    return False


def clearing_present(model) -> bool:
  """Whether this world has what a table cleared adds, put away to be set
  out (`attach_clearing`; the set-out's own world has it fixed)."""
  try:
    return int(model.body("tray").mocapid[0]) >= 0 and present(model)
  except KeyError:
    return False


def _bodies(model) -> tuple[str, ...]:
  """The bodies an offer at the table sets out and the sweep puts away: the
  dishware's, and a table cleared's where the world has them."""
  return (*BODIES, *cl.BODIES) if clearing_present(model) else BODIES


def _park_at(model) -> dict:
  return {**PARK_AT, **CLEAR_PARK_AT} if clearing_present(model) else PARK_AT


def drawn(target: str, k: int) -> dw.Load:
  """The place's hidden parameters at draw `k` (`dishware.draw`): the truth
  an offer sets into the world, kept as `Task.secret` is, never a flag."""
  _ours(target)
  return dw.draw(k)


def _ours(target: str) -> None:
  if target not in TARGETS:
    raise KeyError(target)


def redraw(model, data, target: str, k: int) -> None:
  """The pieces' hidden weights and friction at draw `k` set into the
  compiled world -- each piece's mass and its inertia (its shape's, scaled),
  every solid geom of it the drawn friction (a tag's film meets nothing) --
  the derived constants recomputed (`dishware.set_const`, which keeps the
  world's pinned statistic and the put-away's hold)."""
  _ours(target)
  load = dw.draw(k)
  for p in dw.PIECES:
    _weigh(model, p, float(getattr(load, f"{p}_kg")), float(load.friction))
  # ...and what a table cleared adds, where the world has it (#757): drawn
  # whatever the kind, off a stream of its own, so the dishware's are as ever
  if clearing_present(model):
    more = cl.draw(k)
    for p in cl.PIECES:
      _weigh(model, p, float(getattr(more, f"{p}_kg")), float(more.friction))
  dw.set_const(model)


def _weigh(model, piece: str, kg: float, friction: float) -> None:
  """A piece's drawn mass and its inertia (its shape's, scaled), and every
  solid geom of it the drawn friction (a tag's film meets nothing)."""
  b = model.body(piece).id
  model.body_inertia[b] *= kg / float(model.body_mass[b])
  model.body_mass[b] = kg
  for g in range(int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b])):
    if not dw._is_film(model, g):
      model.geom_friction[g][0] = friction


#: Each kind's set-out of the place: its pieces beside it on the table, on
#: the pass (#682's stage C, easy mode; `counter.pass_set_out`) or on the
#: kitchen's shelf (its full task; `counter.shelf_set_out`), the card at the
#: table each way -- or the place after a meal, with what it left and the
#: tray and the bin it is cleared into (#757; `counter.clear_set_out`, in a
#: world that has them: `attach_clearing`).
SET_OUTS = {"set_table": ct.table_set_out, "set_table_pass": ct.pass_set_out,
            "set_table_shelf": ct.shelf_set_out, "clear_table": ct.clear_set_out}


def sets_out(model, kind: str) -> bool:
  """Whether this world has what an offer of `kind` sets out at the table:
  the dishware, and for a table cleared its tray, bin and pieces too
  (`attach_clearing`), which a world compiled without them lacks."""
  return present(model) and (SET_OUTS.get(kind) is not ct.clear_set_out
                             or clearing_present(model))


def set_out(model, data, target: str, k: int, kind: str = "set_table") -> None:
  """The place set out for an offer of `kind` drawing `k`: every piece where
  that kind's set-out k puts it (`SET_OUTS`) and the card at its place, live
  and still, their hidden parameters drawn (`redraw`) -- a table cleared's
  pieces, tray and bin too."""
  _ours(target)
  # ...refused before anything is drawn into the world
  if SET_OUTS[kind] is ct.clear_set_out and not clearing_present(model):
    raise KeyError(f"this world has no tray or bin to clear {target} into")
  so = SET_OUTS[kind](k)
  redraw(model, data, target, k)
  if isinstance(so, ct.ClearSetOut):
    dw.place(model, data, {p: so.pieces[p] for p in dw.PIECES}, so.card, SURFACE_Z)
    cl.place(model, data, {p: so.pieces[p] for p in cl.PIECES}, so.containers, SURFACE_Z,
             heights=so.heights)
    return
  # ...and any other kind puts away what a table cleared left out: the
  # producer offers on the step the table comes free, before the sweep puts
  # anything away, and the tray stood where the fork is laid (#757's review)
  if clearing_present(model) and not dw.parked(model, data, CLEAR_PARK_AT):
    dw.park(model, data, CLEAR_PARK_AT)
  dw.place(model, data, so.pieces, so.card, SURFACE_Z, piece_z=so.surface)


def put_away(model, data, target: str) -> None:
  """The dishware parked again -- a table cleared's things with it, where
  the world has them: no job holds the table."""
  _ours(target)
  dw.park(model, data, _park_at(model))


def away(model, data, target: str) -> bool:
  """Whether the dishware (and a table cleared's things) is put away where
  `put_away` puts it."""
  _ours(target)
  return dw.parked(model, data, _park_at(model))


def placed_away(model, data, target: str) -> bool:
  """Whether the dishware is placed where `put_away` puts it, whatever its
  geoms: a save's put-away read back by a restart, whose set-out of the open
  offer switched them live (`HubLifecycle.set_out_unseen`)."""
  _ours(target)
  return dw.parked(model, data, _park_at(model), placed=True)


def activity_for(model, data, target: str, k: int):
  """The place's activity over draw `k`, named by its table: its pieces'
  state machine (`dishware.Dishware`)."""
  _ours(target)
  return dw.Dishware(model, data, dw.draw(k), SURFACE_Z, name=target)


def activities(model, data) -> list:
  """The place's activity where the world has its dishware, or none."""
  return [activity_for(model, data, TABLE, 0)] if present(model) else []


#: How near where an offer sets a piece or the card down a part of a robot
#: keeps the offer off, m: the part's bounding sphere (`model.geom_rbound`)
#: and the piece's (`_spots`) this far apart. Put away, the dishware touches
#: nothing, so an offer would set a piece into a hand left on the pass's
#: counter or the kitchen shelf's board, and the card -- a mocap body -- into
#: whatever stood at the table.
CLEAR_M = 0.05


def _spots(model) -> list[tuple[np.ndarray, float]]:
  """Where an offer of any of the table's kinds sets a piece or the card
  down -- its body's origin there, (x, y, z) -- and how far round it the
  thing reaches, its body's bounding radius and its draw's spread: every
  kind's, since what stands in the way is asked before a kind is picked."""
  def radius(body: str) -> float:
    b = model.body(body).id
    first, n = int(model.body_geomadr[b]), int(model.body_geomnum[b])
    return max(float(np.linalg.norm(model.geom_pos[g]) + model.geom_rbound[g])
               for g in range(first, first + n))
  out = []
  sets = [(ct.TABLE_SOURCES, ct.place_to_world, SURFACE_Z),
          (ct.PASS_SOURCES, ct.pass_to_world, ct.PASS_H),
          (ct.SHELF_SOURCES, ct.shelf_to_world, ct.SHELF_H)]
  if clearing_present(model):
    sets.append((ct.CLEAR_SOURCES, ct.place_to_world, SURFACE_Z))
  for sources, to_world, z in sets:
    for piece, ((x, y), (dx, dy), _) in sources.items():
      # ...a piece set out on another (`CLEAR_ON`) is an offset from that
      # one's middle, and drawn within both's spread
      under = ct.CLEAR_ON.get(piece) if sources is ct.CLEAR_SOURCES else None
      if under is not None:
        (ux, uy), (udx, udy), _ = sources[under]
        x, y, dx, dy = x + ux, y + uy, dx + udx, dy + udy
      out.append((np.array([*to_world(x, y), z]), radius(piece) + float(np.hypot(dx, dy))))
  out.append((np.array([*ct.place_to_world(ct.CARD_IN, 0.0), SURFACE_Z]), radius("place_card")))
  return out


def _boxes() -> list[tuple[np.ndarray, float, np.ndarray, float, float]]:
  """Where a table cleared's tray and bin stand, as boxes (`in_the_way`'s):
  each one's middle (x, y), its turn, its half-extents across the floor
  grown by its draw's spread, and the heights its walls span, m."""
  out = []
  for (xy, spread), inside, wall, z0, top in (
      (ct.CLEAR_TRAY, cl.TRAY_IN, cl.TRAY_WALL, SURFACE_Z, SURFACE_Z + cl.TRAY_FLOOR + cl.TRAY_RIM),
      (ct.CLEAR_BIN, cl.BIN_IN, cl.BIN_WALL, 0.0, cl.BIN_H)):
    half = np.array([inside[0] + wall + spread[0], inside[1] + wall + spread[1]])
    out.append((np.array(ct.place_to_world(*xy)), math.pi / 2, half, z0, top))
  return out


def in_the_way(model, data, target: str, geoms) -> bool:
  """Whether anything of `geoms` (a robot's) stands where an offer at the
  table, of any of its kinds, sets a piece or the card down: a part whose
  bounding sphere comes within `CLEAR_M` of the thing's there (`_spots`) --
  or, where the world has a table cleared's things, of the box its tray or
  its bin stands in (`_boxes`: a mocap body set down where a robot stands
  would come up inside it, as the shop's cart). The offer waits on it
  (`HubLifecycle._unoffered_props`); the put-away never does, which takes a
  thing off a robot, never onto one."""
  _ours(target)
  ids = np.fromiter(geoms, dtype=int)
  if not ids.size:
    return False
  at, reach = data.geom_xpos[ids], model.geom_rbound[ids]
  if any(bool((np.linalg.norm(at - c, axis=1) <= reach + r + CLEAR_M).any())
         for c, r in _spots(model)):
    return True
  if not clearing_present(model):
    return False
  for middle, yaw, half, z0, top in _boxes():
    rel = at[:, :2] - middle
    along = rel @ np.array([math.cos(yaw), math.sin(yaw)])
    across = rel @ np.array([-math.sin(yaw), math.cos(yaw)])
    off = np.stack([np.maximum(np.abs(along) - half[0], 0.0),
                    np.maximum(np.abs(across) - half[1], 0.0),
                    np.maximum(np.maximum(z0 - at[:, 2], at[:, 2] - top), 0.0)], axis=1)
    if bool((np.linalg.norm(off, axis=1) <= reach + CLEAR_M).any()):
      return True
  return False


def touched_by(model, data, target: str, geoms) -> bool:
  """Whether anything of `geoms` (a robot's) touches a piece or the card --
  or a table cleared's things, where the world has them: dishware a hand is
  on is no target for an offer, which would set it out from under the hand,
  and is not put away from under it."""
  from pluggybot.contacts import contact_pairs
  _ours(target)
  own = np.isin(model.geom_bodyid, [model.body(n).id for n in _bodies(model)])
  g = contact_pairs(data)
  if not g.shape[0]:
    return False
  other = np.isin(np.arange(model.ngeom), list(geoms))
  a, b = g[:, 0], g[:, 1]
  return bool(((own[a] & other[b]) | (own[b] & other[a])).any())
