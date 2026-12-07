"""A table cleared (issue #757, #560's bussing task, stage 1): what a meal
leaves at the restaurant's place beside its dishware (`activity.dishware`:
the plate, the cup and the fork) -- a second plate and the trash -- and the
two things they are cleared into: a tray on the table for the dishes and a
bin on the floor for the trash. Live only while a job sets them out, as the
dishware is (whose put-away this uses): compiled PUT AWAY
(`dishware.park_body`) -- under the floor, contacts off, a piece's weight
held, in the geom group no sensor casts against and no camera draws -- and
set out by an offer (`place`).

Each is a few primitives the hands and the cameras already handle (#757's
table of pieces, measured on 11-26):

  plate_2  the table set's plate (`dishware.attach_plate`), its tag 94
  can      a drink can: a cylinder 66 mm across and 115 tall, taken as the
           cup is, its tag on its top
  napkin   a crumpled napkin: a box 50 x 50 mm and 40 tall, taken with the
           fingers straight down, its tag on its top (97 is kept for the
           folded napkin, a round of its own)
  tray     an open box on the table, its rim 30 mm over its floor, its tag
           on its floor's middle: a mocap body a job sets out and puts away
  bin      an open box on the floor, 450 mm tall, its tag on the side that
           faces the place: a mocap body too

THE HIDDEN PARAMETERS (`Load`, drawn by `draw`): what each piece weighs and
how it slides. ⚠ THE TRUTH IS KEPT AS `Task.secret` IS: never in the
robot's context.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pluggybot.activity import dishware as dw
from pluggybot.perception.tags import CLEAR_TAG_SIZES, plate_half_extent

#: The pieces a meal leaves beside the dishware, and the two containers.
PIECES = ("plate_2", "can", "napkin")
CONTAINERS = ("tray", "bin")
BODIES = (*PIECES, *CONTAINERS)
#: The pieces by where they go: the dishes into the tray, the trash into the
#: bin -- the dishware's three and the second plate, and the can and napkin.
DISHES = (*dw.PIECES, "plate_2")
TRASH = ("can", "napkin")
TAG_OF = {"plate_2": 94, "can": 95, "napkin": 96, "tray": 98, "bin": 99}
TAG_SIZE = {name: CLEAR_TAG_SIZES[tag] for name, tag in TAG_OF.items()}

#: THE CAN: its radius and height, m: taken across its body, 66 mm of the
#: jaws' 90, as the cup's 70 are.
CAN_R, CAN_H = 0.033, 0.115
#: THE CRUMPLED NAPKIN: its half-extents, m.
NAPKIN = (0.025, 0.025, 0.020)
#: THE TRAY: its inside's half-extents -- along its frame's x, into the table,
#: and its y, across -- its walls' and its floor's thickness, and its RIM, how
#: far its walls stand over its floor's top, m (Ben's call 1 on #757: a 3 cm
#: rim). ⚠ 0.34 m deep and 0.28 across inside: two plates stacked (0.18
#: across) and, on its floor beside them, the cup (0.07) and the fork (0.18
#: long) end to end -- a dish resting on the stack is 33 mm up, over the rim
#: (#757's criterion 1, `challenge.clear`) -- with room for where a put-down
#: lands: 0.30 deep, a fork set down 2 cm further in than aimed rested its
#: head on the far rim and fell 2.3 cm as it was let go (a drop).
TRAY_IN = (0.17, 0.14)
TRAY_WALL, TRAY_FLOOR, TRAY_RIM = 0.010, 0.006, 0.030
#: THE BIN: its inside's half-extents, its walls' and its floor's thickness,
#: and its height, m; its tag's middle this high up its side, m.
BIN_IN = (0.14, 0.14)
BIN_WALL, BIN_FLOOR, BIN_H = 0.010, 0.010, 0.45
BIN_TAG_Z = 0.30
FILM = dw.FILM


@dataclass(frozen=True)
class Load:
  """One job's hidden parameters: what each piece a meal left beside the
  dishware weighs (kg) and its sliding friction (the dishware's own are its
  `dishware.Load`)."""

  plate_2_kg: float = 0.35
  can_kg: float = 0.08
  napkin_kg: float = 0.010
  friction: float = 0.7


#: The ranges `draw` draws from: the plate's as the dishware's, an empty can
#: to one a third full, a napkin's few grams.
RANGES = {"plate_2_kg": (0.25, 0.50), "can_kg": (0.03, 0.15), "napkin_kg": (0.005, 0.015),
          "friction": (0.5, 0.9)}
#: `draw(k)`'s stream is this and k: a stream of its own, never the set-out's
#: nor the dishware's (`dishware.draw`).
DRAW_SEED = 7571


def draw(seed: int) -> Load:
  """Job `seed`'s hidden parameters (seeded): drawn from `RANGES`."""
  if seed < 0:
    raise ValueError(f"a job's seed is a whole number from 0, not {seed}")
  rng = np.random.default_rng((DRAW_SEED, seed))
  return Load(**{n: float(rng.uniform(*r)) for n, r in RANGES.items()})


def attach_can(spec, at, yaw: float, z: float, kg: float, friction: float,
               tags: bool = True, name: str = "can"):
  """The can standing at `at` (x, y) on the surface `z` up, its tag on its
  top."""
  import mujoco
  body = dw._free(spec, name, at, yaw, z)
  body.add_geom(name=f"{name}_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[CAN_R, CAN_H / 2, 0], pos=[0, 0, CAN_H / 2], mass=float(kg),
                friction=[float(friction), 0.005, 0.0001], rgba=[0.75, 0.15, 0.15, 1])
  dw._film(body, f"{name}_tag", TAG_OF["can"], TAG_SIZE["can"], CAN_H, spec, tags)
  return body


def attach_napkin(spec, at, yaw: float, z: float, kg: float, friction: float,
                  tags: bool = True, name: str = "napkin"):
  """The crumpled napkin resting at `at` (x, y) on the surface `z` up, its tag
  on its top."""
  import mujoco
  body = dw._free(spec, name, at, yaw, z)
  body.add_geom(name=f"{name}_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(NAPKIN),
                pos=[0, 0, NAPKIN[2]], mass=float(kg),
                friction=[float(friction), 0.005, 0.0001], rgba=[0.92, 0.92, 0.90, 1])
  dw._film(body, f"{name}_tag", TAG_OF["napkin"], TAG_SIZE["napkin"], 2 * NAPKIN[2], spec, tags)
  return body


def _box_body(spec, name: str, at, yaw: float, z: float, inside, wall: float, floor: float,
              height: float, rgba):
  """An open box standing at `at` (x, y) on the surface `z` up, turned `yaw`:
  its floor and four walls `height` over the surface, a mocap body with its
  inertial frame unturned on its box's middle (a ray's cull: a body that
  moves keeps MuJoCo's bug where that frame is turned, `perception.cull`)."""
  import mujoco
  body = spec.worldbody.add_body(name=name, pos=[float(at[0]), float(at[1]), float(z)],
                                 quat=dw._yaw_quat(yaw), mocap=True)
  ox, oy = inside[0] + wall, inside[1] + wall
  body.add_geom(name=f"{name}_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[ox, oy, floor / 2], pos=[0, 0, floor / 2], rgba=rgba)
  for i, (sx, sy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
    half = [wall / 2, oy, height / 2] if sx else [ox, wall / 2, height / 2]
    body.add_geom(name=f"{name}_wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                  pos=[sx * (inside[0] + wall / 2), sy * (inside[1] + wall / 2), height / 2],
                  rgba=rgba)
  body.explicitinertial = True
  body.ipos, body.iquat = [0.0, 0.0, height / 2], [1.0, 0.0, 0.0, 0.0]
  body.mass, body.inertia = 1.0, [0.05, 0.05, 0.05]
  return body


def attach_tray(spec, at, yaw: float, z: float, tags: bool = True, name: str = "tray"):
  """The tray standing at `at` (x, y) on the surface `z` up, its frame's x
  toward `yaw`, its tag on its floor's middle: a mocap body a job sets out
  and puts away."""
  import mujoco
  body = _box_body(spec, name, at, yaw, z, TRAY_IN, TRAY_WALL, TRAY_FLOOR,
                   TRAY_FLOOR + TRAY_RIM, [0.30, 0.42, 0.50, 1])
  if tags:
    half = plate_half_extent(TAG_SIZE["tray"])
    body.add_geom(name=f"{name}_tag", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[half, half, FILM / 2], pos=[0.0, 0.0, TRAY_FLOOR + FILM / 2],
                  contype=0, conaffinity=0, mass=0.0, material=dw._material(spec, TAG_OF["tray"]))
  return body


def attach_bin(spec, at, yaw: float, tags: bool = True, name: str = "bin"):
  """The bin standing at `at` (x, y) on the floor, its frame's x toward
  `yaw`, its tag on its +y side's middle -- the side a job turns toward the
  place: a mocap body a job sets out and puts away."""
  import mujoco
  body = _box_body(spec, name, at, yaw, 0.0, BIN_IN, BIN_WALL, BIN_FLOOR, BIN_H,
                   [0.25, 0.27, 0.25, 1])
  if tags:
    half = plate_half_extent(TAG_SIZE["bin"])
    body.add_geom(name=f"{name}_tag", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[half, FILM / 2, half],
                  pos=[0.0, BIN_IN[1] + BIN_WALL + FILM / 2, BIN_TAG_Z],
                  contype=0, conaffinity=0, mass=0.0, material=dw._material(spec, TAG_OF["bin"]))
    # ...the box's middle moved by the film's half-thickness: the inertial
    # frame stays on it (`_box_body`)
    body.ipos = [0.0, FILM / 2, BIN_H / 2]
  return body


ATTACH = {"can": attach_can, "napkin": attach_napkin}


def attach_piece(spec, name: str, at, yaw: float, z: float, load: Load, tags: bool = True):
  """One of `PIECES` at `at` (x, y) on the surface `z` up, turned `yaw`, at
  `load`'s weight and friction: the second plate the dishware's drawing,
  its tag 94."""
  kg = getattr(load, f"{name}_kg")
  if name == "plate_2":
    return dw.attach_plate(spec, at, yaw, z, kg, load.friction, tags=tags, name=name,
                           tag=TAG_OF["plate_2"])
  return ATTACH[name](spec, at, yaw, z, kg, load.friction, tags=tags, name=name)


def place(model, data, pieces: dict, containers: dict, z: float,
          heights: dict | None = None) -> None:
  """What a meal left SET OUT: each piece of `pieces` ({name: (x, y, yaw)})
  resting on the table, `z` up -- or where `heights` says it rests (on a
  plate's floor) -- the tray on the table and the bin on the floor
  (`containers`, {name: (x, y, yaw)}): all live and still. ⚠ A put-away
  piece sleeps under the floor (#779): set out, its pose is written, which
  wakes it (SimNotes, "Bodies at rest asleep")."""
  for name, (x, y, yaw) in pieces.items():
    b = model.body(name).id
    dw._switch(model, b, True)
    dw._pose(model, data, b, (x, y, (heights or {}).get(name, z)), dw._yaw_quat(yaw))
  for name, (x, y, yaw) in containers.items():
    b = model.body(name).id
    dw._switch(model, b, True)
    dw._pose(model, data, b, (x, y, z if name == "tray" else 0.0), dw._yaw_quat(yaw))
