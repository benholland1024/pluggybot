"""The chest on a counter (issue #507, stage 3): #466's drop-handle chest
set on a counter in the house's empty storeroom, and the humanoid standing
in front of it -- its hands' demo world. Seeded; no change to the served
house (a world of its own).

The truth stays here -- where the counter and the chest stand, where the
knob truly is, whether the pads truly hold it -- OUR staging and grading.
The robot finds the knob by its tag (`HumanoidBody.spot`) and judges its
grip by its gripper's own reading (`Body.gripped`).

  set_out     chest k drawn (`chest.draw(k)`), the counter and the chest
              where they stand, and where the humanoid starts
  world       the house with the humanoid, the counter and the chest put in
  knob_world  where the knob truly is (our grading's)
  pads_hold   whether the gripper's pads truly touch the knob (ours)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from pluggybot.activity import chest as ch
from pluggybot.home import world as _home
from pluggybot.perception.cull import fix_static_inertials

HOME_XML = "models/home_world.xml"
#: ...its generator's sidecar (`home.world`): the house's visual hints, its
#: zones and its boards, which the site draws the house by.
HOME_META = "models/home_world.meta.json"
#: A set-out's world on the wire (#530): the house, the humanoid where the
#: set-out starts it, the counter and its prop -- a world of its own, never
#: the served one.
WORLD = "home_humanoid_counter"
#: Where the humanoid starts: the storeroom, empty (`home.world`'s x 22-28,
#: y -6-0), facing +x, as #466's probe did.
START = (24.0, -3.0)
#: The counter: its top's height, m, its depth and its width. A table's
#: height for a 1.4 m body (#493, Ben): at a kitchen's 0.90 the chest's lid
#: carried its knob 0.52 m ahead and 1.21 m up by the grader's 57 deg -- the
#: arm's full stretch, however the hand and the handle turned together --
#: and 62 deg was out of every set-out's reach (SimNotes, "The humanoid
#: opens the chest").
COUNTER_H, COUNTER_D, COUNTER_W = 0.72, 0.60, 1.20
#: A set-out draws: the knob's plumb place this far ahead of the soles'
#: middle and this far to its left (in front of the left shoulder, which
#: hangs 0.18 m out), and the chest turned this far off square (m, rad).
#: ⚠ The knob then swings back under its bracket (0.57 rad on its pin), 2-3
#: cm further. Its reach's bounds (#493): further, the lid's arc leaves the
#: arm; nearer, no grip folds the hand back onto the shut knob; and 0.12 m
#: left, the left shoulder's roll at its stop, the arm could not move its
#: hand 3 cm toward the body's middle.
KNOB_AHEAD = (0.33, 0.37)
KNOB_LEFT = (0.16, 0.24)
TURNED = math.radians(12.0)
#: The chest's front this far back from the counter's edge, at least, m:
#: its knob hangs 0.10 m in front of its front, over the counter's top.
EDGE_BACK = 0.12
#: `set_out(k)`'s seed is this plus k, and the demo's set-out.
SETOUT_SEED = 5070
DEMO = 0
#: The cameras' near plane, m: at MuJoCo's own, scaled from the house's
#: pinned extent (0.37 m), a hand near the head was cut.
NEAR_M = 0.10


@dataclass(frozen=True)
class SetOut:
  """Chest k on the counter: its hidden parameters (`chest.draw(k)`), the
  chest's frame (x, y on the counter, yaw), the counter's front edge's
  middle (x, y) and its heading, and the humanoid's start (x, y, heading)."""
  k: int
  lid: ch.Lid
  chest: tuple[float, float, float]
  counter: tuple[float, float, float]
  start: tuple[float, float, float]


def _stance_ahead() -> float:
  """How far the soles' middle is ahead of the pelvis at the stand, m, off
  the robot's drawing: where a set-out's distances are measured from."""
  from pluggybot.humanoid.arms import SelfModel
  from pluggybot.humanoid import model as hm
  sm = SelfModel()
  sm.pose(np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES]),
          np.array([0.0, 0.0, -1.0]))
  return float(-sm.d.qpos[0])


def set_out(k: int) -> SetOut:
  """Chest `k` on the counter (seeded): the robot at `START` facing +x, the
  knob's plumb place `KNOB_AHEAD` ahead of its soles and `KNOB_LEFT` to its
  left, the chest turned up to `TURNED`, the counter square to the robot
  with its edge `EDGE_BACK` ahead of the chest's front."""
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng(SETOUT_SEED + k)
  sx = START[0] + _stance_ahead()
  ahead, left = float(rng.uniform(*KNOB_AHEAD)), float(rng.uniform(*KNOB_LEFT))
  yaw = float(rng.uniform(-TURNED, TURNED))
  kx, ky = sx + ahead, START[1] + left
  off = ch.HINGE + ch.PIN + ch.KNOB_OFF                  # the plumb knob, chest frame
  c, s = math.cos(yaw), math.sin(yaw)
  chest = (kx - (c * off[0] - s * off[1]), ky - (s * off[0] + c * off[1]), yaw)
  # The chest's front edge (its frame's x = 0 face) nearest the robot.
  front = min(chest[0] + c * 0.0 - s * dy for dy in (-ch.BOX_W / 2, ch.BOX_W / 2))
  counter = (front - EDGE_BACK, START[1] + left, 0.0)
  return SetOut(k=k, lid=ch.draw(k), chest=chest, counter=counter,
                start=(START[0], START[1], 0.0))


def _placed(knob, off, yaw: float) -> tuple[float, float, float]:
  """A prop's frame (x, y, yaw) that puts its point `off` (its own frame)
  at `knob` (x, y), turned `yaw`."""
  c, s = math.cos(yaw), math.sin(yaw)
  return knob[0] - (c * off[0] - s * off[1]), knob[1] - (s * off[0] + c * off[1]), yaw


def _drawn(k: int, seed: int, ahead=KNOB_AHEAD, left=KNOB_LEFT, turned: float = TURNED):
  """A check's set-out k (#525): where its handle stands -- `ahead` of the
  soles' middle and `left` of it -- and how far its prop is turned, drawn
  off the stream (`seed`, k). ⚠ A STREAM OF ITS OWN, never its prop's
  hidden draw's: off one seed with it, the furthest cube was always the
  heaviest, and its weight could be read off where it stood (#525)."""
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((seed, k))
  sx = START[0] + _stance_ahead()
  fore, side = float(rng.uniform(*ahead)), float(rng.uniform(*left))
  return (sx + fore, START[1] + side), float(rng.uniform(-turned, turned)), rng


@dataclass(frozen=True)
class DrawerSetOut:
  """Drawer k in its cabinet on the counter (#525): its hidden parameters
  (`drawer.draw(k)`), the cabinet's frame, the counter's front edge's middle
  and heading, and the humanoid's start."""
  k: int
  runners: object
  cabinet: tuple[float, float, float]
  counter: tuple[float, float, float]
  start: tuple[float, float, float]

  def attach(self, spec) -> None:
    from pluggybot.activity import drawer as dr
    dr.attach_cabinet(spec, self.runners, self.cabinet[:2], self.cabinet[2], z=COUNTER_H)


#: `drawer_set_out(k)`'s stream is this and k (`_drawn`).
DRAWER_SEED = 5251


def drawer_set_out(k: int) -> DrawerSetOut:
  """Drawer `k` (seeded): its knob where a chest's knob stands
  (`KNOB_AHEAD`, `KNOB_LEFT`), the cabinet turned up to `TURNED`, the
  counter's edge `EDGE_BACK` ahead of the cabinet's front."""
  from pluggybot.activity import drawer as dr
  knob, yaw, _ = _drawn(k, DRAWER_SEED)
  cab = _placed(knob, dr.KNOB_AT, yaw)
  s = math.sin(yaw)
  front = min(cab[0] - s * dy for dy in (-dr.BOX_W / 2, dr.BOX_W / 2))
  return DrawerSetOut(k=k, runners=dr.draw(k), cabinet=cab,
                      counter=(front - EDGE_BACK, knob[1], 0.0), start=(START[0], START[1], 0.0))


@dataclass(frozen=True)
class DoorSetOut:
  """Door k on its cupboard on the counter (#525): its hidden parameters
  (`door.draw(k)`), the cupboard's frame, the counter's front edge's middle
  and heading, and the humanoid's start."""
  k: int
  hinge: object
  cupboard: tuple[float, float, float]
  counter: tuple[float, float, float]
  start: tuple[float, float, float]

  def attach(self, spec) -> None:
    from pluggybot.activity import door as dr
    dr.attach_cupboard(spec, self.hinge, self.cupboard[:2], self.cupboard[2], z=COUNTER_H)


#: `door_set_out(k)`'s stream is this and k (`_drawn`); how far its cupboard is turned
#: at most, rad -- its door swings toward the robot -- and where its lever's
#: tip stands, this far ahead of the soles' middle and this far to its
#: left, m: the tip comes 7 cm nearer and 9 cm to the left as the door
#: opens 50 deg, and from a chest knob's 0.33-0.37 ahead, ajar 5 deg, no
#: posture put the grip on it again (6 doors of 8); 0.12-0.13 left, the
#: press ran out of reach 1-3 cm down (#525).
DOOR_SEED, DOOR_TURNED = 5253, math.radians(8.0)
DOOR_AHEAD, DOOR_LEFT = (0.40, 0.44), (0.15, 0.20)


def door_set_out(k: int) -> DoorSetOut:
  """Door `k` (seeded): its lever's tip `DOOR_AHEAD` and `DOOR_LEFT`, the
  cupboard turned up to `DOOR_TURNED`, the counter's edge `EDGE_BACK` ahead
  of the cupboard's front."""
  from pluggybot.activity import door as dr
  tip, yaw, _ = _drawn(k, DOOR_SEED, DOOR_AHEAD, DOOR_LEFT, DOOR_TURNED)
  box = _placed(tip, dr.KNOB_AT, yaw)
  s = math.sin(yaw)
  front = min(box[0] - s * dy for dy in (-dr.BOX_W / 2, dr.BOX_W / 2))
  return DoorSetOut(k=k, hinge=dr.draw(k), cupboard=box,
                    counter=(front - EDGE_BACK, tip[1], 0.0), start=(START[0], START[1], 0.0))


@dataclass(frozen=True)
class CubeSetOut:
  """Cube k on the counter and the mat beside it (#525): its hidden
  parameters (`cube.draw(k)`), where the cube rests (x, y, its turn) and
  where the mat lies (x, y), the counter's front edge's middle and heading,
  and the humanoid's start."""
  k: int
  load: object
  cube: tuple[float, float, float]
  mat: tuple[float, float]
  counter: tuple[float, float, float]
  start: tuple[float, float, float]

  def attach(self, spec) -> None:
    from pluggybot.activity import cube as cb
    x0 = min(self.cube[0], self.mat[0]) - BOARD_MARGIN
    x1 = max(self.cube[0], self.mat[0]) + BOARD_MARGIN
    y0 = min(self.cube[1], self.mat[1]) - BOARD_MARGIN
    y1 = max(self.cube[1], self.mat[1]) + BOARD_MARGIN
    board = spec.worldbody.add_body(name="cube_board", pos=[(x0 + x1) / 2, (y0 + y1) / 2, COUNTER_H])
    board.add_geom(name="cube_board", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[(x1 - x0) / 2, (y1 - y0) / 2, BOARD_H / 2], pos=[0, 0, BOARD_H / 2],
                   rgba=[0.55, 0.45, 0.36, 1])
    cb.attach_props(spec, self.load, self.cube[:2], self.mat, self.cube[2], z=COUNTER_H + BOARD_H)


#: The cube and the mat lie on a board on the counter, this high, m, and
#: this much wider than them all round: on the counter's own top, 8 cm under
#: a chest's knob, nothing reached the mat 0.34-0.40 m ahead and only the
#: left hand tilted 45 deg the cube (#525; SimNotes, "The humanoid stands,
#: reaches and grasps": its envelope reaches 0.35-0.55 m ahead at 0.80-0.94).
BOARD_H, BOARD_MARGIN = 0.06, 0.08
#: `cube_set_out(k)`'s stream is this and k (`_drawn`); where the cube rests -- this
#: far ahead of the soles' middle and this far to its left, m -- and how far
#: it is turned at most, rad; where the mat lies from it: this far to its
#: left and this far further ahead, m -- and how far behind the counter's
#: edge the nearer of the two lies, m. IN SIGHT AND OUT OF REACH WHERE THE
#: ROBOT STANDS, so it STEPS to its work (`step`): standing put, its sight
#: and its reach boxed a cube into 4 cm -- nearer than 0.29 m the head
#: camera did not see it (5 of 8), past 0.34 the carry 6-10 cm ahead left
#: every posture (6 of 8) (#525).
CUBE_SEED, CUBE_AHEAD, CUBE_LEFT, CUBE_TURNED = 5255, (0.40, 0.46), (0.13, 0.17), math.radians(30.0)
MAT_LEFT, MAT_AHEAD, CUBE_EDGE = (-0.01, 0.01), (0.06, 0.08), 0.04


def cube_set_out(k: int) -> CubeSetOut:
  """Cube `k` (seeded): resting `CUBE_AHEAD` and `CUBE_LEFT`, turned up to
  `CUBE_TURNED`, the mat `MAT_LEFT` to its left and `MAT_AHEAD` further
  ahead, the counter's edge `CUBE_EDGE` in front of the nearer of the two."""
  from pluggybot.activity import cube as cb
  at, yaw, rng = _drawn(k, CUBE_SEED, CUBE_AHEAD, CUBE_LEFT, CUBE_TURNED)
  mat = (at[0] + float(rng.uniform(*MAT_AHEAD)), at[1] + float(rng.uniform(*MAT_LEFT)))
  front = min(at[0], mat[0]) - BOARD_MARGIN
  return CubeSetOut(k=k, load=cb.draw(k), cube=(at[0], at[1], yaw), mat=mat,
                    counter=(front - CUBE_EDGE, (at[1] + mat[1]) / 2, 0.0),
                    start=(START[0], START[1], 0.0))


#: A TABLE SET (#560's first task, easy mode): the restaurant's dining table
#: 0 (`home.world.DINING_TABLES`, `SET_TABLE`), its south place laid -- the
#: SERVED table, a top on legs with that chair taken away (`home.world`), so
#: the set-out and the served job stand at one geometry. Its top's height, m.
TABLE_H = 2 * _home.DINING_TABLE_HALF[2]
TABLE_I = _home.SET_TABLE
#: The place's own frame, T: from the middle of the table's south edge, x
#: into the table and y to the diner's left (the robot's, standing at the
#: place). The card stands this far in, m, its face toward the diner.
CARD_IN = 0.36
#: Where the robot stands, m: its soles' middle this far out of the table's
#: edge, on the place's line, facing in -- its hands, hanging, a few cm
#: behind the edge.
TABLE_GAP = 0.13
#: Where each piece is set out in T (x, y, m), how far either way it is drawn
#: off it (m), and how far its turn is (rad): beside the place, each a carry
#: from where it goes, never on it. The fork lies along x, its head in.
TABLE_SOURCES = {"plate": ((0.30, 0.165), (0.010, 0.008), math.pi),
                 "fork": ((0.30, 0.32), (0.008, 0.005), math.radians(6.0)),
                 "cup": ((0.29, -0.31), (0.012, 0.010), math.pi)}
#: `table_set_out(k)`'s stream is this and k: a stream of its own, never the
#: pieces' hidden draw's (`dishware.draw`).
TABLE_SEED = 5602


@dataclass(frozen=True)
class TableSetOut:
  """Place k at the dining table (#560): the pieces' hidden parameters
  (`dishware.draw(k)`), where each is set out (world x, y, yaw), the card's
  foot (x, y) and facing, and the humanoid's start (x, y, heading)."""
  k: int
  load: object
  pieces: dict
  card: tuple[float, float, float]
  start: tuple[float, float, float]
  counter: None = None
  #: The top the pieces are set out on, m: the table's, or the pass's
  #: (`pass_set_out`).
  surface: float = TABLE_H

  def attach(self, spec) -> None:
    """The card on the house's own table 0, and the pieces set out on their
    top (the table's, or the pass's)."""
    from pluggybot.activity import dishware as dw
    dw.attach_card(spec, self.card[:2], self.card[2], TABLE_H)
    for name, (x, y, yaw) in self.pieces.items():
      dw.ATTACH[name](spec, (x, y), yaw, self.surface, getattr(self.load, f"{name}_kg"),
                      self.load.friction)


def _dining_table() -> tuple[float, float]:
  return _home.DINING_TABLES[TABLE_I]


def _table_half() -> float:
  return _home.DINING_TABLE_HALF[0]


def place_to_world(px: float, py: float) -> tuple[float, float]:
  """A point of the place's frame T in the world: the table's south edge's
  middle, x north into the table, y west."""
  tx, ty = _dining_table()
  return tx - py, ty - _table_half() + px


def table_set_out(k: int) -> TableSetOut:
  """Place `k` (seeded): the pieces set out round `TABLE_SOURCES`, each
  drawn off it and turned, off a stream of its own; the robot at the place
  facing in (north)."""
  from pluggybot.activity import dishware as dw
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((TABLE_SEED, k))
  north = math.pi / 2
  pieces = {}
  for name in dw.PIECES:
    (x, y), (dx, dy), turn = TABLE_SOURCES[name]
    px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
    pieces[name] = (*place_to_world(px, py), north + float(rng.uniform(-turn, turn)))
  cx, cy = place_to_world(CARD_IN, 0.0)
  sx, sy = place_to_world(-TABLE_GAP, 0.0)
  # the start is the pelvis's: the soles' middle stands `_stance_ahead()` before it
  start = (sx, sy - _stance_ahead(), north)
  return TableSetOut(k=k, load=dw.draw(k), pieces=pieces, card=(cx, cy, -north), start=start)


#: THE PLACE LAID FROM THE PASS (#682's stage C, easy mode; Ben, 11-12): the
#: same place at table 0, its card where `table_set_out` stands it, and its
#: pieces set out on the restaurant's expo counter instead -- the pass in the
#: dining room's east wall (`home.world.EXPO_Y`), a carry of 4-5 m from the
#: place. Its top's height, m.
PASS_H = 2 * _home.EXPO_HALF[2]
#: The pass's own frame, P: from the middle of the counter's dining-side
#: edge, x into the counter (east) and y to the left of a robot facing it
#: (north). Where each piece is set out in P (x, y, m), how far either way it
#: is drawn off it (m), and how far its turn is (rad): a row along the pass,
#: the cup to the right and the fork to the left -- the fork along x, its
#: head in, as it lies at the place -- each NEAR THE COUNTER'S EDGE: a carried
#: piece hangs under the pass's top, 0.32-0.35 m ahead of the soles' middle
#: (`humanoid.reach.CARRY_POSE`), so a walk's hand-over clears the counter
#: only 0.37 m off its face, and standing there a hand takes a piece no
#: further in than this (SimNotes, "The place laid from the pass").
PASS_SOURCES = {"plate": ((0.11, 0.0), (0.010, 0.010), math.pi),
                "cup": ((0.06, -0.35), (0.010, 0.010), math.pi),
                "fork": ((0.07, 0.35), (0.008, 0.008), math.radians(6.0))}
#: Where an offline flight of it starts (`world`; never the served job's,
#: which begins wherever the robot is): the soles' middle this far out of
#: the pass's edge, on its middle, facing it, m.
PASS_GAP = 0.90
#: `pass_set_out(k)`'s stream is this and k: a stream of its own, never the
#: table's set-out's nor the pieces' hidden draw's.
PASS_SEED = 5603


def pass_to_world(px: float, py: float) -> tuple[float, float]:
  """A point of the pass's frame P in the world: the middle of the expo
  counter's dining-side edge, x east into it, y north."""
  return _home.BACK_X - _home.EXPO_HALF[0] + px, sum(_home.EXPO_Y) / 2 + py


def pass_set_out(k: int) -> TableSetOut:
  """Place `k` laid from the pass (seeded): its pieces set out on the expo
  counter round `PASS_SOURCES`, each drawn off it and turned, off a stream
  of its own, with draw k's hidden weights and friction (`dishware.draw`,
  the table's); the card at table 0 as `table_set_out` stands it; an
  offline flight's robot in front of the pass, facing it (east)."""
  from pluggybot.activity import dishware as dw
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((PASS_SEED, k))
  pieces = {}
  for name in dw.PIECES:
    (x, y), (dx, dy), turn = PASS_SOURCES[name]
    px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
    pieces[name] = (*pass_to_world(px, py), float(rng.uniform(-turn, turn)))
  north = math.pi / 2
  cx, cy = place_to_world(CARD_IN, 0.0)
  sx, sy = pass_to_world(-PASS_GAP, 0.0)
  # the start is the pelvis's: the soles' middle stands `_stance_ahead()` before it
  start = (sx - _stance_ahead(), sy, 0.0)
  return TableSetOut(k=k, load=dw.draw(k), pieces=pieces, card=(cx, cy, -north), start=start,
                     surface=PASS_H)


#: THE PLACE LAID FROM THE KITCHEN'S SHELF (#682's stage C, the full task;
#: Ben, 11-26): the same place at table 0, its card where `table_set_out`
#: stands it, and its pieces set out on the restaurant kitchen's shelf
#: (`home.world.SHELVES`' `kitchen_shelf`, against the kitchen's east wall
#: across from the pass) -- a carry of 10-13 m through the staff door. The
#: shelf, the board they lie on counted from the floor's (its top 0.96 m, the
#: board above 0.38 m over it, at the standing head's height), and its top's
#: height, m.
SHELF, SHELF_BOARD = "kitchen_shelf", 2
SHELF_H = _home.SHELF_BOARDS_Z[SHELF_BOARD] + _home.SHELF_T / 2
#: The shelf's own frame, S: from the middle of that board's front edge, x
#: into the shelf and y to the left of a robot facing it. Where each piece
#: is set out in S (x, y, m), how far either way it is drawn off it (m) and
#: how far its turn is (rad): the pass's row (`PASS_SOURCES`), near the
#: board's front edge for the pass's reasons -- a carried piece hangs under
#: the board's top, and standing a hand takes a piece no further in -- its
#: own rows, so the pass's set-out moves without moving this one.
SHELF_SOURCES = {"plate": ((0.11, 0.0), (0.010, 0.010), math.pi),
                 "cup": ((0.06, -0.35), (0.010, 0.010), math.pi),
                 "fork": ((0.07, 0.35), (0.008, 0.008), math.radians(6.0))}
#: Where an offline flight of it starts (`world`; never the served job's,
#: which begins wherever the robot is): the soles' middle this far out of
#: the board's edge, on its middle, facing it, m -- nearer than the pass's:
#: on a board this high `spot`'s picture takes in the cup's lid only within
#: about 0.6 m and the plate's and the fork's tags within about 0.8, and
#: from 0.90 m every look failed (SimNotes, "The place laid from the
#: kitchen's shelf").
SHELF_GAP = 0.60
#: `shelf_set_out(k)`'s stream is this and k: a stream of its own, never the
#: table's set-out's, the pass's, nor the pieces' hidden draw's.
SHELF_SEED = 5604


def _shelf() -> tuple[np.ndarray, np.ndarray]:
  """The middle of the shelf's board's front edge (x, y), and the shelf's
  inward axis, a unit (x, y): its front faces its frame's +y turned by its
  yaw (`home.world.SHELVES`)."""
  _, cx, cy, _, depth, yaw, _ = next(s for s in _home.SHELVES if s[0] == SHELF)
  out = np.array([-math.sin(yaw), math.cos(yaw)])
  return np.array([cx, cy]) + depth / 2 * out, -out


def shelf_to_world(px: float, py: float) -> tuple[float, float]:
  """A point of the shelf's frame S in the world: the middle of its board's
  front edge, x into the shelf, y to the left of a robot facing it."""
  front, inward = _shelf()
  left = np.array([-inward[1], inward[0]])
  x, y = front + px * inward + py * left
  return float(x), float(y)


def shelf_set_out(k: int) -> TableSetOut:
  """Place `k` laid from the kitchen's shelf (seeded): its pieces set out on
  the shelf's board round `SHELF_SOURCES`, each drawn off it and turned, off
  a stream of its own, with draw k's hidden weights and friction
  (`dishware.draw`, the table's); the card at table 0 as `table_set_out`
  stands it; an offline flight's robot in front of the shelf, facing it."""
  from pluggybot.activity import dishware as dw
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((SHELF_SEED, k))
  _, inward = _shelf()
  facing = math.atan2(inward[1], inward[0])
  pieces = {}
  for name in dw.PIECES:
    (x, y), (dx, dy), turn = SHELF_SOURCES[name]
    px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
    pieces[name] = (*shelf_to_world(px, py), facing + float(rng.uniform(-turn, turn)))
  north = math.pi / 2
  cx, cy = place_to_world(CARD_IN, 0.0)
  sx, sy = shelf_to_world(-SHELF_GAP, 0.0)
  # the start is the pelvis's: the soles' middle stands `_stance_ahead()` before it
  start = (sx - _stance_ahead() * math.cos(facing), sy - _stance_ahead() * math.sin(facing),
           facing)
  return TableSetOut(k=k, load=dw.draw(k), pieces=pieces, card=(cx, cy, -north), start=start,
                     surface=SHELF_H)


#: A TABLE CLEARED (#757, #560's bussing task, stage 1): table 0's place
#: after a meal -- its plate, cup and fork used, a second plate and the trash
#: (a drink can, a crumpled napkin) beside them -- and the tray on the table
#: to the place's left the dishes go into, and the bin on the floor at the
#: table's south-east corner the trash goes into (`activity.clearing`; Ben's
#: calls 1-2, 11-30). Where each piece waits in T (x, y, m), how far either
#: way it is drawn off it (m) and how far its turn is (rad) -- a piece ON
#: another (`CLEAR_ON`) its offset from that one's drawn middle, resting on
#: its floor. ⚠ #757's own layout does not fit: the tray stands in the band
#: C2a measured (its middle 0.46 m ahead of the soles and 0.18-0.24 left,
#: where the left hand set a plate taken 6 cm right of the line into it 12 of
#: 12), and there the fork's laid spot (0.17, 0.16), its head to the card,
#: reaches 0.295 m in under the tray's near wall; the plate taken by its left
#: wall needs room for the jaw outside it (a plate 3 cm right of the line put
#: the jaw on the tray's wall, 28 N, and it was never gripped) -- so the used
#: plate lies 6 cm right of the line, as C2a's, and the rest on the right
#: half, apart at a draw's worst: the second plate beside it, the crumpled
#: napkin left on it, the fork beyond the plates, the cup beyond the second
#: plate and the can at the table's right edge (a draft for Ben).
CLEAR_SOURCES = {"plate": ((0.17, -0.06), (0.010, 0.006), math.pi),
                 "fork": ((0.33, -0.10), (0.008, 0.005), math.radians(4.0)),
                 "cup": ((0.34, -0.22), (0.008, 0.008), math.pi),
                 "plate_2": ((0.17, -0.265), (0.008, 0.006), math.pi),
                 "can": ((0.30, -0.34), (0.008, 0.008), math.pi),
                 "napkin": ((0.02, -0.01), (0.015, 0.015), math.pi)}
CLEAR_ON = {"napkin": "plate_2"}
#: Where the tray's middle stands in T, its frame's x into the table, and how
#: far either way it is drawn, m: 0.34 m deep and 0.28 across inside
#: (`clearing.TRAY_IN`), its right wall 5.8 cm clear of the plate's rim at a
#: draw's worst -- at 3.8 cm the outer pad of the plate's wall grip, landed
#: 2-3 cm left of its aim, pinched the tray's wall at 113 N and the lift read
#: held fast -- its left at the table's edge. And the bin's on the floor: its middle 0.55 m right of
#: the place's line and 0.08 m out of the table's edge, where C2a's can and
#: crumpled napkin, lifted 10 cm, went in 2 of 2 (#757's call 1).
CLEAR_TRAY = ((0.33, 0.247), (0.010, 0.003))
CLEAR_BIN = ((-0.08, -0.55), (0.020, 0.020))
#: `clear_set_out(k)`'s stream is this and k: a stream of its own, never the
#: table's set-out's nor the pieces' hidden draws (`dishware.draw`,
#: `clearing.draw`).
CLEAR_SEED = 7572


@dataclass(frozen=True)
class ClearSetOut:
  """A table cleared k (#757): the dishware's hidden parameters
  (`dishware.draw(k)`) and the rest's (`clearing.draw(k)`), where each piece
  waits (world x, y, yaw) -- the dishware's three and what the meal left --
  where the tray and the bin stand (x, y, yaw), the card's foot (x, y) and
  facing, and the humanoid's start (x, y, heading)."""
  k: int
  load: object
  clear_load: object
  pieces: dict
  containers: dict
  card: tuple[float, float, float]
  start: tuple[float, float, float]
  #: What each piece rests on, its bottom's height, m: the table's top, or
  #: a plate's floor (`CLEAR_ON`).
  heights: dict
  counter: None = None
  surface: float = TABLE_H

  def attach(self, spec) -> None:
    """The card on the house's own table 0, each piece set out where it
    rests, the tray on the table and the bin on the floor beside it: live, a
    world of its own (the check's)."""
    from pluggybot.activity import clearing as cl
    from pluggybot.activity import dishware as dw
    dw.attach_card(spec, self.card[:2], self.card[2], TABLE_H)
    for name in dw.PIECES:
      x, y, yaw = self.pieces[name]
      dw.ATTACH[name](spec, (x, y), yaw, self.heights[name], getattr(self.load, f"{name}_kg"),
                      self.load.friction)
    for name in cl.PIECES:
      x, y, yaw = self.pieces[name]
      cl.attach_piece(spec, name, (x, y), yaw, self.heights[name], self.clear_load)
    x, y, yaw = self.containers["tray"]
    cl.attach_tray(spec, (x, y), yaw, TABLE_H)
    x, y, yaw = self.containers["bin"]
    cl.attach_bin(spec, (x, y), yaw)


def clear_set_out(k: int) -> ClearSetOut:
  """A table cleared `k` (seeded): each piece round `CLEAR_SOURCES`, the
  tray round `CLEAR_TRAY` and the bin round `CLEAR_BIN`, each drawn off it
  and turned, off a stream of its own; the card where the table set stands
  it; the robot at the place facing in (north), as the table set's."""
  from pluggybot.activity import clearing as cl
  from pluggybot.activity import dishware as dw
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((CLEAR_SEED, k))
  north = math.pi / 2
  pieces, at, heights = {}, {}, {}
  for name in (*dw.PIECES, *cl.PIECES):
    (x, y), (dx, dy), turn = CLEAR_SOURCES[name]
    px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
    under = CLEAR_ON.get(name)
    if under is not None:
      px, py = px + at[under][0], py + at[under][1]
    at[name] = (px, py)
    heights[name] = TABLE_H + (dw.PLATE_FLOOR_T if under is not None else 0.0)
    pieces[name] = (*place_to_world(px, py), north + float(rng.uniform(-turn, turn)))
  containers = {}
  for name, ((x, y), (dx, dy)) in (("tray", CLEAR_TRAY), ("bin", CLEAR_BIN)):
    px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
    containers[name] = (*place_to_world(px, py), north)
  base = table_set_out(k)
  return ClearSetOut(k=k, load=dw.draw(k), clear_load=cl.draw(k), pieces=pieces,
                     containers=containers, card=base.card, start=base.start, heights=heights)


#: CLEARING SEVERAL TABLES (#758, #560's bussing task, its second rung,
#: stage 1; Ben's nine defaults of 11-30): table 0's place and table 1's,
#: each after a meal -- a plate, a fork and a drink can, lying where #757's
#: place has them, where its hands work -- cleared into the bus tray on table
#: 1's corner nearer table 0, put to from the gap between the two tables,
#: and #757's bin, standing in the aisle behind table 1's place, as #758's
#: stage 0 flew them (`activity.clearing`). Table 1's place is table 0's in
#: its own frame (`place1_to_world`): its south chair is taken away where the
#: job's things are put in (`home.restaurant.TABLES_SERVED`). The cups are a
#: round of their own. The table, and each place's pieces by their table-0
#: names, drawn round `CLEAR_SOURCES`.
TABLES_I = 1
TABLES_EACH = ("plate", "fork", "can")
#: Where the bus tray's middle stands in table 1's place frame, and how far
#: either way it is drawn, m: 0.20 m in from table 1's west edge, where
#: #758's stage 0 put to it (0.33 m ahead of a stance 0.13 m out of that
#: edge, 0.20 m to the left hand's side), its north wall at the table's north
#: edge at a draw's worst; its frame's x is east, away from a robot putting.
TABLES_TRAY = ((0.585, 0.20), (0.005, 0.010))
#: ...and the bin's, on the floor in the aisle behind table 1's place: 1.30 m
#: out of its south edge and 0.10 m right of its line, where stage 0's cans
#: went in 3 of 3, its tag's side facing west.
TABLES_BIN = ((-1.30, -0.10), (0.020, 0.020))
#: `tables_set_out(k)`'s stream is this and k: a stream of its own.
TABLES_SEED = 7582


def place1_to_world(px: float, py: float) -> tuple[float, float]:
  """A point of table 1's place frame in the world, as `place_to_world`'s
  is table 0's: its south edge's middle, x north into the table, y west."""
  tx, ty = _home.DINING_TABLES[TABLES_I]
  return tx - py, ty - _table_half() + px


@dataclass(frozen=True)
class TablesSetOut:
  """Two tables cleared k (#758): the pieces' hidden parameters -- table 0's
  plate's and fork's (`dishware.draw(k)`), its can's (`clearing.draw(k)`)
  and table 1's (`clearing.draw_tables(k)`) -- where each piece waits
  (world x, y, yaw), where the bus tray and the bin stand (x, y, yaw), each
  card's foot (x, y) and facing, and the humanoid's start at table 0's
  place (x, y, heading). It has no world of its own (no `attach` for `world`
  to build one with): it is set out only in a house that has its things
  (`restaurant.attach_tables`)."""
  k: int
  load: object
  clear_load: object
  tables_load: object
  pieces: dict
  containers: dict
  card: tuple[float, float, float]
  card_1: tuple[float, float, float]
  start: tuple[float, float, float]
  counter: None = None
  surface: float = TABLE_H


def tables_set_out(k: int) -> TablesSetOut:
  """Two tables cleared `k` (seeded): each place's pieces round
  `CLEAR_SOURCES` in its table's frame, the bus tray round `TABLES_TRAY` and
  the bin round `TABLES_BIN`, each drawn off it and turned, off a stream of
  its own; table 0's card where the table set stands it and table 1's where
  it stands in its own frame; the robot at table 0's place, as the table
  set's."""
  from pluggybot.activity import clearing as cl
  from pluggybot.activity import dishware as dw
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((TABLES_SEED, k))
  north = math.pi / 2
  pieces = {}
  for to_world, names in ((place_to_world, TABLES_EACH), (place1_to_world, cl.TABLES_PIECES)):
    for name, each in zip(names, TABLES_EACH):
      (x, y), (dx, dy), turn = CLEAR_SOURCES[each]
      px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
      pieces[name] = (*to_world(px, py), north + float(rng.uniform(-turn, turn)))
  containers = {}
  for name, ((x, y), (dx, dy)), facing in ((cl.BUS_TRAY, TABLES_TRAY, 0.0),
                                           ("bin", TABLES_BIN, north)):
    px, py = x + float(rng.uniform(-dx, dx)), y + float(rng.uniform(-dy, dy))
    containers[name] = (*place1_to_world(px, py), facing)
  base = table_set_out(k)
  return TablesSetOut(k=k, load=dw.draw(k), clear_load=cl.draw(k),
                      tables_load=cl.draw_tables(k), pieces=pieces, containers=containers,
                      card=base.card, card_1=(*place1_to_world(CARD_IN, 0.0), -north),
                      start=base.start)


#: STOCKING THE SHOP'S SHELF (#736, #560's first store task, easy mode):
#: the products on the cart at the shelf beside the slots (`home.store`),
#: each over a label the draw names. Where each product waits on the cart,
#: in the shelf's frame S (`home.store.to_world`: s along to the right as
#: one faces it, d out of its front, from the cart's middle and its front
#: edge), m -- the frame 19 cm in and the candle 21, each drawn 1.5 cm
#: either way: 16 cm in, where the table's pieces lie, the colour camera
#: looked down on the frame's face too steeply to read its tag, and 26 cm in
#: no level grip of the frame planned; the frame 21 cm left of the robot's
#: middle where it starts, in front of the left shoulder whose hand takes it
#: (15 cm left, its grip planned nothing) -- how far its turn is, rad (the
#: frame's face looking out of the shelf, the candle's any).
STOCK_SOURCES = {"candle": ((0.15, -0.21), (0.015, 0.015), math.pi),
                 "frame": ((-0.21, -0.19), (0.015, 0.015), math.radians(10.0))}
#: Where an offline flight starts (`world`; the served job's begins wherever
#: the robot is): its soles' middle this far out of the cart's front edge,
#: in front of the cart's middle, facing the shelf, m.
CART_GAP = 0.13
#: `stock_set_out(k)`'s stream is this and k: a stream of its own, never the
#: products' hidden draw's (`stock.draw`).
STOCK_SEED = 7362


@dataclass(frozen=True)
class StockSetOut:
  """Stocking k at the shop's shelf (#736): the products' hidden parameters
  (`stock.draw(k)`), where each waits on the cart (world x, y, yaw), which
  label each goes over ({product: label id}, the job's word), and the
  humanoid's start (x, y, heading) -- and where the cart stands (x, y, yaw):
  None at the shelf (`home.store.cart_place`), else in the loading zone
  (`loading_set_out`, #761)."""
  k: int
  load: object
  products: dict
  slots: dict
  start: tuple[float, float, float]
  counter: None = None
  cart: tuple[float, float, float] | None = None

  def attach(self, spec) -> None:
    """The cart, the labels and the products, set out (`home.store.attach`)
    -- and where the cart stands in the loading zone, the rack's tags the far
    reference's walks are placed by (`home.store.attach_loading`), which no
    served house has (#761's review). A set-out's own world (`model_of`) has
    none of the areas' tags: the far reference's walk to the cart finds the
    shop's 70, so it flies in the house (`scripts/solve.py --feature far`)."""
    from pluggybot.home import store
    store.attach(spec, self, parked=False)
    if self.cart is not None:
      store.attach_loading(spec)


def stock_set_out(k: int) -> StockSetOut:
  """Stocking `k` (seeded): each product on the cart round `STOCK_SOURCES`,
  drawn off it and turned, and each its own label -- the candle any of the
  six, the frame any other -- off a stream of its own; the robot in front
  of the cart, facing the shelf."""
  from pluggybot.activity import stock as st
  from pluggybot.home import store
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((STOCK_SEED, k))
  cart_front = store.CART_BACK_GAP + 2 * st.CART_HALF[0]
  heading = store.facing_in()
  products = {}
  for name in st.PRODUCTS:
    (s, d), (ds, dd), turn = STOCK_SOURCES[name]
    s = store.CART_AT + s + float(rng.uniform(-ds, ds))
    d = cart_front + d + float(rng.uniform(-dd, dd))
    products[name] = (*store.to_world(s, d), heading + float(rng.uniform(-turn, turn)))
  labels = list(st.LABEL_IDS)
  slots = {}
  for name in st.PRODUCTS:
    slots[name] = int(labels.pop(int(rng.integers(len(labels)))))
  sx, sy = store.to_world(store.CART_AT, cart_front + CART_GAP)
  # the start is the pelvis's: the soles' middle stands `_stance_ahead()` before it
  ahead = _stance_ahead()
  start = (sx - ahead * math.cos(heading), sy - ahead * math.sin(heading), heading)
  return StockSetOut(k=k, load=st.draw(k), products=products, slots=slots, start=start)


#: STOCKING THE SHOP'S SHELF FROM THE LOADING ZONE (#761, #560's full store
#: task, easy mode; Ben's defaults of 11-30): #736's cart standing in the
#: loading zone in front of its rack (`home.store.loading_cart_place`), the
#: products on it as on #736's cart -- round `STOCK_SOURCES`, off the cart's
#: middle and its front edge, in the rack's frame -- each over the label
#: #736's set-out k names (the job's word, `stock_set_out(k).slots`: one draw
#: names one pair of labels whichever cart it sets out), and the robot at the
#: cart as at #736's. The places and turns are a stream of their own, this
#: and k: never #736's (whose draws chose its reference) nor the products'
#: hidden draw's (`stock.draw`, which both kinds share).
LOADING_SEED = 7611


def loading_set_out(k: int) -> StockSetOut:
  """Stocking `k` from the loading zone (seeded): each product on the cart
  there round `STOCK_SOURCES`, drawn off it and turned as `stock_set_out`
  draws it at the shelf, its label `stock_set_out(k)`'s; the robot in front
  of the cart, facing the rack."""
  from pluggybot.activity import stock as st
  from pluggybot.home import store
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((LOADING_SEED, k))
  cart_front = store.LOADING_GAP + 2 * st.CART_HALF[0]
  heading = store.facing_rack()
  products = {}
  for name in st.PRODUCTS:
    (s, d), (ds, dd), turn = STOCK_SOURCES[name]
    s = store.LOADING_AT + s + float(rng.uniform(-ds, ds))
    d = cart_front + d + float(rng.uniform(-dd, dd))
    products[name] = (*store.rack_to_world(s, d), heading + float(rng.uniform(-turn, turn)))
  sx, sy = store.rack_to_world(store.LOADING_AT, cart_front + CART_GAP)
  # the start is the pelvis's: the soles' middle stands `_stance_ahead()` before it
  ahead = _stance_ahead()
  start = (sx - ahead * math.cos(heading), sy - ahead * math.sin(heading), heading)
  return StockSetOut(k=k, load=st.draw(k), products=products, slots=stock_set_out(k).slots,
                     start=start, cart=store.loading_cart_place())


#: THE CHECKOUT (#764, #560's checkout task, easy mode; Ben's defaults of
#: 11-30): the checkout's own candle and frame (`home.checkout`) waiting on
#: its counter's near edge at its left end as one faces it, each in front of
#: the left shoulder of a robot standing a sidestep left of the next -- in the
#: counter's frame C (`home.checkout.to_world`: a into the counter from its
#: face, b to the left of one facing it), m, each drawn about it -- and how
#: far each is turned, rad: the candle any way (its code's band faces every
#: way), the frame's face toward the store within 10 deg, its code on its back
#: toward the scanner as a hand takes it face-on.
CHECKOUT_SOURCES = {"checkout_candle": ((0.04, 0.45), (0.01, 0.015), math.pi),
                    "checkout_frame": ((0.04, 0.63), (0.01, 0.015), math.radians(10.0))}
#: ...each turned so about this, rad: the frame's face (its body's -x)
#: toward the store.
CHECKOUT_FACING = {"checkout_candle": 0.0, "checkout_frame": math.pi}
#: Where an offline flight starts, and where our reference works the
#: counter from: its soles' middle this far off the counter's face, the
#: candle in front of its left shoulder (`ITEM_LEFT`), facing the counter, m
#: -- 0.40, so the carry pose holds a product clear of the counter's edge
#: (from 0.30 its middle was 0.33 m ahead and its bottom at the top's height,
#: and the frame turned over in the jaws as the next reach began, 16 of 16).
CHECKOUT_GAP, ITEM_LEFT = 0.40, 0.18
#: `checkout_set_out(k)`'s stream is this and k: a stream of its own, never
#: the products' hidden draw's (`stock.draw`, the shelf's too).
CHECKOUT_SEED = 7641


@dataclass(frozen=True)
class CheckoutSetOut:
  """A checkout k (#764): the products' hidden parameters (`stock.draw(k)`),
  where each waits on the counter (world x, y, yaw; by its body's name) and
  the humanoid's start (x, y, heading)."""
  k: int
  load: object
  products: dict
  start: tuple[float, float, float]
  counter: None = None

  def attach(self, spec) -> None:
    """The checkout with its products set out (`home.checkout.attach`)."""
    from pluggybot.home import checkout
    checkout.attach(spec, self, parked=False)


def checkout_set_out(k: int) -> CheckoutSetOut:
  """Checkout `k` (seeded): each product on the counter round
  `CHECKOUT_SOURCES`, drawn off it and turned, off a stream of its own; the
  robot standing at the counter, the candle in front of its left shoulder."""
  from pluggybot.activity import stock as st
  from pluggybot.home import checkout
  if k < 0:
    raise ValueError(f"a set-out is a whole number from 0, not {k}")
  rng = np.random.default_rng((CHECKOUT_SEED, k))
  products = {}
  for name, ((a, b), (da, db), turn) in CHECKOUT_SOURCES.items():
    a = a + float(rng.uniform(-da, da))
    b = b + float(rng.uniform(-db, db))
    products[name] = (*checkout.to_world(a, b),
                      CHECKOUT_FACING[name] + float(rng.uniform(-turn, turn)))
  heading = checkout.facing()
  sx, sy = checkout.to_world(-CHECKOUT_GAP, CHECKOUT_SOURCES["checkout_candle"][0][1] - ITEM_LEFT)
  ahead = _stance_ahead()
  start = (sx - ahead * math.cos(heading), sy - ahead * math.sin(heading), heading)
  return CheckoutSetOut(k=k, load=st.draw(k), products=products, start=start)


def world(so, policy=None, noise: str | None = None):
  """A set-out's world: the house with the humanoid standing at its start,
  the counter and the prop on it -- the chest (`SetOut`), or a check's
  (`DrawerSetOut`'s and the others', #525: its own `attach`). Returns the
  model, its data and the humanoid's body (`HumanoidBody`), its stance
  commissioned where it stands, drawing `noise`'s noise (`senses.Noise`:
  None, the robot's own; an attempt's is its set-out's, `attempts.noise_of`)."""
  from pluggybot.body import body_for
  model = model_of(so)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  humanoid = body_for(model, data, policy=policy, noise=noise)
  humanoid.start_at(*so.start)
  return model, data, humanoid


def model_of(so):
  """A set-out's world compiled (`world`'s), no body built: what its scene
  is read off (#530)."""
  from pluggybot.humanoid import model as hm
  spec = mujoco.MjSpec.from_file(HOME_XML)
  frame = spec.worldbody.add_frame()
  frame.pos = [so.start[0], so.start[1], 0.0]
  frame.quat = [math.cos(so.start[2] / 2), 0.0, 0.0, math.sin(so.start[2] / 2)]
  spec.attach(hm.attachable(), prefix="", frame=frame)
  if so.counter is not None:
    cx, cy, cyaw = so.counter
    body = spec.worldbody.add_body(name="counter", pos=[cx + COUNTER_D / 2, cy, 0.0],
                                   quat=[math.cos(cyaw / 2), 0.0, 0.0, math.sin(cyaw / 2)])
    body.add_geom(name="counter", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[COUNTER_D / 2, COUNTER_W / 2, COUNTER_H / 2], pos=[0, 0, COUNTER_H / 2],
                  rgba=[0.86, 0.85, 0.82, 1])
  if isinstance(so, SetOut):
    ch.attach_chest(spec, so.lid, so.chest[:2], so.chest[2], z=COUNTER_H)
  else:
    so.attach(spec)
  fix_static_inertials(spec)
  from pluggybot import sleeping
  from pluggybot.telemetry.protocol import ROBOT_ROOT
  sleeping.enable(spec, (ROBOT_ROOT,))   # what rests asleep, the robot never (#779)
  spec.visual.map.znear = NEAR_M / spec.stat.extent
  return spec.compile()


def scene(model, cameras: dict | None = None) -> dict:
  """A set-out's world as the site draws it (`telemetry.scene`, named
  `WORLD`): the house's hints, and `cameras` -- `{role: camera}`, the head
  camera a person sees the robot's view through (#530)."""
  import json
  from pathlib import Path
  from pluggybot.telemetry.scene import scene_dict
  meta = json.loads(Path(HOME_META).read_text())
  return scene_dict(model, WORLD, meta=meta, cameras=cameras)


def knob_world(model, data, name: str = "chest") -> np.ndarray:
  """Where the knob truly is, its centre: our grading's."""
  return data.xpos[model.body(f"{name}_knob_body").id].copy()


def pads_hold(model, data, side: str, name: str = "chest") -> bool:
  """Whether both of the gripper's pads truly touch the knob: our grading
  of the grip the robot judged by its own reading."""
  from pluggybot.humanoid import model as hm
  knob = model.geom(f"{name}_knob").id
  touching = set()
  for i in range(data.ncon):
    c = data.contact[i]
    for jaw in hm.JAWS:
      pad = model.geom(f"{side}_{jaw}_pad").id
      if {int(c.geom1), int(c.geom2)} == {knob, pad}:
        touching.add(jaw)
  return len(touching) == 2
