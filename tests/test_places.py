"""Places, not coordinates (issue #419): a job says which house a task area
is in and how to find it, and the robot finds the area's tag, remembers it,
and approaches it by sight. Each rule pinned as cheaply as it fails:

  1. THE MEMORY (`mapping/places.py`): merged by tag, following new looks;
     its facing off the row, else the tag, else the view; the row's drawing
     puts a sign not yet seen; forgotten at a true death, kept by a restart.
  2. THE SIGNS: in the humanoids' house where the drawing says, put in by
     the world with its robots and not by the house's generator.
  3. THE WALKING LOOK is paid for by walking (`humanoid/places.py`; a look
     and a restart are `test_humanoid_places.py`'s).
  4. THE SEARCH: where the row says first, then the address, then outward
     from the address -- never outward from the robot; a look from where it
     should be that the other robot stands across waits for it (#783); with no
     LIDAR, a room a look round had in open sight is not one unseen (#837).
  5. THE VERBS, THE OFFER, THE MIND'S VIEW, THE TRUE DEATH.

A search across the house is flown by `scripts/solve.py --feature drawer`;
no flight of one is in the suite.
"""

import copy
import json
import math
import re

import mujoco
import numpy as np
import pytest

from pluggybot import tick
from pluggybot.activity import cage
from pluggybot.economy.ledger import Ledger
from pluggybot.economy.tasks import KINDS
from pluggybot.home import jobs
from pluggybot.home import places as addresses
from pluggybot.home import world as home
from pluggybot.humanoid import places as lp
from pluggybot.humanoid import world as hw
from pluggybot.humanoid.body import HumanoidBody
from pluggybot.lifecycle import (HUMANOID_HOME, overseer_context, places_context,
                                 world_config, world_facts)
from pluggybot.mapping.occupancy_grid import GRAZE_M
from pluggybot.mapping.places import Fixture, Places
from pluggybot.mind import overseer as ov
from pluggybot.procedure import steps as st
from pluggybot.home.areas import area_ids
from pluggybot.perception.tags import (BLOCK_TAG_IDS, BOARD_TAG_IDS, LABEL_TAG_IDS,
                                       MASS_TAG_IDS, PLACE_TAG_IDS, PLATE_TAG_IDS)
from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path

SHOCK, FEED, TOY = (cage.PLATE_TAGS[n] for n in ("shock", "feed", "toy"))
SOUTH = -math.pi / 2


def _row() -> Places:
  return Places(ids=PLATE_TAG_IDS, fixtures=(cage.sign_row(),))


def _sign(name: str) -> tuple[float, float]:
  return cage.sign_xy(home.LAB_CAGE_XY, name)


# ---- 1. the memory ----------------------------------------------------------------


def test_a_place_is_one_tag_merged_by_identity_and_follows_new_looks():
  """RackFinder's rule: a decoded id is the same place wherever the frame
  put it -- gated by distance, a drifted look made a second landmark -- and
  a new look carries a floored weight, so a drifted belief re-learns it."""
  p = _row()
  assert p.see(99, 1.0, 1.0, 0.0, SOUTH) is None and len(p) == 0, "not a place"
  p.see(FEED, 1.0, 2.0, 0.0, 0.0)
  p.see(FEED, 3.0, 2.0, 1.0, 0.0)              # 2 m off: the same place, blended
  assert len(p) == 1 and p.get(FEED).n == 2 and p.get(FEED).x == pytest.approx(2.0)
  for t in range(2, 40):
    p.see(FEED, 3.0, 2.0, float(t), 0.0)
  assert p.get(FEED).x == pytest.approx(3.0, abs=1e-3), "stuck in the old frame"
  assert p.get(FEED).seen_t == 39.0 and p.get(FEED).first_t == 0.0


def test_a_facing_comes_off_the_row_then_the_tag_then_the_view():
  p = _row()
  sx, sy = _sign("feed")
  p.see(FEED, sx, sy, 0.0, view=-1.2)
  assert p.facing(FEED) == (-1.2, "view")
  p.see(FEED, sx, sy, 1.0, view=-1.2, tag_facing=SOUTH + 0.01)
  f, src = p.facing(FEED)
  assert src == "tag" and f == pytest.approx(SOUTH + 0.01)
  # a second sign of the row: the facing off their baseline, whatever the
  # tag's own rotation said
  tx, ty = _sign("toy")
  p.see(TOY, tx, ty, 2.0, view=-2.5)
  f, src = p.facing(FEED)
  assert src == "fixture" and f == pytest.approx(SOUTH, abs=1e-6)
  assert p.facing(TOY) == (pytest.approx(SOUTH, abs=1e-6), "fixture")


def test_a_sign_not_yet_seen_is_where_the_rows_drawing_puts_it():
  """How a robot that has read one sign walks to the next rather than
  searching the room for it -- the drawing is the directions' ("a metre
  apart, from left to right...")."""
  p = _row()
  assert p.expected(FEED) is None, "nothing to go on"
  sx, sy = _sign("shock")
  p.see(SHOCK, sx, sy, 0.0, view=SOUTH + 0.3, tag_facing=SOUTH)
  fx, fy, ff = p.expected(FEED)
  assert (fx, fy) == pytest.approx(_sign("feed"), abs=1e-6) and ff == pytest.approx(SOUTH)
  # ...off two, fitted: a rotated row stays a row
  q = Places(ids=PLATE_TAG_IDS, fixtures=(Fixture(layout={35: (-1.0, 0.0), 36: (0.0, 0.0),
                                                           37: (1.0, 0.0)}, facing=SOUTH),))
  c, s = math.cos(0.4), math.sin(0.4)
  q.see(35, -c, -s, 0.0, view=0.0)
  q.see(37, c, s, 0.0, view=0.0)
  x, y, f = q.expected(36)
  assert (x, y) == pytest.approx((0.0, 0.0), abs=1e-9) and f == pytest.approx(SOUTH + 0.4)


def test_a_walk_back_to_a_sign_read_alone_goes_to_the_side_it_was_seen_from():
  """...never to the front its own turn gives, which may be no floor the robot
  has stood on (a shelf label's is inside the next shelves): by that front the
  place card took 4.1 s to find again, not 2.0 (medians of six). What a program
  reads is the sign's own turn all the same, and two signs of a row give both."""
  p = _row()
  sx, sy = _sign("feed")
  p.see(FEED, sx, sy, 0.0, view=-1.2, tag_facing=SOUTH)
  assert p.facing(FEED) == (SOUTH, "tag") and p.expected(FEED) == (sx, sy, -1.2)
  p.see(TOY, *_sign("toy"), 1.0, view=-2.5)
  assert p.facing(FEED)[1] == "fixture"
  assert p.expected(FEED) == (sx, sy, pytest.approx(SOUTH, abs=1e-6))


def test_a_walk_back_goes_no_further_round_a_sign_than_it_is_sure_to_be_read_from():
  """Sent back to the 63 deg off its face it was last read from, a robot looked
  at a shelf label from 68, where none is read, and the find ran out of its 300
  s. Its own turn known, the walk stops 50 deg round, on the same side."""
  for face in (SOUTH, math.pi):                 # ...a shelf label's lies on the wrap
    for off in (-88.0, -63.0, -50.5, 50.5, 63.0, 88.0):
      p = _row()
      p.see(FEED, 1.0, 2.0, 0.0, view=math.remainder(face + math.radians(off), math.tau),
            tag_facing=face)
      x, y, side = p.expected(FEED)
      assert (x, y) == (1.0, 2.0) and p.facing(FEED) == (face, "tag")
      assert math.degrees(math.remainder(side - face, math.tau)) == pytest.approx(
        math.copysign(50.0, off)), (face, off)


def test_a_sign_last_seen_from_near_its_front_is_walked_back_to_there_to_the_bit():
  """Within the 50 deg the walk back is where it was seen from, unchanged, and
  so it is from anywhere where no look has settled the sign's turn."""
  for face in (SOUTH, math.pi):
    for off in (-49.9, -47.3, 0.0, 0.3, 30.5, 49.8):
      p = _row()
      view = math.remainder(face + math.radians(off), math.tau)
      p.see(FEED, 1.0, 2.0, 0.0, view=view, tag_facing=face)
      assert p.expected(FEED) == (1.0, 2.0, view), (face, off)
  for view in (-3.1, SOUTH + 1.4, 0.0, 2.9):
    p = _row()
    p.see(FEED, 1.0, 2.0, 0.0, view=view)
    assert p.facing(FEED) == (view, "view") and p.expected(FEED) == (1.0, 2.0, view)


def test_a_true_death_forgets_the_places_and_a_restart_keeps_them():
  p = _row()
  sx, sy = _sign("feed")
  p.see(FEED, sx, sy, 5.0, view=SOUTH, tag_facing=SOUTH)
  state = json.loads(json.dumps(p.kept_state()))           # rides a JSON file
  q = _row()
  q.restore_kept(state + [{"tag": 99, "x": 0, "y": 0, "seenT": 0, "firstT": 0}])
  # ...and how many looks settled its turn: at none, the next would count whole
  assert [(r.tag, r.x, r.y, r.tag_facing, r.facings) for r in q] == [(FEED, sx, sy, SOUTH, 1)]
  p.forget()
  assert len(p) == 0 and p.expected(FEED) is None


def test_an_older_saves_own_turn_of_a_tag_is_not_read_back():
  """Before a tag's turn was solved upright (`perception.plumb`) a look's could
  be mirrored or reversed, and was blended in at a quarter a look: a save that
  holds one gives back the place and where it was seen from, and the next look
  that settles its turn counts whole, the one after it a half."""
  p = _row()
  p.restore_kept([{"tag": FEED, "x": 1.0, "y": 2.0, "seenT": 5.0, "firstT": 1.0, "n": 12,
                   "view": -1.2, "tagFacing": 1.5, "facings": 9}])
  assert p.facing(FEED) == (-1.2, "view") and p.get(FEED).n == 12
  p.see(FEED, 1.0, 2.0, 6.0, view=-1.2, tag_facing=SOUTH)
  assert p.facing(FEED) == (SOUTH, "tag")
  p.see(FEED, 1.0, 2.0, 7.0, view=-1.2, tag_facing=SOUTH + 0.1)
  assert p.facing(FEED)[0] == pytest.approx(SOUTH + 0.05)


# ---- 2. the signs ------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
  return hw.home_spec().compile()


def test_every_places_tag_hangs_plumb_and_on_nothing_that_can_tip(world):
  """A look solves a place's tag UPRIGHT (`perception.plumb`), so each of them
  is: the signs, the counter's row, the card, the shelf's labels, the rack's
  and the checkout's, as the house stands and as each job sets its things out.
  One put up leaning, or on a thing with a joint, would get a confident wrong
  turn off some looks."""
  m = copy.deepcopy(world)                                 # a set-out writes into its model
  d = mujoco.MjData(m)
  ids, _ = lp.place_tags(m)

  def out() -> set:
    """Every one of them read upright and on no joint; those over the floor."""
    mujoco.mj_kinematics(m, d)
    over = set()
    for tag in ids:
      plates = np.flatnonzero(m.geom_matid == m.material(f"tagmat{tag}").id)
      assert len(plates), tag
      for g in plates:
        ups = np.abs(d.geom_xmat[g].reshape(3, 3)[2])      # how upright each of its axes is
        thin = int(np.argmin(m.geom_size[g]))
        assert ups[thin] < 1e-6 and max(np.delete(ups, thin)) > 1 - 1e-6, (tag, ups)
        assert m.body_weldid[m.geom_bodyid[g]] == 0, tag
        if d.geom_xpos[g][2] > 0:
          over.add(tag)
    return over
  stand = out()
  assert set(ids) - stand == {*PLACE_TAG_IDS, *LABEL_TAG_IDS}, "those put away between their jobs"
  for target, of in jobs.targets().items():
    for kind in (k for k, spec in KINDS.items() if spec.target_kind == of):
      jobs.area_of(target).set_out(m, d, target, 3, kind=kind)
      stand |= out()
  assert stand == set(ids), "every one read where a robot sees it"


def test_the_signs_stand_where_the_rows_drawing_says_and_only_with_its_robots(world):
  m = world
  for name in cage.PLATE_NAMES:
    b = m.body(f"lab_{name}_sign").id
    assert tuple(m.body_pos[b][:2]) == pytest.approx(_sign(name))
    tag = m.geom(f"lab_{name}_sign_tag").id
    assert m.mat(int(m.geom_matid[tag])).name == f"tagmat{cage.PLATE_TAGS[name]}"
    # ...the pad the drawing puts in front of it is the plate
    pad = m.body_pos[m.body(f"lab_{name}_plate").id][:2]
    assert cage.pad_from_sign(*_sign(name), SOUTH) == pytest.approx(tuple(pad))
  layout = cage.sign_row().layout
  for name in cage.PLATE_NAMES:
    lx, ly = layout[cage.PLATE_TAGS[name]]
    assert (home.LAB_CAGE_XY[0] + lx, home.LAB_CAGE_XY[1] + ly) == pytest.approx(_sign(name))
  house = mujoco.MjModel.from_xml_path("models/home_world.xml")
  assert mujoco.mj_name2id(house, mujoco.mjtObj.mjOBJ_BODY, "lab_feed_sign") < 0, \
    "the signs are the world with its robots', not the house generator's"


# ---- 3. the walking look ------------------------------------------------------------


def _humanoid(model, x=25.0, y=2.0, yaw=math.pi / 2):
  """A humanoid stood at (x, y) facing `yaw` in the house, its map empty."""
  body = HumanoidBody(model, mujoco.MjData(model), realtime=False,
                      grid_bounds=world_config(HUMANOID_HOME)["grid_bounds"])
  body.start_at(x, y, yaw)
  return body


def test_the_walking_look_is_paid_for_by_walking(world):
  """A look is a render (32 ms on the served box): a robot standing still
  spends none, and walking or turning buys one at most every
  `LOOK_EVERY_S`; getting up, it looks not at all."""
  from types import SimpleNamespace
  body = _humanoid(world)
  m = body.mission
  looks = []
  m._nav_tags = SimpleNamespace(detect=lambda data: looks.append(float(m.data.time)) or {},
                                close=lambda: None)

  def moved(ahead=0.0, turned=0.0):
    x, y, th = m.pose
    m._set_pose(x + ahead, y, th + turned)
  try:
    m._place_step()
    assert len(looks) == 1, "the first step looks"
    m.data.time += 30.0
    m._place_step()
    assert len(looks) == 1, "standing still bought a render"
    moved(ahead=lp.LOOK_MOVED_M + 0.05)
    m._place_step()
    assert len(looks) == 2
    moved(turned=lp.LOOK_TURNED_RAD + 0.05)
    m._place_step()
    assert len(looks) == 2, "sooner than LOOK_EVERY_S"
    m.data.time += lp.LOOK_EVERY_S
    m._place_step()
    assert len(looks) == 3
    m.data.time += 10.0
    moved(ahead=2.0)
    m.legs = "getup"
    m._place_step()
    assert len(looks) == 3, "getting up it does not look"
  finally:
    body.close()


# ---- 4. the search ------------------------------------------------------------------


def test_the_search_goes_out_from_the_address_not_from_the_robot():
  """Nearest the ROBOT first walked the first flight out of the house and
  into the street (600 s, not found); round the address, the house is."""
  near, never = (10.0, 0.0), lambda x, y: False
  first = lp.next_viewpoint(near, (-50.0, 0.0), [], set(), never)
  assert first == near
  second = lp.next_viewpoint(near, (-50.0, 0.0), [], {first}, never)
  assert math.dist(second, near) == pytest.approx(lp.SEARCH_STEP_M)
  assert second == (near[0] - lp.SEARCH_STEP_M, near[1]), "a tie goes to the robot's side"
  # ...covered, tried and walled viewpoints are skipped, and the lattice ends
  def walls(x, y):
    return x > near[0]
  seen = [near]
  tried = set()
  while (vp := lp.next_viewpoint(near, (0.0, 0.0), seen, tried, walls)) is not None:
    assert vp[0] <= near[0] and math.dist(vp, near) <= lp.SEARCH_RADIUS_M + 1e-9
    assert math.dist(vp, near) >= max((math.dist(v, near) for v in tried), default=0.0) - 1e-9
    tried.add(vp)
  assert near not in tried and len(tried) > 5
  # ...and the MAP BEFORE THE LATTICE: a frontier -- a door into a room not
  # yet seen -- beats every lattice point, the nearest the address first;
  # a lattice point already looked over does not count
  door, far_door = (near[0] + 4.0, near[1]), (near[0] - 6.0, near[1])
  assert lp.next_viewpoint(near, near, [], [], never, [far_door, door]) == door
  assert lp.next_viewpoint(near, near, [], [door], never, [far_door, door]) == far_door
  assert lp.next_viewpoint(near, near, [], [], never, [(near[0] + 9.0, near[1])]) == near, \
      "a frontier beyond the radius"
  over = lp.next_viewpoint(near, near, [], [], never, seen=lambda x, y: math.dist((x, y), near) < 3)
  assert math.dist(over, near) >= 3, "a lattice point it had looked over"


def test_the_search_walks_to_floor_it_has_not_looked_at_before_a_frontier_the_long_way_round():
  """#403: after an explore the only frontiers near the facility's address
  were outside it -- near in a straight line, a long walk by the way in --
  and the lab's floor, mapped through its door and never looked at, came
  after every one of them: three finds of three failed. The robot's own
  floor it has not looked at stands beside its frontiers, and the WALK
  from the address orders them."""
  near, never = (0.0, 0.0), lambda x, y: False
  outside = (4.0, 0.0)                              # a frontier through the wall

  def walk(x, y):
    return 20.0 if x > 3.0 else math.hypot(x, y) + 2.0

  def lab(x, y):
    return y > 4.0                                  # mapped, never looked at
  assert lp.next_viewpoint(near, near, [near], [], never, [outside], walk=walk,
                           known=lab) == (0.0, 5.0)
  # premise: by the straight line, with no floor known, the frontier wins
  assert lp.next_viewpoint(near, near, [near], [], never, [outside]) == outside
  # ...a point no walk reaches comes after every one a walk does, and is
  # still one: a drifted map can cut the walk's field short
  def shut(x, y):
    return math.inf if y > 4.0 else walk(x, y)
  assert lp.next_viewpoint(near, near, [near], [], never, [outside], walk=shut,
                           known=lab) == outside
  assert lp.next_viewpoint(near, near, [near], [outside], never, [outside], walk=shut,
                           known=lab) == (0.0, 5.0)
  # ...and the lattice in the unknown only once the robot's own floor is done
  assert lp.next_viewpoint(near, near, [near], [outside], never, [outside], walk=walk,
                           known=lab) == (0.0, 5.0)
  unknown = lp.next_viewpoint(near, near, [near], [outside], never, [outside], walk=walk,
                              known=lambda x, y: False)
  assert unknown is not None and not lab(*unknown)


def test_looked_over_is_in_sight_and_the_walk_goes_round_by_the_door(world):
  """A look-around marks floor looked over only with no wall between (#403:
  a look in the lobby had marked the lab's floor, 3 m off through a wall,
  looked over), and the walk from the address is the planner's -- round a
  wall by its door, never the straight line through it."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  try:
    g = m.grid
    x0, y0 = g.world_to_cell(16.0, -4.0)
    x1, y1 = g.world_to_cell(24.0, 4.0)
    g.grid[y0:y1, x0:x1] = -5.0                     # mapped floor
    wx, wy0 = g.world_to_cell(21.0, -4.0)
    _, wy1 = g.world_to_cell(21.0, 2.5)
    g.grid[wy0:wy1, wx:wx + 2] = 5.0                # a wall, its door north of it
    wall, seen, frontier, walk, known = m._search_map([(20.0, 0.0)], (20.0, 0.0))
    assert known(22.5, 0.0) and not seen(22.5, 0.0), "looked over through a wall"
    assert seen(19.0, 0.0) and seen(20.0, 2.0)
    assert walk(19.0, 0.0) == pytest.approx(1.0, abs=0.3)
    assert walk(22.5, 0.0) > 6.0, "the walk went through the wall"
  finally:
    body.close()


def test_a_find_goes_where_the_row_says_then_to_the_address_then_round_it(world):
  """The order, on a body whose walks and looks are stubbed: the feed plate
  not yet seen but the shock plate's sign read, the first walk is to where
  the row puts the feed plate's standoff; then the address; then the
  lattice round it, the address itself first. And its own interrupt ends
  it, as it ends a walk."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  went = []

  def drive(x, y, timeout=90.0, stop=None):
    went.append((round(x, 3), round(y, 3)))
    return tick.result(False)

  try:
    m.drive_to_routine = drive
    m.face_routine = lambda h: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = lambda stop: tick.result(False)
    sx, sy = _sign("shock")
    m.places.see(SHOCK, sx, sy, 0.0, view=SOUTH, tag_facing=SOUTH)
    near = (25.2, -2.4)
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0))
    fx, fy = _sign("feed")
    assert went[0] == pytest.approx((fx, fy - lp.STANDOFF_M), abs=1e-3)
    assert went[1] == near and went[2] == near
    assert math.dist(went[3], near) == pytest.approx(lp.SEARCH_STEP_M)
    # ...and every walk going nowhere, it gave up (the next test)
    assert rec["why"] == "gave up" and rec["guesses"] == 1 and not rec["found"]
    went.clear()
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0, stop=lambda: bool(went)))
    assert rec["why"] == "interrupted" and len(went) == 1
  finally:
    body.close()


def test_a_find_whose_walks_took_it_nowhere_to_look_from_gave_up(world, monkeypatch):
  """#439, the find's turn: on afb473a two feeds failed at the find in 23 s,
  the other robot resting in front of the dock with nowhere to step. Every
  walk gave up where it stood, the lattice ran out, and the find said it
  had looked from every place near there; told so of a board, Rowan took
  its tags for moved. A search none of whose viewpoints' walks took it
  anywhere new to look from GAVE UP, keeping its last walk -- from where it
  stood, or from the address it did reach -- and one whose walks got
  somewhere and looked there is still not found. Its trail keeps every
  walk and look, the looks where they always were."""
  monkeypatch.setattr(lp, "SEARCH_RADIUS_M", lp.SEARCH_STEP_M)   # nine viewpoints, not 49
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  near, at = (25.2, -2.4), [(20.0, 0.0)]

  def stuck(x, y, timeout=90.0, stop=None):
    m.last_drive = {"why": "peer", "goal": (x, y), "seconds": 0.0,
                    "shortM": round(math.dist(at[0], (x, y)), 3), "peerAt": "here",
                    "peerM": 0.1, "peerXY": (20.1, 0.0), "peerDown": False, "peerRests": True}
    return tick.result(False)

  def arrives(x, y, timeout=90.0, stop=None):
    at[0] = (x, y)
    m.last_drive = {"why": "", "goal": (x, y), "seconds": 5.0, "shortM": 0.0}
    return tick.result(True)

  def looked_at(rec):
    return [e["lookedAt"] for e in rec["trail"] if "lookedAt" in e]

  try:
    m.face_routine = lambda h: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = lambda stop: tick.result(False)
    m.pose_xy = lambda: at[0]
    m.drive_to_routine = stuck
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0))
    assert rec["why"] == "gave up" and rec["arounds"] == 1 and rec["viewpoints"] > 1
    walks = [w for w in rec["trail"] if "to" in w]
    assert rec["walk"] == walks[-1] and rec["walk"]["why"] == "peer"
    assert walks[0]["to"] == "address" and walks[0]["goal"] == near
    assert {w["to"] for w in walks[1:]} == {"viewpoint"}
    assert looked_at(rec) == [[20.0, 0.0]]
    assert len(rec["err"]) == 3, "where the belief stood, for the trace"
    # ...and from the address it walked to, every viewpoint's walk going nowhere
    m.drive_to_routine = lambda x, y, **kw: (arrives if (x, y) == near else stuck)(x, y, **kw)
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0))
    assert rec["why"] == "gave up" and looked_at(rec) == [list(near)] and rec["viewpoints"] > 1
    m.drive_to_routine = arrives
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0))
    assert rec["why"] == "not found" and rec["arounds"] > 1 and "walk" not in rec

    def sees(x, y, timeout=90.0, stop=None):
      m.places.see(FEED, *_sign("feed"), float(m.data.time), view=SOUTH, tag_facing=SOUTH)
      assert stop()
      m.last_drive = {"why": "interrupted", "goal": (x, y), "seconds": 9.0, "shortM": 3.0}
      return tick.result(False)
    m.drive_to_routine = sees
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0))
    assert rec["why"] == "found" and rec["trail"] == [
      {"to": "address", "why": "found", "goal": near, "seconds": 9.0, "shortM": 3.0}], (
      "a walk the sighting stopped, said as one")
  finally:
    body.close()


def test_a_find_its_interrupt_stopped_goes_on_with_its_search(world):
  """#692's review: a find its interrupt's `stop` ended goes on with its
  search where its verb carries it on (`resume`): the walk the stop cut
  short is taken again, and nowhere it walked to or looked round from is
  walked to or looked round from again -- its record one find, its seconds
  the searching alone, the ask none of them. Begun afresh, it walked back
  to the address and looked round again where it had. Shown to fail with
  every find begun afresh."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  near, at, went, looked, due = (25.2, -2.4), [(20.0, 0.0)], [], [], [False]

  def drive(x, y, timeout=90.0, stop=None):
    went.append((round(x, 3), round(y, 3)))
    m.data.time += 5.0
    due[0] = due[0] or len(went) == 3           # ...on its way to its second viewpoint
    if len(went) == 5:                          # ...and on its way to its third, seen
      m.places.see(FEED, *_sign("feed"), float(m.data.time), view=SOUTH, tag_facing=SOUTH)
    if stop is not None and stop():
      m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": 5.0, "shortM": 1.0}
      return tick.result(False)
    at[0] = (x, y)
    m.last_drive = {"why": "", "goal": (x, y), "seconds": 5.0, "shortM": 0.0}
    return tick.result(True)

  def look_round(stop):
    looked.append(at[0])
    return tick.result(False)

  try:
    m.drive_to_routine = drive
    m.face_routine = lambda h: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = look_round
    m.pose_xy = lambda: at[0]
    first = body.run(m.find_routine(FEED, near=near, patience=600.0, stop=lambda: due[0]))
    assert first["why"] == "interrupted" and len(went) == 3, (first, went)
    due[0] = False
    m.data.time += 7.0                          # the ask, carried on
    rec = body.run(m.find_routine(FEED, near=near, patience=585.0, stop=lambda: due[0],
                                  resume=True))
    assert went[0] == near and went.count(near) == 1, "the address walked to again"
    assert went[3] == went[2], "the walk its stop cut short, taken again"
    assert looked == [near, went[1], went[2]], "a look round where it had looked"
    assert rec is first and rec["why"] == "found", rec
    assert (rec["viewpoints"], rec["arounds"]) == (3, 3)
    assert rec["seconds"] == pytest.approx(5 * 5.0), "the searching alone"
    assert [e.get("to") or "look" for e in rec["trail"]] == [
      "address", "look", "viewpoint", "look", "viewpoint", "viewpoint", "look", "viewpoint"]
    assert rec["trail"][4]["why"] == "interrupted"
  finally:
    body.close()


def test_a_find_out_of_time_as_its_stop_comes_due_is_out_of_time(world):
  """#692's second review: a find whose patience runs out on the step its
  interrupt comes due is out of time -- no search left to ask about, none
  kept to go on with -- where it read "interrupted" and its verb asked
  about a find that was over. And a robot that forgets its world forgets a
  search its stop kept. Shown to fail with the stop read first."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  due = [False]

  def drive(x, y, timeout=90.0, stop=None):
    m.data.time += timeout                      # its walk takes all that is left
    due[0] = True                               # ...and the interrupt comes due
    m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": timeout,
                    "shortM": 1.0}
    return tick.result(False)

  try:
    m.drive_to_routine = drive
    m.face_routine = lambda h: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = lambda stop: tick.result(False)
    rec = body.run(m.find_routine(FEED, near=(25.2, -2.4), patience=60.0, stop=lambda: due[0]))
    assert rec["why"] == "out of time" and m._find_kept is None, rec
    m._find_kept = {"tag": FEED}
    body.forget_world()
    assert m._find_kept is None
  finally:
    body.close()


def test_a_find_ends_on_its_patience_and_hands_each_walk_only_what_is_left(world):
  """Each walk is handed what is LEFT of the find's patience, never more
  (a 1 s floor walked a program past its budget), and asks the find's time
  as it goes; the find says it ran out, at its patience and not after."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  timeouts, halted = [], []

  def drive(x, y, timeout=90.0, stop=None):
    timeouts.append(round(timeout, 3))
    m.data.time += min(timeout, 60.0)          # every walk takes a minute
    halted.append(bool(stop()))
    return tick.result(False)

  try:
    m.drive_to_routine = drive
    m.face_routine = lambda h: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = lambda stop: tick.result(False)
    t0 = float(m.data.time)
    rec = body.run(m.find_routine(FEED, near=(25.2, -2.4), patience=120.5))
    assert timeouts == [120.5, 60.5, 0.5], "the address, a viewpoint, and what was left"
    assert halted == [False, False, True], "a walk is told when the time is up"
    assert rec["why"] == "out of time" and not rec["found"]
    assert float(m.data.time) - t0 == pytest.approx(120.5)
  finally:
    body.close()


def test_a_walk_to_where_a_place_should_be_is_given_what_a_walk_that_long_needs(world):
  """#698: from the mall's station the counter's remembered place is a 43 m
  walk, and its walk's 90 s ran out 5.8-11.4 m short -- the robot looked
  round where it stopped, then walked to the address: 20-150 s of a far
  claim. The walk to where a place should be is given `GUESS_WALK_S_M` a
  metre of the walk there over its map, a near one `VIEWPOINT_PATIENCE_S`,
  and never more than the find has left. Shown to fail with the 90 s cap."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  sx, sy = _sign("feed")
  standoff = (sx, sy - lp.STANDOFF_M)
  timeouts, walks, metres = [], [], [43.0]

  def drive(x, y, timeout=90.0, stop=None):
    timeouts.append(timeout)
    m.places.see(FEED, sx, sy, float(m.data.time), view=SOUTH, tag_facing=SOUTH)
    return tick.result(True)                    # ...and there it is

  def walk_m(x, y):
    walks.append((x, y))
    return metres[0]

  try:
    m.drive_to_routine = drive
    m.face_routine = lambda h: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = lambda stop: tick.result(False)
    m.walk_m = walk_m
    m.places.see(FEED, sx, sy, 0.0, view=SOUTH, tag_facing=SOUTH)    # where it was found
    m.data.time = 10.0
    rec = body.run(m.find_routine(FEED, near=(25.2, -2.4), patience=600.0))
    assert rec["why"] == "found" and rec["guesses"] == 1 and rec["remembered"]
    assert timeouts == [pytest.approx(lp.GUESS_WALK_S_M * 43.0)]
    assert walks == [pytest.approx(standoff)], "the walk measured to the standoff walked to"
    for patience, metres[0], given in ((200.0, 43.0, 200.0),
                                       (600.0, 5.0, lp.VIEWPOINT_PATIENCE_S)):
      timeouts.clear()
      m.data.time += 1.0
      body.run(m.find_routine(FEED, near=(25.2, -2.4), patience=patience))
      assert timeouts == [pytest.approx(given)], (patience, metres[0])
  finally:
    body.close()


def test_a_walk_is_measured_over_the_map_round_a_wall_by_its_door(world):
  """`Navigator.walk_m`, what a guess's patience is sized by (#698): the
  walk the planner would take, round a wall by its door; the straight line
  where no walk reaches; and a goal past the grid's low edges reached by
  no walk at all -- read off a slice that wrapped round the field, it was
  the robot's own cell, 0 m."""
  body = _humanoid(world, 20.0, 0.0, 0.0)
  m = body.mission
  try:
    g = m.grid
    x0, y0 = g.world_to_cell(16.0, -4.0)
    x1, y1 = g.world_to_cell(26.0, 4.0)
    g.grid[y0:y1, x0:x1] = -5.0                     # mapped floor
    wx, wy0 = g.world_to_cell(21.0, -4.0)
    _, wy1 = g.world_to_cell(21.0, 2.5)
    g.grid[wy0:wy1, wx:wx + 2] = 5.0                # a wall, its door north of it
    assert 6.0 < m.walk_m(22.5, 0.0) < 10.0, "the walk went through the wall"
    assert m.walk_m(19.0, 0.0) == pytest.approx(1.0, abs=0.3)
    bx0, by0 = g.world_to_cell(23.0, -3.5)
    bx1, by1 = g.world_to_cell(25.5, -1.0)
    g.grid[by0:by1, bx0:bx1] = 5.0                  # a closed room's walls...
    g.grid[by0 + 2:by1 - 2, bx0 + 2:bx1 - 2] = -5.0   # ...round its floor
    assert m.walks_m({"in": (24.25, -2.25)})["in"] == math.inf
    assert m.walk_m(24.25, -2.25) == pytest.approx(math.hypot(4.25, 2.25)), "the straight line"
    assert m.walks_m({"off": (g.x_min - 5.0, g.y_min - 5.0)})["off"] == math.inf
  finally:
    body.close()


# ---- 4b. the other robot across a look (#783) ---------------------------------------------

#: The chest's sign on the storeroom counter's row (`storeroom.TAGS`), and the other robot.
CHEST, R2 = 60, "r2_pluggybot"


class _Across:
  """#783's scene on stubbed walks and looks: the chest's sign remembered where it is, its
  standoff `lp.STANDOFF_M` out of its face; each walk takes 10 s and each look round 30 s,
  looking at its end; the other robot (`R2`) resting 0.86 m out of the sign's face and 0.18 m
  off its line -- where Rowan stood on 11-28 (`out`, `off`) -- seen by this robot's LIDAR
  (`seen_at`), until
  `leaves` s into the find, when it stands 2 m along the wall. A look sees the sign only from
  within 0.3 m of its standoff, with nobody standing within 0.3 m of the line to it (and never
  where `hide` says it is not decoded). `kc` sets the other robot's `KeepClear` fields; at
  `aside_at` s into the find, a wait's hold finds itself asked 2 m aside (it rests standing).
  A wait's hold steps whole physics steps, as `_drive_routine` does."""

  def __init__(self, world, leaves=math.inf, seen=True, hide=False, off=0.18, out=0.86,
               kc=None, aside_at=None):
    from pluggybot.home import storeroom
    self.tx, self.ty, _, self.facing = storeroom.tag_at("chest")
    c, s = math.cos(self.facing), math.sin(self.facing)
    self.sx, self.sy = self.tx + lp.STANDOFF_M * c, self.ty + lp.STANDOFF_M * s
    self.at = (self.tx + out * c - off * s, self.ty + out * s + off * c)
    self.away = (self.at[0] - 2.0 * s, self.at[1] + 2.0 * c)
    self.leaves, self.seen, self.hide, self.kc = leaves, seen, hide, dict(kc or {})
    self.aside_at = aside_at
    self.went, self.looked, self.held, self.looks = [], [], [], []
    self.near = (27.85, -1.15)                  # t_0928's find's address
    self.body = _humanoid(world, 22.8, -3.0, 0.0)
    m = self.m = self.body.mission
    m.drive_to_routine = self.drive
    m.face_routine = self.face
    m.look_for_places = self.look
    m._look_around_routine = self.look_round
    m._drive_routine = self.hold
    m.places.see(CHEST, self.tx, self.ty, float(m.data.time), view=self.facing,
                 tag_facing=self.facing)
    m.data.time += 5.0                          # ...seen before the find begins
    m.others = [self.peer]
    self.t0 = float(m.data.time)

  def peer(self):
    from pluggybot.body import KeepClear
    x, y = self.at
    return KeepClear(x, y, root=R2, **{"resting": True, "said": (x, y), **self.kc})

  def spend(self, s):
    m = self.m
    m.data.time += s
    if float(m.data.time) - self.t0 >= self.leaves:
      self.at = self.away
    if self.seen:
      m.seen_t[R2] = m.scanned_t = float(m.data.time)

  def standoff(self):
    return (round(self.sx, 3), round(self.sy, 3))

  def drive(self, x, y, timeout=90.0, stop=None):
    self.went.append((round(x, 3), round(y, 3)))
    if timeout < 10.0:
      self.spend(timeout)
      self.m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": timeout,
                           "shortM": 1.0}
      return tick.result(False)
    self.spend(10.0)
    self.m._set_pose(x, y, math.atan2(self.ty - y, self.tx - x))
    self.m.last_drive = {"why": "", "goal": (x, y), "seconds": 10.0, "shortM": 0.0}
    return tick.result(True)

  def face(self, heading):
    x, y, _ = self.m.pose
    self.m._set_pose(x, y, heading)
    return tick.result(True)

  def hidden(self, x, y):
    px, py = self.at
    dx, dy = self.tx - x, self.ty - y
    t = max(0.0, min(1.0, ((px - x) * dx + (py - y) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (x + t * dx), py - (y + t * dy)) < 0.3

  def look(self):
    self.looks.append(float(self.m.data.time))
    x, y, _ = self.m.pose
    if self.hide or math.hypot(x - self.sx, y - self.sy) > 0.3 or self.hidden(x, y):
      return []
    self.m.places.see(CHEST, self.tx, self.ty, float(self.m.data.time), view=self.facing,
                      tag_facing=self.facing)
    return [CHEST]

  def look_round(self, stop):
    self.looked.append(tuple(round(v, 3) for v in self.m.pose_xy()))
    self.spend(30.0)
    self.look()
    return tick.result(bool(stop()))

  def hold(self, seconds, v, w):
    assert (v, w) == (0.0, 0.0), "a wait stands still"
    self.held.append(seconds)
    self.spend(round(seconds / self.m.model.opt.timestep) * self.m.model.opt.timestep)
    if self.aside_at is not None and float(self.m.data.time) - self.t0 >= self.aside_at:
      self.aside_at = None
      x, y, th = self.m.pose
      self.m._set_pose(x + 2.0 * math.sin(self.facing), y - 2.0 * math.cos(self.facing), th)
    return tick.result(None)

  def find(self, patience, stop=None, resume=False):
    if not resume:
      self.t0 = float(self.m.data.time)
    return self.body.run(self.m.find_routine(CHEST, near=self.near, patience=patience,
                                             stop=stop, resume=resume))

  def waits(self, rec):
    return [e for e in rec["trail"] if "waitedFor" in e]

  def close(self):
    self.body.close()


def test_a_look_the_other_robot_stands_across_waits_for_it_and_looks_again(world):
  """#783: on 11-28 Rowan stood 0.9 m in front of the chest's sign for nine minutes, and
  Luca's find looked once from the sign's standoff, saw nothing, looked round and walked to
  the address and on round it, out of the room -- 45 s, then 300 s, both run out -- never
  looking from the standoff again. A look from where a place should be that a robot its
  LIDAR sees stands across waits for it, standing still, then looks again: found from the
  standoff, no walk on and no look round, its trail saying whom it waited for and how long.
  Shown to fail on the tree before it, which walked to the address and round it."""
  s = _Across(world, leaves=70.0)
  try:
    rec = s.find(patience=300.0)
    assert rec["why"] == "found" and rec["guesses"] == 1, rec
    assert s.went == [s.standoff()], "it walked on from the standoff"
    assert s.looked == [], "it looked round where a look again was all it took"
    (wait,) = s.waits(rec)
    assert wait["waitedFor"] == R2 and wait["across"] is False, wait
    assert wait["seconds"] == pytest.approx(60.0, abs=lp.HIDDEN_POLL_S + 1e-6)
    assert rec["seconds"] == pytest.approx(70.0, abs=lp.HIDDEN_POLL_S + 1e-6)
    assert s.held and max(s.held) <= lp.HIDDEN_POLL_S + 1e-9, "it reads the line again as it waits"
    assert "waited 60 s for r2_pluggybot across its look" in st.find_trace(rec), (
      "the log's trace says the wait")
  finally:
    s.close()


def test_a_look_is_waited_on_only_for_a_robot_its_lidar_sees_standing_across_it(world):
  """#783's trigger is the robot's own senses: a robot its LIDAR has not seen (`seen_at`),
  one placed only where it says it is (a `KeepClear` neither seen nor resting), one off the
  line by more than a body's width (`body.SEAT_HELD_M`), one on the line but behind the
  robot's head -- as one behind it in a queue for the same sign stands -- one down or dead
  as `others` says it (on the floor, under the line to a sign; dead, still till the world
  stands it up), or no other robot at all: none is waited for, and the find goes on at
  once, as it did, to the look round and the address. Shown to fail with the sight, the
  placement, the width or the between taken out of it, and its down and dead cases with
  either let in where the placement is read (a `KeepClear` says neither `seen` nor `resting`
  of them)."""
  from pluggybot.body import SEAT_HELD_M
  cases = {"unseen": {"seen": False}, "where it says": {"kc": {"resting": False}},
           "off the line": {"off": SEAT_HELD_M + 0.2},
           "behind its head": {"off": 0.0, "out": lp.STANDOFF_M + 0.4},
           "down": {"kc": {"down": True, "resting": False}},
           "dead": {"kc": {"dead": True, "resting": False}}, "none": {}}
  for case, how in cases.items():
    s = _Across(world, hide=True, **how)
    try:
      if case == "none":
        s.m.others = []
      rec = s.find(patience=45.0)
      assert rec["why"] == "out of time" and not s.waits(rec) and not s.held, (case, rec)
      assert s.looked == [s.standoff()] and s.went == [s.standoff(), s.near], (case, s.went)
    finally:
      s.close()
  s = _Across(world, hide=True)                 # ...and the one that is: the same scene, waited for
  try:
    rec = s.find(patience=45.0)
    assert s.waits(rec) and s.went == [s.standoff()], rec
  finally:
    s.close()


def test_a_wait_for_the_robot_across_a_look_is_bounded_and_its_interrupt_ends_it(world):
  """#783's wait comes out of the find's own patience: a robot that stays is waited for
  `HIDDEN_WAIT_S` at most, then the sign is looked at again and the search goes on as it
  did (the look round, the address); a find whose patience runs out inside the wait ends
  there, out of time, at its patience and not a step after -- off the physics steps' grid
  too, where a wait that stopped half a step short faced and looked past it -- its words
  today's; a robot asked aside as it waits (it rests standing) walks back to look again;
  and its own interrupt (#692) ends it there too, kept, and carried on the guess's step is
  taken again from its walk."""
  s = _Across(world)                            # ...it stays
  try:
    rec = s.find(patience=10.0 + lp.HIDDEN_WAIT_S + 30.0 + 10.0 + 1.0)
    (wait,) = s.waits(rec)
    assert wait["seconds"] == pytest.approx(lp.HIDDEN_WAIT_S) and wait["across"] is True, wait
    assert s.looked[0] == s.standoff() and s.went[:2] == [s.standoff(), s.near], s.went
    assert rec["why"] == "out of time"
  finally:
    s.close()
  s = _Across(world)                            # ...its patience runs out inside the wait
  try:
    class Life:
      pass
    life = Life()
    life.body, life.data, life.model = s.body, s.m.data, s.m.model
    s.t0 = float(s.m.data.time)
    out = s.body.run(st._find(life, {"tag": CHEST, "x": s.near[0], "y": s.near[1],
                                     "patience": 60.2003}))    # ...off the physics steps' grid
    rec = s.m.last_find
    assert rec["why"] == "out of time" and s.went == [s.standoff()] and not s.looked, rec
    dt = s.m.model.opt.timestep
    assert float(s.m.data.time) - s.t0 == pytest.approx(60.2003, abs=dt), "past its patience"
    assert s.waits(rec)[0]["seconds"] == pytest.approx(50.2)
    assert s.looks == [s.t0, s.t0 + 10.0], "a look again after its time was up"
    # ...and its words are today's: the wait is said in the log's trace alone
    assert out["reason"] == ("did not find tag 60 where it was last seen, nor round (27.85, -1.15) "
                             "in 60 s and ran out of time (0 looks round)"), out["reason"]
    assert "waited 50 s for r2_pluggybot across its look, still there" in out["trace"]
  finally:
    s.close()
  s = _Across(world, leaves=40.0, aside_at=20.0)   # ...asked aside as it waits: back to look
  try:
    rec = s.find(patience=120.0)
    assert rec["why"] == "found" and s.went == [s.standoff(), s.standoff()], (rec, s.went)
    assert [e.get("to") or ("wait" if "waitedFor" in e else "look") for e in rec["trail"]] == [
      "guess", "wait", "guess"]
  finally:
    s.close()
  s = _Across(world, leaves=40.0, aside_at=20.0)   # ...its time running out on that walk back
  try:
    rec = s.find(patience=45.0)
    assert rec["why"] == "out of time" and s.went == [s.standoff(), s.standoff()], (rec, s.went)
    assert max(s.looks) < s.t0 + 45.0, "a look after its time was up"
    assert float(s.m.data.time) - s.t0 == pytest.approx(45.0), "walked back past its patience"
  finally:
    s.close()
  s = _Across(world, leaves=70.0)               # ...its interrupt comes due inside the wait
  try:
    due = [False]

    def stop():
      due[0] = due[0] or float(s.m.data.time) - s.t0 >= 40.0
      return due[0]
    rec = s.find(patience=300.0, stop=stop)
    assert rec["why"] == "interrupted" and "waitedFor" in rec["trail"][-1], rec
    assert s.m._find_kept is not None and s.looks == [s.t0, s.t0 + 10.0], s.looks
    due[0] = False
    s.spend(15.0)                               # the ask, carried on
    rec = s.find(patience=260.0, stop=lambda: False, resume=True)
    assert rec["why"] == "found" and s.went == [s.standoff(), s.standoff()], (rec, s.went)
    first, again = s.waits(rec)
    assert first["across"] and not again["across"] and again["seconds"] == pytest.approx(5.0)
  finally:
    s.close()


# ---- 4c. a walk for the address whose stand-in is a detour (#787) ------------------------

#: Map words: seen free, seen solid.
FREE, WALL = -5.0, 5.0


class _Storeroom:
  """#787's scene on a map of the robot's own, laid by hand where the 11-28 flight laid it
  (B2r's dump at the address walk's first plan): a room seen free from x 18.0 to the
  counter's face, mapped at 27.30-27.40; the counter's top seen free behind it (the band's
  rays passed over it) to the east wall's inner face, mapped at 27.90-28.00; walls round
  the room, its one door at its west end; outside it unknown. The robot stands where the
  live find walked for its address, the sign's standoff; the address is the procedure's,
  the sign's coordinates, 5 cm off the wall. `kind` changes it: "near door", a door in the
  north wall by the counter; "outside seen", the floor outside the wall and the way round
  to it seen; "low", the counter's top in the depth camera's layer, not the LIDAR's free;
  "mirror", the robot outside, the wall's outer face and the outside alone seen. Its walks
  arrive at once, a look sees nothing, a look round takes 30 s."""

  def __init__(self, world, kind="", at=(26.05, -1.32), seen=True):
    self.kind = kind
    if kind == "mirror":
      at = (29.0, -1.15)
    self.body = _humanoid(world, at[0], at[1], 0.0)
    m = self.m = self.body.mission
    self.near = (27.85, -1.15)
    self.went, self.timeouts, self.arounds = [], [], []
    self.on_walk = None
    if seen:
      self.lay()
    m.drive_to_routine = self.drive
    m.face_routine = lambda heading: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = self.look_round

  def paint(self, x0, x1, y0, y1, v, layer=None):
    g = self.m.grid
    i0, j0 = g.world_to_cell(x0 + 1e-6, y0 + 1e-6)
    i1, j1 = g.world_to_cell(x1 - 1e-6, y1 - 1e-6)
    (g.grid if layer is None else layer)[j0:j1 + 1, i0:i1 + 1] = v

  def lay(self):
    p, kind = self.paint, self.kind
    if kind == "mirror":
      p(28.0, 30.0, -2.6, 0.1, FREE)            # ...the outside alone seen
      p(27.95, 28.0, -7.0, 6.0, WALL)           # ...and the wall's outer face, its 13 m
      return
    p(18.0, 27.3, -2.5, 0.0, FREE)              # the room
    p(27.3, 28.0, -0.6, 0.0, FREE)              # ...north of the counter, by the wall
    p(27.3, 27.4, -2.5, -0.6, WALL)             # the counter's face
    p(27.4, 27.9, -2.5, -0.6, FREE)             # its top, the band's rays over it
    p(27.9, 28.0, -2.6, 0.1, WALL)              # the east wall
    p(17.9, 28.0, 0.0, 0.1, WALL)               # the north wall
    p(17.9, 28.0, -2.6, -2.5, WALL)             # the south wall
    p(17.9, 18.0, -2.6, -1.6, WALL)             # the west wall, its door at y -1.6..-0.6
    p(17.9, 18.0, -0.6, 0.1, WALL)
    if kind == "near door":
      p(26.0, 27.0, 0.0, 0.1, FREE)             # a door in the north wall, by the counter
    if kind == "outside seen":
      p(28.0, 29.5, -2.6, 1.0, FREE)            # the outside of the wall...
      p(17.0, 29.5, 0.1, 1.0, FREE)             # ...and the way round to it
      p(17.0, 17.9, -1.6, 0.1, FREE)
    if kind == "low":
      p(27.4, 27.9, -2.5, -0.6, 0.0)            # its top unseen by the LIDAR...
      self.paint(27.4, 27.9, -2.5, -0.6, 4.0, layer=self.m.low)   # ...the depth camera's

  def stand_in(self):
    """Today's: the planner's own stand-in for the address."""
    self.m._plan_to(*self.near)
    return None if self.m._stand_in is None else tuple(round(v, 3) for v in self.m._stand_in)

  def drive(self, x, y, timeout=90.0, stop=None):
    m = self.m
    self.went.append((round(x, 3), round(y, 3)))
    self.timeouts.append(round(timeout, 3))
    if self.on_walk is not None:
      moved = yield from self.on_walk(x, y, timeout, stop)
      if moved is not None:
        return moved
    m.data.time += 5.0
    m._set_pose(x, y, 0.0)
    m.last_drive = {"why": "", "goal": (x, y), "seconds": 5.0, "shortM": 0.0}
    return True

  def look_round(self, stop):
    self.arounds.append(tuple(round(v, 3) for v in self.m.pose_xy()))
    self.m.data.time += 30.0
    return tick.result(bool(stop()))

  def find(self, patience=300.0, stop=None, resume=False):
    return self.body.run(self.m.find_routine(CHEST, near=self.near, patience=patience,
                                             stop=stop, resume=resume))

  def close(self):
    self.body.close()


def test_a_walk_for_the_address_whose_stand_in_is_a_detour_goes_to_the_floor_it_has_seen(world):
  """#787: on 11-28 Luca's `find(60, 27.85, -1.15, 300)` walked for its address, the sign's
  own coordinates, 5 cm off the storeroom's east wall on the counter's top. No body stands
  there, so the planner stood in at the reachable cell nearest it in a straight line, 0.60
  m east in the unknown outside the wall, and the walk went 53-89 m round the building where
  the floor it had seen lay 1.00 m west. On the robot's map as that flight laid it, the
  address walk goes to the floor it has seen nearest the address, in front of the counter:
  never the address, its trail saying the address and the stand-in it walked instead.
  Shown to fail on the tree before it, which walked to the address."""
  s = _Storeroom(world)
  try:
    stand = s.stand_in()
    assert stand == (28.45, -1.15), "the premise: today's stand-in is outside the wall"
    rec = s.find(patience=60.0)
    assert s.went[0] == (26.85, -1.15), s.went
    walk = rec["trail"][0]
    assert walk["to"] == "floor" and walk["address"] == list(s.near), walk
    assert walk["insteadOf"] == list(stand), walk
    assert "to the floor it saw by the address (26.85, -1.15) arrived" in st.find_trace(rec)
  finally:
    s.close()
  s = _Storeroom(world, kind="low")             # ...the counter's top the depth camera's
  try:
    s.find(patience=60.0)
    assert s.went[0] == (26.85, -1.15), s.went
  finally:
    s.close()


def test_a_walk_for_the_address_goes_to_it_where_its_stand_in_is_no_detour(world):
  """#787's rule moves only a walk whose stand-in is a DETOUR: the planner's walk to it longer
  than the walk to the floor it has seen nearest the address by more than
  `ADDRESS_DETOUR_M`. The address on open floor; a stand-in no walk reaches, the map moved
  since its plan; the way round to the stand-in short (a door by the counter: a walk round one
  dining table is a few metres); the address's own cell unseen, behind a wall seen only from
  the far side (the robot outside: the stand-in through the unknown may be the address's own
  side); no seen floor within `ADDRESS_FLOOR_M`; only another robot's disc on the address:
  each walks to the address itself, as before. Shown to fail with the detour's bar, the
  stand-in's walk read at its own cell alone, the seen cell, the floor's reach or the map's
  own lattice taken out of `address_floor`."""
  s = _Storeroom(world)
  try:
    assert s.m.address_floor((25.0, -1.2), (28.45, -1.15)) is None, "a body stands there"
    assert s.m.address_floor((100.0, 0.0), (28.45, -1.15)) is None, "off its map's grid"
    # ...a stand-in no walk reaches -- the map moved since its plan (the tour's table, k1,
    # read one so) -- is no detour; one a cell into the keep-off beside the floor still is
    assert s.m.address_floor(s.near, (27.95, -1.15)) is None, "a stand-in no walk reaches"
    assert s.m.address_floor(s.near, (28.35, -1.15)) == (26.85, -1.15)
  finally:
    s.close()
  s = _Storeroom(world, kind="near door")
  try:
    stand = s.stand_in()
    assert stand == (28.45, -1.15), stand
    assert s.m.address_floor(s.near, stand) is None, "a short way round"
    s.find(patience=60.0)
    assert s.went[0] == s.near
  finally:
    s.close()
  s = _Storeroom(world, kind="mirror")
  try:
    stand = s.stand_in()
    assert stand is not None and stand[0] < 27.9, "the premise: its stand-in is inside"
    assert not s.m._seen_cell(*s.near) and s.m.address_floor(s.near, stand) is None
    s.find(patience=60.0)
    assert s.went[0] == s.near
  finally:
    s.close()
  s = _Storeroom(world)
  try:
    s.paint(18.0, 27.3, -2.5, 0.0, 0.0)          # ...the room unseen but 2.57-2.62 m off
    s.paint(25.3, 25.4, -2.0, -1.7, FREE)
    assert s.m.address_floor(s.near, (28.45, -1.15)) is None, "no seen floor near it"
  finally:
    s.close()
  s = _Storeroom(world)
  try:
    from pluggybot.body import KeepClear
    s.m.others = [lambda: KeepClear(25.0, -1.2, root="r2_pluggybot", resting=True)]
    s.near = (25.0, -1.2)                       # ...on open floor, the other robot on it
    s.find(patience=60.0)
    assert s.went[0] == s.near
  finally:
    s.close()


def test_the_floor_by_the_address_is_on_its_own_side(world):
  """#787's floor is the robot's OWN SIDE: where it has seen the floor outside the wall too
  -- 0.6 m from the address, where the floor in front of the counter is 1.0 -- it goes to
  the stretch of that floor its walk comes to first, never the nearer one round the
  building. Shown to fail with the nearest of all the floor it has seen taken instead."""
  s = _Storeroom(world, kind="outside seen")
  try:
    stand = s.stand_in()
    assert stand == (28.45, -1.15), "the premise: today's stand-in is outside, on seen floor"
    s.find(patience=60.0)
    assert s.went[0] == (26.85, -1.15), s.went
  finally:
    s.close()


def test_a_walk_for_the_address_switches_once_as_its_map_comes_to_hold_the_detour(world):
  """#787's live form begins far off: the address unknown as the walk sets out, then walled
  as the robot walks in and its map lays the wall, and the planner's stand-in turns outside.
  The walk is asked again of the stand-ins its plans make, and walked to the floor it has
  seen there -- once: a new stand-in on that walk changes nothing. A stand-in it judged no
  detour is judged again once `ADDRESS_REJUDGE_S` has passed, as the walls laid on the way
  round lengthen the walk there, and not before. Its time is the find's own, and its interrupt
  takes the address's step again from the top, the floor judged afresh. Shown to fail with the
  walk's own check taken out, asked again on its floor, or a stand-in judged once for good."""
  s = _Storeroom(world, seen=False)
  try:
    stops = []

    def walk_in(x, y, timeout, stop):
      if len(s.went) == 1:                      # ...the walk for the address: the map comes
        s.lay()                                 # to hold the wall, a plan stands in outside
        s.m._plan_memo = None
        s.m._plan_to(*s.near)
        stops.append(stop())
        if stops[-1]:
          s.m.data.time += 3.0
          s.m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": 3.0,
                            "shortM": 1.8}
          return False
      elif len(s.went) == 2:                    # ...and on the floor's walk, a new one
        s.m._stand_in, s.m._kept_by = (28.45, -0.95), (27.9, -1.0)
        stops.append(stop())
      return None
      yield
    s.on_walk = walk_in
    rec = s.find(patience=60.0)
    assert stops == [True, False] and s.went[:2] == [s.near, (26.85, -1.15)], (stops, s.went)
    assert [w.get("to") for w in rec["trail"] if "to" in w][:2] == ["address", "floor"]
    assert rec["trail"][0]["why"] == "detour", rec["trail"][0]
    assert s.timeouts[1] == pytest.approx(60.0 - 3.0), "the floor's walk given what is left"
  finally:
    s.close()
  s = _Storeroom(world, seen=False)             # ...its stand-in made before the address is seen
  try:
    stops = []

    def unseen_first(x, y, timeout, stop):
      if len(s.went) == 1:
        s.lay()
        s.paint(27.4, 27.9, -2.5, -0.6, 0.0)    # ...the counter's top not yet seen
        s.m._plan_memo = None
        s.m._plan_to(*s.near)
        stops.append(stop())
        s.paint(27.4, 27.9, -2.5, -0.6, FREE)   # ...then seen, the same stand-in
        stops.append(stop())
        if stops[-1]:
          s.m.data.time += 3.0
          s.m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": 3.0,
                            "shortM": 1.8}
          return False
      return None
      yield
    s.on_walk = unseen_first
    s.find(patience=60.0)
    assert stops == [False, True] and s.went[:2] == [s.near, (26.85, -1.15)], (stops, s.went)
  finally:
    s.close()
  s = _Storeroom(world, kind="near door")       # ...a stand-in no detour, then one as walls are
  try:                                          # laid: judged again `ADDRESS_REJUDGE_S` on
    stops = []

    def walled_round(x, y, timeout, stop):
      if len(s.went) == 1:
        s.paint(26.0, 27.0, 0.0, 0.1, WALL)    # ...the door by the counter laid shut
        for _ in range(2):
          s.m.data.time += lp.ADDRESS_REJUDGE_S / 2.0
          stops.append(stop())
        if stops[-1]:
          s.m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": 10.0,
                            "shortM": 1.8}
          return False
      return None
      yield
    s.on_walk = walled_round
    s.find(patience=60.0)
    assert stops == [False, True] and s.went[:2] == [s.near, (26.85, -1.15)], (stops, s.went)
  finally:
    s.close()
  s = _Storeroom(world)                         # ...its interrupt comes due on the floor's walk
  try:
    due = [False]

    def cut(x, y, timeout, stop):
      if len(s.went) == 1:
        due[0] = True
        s.m.data.time += 2.0
        s.m.last_drive = {"why": lp.DRIVE_STOPPED, "goal": (x, y), "seconds": 2.0, "shortM": 0.5}
        return False
      return None
      yield
    s.on_walk = cut
    rec = s.find(patience=120.0, stop=lambda: due[0])
    assert rec["why"] == "interrupted" and s.went == [(26.85, -1.15)], (rec, s.went)
    due[0] = False
    s.on_walk = None
    s.m._set_pose(26.05, -1.32, 0.0)
    rec = s.find(patience=100.0, stop=lambda: False, resume=True)
    assert s.went[:2] == [(26.85, -1.15), (26.85, -1.15)], "the address's step taken again"
  finally:
    s.close()


def test_a_walk_for_the_address_leaves_no_plan_for_the_drive(world):
  """#787's start check plans the walk for the address before the drive -- and leaves no plan
  in the planner's memo for it: a drive whose first step plans nothing (a backoff still
  running) took that plan later where the base planned afresh, and B2r's lobby try k6 parted
  from the base with the rule never reading. So a walk the rule leaves alone plans as it did.
  Shown to fail with the check's plan left in the memo (`_plan_to`)."""
  s = _Storeroom(world, kind="near door")       # ...a stand-in no detour: the walk is today's
  try:
    memo = ((0.0, 0.0), -100.0, (0.0, 0.0), None, None, None)
    s.m._plan_memo = memo
    seen = []

    def drive_in(x, y, timeout, stop):
      seen.append(s.m._plan_memo)
      return None
      yield
    s.on_walk = drive_in
    s.find(patience=60.0)
    assert s.went[0] == s.near and seen[0] is memo, "the start check left its plan for the drive"
  finally:
    s.close()


# ---- 4d. the address's building's rooms before the lattice goes further out (#796) ---------


#: #796's scenes' pace, the probes' (B29, loop-1212: `stock_shelf` from the garden, the start
#: and the store on 6c48ff15, their 22 looks round and 20 walks to a viewpoint): a look round
#: 16.8 s (sd 0.7) and a walk 4.63 s a metre of the straight line (residual 7.7 s) -- here a
#: metre of the walk as its map prices it, the longer.
LOOK_ROUND_S, WALK_S_M = 16.8, 4.63
#: ...a tag on a wall is in view of a look within this of it, m, and this far off its face.
IN_VIEW_M, IN_VIEW_RAD = 5.0, math.radians(60.0)
#: What a picture of the house draws: its own geoms (the robot's are groups 1 and 2).
HOUSE_DRAWN = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)


class _Search:
  """A find on the served house (#796's scenes): the robot came in for a building's address
  (`HOUSE`) by `WAY_IN`, its map laid by its own LIDAR along the way, then a find of the tag
  on `TAG_BODY` from the address. Its walks arrive at once and its looks round see nothing,
  each on the probes' pace (`LOOK_ROUND_S`, `WALK_S_M`; the walk in for the address
  `WALK_IN_S`); a look round lays a scan into its map at each of its six turns; and the tag is
  seen at the end of a walk from which it is in view by the house's own walls (`in_view`: the
  truth, the test's, never the search's)."""

  HOUSE, TAG_BODY, WAY_IN, WALK_IN_S = "", "", (), 0.0

  def __init__(self, world):
    self.world = world
    self.body = _humanoid(world, *self.WAY_IN[0])
    m = self.m = self.body.mission
    a = addresses.address(self.HOUSE)
    self.near = (a["x"], a["y"])
    self.rooms = {z["name"]: z for z in home.ZONES if z.get("building") == self.HOUSE}
    self.tag_id = int(self.TAG_BODY.rsplit("_tag", 1)[1])
    self.tag = world.body(self.TAG_BODY).id
    self.tag_at = m.data.xpos[self.tag].copy()
    self.facing = m.data.xmat[self.tag].reshape(3, 3)[:, 0].copy()
    self.went, self.arounds, self.t0 = [], [], 0.0
    for x, y, yaw in self.WAY_IN:
      self.body.start_at(x, y, yaw)
      self.scan()
    m.drive_to_routine = self.drive
    m.face_routine = lambda heading: tick.result(True)
    m.look_for_places = lambda: []
    m._look_around_routine = self.look_round

  def scan(self):
    """One scan of its LIDAR where its body stands, into its map."""
    m = self.m
    s = m._scan()
    m.grid.update(m.pose, s.angles, s.ranges, m.lidar.max_range,
                  origin=m.LIDAR_ORIGIN if s.origin is None else s.origin,
                  free_from=s.free_from, graze_m=GRAZE_M)

  def in_view(self, x, y):
    """Is the tag in view from (x, y) by the house's walls: within `IN_VIEW_M` and
    `IN_VIEW_RAD` of its face, and a ray at its height from it to there meets nothing the
    house draws?"""
    p, n = self.tag_at, self.facing
    v = np.array([x - p[0], y - p[1], 0.0])
    d = float(np.linalg.norm(v))
    if d > IN_VIEW_M or float(v @ n) < d * math.cos(IN_VIEW_RAD):
      return False
    hit = np.zeros(1, dtype=np.int32)
    got = mujoco.mj_ray(self.world, self.m.data, p + 0.01 * n, v / d, HOUSE_DRAWN, 1,
                        self.tag, hit)
    return got < 0 or got >= d - 0.05

  def inside(self, x, y, *rooms):
    """Inside the building's walls, or in one of `rooms` of it (the truth, the test's)."""
    assert set(rooms) <= set(self.rooms), f"no room {set(rooms) - set(self.rooms)} in {self.HOUSE}"
    return any(z["min"][0] < x < z["max"][0] and z["min"][1] < y < z["max"][1]
               for name, z in self.rooms.items() if not rooms or name in rooms)

  def drive(self, x, y, timeout=90.0, stop=None):
    m = self.m
    walk_in = not self.went
    secs = self.WALK_IN_S if walk_in else WALK_S_M * m.walk_m(x, y)
    arrived = secs <= timeout
    m.data.time += min(secs, timeout)
    if arrived and not walk_in:
      hx, hy = m.pose_xy()
      self.body.start_at(x, y, math.atan2(y - hy, x - hx))
    here = m.pose_xy()
    view = arrived and self.in_view(*here)
    self.went.append((round(float(m.data.time) - self.t0, 1), (round(x, 2), round(y, 2)), view))
    if view:
      p, n = self.tag_at, self.facing
      m.places.see(self.tag_id, float(p[0]), float(p[1]), float(m.data.time),
                   view=math.atan2(here[1] - p[1], here[0] - p[0]),
                   tag_facing=math.atan2(n[1], n[0]))
    m.last_drive = {"why": "" if arrived else "timeout", "goal": (x, y),
                    "seconds": round(min(secs, timeout), 1),
                    "shortM": round(math.hypot(x - here[0], y - here[1]), 3)}
    return arrived
    yield

  def look_round(self, stop):
    m = self.m
    x, y, th = m.pose
    self.arounds.append((round(float(m.data.time) - self.t0, 1), (round(x, 2), round(y, 2))))
    for k in range(6):
      self.body.start_at(x, y, th + k * math.pi / 3)
      self.scan()
    m.data.time += LOOK_ROUND_S
    return tick.result(bool(stop()))

  def find(self):
    self.t0 = float(self.m.data.time)
    return self.body.run(self.m.find_routine(self.tag_id, near=self.near, patience=600.0))

  def close(self):
    self.body.close()

  def first_in_view(self):
    """The first walk after the address's from whose end the tag was in view, or None."""
    return next((w for w in self.went[1:] if w[2]), None)


class _Mall(_Search):
  """#796's: in for the mall's address by the alley door, as the draw-23 probe came; tag 70
  is the shop's, on the shop's face of the dining room's south wall; the address is in the
  dining room; the probe's walk in, 108.1 s."""

  HOUSE, TAG_BODY, WALK_IN_S = "mall", "shop_tag70", 108.1
  WAY_IN = ((17.5, -6.5, -math.pi / 2), (17.5, -10.5, -math.pi / 2), (17.5, -13.0, 0.0),
            (20.5, -13.0, 0.0), (23.51, -14.35, -0.3))


class _Lab(_Search):
  """#419's: in for the facility's address from the station, through its front garden and its
  lobby, as a walk planned on a swept map goes (28.4 m, 130.5 s on the probes' pace); the
  address is in the storeroom, a wall away from the lab; tag 44 is on the lab's bench, against
  its east wall."""

  HOUSE, TAG_BODY, WALK_IN_S = "facility", "bench_tag44", 130.5
  WAY_IN = ((14.5, 3.0, 0.0), (18.0, 3.0, 0.0), (19.4, 0.5, -math.pi / 2),
            (21.4, -2.8, 0.0), (25.0, -2.6, 0.0))


def test_a_find_from_the_malls_address_looks_inside_its_rooms_before_going_out(world):
  """#796's test (Ben's call of 12-12, its option 2): from the mall's address, in the dining
  room, on the robot's own map as it came in, a find of tag 70 -- the shop's, on the far side
  of the dining room's south wall -- visits a viewpoint with it in view by the walls before
  its sixth minute, and none outside the mall's walls before it. Fails on 6c48ff15."""
  s = _Mall(world)
  try:
    rec = s.find()
    first = s.first_in_view()
    assert first is not None and first[0] < 360.0, \
      f"tag 70 not in view of a viewpoint before 360 s: {s.went}"
    out = [w for w in s.went[1:] if w[0] <= first[0] and not s.inside(*w[1])]
    assert not out, f"a viewpoint outside the mall's walls first: {out}"
    assert rec["found"] and rec["why"] == "found"
  finally:
    s.close()


def test_a_find_from_the_facilitys_address_looks_in_the_lab_before_the_storeroom_again(world):
  """#419's case, guarding #796's order (its review): from the facility's address, which is in
  its storeroom, a wall away from the lab, a find of the lab bench's tag 44 visits a viewpoint
  with it in view by the walls before its sixth minute, and none in the storeroom its look
  round at the address looked over before it. Fails on 6c48ff15; it does not pin which tier a
  point no walk reaches is in (the order test does)."""
  s = _Lab(world)
  try:
    rec = s.find()
    first = s.first_in_view()
    assert first is not None and first[0] < 360.0, \
      f"tag 44 not in view of a viewpoint before 360 s: {s.went}"
    again = [w for w in s.went[1:] if w[0] <= first[0] and s.inside(*w[1], "store")]
    assert not again, f"a viewpoint in the storeroom first: {again}"
    assert rec["found"] and rec["why"] == "found"
  finally:
    s.close()


def test_inside_the_building_its_unmapped_lattice_comes_first_then_its_floor_then_outside():
  """#796's order (`next_viewpoint`'s `inside`): inside the address's building first the
  lattice in space its map has not seen that a walk reaches, then its own floor -- frontiers
  and lattice points on floor it knows --, each by the walk from the address, then the lattice
  inside that no walk reaches (`e`: a closet its map has walled, or a room behind a door the
  walks' lattice holds shut -- both assumed: no find's map has held one yet, #796) -- after
  every point inside a walk reaches, before every point outside; then outside, its own floor
  and then the lattice in the unknown, as before. With no building the order is the old one."""
  near = (0.0, 0.0)
  a, b, c, d = (-2.5, 0.0), (2.5, 0.0), (5.0, 0.0), (5.0, -5.0)     # lattice points
  e = (0.0, -2.5)                                                    # ...no walk reaches it
  f_in, f_out = (1.0, -1.0), (6.0, 1.0)                              # frontiers

  def walls(x, y):
    return (round(x, 3), round(y, 3)) not in {a, b, c, d, e, f_in, f_out}

  def known(x, y):
    return (x, y) in {b, c}

  def walk(x, y):
    return math.inf if (round(x, 3), round(y, 3)) == e else math.hypot(x, y)

  def order(inside):
    tried = []
    while (vp := lp.next_viewpoint(near, near, [], tried, walls, [f_in, f_out], None, walk,
                                   known, inside)) is not None:
      tried.append(vp)
    return tried
  assert order(lambda x, y: x < 4.0) == [a, f_in, b, e, c, f_out, d]
  assert order(None) == [f_in, b, c, f_out, a, d, e], "the order with no building"


def _solid(solid, ax, bx, ay, by, res=0.05):
  """Solid on `solid` ([iy, ix], `res` m a cell, cell (0, 0)'s corner at the origin) from
  (ax, ay) to (bx, by)."""
  solid[round(ay / res):round(by / res), round(ax / res):round(bx / res)] = True


def _walls(solid, x0, x1, y0, y1, doors=()):
  """A building's four walls on `solid`, 0.1 m thick, its doors gaps in them: (side, from,
  to) along the wall, side one of "s", "n", "w", "e"."""
  for side, lo, hi in (("s", x0, x1), ("n", x0, x1), ("w", y0, y1), ("e", y0, y1)):
    gaps = sorted((g0, g1) for s_, g0, g1 in doors if s_ == side)
    cuts = [lo, *[v for g in gaps for v in g], hi]
    for k in range(0, len(cuts), 2):
      u0, u1 = cuts[k], cuts[k + 1]
      if side == "s":
        _solid(solid, u0, u1, y0, y0 + 0.1)
      elif side == "n":
        _solid(solid, u0, u1, y1 - 0.1, y1)
      elif side == "w":
        _solid(solid, x0, x0 + 0.1, u0, u1)
      else:
        _solid(solid, x1 - 0.1, x1, u0, u1)


def test_the_building_is_its_own_maps_walls_joined_across_its_doors():
  """#796's building (`places.building`), off a map's solid cells alone: the walls the
  address's rays meet, joined across its doors (1.0 m) and never across a 3 m alley; a wall
  the robot has seen on one side is no building; the address on a table's edge looks past
  the table; and a point is inside only `INSIDE_M` within its walls."""
  res = 0.05

  def house(*more):
    """Two rooms, a door between them and a door out of each, all in a line, which cut
    its walls in two, north and south: one piece only joined across its doors."""
    solid = np.zeros((int(20 / res), int(40 / res)), dtype=bool)
    _walls(solid, 2.0, 14.0, 2.0, 12.0, doors=(("w", 6.5, 7.5), ("e", 6.5, 7.5)))
    _solid(solid, 7.95, 8.05, 2.0, 6.5)
    _solid(solid, 7.95, 8.05, 7.5, 12.0)
    for x0, x1, y0, y1 in more:
      _walls(solid, x0, x1, y0, y1)
    return solid
  inside = lp.building(house((17.0, 27.0, 2.0, 12.0)), res, (0.0, 0.0), (5.0, 7.0))
  assert inside is not None and inside(5.0, 7.0)
  assert inside(11.0, 4.0) and inside(11.0, 10.0), "the far room, north and south: joined"
  assert not inside(15.5, 7.0) and not inside(20.0, 7.0), "the alley, and the building across it"
  assert inside(2.2, 7.0) and not inside(2.15, 7.0) and not inside(1.95, 7.0), "the margin"
  # ...joined across a gap under DOOR_M, never over it
  for gap, joined in ((1.4, True), (1.8, False)):
    shed = lp.building(house((4.0, 8.0, 12.0 + gap, 16.5)), res, (0.0, 0.0), (5.0, 7.0))
    assert shed(6.0, 12.0 + gap + 1.0) is joined, gap
  # ...no building where nothing walls the address on half its sides
  assert lp.building(np.zeros((400, 800), dtype=bool), res, (0.0, 0.0), (5.0, 7.0)) is None
  one = np.zeros((400, 800), dtype=bool)
  _solid(one, 9.0, 9.3, 0.0, 20.0)
  assert lp.building(one, res, (0.0, 0.0), (5.0, 7.0)) is None, "a wall on one side"
  # ...the address on a table's edge looks out past the table
  table = house()
  _solid(table, 4.6, 5.4, 6.6, 7.4)
  assert lp.building(table, res, (0.0, 0.0), (5.3, 7.0))(11.0, 7.0)


def test_with_no_lidar_its_open_edges_come_right_after_its_unmapped_lattice_inside():
  """#837's order (`next_viewpoint`'s `open_edge`): inside the address's building, the
  frontier cells that are open edges (`f_edge`) come right after the lattice inside in space
  its map has not seen that a walk reaches (`a`), before the rest of its own floor inside --
  never a lattice point on floor it knows (`b`), one no walk reaches (`f_far`), nor anything
  outside (`f_out`), whatever `open_edge` says of them; every other group as before. With no open edges (the LIDAR's
  finds) the order is #796's, and with no building (the lost station's search) the old one."""
  near = (0.0, 0.0)
  a, b, c, d = (-2.5, 0.0), (2.5, 0.0), (5.0, 0.0), (5.0, -5.0)     # lattice points
  e = (0.0, -2.5)                                                    # ...no walk reaches it
  f_in, f_edge, f_out = (1.0, -1.0), (3.5, -2.0), (6.0, 1.0)         # frontiers
  f_far = (-3.5, -2.0)                                               # ...no walk reaches it

  def walls(x, y):
    return (round(x, 3), round(y, 3)) not in {a, b, c, d, e, f_in, f_edge, f_out, f_far}

  def known(x, y):
    return (x, y) in {b, c}

  def walk(x, y):
    return math.inf if (round(x, 3), round(y, 3)) in {e, f_far} else math.hypot(x, y)

  def open_edge(x, y):
    return (round(x, 3), round(y, 3)) in {f_edge, f_far, b, f_out}

  def order(inside, edges):
    tried = []
    while (vp := lp.next_viewpoint(near, near, [], tried, walls, [f_in, f_edge, f_out, f_far],
                                   None, walk, known, inside, edges)) is not None:
      tried.append(vp)
    return tried
  assert order(lambda x, y: x < 4.0, open_edge) == [a, f_edge, f_in, b, f_far, e, c, f_out, d]
  assert order(lambda x, y: x < 4.0, None) == [a, f_in, b, f_edge, f_far, e, c, f_out, d], "#796's"
  assert order(None, open_edge) == [f_in, b, f_edge, c, f_out, f_far, a, d, e], "no building"


def test_an_open_edge_has_no_wall_joined_across_its_gaps_between_it_and_its_rectangles_side():
  """#837's open edge (`places.Building.open_edge`), off a map's solid cells alone: a point
  within `SEARCH_STEP_M` of a side of the building's rectangle with none of its walls --
  joined across every gap under `DOOR_M`, as the building is -- on the line from it to that
  side. In front of a hole the depth camera left (0.9 m) or a door (1.4 m) the side is shut;
  past `DOOR_M` (1.8 m) it is open; a side its map holds a wall along is shut; a table
  standing free of its walls shuts nothing, though it stands 0.7 m from the point; and a
  point further from every side than a search step is no open edge."""
  res = 0.05

  def room(gap):
    """One room, 12 m by 10 m, a gap `gap` wide in its south wall round x = 8."""
    solid = np.zeros((int(20 / res), int(40 / res)), dtype=bool)
    _walls(solid, 2.0, 14.0, 2.0, 12.0, doors=(("s", 8.0 - gap / 2, 8.0 + gap / 2),))
    return solid
  for gap, opened in ((0.9, False), (1.4, False), (1.8, True)):
    inside = lp.building(room(gap), res, (0.0, 0.0), (5.0, 7.0))
    assert inside is not None and inside(8.0, 3.5)
    assert inside.open_edge(8.0, 3.5) is opened, f"1.5 m in from a {gap} m gap"
    assert not inside.open_edge(5.0, 3.5), "a wall along its side"
    assert not inside.open_edge(8.0, 5.0), "3 m in: past a search step from every side"
  table = room(1.8)
  _solid(table, 8.5, 8.8, 4.0, 4.3)
  assert lp.building(table, res, (0.0, 0.0), (5.0, 7.0)).open_edge(8.0, 3.5), "a table"


def test_a_find_asks_for_open_edges_only_with_no_lidar():
  """#837's open edges are the camera robot's alone (`HumanoidPlaces._building`): with a
  LIDAR its finds' order is #796's, no open edge asked; and `find_routine` hands the pick
  what `_building` gives, both."""
  import ast
  import inspect
  import textwrap
  from types import SimpleNamespace
  res = 0.05
  plan = np.zeros((int(20 / res), int(40 / res)))
  _walls(plan, 2.0, 14.0, 2.0, 12.0, doors=(("s", 7.1, 8.9),))
  me = SimpleNamespace(grid=SimpleNamespace(resolution=res, x_min=0.0, y_min=0.0),
                       _planning_grid=lambda: plan)
  for sensors, asked in (("lidar", False), ("cameras", True)):
    me.sensors = sensors
    inside, open_edge = lp.HumanoidPlaces._building(me, (5.0, 7.0))
    assert inside is not None and (open_edge is not None) is asked, sensors
    assert not asked or open_edge(8.0, 3.5)
  me.sensors = "cameras"
  assert lp.HumanoidPlaces._building(me, (30.0, 7.0)) == (None, None), "no building"
  # ...and the pick is given both
  tree = ast.parse(textwrap.dedent(inspect.getsource(lp.HumanoidPlaces.find_routine)))
  given = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
           and "self._building" in ast.unparse(n.value) for t in ast.walk(n.targets[0])
           if isinstance(t, ast.Name)}
  picks = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
           and ast.unparse(n.func) == "next_viewpoint"]
  assert len(picks) == 1 and len(picks[0].args) == 11 and not picks[0].keywords
  assert [ast.unparse(x) for x in picks[0].args[9:]] == ["inside", "open_edge"]
  assert given == {"inside", "open_edge"}


def _map_with(*walls, res=0.05):
  """What `HumanoidPlaces._looked_at` reads of a body: its own map, 40 m by 20 m, solid at
  `walls` ((x0, x1, y0, y1), m) and nothing else of it mapped."""
  from types import SimpleNamespace
  solid = np.zeros((int(20 / res), int(40 / res)))
  for x0, x1, y0, y1 in walls:
    _solid(solid, x0, x1, y0, y1)
  me = SimpleNamespace(grid=SimpleNamespace(resolution=res, x_min=0.0, y_min=0.0, grid=5.0 * solid))
  me._sight = lambda: lp.HumanoidPlaces._sight(me)
  return me


def _nowhere(x, y):
  return False


def _anywhere(x, y):
  return True


def test_with_no_lidar_a_point_a_look_round_had_in_open_sight_is_no_unseen_room():
  """#837 (`HumanoidPlaces._looked_at`): the depth camera maps 4 m round a look, so the far end
  of the room the camera robot had just looked round in ranked as a room it had not seen, ahead
  of the shop behind that room's wall. Two lattice points its map does not hold, both 5 m from
  its look round, nothing solid between it and `far`, a wall between it and `behind`: `behind`
  is the room it has not seen, picked first though the longer walk; `far` waits with its own
  floor and is not dropped. As far as `BUILDING_REACH_M`, and inside the building alone. Every
  look round counts, the first and the last ones far off here; and floor its map holds stays
  known where no look had it in sight."""
  near, far, behind, mapped = (10.0, 10.0), (10.0, 15.0), (10.0, 5.0), (30.0, 10.0)
  looks = [(38.0, 18.0), near, (38.0, 2.0)]
  me = _map_with((5.0, 15.0, 7.5, 7.6))

  def walk(x, y):
    return 9.0 if (x, y) == behind else math.dist((x, y), near)

  def inside(x, y):
    return (x, y) in (far, behind)

  def pick(tried, known, open_edge):
    return lp.next_viewpoint(near, near, [near], tried, _nowhere, (), None, walk, known, inside,
                             open_edge)
  assert pick([], _nowhere, _nowhere) == far, "premise: off its map alone, the shorter walk"
  rule = lp.HumanoidPlaces._looked_at(me, looks, lambda x, y: (x, y) == mapped, inside, _nowhere)
  assert pick([], *rule) == behind
  assert pick([behind], *rule) == far, "it waits, and is not dropped"
  assert rule[0](*mapped)
  for x, looked_at in ((17.9, True), (18.1, False)):          # 7.9 and 8.1 m off
    known, _ = lp.HumanoidPlaces._looked_at(me, [(x, 15.0)], _nowhere, inside, _nowhere)
    assert known(*far) is looked_at, x
  known, _ = lp.HumanoidPlaces._looked_at(me, [near], _nowhere, _nowhere, _nowhere)
  assert not known(*far), "outside the building its order is as it was"


def test_with_no_lidar_an_open_edge_a_look_round_had_in_open_sight_is_no_way_on():
  """#837: with the points alone waiting, the camera robot went to the open edges of the same
  rooms instead (a real flight 34 s SLOWER than the tree it was to beat). An open edge 3.9 m up
  the room it looked round in is where that look's map ended, no way on: the one round the
  corner is picked first, the longer walk, and the near one waits with its own floor."""
  near, end, corner = (10.0, 10.0), (10.025, 13.925), (13.025, 5.025)
  me = _map_with((5.0, 15.0, 7.5, 7.6))

  def walk(x, y):
    return 9.0 if y < 7.5 else math.dist((x, y), near)

  def inside(x, y):
    return (x, y) in (end, corner)

  def pick(tried, known, open_edge):
    return lp.next_viewpoint(near, near, [near], tried, _nowhere, (end, corner), None, walk, known,
                             inside, open_edge)
  assert pick([], _nowhere, _anywhere) == end, "premise: off its map alone, the shorter walk"
  rule = lp.HumanoidPlaces._looked_at(me, [near], _nowhere, inside, _anywhere)
  assert pick([], *rule) == corner
  assert pick([corner], *rule) == end, "it waits, and is not dropped"


def _stubbed_find(world, monkeypatch, frontier, *, lidar=False, pick=None, short=None, walls=(),
                  known=_nowhere, inside=_anywhere, cut_walk=None, cut_look=None, uncovers=None,
                  marks=None, stands=None):
  """A find round (20, 0), where it stands, on a body whose walks and looks are stubbed: every
  walk arrives, 0.1 m off its goal, but one to a point `short` names, which ends where `short`
  says. Its map holds the cells `frontier`, the `walls` ((x0, x1, y0, y1), m) and what is `known`
  floor; every place is an open edge (with a LIDAR, none) and what is `inside` is in the
  building; `pick` stands in for `next_viewpoint`. Its own interrupt stops the first walk to
  `cut_walk`'s goal at `cut_walk`'s place, or its first look round at `cut_look`, and the find
  is then resumed. A look round at a place `uncovers` names adds its cells to the frontier.
  `marks` is given what a row says of the find (`Body.searches_opened`), and `stands` where the
  robot stands as each search map is told it. No time passes: nothing but the search's own rules
  ends it.
  Returns where its walks went, where it looked round -- the goal it had arrived at, or where
  its walk ended -- and its record."""
  near = (20.0, 0.0)
  frontier = list(frontier)
  body = _humanoid(world, *near, 0.0)
  m = body.mission
  at, stood, went, looked, due = [near], [near], [], [], []
  cut_walk, cut_look = [cut_walk] if cut_walk else [], [cut_look] if cut_look else []

  def drive(x, y, timeout=90.0, stop=None):
    went.append((x, y))
    assert len(went) < 40, "it goes on for ever"
    end, why = (short or {}).get((x, y)), "timeout"
    if cut_walk and cut_walk[0][0] == (x, y):
      end, why = cut_walk.pop()[1], lp.DRIVE_STOPPED
      due.append("walk")
    stood[0], at[0] = end or (x, y), end or (x - 0.1, y)
    m.last_drive = {"why": why if end else "", "goal": (x, y), "seconds": 5.0,
                    "shortM": math.dist(at[0], (x, y))}
    return tick.result(not end)

  def look(stop):
    looked.append(stood[0])
    frontier.extend((uncovers or {}).get(stood[0], ()))
    if cut_look and cut_look[0] == stood[0]:
      cut_look.clear()
      due.append("look")
      at[0] = (at[0][0], at[0][1] + 0.1)      # ...and it sways while its mind is asked
    return tick.result(bool(due))

  def wall(x, y):
    return (x, y) not in frontier

  def search_map(looked, near, here=None):
    if stands is not None:
      stands.append(here)
    return wall, None, np.array(frontier), None, known
  try:
    for x0, x1, y0, y1 in walls:
      (ax, ay), (bx, by) = m.grid.world_to_cell(x0, y0), m.grid.world_to_cell(x1, y1)
      m.grid.grid[ay:by, ax:bx] = 5.0
    m.drive_to_routine, m._look_around_routine = drive, look
    m.look_for_places = lambda: []
    m.sensors = "lidar" if lidar else "cameras"
    m.pose_xy = lambda: at[0]
    m._search_map = search_map
    m._building = lambda near: (inside, None if lidar else _anywhere)
    if pick is not None:
      monkeypatch.setattr(lp, "next_viewpoint", pick)
    rec = body.run(m.find_routine(FEED, near=near, patience=600.0, stop=lambda: bool(due)))
    if due:
      assert rec["why"] == "interrupted"
      due.clear()
      rec = body.run(m.find_routine(FEED, near=near, patience=600.0, resume=True))
    if marks is not None:
      marks.extend(body.searches_opened)
    return went, looked, rec
  finally:
    body.close()


@pytest.mark.parametrize("lidar", (True, False))
def test_a_find_orders_by_what_its_looks_had_in_open_sight_only_with_no_lidar(
    world, monkeypatch, lidar):
  """#837: with a LIDAR a find hands its pick the very functions its map gave it, as before;
  with none, `_looked_at`'s: 5 m up from its look round, nothing between, is as good as mapped
  and no open edge. And its map is told where it stands, to measure its walks from floor it can
  get to (`own_floor`), only with none."""
  asked, stands = [], []
  _stubbed_find(world, monkeypatch, [(25.025, 0.025)], lidar=lidar, stands=stands,
                pick=lambda *a: asked.append(a))
  known, inside, open_edge = asked[0][8:]
  assert len(asked) == 1 and inside is _anywhere
  assert stands == [None if lidar else asked[0][1]] and asked[0][1] == (19.9, 0.0)
  if lidar:
    assert known is _nowhere and open_edge is None
  else:
    assert known(20.0, 5.0) and not open_edge(20.0, 5.0)
    assert not known(20.0, 8.5) and open_edge(20.0, 8.5), "past its reach"


@pytest.mark.parametrize("lidar", (True, False))
def test_a_find_looks_round_at_every_stop_but_an_open_edge(world, monkeypatch, lidar):
  """#837: an open edge is a way on, passed: the next pick is made from there, and its record
  says so. A point of the lattice is a place to look from, in an open edge's strip or not, and
  so is where the last walk ended, short of an edge or not, with nothing left to go on to; and
  with a LIDAR every stop is. 9 m apart, so none stands in open sight of the look before it."""
  edge, lattice, unreached, ended = (29.025, 0.025), (38.0, 0.0), (47.025, 0.025), (45.0, 0.0)
  picks = iter((edge, lattice, unreached))
  went, looked, rec = _stubbed_find(world, monkeypatch, [edge, unreached], lidar=lidar,
                                    pick=lambda *a: next(picks, None), short={unreached: ended})
  assert went == [(20.0, 0.0), edge, lattice, unreached]
  assert looked == [(20.0, 0.0), *([edge] if lidar else []), lattice, ended]
  assert rec["arounds"] == len(looked) and rec["viewpoints"] == 3
  assert rec.get("passed") is (None if lidar else True)


@pytest.mark.parametrize("then, looks_there", (
  ((38.0, 0.0), False),          # a room not seen: 18 m from its one look round
  ((38.025, 0.025), False),      # ...and another way on
  ((20.0, 3.9), True),           # its own floor, in open sight of that look
  ((38.0, 9.0), True),           # ...and what lies outside its building, not seen
  ((38.025, 9.025), True),       # ...or an edge of its map there
  (None, True)))                 # ...and nothing left at all
def test_a_way_on_that_led_to_nothing_new_is_looked_round_from(world, monkeypatch, then,
                                                               looks_there):
  """#837: an open edge is passed for what it leads on to. A home flight passed two in the
  living room, had nothing new left, and walked 35 s back to the kitchen before it looked
  round again: the signs that placed the one it sought were read turning where it had stood.
  Its record says it `passed` a place only where it left one with no look round."""
  near, edge, way, out = (20.0, 0.0), (29.025, 0.025), (38.025, 0.025), (38.025, 9.025)
  went, looked, rec = _stubbed_find(
    world, monkeypatch, [edge, way, out], known=lambda x, y: (x, y) in (edge, way, out),
    inside=lambda x, y: y < 5.0,
    pick=lambda near, here, looked, tried, *a: next(
      (p for p in (edge, then) if p is not None and p not in tried), None))
  assert went == [near, edge, *([then] if then else [])]
  assert looked[:2] == ([near, edge] if looks_there else [near, then])
  assert rec["why"] == "not found" and rec["arounds"] == len(looked)
  assert rec.get("passed") is (None if looks_there else True)


def test_a_corridors_edges_are_walked_one_after_the_other(world, monkeypatch):
  """#837's two halves need each other (`_looked_at`): the corridor behind the room's wall goes
  on past its first open edge, the next in open sight of the first and of no look round. With a
  look round made at the first the next is no way on, and the room's own floor came before it:
  on paper the shop was found in 0 searches of 16, with the rule in 16."""
  first, second, room = (20.025, -5.025), (15.525, -5.025), (20.025, 3.925)
  went, looked, _ = _stubbed_find(world, monkeypatch, [room, second, first],
                                  walls=((16.0, 24.0, -2.5, -2.4),))
  assert went == [(20.0, 0.0), first, second, room]
  assert looked == [(20.0, 0.0), second, room]


@pytest.mark.parametrize("stopped", (False, True))
def test_a_walk_cut_short_in_a_corridor_does_not_shut_it(world, monkeypatch, stopped):
  """#837's review: a look round made in the corridor for ANY other reason has its next edge in
  open sight, and the robot turned back. On paper, the walk to the first ending 1 m short, the
  shop was found in 0 searches of 8; stopped there by the robot's own interrupt and carried on,
  12 of 39 were lost. So neither is looked round from: the one goes on to the next edge, the
  other to the edge it was on its way to."""
  first, second, room = (20.025, -5.025), (15.525, -5.025), (20.025, 3.925)
  there = (22.0, -5.0)
  went, looked, _ = _stubbed_find(world, monkeypatch, [room, second, first],
                                  walls=((16.0, 24.0, -2.5, -2.4),),
                                  **({"cut_walk": (first, there)} if stopped
                                     else {"short": {first: there}}))
  assert went == [(20.0, 0.0), first, *([first] if stopped else []), second, room]
  assert looked == [(20.0, 0.0), second, room]


def test_a_resumed_find_takes_its_look_round_again_and_with_a_lidar_looks_where_it_was_stopped(
    world, monkeypatch):
  """Only a WALK its interrupt stopped is gone on from with no look round, to an edge or a room
  not seen (which is no edge `passed`), and only with no LIDAR: a look round cut short has seen
  half its room; and a LIDAR robot looks round where it was stopped before it picks, as it
  always did (its pick asked no more often)."""
  near, first, second, room = (20.0, 0.0), (20.025, -5.025), (15.525, -5.025), (20.025, 3.925)
  went, looked, _ = _stubbed_find(world, monkeypatch, [room, second, first],
                                  walls=((16.0, 24.0, -2.5, -2.4),), cut_look=near)
  assert went == [near, first, second, room] and looked == [near, near, second, room]
  unseen, picks = (38.0, 0.0), iter(((38.0, 0.0),) * 2)
  went, looked, rec = _stubbed_find(world, monkeypatch, [first], cut_walk=(unseen, (30.0, 0.0)),
                                    pick=lambda *a: next(picks, None))
  assert went == [near, unseen, unseen] and looked == [near, unseen] and "passed" not in rec
  there, picks = (22.0, -5.0), iter((first, first, second))
  went, looked, _ = _stubbed_find(world, monkeypatch, [room, second, first], lidar=True,
                                  pick=lambda *a: next(picks, None), cut_walk=(first, there))
  assert went == [near, first, first, second] and looked == [near, there, first, second]


def test_a_look_round_made_after_all_shuts_no_way_on_and_says_what_rooms_it_saw():
  """#837 (`HumanoidPlaces._looked_at`): of the looks round, one made after all at a way on
  leaves an open edge in its open sight a way on; what it saw into is no unseen room, as of any
  look. An edge another look had in open sight too stays shut."""
  after, other, end, room = (10.0, 10.0), (10.0, 8.0), (10.025, 13.925), (10.0, 15.0)
  me = _map_with()
  for looks, late, way_on in (([after], [], False), ([after], [after], True),
                              ([other, after], [after], False), ([other], [], False)):
    known, open_edge = lp.HumanoidPlaces._looked_at(me, looks, _nowhere, _anywhere, _anywhere, late)
    assert open_edge(*end) is way_on and known(*room), (looks, late)


#: The corridor behind the room's wall, as `_stubbed_find` stands in for it: the room's own
#: floor, in open sight of the look at the address; the way into the corridor; the way on down
#: it; one behind the corridor's far wall, in sight of neither; and what the room's own look
#: uncovers: an edge round a corner from the address, in that look's open sight alone, and floor
#: nearer the address.
ROOM, INTO, DOWN, BEHIND = (20.025, 3.925), (20.025, -5.025), (15.525, -5.025), (20.025, -7.025)
CORNER, FLOOR = (23.025, 5.025), (17.525, 0.025)
CORRIDOR = ((16.0, 24.0, -2.5, -2.4), (17.0, 23.0, -6.2, -6.1), (21.2, 21.8, 2.3, 2.7))


@pytest.mark.parametrize("cut", (None, "look", "walk"))
def test_a_way_on_a_look_round_made_after_all_uncovers_is_gone_to(world, monkeypatch, cut):
  """#837: at the way into the concourse the camera robot's map gave it nothing new to go to; the
  look round made there after all uncovered the way on to the shop, and, having it in open
  sight, shut it: back over the rooms it had come from, out of its 600 s with the shop's sign
  never read (`shelf` 51204, 51209). So the way on is gone to first, and a row says so (not of
  one that look had not in sight, a way on before too); also where its own interrupt cut that
  look short, or the walk on. The room's own look, at a stop that is no way on, shuts the edge in
  its sight as before: the nearer floor first."""
  near, marks = (20.0, 0.0), []
  went, looked, rec = _stubbed_find(
    world, monkeypatch, [ROOM, INTO], walls=CORRIDOR, marks=marks,
    uncovers={INTO: [DOWN], DOWN: [BEHIND], ROOM: [CORNER, FLOOR]},
    **{None: {}, "look": {"cut_look": INTO}, "walk": {"cut_walk": (DOWN, (18.0, -5.0))}}[cut])
  assert went == [near, INTO, DOWN, *([DOWN] if cut == "walk" else []), BEHIND, ROOM, FLOOR, CORNER]
  assert looked == [near, INTO, *([INTO] if cut == "look" else []), DOWN, BEHIND, ROOM, FLOOR, CORNER]
  assert rec["why"] == "not found" and rec["arounds"] == 7
  assert marks == [{"t": 0.0, "act": "way", "near": list(near), "at": list(DOWN)}
                   ] * (2 if cut == "walk" else 1)


def test_a_look_round_beside_a_way_on_that_was_owed_none_shuts_as_any_other(world, monkeypatch):
  """...only a look made after all, there: a walk to a way on that ended beside the look at the
  address owes none, and the look at the next stop, 0.5 m on from where it ended, is a look at
  a place of the room's floor: the edge in its open sight waits for the floor nearer the
  address."""
  near, side, north = (20.0, 0.0), (21.525, 0.325), (21.525, 5.025)
  went, looked, _ = _stubbed_find(world, monkeypatch, [side, INTO], short={INTO: (20.9, 0.3)},
                                  walls=(*CORRIDOR[:2], (20.4, 21.0, 2.4, 2.6)),
                                  uncovers={side: [north, FLOOR]})
  assert went == [near, INTO, side, FLOOR, north] and looked == [near, side, FLOOR, north]


def test_a_search_with_a_way_on_at_both_ends_of_a_corridor_ends(world, monkeypatch):
  """#837: with what a look round made after all had in sight still a way on, the robot may go to
  and fro in a corridor both of whose ends go on, and no clock ends this find: each stop is
  `LOOKED_M` or more from every one before it, so no way on is walked for twice and none looked
  round from twice. The worst case: that look uncovers a way on every half metre of the corridor,
  and not one of them is ever mapped."""
  near = (20.0, 0.0)
  ways = [(round(20.025 + 0.5 * k, 3), -5.025) for k in range(-11, 12) if k]
  went, looked, rec = _stubbed_find(world, monkeypatch, [ROOM, INTO], walls=CORRIDOR,
                                    uncovers={INTO: ways})
  xs = [x for x, y in went if y == INTO[1]]
  assert xs == [20.025, 18.525, 21.525, 17.025, 23.025, 15.525, 24.525], "to and fro"
  assert went == [near, *((x, INTO[1]) for x in xs), ROOM] and rec["why"] == "not found"
  assert looked == [near, INTO, (24.525, INTO[1]), ROOM]
  assert all(math.dist(a, b) >= lp.LOOKED_M for k, a in enumerate(went) for b in went[:k])


def test_a_find_that_passed_a_way_on_never_gave_up(world, monkeypatch):
  """#439's "gave up" is a search no walk of which took it anywhere new: one that reached an open
  edge and passed it, making no look round there (#837), did get somewhere, whatever its last
  walk did. One whose walk to the edge too ended where it had looked did not."""
  edge, room, back = (29.025, 0.025), (38.0, 0.0), (20.5, 0.0)
  for short, why in (({room: back}, "not found"), ({edge: back, room: back}, "gave up")):
    picks = iter((edge, room))
    went, looked, rec = _stubbed_find(world, monkeypatch, [edge], short=short,
                                      pick=lambda *a, p=picks: next(p, None))
    assert went == [(20.0, 0.0), edge, room] and looked == [(20.0, 0.0)], short
    assert rec["why"] == why and rec.get("passed") is (True if why == "not found" else None), short


def _lattice(*rows):
  """A planner's lattice drawn north up, [iy, ix]: "." a cell a body could stand on."""
  return np.array([[c == "." for c in row] for row in reversed(rows)])


def test_a_finds_walks_are_measured_from_the_larger_floor_the_robot_can_get_to():
  """#837 (`own_floor`): the address in a table's edge, (5, 4), a hole in that table nearer it
  than the room's floor, and the robot out in the room: measured from the room's floor nearest
  the address. From the address's own floor as before where a walk reaches the robot, where its
  own floor is no larger than that, as where the robot itself stands in the hole, and where it
  stands on none. Corners join nothing, as no walk cuts one."""
  room = _lattice("###########",
                  "#.........#",
                  "#.#####...#",
                  "#.#####...#",
                  "#.##.##...#",
                  "#.#####...#",
                  "#.#####...#",
                  "#.........#",
                  "###########")
  table, hole = (5, 4), np.zeros_like(room)
  hole[4, 4] = True
  assert lp.own_floor(room, hole, (8, 1), table) == (7, 4)
  assert lp.own_floor(None, room & ~hole, (8, 1), table) is None, "a walk reaches it: not gone over"
  assert lp.own_floor(room, room & ~hole, (4, 4), table) is None, "the robot in the hole"
  assert lp.own_floor(room, hole, None, table) is None
  pair = _lattice(".#.")
  assert lp.own_floor(pair, pair & [[True, False, False]], (2, 0), (0, 0)) is None, "no larger"
  corner = _lattice("..#..",
                    "..#..",
                    "####.")
  mine = np.zeros_like(corner)
  mine[1:, 3:] = True                      # the address's floor: four cells; ...
  corner[0, 4] = False
  corner[0, 2] = True                      # ...the robot's: one, by the corners of both others
  assert lp.own_floor(corner, mine, (2, 0), (3, 1)) is None, "two floors joined by a corner"


def _table_map(hole=True):
  """`HumanoidPlaces._search_map`'s body with no LIDAR, its map 5 cm a cell: a building from
  (2, 0) to (12, 8), a room east of the wall at x = 6 with its door from y = 4.5 to 5.5, a table
  in it from (8, 4.4) to (9.2, 5.6) mapped by its edge alone, so with floor in its middle a body
  could stand on (or, no `hole`, solid), and the corridor west of the wall, whose floor south of
  y = 3.5 it has not seen. The room's address is on the table's east edge."""
  from types import SimpleNamespace

  from pluggybot.humanoid.mission import HumanoidMission
  res = 0.05
  plan = np.zeros((int(10 / res), int(14 / res)))
  for x0, x1, y0, y1 in ((6.0, 12.0, 0.0, 8.0), (2.0, 6.0, 3.5, 8.0)):
    plan[round(y0 / res):round(y1 / res), round(x0 / res):round(x1 / res)] = -5.0
  solid = np.zeros(plan.shape, dtype=bool)
  _walls(solid, 2.0, 12.0, 0.0, 8.0)
  _walls(solid, 8.0, 9.2, 4.4, 5.6)
  for wall in ((6.0, 6.1, 0.0, 4.5), (6.0, 6.1, 5.5, 8.0), *(((8.0, 9.2, 4.4, 5.6),) if not hole else ())):
    _solid(solid, *wall)
  plan[solid] = 5.0
  me = SimpleNamespace(
    grid=SimpleNamespace(resolution=res, x_min=0.0, y_min=0.0, grid=plan,
                         world_to_cell=lambda x, y: (int(x / res), int(y / res))),
    _planning_grid=lambda: plan, INFLATION_CELLS=HumanoidMission.INFLATION_CELLS,
    UNKNOWN_COST=HumanoidMission.UNKNOWN_COST, data=SimpleNamespace(time=303.2), searches_opened=[])
  me._sight = lambda: lp.HumanoidPlaces._sight(me)
  return me


def test_a_hole_in_the_table_at_the_address_does_not_hide_an_unseen_room(monkeypatch):
  """#837 (`HumanoidPlaces._search_map`): the free square nearest the mall's address lay inside a
  table, so no walk from it went anywhere, nothing counted as a room not seen, and the robot, in
  the concourse with the shop's end of it unseen 3 m in front of it, went back over the dining
  room (`shelf` 51202: out of its 600 s). With where the robot stands, its walks are measured
  from the room's floor beside the table: the unseen corner is picked, and a row says from
  where. Also from beside a wall, where its own walks start a step off it. With no hole, or the
  robot itself in the table, the walks are the very same, off one search of the grid."""
  from pluggybot.mapping import optimistic
  near, here, unseen = (9.175, 5.0), (4.0, 5.0), (4.175, 2.5)
  searches, search = [], optimistic.Lattice.search
  monkeypatch.setattr(optimistic.Lattice, "search",
                      lambda self, *a, **kw: searches.append(a) or search(self, *a, **kw))

  def asked(me, *stands):
    """The map it is asked for, the pick made off it, and how many searches it took."""
    searches.clear()
    wall, seen, frontier, walk, known = lp.HumanoidPlaces._search_map(me, [near, here], near, *stands)
    vp = lp.next_viewpoint(near, here, [near, here], [], wall, frontier, seen, walk, known,
                           lambda x, y: 2.1 < x < 11.9 and 0.1 < y < 7.9)
    return walk, vp, len(searches)

  me = _table_map()
  walk, vp, n = asked(me)
  assert walk(*here) == walk(*unseen) == math.inf and vp != unseen and n == 1, "premise: the hole"
  assert me.searches_opened == [], "a lost station's search tells it nothing"
  walk, vp, n = asked(me, here)
  assert vp == unseen and n == 2
  # ...from the room's side of the table: round it, through the door and down the corridor
  assert math.dist(near, here) < walk(*here) < 8.0
  mark = {"t": 303.2, "act": "walk", "near": [9.18, 5.0], "at": [9.65, 5.05], "was": [8.65, 5.05]}
  assert me.searches_opened == [mark]
  assert asked(me, (2.2, 5.0))[1:] == (unseen, 2) and me.searches_opened == [mark] * 2
  # ...the robot in the table itself, where today's walks do reach it
  assert asked(me, (8.6, 5.0))[1:] == (asked(me)[1], 1) and me.searches_opened == [mark] * 2
  me = _table_map(hole=False)
  (walk, vp, n), (told, picked, m) = asked(me), asked(me, here)
  assert vp == picked == unseen and n == m == 1 and me.searches_opened == []
  assert all(walk(x, y) == told(x, y) for x in np.arange(2, 12, 0.5) for y in np.arange(0, 8, 0.5))


def test_the_search_for_a_lost_station_passes_no_building(monkeypatch):
  """`HumanoidBody.lost_routine` searches round the station's standoff with no building, so
  with no open edges either (#837): its pick is the lattice and its map's floor, nearest by
  the walk, as before, off its map's own functions, told nothing of where it stands; and it
  looks round at every stop, the edges of its map too, as a station is seen from a look and not
  from a way on."""
  import inspect
  from types import SimpleNamespace
  edges = [(9.025, 0.025), (18.025, 0.025)]
  real, asked, picks, at, looked = lp.next_viewpoint, [], iter(edges), [(0.0, 0.0)], []

  def pick(*args, **kwargs):
    asked.append(inspect.signature(real).bind(*args, **kwargs).arguments)
    return next(picks, None)
  monkeypatch.setattr(lp, "next_viewpoint", pick)

  class Mission:
    station, stations, station_sighting = "mall", {"mall": (object(),)}, None

    def belief_event(self, *args, **kwargs):
      pass

    def _look_around_routine(self, halt):
      looked.append(at[0])
      return tick.result(False)

    def drive_to_routine(self, x, y, timeout=90.0, stop=None):
      at[0] = (x, y)
      return tick.result(True)

    def _search_map(self, looked, near):
      return _nowhere, None, edges, None, _nowhere

    def _building(self, near):
      return _anywhere, _anywhere
  body = object.__new__(HumanoidBody)
  body.mission, body._d = Mission(), SimpleNamespace(time=0.0)
  body.charge_standoff = lambda: (1.0, 2.0, 0.0)
  body.pose_xy = lambda: at[0]
  routine = body.lost_routine("station")
  with pytest.raises(StopIteration) as ended:
    next(routine)
  assert ended.value.value is False and len(asked) == 3
  for args in asked:
    assert args.get("inside") is None and args.get("open_edge") is None
    assert args["known"] is _nowhere
  assert looked == [(0.0, 0.0), *edges]


# ---- 5. the verbs ----------------------------------------------------------------------


def test_find_is_a_verb_where_the_world_has_places_and_nothing_presses(monkeypatch):
  from pluggybot.perception.tags import COUNTER_TAG_IDS
  facts = world_facts(HUMANOID_HOME)
  boards = tuple(t for ids in BOARD_TAG_IDS.values() for t in ids)
  from pluggybot.perception.tags import (CHECKOUT_TAG_IDS, LABEL_TAG_IDS,
                                         LOADING_TAG_IDS, PLACE_TAG_IDS, SCANNER_TAG_IDS)
  # ...the checkout's counter pair and scanner, never its mat's face-up tag
  assert facts.places == (PLATE_TAG_IDS + boards + area_ids() + COUNTER_TAG_IDS + PLACE_TAG_IDS
                          + LABEL_TAG_IDS + LOADING_TAG_IDS
                          + CHECKOUT_TAG_IDS + SCANNER_TAG_IDS)
  assert "find" in facts.verbs and "press" not in st.VERBS, "no verb presses a plate"
  assert st.check_step(st.VERBS["find"], {"tag": FEED, "x": 25.2, "y": -2.4}, facts) == []
  assert "no place" in st.check_step(st.VERBS["find"], {"tag": 99, "x": 0, "y": 0}, facts)[0]
  assert "outside the map" in st.check_step(st.VERBS["find"],
                                            {"tag": FEED, "x": 999.0, "y": 0.0}, facts)[0]
  from pluggybot import lifecycle
  real = world_config

  def without(key):
    return lambda world: {k: v for k, v in real(world).items() if k != key}
  # ...a world with no places names none to find
  monkeypatch.setattr(lifecycle, "world_config", without("places"))
  unplaced = world_facts(HUMANOID_HOME)
  assert unplaced.places == () and "find" not in unplaced.verbs
  assert "not on this body" in st.check_step(st.VERBS["find"], {"tag": FEED, "x": 1, "y": 1},
                                             unplaced)[0]


def test_the_verb_says_what_was_found_and_why_not():
  life = stub_life()
  try:
    lost = life.body.run(st.run_verb(life, st.VERBS["find"],
                                     {"tag": FEED, "x": 25.2, "y": -2.4}))
    assert not lost["ok"] and "did not find tag 36 round (25.2, -2.4)" in lost["reason"]
    life.body.places.see(FEED, 25.0, 4.83, 0.0, SOUTH)
    found = life.body.run(st.run_verb(life, st.VERBS["find"],
                                      {"tag": FEED, "x": 25.2, "y": -2.4}))
    assert found["ok"] and found["at"] == [25.0, 4.83]
    assert life.body.found == [FEED, FEED]
  finally:
    life.body.close()


def test_find_keeps_the_programs_budget_and_passes_on_every_why(monkeypatch):
  """The verb is handed its own patience, and never past the program's
  budget (`run_verb(until=)`); a why the verb has no words for is passed
  on, never read as running out of time."""
  life = stub_life()
  asked, whys = [], ["out of time", "this body keeps no places"]

  def find(tag, near, patience, stop=None):
    asked.append(("find", round(patience, 3)))
    return tick.result({"tag": tag, "found": False, "why": whys.pop(0), "seconds": 1.0})

  monkeypatch.setattr(life.body, "find_tag_routine", find)
  args = {"tag": FEED, "x": 25.2, "y": -2.4}
  try:
    out = life.body.run(st.run_verb(life, st.VERBS["find"], args))
    assert "ran out of time" in out["reason"]
    out = life.body.run(st.run_verb(life, st.VERBS["find"], args,
                                    until=float(life.data.time) + 50.0))
    assert out["reason"] == "did not find tag 36: this body keeps no places"
    assert asked == [("find", st.FIND_PATIENCE_S), ("find", 50.0)]
  finally:
    life.body.close()


# ---- 5b. the offer: an address and directions, never finer ----------------------------


def test_the_address_is_the_houses_middle_off_by_its_error_and_within_its_word():
  data = addresses.load()
  for house, (ex, ey) in data["houses"].items():
    a = addresses.address(house)
    mx, my = addresses.house_middle(house)
    off = math.hypot(a["x"] - mx, a["y"] - my)
    assert 2.0 < off <= a["withinM"], (house, off, "a few metres, and inside its word")
    assert (a["x"], a["y"]) == pytest.approx((mx + ex, my + ey), abs=0.06)


def test_the_directions_pass_the_dispatcher_test():
  """TaskPattern.md §2: could someone who cannot see the room have written
  it? A number in the directions is one of the area's tags, and never a
  position; every tag the area has, it names -- each kind's own directions
  too, by their own tags (`byKind`: the restaurant's table)."""
  for name, spec in addresses.load()["areas"].items():
    for words, named in addresses.texts(spec):
      numbers = {int(n) for n in re.findall(r"\d+(?:\.\d+)?", words)}
      tags = {int(t) for t in named}
      assert numbers == tags, (name, numbers ^ tags)
  # ...the areas' own tags, and the cubes their directions name (#407), the
  # storeroom counter's row and the handles under it (#559), the
  # restaurant's place card and its dishware (#560), the shop shelf's
  # labels and its products (#736), the loading zone's rack's pair (#761),
  # and the checkout's pair, its scanner's, its mat's and its items' (#764)
  from pluggybot.perception import tags
  assert set(addresses.tag_names()) == {*PLATE_TAG_IDS, *area_ids(), *BLOCK_TAG_IDS,
                                        *MASS_TAG_IDS,
                                        *(t for ids in BOARD_TAG_IDS.values() for t in ids),
                                        *tags.COUNTER_TAG_IDS, *tags.CHEST_TAG_IDS,
                                        *tags.DRAWER_TAG_IDS, *tags.DOOR_TAG_IDS,
                                        *tags.CUBE_TAG_IDS, *tags.MAT_TAG_IDS,
                                        *tags.PLACE_TAG_IDS, *tags.DISH_TAG_IDS,
                                        *tags.LABEL_TAG_IDS, *tags.STOCK_TAG_IDS,
                                        *tags.LOADING_TAG_IDS, *tags.CLEAR_TAG_IDS,
                                        *tags.CHECKOUT_TAG_IDS, *tags.SCANNER_TAG_IDS,
                                        *tags.BAG_TAG_IDS, *tags.ITEM_TAG_IDS}


def test_a_tag_two_areas_name_is_named_the_same_in_both():
  """Areas that share a building's paragraph name its tags too (the storeroom
  counter's four, the shop and its shelf, #736). `tag_names` keeps whichever
  area comes last, so a tag named two ways would be said one way in History
  and the places block, with no error: every tag is named one way wherever it
  is named."""
  names: dict[int, set[str]] = {}
  for spec in addresses.load()["areas"].values():
    for _, tags in addresses.texts(spec):
      for t, name in tags.items():
        names.setdefault(int(t), set()).add(name)
  assert {t: n for t, n in names.items() if len(n) > 1} == {}
  assert len(names[70]) == 1 and len([a for a in addresses.load()["areas"].values()
                                      if "70" in a["tags"]]) == 2, "premise: shared"


def test_a_job_at_a_task_area_carries_its_address_and_directions_and_no_other_does():
  from pluggybot.economy.cadence import Cadence, TaskProducer
  from pluggybot.economy.tasks import TaskBoard
  from pluggybot.lifecycle import task_producer
  board = TaskBoard(path=None)
  assert task_producer(board, HUMANOID_HOME).facts["places"] == addresses.areas()
  beat = Cadence(world=HUMANOID_HOME, first_at_s=0.0, every_s=1.0, ttl_s=100.0,
                 cooldown_s=0.0, max_offered=5, initial=1, kinds={"open_drawer": {}})
  maker = TaskProducer(board, beat, {"drawer": ["drawer"], "robot": ["r2_pluggybot"]},
                       facts={"places": addresses.areas()})
  job = maker._offer("open_drawer", "drawer", 0.0)
  shown = job.as_context(0.0)
  assert shown["address"] == addresses.address("facility")
  assert shown["directions"] == addresses.load()["areas"]["drawer"]["directions"]
  # ...its numbers are the job's own criterion (how far, how long), never
  # a position: no point, nor the address's coordinates
  numbers = set(re.findall(r"-?\d+(?:\.\d+)?", job.description))
  assert not re.search(r"\(\s*-?\d", job.description), "a point in the description"
  assert not {f"{shown['address']['x']:g}", f"{shown['address']['y']:g}"} & numbers
  assert job.as_dict()["params"]["address"] == shown["address"], "on the wire too"
  other = maker._offer("take_points", "r2_pluggybot", 0.0)
  assert not {"address", "directions"} & set(other.as_context(0.0))


# ---- 5c. the mind's view -----------------------------------------------------------------


def test_the_mind_sees_the_places_it_found_by_name_where_and_when():
  boss = ov.Overseer(ov.Menu.for_world(HUMANOID_HOME), client=1)
  life = stub_life(overseer=boss)
  try:
    assert overseer_context(life)["places"] == []
    life.body.places.see(FEED, 25.004, 4.8312, 0.0, SOUTH)
    life.body.run(life.body.hold_routine(2.0))
    assert places_context(life) == [{"tag": FEED, "name": "the lab's feed plate",
                                     "at": [25.0, 4.83], "seenSAgo": 2}]
    assert overseer_context(life)["places"] == places_context(life)
    life.body.places = None                     # a body that keeps none
    assert "places" not in overseer_context(life)
  finally:
    life.body.close()


def test_a_world_is_never_shown_where_its_furniture_stands(monkeypatch):
  """The lab's block names no position on a body that finds its places
  (#419): the world knows where the cage stands, and the mind is told the
  room and what is in the cage."""
  from dataclasses import replace
  from types import SimpleNamespace

  from pluggybot.lifecycle import HubLifecycle
  assert len(home.LAB_CAGE_XY) == 2, "premise: the world knows where"
  monkeypatch.setattr(HubLifecycle, "cage", property(lambda self: SimpleNamespace(
    context=lambda model, data, camera, aspect: {"cageInView": False, "mouse": None})))
  boss = ov.Overseer(replace(ov.Menu.for_world(HUMANOID_HOME), lab="lab"), client=1)
  life = stub_life(overseer=boss)
  try:
    shown = overseer_context(life)["lab"]
  finally:
    life.body.close()
  assert shown == {"room": "lab", "cageInView": False, "mouse": None}


def test_a_place_found_is_said_once_in_history_and_one_a_restart_brought_back_is_not(
    tmp_path):
  from pluggybot.body import StubBody
  from pluggybot.mind.thoughts import HISTORY, ThoughtFiles
  body = StubBody(grid_bounds=world_config(HUMANOID_HOME)["grid_bounds"])
  body.places.see(SHOCK, 24.0, 4.83, 0.0, SOUTH)          # as a restart brings it back
  thoughts = ThoughtFiles.open(str(tmp_path / "thoughts"))
  life = stub_life(body=body, thoughts=thoughts)

  def said(what):
    return sum(what in line for line in thoughts.volatile()[HISTORY])

  try:
    life.body.run(life.body.hold_routine(0.01))
    assert said("found") == 0, "a place a restart brought back was found again"
    body.places.see(FEED, 25.0, 4.83, 1.0, SOUTH)
    life.body.run(life.body.hold_routine(0.01))
    body.places.see(FEED, 25.0, 4.83, 2.0, SOUTH)
    life.body.run(life.body.hold_routine(0.01))
    assert said("found the lab's feed plate (tag 36) at (25.0, 4.8)") == 1
    body.forget_world()                                    # a true death's
    body.places.see(FEED, 25.0, 4.83, 3.0, SOUTH)
    life.body.run(life.body.hold_routine(0.01))
    assert said("found the lab's feed plate") == 2, "the new robot found it too"
  finally:
    life.body.close()


# ---- 5d. a true death ----------------------------------------------------------------------


def test_a_true_death_clears_the_map_and_the_places_and_grants_the_start():
  ledger = Ledger()
  life = stub_life(ledger=ledger, mortal=True, start_points=30)
  seen = []
  life.on_event.append(seen.append)
  try:
    life.body.places.see(FEED, 25.0, 4.83, 0.0, SOUTH)
    life.body.grid.grid[3:6, 3:6] = 2.0
    ledger.robots["pluggybot"]["hearts"] = 1
    life._die("flat", "the pack ran out")
    assert life.body.forgot == 1 and len(life.body.places) == 0
    assert not life.body.grid.grid.any() and not life.floor_explored
    assert ledger.balance() == 30 and ledger.granted() == 30
    acct = ledger.robots["pluggybot"]
    assert acct["balance"] == acct["granted"] == 30 and acct["earned"] == 0
    event = next(e for e in seen if e["type"] == "true_death")
    assert event["granted"] == 30
  finally:
    life.body.close()
  # ...and none where the world gives none, as before
  plain = Ledger()
  other = stub_life(ledger=plain, mortal=True)
  try:
    plain.robots["pluggybot"]["hearts"] = 1
    other._die("flat", "the pack ran out")
    assert plain.balance() == 0 and plain.granted() == 0
  finally:
    other.body.close()


def test_the_ledger_books_a_start_as_granted_and_keeps_every_term_across_a_load(tmp_path):
  """`granted` is a term in the identity and never `earned`. And a LOAD
  keeps the transfers' terms too: before this, `given` and `received` were
  written and never read back, so a restart after a gift broke the
  identity."""
  path = tmp_path / "ledger.json"
  ledger = Ledger(robots=("pluggybot", "r2_pluggybot"), path=path)
  ledger.robots["pluggybot"]["balance"] = 40
  ledger.transfer(15, "r2_pluggybot")
  out = ledger.archive("r2_pluggybot", start=30)
  assert out["granted"] == 30
  again = Ledger(robots=("pluggybot", "r2_pluggybot"), path=path)
  assert again.given("pluggybot") == 15 and again.granted("r2_pluggybot") == 30
  a = again.robots["r2_pluggybot"]
  assert (a["granted"] + a["earned"] - a["consumed"] - a["spent"] - a.get("given", 0)
          + a.get("received", 0)) == a["balance"] == 30
  assert again.snapshot()["r2_pluggybot"]["granted"] == 30
