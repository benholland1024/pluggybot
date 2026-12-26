"""With no LIDAR the other robot is FOUND in the D435's depth and carried by
its word, never named or placed by the simulator (#837 lane B).

Each rule pinned as cheaply as it fails:

  1. THE FINDING (`perception.peers.find`): a body-sized thing standing near
     where the word says, apart from a wall behind it; nothing where there is
     none; a low box no standing robot, a lying one only where its word says
     it is down.
  2. THE CARRYING (`PeerTrack`): the offset a sighting taught carried onto
     the word; dropped when either belief jumps; the gate wide again once the
     word says it is down, until it is seen.
  3. THE FRAME (`HumanoidMission._found_peers`, called directly): found, its
     points leave the frame's for the peer channel by root, and the sighting
     is kept in this robot's map.
  4. THE PLACEMENT (`HubLifecycle.keep_clear` on the stub): with no LIDAR, the
     camera's placement, standing, resting, lying or dead -- never its body.
  5. THE SPLIT: with no LIDAR the D435 owns no other robot's pixels.

The flights are in docs/SimNotes.md, "The other robot by camera".
"""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.body import KeepClear, StubBody
from pluggybot.humanoid.mission import HumanoidMission
from pluggybot.perception import peers as pp
from pluggybot.perception.depth import DepthFrame
from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path

RNG = np.random.default_rng(7)


def _standing(x, y, n=600, r=0.20, top=0.95):
  """A standing robot's legs and hips as the D435 sees them from the origin:
  its near half-cylinder's surface, 0.15 m up to `top`."""
  a = math.atan2(-y, -x) + RNG.uniform(-math.pi / 2, math.pi / 2, n)
  return np.column_stack([x + r * np.cos(a), y + r * np.sin(a), RNG.uniform(0.15, top, n)])


def _wall(x, y0=-2.0, y1=2.0, n=1500):
  return np.column_stack([np.full(n, x), RNG.uniform(y0, y1, n), RNG.uniform(0.0, 1.2, n)])


def _floor(n=800):
  return np.column_stack([RNG.uniform(0.5, 3.0, n), RNG.uniform(-1.5, 1.5, n), RNG.normal(0.0, 0.01, n)])


# ---- 1. the finding -----------------------------------------------------------------


def test_a_robot_standing_near_its_word_is_found_apart_from_the_wall_behind_it():
  body = _standing(2.0, 0.3)
  pts = np.vstack([_floor(), _wall(2.45), body])
  got = pp.find(pts, (2.3, 0.6), 1.5)
  assert got is not None
  place, mine = got
  # ...at its middle, the near surface pushed on along the ray
  assert math.dist(place, (2.0, 0.3)) < 0.12
  assert mine[-len(body):].mean() > 0.9, "its own points"
  assert not mine[:len(pts) - len(body)].any() or mine[:len(pts) - len(body)].mean() < 0.01, "the wall's"


def test_nothing_is_found_where_no_body_stands_nor_a_body_past_the_gate():
  pts = np.vstack([_floor(), _wall(2.45)])
  assert pp.find(pts, (2.0, 0.3), 1.5) is None
  pts = np.vstack([_floor(), _standing(2.0, 1.4)])
  assert pp.find(pts, (2.0, -1.0), 1.0) is None, "its middle outside the gate"


def test_a_low_box_is_no_robot_standing_but_one_lying_where_the_word_says_it_is_down():
  box = np.column_stack([RNG.uniform(1.6, 2.6, 900), RNG.uniform(0.0, 0.4, 900), RNG.uniform(0.15, 0.40, 900)])
  pts = np.vstack([_floor(), box])
  assert pp.find(pts, (2.1, 0.2), 1.5) is None
  got = pp.find(pts, (2.1, 0.2), 1.5, lying=True)
  assert got is not None and math.dist(got[0], (2.1, 0.2)) < 0.3


# ---- 2. the carrying --------------------------------------------------------------


def test_the_offset_a_sighting_taught_is_carried_onto_the_word_and_dropped_at_a_jump():
  tr = pp.PeerTrack()
  assert tr.place((1.0, 2.0)) == (1.0, 2.0) and tr.radius((1.0, 2.0), 0.0) == pp.GATE_UNSEEN_M
  tr.heard((1.0, 2.0), (0, 0, 0))
  tr.saw(5.0, (1.4, 2.3), (1.0, 2.0), walked=3.0)
  assert tr.place((2.0, 2.0)) == pytest.approx((2.4, 2.3)), "the word moved on, the offset with it"
  assert tr.radius((1.0, 2.0), 3.0) == pp.GATE_SEEN_M
  assert tr.radius((2.0, 2.0), 4.0) == pytest.approx(pp.GATE_SEEN_M + 2 * pp.DOUBT_PER_M)
  # ...its word jumping (its belief re-placed) drops it
  tr.heard((1.1, 2.0), (0, 0, 0))
  tr.heard((1.1 + 1.2 * pp.WORD_JUMP_M, 2.0), (0, 0, 0))
  assert tr.offset() == (0.0, 0.0) and tr.radius((1.5, 2.0), 3.0) == pp.GATE_UNSEEN_M
  # ...and so does this robot's own belief jumping (a station's fix)
  tr.saw(6.0, (1.9, 2.3), (1.5, 2.0), walked=3.0)
  tr.heard((1.5, 2.0), (0.02, 0.0, 0.0))
  assert tr.offset() == pytest.approx((0.4, 0.3)), "a correction under the bar keeps it"
  tr.heard((1.5, 2.0), (0.0, 1.2 * pp.BELIEF_JUMP_M, 0.0))
  assert tr.offset() == (0.0, 0.0)


def test_a_word_that_it_is_down_widens_the_gate_until_it_is_seen_again():
  tr = pp.PeerTrack()
  tr.saw(5.0, (1.4, 2.3), (1.0, 2.0), walked=0.0)
  tr.heard((1.0, 2.0), (0, 0, 0), standing=False)
  assert tr.radius((1.0, 2.0), 0.0) == pp.GATE_UNSEEN_M and tr.offset() == pytest.approx((0.4, 0.3))
  tr.heard((1.0, 2.0), (0, 0, 0), standing=True)
  assert tr.radius((1.0, 2.0), 0.0) == pp.GATE_UNSEEN_M, "stood up: still loose until seen"
  tr.saw(9.0, (1.2, 2.2), (1.0, 2.0), walked=0.0)
  assert tr.radius((1.0, 2.0), 0.0) == pp.GATE_SEEN_M
  assert pp.PeerTrack.back(tr.kept()) == tr, "kept across a restart"


# ---- 3. the frame -----------------------------------------------------------------


def _mission(word, pose=(0.0, 0.0, 0.0), down=False, sensors="cameras"):
  kc = KeepClear(9.0, 9.0, down=down, root="r2_pluggybot", word=word)
  return NS(sensors=sensors, others=[lambda: kc], pose=pose, odo=NS(corrected=np.zeros(3)), walked_m=0.0,
            peer_tracks={}, _bodies=lambda: [kc])


def _depth(points):
  return DepthFrame(z=np.zeros((1, 1)), points=np.asarray(points, float), self_fraction=0.0)


def test_a_robot_found_leaves_the_frames_points_for_its_peer_channel_and_is_kept_in_the_map():
  """This robot at (1, 1) facing +y: the other stands 2 m ahead of it, (1, 3)
  in its map, while its word says (1.3, 3.2)."""
  body = _standing(2.0, 0.0)
  room = np.vstack([_floor(), _wall(3.5)])
  mi = _mission((1.3, 3.2), pose=(1.0, 1.0, math.pi / 2))
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, body])), 12.0)
  assert set(out.peer_roots) == {"r2_pluggybot"} and len(out.peers) >= 0.9 * len(body)
  assert len(out.points) + len(out.peers) == len(room) + len(body)
  tr = mi.peer_tracks["r2_pluggybot"]
  assert tr.t == 12.0 and math.dist(tr.at, (1.0, 3.0)) < 0.12
  assert mi.peer_tracks["r2_pluggybot"].place((1.3, 3.2)) == pytest.approx(tr.at)
  # ...nobody where none stands: the frame as it was, the word unseen
  mi = _mission((1.3, 3.2), pose=(1.0, 1.0, math.pi / 2))
  frame = _depth(room)
  assert HumanoidMission._found_peers(mi, frame, 12.0) is frame
  assert mi.peer_tracks["r2_pluggybot"].at is None


def test_with_the_lidar_or_alone_a_frame_is_left_as_it_was():
  frame = _depth(np.vstack([_floor(), _standing(2.0, 0.0)]))
  assert HumanoidMission._found_peers(_mission((2.0, 0.0), sensors="lidar"), frame, 1.0) is frame
  alone = _mission((2.0, 0.0))
  alone.others = []
  assert HumanoidMission._found_peers(alone, frame, 1.0) is frame


# ---- 4. the placement -------------------------------------------------------------


def _watched():
  life = stub_life()
  life.data.time = 10.0
  life.body.x, life.body.y = 1.0, 2.0
  life.body.footprint_centre = lambda: (1.4, 2.3)
  eye = StubBody()
  eye.sensors = "cameras"
  eye.as_seen = lambda x, y: (x - 0.1, y + 0.2)
  return life, eye


def test_with_no_lidar_a_robot_is_where_the_camera_places_it_never_its_body():
  life, eye = _watched()
  keep = life.keep_clear(seen_by=eye)
  assert (keep.x, keep.y) == (1.0, 2.0) and keep.word == (1.0, 2.0) and not keep.seen, "its word, unseen"
  eye.placements[life.root] = (1.35, 2.25)
  eye.sightings[life.root] = 10.0
  keep = life.keep_clear(seen_by=eye)
  assert (keep.x, keep.y) == (1.35, 2.25) and keep.seen
  # ...resting, lying, dead or stepping aside: still the camera's, never the truth's (1.3, 2.5)
  for state in ("resting", "making_way"):
    setattr(life.body, state, True if state == "resting" else "r2_pluggybot")
    keep = life.keep_clear(seen_by=eye)
    assert (keep.x, keep.y) == (1.35, 2.25) and not keep.seen and keep.word == (1.0, 2.0)
    setattr(life.body, state, False if state == "resting" else None)
  life.dead = {"cause": "flat"}
  keep = life.keep_clear(seen_by=eye)
  assert keep.dead and (keep.x, keep.y) == (1.35, 2.25) and keep.said is None and keep.word == (1.0, 2.0)


def test_with_the_lidar_a_robot_resting_is_still_where_its_body_lies():
  life, eye = _watched()
  eye.sensors = "lidar"
  life.body.resting = True
  keep = life.keep_clear(seen_by=eye)
  assert (keep.x, keep.y) == pytest.approx((1.3, 2.5)) and keep.resting


# ---- 5. the split -----------------------------------------------------------------


def test_with_no_lidar_the_d435_owns_no_other_robots_pixels():
  """`know_peer` with no LIDAR leaves the other robot in the camera's cloud
  (found there), with the LIDAR splits it out by geom (#328)."""
  from test_sensors import _body
  for sensors, split in (("cameras", False), ("lidar", True)):
    b = _body(sensors=sensors)
    b.know_peer("r2_pluggybot")
    assert ("r2_pluggybot" in b.mission.depth._other_roots) is split, sensors
    if not split:
      assert not b.mission.peer_root_of, "no geom names a robot"
