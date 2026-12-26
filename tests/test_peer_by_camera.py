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
  6. THE GROUND A FOUND ROBOT STANDS ON (`_found_peers`, B51): forgotten in
     the map and the planner's layer, within `FOUND_CLEAR_M`, as the frame is
     taken; and a first sighting far off allows the camera's range noise in
     its width.

The flights are in docs/SimNotes.md, "The other robot by camera".
"""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.body import KeepClear, StubBody
from pluggybot.humanoid.mission import LOW_OCC, HumanoidMission
from pluggybot.mapping.occupancy_grid import OccupancyGrid
from pluggybot.perception import peers as pp
from pluggybot.perception.depth import NOISE_K, DepthFrame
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
  post = np.column_stack([RNG.uniform(1.97, 2.03, 300), RNG.uniform(-0.03, 0.03, 300), RNG.uniform(0.0, 1.2, 300)])
  assert pp.find(np.vstack([_floor(), post]), (2.0, 0.0), 1.5) is None, "a post is narrower than a body"


def test_a_low_box_is_no_robot_standing_but_one_lying_where_the_word_says_it_is_down():
  box = np.column_stack([RNG.uniform(1.6, 2.6, 900), RNG.uniform(0.0, 0.4, 900), RNG.uniform(0.15, 0.40, 900)])
  pts = np.vstack([_floor(), box])
  assert pp.find(pts, (2.1, 0.2), 1.5) is None
  got = pp.find(pts, (2.1, 0.2), 1.5, "lying")
  assert got is not None and math.dist(got[0], (2.1, 0.2)) < 0.3


def test_a_found_robots_own_points_are_its_clusters_feet_to_head_never_a_discs():
  """Its feet under the band it is found in leave the frame with it, and a
  post beside it does not; lying, its whole length goes, ends and all."""
  body = _standing(2.0, 0.0)
  feet = np.column_stack([RNG.uniform(1.85, 2.0, 80), RNG.uniform(-0.15, 0.15, 80), RNG.uniform(0.05, 0.14, 80)])
  post = np.column_stack([RNG.uniform(2.22, 2.28, 300), RNG.uniform(0.22, 0.28, 300), RNG.uniform(0.0, 1.2, 300)])
  pts = np.vstack([_floor(), post, body, feet])
  place, mine = pp.find(pts, (2.0, 0.0), 1.5)
  assert math.dist(place, (2.0, 0.0)) < 0.12
  n = len(body) + len(feet)
  assert mine[-n:].mean() > 0.97, "its legs and its feet"
  assert not mine[len(pts) - n - len(post):len(pts) - n].any(), "the post beside it"
  lying = np.column_stack([RNG.uniform(1.8, 2.1, 1500), RNG.uniform(-0.6, 0.6, 1500), RNG.uniform(0.05, 0.30, 1500)])
  pts = np.vstack([_floor(), lying])
  place, mine = pp.find(pts, (2.0, 0.0), 1.5, "lying")
  assert mine[-len(lying):].mean() > 0.97, "its head and its feet with its middle"
  assert mine[:len(pts) - len(lying)][_floor_rows(pts, len(lying))].mean() < 0.05, "never the floor"


def test_two_bodies_alike_near_the_word_are_neither_taken():
  """Furniture as near a word 0.6 m off as its robot: the nearer by
  `AMBIGUOUS_M` is taken, else neither -- a wrong find teaches a wrong offset."""
  a, b = _standing(2.0, 0.0), _standing(2.0, 0.9)
  pts = np.vstack([_floor(), a, b])
  place, mine = pp.find(pts, (2.0, 0.40), 1.5)
  assert place is None and mine[-len(a) - len(b):].mean() > 0.9, "no placement; both its rows"
  got = pp.find(pts, (2.0, -0.1), 1.5)
  assert got is not None and math.dist(got[0], (2.0, 0.0)) < 0.12
  # ...and in the frame: both off the map into the drive, nobody seen, none taught
  mi = _mission((2.0, 0.4))
  out = HumanoidMission._found_peers(mi, _depth(pts), 3.0)
  assert set(out.peer_roots) == {""} and len(out.peers) >= 0.9 * (len(a) + len(b))
  assert mi.peer_ambiguities == 1 and mi.peer_tracks["r2_pluggybot"].at is None


def _floor_rows(pts, n):
  return pts[:len(pts) - n, 2] < pp.FOOT_Z


def test_a_robot_pressed_to_its_station_is_kept_off_the_map_by_its_word_and_not_seen():
  """Plugged in, its points join the station's and no body is found; its
  word is the station's fix, right to centimetres: the points near it leave
  the frame (root "", nobody seen) and no offset is taught."""
  body = _standing(2.0, 0.0)
  station = np.column_stack([RNG.uniform(2.02, 2.4, 1500), RNG.uniform(-0.35, 0.35, 1500),
                             RNG.uniform(0.0, 1.0, 1500)])
  room = np.vstack([_floor(), station])
  assert pp.find(np.vstack([room, body]), (2.0, 0.0), 1.5) is None, "one piece with the station"
  mi = _mission((2.0, 0.0), plugged=(2.4, 0.0))
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, body])), 3.0)
  assert set(out.peer_roots) == {""} and len(out.peers) >= 0.9 * len(body)
  assert mi.peer_tracks["r2_pluggybot"].at is None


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


def test_a_fall_of_its_own_widens_every_gate_until_each_robot_is_seen_again():
  """Its own body moved and its belief did not: every offset is suspect."""
  tr = pp.PeerTrack()
  tr.saw(5.0, (1.4, 2.3), (1.0, 2.0), walked=0.0, falls=2)
  tr.heard((1.0, 2.0), (0, 0, 0), falls=2)
  assert tr.radius((1.0, 2.0), 0.0) == pp.GATE_SEEN_M
  tr.heard((1.0, 2.0), (0, 0, 0), falls=3)
  assert tr.radius((1.0, 2.0), 0.0) == pp.GATE_UNSEEN_M
  tr.saw(9.0, (1.2, 2.2), (1.0, 2.0), walked=0.0, falls=3)
  assert tr.radius((1.0, 2.0), 0.0) == pp.GATE_SEEN_M and pp.PeerTrack.back(tr.kept()) == tr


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


def _mission(word, pose=(0.0, 0.0, 0.0), down=False, sensors="cameras", dead=False, legs="stand", level=True,
             plugged=None):
  kc = KeepClear(9.0, 9.0, down=down, dead=dead, root="r2_pluggybot", word=word, plugged=plugged)
  grid = OccupancyGrid(-6.0, -6.0, 6.0, 6.0)
  return NS(sensors=sensors, others=[lambda: kc], pose=pose, odo=NS(corrected=np.zeros(3)), walked_m=0.0,
            peer_tracks={}, _bodies=lambda: [kc], legs=legs, level=lambda: level, falls=0, peer_ambiguities=0,
            peer_far=0, peer_still=0, peer_cut=0, peer_forgot=0, placing=None, grid=grid,
            low=np.zeros_like(grid.grid), maps=lambda: True)


def _depth(points):
  return DepthFrame(z=np.zeros((1, 1)), points=np.asarray(points, float), self_fraction=0.0)


def test_a_robot_found_leaves_the_frames_points_for_its_peer_channel_and_is_kept_in_the_map():
  """This robot at (1, 1) facing +y: the other stands 2 m ahead of it, (1, 3)
  in its map, while its word says (1.3, 3.2)."""
  body = _standing(2.0, 0.0)
  room = np.vstack([_floor(), _wall(3.5)])
  mi = _mission((1.3, 3.2), pose=(1.0, 1.0, math.pi / 2))
  for t in (12.0, 12.2, 12.4):
    out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, body])), t)
  assert set(out.peer_roots) == {"r2_pluggybot"} and len(out.peers) >= 0.9 * len(body)
  assert len(out.points) + len(out.peers) == len(room) + len(body)
  tr = mi.peer_tracks["r2_pluggybot"]
  assert tr.t == 12.4 and math.dist(tr.at, (1.0, 3.0)) < 0.12
  assert mi.peer_tracks["r2_pluggybot"].place((1.3, 3.2)) == pytest.approx(tr.at)
  # ...nobody where none stands: the frame as it was, the word unseen
  mi = _mission((1.3, 3.2), pose=(1.0, 1.0, math.pi / 2))
  frame = _depth(room)
  assert HumanoidMission._found_peers(mi, frame, 12.0) is frame
  assert mi.peer_tracks["r2_pluggybot"].at is None


def test_a_robot_dead_on_its_feet_is_found_standing():
  """A death leaves the body as it stood: looked for lying, it was never
  found, and its pixels went into the map for the 300 s to its stand-up."""
  body = _standing(2.0, 0.0, top=1.4)
  mi = _mission((2.1, 0.2), dead=True)
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), body])), 3.0)
  assert len(out.peers) >= 0.9 * len(body)
  assert pp.shape_for(down=True, dead=True) == "lying" and pp.shape_for(down=False, dead=False) == "standing"


def test_a_first_sighting_teaches_only_once_it_holds_three_frames():
  """Round 1's station_beside d k1: in the widest gate (1.5 m round a word
  0.64 m off) one frame's edge of a larger thing was body-shaped, and that
  frame taught an offset 1.7 m wrong for the rest of the flight. Never seen,
  a body found is kept off the map and given to the drive, unseen (root ""),
  and teaches once `REANCHOR_FRAMES` frames running hold it; one that does not
  hold teaches nothing."""
  body, room = _standing(2.0, 0.0), _floor()
  mi = _mission((2.1, 0.2))
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, body])), 3.0)
  assert set(out.peer_roots) == {""} and len(out.peers) >= 0.9 * len(body)
  assert mi.peer_tracks["r2_pluggybot"].at is None, "one frame teaches nothing"
  HumanoidMission._found_peers(mi, _depth(np.vstack([room, body])), 3.2)
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, body])), 3.4)
  assert set(out.peer_roots) == {"r2_pluggybot"} and math.dist(mi.peer_tracks["r2_pluggybot"].at, (2.0, 0.0)) < 0.12
  # ...a body-shaped thing that does not hold from frame to frame
  mi = _mission((2.1, 0.2))
  for t, x in ((3.0, 2.0), (3.2, 2.0), (3.4, 2.0 + 2 * pp.REANCHOR_HOLD_M)):
    HumanoidMission._found_peers(mi, _depth(np.vstack([room, _standing(x, 0.0)])), t)
  assert mi.peer_tracks["r2_pluggybot"].at is None
  # ...and once seen, a frame teaches at once, as before
  HumanoidMission._found_peers(mi, _depth(np.vstack([room, _standing(2.6, 0.0)])), 3.6)
  HumanoidMission._found_peers(mi, _depth(np.vstack([room, _standing(2.6, 0.0)])), 3.8)
  assert mi.peer_tracks["r2_pluggybot"].t == 3.8
  HumanoidMission._found_peers(mi, _depth(np.vstack([room, _standing(2.65, 0.05)])), 4.0)
  assert mi.peer_tracks["r2_pluggybot"].t == 4.0


def test_a_robot_seen_that_a_frame_misses_is_kept_off_the_map_by_its_track():
  """Round 1's head_on_hall d0 k1 (replayed): the other robot head-on read
  0.45-0.46 m wide, at `SPAN_STANDING_M`'s bound, and missed every other
  frame; each missed frame laid its body in this robot's map as a wall, which
  it planned round, never holding for a robot. Seen, its track not loose, a
  frame that does not find it takes the points within `TRACK_KEEP_M` of
  where the track places it out of the map, for the drive, unseen; the room
  past that stays the map's."""
  room = np.vstack([_floor(), _wall(3.5)])
  mi = _mission((2.1, 0.2))
  for t in (3.0, 3.2, 3.4):
    HumanoidMission._found_peers(mi, _depth(np.vstack([room, _standing(2.0, 0.0)])), t)
  assert mi.peer_tracks["r2_pluggybot"].at is not None, "the premise: seen"
  wide = _standing(2.0, 0.0, r=0.30)
  assert pp.find(np.vstack([room, wide]), (2.0, 0.0), pp.GATE_SEEN_M) is None, "the premise: missed"
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, wide])), 3.6)
  assert set(out.peer_roots) == {""} and len(out.peers) >= len(wide)
  assert len(out.points) >= len(room) - 40, "the wall 1.5 m past it, and the floor round it, stay"
  assert mi.peer_tracks["r2_pluggybot"].t == 3.4, "and teaches nothing"
  # ...seen longer ago than `TRACK_KEEP_S`, a miss is the map's again
  frame = _depth(np.vstack([room, wide]))
  assert HumanoidMission._found_peers(mi, frame, 3.4 + pp.TRACK_KEEP_S + 0.2) is frame
  # ...never seen, nothing is kept by a track it has not got
  mi = _mission((2.1, 0.2))
  assert HumanoidMission._found_peers(mi, frame, 3.0) is frame


def test_a_body_continuing_a_fresh_track_may_be_wider_than_a_first_sighting():
  """Strict to begin, lenient to go on: the head-on robot's 0.45-0.46 m sat
  on `SPAN_STANDING_M`, the cause of the misses `TRACK_KEEP_M` nets. Seen
  within `TRACK_KEEP_S`, in its gate, a body may span `SPAN_CONTINUE_M`; never
  seen, or seen long ago, it may not."""
  room = np.vstack([_floor(), _wall(3.5)])
  wide = _standing(2.0, 0.0, r=0.25)
  span = float((np.percentile(wide[:, :2], 95, axis=0) - np.percentile(wide[:, :2], 5, axis=0)).max())
  assert pp.SPAN_STANDING_M < span <= pp.SPAN_CONTINUE_M, "the premise"
  mi = _mission((2.1, 0.2))
  frame = _depth(np.vstack([room, wide]))
  assert HumanoidMission._found_peers(mi, frame, 3.0) is frame, "a first sighting, too wide"
  for t in (3.2, 3.4, 3.6):
    HumanoidMission._found_peers(mi, _depth(np.vstack([room, _standing(2.0, 0.0)])), t)
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([room, wide])), 3.8)
  assert set(out.peer_roots) == {"r2_pluggybot"} and mi.peer_tracks["r2_pluggybot"].t == 3.8
  assert HumanoidMission._found_peers(mi, frame, 3.8 + pp.TRACK_KEEP_S + 0.2) is frame, "seen long ago"


@pytest.mark.parametrize("legs,level", [("getup", True), ("stand", False)])
def test_a_frame_taken_getting_up_or_tilted_splits_the_robot_off_but_teaches_no_offset(legs, level):
  """Its own pose and the frame's heights are doubtful there: the offset
  learnt would place the other robot wrong until either belief jumped."""
  body = _standing(2.0, 0.0)
  mi = _mission((2.1, 0.2), legs=legs, level=level)
  for t in (3.0, 3.2, 3.4):
    out = HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), body])), t)
  assert len(out.peers) >= 0.9 * len(body), "out of the map and into the drive all the same"
  assert mi.peer_tracks["r2_pluggybot"].at is None


def _lying(x, y, n=1200):
  return np.column_stack([RNG.uniform(x - 0.15, x + 0.15, n), RNG.uniform(y - 0.6, y + 0.6, n),
                          RNG.uniform(0.05, 0.30, n)])


def _unaccounted(blobs, solid=None, free=True):
  """A robot whose word said it was down, its gate (1.5 m round its word
  (2, 0)) empty, and `blobs` lying beyond it, over three frames."""
  mi = _mission((2.0, 0.0), down=True)
  if free:
    mi.grid.grid[:] = -2.0
  if solid is not None:
    for dx in np.arange(-0.3, 0.31, 0.05):
      for dy in np.arange(-0.6, 0.61, 0.05):
        ix, iy = mi.grid.world_to_cell(solid[0] + dx, solid[1] + dy)
        mi.grid.grid[iy, ix] = 5.0
  pts = np.vstack([_floor(), *blobs])
  outs = [HumanoidMission._found_peers(mi, _depth(pts), t) for t in (3.0, 3.2, 3.4)]
  return mi, outs, pts


def test_a_robot_unaccounted_after_a_fall_is_kept_off_the_map_and_re_anchored_by_the_one_body_near_its_word():
  """A fall moved its body past its gate and not its belief: the body on
  free floor near its word goes to the drive, never the map, and alone three
  frames running it re-anchors the track."""
  body = _lying(2.0, 2.3)
  mi, outs, _ = _unaccounted([body])
  assert all(set(o.peer_roots) == {""} and len(o.peers) >= 0.9 * len(body) for o in outs)
  tr = mi.peer_tracks["r2_pluggybot"]
  assert tr.at is not None and math.dist(tr.at, (2.0, 2.3)) < 0.25, "re-anchored at the third frame"
  assert not tr.loose and tr.place((2.0, 0.0)) == pytest.approx(tr.at)


def test_a_body_unaccounted_for_on_floor_the_map_holds_solid_is_the_rooms_and_two_re_anchor_nothing():
  body = _lying(2.0, 2.3)
  mi, outs, pts = _unaccounted([body], solid=(2.0, 2.3))
  assert all(len(o.points) == len(pts) for o in outs), "furniture the map holds: mapped as it was"
  assert mi.peer_tracks["r2_pluggybot"].at is None
  mi, outs, _ = _unaccounted([body, _lying(2.0, -2.3)])
  assert all(len(o.peers) >= 1.8 * len(body) for o in outs), "both off the map"
  assert mi.peer_tracks["r2_pluggybot"].at is None, "which one is it? neither re-anchors"


def test_on_floor_never_measured_a_body_unaccounted_for_is_the_rooms_and_re_anchors_nothing():
  """Unknown floor is where unmapped furniture stands: cut from the frame
  there, it would never be mapped, and a chair could re-anchor the track."""
  body = _lying(2.0, 2.3)
  mi, outs, pts = _unaccounted([body], free=False)
  assert all(len(o.points) == len(pts) for o in outs)
  assert mi.peer_tracks["r2_pluggybot"].at is None


def test_a_robot_fallen_before_its_track_began_is_not_unaccounted():
  """A track begun after this robot's falls (a stand-up clears them) counts
  none of them: else every robot unseen read as unaccounted."""
  mi = _mission((2.0, 0.0))
  mi.falls = 1
  mi.grid.grid[:] = -2.0
  body = _lying(2.0, 2.3)
  pts = np.vstack([_floor(), body])
  out = HumanoidMission._found_peers(mi, _depth(pts), 3.0)
  assert len(out.points) == len(pts) and not mi.peer_tracks["r2_pluggybot"].loose


def test_one_instant_teaches_once_and_a_looks_frame_teaches_nothing():
  tr = pp.PeerTrack()
  for t in (3.0, 3.0, 3.2):
    assert not tr.candidate(t, (1.0, 1.0), (0.0, 0.0), 0.0, (0, 0, 0), 0)
  assert tr.candidate(3.4, (1.0, 1.0), (0.0, 0.0), 0.0, (0, 0, 0), 0), "the third instant, not the third call"
  mi = _mission((2.1, 0.2))
  for t in (3.0, 3.2, 3.4):
    out = HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), _standing(2.0, 0.0)])), t, quiet=True)
  assert len(out.peers) and mi.peer_tracks["r2_pluggybot"].at is None


def test_a_first_sighting_that_holds_still_while_its_word_walks_teaches_nothing():
  # Round 2's head_on d k0: furniture held its place within 0.02 m while the word walked
  # 0.17 m over three frames, and taught an offset 1.9 m wrong. A robot's place walks with its
  # word, and its teach comes at the third frame as before -- even seen by an observer whose
  # heading belief is off (the fallen robot's: its place turns but still moves).
  def run(places, words):
    tr = pp.PeerTrack()
    return tr, [tr.candidate(5.0 + 0.2 * i, p, w, 0.0, (0, 0, 0), 0) for i, (p, w) in enumerate(zip(places, words))]
  walking = [(0.08 * i, 0.0) for i in range(6)]
  _, taught = run([(2.0, 1.0)] * 6, walking)
  assert not any(taught), "a still thing beside a walking word taught"
  _, taught = run([(2.0, 1.0)] * 6, walking[:4] + walking[2::-1][:2])
  assert not any(taught), "a word walked out and back taught the still thing it was refused"
  _, taught = run([(2.0 + x, 0.3) for x, _ in walking], walking)
  assert taught[:3] == [False, False, True], "a robot walking with its word is taught at the third frame"
  turned = [(2.0 + 0.06 * i, 0.3 + 0.05 * i) for i in range(6)]
  _, taught = run(turned, walking)
  assert taught[2], "a place that turns as it walks is a robot seen through a wrong heading"
  _, taught = run([(2.0, 1.0)] * 6, [(0.0, 0.0)] * 6)
  assert taught[2], "a still robot is taught as before"
  _, taught = run([(2.0, 1.0)] * 6, [(0.0, 0.0)] * 2 + [(0.35, 0.0)] * 4)
  assert taught[:5] == [False] * 4 + [True], "a word that jumped (a station's fix) is no walk: its run begins again"
  tr = pp.PeerTrack()
  taught = [tr.candidate(5.0 + 0.2 * i, (2.0, 1.0), (0.0, 0.0), 0.0, (0.0 if i < 2 else 0.2, 0, 0), 0)
            for i in range(5)]
  assert taught == [False] * 4 + [True], "this robot's own belief corrected begins the run again"
  tr, _ = run([(2.0, 1.0)] * 2, walking)
  back = pp.PeerTrack.back(tr.kept())
  assert back.cand == tr.cand and not back.candidate(5.4, (2.0, 1.0), walking[2], 0.0, (0, 0, 0), 0)
  assert pp.PeerTrack.back(tr.kept()[:-2] + [[5.2, [2.0, 1.0], 2]]).cand is None, "an older save begins again"


def test_a_track_kept_before_its_falls_and_lessons_were_kept_comes_back():
  old = [5.0, [1.4, 2.3], [1.0, 2.0], 3.0, [0.0, 0.0, 0.0], [1.0, 2.0], False]
  tr = pp.PeerTrack.back(old)
  assert tr.at == (1.4, 2.3) and tr.falls_then == 0 and tr.cand is None


def test_one_body_near_two_unaccounted_robots_words_leaves_the_frame_once():
  body = _lying(2.0, 0.0)
  kcs = [KeepClear(9.0, 9.0, down=True, root=r, word=w) for r, w in (("r2", (2.0, 3.05)), ("r3", (2.0, -3.05)))]
  mi = _mission((0.0, 0.0))
  mi._bodies = lambda: kcs
  mi.grid.grid[:] = -2.0
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), body])), 3.0)
  assert len(out.peers) <= len(body) and len(out.peers) >= 0.9 * len(body)


def test_a_gate_narrowed_by_a_fresh_sighting_trusts_the_nearer_body():
  """A robot 0.1 m from where its word and offset say, a chair back 0.5 m:
  alike to the widest gate, not to one 0.6 m round."""
  a, chair = _standing(2.0, 0.0), _standing(2.0, 0.55)
  pts = np.vstack([_floor(), a, chair])
  gate = (1.87, 0.075)
  place, _ = pp.find(pts, gate, pp.GATE_UNSEEN_M)
  assert place is None, "1.5 m round: alike"
  place, _ = pp.find(pts, gate, pp.GATE_SEEN_M)
  assert place is not None and math.dist(place, (2.0, 0.0)) < 0.12


def _near_floor(n=400):
  """Floor short of 1.5 m: nothing at a body's heights."""
  return np.column_stack([RNG.uniform(0.5, 1.5, n), RNG.uniform(-1.5, 1.5, n), RNG.normal(0.0, 0.01, n)])


def _taught():
  """A track taught at (2, 0) by three frames, its word (2.1, 0.2): its gate
  0.6 m round that place."""
  mi = _mission((2.1, 0.2))
  for t in (3.0, 3.2, 3.4):
    HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), _standing(2.0, 0.0)])), t)
  tr = mi.peer_tracks["r2_pluggybot"]
  assert math.dist(tr.at, (2.0, 0.0)) < 0.12 and not tr.loose, "the premise: taught"
  return mi, tr


def _says(mi, word):
  kc = KeepClear(9.0, 9.0, root="r2_pluggybot", word=word)
  mi._bodies = lambda: [kc]


def test_a_taught_track_is_never_taught_by_a_body_a_bodys_width_off_its_place():
  """B50's mall flights: robot 1 turned from the seat, robot 2 out of its
  view, and the charger box, at the rim of robot 2's gate and alone in it,
  taught that track 0.83 m wrong in one frame. A taught track, not loose,
  learns nothing from a body farther than a body's width from its place
  (`RETEACH_JUMP_M`): that body goes to the drive unnamed; one nearer is
  taught at once, as before; a loose one by one frame, however far."""
  mi, tr = _taught()
  body = _standing(2.65, 0.0)          # ...placed 0.60 m behind the place, inside the 0.6 m gate
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), body])), 3.6)
  assert tr.t == 3.4 and math.dist(tr.at, (2.0, 0.0)) < 0.12, "not taught"
  assert set(out.peer_roots) == {""} and len(out.peers) >= 0.9 * len(body), "off the map, unnamed"
  assert mi.peer_far == 1 and [math.dist(u, (2.6, 0.0)) < 0.1 for u in mi.unnamed_seen[1]] == [True]
  HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.0, 0.4)])), 3.8)
  assert tr.t == 3.8 and math.dist(tr.at, (2.0, 0.4)) < 0.12, "a body nearer than a body's width"
  mi.falls = 1
  HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.0, -0.9)])), 4.0)
  assert tr.t == 4.0 and math.dist(tr.at, (2.0, -0.9)) < 0.12, "loose: this robot fell"


def test_the_bar_stays_a_bodys_width_however_far_either_walked():
  """Main's ruling on B50's two bars, flown alike: a wrong lesson moves the
  place a hand or a step keeps off a robot it cannot see, a refused right one
  leaves the old offset and the body kept off unnamed. So the bar does not
  grow with the gate: after a long walk unseen, a body 0.78 m off a place
  carried 1.1 m round teaches nothing, until either belief jumps."""
  mi, tr = _taught()
  mi.walked_m = 10.0
  assert tr.radius((2.1, 0.2), 10.0) == pytest.approx(1.1), "the premise: a gate grown by the walk"
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.0, 0.8)])), 3.6)
  assert tr.t == 3.4 and math.dist(tr.at, (2.0, 0.0)) < 0.12 and mi.peer_far == 1, "0.78 m off: refused"
  assert set(out.peer_roots) == {""}, "kept off the map unnamed"


def test_a_body_too_far_to_teach_keeps_the_place_kept_as_a_frame_that_misses_it():
  """A frame that misses a fresh track keeps what stands round its place off
  the map (`TRACK_KEEP_M`); one that finds only a body too far to teach it
  missed it too, and keeps the same."""
  mi, tr = _taught()
  post = np.column_stack([RNG.uniform(1.97, 2.03, 300), RNG.uniform(-0.03, 0.03, 300), RNG.uniform(0.0, 1.2, 300)])
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), post, _standing(2.65, 0.0)])), 3.6)
  assert mi.peer_far == 1 and tr.t == 3.4, "the premise: refused"
  near = (np.hypot(out.points[:, 0] - 2.0, out.points[:, 1]) <= pp.TRACK_KEEP_M) & (out.points[:, 2] >= pp.FOOT_Z)
  assert not near.any(), "what stands at its place is off the map"
  assert sorted(round(u[0], 1) for u in mi.unnamed_seen[1]) == [2.0, 2.6], "a hand keeps off both"


def test_a_far_body_holding_the_place_a_track_was_taught_at_while_its_word_walked_drops_the_offset():
  """B50's near-spot mall flight: robot 2's first teach was a still thing
  beside robot 1's still word, 1.49 m off robot 1, which stayed out of its
  view to the end; once the word walked 0.69 m, that thing, refused 799
  frames, still held the place taught. A robot's place walks with its word
  (`candidate`'s still-thing test): held three frames running, the lesson
  was a thing, and the offset goes -- placed at its word alone until a first
  sighting holds."""
  mi, tr = _taught()
  for t, wx in ((3.6, 1.9), (3.8, 1.7), (4.0, 1.5), (4.2, 1.4)):    # ...its word walks 0.7 m toward this robot
    _says(mi, (wx, 0.2))
    HumanoidMission._found_peers(mi, _depth(_near_floor()), t)
  assert tr.place((1.4, 0.2)) == pytest.approx((1.3, 0.0), abs=0.12), "the premise: carried"
  for t in (4.4, 4.6):
    out = HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.0, 0.0)])), t)
    assert set(out.peer_roots) == {""} and tr.t == 3.4 and tr.at is not None, "refused, kept, until three"
  HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.0, 0.0)])), 4.8)
  assert tr.at is None and tr.place((1.4, 0.2)) == (1.4, 0.2) and mi.peer_far == 3 and mi.peer_still == 1


def test_a_body_holds_the_place_taught_only_within_a_hold_and_three_frames_running_kept_across_a_restart():
  """`PeerTrack.held_still`: within `REANCHOR_HOLD_M` of the place taught
  however far the word walked (a body 0.4 m off it, the word walked 1 m, is
  not holding it); three frames running, each within `REANCHOR_GAP_S` of the
  last, a frame elsewhere or a gap beginning the run again; one instant
  counted once; the run kept across a restart."""
  def taught():
    tr = pp.PeerTrack()
    tr.saw(3.0, (2.0, 0.0), (2.1, 0.2), 0.0)
    return tr
  walked = (2.1, 1.2)
  tr = taught()
  assert not any(tr.held_still(3.2 + 0.2 * i, (2.0, 0.4), walked) for i in range(5)), "0.4 m off: not held"
  assert [tr.held_still(t, (2.0, 0.05), walked) for t in (3.2, 3.4, 3.6)] == [False, False, True]
  tr = taught()
  assert not tr.held_still(3.2, (2.0, 0.05), (2.1, 0.25)), "a word walked 0.05 m: no walk"
  assert [tr.held_still(t, at, walked) for t, at in ((3.2, (2.0, 0.05)), (3.4, (2.0, 0.4)), (3.6, (2.0, 0.05)),
                                                    (3.8, (2.0, 0.05)), (4.0, (2.0, 0.05)))] == [False] * 4 + [True]
  tr = taught()
  assert [tr.held_still(t, (2.0, 0.05), walked) for t in (3.2, 3.4, 4.6, 4.8, 5.0)] == [False] * 4 + [True]
  tr = taught()
  assert [tr.held_still(t, (2.0, 0.05), walked) for t in (3.2, 3.2, 3.4)] == [False] * 3, "one instant once"
  back = pp.PeerTrack.back(tr.kept())
  assert back == tr and back.held_still(3.6, (2.0, 0.05), walked), "kept across a restart"
  assert pp.PeerTrack.back(tr.kept()[:-1]).still is None, "an older save begins again"


def test_while_its_own_belief_is_placed_after_a_fall_a_far_body_teaches_at_once():
  """B50's fallen_hall: robot 2 up from its fall believed its heading 88 deg
  off, its placing window open; robot 1 walked past it, and an offset carries
  no turn, so each frame moved it 0.08-0.18 m and a frame missed moved it
  0.52 m -- toward the truth. Until this robot's own belief is placed
  (`placing`), a far body teaches as before."""
  mi, tr = _taught()
  mi.placing = object()
  HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.65, 0.0)])), 3.6)
  assert tr.t == 3.6 and math.dist(tr.at, (2.6, 0.0)) < 0.1 and mi.peer_far == 0


W = 20


def _framed(*parts):
  """A frame whose points are its picture's valid pixels in reading order, as
  the camera's are: each part (points, column) on one row a point."""
  pts = np.vstack([p for p, _ in parts])
  z = np.full((len(pts), W), np.nan)
  z[np.arange(len(pts)), np.concatenate([np.full(len(p), c) for p, c in parts])] = 1.0
  return DepthFrame(z=z, points=pts, self_fraction=0.0)


def test_a_frames_points_are_its_pictures_valid_pixels_in_reading_order():
  """`peers.columns` reads each point's column off the picture (the camera
  builds `points` from `z`'s valid pixels, row by row); a frame built
  otherwise has none, and nothing is cut."""
  z = np.array([[np.nan, 1.0, 2.0], [3.0, np.nan, np.nan]])
  assert pp.columns(z, 3).tolist() == [1, 2, 0]
  assert pp.columns(z, 4) is None and pp.columns(np.zeros((1, 1)), 5) is None
  cols = np.array([0, 1, 2, 10, 17, 18, 19])
  assert [pp.cut(cols, W, np.array([i])) for i in range(7)] == [True, True, False, False, False, True, True]
  assert not pp.cut(None, W, np.array([0]))
  from test_sensors import _body
  b = _body(sensors="cameras")
  cam = b.mission.depth
  joints = b.mission.waist_read()
  frame = cam.frame(b.mission.data, joints)
  cols = pp.columns(frame.z, len(frame.points))
  assert cols is not None and frame.z.shape == (cam.height, cam.width)
  p, eye = frame.points, cam.mount.pose(joints)[0]
  bearing = np.degrees(np.arctan2(p[:, 1] - eye[1], p[:, 0] - eye[0]))
  left, right = bearing[cols < pp.EDGE_COLS], bearing[cols >= cam.width - pp.EDGE_COLS]
  assert len(left) and len(right) and left.min() - right.max() > 70, "the picture's two side edges, 87 deg apart"


def test_a_body_cut_by_the_pictures_side_edge_teaches_no_taught_track_and_keeps_it_fresh():
  """B50's near-spot flights: robot 2 beside the seat stood past the D435's
  side edge, only its inner side in the picture, and its middle lay 0.12-0.20
  m toward the picture's middle -- the seat -- across the line to it. A body
  cut by the edge (`EDGE_COLS`) is still the robot's (out of the map, into
  the drive) and keeps its track fresh, but teaches it no offset; the same
  body wholly in the picture does."""
  mi, tr = _taught()
  out = HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, 0.3), 0)), 3.6)
  assert math.dist(tr.at, (2.0, 0.0)) < 0.12 and tr.t == 3.6 and tr.fresh(3.6), "fresh, its offset kept"
  assert set(out.peer_roots) == {"r2_pluggybot"} and mi.peer_cut == 1 and mi.unnamed_seen[1] == []
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, 0.3), W - 1)), 3.8)
  assert math.dist(tr.at, (2.0, 0.0)) < 0.12 and tr.t == 3.8 and mi.peer_cut == 2, "the other edge"
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, 0.0), 9)), 4.0)
  assert tr.t == 4.0 and math.dist(tr.at, (2.0, 0.0)) < 0.12 and mi.peer_cut == 2, "wholly in view: taught"


def test_a_body_cut_by_the_pictures_side_edge_teaches_no_first_sighting_nor_a_loose_track():
  """A first offset learnt from three cut pictures carries the same lean, and
  so would a loose track's lesson: a cut body teaches neither -- its points
  leave the map unnamed, a hand keeps off where it was seen -- and three
  pictures wholly in view teach as before; one alone near the word of a robot
  unaccounted re-anchors nothing."""
  mi = _mission((2.1, 0.2))
  for t in (3.0, 3.2, 3.4):
    out = HumanoidMission._found_peers(mi, _framed((_floor(), 10), (_standing(2.0, 0.0), 1)), t)
    assert set(out.peer_roots) == {""} and len(mi.unnamed_seen[1]) == 1
  tr = mi.peer_tracks["r2_pluggybot"]
  assert tr.at is None and tr.cand is None and mi.peer_cut == 3
  for t in (3.6, 3.8, 4.0):
    HumanoidMission._found_peers(mi, _framed((_floor(), 10), (_standing(2.0, 0.0), 8)), t)
  assert math.dist(tr.at, (2.0, 0.0)) < 0.12, "three pictures wholly in view"
  mi.falls = 1                         # ...loose
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, -0.9), 0)), 4.2)
  assert tr.t == 4.0 and tr.loose and [math.dist(u, (2.0, -0.9)) < 0.1 for u in mi.unnamed_seen[1]] == [True]
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, -0.9), 10)), 4.4)
  assert tr.t == 4.4 and not tr.loose, "wholly in view: one picture, as a loose track is taught"
  mi = _mission((2.0, 0.0), down=True)
  mi.grid.grid[:] = -2.0
  body = _lying(2.0, 2.3)
  for t in (3.0, 3.2, 3.4):
    out = HumanoidMission._found_peers(mi, _framed((_floor(), 10), (body, W - 2)), t)
    assert set(out.peer_roots) == {""} and len(out.peers) >= 0.9 * len(body)
  tr = mi.peer_tracks["r2_pluggybot"]
  assert tr.at is None and tr.cand is None and mi.peer_cut == 3, "unaccounted: no re-anchor"


def test_while_its_own_belief_is_placed_after_a_fall_a_cut_body_teaches_too():
  """The cut rule's review: in B50's flights every teach made while robot 2's
  own belief was placed after its fall came in fallen_hall, and 178 of the
  295 were of a body cut by the picture's side edge; they put the place nearer
  its robot in 117 (median 0.108 m before, 0.067 after), where an offset kept
  under a belief still being placed is the worse error. In the placing window
  the cut rule stands aside, as the far rule does: a cut body teaches a
  taught track and a loose one."""
  mi, tr = _taught()
  mi.placing = object()
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.3, 0.0), 0)), 3.6)
  assert tr.t == 3.6 and math.dist(tr.at, (2.3, 0.0)) < 0.12 and mi.peer_cut == 0, "taught, cut, in the window"
  mi.falls = 1                         # ...loose
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, -0.9), W - 1)), 3.8)
  assert tr.t == 3.8 and not tr.loose and math.dist(tr.at, (2.0, -0.9)) < 0.12, "loose, cut, in the window"


def test_a_frames_found_robots_are_kept_across_a_restart():
  """Saved without them, a restored frame's peers had no owner: the near
  field indexed them by an empty mask (IndexError), and nobody was seen."""
  import io
  from test_sensors import _body
  b, back = _body(sensors="cameras"), _body(sensors="cameras")
  peers = np.array([[1.0, 0.0, 0.5], [1.0, 0.1, 0.6]])
  b.mission._frame = DepthFrame(z=np.zeros((1, 1)), points=np.zeros((0, 3)), self_fraction=0.0, peers=peers,
                                peer_geoms=np.zeros(0, np.int32), peer_roots=np.array(["r2_pluggybot"] * 2, object))
  b.mission._frame_t = float(b.data.time)
  state, arrays = b.mission.kept_state()
  buf = io.BytesIO()
  np.savez(buf, **arrays)
  buf.seek(0)
  with np.load(buf, allow_pickle=False) as z:
    assert back.mission.restore_kept(state, {k: z[k] for k in z.files})
  assert list(back.mission._frame.peer_roots) == ["r2_pluggybot"] * 2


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


# ---- 6. the ground a found robot stands on ------------------------------------------


def _laid(mi, *cells, v=3.0):
  """Cells of this robot's map at these points set to `v`: walls as a glimpse lays them."""
  for x, y in cells:
    ix, iy = mi.grid.world_to_cell(x, y)
    mi.grid.grid[iy, ix] = v


def _at(mi, x, y, layer=None):
  ix, iy = mi.grid.world_to_cell(x, y)
  return float((mi.grid.grid if layer is None else layer)[iy, ix])


def test_a_found_robots_own_ground_is_forgotten_in_the_map_and_the_layer_never_past_its_radius():
  """B51's walk-through (door_hall far, draw 2): robot 2 glimpsed in a door
  from the camera's far edge was laid as wall; found later on a taught track,
  its points left the map, but its body hid the floor under and behind it, so
  no ray cleared what it had laid, and robot 1's plan went round by another
  door, 3-9 s longer. A body found on a taught track forgets the walls and the
  planner's layer within `FOUND_CLEAR_M` of where it stands, back to unknown:
  never a cell farther, never floor measured free."""
  mi, tr = _taught()
  _laid(mi, (2.0, 0.0), (2.15, 0.1))
  _laid(mi, (2.0, 0.45))
  _laid(mi, (2.0, -0.2), v=-2.0)
  ix, iy = mi.grid.world_to_cell(1.9, -0.1)
  mi.low[iy, ix] = LOW_OCC + 1.0
  HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), _standing(2.0, 0.0)])), 3.6)
  assert tr.t == 3.6, "the premise: found on its taught track"
  assert _at(mi, 2.0, 0.0) == 0.0 and _at(mi, 2.15, 0.1) == 0.0, "its ground: unknown"
  assert _at(mi, 1.9, -0.1, mi.low) == 0.0, "the planner's layer too"
  assert _at(mi, 2.0, 0.45) == 3.0, "past the radius: kept"
  assert _at(mi, 2.0, -0.2) == -2.0, "floor measured free: kept"
  assert mi.peer_forgot == 2
  assert pp.FOUND_CLEAR_M < 0.5, "a door's jambs stand 0.50 m from its middle"


def test_its_ground_is_forgotten_before_the_frame_is_folded_so_what_the_frame_sees_there_is_laid_again(monkeypatch):
  """Clear, then fold: a wall beside the robot that this frame sees is laid
  again by the same frame, never lost while in view; only what the body
  hides stays forgotten. (`find` stubbed: a body found at (2, 0) and a wall
  face 0.25-0.40 m beside it, apart from it.)"""
  from pluggybot.humanoid import mission as hm
  body = _standing(2.0, 0.0, r=0.15)
  wall = np.column_stack([np.full(300, 2.0), RNG.uniform(0.25, 0.4, 300), RNG.uniform(0.1, 1.2, 300)])
  floor = np.column_stack([RNG.uniform(0.3, 1.7, 400), RNG.uniform(-0.5, 0.5, 400), np.full(400, 0.0)])
  pts = np.vstack([floor, wall, body])
  mine = np.zeros(len(pts), bool)
  mine[-len(body):] = True

  def find(points, *a, **kw):
    return np.array([2.0, 0.0]), np.isin(points, pts[mine]).all(axis=1)
  monkeypatch.setattr(hm, "find", find)
  mi = _mission((2.0, 0.0))
  mi.eye_xy, mi._walk_pose, mi.wall_walk = (lambda: (0.0, 0.0)), None, np.zeros_like(mi.grid.grid)
  for t in (3.0, 3.2, 3.4):
    out = HumanoidMission._found_peers(mi, _depth(pts), t)
  assert mi.peer_tracks["r2_pluggybot"].at is not None, "the premise: taught"
  _laid(mi, (2.0, 0.3))
  out = HumanoidMission._found_peers(mi, _depth(pts), 3.6)
  assert _at(mi, 2.0, 0.3) == 0.0, "forgotten as the frame is taken"
  HumanoidMission._fold_map(mi, out.points)
  assert _at(mi, 2.0, 0.3) > 0.5, "laid again by the frame that sees it"


@pytest.mark.parametrize("veto", ["a look's frame", "not mapping", "placing", "getting up", "tilted", "plugged in"])
def test_no_ground_is_forgotten_by_a_look_nor_off_the_map_nor_round_a_robot_plugged_in(veto):
  """What is forgotten is what the fold would take (`_fold_map`: a level
  frame on its feet, mapping, no placing window open); a look's own frame
  forgets nothing, as it teaches nothing; and a robot plugged in stands
  pressed to its station, whose box the radius would reach."""
  mi, tr = _taught()
  _laid(mi, (2.0, 0.0))
  if veto == "not mapping":
    mi.maps = lambda: False
  elif veto == "placing":
    mi.placing = NS()
  elif veto == "getting up":
    mi.legs = "getup"
  elif veto == "tilted":
    mi.level = lambda: False
  elif veto == "plugged in":
    kc = KeepClear(9.0, 9.0, root="r2_pluggybot", word=(2.1, 0.2), plugged=(2.4, 0.0))
    mi._bodies = lambda: [kc]
  out = HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), _standing(2.0, 0.0)])), 3.6,
                                     quiet=veto == "a look's frame")
  assert set(out.peer_roots) == {"r2_pluggybot"}, "the premise: found on its track"
  assert _at(mi, 2.0, 0.0) == 3.0 and mi.peer_forgot == 0


def test_a_first_sighting_a_far_body_and_one_cut_by_the_pictures_edge_forget_nothing():
  """Only a body its track places: a first sighting may be furniture until it
  holds (one frame's edge of a table taught 1.7 m), a body a body's width off
  a taught track's place was refused, and one cut by the picture's side edge
  has its middle on the side in view (at a station, the seat)."""
  mi = _mission((2.1, 0.2))
  _laid(mi, (2.0, 0.0))
  HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), _standing(2.0, 0.0)])), 3.0)
  assert mi.peer_tracks["r2_pluggybot"].at is None and _at(mi, 2.0, 0.0) == 3.0, "a first sighting"
  mi, tr = _taught()
  _laid(mi, (2.6, 0.0))
  HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.65, 0.0)])), 3.6)
  assert mi.peer_far == 1 and _at(mi, 2.6, 0.0) == 3.0, "a far body"
  mi, tr = _taught()
  _laid(mi, (2.0, 0.3))
  HumanoidMission._found_peers(mi, _framed((_near_floor(), 10), (_standing(2.0, 0.3), 0)), 3.6)
  assert mi.peer_cut == 1 and _at(mi, 2.0, 0.3) == 3.0, "cut by the edge"
  assert mi.peer_forgot == 0


def test_a_first_sighting_far_off_allows_the_cameras_range_noise_in_its_width():
  """B51's walk-through (door_hall far, draw 0): robot 2 2.85 m off read
  0.452-0.469 m wide frame after frame, the D435's range noise (sigma 29 mm
  there) over a first sighting's 0.45 m cap, so no first sighting held, and
  the walls it laid stayed. A first sighting's cap is widened by twice the
  part's own noise at the body's distance (`depth.NOISE_K`): the same width
  near is judged against about 0.45, and furniture wider still is no body."""
  wide = _standing(2.85, 0.0, r=0.235)
  assert pp.find(wide, (2.85, 0.0), 1.5) is None, "the premise: over 0.45 m"
  assert pp.find(wide, (2.85, 0.0), 1.5, noise_k=NOISE_K) is not None
  assert pp.find(_standing(1.0, 0.0, r=0.235), (1.0, 0.0), 1.5, noise_k=NOISE_K) is None, "near"
  assert pp.find(_standing(2.85, 0.0, r=0.29), (2.85, 0.0), 1.5, noise_k=NOISE_K) is None, "wider still"
  mi = _mission((2.9, 0.1))
  for t in (3.0, 3.2, 3.4):
    HumanoidMission._found_peers(mi, _depth(np.vstack([_floor(), _standing(2.85, 0.0, r=0.235)])), t)
  assert mi.peer_tracks["r2_pluggybot"].at is not None, "three frames running: a first sighting holds"


def test_a_taught_track_gone_stale_keeps_the_first_sightings_cap_unwidened():
  """Main's ruling: the first sighting only. A taught track seen within
  `TRACK_KEEP_S` may span `SPAN_CONTINUE_M` (0.55), wider than any noise
  allowance; one gone stale keeps 0.45, as before."""
  mi, tr = _taught()
  for i, t in enumerate((3.6, 3.8, 4.0, 4.2), 1):
    _says(mi, (2.1 + 0.2125 * i, 0.2))
    HumanoidMission._found_peers(mi, _depth(_near_floor()), t)
  assert tr.at is not None and math.dist(tr.place((2.95, 0.2)), (2.85, 0.0)) < 0.05, "the premise: carried"
  HumanoidMission._found_peers(mi, _depth(np.vstack([_near_floor(), _standing(2.85, 0.0, r=0.235)])), 6.0)
  assert tr.t == 3.4, "stale: 0.45 m, unwidened"
