"""Standing on both soles the legs' count holds the middle between them (#837;
`odometry.BOTH_TICKS`, `StanceOdometry.on_both`): the soles fed straight in
(`_soles` replaced), each placed, turned, lifted and tilted on the floor by the
test under a pelvis that it places too -- no physics. The same feet through the
count by a corner, as it was (`held_by_middle` False), are every test's other
arm."""
import json
import math
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest

from pluggybot.body import StubBody, body_for
from pluggybot.humanoid import model as hm
from pluggybot.humanoid import odometry as od

#: A sole's half length and half width, m, and the pelvis over the floor.
HALF, HIGH = (0.11, 0.045), 0.73
#: Both soles turn about their own middles by this much a tick, rad, and slide
#: this much apart, m: the corner held goes 0.119 m times the one and with the
#: other, the middle between the two not at all.
TURN, SLIDE = 1e-3, 1e-5
N = od.BOTH_TICKS


class Feet:
  """Two soles on the floor and the pelvis over them, in the world."""

  def __init__(self):
    self.at = np.array([[0.04, 0.1], [0.04, -0.1]])   # each sole's middle
    self.turned = [0.0, 0.0]
    self.up, self.toe = [0.0, 0.0], [0.0, 0.0]         # its lowest corner's height; its toe's over that
    self.flat = [True, True]
    self.pelvis = [0.0, 0.0, 0.0]

  def corners(self):
    x, y, th = self.pelvis
    c, s = math.cos(th), math.sin(th)
    out = []
    for k in range(2):
      ck, sk = math.cos(self.turned[k]), math.sin(self.turned[k])
      for a, b, _ in od.CORNERS:
        u, v = a * HALF[0], b * HALF[1]
        wx, wy = self.at[k][0] + ck * u - sk * v - x, self.at[k][1] + sk * u + ck * v - y
        out.append((c * wx + s * wy, -s * wx + c * wy, self.up[k] + self.toe[k] * (a + 1) / 2 - HIGH))
    return np.array(out).reshape(2, 4, 3)


def _count(feet, by_middle=True, exact=True):
  odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: feet.pelvis[2]), exact=exact)
  odo.held_by_middle = by_middle

  def soles(q, g):
    odo.corners = feet.corners()
    odo.flat = np.array(feet.flat)
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles
  return odo


def _give(feet):
  """The floor gives way under a body at rest: both soles turn, and apart."""
  feet.turned = [t + TURN for t in feet.turned]
  feet.at += [[SLIDE, 0.0], [-SLIDE, 0.0]]


def _stand(feet, arms, ticks, give=_give):
  """`ticks` ticks of one stand, each arm counting the same feet."""
  for _ in range(ticks):
    give(feet)
    for odo in arms:
      odo.step(None, None)


def _walk(feet, arms, steps=4, half=20, dx=0.004):
  """A walk: the soles by turns lift 5 cm, swing and land, both down 10 ticks."""
  for n in range(steps):
    swing = n % 2
    for i in range(half + 10):
      feet.pelvis[0] += dx
      feet.up[swing] = 0.05 if i < half else 0.0
      if 0 < i < half:
        feet.at[swing][0] += dx * 2 * (half + 10) / (half - 1)
      for odo in arms:
        odo.step(None, None)


def _place(odo):
  return odo.x, odo.y, odo.z


def test_standing_on_both_the_count_holds_the_middle_between_the_soles():
  """The floor gives way, both soles turn and part and the pelvis stays. Half
  a second long the corner counts, its own slide over the floor read as the
  pelvis moving; from there on the middle, and nothing is added. By a corner the
  believed place walks on, and so it does under the LIDAR, whose scans take it
  back."""
  assert od.StanceOdometry.held_by_middle, "the instrument's switch, on as it is flown"
  feet = Feet()
  mine, corner, lidar = _count(feet), _count(feet, by_middle=False), _count(feet, exact=False)
  _stand(feet, (mine, corner, lidar), N)
  assert _place(mine) == _place(corner) and mine.on_both
  then = math.hypot(corner.x, corner.y)
  assert 0.004 < then < 0.007
  held = mine.x, mine.y
  _stand(feet, (mine, corner, lidar), 200)
  assert (mine.x, mine.y) == pytest.approx(held, abs=1e-12)
  assert math.hypot(corner.x, corner.y) > then + 0.02 and math.hypot(lidar.x, lidar.y) > 0.02
  assert not lidar.on_both and not lidar._both_run.window


def test_a_pelvis_that_moves_over_both_soles_is_counted_by_the_middle_too():
  """A bow, a sway, a turn of the waist over planted feet: the pelvis truly
  goes, and the middle says how far, its heading turning meanwhile."""
  feet = Feet()
  odo = _count(feet)
  _stand(feet, (odo,), N, give=lambda f: None)

  def sway(f):
    f.pelvis = [f.pelvis[0] + 5e-4, f.pelvis[1] - 2e-4, f.pelvis[2] + TURN]
  _stand(feet, (odo,), 150, give=sway)
  assert odo.on_both and (odo.x, odo.y) == pytest.approx((0.075, -0.03), abs=1e-9)


def _lifted(f):
  f.up = [0.0, od.DOWN_M + 0.001]


def _tilted(f):
  f.flat = [True, False]


def _on_its_toes(f):
  f.toe = [0.0, od.SPREAD_M + 0.001]


def _bobbing(f):
  f.up = [0.0, 0.0 if f.up[1] else od.STILL_M + 0.0005]


@pytest.mark.parametrize("stance", [_lifted, _tilted, _on_its_toes, _bobbing])
def test_a_stand_on_less_than_both_soles_is_counted_as_it_was(stance):
  """One sole up, not flat, on its toes or not still: the corner's count, to the
  bit, however long it stands."""
  feet = Feet()
  mine, corner = _count(feet), _count(feet, by_middle=False)

  def give(f):
    _give(f)
    stance(f)
  for _ in range(3 * N):
    _stand(feet, (mine, corner), 1, give)
    assert not mine.on_both and _place(mine) == _place(corner)
  assert mine.by_middle_m == 0.0 and mine.x != 0.0


def test_a_walk_is_counted_as_it_was_to_the_bit():
  """...wherever its soles are not both down for half a second: every tick of
  this one, its foot, height and step's count are the corner's. Begun from a
  stand, the rule goes on until a sole lifts, and over soles that lie still that
  adds nothing to what the stand parted them by."""
  feet = Feet()
  mine, corner = _count(feet), _count(feet, by_middle=False)
  _walk(feet, (mine, corner))
  # ...120 ticks of 4 mm, the first read and not counted
  assert _place(mine) == _place(corner) and mine.x == pytest.approx(0.476, abs=1e-9)
  assert mine.kept_state()["count"] == corner.kept_state()["count"] and mine.by_middle_m == 0.0
  _stand(feet, (mine, corner), 2 * N)
  apart = corner.x - mine.x, corner.y - mine.y
  assert math.hypot(*apart) > 0.004
  _walk(feet, (mine, corner))
  assert not mine.on_both and mine.foot == corner.foot and mine.z == corner.z
  assert (corner.x - mine.x, corner.y - mine.y) == pytest.approx(apart, abs=1e-9)


@pytest.mark.parametrize("by", ["height", "load"])
def test_the_tick_the_foot_changes_is_the_corners(by):
  """Standing on both it may change the foot it counts from, by height (one
  sole's middle 3 mm over the other's, both still down) or, in a sideways walk,
  by load (`HEAVIER`): that tick goes off the foot it leaves, or by load off the
  one it takes, as ever, and the next is the middle's again."""
  feet = Feet()
  mine, corner = _count(feet), _count(feet, by_middle=False)
  _stand(feet, (mine, corner), N + 10)
  assert mine.on_both and mine.foot == 0
  if by == "height":
    feet.toe = [2 * od.SWAP_M + 0.001, 0.0]
  else:
    for odo in (mine, corner):
      odo.sideways, odo._by_load = True, lambda tau, odo=odo: (1, odo.foot != 1)
  for swaps in (True, False):
    mine.x, mine.y = corner.x, corner.y
    _stand(feet, (mine, corner), 1)
    assert mine.on_both and mine.foot == corner.foot == 1
    assert ((mine.x, mine.y) == (corner.x, corner.y)) is swaps


def test_a_steps_own_count_goes_on_by_the_corner():
  """A step stops and reports by the place and `HeightCount.ahead`, and a hand's
  feet are read so too (`HumanoidMission.reckoned`): through a stand by the
  middle and the walk after it that sum is the corner's count."""
  feet = Feet()
  mine, corner = _count(feet), _count(feet, by_middle=False)
  for _ in range(2):
    _stand(feet, (mine, corner), 3 * N)
    assert math.hypot(corner.x - mine.x, corner.y - mine.y) > 0.008
    by = [(o.x + o.count.ahead[0], o.y + o.count.ahead[1]) for o in (mine, corner)]
    assert by[0] == pytest.approx(by[1], abs=1e-12) and not corner.count.ahead.any()
    _walk(feet, (mine, corner), steps=2)


@pytest.mark.parametrize("sensors", ["cameras", "lidar"])
@pytest.mark.parametrize("dragged", [0, 1])
def test_a_pull_that_drags_a_sole_ends_where_it_did(monkeypatch, sensors, dragged):
  """"Feet moved" (`HumanoidBody._held_routine`) ends a pull as the stance has
  gone 5 cm, and the stance is the middle of both soles as the belief has it:
  held still, it read no drag at all (#837). By the step's count it reads half of
  what one sole goes from the other, whichever the corner is on, as the LIDAR
  robot's does, whose sums are its stance's still."""
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data, noise="both", sensors=sensors)
  mi, reach, feet = body.mission, body.reach, Feet()
  if sensors == "lidar":
    monkeypatch.setattr(type(body), "reckoned", property(lambda self: pytest.fail("the step's count was read")))
  odo = mi.odo = _count(feet, exact=sensors == "cameras")
  odo.sm.d = NS(qpos=np.array([0.0, 0.0, HIGH, 1.0, 0.0, 0.0, 0.0]))

  def tick(give):
    _stand(feet, (odo,), 1, give)
    odo.sm.d.qpos[:2] = -feet.corners().mean(axis=(0, 1))[:2]   # its pelvis over its soles' middle

  def drag(f):
    f.at[dragged] += (0.0, 0.001)
  for _ in range(3 * N):
    tick(_give)
  odo.correct(odo.x + 0.3, odo.y, odo.yaw)                      # ...its place put right before the pull
  assert odo.on_both is (sensors == "cameras")
  monkeypatch.setitem(reach.phase, "right", "carry")
  monkeypatch.setitem(reach.report, "right", {"why": "?"})
  stopped, held, mm = [], body._held_routine("right", 60.0), 0
  monkeypatch.setattr(reach, "stop", lambda side, why: stopped.append(why))
  next(held)
  with pytest.raises(StopIteration):
    for mm in range(1, 151):
      tick(drag)
      if mm == 50:
        odo.correct(odo.x, odo.y + 0.06, odo.yaw)               # ...and in the middle of it: no step
      next(held)
  assert stopped == ["feet moved"] and mm == pytest.approx(100, abs=1)


@pytest.mark.parametrize("at", [20, N - 1, N, N + 40])
def test_the_half_second_rides_a_restart(at):
  """Saved in the middle of a stand and restored, it holds the middle from the
  same tick on as the robot that was not."""
  feet = Feet()
  whole, half = _count(feet), _count(feet)
  _stand(feet, (whole, half), at)
  state = json.loads(json.dumps(half.kept_state()))
  back = _count(feet)
  back.restore_kept(state)
  for _ in range(2 * N):
    _stand(feet, (whole, back), 1)
    assert _place(back) == _place(whole) and back.on_both == whole.on_both
  assert whole.on_both


def test_a_save_from_before_it_counts_half_a_second_by_the_corner():
  """...and the LIDAR's has nothing of it, in or out."""
  feet = Feet()
  odo, back = _count(feet), _count(feet)
  _stand(feet, (odo,), 2 * N)
  _stand(feet, (back,), 7)
  state = odo.kept_state()
  assert state.pop("onBoth") and len(state.pop("bothRun")) == N
  back.restore_kept(state)
  assert not back.on_both and not back._both_run.window
  _stand(feet, (back,), N - 1)
  assert not back.on_both
  _stand(feet, (back,), 1)
  assert back.on_both
  lidar = _count(feet, exact=False)
  _stand(feet, (lidar,), 2 * N)
  assert not {"onBoth", "bothRun"} & set(lidar.kept_state())


def test_up_from_a_fall_its_stand_begins_again():
  """What its soles read before the get-up had the legs is no part of the stand
  after it: the count takes its foot afresh (`HumanoidMission._stood_up`), and
  the half second with it."""
  feet = Feet()
  odo = _count(feet)
  _stand(feet, (odo,), 2 * N)
  odo.foot = odo.count.foot = None
  _stand(feet, (odo,), N - 1)
  assert not odo.on_both
  _stand(feet, (odo,), 1)
  assert odo.on_both


def test_a_row_says_how_far_the_two_counts_parted_stand_by_stand():
  """Each stand's own way, summed: one that gives the last one's back is not
  nothing. The stand it is in counts as far as it has come, a walk adds nothing,
  and how the pelvis moves over the soles is no part of it."""
  feet = Feet()
  mine, corner = _count(feet), _count(feet, by_middle=False)

  def sways(f):
    _give(f)
    f.pelvis[0] += 5e-4
  _stand(feet, (mine, corner), 3 * N, give=sways)
  first = math.hypot(corner.x - mine.x, corner.y - mine.y)
  assert mine.by_middle_m == pytest.approx(first, abs=1e-12) and first > 0.008
  _walk(feet, (mine, corner), steps=2)
  assert mine.by_middle_m == pytest.approx(first, abs=1e-9) and not mine.on_both

  def back(f):
    f.turned = [t - TURN for t in f.turned]
    f.at -= [[SLIDE, 0.0], [-SLIDE, 0.0]]
  _stand(feet, (mine, corner), 3 * N, give=back)
  assert mine.by_middle_m == pytest.approx(2 * first, rel=0.35)
  assert corner.by_middle_m == 0.0


def test_the_bodys_number_outlives_a_stand_up_and_the_lidars_is_none():
  """`Body.middle_m`, a row's `middleCm`, the stand under way counted in: a
  stand-up builds the count afresh and the flight's number goes on."""
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data, noise="both", sensors="cameras")
  assert body.middle_m == 0.0 and StubBody.middle_m == 0.0
  was = body.mission.odo
  was.parted_m, was._parting[:] = 0.12, (0.03, -0.04)
  assert body.middle_m == pytest.approx(0.17)
  body.start_at(0.0, 0.0, 0.0)
  assert body.mission.odo is not was and body.middle_m == pytest.approx(0.17)
