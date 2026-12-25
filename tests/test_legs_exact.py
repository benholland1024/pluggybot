"""The legs' exact arithmetic under `sensors="cameras"` (#837, lane C round 2;
`StanceOdometry.exact`): a sole fed straight in (`_soles` replaced), its
corners fixed on the floor and seen from a pelvis placed and turned by the
test -- no physics."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid import odometry as od

# a sole's four bottom corners on the floor, m: the served body's sole is
# 0.22 x 0.09, its middle 0.042 ahead of the pelvis and 0.10 to the side
LEFT = np.array([[0.152, 0.145, 0.0], [0.152, 0.055, 0.0], [-0.068, 0.145, 0.0], [-0.068, 0.055, 0.003]])
RIGHT = LEFT * [1, -1, 1]
HIGH = 0.73  # the pelvis over the floor, m


def _fed(odo, pose):
  """`odo._soles` answering the soles' corners from the pelvis at `pose()`:
  (x, y, yaw, left on the floor, right on the floor, lift) -- a foot off the
  floor is `lift` up."""
  def soles(q, g):
    x, y, th, left, right, lift = pose()
    c, s = math.cos(-th), math.sin(-th)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    out = []
    for sole, down in ((LEFT, left), (RIGHT, right)):
      world = sole + [0, 0, 0.0 if down else lift]
      out.append((world - [x, y, HIGH]) @ rot.T)
    odo.corners = np.array(out)
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles


def _turned_in_place(exact, turn=math.radians(90), ticks=90):
  th = [0.0]
  odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: th[0]), exact=exact)
  _fed(odo, lambda: (0.0, 0.0, th[0], True, False, 0.05))
  for i in range(ticks + 1):
    th[0] = turn * i / ticks
    odo.step(None, None)
  return odo


def test_a_turn_in_place_over_a_planted_sole_is_no_move_under_cameras():
  """A pelvis turning in place over its planted sole has not moved. The
  step as it stands lays the corner's move through the heading NOW, so it
  reads the corner's offset per radian -- a quarter turn 0.33 m -- and it
  stands so under the LIDAR (the matcher hides it there)."""
  odo = _turned_in_place(exact=True)
  assert (odo.x, odo.y) == pytest.approx((0.0, 0.0), abs=1e-9)
  odo = _turned_in_place(exact=False)
  assert math.hypot(odo.x, odo.y) == pytest.approx(0.33, abs=0.01)


def test_the_tick_the_planted_foot_changes_is_counted_under_cameras():
  """The pelvis walks 1 cm a tick; the right sole lands and the left lifts,
  and the planted foot changes. Counted off the foot it leaves, the walk is
  whole; as the step stands (the LIDAR's) that tick counts nothing -- every
  step a tick short, 3-4 % of the way on the bare floor."""
  for exact, want in ((True, 0.10), (False, 0.09)):
    i = [0]
    odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=exact)
    _fed(odo, lambda: (0.01 * i[0], 0.0, 0.0, i[0] < 6, i[0] >= 6, 0.01 if i[0] >= 6 else 0.05))
    for i[0] in range(11):
      odo.step(None, None)
    assert odo.foot == 1
    assert odo.x == pytest.approx(want, abs=1e-9), exact


def test_a_word_on_the_heading_is_no_move_under_cameras():
  """A correction turns the frame the held corner was laid in, never the
  body: standing still over a planted sole, the tick after a correction of
  6 deg reads no move."""
  odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
  _fed(odo, lambda: (0.0, 0.0, 0.0, True, False, 0.05))
  odo.step(None, None)
  odo.correct(0.0, 0.0, math.radians(6))
  odo.step(None, None)
  assert (odo.x, odo.y) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_the_heading_its_corner_was_laid_through_rides_a_restart():
  """A restart is a continuation: a pelvis turning as it moves over its
  planted sole, broken by a save and its restore, reads as the unbroken
  one, to the tick."""
  i = [0]

  def turn(odo, th, ticks):
    _fed(odo, lambda: (0.002 * i[0], 0.0, th[0], True, False, 0.05))
    for i[0] in ticks:
      th[0] = math.radians(90) * i[0] / 90
      odo.step(None, None)

  th = [0.0]
  whole = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: th[0]), exact=True)
  turn(whole, th, range(91))
  th = [0.0]
  half = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: th[0]), exact=True)
  turn(half, th, range(46))
  back = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: th[0]), exact=True)
  back.restore_kept(half.kept_state())
  turn(back, th, range(46, 91))
  assert (back.x, back.y) == pytest.approx((whole.x, whole.y), abs=1e-9)
