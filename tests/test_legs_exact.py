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


# the left sole of `LEFT` flat, but the corner behind the first read half a
# millimetre lower by the model of itself: its lowest is not its loaded one
FLAT = LEFT * [1, 1, 0] + [[0, 0, 0.0], [0, 0, 0.0], [0, 0, -0.0005], [0, 0, 0.0]]


def _turning(odo, psi):
  """`odo._soles` answering a still pelvis over the left sole as it turns on
  the floor by `psi[0]` about its first corner, the right sole up 5 cm."""
  def soles(q, g):
    c, s = math.cos(psi[0]), math.sin(psi[0])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    left = FLAT[0] + (FLAT - FLAT[0]) @ rot.T
    odo.corners = np.array([left - [0, 0, HIGH], RIGHT + [0, 0, 0.05 - HIGH]])
    odo.flat = np.array([True, True])
    odo.low = odo.corners[:, :, 2].min(axis=1)
    return odo.corners.mean(axis=1)
  odo._soles = soles


def _turned(odo, psi, ticks):
  for i in ticks:
    psi[0] = math.radians(5) * i / 50
    odo.step(None, None)


def test_a_sole_turning_about_its_loaded_corner_is_no_move_under_cameras():
  """The planted sole turns 5 deg on the floor about the corner that bears
  it, and the pelvis stands still. Held at its lowest corner -- the model of
  itself reads the one behind half a millimetre lower -- the turn reads as a
  move of 2 cm; held at the corner its centre of pressure is nearest
  (`_centre`, answered straight here), none."""
  for loaded, want in ((None, 0.22 * math.radians(5)), (0, 0.0)):
    psi = [0.0]
    odo = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
    _turning(odo, psi)
    odo._centre = lambda tau: loaded
    _turned(odo, psi, range(51))
    assert math.hypot(odo.x, odo.y) == pytest.approx(want, abs=2e-4), loaded


def test_the_corner_its_centre_of_pressure_was_nearest_rides_a_restart():
  """A restart is a continuation: the sole turning about its loaded corner,
  broken by a save and its restore, reads as the unbroken one -- the corner
  is kept with the place it was held at."""
  psi = [0.0]
  whole = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
  _turning(whole, psi)
  whole._centre = lambda tau: 0
  _turned(whole, psi, range(51))
  psi = [0.0]
  half = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
  _turning(half, psi)
  half._centre = lambda tau: 0
  _turned(half, psi, range(26))
  back = od.StanceOdometry(NS(soles=(0, 1)), NS(yaw=lambda: 0.0), exact=True)
  back.restore_kept(half.kept_state())
  _turning(back, psi)
  back._centre = lambda tau: 0
  _turned(back, psi, range(26, 51))
  assert (back.x, back.y) == pytest.approx((whole.x, whole.y), abs=1e-9)


def test_the_ankles_torques_name_the_corner_the_sole_bears_its_load_on():
  """Where the ankle's two drivers' torques place the floor's push
  (`_centre`, through the model of itself standing): torques balancing a load
  pushing up just inside any of a sole's four corners name that corner, on
  either sole -- the whole weight with the other sole up, and with both down
  half of it or a tenth (a load it cannot know there: taken as half, a sole
  bearing a tenth was read at its ankle); with the torques off, none."""
  from pluggybot.humanoid import model as hm
  from pluggybot.humanoid.arms import SelfModel
  sm = SelfModel()
  odo = od.StanceOdometry(sm, NS(yaw=lambda: 0.0), exact=True)
  stand = hm.stand_qpos()
  odo.step(np.array([stand.get(n, 0.0) for n in hm.JOINT_NAMES]), np.array([0.0, 0.0, -1.0]))
  weight = sm.m.body_subtreemass[sm.root] * -sm.m.opt.gravity[2]
  d = sm.d
  for apart, share in ((0.01, 1.0), (0.0, 0.5), (0.0, 0.1)):
    odo.apart = apart
    for f, side in enumerate(hm.SIDES):
      odo.foot = f
      g = sm.soles[f]
      pts = d.geom_xpos[g] + (od.CORNERS * sm.m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
      for k in range(4):
        p = pts[k] + 0.2 * (pts.mean(axis=0) - pts[k])
        tau = np.zeros(len(hm.JOINT_NAMES))
        for j in od.ANKLES:
          jid = sm.m.joint(f"{side}_{j}").id
          tau[hm.JOINT_NAMES.index(f"{side}_{j}")] = -d.xaxis[jid] @ np.cross(p - d.xanchor[jid], [0, 0, share * weight])
        assert odo._centre(tau) == k, (apart, share, side, k)
  assert odo._centre(None) is None


def test_the_mission_hands_its_odometry_the_torques_the_drivers_reply():
  """The one line of wiring: each odometry tick is handed the torques the
  drivers report beside their places (`_centre` reads the ankles'), and the
  turn a caught hand ended is told how both soles read at that tick. Hanging
  by an arm (`_hangs`, C148) the place is put back where the tick found it."""
  from pluggybot.humanoid.mission import HumanoidMission
  seen, told, back = [], [], []
  me = NS(_steps=0, _odo_every=1, legs="walk", data=None, head=None, sight=None, eye=None, face_hold=None,
          stand=NS(joints=NS(read=lambda data: ("q", "v", "tau")), trunk=NS(gravity=lambda: "g")),
          odo=NS(x=1.0, y=2.0, yaw=0.5, step=lambda *a: seen.append(a), correct=lambda *a: back.append(a)),
          _read_planted=lambda: "planted", _leave_ended_turn=told.append, _on_step=lambda: None,
          _hangs=lambda: False, _no_jump=lambda *a: None, hung_by=np.zeros(2), hung_s=0.0,
          model=NS(opt=NS(timestep=0.002)))
  HumanoidMission._after_physics(me)
  assert seen == [("q", "g", "tau")] and told == ["planted"] and not back
  me._hangs = lambda: True
  HumanoidMission._after_physics(me)
  assert back == [(1.0, 2.0, 0.5)]
