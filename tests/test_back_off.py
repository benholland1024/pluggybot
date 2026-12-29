"""A back-off whose body does not move changes its order (#837; SimNotes, "A
back-off that stands still"): the walking policy can settle into standing
under the front stop's order straight back at 0.3 m/s, given it every step."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pluggybot.humanoid.mission import BackOff, HumanoidMission

DT = 0.002


class Backing:
  """The front stop's back-off alone: its clock, its legs' count, and each
  step's order."""
  BACKOFF_V = HumanoidMission.BACKOFF_V
  _backoff_routine = HumanoidMission._backoff_routine

  def __init__(self):
    self.data, self.model = NS(time=10.0), NS(opt=NS(timestep=DT))
    self.odo = NS(x=1.0, y=2.0, corrected=np.zeros(3))
    self.backing = BackOff()
    self.orders = []

  def _twist_routine(self, vx, vy, w):
    assert vy == 0.0 and w == 0.0, "straight back"
    self.orders.append(-vx)
    yield

  def back(self, seconds, v=0.0):
    """`seconds` of it, the legs counting `v` m/s back; its orders."""
    n = len(self.orders)
    for _ in range(round(seconds / DT)):
      list(self._backoff_routine())
      self.odo.x -= v * DT
      self.data.time += DT
    return self.orders[n:]


def test_a_back_off_whose_legs_count_no_move_is_ordered_faster_for_its_time():
  m = Backing()
  assert set(m.back(2.0)) == {0.3}
  assert set(m.back(0.8)) == {0.5}, "1.5 s with no way made: freed by a faster order"
  assert set(m.back(1.5)) == {0.3}, "...for `BACKOFF_TIME`, then counted afresh"
  assert set(m.back(0.1)) == {0.5}


def test_a_body_still_going_forward_as_the_order_comes_is_not_standing():
  """It goes on 4 cm and comes back: 1.8 cm net in the first 1.5 s, and by
  then well on its way (flown so: in 7 of 60 chains the first 1.5 s read so)."""
  m = Backing()
  orders = m.back(0.3, v=-0.13) + m.back(1.2, v=0.05) + m.back(1.5, v=0.3)
  assert set(orders) == {0.3}


def test_a_back_off_is_ordered_faster_twice_at_most():
  """...or a body held by what stands behind it is pushed at it harder for as
  long as the stop holds. The next back-off has its own two."""
  m = Backing()
  m.back(0.5 + 2 * (1.5 + 0.8))
  assert m.orders.count(0.5) * DT == pytest.approx(1.6, abs=0.02)
  kept = json.loads(json.dumps(m.backing.kept_state()))
  assert set(m.back(10.0)) == {0.3}, "spent: today's order for the rest of it"
  m.backing.restore_kept(kept)
  m.backing.last_t = m.data.time - DT
  assert set(m.back(3.0)) == {0.3}, "...across a restart too"
  m.data.time += 0.2                    # another order between: a new back-off
  assert 0.5 in m.back(2.1)


def test_a_back_off_that_moves_keeps_its_order():
  m = Backing()
  assert set(m.back(5.0, v=0.3)) == {0.3}
  # ...and the count is its LAST 1.5 s: one that stops moving is freed
  assert set(m.back(1.3)) == {0.3} and 0.5 in m.back(0.4)


def test_a_correction_of_the_belief_is_no_movement():
  m = Backing()
  m.back(1.2)
  m.odo.x, m.odo.corrected = m.odo.x - 0.2, np.array([-0.2, 0.0, 0.0])
  m.back(0.8)
  assert set(m.back(0.8)) == {0.5}, "a tag's fix moved the belief 20 cm, the legs nothing"


@pytest.mark.parametrize("before, after", [(1.9, 0.6), (2.1, 0.6)])
def test_any_other_order_begins_the_count_again(before, after):
  """...one still counting, and one already ordered faster."""
  m = Backing()
  m.back(before)
  m.data.time += 0.2                    # a camera frame of another order
  assert set(m.back(after)) == {0.3}


def test_the_stops_late_re_arm_is_no_other_order():
  """The stop fires again on the LIDAR's next scan, up to 8 steps past its
  0.8 s by the clock's rounding: the walk's order between them frees nothing
  (flown), so the count goes on -- and one ordered faster stays so."""
  m, orders = Backing(), []
  for _ in range(4):
    orders += m.back(0.8)
    m.data.time += 8 * DT
  assert orders[:round(1.9 / DT)] == [0.3] * round(1.9 / DT)
  assert orders.count(0.5) * DT == pytest.approx(0.8, abs=0.02)


def _body():
  import mujoco

  from pluggybot.body import body_for
  from pluggybot.humanoid import model as hm
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return body_for(model, data).mission


def test_a_fall_and_a_warp_begin_it_again_and_a_restart_carries_it():
  def counting(m):
    m.backing.forget()
    for i in range(350):
      m.backing.speed(5.0 + i * DT, DT, (0.0, 0.0), 0.3)
    assert len(m.backing.marks) == 2 and m.backing.last_t is not None
  m, empty = _body(), BackOff().kept_state()
  counting(m)
  kept, arrays = m.kept_state()
  back = _body()
  back.restore_kept(json.loads(json.dumps(kept)), arrays)
  assert back.backing.kept_state() == m.backing.kept_state() != empty
  old = {k: v for k, v in kept.items() if k != "backing"}
  back.restore_kept(old, arrays)
  assert back.backing.kept_state() == empty, "a save from before it: afresh"
  m.fresh_drivers()
  assert m.backing.kept_state() == empty, "a warp"
  counting(m)
  m._fell()
  assert m.backing.kept_state() == empty, "a fall"
  # ...and one ordered faster is carried so
  b = BackOff()
  t = [b.speed(5.0 + i * DT, DT, (0.0, 0.0), 0.3) for i in range(1100)]
  c = BackOff()
  c.restore_kept(json.loads(json.dumps(b.kept_state())))
  assert t[-1] == 0.5 == c.speed(5.0 + 1100 * DT, DT, (0.0, 0.0), 0.3)
