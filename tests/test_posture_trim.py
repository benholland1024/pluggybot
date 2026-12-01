"""The posture's own loop (`Reach._trim`) on a body tipped back (#784): rocked
onto its heels, the trunk reads a few degrees back and the trim asks ever more
forward pitch -- the standing policy brought the trunk forward and sent the
centre of mass further back, and the robot went over backward. Held, the same
body came off its heels. Each pin is a direct call on a bare reach: its
standing policy faked (asked what it is asked, its shown posture arrived), its
trunk read off a gravity a test sets (SimNotes, "The posture's trim on a body
tipped back")."""
import math
from types import SimpleNamespace as NS

import numpy as np

from pluggybot.humanoid import reach as rc
from test_hands import _bare_reach, _leaning  # noqa: I001 -- tests/ is on sys.path

TICK = 0.01
BACK = math.radians(3.0)


def _trimming(posture=(0.0, 0.0, 0.0), trim=(0.0, 0.0), height_off=0.0, standing=True):
  """A bare reach whose posture's loop runs: the plan `posture`, the trim
  `trim`, the standing policy asked what the loop asks (its goal held in what
  it trained on, as `StandDriver.ask` holds it) and shown it at once
  (`settled`); the pelvis read `height_off` m off the plan's height, the
  trunk's pitch off its IMU's gravity (`_leaning`). Returns it and its asks."""
  r = _bare_reach()
  r.posture = np.array(posture, dtype=float)
  r.trim = np.array(trim, dtype=float)
  r.standing = standing
  r._trim_back = 0.0
  asked = []

  def ask(height, pitch):
    r.stand.goal = np.array([min(max(height, rc.HEIGHT_RANGE[0]), rc.HEIGHT_RANGE[1]),
                             min(max(pitch, rc.PITCH_RANGE[0]), rc.PITCH_RANGE[1])])
    asked.append(r.stand.goal.copy())
  r.stand = NS(trunk=NS(gravity=None), settled=True, posture=np.zeros(2), ask=ask)
  ask(*(r.posture[:2] + r.trim))
  asked.clear()
  _leaning(r, 0.0, float(r.posture[1]))

  def now():
    g = r.stand.trunk.gravity()
    return np.array([r.posture[0] + height_off, math.asin(max(-1.0, min(1.0, float(g[0])))),
                     *r.posture[2:]])
  r.posture_now = now
  return r, asked


def _today(r, trim, dt=TICK):
  """What the loop took up before #784, the same arithmetic: the miss a
  second, at most `TRIM_MAX`, a component held where its ask would leave the
  range the policy trained on."""
  have = r.posture_now()[:2]
  new = np.clip(trim + rc.TRIM_RATE * (r.posture[:2] - have) * dt, -np.array(rc.TRIM_MAX), rc.TRIM_MAX)
  asked = r.posture[:2] + new
  inside = (asked >= [rc.HEIGHT_RANGE[0], rc.PITCH_RANGE[0]]) & (asked <= [rc.HEIGHT_RANGE[1], rc.PITCH_RANGE[1]])
  return np.where(inside, new, trim)


def _ticks(r, n, today=None):
  """`n` of the loop's ticks; with `today`, each checked against what the
  loop took up before #784 from the same state, to the bit."""
  for _ in range(n):
    want = None if today is None else _today(r, r.trim)
    r._trim(TICK)
    if want is not None:
      assert np.array_equal(r.trim, want), (r.trim, want)


def test_a_trunk_tipped_back_takes_up_no_more_forward_pitch():
  """#784's case: at the stand, its trim's pitch at 0.019 rad, the trunk
  read 3 deg back for 2 s -- wound, it climbed to 0.124. Once tipped back
  `TRIM_HOLD_S` running it takes up no more, and the stand is asked it."""
  r, asked = _trimming(trim=(0.0, 0.019))
  _leaning(r, BACK)
  _ticks(r, 200)
  assert r.trim[1] <= 0.019 + rc.TRIM_HOLD_S * BACK + 1e-9, r.trim
  assert asked and asked[-1][1] == r.posture[1] + r.trim[1]


def test_a_backward_ask_still_unwinds_on_a_trunk_tipped_back():
  """A lid's or a drawer's way home stands 2-3 deg back with its trim's
  pitch at -0.02 to -0.08 rad as it comes up: that ask still unwinds, to the
  plan's own and never past it (held where it was, the body would stay asked
  to lean back)."""
  r, _ = _trimming(trim=(0.0, -0.06))
  _leaning(r, BACK)
  seen = [float(r.trim[1])]
  for _ in range(200):
    r._trim(TICK)
    seen.append(float(r.trim[1]))
  assert all(b >= a for a, b in zip(seen, seen[1:]))
  assert r.trim[1] == 0.0, r.trim


def test_a_tip_back_under_its_time_is_taken_up_as_before():
  """A sway, or a dip back under the line before its time is up, is no tip:
  the loop takes it up as before, tick by tick, to the bit."""
  r, _ = _trimming(trim=(0.0, 0.01))
  steps = int(round(rc.TRIM_HOLD_S / TICK)) - 1
  for back in (BACK, math.radians(1.0), BACK, math.radians(1.0), BACK):
    _leaning(r, back)
    _ticks(r, steps, today=True)
  assert r._trim_back < rc.TRIM_HOLD_S


def test_a_bow_short_of_its_posture_is_taken_up_as_before():
  """A forward bow whose trunk stands short of its posture -- still forward
  of upright -- is no tip back: read off upright, the nearer, the loop takes
  its miss up as before (read off the posture alone, a deep bow begun with
  less trim than it needs would be frozen short)."""
  r, _ = _trimming(posture=(-0.22, 0.8, 0.0), trim=(0.0, 0.03))
  _leaning(r, 0.06, 0.8)
  _ticks(r, 200, today=True)
  assert r.trim[1] > 0.1


def test_the_walkers_trim_runs_as_before():
  """While the walker has the legs (`standing` False) the loop trims on off
  its posture as before (#668: our table's reference is measured on it)."""
  r, _ = _trimming(trim=(0.0, 0.01), standing=False)
  _leaning(r, BACK)
  _ticks(r, 200, today=True)
  assert r.trim[1] > 0.1 and r._trim_back == 0.0


def test_a_forward_lean_is_taken_up_as_before():
  """A trunk read forward of its posture -- a drawer's body propped on the
  counter, its trim winding the other way -- is taken up as before: held, a
  prop felled the robot sooner."""
  r, _ = _trimming(trim=(0.0, -0.05))
  _leaning(r, -BACK)
  _ticks(r, 200, today=True)
  assert r.trim[1] < -0.09 and r._trim_back == 0.0


def test_the_height_trim_runs_on_while_the_pitch_is_held():
  """Only the pitch is held: a crouch's pelvis read 1 cm under its plan has
  its height taken up as before while its trunk stands tipped back."""
  r, _ = _trimming(posture=(-0.16, 0.0, 0.0), height_off=-0.01)
  _leaning(r, BACK)
  _ticks(r, 200)
  assert abs(r.trim[0] - 200 * 0.01 * TICK) < 1e-9, r.trim
  assert r.trim[1] <= rc.TRIM_HOLD_S * BACK + 1e-9


def test_a_new_posture_starts_the_tip_backs_time_again():
  """A posture not yet shown to the policy (`settled` false: a ramp, a new
  `hold_posture`) takes up nothing, and the tip back's time starts again
  after it."""
  r, _ = _trimming(trim=(0.0, 0.01))
  _leaning(r, BACK)
  steps = int(round(rc.TRIM_HOLD_S / TICK)) - 1
  _ticks(r, steps, today=True)
  r.stand.settled = False
  before = r.trim.copy()
  r._trim(TICK)
  assert np.array_equal(r.trim, before) and r._trim_back == 0.0
  r.stand.settled = True
  _ticks(r, steps, today=True)
  assert 0.0 < r._trim_back < rc.TRIM_HOLD_S


def test_the_tip_backs_time_rides_a_restart():
  """A restart keeps the tip back's time with the reach (`Reach.KEPT`): a
  body held on its heels across a save is held after it."""
  assert "_trim_back" in rc.Reach.KEPT
