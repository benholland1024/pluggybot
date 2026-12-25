"""The IMU (issue #386): a TDK ICM-42688-P, on both bodies (docs/Parts.md),
read with the noise, the offset left after calibration and the scale error
its datasheet gives -- DS-000347 rev 1.9, Tables 1 and 2. The sim's own
gyro and accelerometer sensors are perfect; this is what the robot is told.

Every number is the datasheet's, or a stated range with its reason:

  noise      white, at the rate noise density (tested in production)
  offset     the zero-rate / zero-g offset LEFT AFTER the boot calibration:
             the datasheet's variation over temperature across
             `TEMP_SWING_C`, a stated swing (the initial +-0.5 deg/s and
             +-20 mg are what a calibration at rest removes); constant
             over a life, drawn uniformly in +-it per axis
  scale      the sensitivity's initial tolerance, +-0.5 % (tested in
             production), drawn uniformly per axis
  range      the widest full scales, +-2000 deg/s and +-16 g: past one
             an axis reads it, after the three above

Not modelled: cross-axis sensitivity (+-1.25 % gyro, +-1 % accel) and
nonlinearity (+-0.1 %), which on a body that stays near level add a
fraction of a percent of rates that average to nothing.

`Attitude` turns the two into roll and pitch (a complementary filter) and a
heading, the way the robot would; the humanoid's odometry reads the heading
through `HeadingHold`: settled at rest, it turns by nothing and the gyro's
offset is learned (issues #425, #593).
"""

from __future__ import annotations

import math
import zlib

import numpy as np

G = 9.80665
#: Rate noise spectral density, rad/s/sqrt(Hz): 0.0028 deg/s/sqrt(Hz).
GYRO_NOISE = math.radians(0.0028)
#: The temperature change between the boot calibration and now, degC: a
#: stated choice -- a board warming up beside a Pi 5 and its motors.
TEMP_SWING_C = 10.0
#: ZRO variation vs temperature, +-0.005 deg/s/degC, over the swing: the
#: gyro's offset after calibration, rad/s (0.05 deg/s).
GYRO_BIAS = math.radians(0.005 * TEMP_SWING_C)
#: Gyro sensitivity scale factor initial tolerance, +-0.5 %.
GYRO_SCALE = 0.005
#: Accelerometer noise density, m/s^2/sqrt(Hz): 65 ug/sqrt(Hz) on x and y,
#: 70 on z.
ACCEL_NOISE = (65e-6 * G, 65e-6 * G, 70e-6 * G)
#: Zero-g level change vs temperature, +-0.15 mg/degC, over the swing: the
#: accelerometer's offset after calibration, m/s^2 (1.5 mg).
ACCEL_BIAS = 0.15e-3 * G * TEMP_SWING_C
#: Accelerometer sensitivity scale factor initial tolerance, +-0.5 %.
ACCEL_SCALE = 0.005
#: The accelerometer's full scale, m/s^2 a side: +-16 g, the widest of its
#: four ranges (ACCEL_FS_SEL 0, Table 2) and the only one its 20-bit FIFO
#: runs, as a narrower one would clip service (walking on after a shove
#: reads up to 11.7 g, a get-up's hand-back 6.9; #696). Past it an axis
#: reads the full scale, where the part's output ends (to within a count:
#: an IMU reading is never quantised here).
ACCEL_RANGE = 16.0 * G
#: The gyro's, rad/s a side: +-2000 deg/s, its widest (GYRO_FS_SEL 0, Table
#: 1), read the same way past it; the served falls turned it 762 deg/s at most.
GYRO_RANGE = math.radians(2000.0)


def seed_for(key: str) -> int:
  """A sensor's seed, off a checksum of its name and robot -- never
  `hash()`, which Python salts per process."""
  return zlib.crc32(key.encode())


def _full_scale(reading: np.ndarray, full: float) -> np.ndarray:
  """A reading as the part's output gives it, each axis at most `full` a
  side: the array itself inside full scale, clipped past it. Its three
  floats are compared first, at a quarter of a clip's cost (0.25 us to
  1.05, measured), as it runs twice a physics step a robot."""
  t = reading.tolist()
  return reading if -full <= min(t) and max(t) <= full else reading.clip(-full, full)


class Imu:
  """One ICM-42688-P. `key` names it (the robot's prefix and the part), so
  two robots never draw one stream. Rates and forces are in the body
  frame; `dt` is the step they were sampled over."""

  def __init__(self, key: str) -> None:
    self.rng = np.random.default_rng(seed_for(f"imu:{key}"))
    u = self.rng.uniform
    self.gyro_bias = u(-GYRO_BIAS, GYRO_BIAS, 3)
    self.gyro_scale = 1.0 + u(-GYRO_SCALE, GYRO_SCALE, 3)
    self.accel_bias = u(-ACCEL_BIAS, ACCEL_BIAS, 3)
    self.accel_scale = 1.0 + u(-ACCEL_SCALE, ACCEL_SCALE, 3)
    self._accel_noise = np.array(ACCEL_NOISE)

  def gyro(self, rate, dt: float) -> np.ndarray:
    """What the gyro reads for a true body rate, rad/s."""
    n = self.rng.standard_normal(3) * (GYRO_NOISE / math.sqrt(dt))
    return _full_scale(np.asarray(rate) * self.gyro_scale + self.gyro_bias + n, GYRO_RANGE)

  def accel(self, force, dt: float) -> np.ndarray:
    """What the accelerometer reads for a true specific force, m/s^2."""
    n = self.rng.standard_normal(3) * (self._accel_noise / math.sqrt(dt))
    return _full_scale(np.asarray(force) * self.accel_scale + self.accel_bias + n,
                       ACCEL_RANGE)

  def kept_state(self) -> dict:
    """The part's draws and where its noise had got to (issue #345: a
    restart saves the noise generators' STATE)."""
    return {"rng": self.rng.bit_generator.state,
            "gyroBias": self.gyro_bias.tolist(),
            "gyroScale": self.gyro_scale.tolist(),
            "accelBias": self.accel_bias.tolist(),
            "accelScale": self.accel_scale.tolist()}

  def restore_kept(self, state: dict) -> None:
    self.rng.bit_generator.state = state["rng"]
    self.gyro_bias = np.array(state["gyroBias"])
    self.gyro_scale = np.array(state["gyroScale"])
    self.accel_bias = np.array(state["accelBias"])
    self.accel_scale = np.array(state["accelScale"])


#: THE HEADING HELD AT A STANDSTILL (issues #425, #593): a body settled at
#: rest (its own word) is still once its heading, less the offset learned so
#: far and smoothed over STILL_TAU_S, turns under STILL_RATE, rad/s -- 4x
#: the part's worst offset (nothing learned yet), 45 sigma of the smoothed
#: noise. MEASURED (`humanoid_drift_spike.py --still`), a humanoid settled
#: on the standing policy or the walker read under 0.09 deg/s (p99 0.06) as
#: it swayed, so what trips it is a push: the part of one missed before it
#: trips is STILL_RATE * STILL_TAU_S, 0.04 deg.
STILL_RATE = math.radians(0.2)
STILL_TAU_S = 0.2
#: ...and while still, the offset is learned over this, s (a running
#: average): 95 % of it in 90 s of rest, then within GYRO_NOISE /
#: sqrt(2 BIAS_TAU_S) = 0.0004 deg/s. Short enough to follow the offset's
#: drift with temperature; the heading at rest does not wait for it.
BIAS_TAU_S = 30.0
#: ...and never learned past this, rad/s a side: twice the part's worst
#: over the stated swing. A turn slower than STILL_RATE while settled (a
#: slide, a slow shove) is missed -- no zero-rate update can see it -- and
#: learned as offset. Unbounded, a 0.12 deg/s slide for 2 min taught 0.17
#: deg/s (#425), and every walk until the next rest turned 7 deg a minute;
#: bounded, 3, an unlearned offset's worst.
BIAS_MAX = 2 * GYRO_BIAS


class HeadingHold:
  """A zero-rate update on a heading (#425's, on two legs: #593): the turn
  to believe for one tick of the IMU's own heading, given the body's word
  that it has settled at rest. Still -- settled, and the heading agreeing
  (`STILL_RATE`) -- it is none, and its rate is the offset, learned;
  otherwise the turn less what was learned. Unheld, a humanoid standing
  where no scan was matched turned by its offset, up to 3 deg a minute,
  past the matcher's 6 deg reach. The heading alone: the tilt the policies
  read is the accelerometer's to hold. Plain floats, as `Attitude`."""

  def __init__(self) -> None:
    #: The offset learned, rad/s.
    self.bias = 0.0
    #: The heading's rate less the offset, smoothed over STILL_TAU_S.
    self.smooth = 0.0
    self.still = False

  def turn(self, dyaw: float, dt: float, settled: bool, learn: bool = True) -> float:
    """The class's turn; not `learn`, it holds but learns nothing: a turn
    too slow for its gate (a charge's creep, #837) is no offset to take off
    every turn after."""
    r = dyaw / dt - self.bias
    self.smooth += (r - self.smooth) * min(1.0, dt / STILL_TAU_S)
    self.still = settled and abs(self.smooth) < STILL_RATE
    if not self.still:
      return dyaw - self.bias * dt
    if learn:
      self.bias = min(max(self.bias + self.smooth * dt / BIAS_TAU_S, -BIAS_MAX), BIAS_MAX)
    return 0.0

  def kept_state(self) -> dict:
    return {"bias": self.bias, "smooth": self.smooth}

  def restore_kept(self, state: dict) -> None:
    self.bias, self.smooth = float(state["bias"]), float(state["smooth"])


#: The complementary filter's time constant, s: how long the accelerometer
#: takes to pull the tilt back to gravity. Long enough that a trot's bob
#: (~3 Hz) and a start's push average out, short enough that the gyro's
#: offset holds the tilt off by only its product with this (0.05 deg).
TAU_S = 1.0


class Attitude:
  """Roll and pitch held by the gyro and pulled toward the accelerometer's
  gravity (a complementary filter, `TAU_S`), heading from the gyro alone:
  the body's orientation as its IMU would say it. Starts from `quat`
  (w, x, y, z; world from body), the orientation the body is known to
  boot in. Plain floats: it runs every physics step, and a numpy 3-vector
  costs a microsecond an operation."""

  def __init__(self, quat) -> None:
    self.q = tuple(float(v) for v in quat)

  def step(self, gyro, accel, dt: float) -> None:
    """Advance by one sample: the measured body rate and specific force."""
    w, x, y, z = self.q
    gx, gy, gz = (float(v) for v in gyro)
    fx, fy, fz = (float(v) for v in accel)
    norm = math.sqrt(fx * fx + fy * fy + fz * fz)
    if norm > 1e-6:
      # At rest the accelerometer reads +g along the world's up, in the
      # body frame; the estimate's own up is R^T e_z. Turning the body
      # about (measured x estimated) at 1/TAU_S walks the estimate's up to
      # the measured one -- about a level axis, so the heading is left be.
      ux, uy, uz = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
      mx, my, mz = fx / norm, fy / norm, fz / norm
      k = 1.0 / TAU_S
      gx += k * (my * uz - mz * uy)
      gy += k * (mz * ux - mx * uz)
      gz += k * (mx * uy - my * ux)
    ax, ay, az = gx * dt, gy * dt, gz * dt
    angle = math.sqrt(ax * ax + ay * ay + az * az)
    if angle > 0.0:
      s = math.sin(angle / 2) / angle
      c = math.cos(angle / 2)
      bx, by, bz = ax * s, ay * s, az * s
      # q (x) dq: a turn in the BODY frame.
      w, x, y, z = (w * c - x * bx - y * by - z * bz,
                    w * bx + x * c + y * bz - z * by,
                    w * by - x * bz + y * c + z * bx,
                    w * bz + x * by - y * bx + z * c)
      n = math.sqrt(w * w + x * x + y * y + z * z)
      self.q = (w / n, x / n, y / n, z / n)

  def turn(self, dyaw: float) -> None:
    """Turn the estimate about the WORLD's up by `dyaw`: a heading corrected
    from outside, the tilt untouched."""
    c, s = math.cos(dyaw / 2), math.sin(dyaw / 2)
    w, x, y, z = self.q
    self.q = (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w)

  def matrix(self) -> np.ndarray:
    """World from body."""
    w, x, y, z = self.q
    return np.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

  def yaw(self) -> float:
    """The heading: the body's forward axis on the floor."""
    w, x, y, z = self.q
    return math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))

  def level(self) -> np.ndarray:
    """The tilt with the heading taken out: level from body."""
    c, s = math.cos(self.yaw()), math.sin(self.yaw())
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ self.matrix()

  def tilt(self) -> float:
    """The angle between the body's up and the world's, rad."""
    w, x, y, z = self.q
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))
