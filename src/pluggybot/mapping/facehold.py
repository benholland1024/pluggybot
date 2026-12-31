"""The place held by the faces the depth camera sees while the robot stands
(#837, lane C; docs/SimNotes.md, "The place held while it stands"): with no
LIDAR the place is the legs' count, which takes a planted sole as fixed, and
a hand that pulls makes the planted feet creep, 1 to 13 cm a stand at the
robots' own chest and drawer, which no leg reads. A wall or a counter's
front does not move meanwhile: the believed place along its normal, and how
far it is measured to lie, must add up to what they did as the stand began.
What the sum changes by is the slide.

`FaceHold` holds one stand's faces and says, a look at a time, how far to
move the believed place; when a stand begins and ends, and which frame a
look reads, is `HumanoidMission._hold_step`'s. No map and no matching: a
face is known again by its direction and where the belief puts it.

Deterministic: no threads, no random draws, no BLAS product.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from pluggybot.mapping.walls import Run

#: A look this often, s (every 0.4 s, or a half in place of a third, was not
#: 1 mm better on the recorded flights)...
LOOK_S = 1.0
#: ...from this long after the last step asked, s: its last stride down.
STOOD_S = 0.5
#: A look reads the frame taken in the step before it, or none, s: a body on
#: its way into a bow is 1 cm or more from where an older one was taken.
FRAME_S = 0.01
#: A run is read only where its near END, of what this one frame saw of it,
#: lies this near, along it, the point of its line nearest the robot, m: a
#: line fitted 1 deg off is 1.7 cm off a metre along. What it let in where it
#: was flown, near walls all, reads 0.7-1.7 mm off (sd) at any of the camera's
#: errors; what it refused, both walls of a lobby, their ends over 1 m off,
#: 10-11 at the datasheet's, and they walked a stand 2.4 cm off. ⚠ A wall 2-3
#: m off by its near end is no such face: at the datasheet's error one moved a
#: right belief 2.1 cm. ⚠ Never by its MIDDLE: a counter's front 2.2 m long,
#: its end beside the robot, was refused for 48 s of a pull. ⚠ It lets in all
#: whose middle lies within 1 m only while no run is under 0.8 m
#: (`walls.RUN_MIN_M`).
END_M = 0.6
#: A run is a face held where its direction is within this of the face's,
#: rad (`FaceHold.yaw`), and it lies within this of where the belief puts the
#: face, m: the belief slid 5.6 cm at most with a face out of view, and at the
#: two spots flown no two faces of one way stood nearer each other than 0.6 m.
#: ⚠ That is no rule of a house: of two within this, the run given first (the
#: longer) takes the face, the nearer or not.
SAME_RAD, SAME_M = math.radians(4.0), 0.06
#: A face's first looks, running, are averaged into where it stands and move
#: nothing; one missed before them is forgotten.
FIRST_LOOKS = 3
#: What one look takes out of what a face says the belief is off by...
SHARE = 1.0 / 3.0
#: ...and the least worth taking, m: near one look's own error (sd 1-1.5 mm).
LEAST_M = 0.002
#: Faces further round from each other than this (their normals' cosine)
#: speak for ways of their own.
ONE_WAY = math.cos(math.radians(45.0))
#: The most faces held: a robot that rests for hours must not gather them.
MAX_FACES = 8


class FaceHold:
  """One stand's faces, and what they moved the belief by."""

  def __init__(self) -> None:
    #: Each face held, the longest held first: its normal, away from the
    #: robot (x, y), in the world as believed when first seen; the believed
    #: place along it plus how far it lay, m; and its looks, to `FIRST_LOOKS`.
    self.faces: list[list[float]] = []
    #: The heading that has them stand as they were first seen: the belief's
    #: as the first was, run on by the gyro alone (`gyro`, as last read) and
    #: turned a `SHARE` a look to the face held longest. ⚠ Never the
    #: belief's: where no wall is taken nothing turns that, and it ran 11.7
    #: deg off in a pull of four minutes.
    self.yaw = self.gyro = 0.0
    #: The stand they are of: what must not change while it lasts (`of`).
    self.stand: tuple[float, ...] | None = None
    #: The newest frame weighed, and the first the next look may read, s.
    self.read_t, self.next_t = -math.inf, -math.inf
    #: How often it moved the belief, by how much in all, and the most a face
    #: ever said it was off by, m.
    self.times, self.took_m, self.most_m = 0, 0.0, 0.0

  def drop(self) -> None:
    """The stand is over: its faces go, and with them whatever they read
    that no look has taken out yet."""
    self.faces, self.stand = [], None

  def of(self, stand: tuple[float, ...]) -> None:
    """This stand's from here on: another's faces dropped."""
    if stand != self.stand:
      self.drop()
      self.stand = stand

  def see(self, runs: Iterable[Run], pose: tuple[float, float, float], gyro: float) -> tuple[float, float]:
    """One look's sound runs (`walls.judge`: `wall`) from the believed `pose`,
    `gyro` its heading as if nothing had ever corrected it, rad: how far to
    move the believed place, m, (0, 0) for not at all. Along the faces'
    normals alone, never its heading: of the faces of one way the one held
    longest speaks -- its place was read nearest the stand's beginning -- and
    a run that is no face held is a new one, and moves nothing."""
    x, y, th = (float(v) for v in pose)
    self.yaw = self.yaw + gyro - self.gyro if self.faces else th
    self.gyro = gyro
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    seen: dict[int, tuple[float, float]] = {}  # how far, and how far round (its sine)
    fresh = []
    for run in runs:
      a, b = -math.sin(run.angle), math.cos(run.angle)
      d = a * run.mid[0] + b * run.mid[1]
      if d < 0.0:
        a, b, d = -a, -b, -d
      if abs(a * run.mid[1] - b * run.mid[0]) - run.length / 2.0 > END_M:
        continue
      nx, ny = c * a - s * b, s * a + c * b
      near = [(abs(f[0] * x + f[1] * y + d - f[2]), k) for k, f in enumerate(self.faces)
              if k not in seen and f[0] * nx + f[1] * ny >= math.cos(SAME_RAD)]
      off, k = min(near, default=(math.inf, -1))
      if off <= SAME_M:
        seen[k] = d, self.faces[k][0] * ny - self.faces[k][1] * nx
      else:
        fresh.append((nx, ny, d))
    dx = dy = 0.0
    spoken: list[tuple[float, float]] = []
    for k in sorted(seen):
      nx, ny, at, looks = self.faces[k]
      if looks < FIRST_LOOKS or any(abs(nx * u + ny * v) > ONE_WAY for u, v in spoken):
        continue
      spoken.append((nx, ny))
      off = nx * (x + dx) + ny * (y + dy) + seen[k][0] - at
      self.most_m = max(self.most_m, abs(off))
      if abs(off) >= LEAST_M:
        dx -= SHARE * off * nx
        dy -= SHARE * off * ny
        self.times += 1
        self.took_m += abs(SHARE * off)
    if seen:
      self.yaw -= SHARE * math.asin(seen[min(seen)][1])
    x, y = x + dx, y + dy
    for k, (d, _) in seen.items():
      f = self.faces[k]
      if f[3] < FIRST_LOOKS:
        f[3] += 1
        f[2] += (f[0] * x + f[1] * y + d - f[2]) / f[3]
    self.faces = [f for k, f in enumerate(self.faces) if k in seen or f[3] >= FIRST_LOOKS]
    for nx, ny, d in fresh[:max(0, MAX_FACES - len(self.faces))]:
      self.faces.append([nx, ny, nx * x + ny * y + d, 1])
    return dx, dy

  def told(self) -> dict:
    """What it did, for a flight's row (`Body.face_held`): {} where it never
    moved the belief."""
    if not self.times:
      return {}
    return {"times": self.times, "cm": round(100 * self.took_m, 1), "mostCm": round(100 * self.most_m, 1)}

  def kept_state(self) -> dict:
    return {"faces": [list(f) for f in self.faces], "stand": None if self.stand is None else list(self.stand),
            "yaw": [self.yaw, self.gyro], "read": self.read_t, "next": self.next_t, "told": [self.times, self.took_m, self.most_m]}

  def restore_kept(self, state: dict | None) -> None:
    """...a save from before it: nothing held yet."""
    state = state or FaceHold().kept_state()
    self.faces = [[float(f[0]), float(f[1]), float(f[2]), int(f[3])] for f in state["faces"]]
    self.stand = None if state["stand"] is None else tuple(float(v) for v in state["stand"])
    self.yaw, self.gyro = (float(v) for v in state["yaw"])
    self.read_t, self.next_t = float(state["read"]), float(state["next"])
    times, took, most = state["told"]
    self.times, self.took_m, self.most_m = int(times), float(took), float(most)
