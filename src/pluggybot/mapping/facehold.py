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

`KnownWalls` remembers the building's walls from stand to stand, off the same
looks, and says how far the place has gone off since each was first read;
that is paid at the day loop's pass (`HumanoidMission.settle_place`).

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

#: A wall is LEARNT (`KnownWalls`) from a run this long alone, m: of what moves
#: in the house only the stock cart has a side long enough to be read as a wall
#: (`walls.RUN_MIN_M`), and it is 0.80 m. Known, it is read from any sound run...
LEARN_M = 1.0
#: ...after this many looks of one stand; and known, it speaks after as many.
LOOKS = 3
#: A wall is known again within this of where it was first read, m: so the most
#: a pass ever pays, each way. A run off a wall known by more than this and by no
#: more than twice this is neither that wall nor a new one, and its way is
#: silent: the storeroom counter's front and the wall behind it stand 0.6 m
#: apart. There a place put wrong by up to 10 cm on purpose came right, and one
#: 20-40 cm wrong was left; of one 45-75 cm wrong the OTHER of the two spoke in
#: up to 9 of 19 stands, and moved it by this at the most. ⚠ The restaurant's
#: pass counter stands 0.28 m before its wall: one of them known, the other
#: silences that way while it is in view, and from 13 cm off, seen alone, is
#: taken for it: the place is put 28 cm off, and stays there. ⚠ Not less than
#: this all the same: in a recorded hour's minutes three times over payments of
#: 12 cm came, each right within 0.2, and known again within 0.10 the place was
#: lost for good at 8 of 10 starts, at none within this.
KNOWN_M = 0.15
#: ...and only beside the stretch of it seen before, or this near its end, m.
ALONG_M = 0.30
#: What two walls known of one way, or two looks at one, may say apart, m.
AGREE_M = 0.03
#: The least worth paying, m: a payment ends the stand's own hold.
PAID_M = 0.01
#: A way silenced learns nothing new this near a wall known of it, m: how far off
#: the place is nobody knows. Further off is another room, whose walls are kept as
#: the belief has them, as by a robot that knows none: a robot that left the pass
#: counter by its end, both its faces in view, learnt neither of the storeroom's
#: walls of that way, 10 m on, until a station (measured with its own camera).
ROOM_M = 5.0
#: The most walls remembered: past it none is learnt, nor waited for.
MAX_WALLS = 40


def _normal(run: Run) -> tuple[float, float, float] | None:
  """A run's normal, away from the robot, in the robot's frame, and how far
  its line lies along it, m; None where its near end is over `END_M` along."""
  a, b = -math.sin(run.angle), math.cos(run.angle)
  d = a * run.mid[0] + b * run.mid[1]
  if d < 0.0:
    a, b, d = -a, -b, -d
  return None if abs(a * run.mid[1] - b * run.mid[0]) - run.length / 2.0 > END_M else (a, b, d)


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
      normal = _normal(run)
      if normal is None:
        continue
      a, b, d = normal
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


class KnownWalls:
  """The building's walls as the robot first read them, and what they say its
  believed place has gone off by since (docs/SimNotes.md, "The walls it
  remembers"). A stand's own faces (`FaceHold`) go at every step asked, and
  what the legs lost between two stands, or a pull's slide no look took back,
  stayed in the belief for good: 43 cm in an hour of work at one counter.

  ⚠ IT MOVES NOTHING WHILE THE ROBOT WORKS: what the walls say is owed is
  kept, each of the building's two ways by itself, and paid whole where no
  program runs (`pay`): a point a program has measured would be off by what
  was paid. Known again by the way a wall faces and where the belief puts it:
  no map, no random draw, no BLAS product. ⚠ A way is counted off the axes on
  the quarter turn (`walls.wrap_quarter`): in a building 45 deg askew to the
  believed world, which ours is not, they would jump by one."""

  def __init__(self) -> None:
    #: Each wall known: which of the building's four ways it lies in from the
    #: robot (0-3: +x, +y, -x, -y by the axes); a POINT of it in the world as
    #: believed when it was learnt, m; and how far it was seen to reach either
    #: way of that point, along it, m. ⚠ Never its distance from the world's
    #: origin: the axes go on being learnt, and 0.1 deg of them is 5 cm at the
    #: storeroom, 27 m out.
    self.walls: list[list[float]] = []
    #: This stand's long runs of no wall known: the same, their points summed,
    #: and their looks, to `LOOKS`.
    self.fresh: list[list[float]] = []
    #: What each of the building's two ways has said since it was last paid:
    #: the gap, m (where the walls stand now, less where they stood), None from
    #: a silence until a wall known is read; the looks that said it; whether it
    #: is to be heard; and the wall that said it last.
    self.said: dict[int, list] = {}
    #: It fell, or hung by an arm: nobody has said since where it is, so until
    #: `clear` nothing is learnt, said or paid.
    self.fell = False
    #: What the last `pay` moved, for a record: (the wall that said so, by how
    #: much along its way, m), each way by itself.
    self.paid: list[tuple[int, float]] = []

  def clear(self) -> None:
    """The walls forgotten, and what they said: the belief they were read by
    is gone, its place put where somebody knows it."""
    self.walls, self.fresh, self.said, self.fell = [], [], {}, False

  def stand(self) -> None:
    """Another stand: a wall half learnt is forgotten, and what the ways have
    said stays said."""
    self.fresh = []

  def see(self, runs: Iterable[Run], pose: tuple[float, float, float], axis: float) -> list[tuple[int, float, list]]:
    """One look of a robot that stands: its sound runs (`walls.judge`: `wall`)
    from the believed `pose`, the stand's own hold having moved it, and the
    building's axes (`WallHeading.axis`). Moves nothing; what spoke, for a
    record: (way, gap, its walls)."""
    spoke: list[tuple[int, float, list]] = []
    if self.fell:
      return spoke
    x, y, th = (float(v) for v in pose)
    ca, sa, c, s = math.cos(axis), math.sin(axis), math.cos(th), math.sin(th)

    def off(f: tuple, px: float, py: float) -> tuple[float, float]:
      """A run's middle from a point, by the axes: across its way, along it."""
      u, v = ca * (f[1] - px) + sa * (f[2] - py), -sa * (f[1] - px) + ca * (f[2] - py)
      return (u, v) if f[0] % 2 == 0 else (v, u)

    seen = []                                 # (which of the four ways, its middle, half its length)
    for run in runs:
      normal = _normal(run)
      if normal is None:
        continue
      a, b, _ = normal
      face = math.remainder(math.atan2(s * a + c * b, c * a - s * b) - axis, math.tau)
      k = round(face / (math.pi / 2.0))
      if abs(face - k * math.pi / 2.0) <= SAME_RAD:
        seen.append((k % 4, x + c * run.mid[0] - s * run.mid[1], y + s * run.mid[0] + c * run.mid[1], run.length / 2.0))
    for way in (0, 1):
      said = self.said.setdefault(way, [0.0, 0, True, -1])
      hits, new, odd = [], [], False
      for f in (f for f in seen if f[0] % 2 == way):
        near = []
        for n, w in enumerate(self.walls):
          gap, at = off(f, w[1], w[2])
          if (w[0] == f[0] and abs(gap) <= 2.0 * KNOWN_M
              and at + f[3] >= w[3] - ALONG_M and at - f[3] <= w[4] + ALONG_M):
            near.append((gap, at, n, f))
        if len(near) == 1 and abs(near[0][0]) <= KNOWN_M:
          hits.append(near[0])
        elif near:
          odd = True                          # two walls it could be, or one it does not fit
        elif 2.0 * f[3] >= LEARN_M and len(self.walls) < MAX_WALLS:
          new.append(f)
      gaps = [h[0] for h in hits]
      if odd or (hits and max(gaps) - min(gaps) > AGREE_M):
        said[:3] = None, 0, False             # ...or two known, one of them moved: silent until the next pass
        continue
      # ...what this way owes: by the walls known in this look, or as they last had
      # it, said out loud or not (a wall behind a counter comes and goes)
      owed = said[0]
      if hits:
        owed = gap = sum(gaps) / len(gaps)
        if not said[1] or abs(gap - said[0]) > AGREE_M:
          said[0], said[1] = gap, 0           # its first word, or its feet slid since: what it says from here on counts
        if not new:
          # ...and beside a wall it does not know it waits until that is known
          said[0] += (gap - said[0]) / min(said[1] + 1, LOOKS)
          said[1], said[3] = said[1] + 1, hits[0][2]
          spoke.append((way, gap, [self.walls[h[2]] for h in hits]))
        for _, at, n, f in hits:
          w = self.walls[n]
          w[3], w[4] = min(w[3], at - f[3]), max(w[4], at + f[3])
      if owed is None:
        if any(w[0] % 2 == way and math.hypot(w[1] - x, w[2] - y) < ROOM_M for w in self.walls):
          continue                            # ...and nothing new learnt, which it would keep as far off as the place is
        owed = 0.0                            # ...but in another room, as where none is known
      ox, oy = (ca * owed, sa * owed) if way == 0 else (-sa * owed, ca * owed)
      for f in new:
        # ...where the walls known would have it. ⚠ By this look: kept as the
        # belief had it, one first seen beside a wall known disagreed with it
        # from then on, and that way was silent for good
        f = f[0], f[1] - ox, f[2] - oy, f[3]
        old = next((q for q in self.fresh if q[0] == f[0] and abs(off(f, q[1] / q[5], q[2] / q[5])[0]) <= AGREE_M), None)
        if old is None:
          self.fresh.append([f[0], f[1], f[2], -f[3], f[3], 1])
          continue
        at, looks = off(f, old[1] / old[5], old[2] / old[5])[1], old[5] + 1
        # ...its stretch told from their mean, which this look moves by its part
        old[1:] = (old[1] + f[1], old[2] + f[2], min(old[3], at - f[3]) - at / looks,
                   max(old[4], at + f[3]) - at / looks, looks)
        if looks == LOOKS:
          self.walls.append([old[0], old[1] / LOOKS, old[2] / LOOKS, old[3], old[4]])
          self.fresh.remove(old)
    return spoke

  def pay(self, axis: float) -> tuple[float, float]:
    """The day loop's pass: how far to move the believed place, in the world,
    m, (0, 0) for not at all: each way's gap, whole, where `LOOKS` looks have
    said it and nothing spoke against it. ⚠ What is not worth it stays said:
    dropped, a robot whose loop passes faster than three looks would never be
    paid. A way silenced begins afresh, unpaid: what it owes, it still does."""
    d, self.paid = [0.0, 0.0], []
    for way, (gap, looks, sound, wall) in list(self.said.items()):
      if not sound:
        self.said[way] = [gap, 0, True, -1]
      elif looks >= LOOKS and abs(gap) >= PAID_M and not self.fell:
        del self.said[way]
        d[way] = -gap
        self.paid.append((wall, -gap))
    return math.cos(axis) * d[0] - math.sin(axis) * d[1], math.sin(axis) * d[0] + math.cos(axis) * d[1]

  def kept_state(self) -> dict:
    return {"walls": [list(w) for w in self.walls], "fresh": [list(f) for f in self.fresh],
            "said": [[way, *v] for way, v in self.said.items()], "fell": self.fell}

  def restore_kept(self, state: dict | None) -> None:
    """...a save from before it, or whose map was not: none known."""
    state = state or KnownWalls().kept_state()
    self.walls, self.fresh = [list(w) for w in state["walls"]], [list(f) for f in state["fresh"]]
    self.said = {int(way): list(v) for way, *v in state["said"]}
    self.fell = bool(state["fell"])
