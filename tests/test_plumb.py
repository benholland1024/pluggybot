"""An upright tag's turn off one look (`perception/plumb.py`; SimNotes, "An
upright tag's turn"): the corners of a tag hung plumb, projected here through
the served lens, and the level a robot reads wrong as it walks. Each limit is
pinned by the looks that come out wrong without it; nothing is rendered or
flown. (That a look uses it, by whose level, and hands it the detector's corners
and lens as it wants them, is `test_humanoid_places.py`'s; that every place's tag
hangs plumb is `test_places.py`'s.)"""

import itertools
import math

import numpy as np
import pytest

from pluggybot.perception import plumb

#: The navigation camera's, 1280x720.
LENS = (962.86, 962.86, 640.0, 360.0)
EYE = np.array([0.0, 0.0, 1.3])
SIDE = 0.08
#: What a walk reads its level wrong by, at its worse end, rad, and what the
#: detector reads each corner wrong by, px.
WALK = math.radians(1.5)
READ = 0.25


def _about(axis, a) -> np.ndarray:
  x, y, z = axis
  k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
  return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _camera(pitch=math.radians(20.0)) -> np.ndarray:
  """The camera looking along +x and down by `pitch` (MuJoCo's axes)."""
  return _about((0, 1, 0), pitch) @ np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)


def hung(at, turn, eye, cam, rolled=0.0, leaned=0.0) -> np.ndarray:
  """The corners, px, a camera at `eye` with the attitude `cam` sees of a tag
  whose middle is at `at` and whose face looks along `turn`: a quarter turn
  round on its plate, as the house's are drawn. Rolled in its own plane or
  leaned back, it hangs plumb no more."""
  out = np.array([math.cos(turn), math.sin(turn), 0.0])
  along, up = np.array([-out[1], out[0], 0.0]), np.array([0.0, 0.0, 1.0])
  tip, uv = _about(along, -leaned) @ _about(out, rolled), []
  for right, down in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
    p = cam.T @ (at + tip @ (SIDE / 2 * (right * along - down * up)) - eye)
    uv.append((LENS[2] - LENS[0] * p[0] / p[2], LENS[3] + LENS[1] * p[1] / p[2]))
  return np.roll(np.array(uv), 1, axis=0)


def _look(px, below, off, **how):
  """(corners, the way out of its face) of a tag `px` pixels tall, `below` m
  under the eye, seen `off` rad off its face."""
  far = LENS[0] * SIDE / px
  at = EYE + (math.sqrt(far ** 2 - below ** 2), 0.0, -below)
  return hung(at, math.pi - off, EYE, _camera(), **how), math.pi - off


def _off(turn, true) -> float:
  return abs(math.degrees(math.remainder(turn - true, 2 * math.pi)))


#: Looks a robot gets: from far to near, under the eye's height or beside it.
LOOKS = list(itertools.product((14, 25, 60), (0.05, 0.3, 0.75),
                               np.radians((-65, -45, -30, -15, 0, 8, 20, 35, 50, 65))))
LEVELS = [(a * WALK, b * WALK) for a, b in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))]


def _believed(tipped) -> np.ndarray:
  """The camera's attitude with the level read wrong by `tipped` (about x, y)."""
  return _about((1, 0, 0), tipped[0]) @ _about((0, 1, 0), tipped[1]) @ _camera()


@pytest.mark.parametrize("name, corners, cam, true, own", [
  # a 40 mm shelf label at 2.1 m, 42 deg off its face: MIRRORED
  ("mirrored", [[215.3, 416.4], [212.6, 398.9], [196.6, 396.7], [199.5, 414.4]],
   [0.2849, 0.3120, -0.9064, -0.9585, 0.0887, -0.2708, -0.0041, 0.9459, 0.3243], 180.0, 92.4),
  # a 120 mm checkout sign at 1 m, 64 deg off its face: REVERSED
  ("reversed", [[345.1, 449.4], [355.9, 552.9], [400.2, 499.7], [392.2, 404.7]],
   [0.9880, -0.0456, 0.1472, 0.1539, 0.3467, -0.9253, -0.0089, 0.9369, 0.3496], 0.0, 179.8),
])
def test_a_look_the_detector_turned_wrong_gives_the_true_turn(name, corners, cam, true, own):
  """Two looks of a robot walking up to a place, as flown: the detector's own
  rotation was `own` degrees off each; solved upright, by the level the robot
  believed there, both are right -- however the tag is drawn on its plate."""
  for quarter in range(4):
    got = plumb.plumb_turn(np.roll(corners, quarter, axis=0), LENS, np.reshape(cam, (3, 3)))
    assert got is not None and _off(got, math.radians(true)) < 1.0, (name, quarter, got, own)


def test_a_level_read_wrong_on_a_walk_never_gives_a_wrong_turn():
  """A walking robot's level is a degree or two off, and each corner it reads a
  quarter of a pixel (one draw, kept). A tag near the eye's height seen nearly
  square-on shows its turn by little more than that: most such looks give no
  turn, and none here gives one 7 deg off. Each limit keeps one out: with the
  level taken as exact a turn comes out 90 deg off; with another turn let come
  within 2 of the best, 130; with a doubt of 8 deg let through, 29; with the
  corners trusted to 0.15 px, 130; with the range taken off the first turn
  tried, 18."""
  rng = np.random.default_rng(1)
  taken = [(px, below, off, tipped, got, _off(got, turn))
           for px, below, off in LOOKS for tipped in LEVELS
           for corners, turn in [_look(px, below, off)]
           for got in [plumb.plumb_turn(corners + rng.normal(0, READ, (4, 2)), LENS,
                                        _believed(tipped))] if got is not None]
  assert max(t[-1] for t in taken) < 7.0, max(taken, key=lambda t: t[-1])
  assert all(abs(t[-2]) <= math.pi for t in taken), "a turn is told from -pi to pi"
  assert len(taken) > 0.5 * len(LOOKS) * len(LEVELS), "it settles most looks, or it is no use"


def test_a_tag_that_does_not_hang_plumb_gives_no_turn():
  """The rule stands on a tag hanging plumb. One rolled 10 deg on its wall, or
  lying face up, fits no upright turn: its look settles nothing."""
  for px, below, off in LOOKS:
    for how in ({"rolled": math.radians(10)}, {"rolled": -math.radians(10)},
                {"leaned": math.radians(88)}):
      if "leaned" in how and below < 0.5:
        continue                       # face up beside the eye: edge-on, never decoded
      corners, _ = _look(px, below, off, **how)
      assert plumb.plumb_turn(corners, LENS, _camera()) is None, (px, below, off, how)


def test_a_look_two_turns_fit_settles_nothing():
  """Small and level with the eye, a tag turned one way looks like the same tag
  turned the other: a robot that took the better of the two was right by luck."""
  for off in np.radians((-35, -25, 25, 35)):
    corners, _ = _look(12, 0.05, off)
    assert plumb.plumb_turn(corners, LENS, _camera()) is None, off


def test_a_tag_seen_all_but_edge_on_settles_nothing():
  """89.5 deg off its face the misfit still falls at the last turn tried: it
  has no dip, so the look gives no turn, and raises nothing in the step."""
  corners, _ = _look(60, 0.3, math.radians(89.5))
  assert plumb.plumb_turn(corners, LENS, _camera()) is None


def test_a_turn_it_could_not_tell_to_a_few_degrees_is_not_taken():
  """Square-on, a small tag looks the same some degrees either way: one dip of
  the misfit, and a wide one."""
  corners, _ = _look(14, 0.3, 0.0)
  assert plumb.plumb_turn(corners, LENS, _camera()) is None
