"""The D435's own bias, learnt from the walls that hold the heading (#837,
C101; `walls.WallHeading(unit=True)`; docs/SimNotes.md, "The D435's bias,
learnt from the walls"): a reading z + b z^2 turns a wall seen off to one
side, by how much hanging on where it is seen. Each rule pinned by a direct
call on made-up frames; one body where the claim is its wiring."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm
from pluggybot.mapping import walls as W
from pluggybot.perception.depth import NOISE_K, PRESETS, DepthFrame

from test_wall_heading import EYE, ROOM, _frame

#: The way the made frames' camera looks, in the robot's level frame.
AXIS = (math.cos(math.radians(40.0)), 0.0, -math.sin(math.radians(40.0)))
#: A box of a room, and headings that show its walls at many offsets.
BOX = (((-1.6, 1.3), (2.2, 1.3)), ((-1.6, -1.0), (2.2, -1.0)), ((2.2, -1.0), (2.2, 1.3)), ((-1.6, -1.0), (-1.6, 1.3)))
ROUND = tuple(math.radians(a) for a in range(0, 360, 12))


def _read(b: float, heading: float, segments=BOX, seed: int = 0):
  """The points a camera of bias `b` reads there: each along its ray by b z^2."""
  p = _frame(segments=segments, heading=heading, seed=seed)
  d = p - np.asarray(EYE)
  return p + d * (b * (d @ np.asarray(AXIS)))[:, None]


def _walls(b: float, heading: float, **kw):
  return W.faces(_read(b, heading, **kw), EYE, axis=AXIS)


def _turned_round(b: float, unit: bool, turns: int = 4):
  """A robot turning about in the box, its gyro perfect: the filter, and
  the belief's error at each frame, rad."""
  wh, off, errs = W.WallHeading(unit=unit), 0.0, []
  wh.known(0.0, 0.0)
  for n, h in enumerate(ROUND * turns):
    off += wh.see(_walls(b, h, seed=n), h + off, 0.2 * (n + 1)).turn
    errs.append(off)
  return wh, np.array(errs)


@pytest.mark.parametrize("b", [0.01, -0.01])
def test_walls_at_several_offsets_tell_the_bias_and_its_sign_and_the_heading_is_right_of_it(b):
  """Told by nobody, either sign: within a quarter of the sheet's bound, and
  the heading it left turned is turned back."""
  plain, told = _turned_round(b, unit=False), _turned_round(b, unit=True)
  got, sd = told[0].unit_bias
  assert got == pytest.approx(b, abs=0.0025) and sd < 0.5 * W.PRIOR_UNIT
  late = len(ROUND)
  assert np.abs(told[1][late:]).mean() < 0.5 * np.abs(plain[1][late:]).mean()
  assert plain[0].unit_bias is None


def test_with_no_bias_it_reads_none():
  assert _turned_round(0.0, unit=True)[0].unit_bias[0] == pytest.approx(0.0, abs=0.001)


def test_one_wall_at_one_offset_teaches_nothing_of_the_bias():
  """The heading's error and the bias turn it alike: neither the estimate
  nor how sure it is moves."""
  wh = W.WallHeading(unit=True)
  wh.known(0.0, 0.35)
  off = 0.0
  for n in range(60):
    seen = wh.see(_walls(0.01, 0.35, segments=(((-1.0, 1.3), (4.0, 1.3)),), seed=n), 0.35 + off, 0.2 * (n + 1))
    off += seen.turn
    assert seen.why == "turned"
  got, sd = wh.unit_bias
  assert abs(got) < 0.2 * 0.01 and sd > 0.9 * W.PRIOR_UNIT


def test_a_runs_lean_is_the_turn_the_bias_gives_it():
  for h in (0.0, 0.35, -0.5):
    was = {round(r.length, 1): r for r in W.runs(_walls(0.0, h, segments=ROOM))}
    for r in W.runs(_walls(0.004, h, segments=ROOM)):
      near = min(was.values(), key=lambda q: abs(W.wrap_quarter(q.angle - r.angle)) + abs(q.length - r.length))
      if min(near.length, r.length) > 1.0 and near.cells > 25:
        assert W.wrap_quarter(r.angle - near.angle) == pytest.approx(0.004 * near.lean, abs=math.radians(0.12))
  assert all(r.lean == 0.0 for r in W.runs(W.faces(_read(0.01, 0.0, segments=ROOM), EYE))), "asked by nobody"


def test_a_runs_error_is_counted_once_in_many_frames(monkeypatch):
  sd = _turned_round(0.01, unit=True)[0].unit_bias[1]
  monkeypatch.setattr(W, "RUN_FRAMES", 1.0)
  assert _turned_round(0.01, unit=True)[0].unit_bias[1] < 0.4 * sd


def _run(angle: float, lean: float) -> W.Run:
  return W.Run(angle, 3.0, 0.005, 0.0, 60, (2.0, 1.0), 0.0, 0.01, 0.001, lean)


def _frames(wh, monkeypatch, frames, stride: float = 0.08, off: float = 0.0):
  """The filter shown frames of made runs, 0.2 s apart, by a robot walking
  `stride` m a frame, its gyro's noise on what it believes, turned as the
  filter says: the last frame's answer and the belief's error, rad."""
  seen, t0 = None, wh.last[1]
  for n, found in enumerate(frames):
    monkeypatch.setattr(W, "runs", lambda f, found=found: list(found))
    seen = wh.see(None, off + 1e-5 * (n % 2), t0 + 0.2 * (n + 1), (stride * n, 0.0))
    off += seen.turn
  return seen, off


def test_walls_the_unknown_bias_parts_are_not_refused_for_it(monkeypatch):
  """At the sheet's bound two walls leaning opposite ways lie over a degree
  apart, past `DISAGREE_MIN_RAD`: a filter that does not know the bias yet
  takes them, and one sure of none refuses them as it would without it."""
  pair = (_run(0.011, 1.4), _run(-0.011, -1.4))
  wh = W.WallHeading(unit=True)
  wh.known(0.0, 0.0)
  assert _frames(wh, monkeypatch, [pair])[0].why == "turned"
  sure = W.WallHeading(unit=True)
  sure.known(0.0, 0.0)
  sure.P[4, 4] = 1e-10
  assert _frames(sure, monkeypatch, [pair])[0].why == "disagree"
  # ...and so against the axes once they are held sure: seen one at a time
  for unsure in (True, False):
    wh = W.WallHeading(unit=True)
    wh.known(0.0, 0.0)
    wh.taught, wh.P[0, 0] = True, 1e-8
    wh.P[4, 4] = W.PRIOR_UNIT ** 2 if unsure else 1e-10
    assert (_frames(wh, monkeypatch, [(_run(math.radians(1.2), 2.0),)])[0].why == "turned") is unsure


def test_a_robot_that_stands_learns_nothing_more_of_its_camera(monkeypatch):
  """One view again and again is one reading (the camera's pattern is fixed),
  its heading held or not: ten minutes at a counter leave the estimate as
  sure as its first frame did, where a walk past walls teaches it."""
  pair = (_run(0.004, 1.4), _run(-0.004, -1.4))
  for stride, learns in ((0.0, False), (0.08, True)):
    wh = W.WallHeading(unit=True)
    wh.known(0.0, 0.0)
    _, off = _frames(wh, monkeypatch, [pair], stride=stride)
    was = wh.unit_bias
    _frames(wh, monkeypatch, [pair] * 3000, stride=stride, off=off)
    assert (wh.unit_bias[1] < 0.5 * was[1]) is learns
    if not learns:
      assert wh.unit_bias == was
    assert np.linalg.eigvalsh(wh.P).min() > -1e-15


def test_walls_a_wrong_bias_parts_open_it_again(monkeypatch):
  """A bias held sure and wrong parts two walls that lean opposite ways, and
  a frame whose walls part turns nothing: `DOUBT_S` of it opens the bias,
  and the walls then say it. Walls parted as no bias parts them do not."""
  def sure():
    wh = W.WallHeading(unit=True)
    wh.known(0.0, 0.0)
    wh.taught, wh.P[0, 0] = True, 1e-8
    wh.x[4], wh.P[4, 4] = 0.01, 1e-9
    return wh
  wh = sure()
  _frames(wh, monkeypatch, [(_run(0.0, 1.4), _run(0.0, -1.4))] * 200)
  assert wh.counts["disagree"] < 30 and wh.unit_bias[0] == pytest.approx(0.0, abs=0.002)
  back = W.WallHeading(unit=True)
  wh = sure()
  _frames(wh, monkeypatch, [(_run(0.0, 1.4), _run(0.0, -1.4))] * 8)
  back.restore_kept(wh.kept_state())
  assert len(back.parts) == 8 and back.kept_state() == wh.kept_state(), "and rides a restart"
  wh = sure()
  _frames(wh, monkeypatch, [(_run(0.015, 0.1), _run(-0.015, 0.0))] * 200)
  assert wh.counts["disagree"] == 200 and wh.unit_bias[1] < 1e-4
  # ...nor do walls all off together, whose doubt is the heading's
  wh = sure()
  _frames(wh, monkeypatch, [(_run(0.05, 1.4), _run(0.05, 0.7))] * 40)
  assert wh.counts["doubted"] == 1 and "parted" not in wh.counts


def test_what_was_read_through_a_wrong_bias_moves_with_it(monkeypatch):
  """The axes taught through a wrong bias are off by what it leans their
  wall; opened, it takes them along: the belief ends where it was right."""
  wh = W.WallHeading(unit=True)
  wh.known(0.0, 0.0, sd=1e-6)
  wh.x[4], wh.P[4, 4] = 0.006, 1e-7
  _, off = _frames(wh, monkeypatch, [(_run(0.0, 1.4),)] * 50)
  assert abs(wh.axis) > math.radians(0.3)
  wh._doubt_unit()
  _frames(wh, monkeypatch, [(_run(0.0, 1.4), _run(0.0, -1.4), _run(0.0, 0.3))] * 600, off=off)
  assert wh.unit_bias[0] == pytest.approx(0.0, abs=0.001)
  assert abs(wh.axis) < math.radians(0.1)


def test_a_doubt_opens_the_bias_too(monkeypatch):
  """Held sure, a wrong bias turns every wall after it and stays: walls
  refused `DOUBT_S` running, and a station that refuses the axes, leave it
  as unsure as before any wall."""
  def sure():
    wh = W.WallHeading(unit=True)
    wh.known(0.0, 0.0)
    wh.taught, wh.P[0, 0] = True, 1e-8
    wh.x[4], wh.P[4, 4] = 0.01, 1e-8
    return wh
  wh = sure()
  _frames(wh, monkeypatch, [(_run(math.radians(3.0), 0.0),)] * 40)
  assert wh.counts.get("doubted") == 1 and wh.unit_bias[1] > 0.9 * W.PRIOR_UNIT
  wh = sure()
  assert not wh.fixed(1.0, 0.0, math.radians(20.0))
  assert wh.unit_bias == pytest.approx((0.01, W.PRIOR_UNIT))


def test_the_estimate_rides_a_restart_and_only_a_new_robot_begins_it_again():
  wh, _ = _turned_round(-0.01, unit=True, turns=1)
  back = W.WallHeading(unit=True)
  wh.see(_walls(-0.01, 0.4, seed=98), 0.4, 19.8, (1.0, 2.0))
  back.restore_kept(wh.kept_state())
  assert back.unit_at is not None and back.unit_at == wh.unit_at, "where it last learnt of it"
  for w in (wh, back):
    w.see(_walls(-0.01, 0.4, seed=99), 0.4, 20.0)
  assert back.kept_state() == wh.kept_state()
  # ...a save from a robot that kept none: a new one's, and the rest as saved
  plain, _ = _turned_round(0.0, unit=False, turns=1)
  back.restore_kept(plain.kept_state())
  assert back.unit_bias == (0.0, W.PRIOR_UNIT) and back.x[:4].tolist() == plain.x.tolist()
  plain.restore_kept(wh.kept_state())
  assert plain.x.tolist() == wh.x[:4].tolist() and plain.unit_bias is None
  held = wh.unit_bias
  wh.forget()
  assert wh.unit_bias == held, "a stand-up: the camera is the same"
  wh.forget(parts=True)
  assert wh.unit_bias == (0.0, W.PRIOR_UNIT)


@pytest.mark.parametrize("preset", ["part", "bias+", "datasheet"])
def test_a_body_asks_for_it_only_where_its_camera_is_told_noisier_than_the_part(monkeypatch, preset):
  """...and hands its walls the way its camera looks."""
  model = mujoco.MjModel.from_xml_string(hm.body_xml(hm.CHOSEN))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  mi = body_for(model, data, noise="walls", sensors="cameras", d435=PRESETS[preset]).mission
  asked = mi.depth.noise_k > NOISE_K
  assert (mi.walls.unit_bias is not None) is asked is (preset == "datasheet")
  got = []
  real = W.faces
  monkeypatch.setattr(W, "faces", lambda *a, **kw: got.append(kw["axis"]) or real(*a, **kw))
  mi._frame_t = 0.0
  mi._walls_turn(DepthFrame(z=np.zeros((1, 1)), points=_frame(segments=ROOM), self_fraction=0.0).points)
  if asked:
    assert np.allclose(got[0], mi._eye_axis()[1])
  else:
    assert got == [None]
