"""The colour pair's remembered views (#837 lane C, C75; `perception/views.py`):
the method's gates, its bookkeeping and its restart on fake views; one lay and
one re-placing on pictures a numpy ray caster draws of three textured walls and
a floor; and the mission's wiring by direct calls on a bare camera head."""
import math
import types

import mujoco
import numpy as np
import pytest

from pluggybot.humanoid import model as hm
from pluggybot.perception import eye_frames
from pluggybot.perception import views as V


def _view(x, y, heading_deg, walked=0.0, n=30, anchor=0.0):
  """A remembered view whose camera stands at (x, y) looking along the heading."""
  a = math.radians(heading_deg)
  R = V.cam_R([math.cos(a), math.sin(a), 0.0], [0.0, 0.0, 1.0])
  rng = np.random.default_rng(n)
  return V.View(rng.random((n, 2)).astype(np.float32), rng.integers(0, 256, (n, 32), dtype=np.uint8),
                rng.random((n, 3)), R, np.array([x, y, 1.4]), 0.0, walked, anchor)


def _try(view, n, cells, x, y, heading_deg, z=1.4, pitch=0.0):
  a, p = math.radians(heading_deg), math.radians(pitch)
  R = V.cam_R([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)],
              [math.cos(a) * math.sin(p), math.sin(a) * math.sin(p), math.cos(p)])
  return V.Try(view, n, cells, R, np.array([x, y, z]))


def test_a_view_is_laid_only_where_none_lies_near_and_searched_only_within_reach():
  mem = V.Memory()
  assert mem.wants((0.0, 0.0, 0.0))
  mem.views.append(_view(0.0, 0.0, 0.0))
  assert not mem.wants((0.49, 0.0, math.radians(19.0)))
  assert mem.wants((0.51, 0.0, 0.0)) and mem.wants((0.0, 0.0, math.radians(21.0)))
  assert mem.candidates((2.49, 0.0, math.radians(59.0))) and not mem.candidates((2.51, 0.0, 0.0))
  assert not mem.candidates((0.0, 0.0, math.radians(61.0)))


def test_the_verdict_wants_inliers_spread_upright_and_no_rival():
  v = _view(0.0, 0.0, 0.0)
  ok = _try(v, 40, 4, 0.0, 0.0, 0.0)
  assert V.decide([ok], 1.4, 0.0)[1] == "ok"
  assert V.decide([], 1.4, 0.0)[1] == "none"
  assert V.decide([_try(v, 19, 4, 0, 0, 0)], 1.4, 0.0)[1] == "few"
  assert V.decide([_try(v, 40, 2, 0, 0, 0)], 1.4, 0.0)[1] == "spread"
  assert V.decide([_try(v, 40, 4, 0, 0, 0, z=1.46)], 1.4, 0.0)[1] == "upright"
  assert V.decide([_try(v, 40, 4, 0, 0, 0, pitch=4.5)], 1.4, 0.0)[1] == "upright"
  # ...a rival: nearly as many inliers somewhere else; one under the share is none
  assert V.decide([ok, _try(v, 33, 4, 1.0, 0.0, 0.0)], 1.4, 0.0)[1] == "rival"
  assert V.decide([ok, _try(v, 31, 4, 1.0, 0.0, 0.0)], 1.4, 0.0)[1] == "ok"
  assert V.decide([ok, _try(v, 39, 4, 0.1, 0.0, 2.0)], 1.4, 0.0)[1] == "ok"


def _placer(plan=None):
  return V.Placer(plan or V.Plan(), 55.07, 0.07, np.random.default_rng(0))


def _seen(x=0.0, y=0.0, heading_deg=0.0, walk=0.0):
  a = math.radians(heading_deg)
  return V.Seen(V.cam_R([math.cos(a), math.sin(a), 0.0], [0, 0, 1.0]), np.array([x, y, 1.4]), (x, y, a), walk)


def _answer(pl, monkeypatch, best, why="ok", walk=60.0, **got):
  """The placer's answer to a query whose camera stood `walk` m from a
  placing (the matched view's anchor 0: the gap)."""
  monkeypatch.setattr(pl.memory, "place", lambda g, lens, at, z, pitch, before=math.inf: (best, why, [best]))
  pl.asked = ("query", 0.0, 0, 0)
  return pl.got({"L": np.zeros((4, 4, 3), np.uint8)}, _seen(walk=walk), **got)


def test_a_re_placing_moves_the_belief_by_what_it_found_unless_it_turns_or_jumps_too_far(monkeypatch):
  pl = _placer()
  v = _view(0.0, 0.0, 0.0)
  e = _answer(pl, monkeypatch, _try(v, 40, 4, 0.3, -0.2, 1.0))
  assert e["why"] == "ok" and e["move"] == pytest.approx([0.3, -0.2])
  e = _answer(pl, monkeypatch, _try(v, 40, 4, 0.1, 0.0, V.TURN_MAX_DEG + 0.5))
  assert e["why"] == "turned" and "move" not in e
  e = _answer(pl, monkeypatch, _try(v, 40, 4, V.MOVE_MAX_M + 0.05, 0.0, 0.0))
  assert e["why"] == "far" and "move" not in e
  # ...a refusal of the method's own moves nothing either
  e = _answer(pl, monkeypatch, _try(v, 10, 4, 0.1, 0.0, 0.0), why="few")
  assert e["why"] == "few" and "move" not in e
  assert pl.next_query == pytest.approx(pl.walk + V.QUERY_M)


@pytest.mark.parametrize("move_m, gap_m, verdict", [
  (0.40, 52.0, "far"),    # past 0.75 % of the gap: more than the legs can have drifted (laps draw 0's wrong one)
  (0.40, 60.0, "ok"),     # ...under it
  (0.24, 12.0, "ok"),     # ...and never refused under the floor, however short the gap
])
def test_a_re_placing_moving_it_further_than_the_legs_drift_since_its_view_is_refused(monkeypatch, move_m, gap_m,
                                                                                         verdict):
  e = _answer(_placer(), monkeypatch, _try(_view(0.0, 0.0, 0.0), 40, 4, move_m, 0.0, 0.0), walk=gap_m)
  assert e["why"] == verdict and ("move" in e) == (verdict == "ok")


def test_in_a_placing_window_its_own_width_bounds_a_re_placing_as_before(monkeypatch):
  v = _view(0.0, 0.0, 0.0)
  e = _answer(_placer(), monkeypatch, _try(v, 40, 4, 0.40, 0.0, 0.0), walk=12.0, bound_m=0.5, window=True)
  assert e["why"] == "ok" and e["move"] == pytest.approx([0.40, 0.0])
  e = _answer(_placer(), monkeypatch, _try(v, 40, 4, 0.55, 0.0, 0.0), walk=12.0, bound_m=0.5, window=True)
  assert e["why"] == "far"
  e = _answer(_placer(), monkeypatch, _try(v, 40, 4, 0.75, 0.0, 0.0), walk=12.0, bound_m=0.8, window=True)
  assert e["why"] == "ok"


def test_a_picture_queried_and_laid_lays_its_view_where_the_query_put_the_camera(monkeypatch):
  pl = _placer()
  monkeypatch.setattr(pl.memory, "place", lambda g, lens, at, z, pitch, before=math.inf: (best, "ok", [best]))
  best = _try(_view(0.0, 0.0, 0.0), 40, 4, 0.3, -0.2, 1.0)
  laid = []
  monkeypatch.setattr(V, "lay", lambda L, R, lens, Rwc, pwc, t, walked, anchor=0.0: laid.append(pwc) or _view(0, 0, 0))
  pl.asked = ("both", 0.0, 0, 0)
  e = pl.got({"L": np.zeros((4, 4, 3), np.uint8), "R": np.zeros((4, 4, 3), np.uint8)}, _seen(walk=60.0))
  assert e["move"] == pytest.approx([0.3, -0.2]) and laid[0] == pytest.approx([0.3, -0.2, 1.4])


def test_the_views_near_a_camera_are_the_ones_each_view_says_and_a_fix_reads_them_afresh():
  mem = V.Memory()
  mem.views += [_view(0.0, 0.0, 0.0), _view(1.0, 0.0, 0.0), _view(0.2, 0.0, 179.0), _view(0.2, 0.0, -179.0)]
  rng = np.random.default_rng(7)
  mem.views += [_view(*rng.uniform(-4, 4, 2), rng.uniform(-180, 180)) for _ in range(300)]
  ats = [(0.1, 0.0, 0.0), (0.9, 0.1, math.radians(15.0)), (0.2, 0.0, math.pi), (3.0, 0.0, 0.0)]
  ats += [(*rng.uniform(-4, 4, 2), rng.uniform(-math.pi, math.pi)) for _ in range(300)]
  for at in ats:
    assert mem.wants(at) == (not any(V.near(at, v.at, V.NODE_M, V.NODE_DEG) for v in mem.views))
    assert mem.candidates(at) == [v for v in mem.views if V.near(at, v.at, V.LOCAL_M, V.LOCAL_DEG)]
  mem = V.Memory()
  mem.views += [_view(0.0, 0.0, 0.0), _view(1.0, 0.0, 0.0)]
  pl = _placer()
  pl.memory = mem
  pl.walk, pl.fixed_walk = 2.0, 0.0
  for v in mem.views:
    v.walked = 2.0
  assert mem.wants((5.1, 0.0, 0.0))            # ...read once, cached
  pl.fixed((0.0, 0.0, 0.0), (5.0, 0.0, 0.0))
  assert not mem.wants((5.1, 0.0, 0.0)) and mem.wants((0.1, 0.0, 0.0))


def test_it_lays_where_no_view_is_and_queries_every_query_m_where_views_are():
  pl = _placer(V.Plan(query_m=2.0, gain_m=0.0))
  assert pl.want((0.0, 0.0, 0.0)) == "lay"
  pl.memory.views.append(_view(0.0, 0.0, 0.0))
  assert pl.want((0.0, 0.0, 0.0)) == "query"             # due from the start
  pl.next_query = 2.0
  assert pl.want((0.1, 0.0, 0.0)) is None
  pl.walk = 2.0
  assert pl.want((0.6, 0.0, 0.0)) == "both"              # a pair: its left re-placed, then laid
  assert pl.ask("both", 1.0, 0) == (("L", "R"), (728, 544))
  assert pl.want((0.6, 0.0, 0.0)) is None                 # one ask at a time
  pl.drop()
  assert pl.ask("query", 1.0, 0) == (("L",), (728, 544)) and pl.counts["pictures"] == 3


def test_it_re_places_only_against_a_view_anchored_gain_m_nearer_a_placing_and_asks_for_none_till_one_is(monkeypatch):
  pl = _placer(V.Plan(query_m=1.0))
  assert pl.plan.gain_m == V.GAIN_M == 10.0
  pl.memory.views.append(_view(0.0, 0.0, 0.0, walked=1.0, anchor=5.0))
  pl.walk = 14.9                                          # anchor 14.9: the view only 9.9 m nearer a placing
  assert pl.want((0.0, 0.0, 0.0)) is None                 # ...no picture asked
  pl.walk = 15.0
  assert pl.want((0.0, 0.0, 0.0)) == "query"              # ...10 m nearer: asked
  pl.memory.views.append(_view(0.1, 0.0, 0.0, walked=14.0, anchor=14.0))
  assert pl.memory.candidates((0.0, 0.0, 0.0), 5.0) == pl.memory.views[:1]
  # ...and a delivered picture is matched only against views that much better than the anchor at its capture
  asked = {}
  monkeypatch.setattr(V, "grey", lambda img, rng: img)
  monkeypatch.setattr(pl.memory, "place", lambda g, lens, at, z, pitch, below=math.inf:
                      (asked.setdefault("below", below), (None, "none", []))[1])
  pl.asked = ("query", 0.0, 0, 0)
  e = pl.got({"L": np.zeros((4, 4, 3), np.uint8)}, _seen(walk=12.5))
  assert asked["below"] == 2.5 and e["anchorM"] == 12.5


def test_an_accepted_re_placing_anchors_the_belief_at_its_view_and_a_lay_says_its_own(monkeypatch):
  pl = _placer()
  best = _try(_view(0.0, 0.0, 0.0, walked=2.0, anchor=3.0), 40, 4, 0.1, 0.0, 0.0)
  monkeypatch.setattr(pl.memory, "place", lambda g, lens, at, z, pitch, below=math.inf: (best, "ok", [best]))
  monkeypatch.setattr(V, "lay", lambda L, R, lens, Rwc, pwc, t, walked, anchor=0.0: _view(0, 0, 0, walked, 7, anchor))
  pl.walk = 20.5
  pl.asked = ("both", 0.0, 0, 0)
  e = pl.got({"L": np.zeros((4, 4, 3), np.uint8), "R": np.zeros((4, 4, 3), np.uint8)}, _seen(walk=20.0))
  assert e["anchorM"] == 20.0 and e["viewAnchorM"] == 3.0
  assert pl.anchor_m == pytest.approx(3.5)                # the view's, and the walk since the capture
  assert e["laidAnchorM"] == 3.0 and pl.memory.views[-1].anchor == 3.0


def test_a_fall_unanchors_it_till_something_places_it_and_no_view_is_laid_meanwhile(monkeypatch):
  pl = _placer()
  pl.walk = 7.0
  assert pl.anchor_m == 7.0 and pl.want((0.0, 0.0, 0.0)) == "lay"
  pl.unanchor()
  assert pl.anchor_m == math.inf
  assert pl.want((0.0, 0.0, 0.0)) is None                 # nothing laid at a belief nothing placed
  pl.memory.views.append(_view(0.0, 0.0, 0.0, walked=6.0, anchor=6.0))
  assert pl.want((0.0, 0.0, 0.0)) == "query"              # ...and any view near may place it
  pl.walk = 9.0
  pl.placed_again()                                       # the walls' window placed it: as good as at the fall
  assert pl.anchor_m == 9.0
  pl.unanchor()
  pl.put_right()                                           # a stand-up, a fix
  assert pl.anchor_m == 0.0
  pl.unanchor()                                           # ...nor laid from a picture delivered meanwhile
  monkeypatch.setattr(V, "grey", lambda img, rng: img)
  monkeypatch.setattr(V, "lay", lambda *a, **k: _view(0, 0, 0))
  pl.asked = ("lay", 0.0, 0, 0)
  e = pl.got({"L": np.zeros((4, 4, 3), np.uint8), "R": np.zeros((4, 4, 3), np.uint8)}, _seen(walk=9.0))
  assert len(pl.memory.views) == 1 and "laid" not in e
  first = _placer(V.Plan(gain_m=0.0))                     # C75's first rule lays at any belief, takes any view
  first.unanchor()
  assert first.want((5.0, 0.0, 0.0)) == "lay"
  first.put_right()
  first.memory.views.append(_view(5.0, 0.0, 0.0, anchor=50.0))
  assert first.want((5.0, 0.0, 0.0)) == "query"


def test_a_fall_it_lay_unplaced_at_is_never_placed_back_to_an_earlier_falls_anchor():
  pl = _placer()
  pl.walk = 3.0
  pl.unanchor()                                           # fall 1 at anchor 3: its window closes bound
  pl.walk = 6.0
  pl.unanchor()                                           # fall 2, the belief still unplaced
  pl.walk = 8.0
  pl.placed_again()                                       # ...placed onto a map laid since, at that belief
  assert pl.anchor_m == math.inf


def test_a_fall_inside_a_falls_open_window_is_placed_back_to_that_falls_anchor():
  pl = _placer()
  pl.walk = 3.0
  pl.put_right()
  pl.walk = 6.0
  pl.unanchor()                                           # a fall at anchor 3 ...
  pl.walk = 7.0
  pl.unanchor(placing=True)                               # ...and one inside its window, which laid nothing in
  pl.walk = 8.0
  pl.placed_again()
  assert pl.anchor_m == 5.0 and pl.fixed_walk == 3.0


def test_a_view_kept_from_being_laid_by_a_far_worse_one_near_is_said_once_a_node():
  pl = _placer()
  pl.memory.views.append(_view(0.0, 0.0, 0.0, walked=30.0, anchor=30.0))
  pl.walk = 40.0
  pl.put_right()                                          # anchor 0: the view near 30 m worse
  assert pl.want((0.1, 0.0, 0.0)) is None                 # ...nothing laid, nothing asked
  row = pl.blocked((0.1, 0.0, 0.0))
  assert row["kind"] == "blocked" and (row["anchorM"], row["viewAnchorM"]) == (0.0, 30.0)
  assert pl.blocked((0.1, 0.0, 0.0)) is None              # ...once a NODE_M walked
  pl.walk += V.NODE_M
  assert pl.blocked((0.1, 0.0, 0.0)) is not None
  pl.walk += 25.0                                         # anchor 25.5: no GAIN_M worse
  assert pl.blocked((0.1, 0.0, 0.0)) is None
  assert pl.blocked((3.0, 0.0, 0.0)) is None              # none near: it lays
  assert _placer(V.Plan(gain_m=0.0)).blocked((0.0, 0.0, 0.0)) is None


def test_a_jump_of_the_belief_is_never_walked_and_counted():
  pl = _placer()
  for x in np.arange(0.0, 1.0, 0.001):
    pl.walked(float(x), 0.0)
  pl.walked(3.0, 0.0)
  pl.walked(3.001, 0.0)
  assert pl.walk == pytest.approx(1.0, abs=2e-3) and pl.jumps == 1


def test_a_fix_moves_the_views_since_the_last_fix_by_their_share_of_the_walk():
  pl = _placer()
  pl.memory.views = [_view(0.0, 0.0, 0.0, walked=1.0, anchor=9.0), _view(5.0, 0.0, 0.0, walked=5.0, anchor=3.0),
                     _view(10.0, 0.0, 0.0, walked=10.0, anchor=8.0)]
  pl.fixed_walk, pl.walk = 2.0, 10.0
  before, after = (10.0, 0.0, 0.0), (10.0, 0.8, math.radians(2.0))
  assert pl.fixed(before, after) == 2
  first, mid, last = pl.memory.views
  assert first.p[:2] == pytest.approx([0.0, 0.0])                 # laid before the last fix: as laid
  assert last.p[:2] == pytest.approx([10.0, 0.8])                  # laid here: the whole move
  w = (5.0 - 2.0) / 8.0
  c, s = math.cos(w * math.radians(2.0)), math.sin(w * math.radians(2.0))
  assert mid.p[:2] == pytest.approx([10.0 + c * -5.0, s * -5.0 + w * 0.8])
  assert V.planar(mid.R, mid.p)[2] == pytest.approx(w * math.radians(2.0))
  assert pl.fixed_walk == 10.0
  # ...each as good now as its walk to the nearer fix; the belief made right
  assert [v.anchor for v in pl.memory.views] == [9.0, 3.0, 0.0] and pl.anchor_m == 0.0
  assert pl.memory.candidates((10.0, 0.8, 0.0), 0.0) == [last]


def _fix_after(pl, walk=10.0):
  """A fix at `walk` that moves the belief 0.8 m to its left: each view's
  move and anchor after it."""
  pl.walk = walk
  pl.fixed((walk, 0.0, 0.0), (walk, 0.8, 0.0))
  return [(round(float(v.p[1]), 4), v.anchor) for v in pl.memory.views]


# ...the fix's share and its walk back bound a view only along unbroken dead
# reckoning: laid before a stand-up, a re-placing or a fall, a view keeps its own

def test_a_stand_up_begins_the_fixs_spread_afresh():
  pl = _placer()
  pl.memory.views = [_view(8.0, 0.0, 0.0, walked=8.0, anchor=8.0)]
  pl.walk = 9.0
  pl.put_right()                                          # a stand-up, put right at its start
  pl.memory.views.append(_view(1.0, 0.0, 0.0, walked=9.5, anchor=0.5))
  assert _fix_after(pl) == [(0.0, 8.0), (0.4, 0.5)]


def test_an_accepted_re_placing_begins_the_fixs_spread_afresh(monkeypatch):
  pl = _placer()
  pl.memory.views = [_view(8.0, 0.0, 0.0, walked=8.0, anchor=8.0)]
  best = _try(_view(0.0, 0.0, 0.0, walked=1.0, anchor=1.0), 40, 4, 0.01, 0.0, 0.0)
  monkeypatch.setattr(pl.memory, "place", lambda g, lens, at, z, pitch, below=math.inf: (best, "ok", [best]))
  monkeypatch.setattr(V, "grey", lambda img, rng: img)
  pl.walk = 9.5
  pl.asked = ("query", 0.0, 0, 0)
  assert "move" in pl.got({"L": np.zeros((4, 4, 3), np.uint8)}, _seen(walk=9.0))
  assert pl.fixed_walk == 9.0                             # ...from the capture
  assert _fix_after(pl) == [(0.0, 8.0)]


def test_a_fall_begins_the_fixs_spread_afresh():
  pl = _placer()
  pl.memory.views = [_view(8.0, 0.0, 0.0, walked=8.0, anchor=8.0)]
  pl.walk = 9.0
  pl.unanchor()                                           # a fall no window places
  assert _fix_after(pl) == [(0.0, 8.0)]


def test_a_window_that_places_it_after_a_fall_puts_the_fixs_spread_back():
  pl = _placer()
  pl.memory.views = [_view(8.0, 0.0, 0.0, walked=8.0, anchor=8.0)]
  pl.walk = 9.0
  pl.unanchor()
  pl.placed_again()                                       # onto the map laid before the fall
  assert _fix_after(pl) == [(0.64, 2.0)]
  pl.memory.views = [_view(18.0, 0.0, 0.0, walked=18.0, anchor=8.0)]
  pl.walk = 19.0
  pl.unanchor()
  pl.walk = 19.5
  pl.unanchor()                                           # ...never after a fall it lay unplaced at
  pl.placed_again()
  assert _fix_after(pl, 20.0) == [(0.0, 8.0)]


def test_the_views_ride_a_restart_and_a_true_death_forgets_them():
  pl = _placer()
  pl.memory.views = [_view(1.0, 2.0, 30.0, walked=3.0, n=12), _view(4.0, 5.0, -60.0, walked=7.0, n=9)]
  pl.walk, pl.next_query, pl.fixed_walk, pl.jumps, pl.next_blocked = 7.5, 8.0, 2.0, 3, 7.75
  pl.memory.views[1].anchor = 4.25
  pl.anchor_at, pl.fall_anchor_at, pl.fall_fixed_walk = 1.5, 0.5, 0.25
  pl.asked, pl.seen = ("query", 4.0, 1, 3), {4.0: _seen(1.0, 2.0)}
  pl.rng.random(5)
  state, arrays = pl.kept_state()
  back = _placer()
  back.restore_kept(state, {k: np.array(v) for k, v in arrays.items()})
  assert (back.walk, back.next_query, back.fixed_walk, back.jumps, back.asked) == (7.5, 8.0, 2.0, 3, pl.asked)
  assert back.next_blocked == 7.75
  assert back.rng.random() == pl.rng.random()
  for a, b in zip(pl.memory.views, back.memory.views, strict=True):
    for f in ("uv", "des", "X", "R", "p"):
      assert np.array_equal(getattr(a, f), getattr(b, f))
    assert (a.walked, a.anchor) == (b.walked, b.anchor)
  assert (back.anchor_at, back.fall_anchor_at, back.fall_fixed_walk) == (1.5, 0.5, 0.25)
  assert back.seen[4.0].p == pytest.approx(pl.seen[4.0].p)
  pl.unanchor()
  state, arrays = pl.kept_state()
  back.restore_kept(state, {k: np.array(v) for k, v in arrays.items()})
  assert back.anchor_m == math.inf and back.fall_anchor_at == 1.5
  assert (back.fixed_walk, back.fall_fixed_walk) == (7.5, 2.0)
  # ...and from a save before the spread's start was kept with a fall's anchor:
  # put back at that save's own start, which a fall did not cut then
  del state["fallFixedWalk"]
  state["fixedWalk"] = 2.0
  back.restore_kept(state, {k: np.array(v) for k, v in arrays.items()})
  back.placed_again()
  assert back.fixed_walk == 2.0 and back.anchor_m == 6.0
  back.forget()
  assert back.memory.views == [] and back.walk == 0.0 and back.anchor_m == 0.0


# ---- a lay and a re-placing on drawn pictures ------------------------------

def _texture(seed, n=256):
  rng = np.random.default_rng(seed)
  t = rng.random((n, n))
  f = np.fft.fft2(t) * np.exp(-((np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None] ** 2) * 900))
  t = np.real(np.fft.ifft2(f))
  return (t - t.min()) / (t.max() - t.min()) * 230 + 10


#: The room: (a point, the normal, the texture's two axes, its texture, metres a texel).
ROOM = [(np.array([3.5, 0, 0]), np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), _texture(1), 0.01),
        (np.array([0, 1.8, 0]), np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), _texture(2), 0.01),
        (np.array([0, -1.8, 0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), _texture(3), 0.01),
        (np.array([0, 0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), _texture(4), 0.01)]


def _draw(R, p, lens):
  v, u = np.mgrid[0:lens.height, 0:lens.width]
  d = np.stack([(u - lens.cx) / lens.fx, (v - lens.cy) / lens.fy, np.ones(u.shape)], -1) @ R.T
  img, near = np.zeros(u.shape), np.full(u.shape, np.inf)
  for p0, n, ua, va, tex, m in ROOM:
    den = d @ n
    t = np.where(np.abs(den) > 1e-9, ((p0 - p) @ n) / np.where(np.abs(den) > 1e-9, den, 1), np.inf)
    hit = p + t[..., None] * d
    s, r = ((hit - p0) @ ua) / m, ((hit - p0) @ va) / m
    s0, r0 = np.floor(s), np.floor(r)
    fs, fr = s - s0, r - r0
    k = tex.shape[0]
    i0, j0 = r0.astype(int) % k, s0.astype(int) % k
    val = ((1 - fs) * (1 - fr) * tex[i0, j0] + fs * (1 - fr) * tex[i0, (j0 + 1) % k]
           + (1 - fs) * fr * tex[(i0 + 1) % k, j0] + fs * fr * tex[(i0 + 1) % k, (j0 + 1) % k])
    take = (t > 0) & (t < near)
    img[take], near[take] = val[take], t[take]
  return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _camera(x, y, heading_deg, z=1.4, pitch_deg=17.0):
  a, p = math.radians(heading_deg), math.radians(pitch_deg)
  fwd = [math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)]
  up = [math.cos(a) * math.sin(p), math.sin(a) * math.sin(p), math.cos(p)]
  return V.cam_R(fwd, up), np.array([x, y, z])


def test_a_picture_taken_a_step_on_is_re_placed_where_it_was_taken_and_a_held_heading_off_refuses_it():
  lens = V.Lens.of(55.07, 364, 272, 0.07)
  R, p = _camera(0.0, 0.0, 0.0)
  L, Rimg = _draw(R, p, lens), _draw(R, p + R[:, 0] * 0.07, lens)
  mem = V.Memory()
  mem.views.append(V.lay(L, Rimg, lens, R, p, 0.0, 0.0))
  assert len(mem.views[0].X) > 100
  Rq, pq = _camera(0.3, 0.1, 4.0)
  q = _draw(Rq, pq, lens)
  # ...searched about a belief 0.2 m and 1 deg off where it stood
  best, why, _ = mem.place(q, lens, (0.5, 0.1, math.radians(5.0)), 1.4, 17.0)
  assert why == "ok"
  assert np.linalg.norm(best.p - pq) < 0.02
  assert V.rot_deg(best.R.T @ Rq) < 0.3
  pl = _placer(V.Plan(size=(364, 272), gain_m=0.0))
  pl.memory = mem
  for belief_deg, verdict in ((4.5, "ok"), (4.0 - V.TURN_MAX_DEG - 1.0, "turned")):
    seen = V.Seen(*_camera(0.5, 0.1, belief_deg), (0.5, 0.1, 0.0), 0.0)
    pl.asked = ("query", 0.0, 0, 0)
    e = pl.got({"L": np.repeat(q[..., None], 3, axis=2)}, seen)
    assert e["why"] == verdict, e


# ---- the mission's wiring --------------------------------------------------

@pytest.fixture
def camera_head(monkeypatch):
  from pluggybot.body import body_for
  from pluggybot.humanoid.mission import HumanoidMission
  monkeypatch.setattr(HumanoidMission, "view_plan", V.Plan(size=(364, 272)))
  m = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for("cameras")))
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  mujoco.mj_forward(m, d)
  body = body_for(m, d, sensors="cameras", eye=eye_frames.EyeSpec("http://127.0.0.1:9", "humanoid", profile="asked"))
  yield body
  body.close()


def test_the_views_are_off_unless_switched_on_and_need_the_camera_head_and_an_asked_eye(monkeypatch):
  from pluggybot.body import body_for
  from pluggybot.humanoid.mission import HumanoidMission
  assert HumanoidMission.view_plan is None
  m = mujoco.MjModel.from_xml_string(hm.body_xml(hm.spec_for("cameras")))
  d = mujoco.MjData(m)
  body = body_for(m, d, sensors="cameras")
  assert body.mission.placer is None
  body.close()
  monkeypatch.setattr(HumanoidMission, "view_plan", V.Plan())
  for eye in (None, eye_frames.EyeSpec("http://127.0.0.1:9", "humanoid", profile="bench")):
    with pytest.raises(ValueError, match="remembered views"):
      body_for(m, d, sensors="cameras", eye=eye)


def test_it_believes_its_camera_where_its_mount_waist_imu_and_legs_put_it(camera_head):
  mi = camera_head.mission
  mi._set_pose(*mi.true_pose())
  seen = mi._camera_seen()
  m, d = mi.model, mi.data
  cam = m.camera(mi.handle.el("nav_eye")).id
  Rt = d.cam_xmat[cam].reshape(3, 3)
  assert seen.p == pytest.approx(d.cam_xpos[cam], abs=0.01)
  assert V.rot_deg(seen.R.T @ V.cam_R(-Rt[:, 2], Rt[:, 1])) < 0.5


def test_it_levels_its_camera_by_what_its_imu_says(camera_head, monkeypatch):
  mi = camera_head.mission
  upright = mi._camera_seen()
  a = math.radians(6.0)
  tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
  monkeypatch.setattr(mi.stand.trunk.attitude, "level", lambda: tilt)
  assert V.rot_deg(mi._camera_seen().R.T @ upright.R) == pytest.approx(6.0, abs=0.1)


def test_an_accepted_re_placing_moves_the_belief_not_its_heading_and_says_so(camera_head, monkeypatch):
  mi = camera_head.mission
  x, y, th = mi.pose
  mi.placing = types.SimpleNamespace(half_m=0.4, fixed=[])
  closed = []
  monkeypatch.setattr(mi, "_close_placing", closed.append)
  monkeypatch.setattr(mi.placer, "got", lambda images, seen, bound, window=False: {
    "kind": "query", "why": "ok", "n": 40, "cells": 5, "moveM": 0.25, "move": [0.2, -0.15]})
  mi._views_got(eye_frames.Frames(t=0.5, images={}, renderer="fake"), _seen())
  assert mi.pose == pytest.approx((x + 0.2, y - 0.15, th))
  ev = mi.belief_events[-1]
  assert ev["why"] == "relocated" and ev["by"] == "views" and ev["inliers"] == 40
  assert closed == ["views"] and mi.views_log[-1]["accepted"]


def test_only_an_open_placing_window_lifts_the_legs_drift_bound(camera_head, monkeypatch):
  mi = camera_head.mission
  asked = []
  monkeypatch.setattr(mi.placer, "got", lambda images, seen, bound, window=False:
                      asked.append((bound, window)) or {"kind": "query", "why": "far"})
  frames = eye_frames.Frames(t=0.5, images={}, renderer="fake")
  mi.placing = types.SimpleNamespace(half_m=0.8, fixed=[])
  mi._views_got(frames, _seen())
  mi.placing = None
  mi._views_got(frames, _seen())
  assert asked == [(0.8, True), (V.MOVE_MAX_M, False)]


def test_an_ask_whose_pose_is_gone_is_dropped_and_moves_nothing(camera_head, monkeypatch):
  mi = camera_head.mission
  pl = mi.placer
  monkeypatch.setattr(pl, "got", lambda *a, **k: pytest.fail("a stale picture was placed"))
  frames = eye_frames.Frames(t=0.25, images={}, renderer="fake")
  monkeypatch.setattr(mi.eye, "frames", lambda prefix="": frames)
  for spoil in ("falls", "jumps"):
    pl.asked, pl.seen = ("query", 0.25, mi.falls, pl.jumps), {0.25: _seen()}
    if spoil == "falls":
      mi.falls += 1
    else:
      pl.jumps += 1
    before = mi.pose
    mi._views_step()
    assert mi.views_log[-1]["why"] == "dropped" and mi.pose == before


def test_a_station_fix_moves_the_views_and_only_a_true_death_forgets_them(camera_head, monkeypatch):
  body, mi = camera_head, camera_head.mission
  calls = []
  monkeypatch.setattr(mi, "views_fixed", lambda before, after: calls.append((before, after)))
  x, y, th = mi.pose
  # ...the station commissioned where the first look sees it
  station = types.SimpleNamespace(yaw=th, to_world=lambda lx, ly: (lx + x - 1.0, ly + y - 0.5))
  monkeypatch.setattr(type(body), "_station", property(lambda self: station))
  mi.placer.memory.views.append(_view(0, 0, 0))
  # ...a look that agrees: the views stand; one that moves the belief (and drops the map): they move with it
  body._fix_at(types.SimpleNamespace(x=x - 1.0, y=y - 0.5, yaw=th))
  body._fix_at(types.SimpleNamespace(x=x - 1.3, y=y - 0.5, yaw=th))
  assert calls[0][0] == calls[0][1] == pytest.approx((x, y, th))
  assert calls[1][0] == pytest.approx((x, y, th)) and calls[1][1] == pytest.approx((x + 0.3, y, th))
  mi.placer.memory.views.append(_view(0, 0, 0))
  mi.placer.walk, mi.placer.anchor_at = 30.0, 4.0
  body.forget_world()                                     # ...a stand-up: kept, and none matched till it walks GAIN_M
  assert mi.placer.memory.views and mi.placer.anchor_m == 0.0
  body.forget_world(new_robot=True)
  assert not mi.placer.memory.views


def test_a_fall_unanchors_the_belief_and_the_walls_placing_it_puts_back_its_anchor(camera_head):
  mi = camera_head.mission
  mi.placer.walk, mi.placer.anchor_at = 12.0, 2.0
  mi._fell()
  assert mi.placer.anchor_m == math.inf
  mi.placer.walk = 13.0
  mi.placing = types.SimpleNamespace(add=lambda pts: None, due=lambda t: False, fixed=[1, 2], half_m=0.5,
                                     ends=lambda t, w: False)
  mi._placing_step(np.zeros((0, 3)))
  assert mi.placing is None and mi.placer.anchor_m == 11.0
  # ...and a fall inside a fall's open window keeps that fall's anchor
  mi._fell()
  mi.placing = types.SimpleNamespace(fixed=[])
  mi._fell()
  assert mi.placer.fall_anchor_at == 2.0


def test_a_view_kept_from_being_laid_is_said_in_the_views_log(camera_head):
  mi = camera_head.mission
  seen = mi._camera_seen()
  at = V.planar(seen.R, seen.p)
  mi.placer.memory.views.append(_view(at[0], at[1], math.degrees(at[2]), walked=30.0, anchor=30.0))
  mi._views_step()
  assert mi.views_log[-1]["kind"] == "blocked" and mi.views_log[-1]["viewAnchorM"] == 30.0
  assert mi.placer.asked is None


def test_up_from_a_fall_a_picture_is_re_placed_at_once(camera_head):
  mi = camera_head.mission
  mi.placer.walk, mi.placer.next_query = 3.0, 9.0
  mi._open_placing()
  assert mi.placer.next_query == 3.0


def test_the_views_ride_the_missions_restart(camera_head):
  mi = camera_head.mission
  mi.placer.memory.views.append(_view(1.0, 2.0, 30.0, walked=3.0, n=12))
  state, arrays = mi.kept_state()
  assert state["views"]["walk"] == mi.placer.walk and list(arrays["viewsN"]) == [12]
