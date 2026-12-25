"""#817's closed-loop probe (`scripts/visual_route.py`): the makers' loop as
the probe runs it (the window, the placing, the law that steers), how a
route's views are kept and judged fair, its starts, how a trial is measured
and judged against the plan's bars, and the arms' routines on a fake
mission. No sim, no house: every rule pinned by a direct call."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import visual_route as vr  # noqa: E402

# ---- the makers' loop ----------------------------------------------------


def test_the_window_runs_four_views_back_and_five_on_cut_off_at_the_first_and_the_goal():
  # navigate.py: start = max(closest - radius, 0), end = min(closest + radius + 1, goal), both searched
  assert vr.window(0, 20) == (0, 5)
  assert vr.window(7, 20) == (3, 12)
  assert vr.window(17, 20) == (13, 20)


def test_a_view_more_than_three_steps_off_is_steered_for_and_one_nearer_hands_on_to_the_next():
  assert vr.localize([5.0, 4.0, 6.0], lo=2, goal=10) == (1, 3)       # far: steer for it, placed at it
  assert vr.localize([5.0, 2.0, 6.0], lo=2, goal=10) == (2, 4)       # near: the next
  assert vr.localize([5.0, 3.0, 6.0], lo=2, goal=10) == (2, 4)       # exactly 3 is near (`>`, not `>=`)
  assert vr.localize([5.0, 6.0, 1.0], lo=8, goal=10) == (2, 10)      # the last: no view past it


def test_a_path_is_put_in_metres_by_the_top_speed_over_the_rate():
  assert np.allclose(vr.scaled([3.0, 1.0, 0.6, 0.8]), [0.3, 0.1, 0.6, 0.8])   # 0.4 m/s over 4 a second


def test_the_makers_law_steers_by_the_arctangent_and_a_point_behind_turns_the_robot_the_wrong_way():
  v, w = vr.pd([0.05, 0.005, 1.0, 0.0])
  assert v == pytest.approx(0.2) and w == pytest.approx(math.atan(0.1) / vr.DECIDE_S)
  assert vr.pd([1.0, 0.0, 1.0, 0.0]) == (vr.MAX_V, 0.0)              # the speed clipped to the top
  assert vr.pd([1.0, 1.0, 1.0, 0.0])[1] == pytest.approx(vr.MAX_W)   # ...and the turn
  v, w = vr.pd([-0.1, 0.05, 1.0, 0.0])                               # behind, to the LEFT:
  assert v == 0.0 and w < 0                                          # arctan, never atan2, turns right
  assert vr.pd([0.0, 0.05, 1.0, 0.0]) == (0.0, vr.MAX_W)             # square to the side
  v, w = vr.pd([0.0, 0.0, math.cos(0.1), math.sin(0.1)])             # here: turn to its heading
  assert v == 0.0 and w == pytest.approx(0.1 / vr.DECIDE_S)


# ---- a route, remembered and judged fair ---------------------------------


def test_views_are_kept_by_a_straight_line_or_a_turn_never_by_the_path_walked():
  ahead = [(0.03 * i, 0.0, 0.0) for i in range(41)]                  # 1.2 m on
  turn = [(1.2, 0.0, math.radians(7 * i)) for i in range(1, 14)]     # then 91 deg on the spot
  poses = np.array(ahead + turn)
  rows = vr.kept(poses)
  assert [round(poses[i, 0], 2) for i in rows[:3]] == [0.0, 0.51, 1.02]
  assert [round(math.degrees(poses[i, 2])) for i in rows[3:]] == [35, 70, 91]   # the last: the walk's end
  # a pelvis swaying 3 cm as it turns on the spot walks 1.2 m and goes nowhere: by the path
  # walked, stage 1's views bunched there
  sway = np.array([(0.03 * (i % 2), 0.0, 0.0) for i in range(41)])
  assert vr.kept(sway) == [0, 40]


def _line(n, step=0.5):
  """Views every `step` along x, facing +x, a walk sampled every cm."""
  xy = np.array([(step * i, 0.0) for i in range(n)])
  walk = np.array([(0.01 * i, 0.0) for i in range(int(round(step * (n - 1) / 0.01)) + 1)])
  rows = [int(round(step * i / 0.01)) for i in range(n)]
  return xy, np.zeros(n), rows, walk


def test_a_straight_view_needs_nothing_and_one_near_the_end_has_arrived():
  xy, heading, rows, walk = _line(13)
  v = vr.view_verdicts(xy, heading, rows, walk, np.zeros((0, 2)), [{}] * 13, end=(6.0, 0.0))
  assert [r["why"] for r in v] == ["straight"] * 10 + ["at the end"] * 3
  assert all(r["fair"] for r in v)


def test_a_view_at_a_turn_needs_a_cue_shared_with_the_first_view_a_metre_on():
  # views every 0.5 m along x to (2, 0), then up +y: from (1.5, 0) the next view is 0.5 m off
  # dead ahead, the first a metre off 63 deg left
  xy = np.array([(0.5 * i, 0.0) for i in range(5)] + [(2.0, 0.5 * i) for i in range(1, 9)])
  heading = np.array([0.0] * 5 + [math.pi / 2] * 8)
  walk = np.concatenate([np.array([(0.01 * i, 0.0) for i in range(201)]),
                         np.array([(2.0, 0.01 * i) for i in range(1, 401)])])
  rows = [50 * i for i in range(5)] + [200 + 50 * i for i in range(1, 9)]
  cues = [{} for _ in range(13)]
  v = vr.view_verdicts(xy, heading, rows, walk, np.zeros((0, 2)), cues, end=(2.0, 4.0))
  assert v[3]["ahead"] == 6 and v[3]["bearingDeg"] == pytest.approx(63.4, abs=0.1)
  assert (v[3]["fair"], v[3]["why"]) == (False, "turn, no cue")
  cues[3], cues[6] = {"furniture_couch": 0.1}, {"furniture_couch": 0.05, "wall_x/flowers": 0.2}
  v = vr.view_verdicts(xy, heading, rows, walk, np.zeros((0, 2)), cues, end=(2.0, 4.0))
  assert (v[3]["fair"], v[3]["why"], v[3]["shared"]) == (True, "cue", ["furniture_couch"])


def test_a_view_passing_a_doorway_needs_that_doorway_or_a_thing_in_common():
  xy, heading, rows, walk = _line(13)
  door = "doorway(3.00,0.30)"
  middles = np.array([(3.0, 0.3)])                                  # 0.3 m off the walk at x = 3
  cues = [{} for _ in range(13)]
  v = vr.view_verdicts(xy, heading, rows, walk, middles, cues, end=(6.0, 0.0))
  assert v[0]["why"] == "straight" and (v[4]["fair"], v[4]["why"]) == (False, "doorway, no cue")
  cues[4], cues[6] = {door: 0.05}, {"doorway(9.00,9.00)": 0.3}        # another doorway is no cue
  assert not vr.view_verdicts(xy, heading, rows, walk, middles, cues, end=(6.0, 0.0))[4]["fair"]
  cues[6] = {door: 0.2}                                              # the same one is
  assert vr.view_verdicts(xy, heading, rows, walk, middles, cues, end=(6.0, 0.0))[4]["fair"]


def test_a_view_with_no_view_ahead_of_it_is_not_fair():
  xy, heading, rows, walk = _line(5)                                 # a walk ending 3 m short
  v = vr.view_verdicts(xy, heading, rows, walk, np.zeros((0, 2)), [{"x": 0.5}] * 5, end=(5.0, 0.0))
  assert (v[-1]["fair"], v[-1]["why"]) == (False, "no view ahead")


def test_a_picture_shares_a_doorway_by_the_pixels_seen_through_it():
  label = np.zeros((10, 10), np.uint16)
  label[:3] = 1                                                      # a couch on 30 %
  door = np.zeros((10, 10), bool)
  door[5, :5] = True                                                 # a doorway on 5 %
  faint = np.zeros((10, 10), bool)                                   # ...and one on none
  cues = vr.cues_of(label, [None, "furniture_couch"], {"doorway(1.00,2.00)": door, "doorway(3.00,4.00)": faint})
  assert cues == pytest.approx({"furniture_couch": 0.3, "doorway(1.00,2.00)": 0.05})


def test_a_memory_walk_is_the_routes_only_if_it_arrived_on_its_feet_through_its_doorways():
  mem = {"arrived": True, "fellT": None, "doorways": [{"name": "a"}, {"name": "b"}],
         "way": {"turns": [{"name": "a"}, {"name": "b"}]}}
  assert vr.walk_ok(mem)
  assert not vr.walk_ok(mem | {"doorways": [{"name": "b"}, {"name": "a"}]})
  assert not vr.walk_ok(mem | {"doorways": [{"name": "a"}]})
  assert not vr.walk_ok(mem | {"fellT": 3.0}) and not vr.walk_ok(mem | {"arrived": False})


def test_starts_fill_the_disc_by_its_area_and_every_arm_draws_the_same_ones():
  start = (1.0, 2.0, 30.0)
  rng = vr.start_rng("lab_from_lobby")
  draws = np.array([vr.draw_start(rng, start) for _ in range(4000)])
  r = np.hypot(draws[:, 0] - 1.0, draws[:, 1] - 2.0)
  assert r.max() <= vr.START_M and np.abs(draws[:, 2] - 30.0).max() <= vr.START_DEG
  assert abs(np.mean(r > vr.START_M / math.sqrt(2)) - 0.5) < 0.03   # half the area lies past R/sqrt(2)
  assert vr.draw_start(vr.start_rng("lab_from_lobby"), start) == pytest.approx(tuple(draws[0]))
  assert vr.draw_start(vr.start_rng("kitchen_from_hall"), start) != pytest.approx(tuple(draws[0]))


def test_a_start_is_fair_by_a_cue_it_shares_with_one_of_the_first_three_views():
  views = [{}, {}, {"furniture_bed": 0.2}, {"furniture_couch": 0.2}]
  assert vr.start_fair({"furniture_bed": 0.1}, views)
  assert not vr.start_fair({"furniture_couch": 0.1}, views)        # the fourth is too far on


def _turn():
  """Views every 0.5 m along x to (2, 0), then up +y to (2, 4): views 3 and 4
  need a cue shared with view 6, the first a metre on; the rest are straight
  or at the end."""
  xy = np.array([(0.5 * i, 0.0) for i in range(5)] + [(2.0, 0.5 * i) for i in range(1, 9)])
  heading = np.array([0.0] * 5 + [math.pi / 2] * 8)
  walk = np.concatenate([np.array([(0.01 * i, 0.0) for i in range(201)]),
                         np.array([(2.0, 0.01 * i) for i in range(1, 401)])])
  rows = [50 * i for i in range(5)] + [200 + 50 * i for i in range(1, 9)]
  return xy, heading, rows, walk


def test_by_the_next_rule_a_view_the_plans_check_fails_passes_by_a_cue_shared_with_the_very_next_view():
  xy, heading, rows, walk = _turn()
  cues = [{} for _ in range(13)]
  cues[3], cues[4] = {"furniture_couch": 0.1}, {"furniture_couch": 0.05}   # the next view, not the view ahead (6)

  def verdict(rule):
    return vr.view_verdicts(xy, heading, rows, walk, np.zeros((0, 2)), cues, end=(2.0, 4.0), rule=rule)[3]
  assert (verdict("plan")["fair"], verdict("plan")["why"]) == (False, "turn, no cue")
  v = verdict("next")
  assert (v["fair"], v["why"], v["shared"], v["ahead"]) == (True, "next view's cue", ["furniture_couch"], 6)
  cues[4] = {"furniture_bed": 0.2}                                   # nothing in common with the next either
  assert (verdict("next")["fair"], verdict("next")["why"]) == (False, "turn, no cue")


def test_a_runs_settings_are_the_plans_unless_its_folder_says_otherwise_and_nothing_unknown_passes(tmp_path):
  assert vr.settings(tmp_path) == {"rule": "plan", "lenses": ["nav", "wide"], "also": []}
  (tmp_path / "settings.json").write_text(json.dumps({"rule": "next", "lenses": ["wide"]}))
  assert vr.settings(tmp_path) == {"rule": "next", "lenses": ["wide"], "also": []}
  (tmp_path / "settings.json").write_text(json.dumps({"rule": "next", "lenses": ["wide"], "also": ["nav"]}))
  assert vr.settings(tmp_path)["also"] == ["nav"]
  for bad in ({"rule": "chain"}, {"lenses": ["fisheye"]}, {"lenses": []}, {"rule": "next", "arms": ["gnm_nav"]},
              {"lenses": ["wide"], "also": ["fisheye"]}, {"lenses": ["wide"], "also": ["wide"]}, {"also": ["nav"]}):
    (tmp_path / "settings.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
      vr.settings(tmp_path)


def test_a_route_and_its_starts_are_fair_by_the_settings_rule_and_lenses_alone_and_only_on_the_routes_walk():
  xy, heading, rows, walk = _turn()
  memory = {"views": [{"pose": [x, y, h], "row": r} for (x, y), h, r in zip(xy, heading, rows)],
            "allDoorways": [], "end": (2.0, 4.0), "arrived": True, "fellT": None, "doorways": [], "way": {"turns": []}}
  wide = [{} for _ in range(13)]
  wide[3] = wide[4] = {"furniture_couch": 0.1}
  wide[6] = {"furniture_couch": 0.05}
  nav = [{} for _ in range(13)]
  nav[3] = nav[4] = nav[5] = {"furniture_bed": 0.1}                  # the robot's camera: each next view, never view 6
  cues = {"nav": nav, "wide": wide}
  verdicts, ok = vr.judged(memory, cues, walk, vr.PLAN_SETTINGS)
  assert not ok and not verdicts["nav"][3]["fair"] and verdicts["wide"][3]["fair"]
  assert vr.judged(memory, cues, walk, {"rule": "plan", "lenses": ["wide"]})[1]
  assert vr.judged(memory, cues, walk, {"rule": "next", "lenses": ["nav", "wide"]})[1]
  assert not vr.judged(memory | {"fellT": 3.0}, cues, walk, {"rule": "plan", "lenses": ["wide"]})[1]
  start = {"nav": {"fair": False}, "wide": {"fair": True}}
  assert vr.start_ok(start, ["wide"]) and not vr.start_ok(start, ["nav", "wide"])


def test_the_starts_are_the_first_five_draws_on_free_floor_and_fair_through_the_lenses_needed():
  fair, unfair = {"fair": True}, {"fair": False}
  draws = ([{"free": False}, {"free": True, "fair": {"wide": unfair, "nav": fair}}]
           + [{"free": True, "fair": {"wide": fair, "nav": fair if i % 2 else unfair}, "i": i} for i in range(8)])
  assert [row["i"] for row in vr.chosen_starts(draws, ["wide"])] == [0, 1, 2, 3, 4]
  assert [row["i"] for row in vr.chosen_starts(draws, ["wide", "nav"])] == [1, 3, 5, 7]   # too few


def test_a_route_flies_an_also_lens_only_if_its_every_view_and_every_start_chosen_is_fair_through_it():
  s = {"rule": "next", "lenses": ["wide"], "also": ["nav"]}
  fair, unfair = {"fair": True}, {"fair": False}
  verdicts = {"wide": [fair] * 3, "nav": [fair] * 3}
  chosen = [{"fair": {"wide": fair, "nav": fair}}] * vr.STARTS
  assert vr.route_lenses(verdicts, chosen, s) == ["wide", "nav"]
  assert vr.route_lenses(verdicts | {"nav": [fair, unfair, fair]}, chosen, s) == ["wide"]             # a view
  assert vr.route_lenses(verdicts, chosen[1:] + [{"fair": {"wide": fair, "nav": unfair}}], s) == ["wide"]  # a start
  assert vr.route_lenses(verdicts, chosen, vr.PLAN_SETTINGS) == ["nav", "wide"]


def test_a_model_arm_flies_only_through_a_lens_its_routes_were_judged_fair_through():
  wide = {"rule": "next", "lenses": ["wide"], "also": []}
  assert vr.arms_for(None, wide) == ["navigator", "replay", "gnm_wide", "vint_wide", "gnm_wide_end"]
  assert vr.arms_for(["vint_wide", "navigator"], wide) == ["navigator", "vint_wide"]     # in the table's order
  with pytest.raises(SystemExit):
    vr.arms_for(["navigator", "gnm_nav"], wide)
  assert vr.arms_for(None, vr.PLAN_SETTINGS) == list(vr.ARMS)
  also = wide | {"also": ["nav"]}
  assert vr.arms_for(None, also) == list(vr.ARMS) and vr.arms_for(["gnm_nav"], also) == ["gnm_nav"]


def test_a_model_arm_flies_the_routes_flown_through_its_lens_and_only_trials_not_yet_recorded(tmp_path):
  flown = ["a", "b", "c"]
  lenses = {"a": ["wide", "nav"], "b": ["wide"], "c": ["wide", "nav"]}
  assert vr.arm_routes("navigator", flown, lenses) == flown and vr.arm_routes("gnm_wide", flown, lenses) == flown
  assert vr.arm_routes("gnm_nav", flown, lenses) == ["a", "c"]
  (tmp_path / "a" / "trials").mkdir(parents=True)
  (tmp_path / "a" / "trials" / "gnm_nav_0.npz").write_bytes(b"")
  assert vr.trials_to_fly(tmp_path, ["replay", "gnm_nav"], flown, lenses) == (
    [(r, "replay", k) for r in flown for k in range(vr.STARTS)]
    + [(r, "gnm_nav", k) for r in ("a", "c") for k in range(vr.STARTS) if (r, k) != ("a", 0)])


def test_the_first_six_fair_routes_fly_in_the_tables_order(tmp_path):
  names = list(vr.ROUTES)

  def judged(verdicts):
    for r, ok in verdicts.items():
      (tmp_path / r).mkdir(exist_ok=True)
      (tmp_path / r / "fair.json").write_text(json.dumps({"fair": ok}))
  judged({r: i != 3 for i, r in enumerate(names[:7])})               # the fourth fails
  assert vr.choose(tmp_path)["flown"] == [r for i, r in enumerate(names[:7]) if i != 3]
  (tmp_path / names[5] / "fair.json").unlink()                       # one not yet judged: none flies
  res = vr.choose(tmp_path)
  assert res["flown"] == [] and not res["complete"]
  judged({r: i in (0, 9) for i, r in enumerate(names)})              # two of all eleven: too few
  assert vr.choose(tmp_path) == {"flown": [], "judged": {r: i in (0, 9) for i, r in enumerate(names)},
                                 "complete": True}
  judged({r: i in (0, 2, 9, 10) for i, r in enumerate(names)})       # four: they fly
  assert vr.choose(tmp_path)["flown"] == [names[i] for i in (0, 2, 9, 10)]


def test_the_score_takes_the_arms_flown_and_refuses_one_flown_in_part(tmp_path):
  flown = ["a", "b"]

  def fly(arm, routes=flown):
    for r in routes:
      (tmp_path / r / "trials").mkdir(parents=True, exist_ok=True)
      for k in range(vr.STARTS):
        (tmp_path / r / "trials" / f"{arm}_{k}.npz").write_bytes(b"")
  every = lambda arm, routes=flown: [f"{r}/{arm}_{k}" for r in routes for k in range(vr.STARTS)]  # noqa: E731
  lenses = {"a": ["wide", "nav"], "b": ["wide"]}
  assert vr.flown_arms(tmp_path, flown, lenses) == (["navigator", "replay"], every("navigator") + every("replay"))
  for arm in ("navigator", "replay", "gnm_wide"):
    fly(arm)
  assert vr.flown_arms(tmp_path, flown, lenses) == (["navigator", "replay", "gnm_wide"], [])
  fly("vint_wide", ["a"])                                            # flown on one route of two
  assert vr.flown_arms(tmp_path, flown, lenses) == (["navigator", "replay", "gnm_wide", "vint_wide"],
                                                    every("vint_wide", ["b"]))
  fly("vint_wide", ["b"])
  fly("gnm_nav", ["a"])                                              # every route flown through its lens
  assert vr.flown_arms(tmp_path, flown, lenses) == (["navigator", "replay", "gnm_wide", "vint_wide", "gnm_nav"], [])
  assert vr.flown_arms(tmp_path, flown, {r: ["wide", "nav"] for r in flown})[1] == every("gnm_nav", ["b"])


def test_each_group_of_arms_is_judged_on_its_own_routes_with_every_arm_flown_there_counted_beside():
  arms, flown = ["navigator", "replay", "gnm_wide", "vint_wide", "gnm_nav"], ["a", "b", "c"]
  lenses = {"a": ["wide", "nav"], "b": ["wide"], "c": ["wide", "nav"]}
  assert vr.verdict_groups(arms, flown, lenses) == [
    (flown, ["navigator", "replay", "gnm_wide", "vint_wide"], ["gnm_wide", "vint_wide"]),
    (["a", "c"], arms, ["gnm_nav"])]
  both = {r: ["wide", "nav"] for r in flown}                         # every route through both lenses: one group
  assert vr.verdict_groups(arms, flown, both) == [(flown, arms, ["gnm_wide", "vint_wide", "gnm_nav"])]


# ---- a trial, measured ---------------------------------------------------

DOOR = {"axis": 0, "c": 0.0, "lo": -0.5, "hi": 0.5, "top": 2.0}       # a wall along x, open for |x| <= 0.5


def _track(x, y0, y1, t1=2.0, n=201):
  t = np.linspace(0.0, t1, n)
  return t, np.stack([np.full(n, x), np.linspace(y0, y1, n)], axis=1)


def test_a_crossing_counts_inside_the_opening_and_never_through_the_wall():
  t, xy = _track(0.2, -1.0, 1.0)
  (when, way, off), = vr.crossings(t, xy, DOOR)
  assert (when, way, off) == (pytest.approx(1.0), 1, pytest.approx(0.2))
  assert vr.crossings(*_track(0.53, -1.0, 1.0), DOOR)[0][1] == 1     # by the post, within the sampling
  assert vr.crossings(*_track(0.8, -1.0, 1.0), DOOR) == []           # through the wall
  assert vr.crossings(*_track(0.0, 1.0, -1.0), DOOR)[0][1] == -1     # the other way


def test_doorways_count_in_order_and_one_crossed_back_is_taken_back():
  route = [(0, 1), (1, 1)]
  assert vr.passed([(1.0, 1, 1), (2.0, 0, 1)], route) == [(1.0, 0), (2.0, 1)]   # the second first: no
  assert vr.passed([(1.0, 0, 1), (2.0, 1, 1)], route) == [(1.0, 1), (2.0, 2)]
  assert vr.passed([(1.0, 0, 1), (2.0, 0, -1), (3.0, 1, 1)], route) == [(1.0, 1), (2.0, 0), (3.0, 0)]


def test_arrival_needs_the_doorways_first_and_no_fall_before_it_and_walking_on_keeps_it():
  t, xy = _track(0.0, -2.0, 5.5, t1=10.0, n=1001)                    # through the doorway, past the end
  end = (0.0, 3.0)
  counts = [(vr.crossings(t, xy, DOOR)[0][0], 1)]
  arrived = vr.arrived_at(t, xy, end, counts, 1, None)
  assert arrived == pytest.approx(4.0 / 7.5 * 10.0, abs=0.01)        # y = 2: a metre short of the end
  assert vr.arrived_at(t, xy, end, [], 1, None) is None              # no doorway: the wrong side of a wall
  assert vr.arrived_at(t, xy, end, counts, 1, fell_t=5.0) is None    # fell first
  assert vr.arrived_at(t, xy, end, counts, 1, fell_t=8.0) == arrived
  assert vr.arrived_at(t, xy, end, counts, 1, None, limit_s=5.0) is None     # past the trial's limit
  assert vr.arrived_at(t, xy, end, counts, 1, None, limit_s=6.0) == arrived


def test_a_walk_back_through_a_doorway_is_no_doorway_walked():
  t = np.linspace(0.0, 3.0, 301)
  y = np.concatenate([np.linspace(-1, 1, 101), np.linspace(1, -1, 101)[1:], np.linspace(-1, 2, 101)[1:]])
  rows = np.stack([t, np.full(301, 0.1), y, np.zeros(301)], axis=1)
  walked = vr.walk_doors(rows, [DOOR])
  assert [(w["doorway"], w["way"]) for w in walked] == [(0, 1)] and walked[0]["name"] == vr.door_name(DOOR)


def test_a_trial_is_measured_off_its_track():
  memory = {"doorways": [DOOR | {"way": 1, "name": vr.door_name(DOOR)}], "end": (0.0, 3.0),
            "views": [{"pose": [0.0, y, 1.57]} for y in (-1.0, 0.0, 1.0, 2.0, 3.0)]}
  walk = np.stack([np.zeros(401), np.linspace(-1.0, 3.0, 401)], axis=1)
  t, xy = _track(0.1, -1.0, 3.0, t1=8.0, n=801)
  z = {"track": np.column_stack([t, xy, np.zeros(len(t))]),
       "info": json.dumps({"t0": 100.0, "fellT": None, "touched": [{"t": 1.0, "what": "frame/door"}],
                           "frontStops": [2.0], "reason": "stopped", "simS": 8.0, "wallS": 60.0}),
       "decisions": json.dumps([{"t": 100.0 + 2.0, "placed": 1}, {"t": 100.0 + 6.0, "placed": 1}])}
  m = vr.measure(memory, walk, z)
  assert m["arrived"] and m["time"] == pytest.approx(6.01, abs=0.02) and not m["fell"]   # y = 2.005
  assert m["touched"] and m["frontStops"] == 1 and m["passes"] == {vr.door_name(DOOR): pytest.approx(0.1)}
  assert m["progress"] == pytest.approx(1.0) and m["placedRight"] == 0.5   # at 6 s it was by view 3
  z["info"] = json.dumps(json.loads(z["info"]) | {"limitS": 5.0})          # an arm that ran past its limit
  assert not vr.measure(memory, walk, z)["arrived"]
  z["info"] = json.dumps(json.loads(z["info"]) | {"limitS": 8.0, "fellT": 3.0})
  assert not vr.measure(memory, walk, z)["arrived"]


def test_the_eye_is_checked_against_mujoco_over_the_pictures_middle_and_near():
  a = np.full((100, 100), 3.0)
  assert vr.agreement(a, a + 0.04) == 1.0 and vr.agreement(a, a + 0.06) == 0.0
  b = a.copy()
  b[:10] = 9.0                                                       # the edges are not compared
  assert vr.agreement(a, b) == 1.0
  far_eye, far_mj = np.full((100, 100), 50.0), np.full((100, 100), 60.0)   # the horizon, drawn apart...
  far_eye[45:55, 45:55] = far_mj[45:55, 45:55] = 3.0                        # ...and one near thing, agreed
  assert vr.agreement(far_eye, far_mj) == 1.0                               # the far is not compared


def test_a_rolled_camera_is_checked_against_the_level_picture_turned_by_its_roll():
  # MuJoCo's free camera cannot roll, and the walk's sway rolls the robot's
  h, w = 120, 160
  f_px = (h / 2) / math.tan(math.radians(41.0) / 2)
  fwd = np.array([math.cos(math.radians(-20)), 0.0, math.sin(math.radians(-20))])
  level_right = np.cross(fwd, [0.0, 0.0, 1.0])
  level_right /= np.linalg.norm(level_right)
  level_up = np.cross(level_right, fwd)
  phi = math.radians(5.0)                                               # its right side 5 deg up
  right = math.cos(phi) * level_right + math.sin(phi) * level_up
  up = np.cross(right, fwd)
  assert vr.roll_of({"forward": fwd.tolist(), "up": up.tolist()}) == pytest.approx(phi)

  def pixel(p, r, u):
    x, y, z = p @ r, p @ u, p @ fwd
    return int(round(h / 2 - 0.5 - f_px * y / z)), int(round(f_px * x / z + w / 2 - 0.5))

  p = 3.0 * fwd + 0.8 * level_right + 0.5 * level_up                    # 50 px off the middle
  level = np.full((h, w), 5.0)
  row, col = pixel(p, level_right, level_up)
  level[row - 1:row + 2, col - 1:col + 2] = 2.0
  assert vr.unroll(level, phi)[pixel(p, right, up)] == 2.0              # 4 px from where it is level
  assert np.isinf(vr.unroll(level, math.radians(30))[0, 0])             # a corner the level picture lacks


# ---- the bars ------------------------------------------------------------

SIX = [f"route{i}" for i in range(6)]


def _arm(per_route, time=10.0, fell=0, touched=0, routes=SIX):
  """An arm arriving from the first n starts of each route, n per route;
  falling and touching in its first trials."""
  out, i = {}, 0
  for ri, r in enumerate(routes):
    for k in range(vr.STARTS):
      ok = k < per_route[ri]
      out[(r, k)] = {"arrived": ok, "time": (time(i) if callable(time) else time) if ok else None,
                     "fell": i < fell, "touched": i < touched}
      i += 1
  return out


def _judge(model, nav=None, replay=None, routes=SIX):
  n = len(routes)
  results = {"navigator": nav or _arm([5] * n, routes=routes), "replay": replay or _arm([0] * n, routes=routes),
             "gnm_wide": model}
  return vr.judge(results, routes)["gnm_wide"]


def test_the_sign_test_is_exact_and_one_sided():
  assert vr.sign_test(9, 1) == pytest.approx(11 / 1024)
  assert vr.sign_test(5, 0) == pytest.approx(1 / 32) and vr.sign_test(4, 0) == pytest.approx(1 / 16)
  assert vr.sign_test(5, 1) == pytest.approx(7 / 64)
  assert vr.sign_test(0, 0) == 1.0 and vr.sign_test(0, 3) == 1.0


def test_the_practical_bars_ask_24_of_30_and_3_of_every_routes_5():
  assert _judge(_arm([4] * 6))["passesPractical"]
  assert not _judge(_arm([4, 4, 4, 4, 4, 3]))["passesPractical"]          # 23
  assert not _judge(_arm([5, 5, 5, 5, 2, 2]))["passesPractical"]          # 24, two routes at 2


def test_a_model_may_fall_in_one_more_trial_than_the_navigator():
  nav = _arm([5] * 6, fell=1)
  assert _judge(_arm([4] * 6, fell=2), nav=nav)["passesPractical"]
  assert not _judge(_arm([4] * 6, fell=3), nav=nav)["passesPractical"]


def test_the_replay_is_beaten_counted_by_route_never_by_start():
  # a route's five starts are near-repeats (stage 1's correction): ahead on four routes and
  # level on two is 1 in 16 by chance, however lopsided the starts are
  replay = _arm([1, 1, 1, 1, 3, 3])
  row = _judge(_arm([5, 5, 5, 5, 3, 3]), replay=replay)
  assert row["againstReplay"] == {"ahead": 4, "behind": 0, "p": pytest.approx(1 / 16)}
  assert row["againstReplayByStart"]["p"] < 1e-4                         # reported, never judged
  assert row["practical"]["beatsReplay"] is False and not row["passesPractical"]
  row = _judge(_arm([5, 5, 5, 5, 3, 3]), replay=_arm([1, 1, 1, 1, 1, 3]))  # ahead on five, level on one
  assert row["practical"]["beatsReplay"] is True and row["passesPractical"]


def test_a_replay_the_navigator_cannot_beat_either_leaves_the_verdict_to_the_other_bars():
  row = _judge(_arm([4] * 6), replay=_arm([5] * 6))
  assert row["practical"]["beatsReplay"] is None and row["passesPractical"]
  # ...and with three routes, no split can reach 5 %
  three = SIX[:3]
  res = vr.judge({"navigator": _arm([5] * 3, routes=three), "replay": _arm([0] * 3, routes=three),
                  "gnm_wide": _arm([5] * 3, routes=three)}, three)
  assert res["need"] == 12 and not res["replayTestable"] and res["gnm_wide"]["passesPractical"]


def test_only_the_arms_named_are_judged_and_every_arm_given_is_counted():
  res = vr.judge({"navigator": _arm([5] * 6), "replay": _arm([0] * 6), "gnm_wide": _arm([4] * 6),
                  "gnm_nav": _arm([2] * 6)}, SIX, ["gnm_nav"])
  assert "gnm_wide" not in res and not res["gnm_nav"]["passesPractical"]
  assert res["counts"]["gnm_wide"]["arrived"] == 24


def test_the_strict_bars_round_95_percent_up_and_take_the_median_of_each_starts_ratio():
  assert _judge(_arm([5] * 6))["strict"] is not None
  assert _judge(_arm([5, 5, 5, 5, 4, 4]))["strict"]["arrivals"] is False   # 28 < ceil(28.5)
  assert _judge(_arm([5, 5, 5, 5, 5, 4]))["strict"]["arrivals"] is True    # 29
  # per start, model over Navigator: 1.4, 1.3 and 0.21, ten each. The median ratio is 1.3,
  # though the medians' ratio, 21 s over 20 s, would pass
  nav = _arm([5] * 6, time=lambda i: (10.0, 20.0, 100.0)[i % 3])
  row = _judge(_arm([5] * 6, time=lambda i: (14.0, 26.0, 21.0)[i % 3]), nav=nav)
  assert row["timeRatio"] == pytest.approx(1.3) and row["strict"]["time"] is False
  assert not row["passesStrict"]


def test_the_strict_bars_are_judged_only_past_the_practical_ones():
  row = _judge(_arm([4, 4, 4, 4, 4, 3]))
  assert row["strict"] is None and row["passesStrict"] is None


# ---- the arms' routines, on a fake mission --------------------------------

DT = 0.01


class _Data:
  def __init__(self):
    self.time = 0.0


class _Mission:
  """A mission whose every step is the command it was handed."""

  def __init__(self):
    self.data = _Data()
    self.backoff_until = 0.0

  def _nav_routine(self, v, w):
    yield ("nav", v, w)

  def _backoff_routine(self):
    yield ("back",)

  def _twist_routine(self, vx, vy, w):
    yield ("twist", vx, vy, w)


class _Rec:
  fell_t = None


def _drive(routine, mission, on_step=None, limit=100_000):
  """Each command `routine` yields, stepped `DT` apart: (its result, [(when, command)])."""
  steps = []
  try:
    command = next(routine)
    while len(steps) < limit:
      steps.append((round(mission.data.time, 6), command))
      mission.data.time = round(mission.data.time + DT, 6)
      if on_step is not None:
        on_step(mission, steps)
      command = routine.send(None)
  except StopIteration as stop:
    return stop.value, steps
  raise AssertionError("never ended")


def _model(mission, n_views=20, ready_from=5, nearest=1, t_end=3.0, on_step=None, rec=None):
  """A model arm on the fake: not ready for `ready_from` decisions, then
  every view far but the window's `nearest`, its path's third point 0.2 m
  ahead and 0.05 m left."""
  seen, log, calls = [], [], []

  def see():
    seen.append(mission.data.time)
    return b"png"

  def decide(png, win):
    calls.append(win)
    if len(calls) <= ready_from:
      return {"ready": False}
    n = win[1] - win[0] + 1
    dists = [10.0] * n
    dists[min(nearest, n - 1)] = 5.0
    return {"ready": True, "dists": dists, "waypoints": [[[2.0, 0.5, 1.0, 0.0]] * 5] * n}
  result, steps = _drive(vr.model_routine(mission, see, decide, n_views, 2, rec or _Rec(), t_end, log),
                         mission, on_step)
  return result, steps, seen, log, calls


def test_a_model_decides_every_quarter_second_and_stands_until_its_six_frames_are_in():
  mission = _Mission()
  result, steps, seen, log, _ = _model(mission)
  assert result == "limit"
  assert seen[:7] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
  walk = (vr.MAX_V, vr.MAX_W)                                        # 0.2 ahead, 0.05 left: both clipped
  assert {c for t, c in steps if t < 1.25} == {("nav", 0.0, 0.0)}    # 1.25 s standing
  assert {c for t, c in steps if t >= 1.25} == {("nav", *walk)}
  assert [r.get("ready", True) for r in log[:6]] == [False] * 5 + [True]
  assert log[5]["placed"] == 1 and log[5]["steer"] == 1


def test_the_front_stop_overrides_a_model_and_its_decisions_go_on():
  def stop_at(mission, steps):
    if round(mission.data.time, 6) == 1.5:
      mission.backoff_until = 2.0
  mission = _Mission()
  _, steps, seen, _, _ = _model(mission, on_step=stop_at)
  assert {c for t, c in steps if 1.5 <= t < 2.0} == {("back",)}
  assert 1.5 in seen and 1.75 in seen                                # deciding while it backs off
  assert {c for t, c in steps if t >= 2.0} == {("nav", vr.MAX_V, vr.MAX_W)}


def test_a_model_stops_the_robot_at_the_last_view():
  mission = _Mission()
  result, steps, _, log, calls = _model(mission, n_views=3, nearest=2)   # the last view, 5 steps off
  assert result == "stopped" and log[-1]["placed"] == 2
  assert steps[-1][0] == pytest.approx(1.24)                         # nothing walked after the decision


def test_a_fall_or_the_time_limit_ends_a_model_trial():
  rec = _Rec()

  def fall(mission, steps):
    if round(mission.data.time, 6) == 0.6:
      rec.fell_t = 0.6
  result, steps, _, _, _ = _model(_Mission(), on_step=fall, rec=rec)
  assert result == "fell" and steps[-1][0] == pytest.approx(0.59)
  result, steps, _, _, _ = _model(_Mission(), t_end=0.6)
  assert result == "limit" and steps[-1][0] == pytest.approx(0.59)   # at the limit, not the next decision


def test_until_closes_its_routine_the_step_it_is_done():
  closed = []

  def routine():
    try:
      for i in range(10):
        yield i
      return "done"
    finally:
      closed.append(True)
  result, steps = _drive(vr.until(routine(), lambda: False), _Mission())
  assert result == "done" and [c for _, c in steps] == list(range(10)) and closed == [True]
  closed.clear()
  n = []
  result, steps = _drive(vr.until(routine(), lambda: len(n) >= 3), _Mission(), on_step=lambda m, s: n.append(1))
  assert result == vr.ENDED and len(steps) == 3 and closed == [True]
  closed.clear()
  inner = routine()                                                  # held: only a throw into it closes it
  r = vr.until(inner, lambda: False)
  next(r)
  with pytest.raises(ValueError):
    r.throw(ValueError("the step's"))
  assert closed == [True]                                            # its finally ran


def test_the_replay_walks_every_remembered_step_and_backs_off_between_them():
  mission = _Mission()
  remembered = [(0.3, 0.0, 0.01 * i) for i in range(50)]

  def stop_at(m, steps):
    if len(steps) == 10:
      m.backoff_until = round(m.data.time + 0.05, 6)               # five steps back
  result, steps = _drive(vr.replay_routine(mission, remembered, _Rec(), t_end=100.0), mission, stop_at)
  commands = [c for _, c in steps]
  assert result == "stopped"
  assert [c for c in commands if c[0] == "twist"] == [("twist", *s) for s in remembered]   # none skipped
  assert commands[10:15] == [("back",)] * 5


def test_the_memory_walk_logs_every_step_it_walks_its_back_offs_too_and_gives_the_mission_back():
  class Humanoid(_Mission):
    def _backoff_routine(self):                                      # as `HumanoidMission`'s: a twist
      yield from self._twist_routine(-0.3, 0.0, 0.0)
  mission, log = Humanoid(), []
  vr.logged_twists(mission, log)

  def walk():
    yield from mission._twist_routine(0.4, 0.0, 0.2)
    yield from mission._backoff_routine()
  _drive(walk(), mission)
  assert log == [(0.4, 0.0, 0.2), (-0.3, 0.0, 0.0)]
  del mission._twist_routine
  assert "_twist_routine" not in vars(mission)
  _drive(walk(), mission)
  assert len(log) == 2
