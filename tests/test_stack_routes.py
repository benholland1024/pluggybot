"""#837's comparison instrument (`scripts/stack_routes.py`): the stamped
routes, and the scorer that reads traces alone. No sim: traces written here."""

import dataclasses
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from pluggybot.humanoid.body import HumanoidBody

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stack_routes as sr  # noqa: E402


def test_the_routes_are_the_stamped_set_and_another_set_is_refused(monkeypatch):
  """The routes hash to the stamp, and one end moved by a centimetre is
  refused before anything flies."""
  sr.check_stamp()
  moved = dict(sr.ROUTES)
  r = moved["d_garden"]
  moved["d_garden"] = dataclasses.replace(r, end=(r.end[0] + 0.01, r.end[1]))
  monkeypatch.setattr(sr, "ROUTES", moved)
  with pytest.raises(SystemExit, match="not the stamped set"):
    sr.check_stamp()


def _row(route, k, arm, ok):
  return {"route": route, "k": k, "arm": arm, "kind": "walk", "arrived": ok}


def test_the_quoted_sign_test_counts_each_route_once():
  """Three draws of one route lost and one draw each of two routes won is
  two routes won and one lost by route, though three flights lost and two
  won by flight."""
  rows = []
  for k in range(3):
    rows += [_row("a", k, "lidar", True), _row("a", k, "cameras", False)]
    rows += [_row("b", k, "lidar", k > 0), _row("b", k, "cameras", True)]
    rows += [_row("c", k, "lidar", k > 0), _row("c", k, "cameras", True)]
  by_route, by_flight = sr.sign_tests(rows)
  assert "3 routes, won 2, lost 1, tied 0" in by_route
  assert "9 paired flights, won 2, lost 3" in by_flight


def _trace(out, route, arm, touches=(), head="lidar", end=()):
  with gzip.open(sr.trace_path(out, route, arm, 0, head), "wt") as f:
    r = sr.ROUTES[route]
    f.write(json.dumps({"head": {"route": route, "kind": r.kind, "robot": r.robot, "arm": arm, "k": 0,
                                 "commit": "x", "end": r.end, "tolM": r.tol_m,
                                 **({} if head == "lidar" else {"head": head})}}) + "\n")
    f.write(json.dumps({"s": [0.0, *r.start[:2], 0.0, *r.start[:2], 0.0, 0, 0]}) + "\n")
    f.write(json.dumps({"s": [1.0, *r.end, 0.0, *r.end, 0.0, 0, 0]}) + "\n")
    for what, designed in touches:
      f.write(json.dumps({"e": "touch", "t": 0.5, "what": what, "designed": designed}) + "\n")
    f.write(json.dumps({"end": {"result": True, "simS": 1.0, "wallS": 1.0, **dict(end)}}) + "\n")


def test_each_half_scores_into_its_own_file_and_a_plug_is_no_touch(tmp_path):
  """A development route's rows go to `score_dev.jsonl` and a held-out
  one's to `score_held.jsonl`, never the other's; a touch of the station's
  plug is counted apart from the touches."""
  _trace(tmp_path, "d_garden", "lidar", touches=[("station_jack", True), ("wall_3", False)])
  _trace(tmp_path, "d_lab", "lidar")
  sr.score(tmp_path)
  dev = [json.loads(x) for x in (tmp_path / "score_dev.jsonl").read_text().splitlines()]
  held = [json.loads(x) for x in (tmp_path / "score_held.jsonl").read_text().splitlines()]
  assert [r["route"] for r in dev] == ["d_garden"] and [r["route"] for r in held] == ["d_lab"]
  assert dev[0]["arrived"] and dev[0]["touches"] == 1 and dev[0]["designedTouches"] == 1
  assert dev[0]["touched"] == ["wall_3"]


def test_a_row_carries_its_robots_second_plans_on_the_traces_clock_and_only_where_one_acted(tmp_path):
  """`secondWays` (#837, `Body.second_ways`): a flight's end says it in its
  trace's seconds and its row copies it, a pair's a list a robot; a flight
  where none acted has the row it had, and one whose drives made none the
  count alone."""
  import pair_scenes as ps
  rec = NS(t0=2.0)
  acted = NS(second_ways={"secondWays": [[5.5, "asked"], [9.0, "second"]], "secondWaysMore": 1, "secondPlans": 6,
                          "tollPlans": [7, 2]})
  plain, counted = NS(second_ways={}), NS(second_ways={"secondPlans": 4})
  said = sr.second_ways(acted, rec)
  assert said == {"secondWays": [[3.5, "asked"], [7.0, "second"]], "secondWaysMore": 1, "secondPlans": 6,
                  "tollPlans": [7, 2]}
  assert sr.second_ways(plain, rec) == {} == ps.second_ways([NS(body=plain)] * 2, rec)
  assert sr.second_ways(counted, rec) == {"secondPlans": 4}
  assert ps.second_ways([NS(body=acted), NS(body=plain)], rec) == {
    "secondWays": [said["secondWays"], None], "secondWaysMore": [1, None], "secondPlans": [6, None],
    "tollPlans": [[7, 2], None]}
  rows = {}
  for arm, end in (("cameras", said), ("lidar", {})):
    _trace(tmp_path, "d_garden", arm, end=end)
    rows[arm] = sr.score_trace(sr.trace_path(tmp_path, "d_garden", arm, 0))
  assert {k: rows["cameras"].pop(k) for k in sr.SECOND_WAYS} == said
  assert rows["cameras"] == rows["lidar"] | {"arm": "cameras"}


def _stand_in(**marks):
  """A robot a flyer flies with nothing stepped: a body that says its second
  plans, and what its plans paid at a wall's end, as the humanoid's does, off
  a mission that has `marks` of them."""
  mission = NS(**{"second_ways": (), "second_ways_more": 0, "second_plans": 0, "toll_plans": (0, 0),
                  "judge": None, "net_log": [], **marks})
  body = type("_Said", (NS,), {"second_ways": HumanoidBody.second_ways})(
    mission=mission, stepper=None, step_hooks=[], last_hooks=[], belief_events=[], last_drive=None,
    handle=NS(prefix=""), grid=NS(resolution=0.05, x_min=0.0, y_min=0.0), charging=lambda: False,
    places_carried={"reaches": 0, "mostDeg": 0.0}, start_at=lambda *at: None, true_pose=lambda: (0.0, 0.0, 0.0), hold_routine=lambda s: None,
    go_to_routine=lambda *goal, timeout: iter(()))
  return NS(data=NS(time=5.0), body=body, fall_rows=[], world_fingerprint="",
            begin=lambda at, max_sim_time: NS(close=lambda: None))


@pytest.mark.parametrize("flyer", ["stack_routes", "pair_scenes", "long_flight"])
def test_a_flight_ends_with_what_its_robots_say_of_their_second_plans(tmp_path, monkeypatch, flyer):
  """Each flyer's one line that puts `Body.second_ways` in its end (#837), and
  the long flight's that hands the marks over its restart, whose robot is built
  afresh with none: the readings of those flights rest on them. Flown on
  stand-ins, no world built and nothing stepped."""
  import long_flight as lf
  import pair_scenes as ps
  from pluggybot import continuation, tick
  marks = {"second_ways": ((5.5, "asked"), (9.0, "second")), "second_ways_more": 1, "second_plans": 6,
           "toll_plans": (7, 2)}
  built = iter([(_stand_in(**marks), _stand_in()), (_stand_in(), _stand_in())])
  rec = NS(t0=2.0, falls0=0, now=lambda: 0.0, sample=lambda: None)
  for mod, name, fake in (
      (sr, "commit", lambda: "x"), (sr, "build", lambda *a: next(built)), (sr, "Recorder", lambda *a: rec),
      (sr, "_watch_plans", lambda *a: None), (tick, "run_many", lambda *a, **kw: (True, None)),
      (ps, "PairRecorder", lambda *a: rec), (ps, "watch_reads", lambda *a: None),
      (lf, "_setup", lambda *a: (NS(), None)), (lf, "_run", lambda *a: "chained"),
      (lf, "_save_ready", lambda *a: []), (continuation, "LastStep", lambda me: NS(hook=None)),
      (continuation, "capture", lambda *a, **kw: None), (continuation, "write", lambda *a: None),
      (continuation, "read", lambda path: NS(t=5.0)), (continuation, "restore", lambda *a: "")):
    monkeypatch.setattr(mod, name, fake)
  path = {"stack_routes": lambda: sr.fly("d_garden", "cameras", 0, tmp_path),
          "pair_scenes": lambda: ps.fly("head_on_hall", "cameras", 0, tmp_path),
          "long_flight": lambda: lf.fly("cameras", 0, tmp_path, lf.LEGS[:2], restart_after=0)}[flyer]()
  end = ps.read_trace(path)[3]
  want = {"secondWays": [[3.5, "asked"], [7.0, "second"]], "secondWaysMore": 1, "secondPlans": 6,
          "tollPlans": [7, 2]}
  if flyer == "pair_scenes":
    want = {k: [v, None] for k, v in want.items()}
  assert {k: end.get(k) for k in sr.SECOND_WAYS} == want, end
  assert flyer != "long_flight" or next(built, None) is None, "the premise: built again for its restart"


def test_a_head_not_the_lidars_is_its_own_trace_and_is_scored_apart(tmp_path):
  """A camera head's flight (#837) is a trace of its own beside the LIDAR
  head's of the same route, arm and draw; one directory holding both heads
  is refused, never totalled as one arm; scored apart, its row says its head
  and the LIDAR head's says none."""
  _trace(tmp_path, "d_garden", "cameras")
  _trace(tmp_path, "d_garden", "cameras", head="cameras")
  assert len(list(tmp_path.glob("*.trace.jsonl.gz"))) == 2
  with pytest.raises(SystemExit, match="2 heads"):
    sr.score(tmp_path)
  sr.trace_path(tmp_path, "d_garden", "cameras", 0).unlink()
  sr.score(tmp_path)
  assert json.loads((tmp_path / "score_dev.jsonl").read_text())["head"] == "cameras"
  sr.trace_path(tmp_path, "d_garden", "cameras", 0, "cameras").unlink()
  _trace(tmp_path, "d_garden", "cameras")
  sr.score(tmp_path)
  assert "head" not in json.loads((tmp_path / "score_dev.jsonl").read_text())


def test_a_flight_killed_part_way_is_scored_unfinished_and_stops_nothing(tmp_path):
  """A trace cut mid-stream, an empty one and one whose writer died after
  its head (flushed) each score as unfinished, and every other trace is
  scored round them."""
  _trace(tmp_path, "d_garden", "lidar")
  _trace(tmp_path, "d_bedroom", "lidar")
  cut = sr.trace_path(tmp_path, "d_bedroom", "lidar", 0)
  cut.write_bytes(cut.read_bytes()[:len(cut.read_bytes()) // 2])
  sr.trace_path(tmp_path, "d_shop", "lidar", 0).write_bytes(b"")
  alive = sr.Trace(sr.trace_path(tmp_path, "s_park", "lidar", 0))
  alive.write(head={"route": "s_park", "kind": "walk", "robot": 1, "arm": "lidar", "k": 0, "commit": "x"})
  try:
    rows = {r["route"]: r for r in sr.score(tmp_path)}
  finally:
    alive.close()
  assert rows["d_garden"]["arrived"]
  assert all("unfinished" in rows[n] for n in ("d_bedroom", "d_shop", "s_park"))
  assert rows["s_park"]["commit"] == "x", "the head was never flushed"


def test_a_crashed_flight_is_a_failed_one_and_a_killed_one_has_no_outcome():
  """A cameras flight that crashed where lidar arrived is lost, never
  dropped; one killed before it ended counts neither way."""
  rows = []
  for k in range(3):
    rows += [_row("a", k, "lidar", True), {**_row("a", k, "cameras", None), "crashed": "SensorAbsent"}]
    rows += [_row("b", k, "lidar", True), {**_row("b", k, "cameras", None), "unfinished": "killed"}]
  by_route, by_flight = sr.sign_tests(rows)
  assert "1 routes, won 0, lost 1, tied 0" in by_route
  assert "3 paired flights, won 0, lost 3" in by_flight


def _leave(out, k, charging, back_at, touches=()):
  """A leave trace: samples at 0, 1, 2 s charging as `charging` says, the
  last true pose at `back_at`, a `held` event at 1.5 s."""
  r = sr.ROUTES["l_house_1"]
  with gzip.open(sr.trace_path(out, "l_house_1", "cameras", k), "wt") as f:
    f.write(json.dumps({"head": {"route": "l_house_1", "kind": "leave", "robot": 1, "arm": "cameras", "k": k,
                                 "commit": "x", "start": list(r.start), "end": None, "tolM": r.tol_m}}) + "\n")
    for i, (c, (x, y)) in enumerate(zip(charging, [r.start[:2], (3.5, -1.5), back_at])):
      f.write(json.dumps({"s": [float(i), x, y, 0.0, x, y, 0.0, 0, c]}) + "\n")
    if charging[1]:
      f.write(json.dumps({"e": "held", "t": 1.5, "charging": True}) + "\n")
    for t, what in touches:
      f.write(json.dumps({"e": "touch", "t": t, "what": what, "designed": False}) + "\n")
    f.write(json.dumps({"end": {"result": True, "simS": 2.0, "wallS": 2.0, "charging": bool(charging[2])}}) + "\n")
  return sr.score_trace(sr.trace_path(out, "l_house_1", "cameras", k))


def test_a_leave_gets_away_only_docked_unplugged_and_back_and_has_no_outcome_undocked(tmp_path):
  """A leave that docked, unplugged and stood within 0.5 m of its start by
  the truth got away; one still plugged in at the end, or 0.6 m short, did
  not; one that never docked has no outcome (the charge route counts docks).
  The seconds and the touches count from the unplug's start."""
  away = _leave(tmp_path, 0, (0, 1, 0), (1.5, 0.9), touches=[(1.0, "station_post"), (1.8, "wall_7")])
  assert away["left"] is True and away["docked"] and away["unplugged"] and sr._outcome(away) is True
  assert away["leaveS"] == 0.5 and away["leaveTouches"] == 1 and away["leaveTouched"] == ["wall_7"]
  assert away["touches"] == 2
  plugged = _leave(tmp_path, 1, (0, 1, 1), (1.5, 0.5))
  assert plugged["left"] is False and not plugged["unplugged"] and sr._outcome(plugged) is False
  short = _leave(tmp_path, 2, (0, 1, 0), (1.5, 1.1))
  assert short["left"] is False and short["backM"] == 0.6
  undocked = _leave(tmp_path, 3, (0, 0, 0), (1.5, 0.5))
  assert undocked["left"] is None and sr._outcome(undocked) is None and undocked["leaveS"] is None


class _Life:
  """A lifecycle as `_leave_routine` drives it: each call logged, the plug
  in after the charge where `docks`, out after the unplug where `unplugs`."""

  def __init__(self, docks=True, unplugs=True):
    self.calls, self.plugged, self.docks, self.unplugs = [], False, docks, unplugs
    life = self

    class Body:
      def charging(self):
        return life.plugged

      def charge_trace(self):
        return ""

      def hold_routine(self, s):
        life.calls.append(("hold", s))
        yield "still"

      def go_to_routine(self, x, y, timeout):
        life.calls.append(("walk", x, y, timeout))
        yield "walk"
        return True

    self.body = Body()

  def go_charge_routine(self):
    self.calls.append(("charge",))
    yield "walk"
    self.plugged = self.docks
    return self.docks

  def unplug_routine(self, why):
    self.calls.append(("unplug",))
    yield "hand"
    self.plugged = not self.unplugs


class _Rec:
  def __init__(self):
    self.events = []
    self.trace = self

  def write(self, **o):
    self.events.append(o)

  def now(self):
    return 0.0


def _drive(routine):
  try:
    while True:
      next(routine)
  except StopIteration as e:
    return e.value


def test_a_leave_holds_past_the_creep_before_it_unplugs_and_walks_back_only_unplugged():
  """Docked, the plug is held `LEAVE_HOLD_S` (past the creep's 300 s) before
  the day's unplug, and the walk back to the start follows only with the
  plug out; never docked, nothing is held."""
  from pluggybot.humanoid.charge import CREPT_AFTER_S
  assert sr.LEAVE_HOLD_S > CREPT_AFTER_S
  life, rec = _Life(), _Rec()
  assert _drive(sr._leave_routine(life, rec, (1.5, 0.5, 90.0))) is True
  assert life.calls == [("charge",), ("hold", sr.LEAVE_HOLD_S), ("unplug",), ("walk", 1.5, 0.5, sr.LEAVE_WALK_S)]
  assert [e["e"] for e in rec.events] == ["held", "unplug"] and rec.events[1]["unplugged"]
  stuck = _Life(unplugs=False)
  assert _drive(sr._leave_routine(stuck, _Rec(), (1.5, 0.5, 90.0))) == "still plugged in"
  assert ("walk", 1.5, 0.5, sr.LEAVE_WALK_S) not in stuck.calls
  never = _Life(docks=False)
  assert _drive(sr._leave_routine(never, _Rec(), (1.5, 0.5, 90.0))) == "never docked"
  assert never.calls == [("charge",)]


def test_the_floors_truth_is_cast_with_the_robots_away_and_puts_them_back():
  """Standing in the world, a robot's head reads as an obstacle 1.5 m up
  under it; the truth an explore is scored on moves both robots away for
  the cast and leaves every joint as it was."""
  from visual_memory import BLOCK_Z_M, floor_grid, pair_world, stand_as
  m, d = pair_world()
  stand_as(m, d, "", 1.5, 0.5, 0.0)
  box = (1.3, 0.3, 1.7, 0.7)
  assert (floor_grid(m, d, *box)[0] > BLOCK_Z_M).any(), "premise: the robot standing reads as an obstacle"
  q = d.qpos.copy()
  top = sr.floor_truth(m, d, ["", "r2_"], *box)
  assert not (top > BLOCK_Z_M).any()
  assert (d.qpos == q).all()
