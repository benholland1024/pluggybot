"""#837's comparison instrument (`scripts/stack_routes.py`): the stamped
routes, and the scorer that reads traces alone. No sim: traces written here."""

import dataclasses
import gzip
import json
import sys
from pathlib import Path

import pytest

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


def _trace(out, route, arm, touches=()):
  with gzip.open(sr.trace_path(out, route, arm, 0), "wt") as f:
    r = sr.ROUTES[route]
    f.write(json.dumps({"head": {"route": route, "kind": r.kind, "robot": r.robot, "arm": arm, "k": 0,
                                 "commit": "x", "end": r.end, "tolM": r.tol_m}}) + "\n")
    f.write(json.dumps({"s": [0.0, *r.start[:2], 0.0, *r.start[:2], 0.0, 0, 0]}) + "\n")
    f.write(json.dumps({"s": [1.0, *r.end, 0.0, *r.end, 0.0, 0, 0]}) + "\n")
    for what, designed in touches:
      f.write(json.dumps({"e": "touch", "t": 0.5, "what": what, "designed": designed}) + "\n")
    f.write(json.dumps({"end": {"result": True, "simS": 1.0, "wallS": 1.0}}) + "\n")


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
