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
