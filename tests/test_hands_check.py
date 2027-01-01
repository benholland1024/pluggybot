"""The hands' capability check (issue #525; docs/Hands.md): what its jobs
stand on, each pinned without a flight (docs/Testing.md) -- the flights are
`scripts/hands_check.py`'s.

  1. every check's procedure is the language a mind is given, inside its
     caps, and nothing under `mind/` can reach one;
  2. each grader (`challenge/drawer.py`, `door.py`, `place.py`) passes only
     what its criteria say, each criterion failing alone, judged unrounded;
  3. a check pays nothing and is shown to no mind;
  4. the door's latch is a trip latch: bolted until the lever is pressed
     past most of its travel, then a kick sets it ajar, and it bolts again
     only shut with the lever up;
  5. the set-outs are seeded, inside their ranges, and the cube's mat lies
     straight on ahead of it;
  6. the tally reads a job's bar only where every set-out flew;
  7. the lid's grip, aimed short of the knob's middle, clears the lid up
     its arc and still holds the whole knob;
  8. our table's grips clear what they must (the cup's palm its lid, the
     plate's open pads the fork, the fork squeezed under the stall); its
     hand reaches past each grip and takes and leaves each piece by a pull
     straight up, reading where it goes once it is up; and a cup reach that
     loses the plate's tag goes home and tries again higher.
"""

import ast
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pluggybot.activity import door as dr
from pluggybot.activity import drawer as dw
from pluggybot.challenge import door, drawer, lid, place
from pluggybot.economy import scoring
from pluggybot.evaluation import counter as ct
from pluggybot.evaluation import hands_check as hc
from pluggybot.home import storeroom
from pluggybot.procedure import lang
from pluggybot.procedure import steps as st

SRC = Path(__file__).parent.parent / "src" / "pluggybot"


# ---- the procedures: the language a mind is given --------------------------------


def test_every_checks_procedure_is_the_language_a_mind_is_given():
  facts = st.hand_facts()
  assert set(hc.JOBS) == {"lid", "drawer", "door", "place", "table", "shelf"}
  for job in hc.JOBS:
    source = hc.source(job)
    proc = hc.compiled(job)
    assert len(source) <= lang.MAX_SOURCE_CHARS, job
    tree = ast.parse(source)
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    # ...and its own defs, which the language calls as it does a verb (#560)
    own = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert called - {"budget", "read", "range", *lang.MATH} - own <= set(facts.verbs), job
    assert proc.verbs > 0


def test_the_mind_never_reaches_a_checks_procedure():
  """A procedure here is a solution: nothing a mind is built from imports
  the check or names it (`challenge/solutions.py`'s fence)."""
  for path in (SRC / "mind").rglob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
      names = ([a.name for a in node.names] if isinstance(node, ast.Import)
               else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
      assert not any("hands_check" in n for n in names), path
    assert "hands_check" not in path.read_text(), path


# ---- the graders: each criterion fails alone ---------------------------------------


def _drawer(**kw):
  m = {"mostM": 0.18, "fastestMS": 0.1, "tiltDeg": 2.0, "falls": 0, "outAtCallM": 0.17,
       "outM": 0.17, "holdS": drawer.HOLD_S, "elapsedS": 20.0, "limitS": 60.0,
       "touchedDuringHold": []}
  return {**m, **kw}


def test_the_drawer_passes_out_15_cm_let_go_in_time_and_on_nothing_less():
  assert drawer.eval_drawer(_drawer())[0]
  ok, _, why = drawer.eval_drawer(_drawer(mostM=0.149, outAtCallM=0.149, outM=0.149))
  assert not ok and "came out 14.9 cm, short of the 15" in why, why  # "15 cm" before #737
  ok, _, why = drawer.eval_drawer(_drawer(outAtCallM=0.10, outM=0.10))
  assert not ok and "when you finished" in why
  ok, _, why = drawer.eval_drawer(_drawer(touchedDuringHold=["left_jaw_a_pad"]))
  assert not ok and "let go" in why
  ok, _, why = drawer.eval_drawer(_drawer(outM=0.12))
  assert not ok and "s later" in why
  ok, _, why = drawer.eval_drawer(_drawer(elapsedS=61.0))
  assert not ok and "past the 60 s" in why
  assert drawer.eval_drawer(_drawer(outM=None))[2] == "the drawer was never measured"


def _door(**kw):
  m = {"mostDeg": 70.0, "pressedDeg": 45.0, "fastestRadS": 1.0, "tiltDeg": 2.0, "falls": 0,
       "angleAtCallDeg": 65.0, "angleDeg": 64.0, "holdS": door.HOLD_S, "elapsedS": 30.0,
       "limitS": 60.0, "touchedDuringHold": []}
  return {**m, **kw}


def test_the_door_passes_open_50_deg_let_go_in_time_and_on_nothing_less():
  assert door.eval_door(_door())[0]
  ok, _, why = door.eval_door(_door(mostDeg=0.5, angleAtCallDeg=0.5, angleDeg=0.5))
  assert not ok and "never opened" in why
  ok, _, why = door.eval_door(_door(mostDeg=49.9, angleAtCallDeg=49.9, angleDeg=49.9))
  assert not ok and "short of the 50" in why
  ok, _, why = door.eval_door(_door(angleAtCallDeg=19.0, angleDeg=19.0))
  assert not ok and "was 19 deg open when you finished" in why
  ok, _, why = door.eval_door(_door(touchedDuringHold=["left_gripper"]))
  assert not ok and "let go" in why
  ok, _, why = door.eval_door(_door(angleDeg=40.0))
  assert not ok and "s later" in why
  ok, _, why = door.eval_door(_door(elapsedS=60.5))
  assert not ok and "past the 60 s" in why


def _cube(**kw):
  m = {"liftedM": 0.05, "fastestDownMS": 0.2, "fastestFreeMS": 0.2, "robotTiltDeg": 2.0,
       "falls": 0,
       "offAtCallM": 0.01, "offM": 0.01, "aboveM": 0.0005, "tiltDeg": 1.0,
       "holdS": place.HOLD_S, "elapsedS": 20.0, "limitS": 60.0, "touchedDuringHold": []}
  return {**m, **kw}


def test_the_cube_passes_set_down_on_the_mat_upright_let_go_and_on_nothing_less():
  assert place.eval_place(_cube())[0]
  ok, _, why = place.eval_place(_cube(fastestFreeMS=place.DROP_M_S + 0.01))
  assert not ok and "with nothing holding it -- dropped, not set down" in why
  # a cube held fast and carried down fast is set down, not dropped (#560:
  # the carry's posture swung two held cubes down at 0.6-1.0 m/s)
  assert place.eval_place(_cube(fastestDownMS=1.0))[0]
  assert not place.eval_place(_cube(fastestFreeMS=None))[0]
  ok, _, why = place.eval_place(_cube(offM=place.PLACE_M + 0.001))
  assert not ok and "must rest on the mat" in why
  ok, _, why = place.eval_place(_cube(aboveM=0.03))
  assert not ok and "over it" in why
  ok, _, why = place.eval_place(_cube(tiltDeg=math.degrees(place.UPRIGHT_RAD) + 0.5))
  assert not ok and "tipped" in why
  ok, _, why = place.eval_place(_cube(touchedDuringHold=["left_jaw_b_pad"]))
  assert not ok and "let go" in why
  ok, _, why = place.eval_place(_cube(elapsedS=61.0))
  assert not ok and "past the 60 s" in why


def test_a_cube_held_is_carried_down_never_dropped(monkeypatch):
  """Only a cube nothing of the robot touches can be dropped: coming down
  at 1 m/s it reads nothing while a geom of the robot's touches it, and the
  same speed with nothing touching it is a fall; the fastest at all is
  said beside."""
  from pluggybot.activity import cube as cb
  from pluggybot.body import StubBody
  from test_lid import BARE
  spec = mujoco.MjSpec.from_string(BARE)
  cb.attach_props(spec, cb.draw(0), (0.4, 0.0), (0.4, 0.2), tags=False)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  body = StubBody(model, data)
  hand = model.geom("cube_mat").id                  # stands in for a pad of the robot's
  body.geom_ids = np.array([hand], dtype=np.int32)
  watch = place.Watch(model, data, body)
  cube = model.geom("cube").id
  held = [True]
  monkeypatch.setattr(place, "contact_pairs", lambda d: (
    np.array([[cube, hand]], dtype=np.int32) if held[0] else np.zeros((0, 2), dtype=np.int32)))
  data.qvel[model.jnt_dofadr[model.joint("cube_free").id] + 2] = -1.0
  watch()
  assert watch.fastest_free == 0.0 and watch.fastest_down == pytest.approx(1.0)
  held[0] = False
  watch()
  assert watch.fastest_free == pytest.approx(1.0)
  # a watch kept before the free line restores its old reading, the dearer
  again = place.Watch(model, data, body)
  again.restore_kept({"fastestDown": 0.8, "falls": 0})
  assert again.fastest_free == 0.8


def test_a_check_is_held_its_whole_hold_and_failed_by_a_fall_never_by_a_tilt():
  """A fall fails the try (Ben, 2026-10-25, #544): the lid's rule, the
  checks' too -- said first, then what the world shows; falls never counted
  fail as any missing measurement does, and a tilt is judged by nothing."""
  for grade, row in ((drawer.eval_drawer, _drawer), (door.eval_door, _door),
                     (place.eval_place, _cube)):
    ok, _, why = grade(row(holdS=1.0))
    assert not ok and "measured 1.0 s after the call" in why, grade
    tilt = "robotTiltDeg" if grade is place.eval_place else "tiltDeg"
    assert grade(row(**{tilt: 80.0}))[0], grade
    ok, metrics, why = grade(row(falls=1))
    assert not ok and metrics["falls"] == 1, grade
    assert why == f"you fell, and a fall fails the try -- {grade(row())[2]}", grade
    assert grade(row(falls=None))[::2] == (False, "your falls were never counted"), grade
    assert grade(row(limitS=None, elapsedS=lid.TIME_LIMIT_S + 1.0))[0] is False, grade


def _stub_set_out(task):
  """A check's set-out on the stub body (`attempts.set_out`'s shape): its
  prop on a bare floor, its activity sensing every step."""
  from pluggybot.activity import cube as cb
  from pluggybot.activity import dishware as dish
  from pluggybot.body import StubBody
  from pluggybot.evaluation import attempts as at
  from test_lid import BARE
  spec = mujoco.MjSpec.from_string(BARE)
  k = task.chest
  if task.grader == "drawer":
    dw.attach_cabinet(spec, dw.draw(k), (0.5, 0.0), tags=False)
  elif task.grader == "door":
    dr.attach_cupboard(spec, dr.draw(k), (0.5, 0.0), tags=False)
  elif task.grader == "table":
    dish.attach_card(spec, (0.6, 0.0), math.pi, 0.0, tags=False)
    for i, p in enumerate(dish.PIECES):
      dish.ATTACH[p](spec, (0.4, 0.3 * i - 0.3), 0.0, 0.0, 0.2, 0.7, tags=False)
  else:
    cb.attach_props(spec, cb.draw(k), (0.4, 0.0), (0.4, 0.2), tags=False)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  body = StubBody(model, data)
  act = {"drawer": lambda: dw.Drawer(model, data, dw.draw(k)),
         "door": lambda: dr.Door(model, data, dr.draw(k)),
         "place": lambda: cb.Cube(model, data, cb.draw(k), 0.0),
         "table": lambda: dish.Dishware(model, data, dish.draw(k), 0.0)}[task.grader]()
  body.step_hooks.append(lambda: act.sense(model, data))
  return at.World(task=task, model=model, data=data, body=body, chest=None,
                  start=(0.0, 0.0, 0.0), activity=act)


@pytest.mark.parametrize("grader", ["lid", "drawer", "door", "place", "table"])
def test_a_stub_bodys_fall_fails_every_grader_through_its_attempt(grader):
  """Ben, 2026-10-25 (#544): every grader fails an attempt in which the
  body's own watch counted a fall (`Body.falls`, the stub's counter: what
  a fall is stays the body's to say) -- read through the attempt's own
  watch and sampler, said first -- and a body standing does not."""
  from pluggybot.evaluation import attempts as at
  from test_lid import stub_world
  task = (at.Task(chest=0) if grader == "lid" else
          at.Task(chest=0, body="humanoid", mount="counter", grader=grader))

  def skill(fall: bool):
    def routine(body):
      body.falls += int(fall)
      yield body.STILL
      return {"ok": True, "why": "it says it is done"}
    return routine
  build = stub_world if grader == "lid" else _stub_set_out
  fell = at.attempt(task, skill(True), build=build, budget_s=0.5)["verdict"]
  stood = at.attempt(task, skill(False), build=build, budget_s=0.5)["verdict"]
  assert not fell["ok"] and fell["metrics"]["falls"] == 1
  assert fell["reason"] == f"you fell, and a fall fails the try -- {stood['reason']}"
  assert stood["metrics"]["falls"] == 0 and not stood["reason"].startswith("you fell")


def test_a_checks_row_carries_each_hand_a_walk_kept_and_only_then(monkeypatch):
  """...`liftsKept` (#837; `Body.lifts_kept`), as a graded job's row does: a
  reading that holds every flight without one against its base knows a check's
  by it too -- and `liftsNear` (`Body.lifts_near`) alike."""
  kept = [{"t": 1.0, "hand": "left", "pushN": 2.5, "why": "out of time", "went": 0.0}]
  near = [{"t": 1.0, "hand": "left", "at": "way", "took": None}]
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  for acts in (kept, []):
    def skill(job, out, k):
      def routine(body):
        monkeypatch.setattr(type(body), "lifts_kept", acts)
        monkeypatch.setattr(type(body), "lifts_near", acts and near)
        yield body.STILL
      return routine
    monkeypatch.setattr(hc, "skill", skill)
    row = hc.fly("place", 0)
    assert row.get("liftsKept") == (acts or None)
    assert row.get("liftsNear") == (acts and near or None)


def test_a_checks_row_carries_the_half_turns_its_hands_kept(monkeypatch):
  """...and `halfTurns` (#837; `Body.half_turns`), read as its run ends: null,
  a reading of the half turn a hand keeps would count no check that used it.
  `fullOuts` (`Body.full_outs`) likewise."""
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)

  def skill(job, out, k):
    def routine(body):
      yield body.STILL
      monkeypatch.setattr(type(body), "half_turns", {"kept": 1})
      monkeypatch.setattr(type(body), "full_outs", {"ways": 2})
    return routine
  monkeypatch.setattr(hc, "skill", skill)
  row = hc.fly("place", 0)
  assert row["halfTurns"] == {"kept": 1} and row["fullOuts"] == {"ways": 2}


def test_a_checks_row_carries_its_floors_share_and_only_where_the_rule_is_on(monkeypatch):
  """...`floorShare` (#837; `Body.floor_share`), last in the row, and a row
  without the rule is as it was."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "floorShare" not in hc.fly("place", 0)
  mark = {"share": -0.02, "frames": 25, "used": 21, "points": 40}
  monkeypatch.setattr(StubBody, "floor_share", mark)
  assert hc.fly("place", 0)["floorShare"] == mark


def test_a_checks_row_says_where_a_low_things_flag_outlived_a_free_word_and_only_then(monkeypatch):
  """...`lowKept` (#837; `Body.low_kept`): a row without it is the flight as
  without that rule."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "lowKept" not in hc.fly("place", 0)
  acts = [{"t": 1.0, "cells": 1, "without": 0.425, "m": None}]
  monkeypatch.setattr(StubBody, "low_kept", acts)
  assert hc.fly("place", 0)["lowKept"] == acts


def test_a_checks_row_says_where_the_cameras_head_height_acted_and_only_then(monkeypatch):
  """...`headKept` (#837; `Body.head_kept`): a row without it is the flight as
  at the LIDAR's number."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "headKept" not in hc.fly("place", 0)
  acts = [{"t": 1.0, "act": "stopped", "m": 0.28, "without": None}]
  monkeypatch.setattr(StubBody, "head_kept", acts)
  assert hc.fly("place", 0)["headKept"] == acts


def test_a_checks_row_says_which_walks_its_memory_judged_for_a_leaning_look_and_only_then(monkeypatch):
  """...`leanWalks` (#837; `Body.lean_walks`): a row without it is the flight
  as when each such walk was refused."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "leanWalks" not in hc.fly("place", 0)
  acts = [{"t": 1.0, "deg": -43.6, "m": None}]
  monkeypatch.setattr(StubBody, "lean_walks", acts)
  assert hc.fly("place", 0)["leanWalks"] == acts


def test_every_checks_row_says_how_long_the_body_hung_by_an_arm(monkeypatch):
  """...`hungS` (#837; `Body.hung_s`), in every row, 0.0 where nothing hung: at
  0.0 the flight is the one without the hung arm's rule, which writes nothing
  else while the walk goes on."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert hc.fly("place", 0)["hungS"] == 0.0
  monkeypatch.setattr(StubBody, "hung_s", 12.34)
  assert hc.fly("place", 0)["hungS"] == 12.34


def test_a_checks_row_says_how_far_its_stands_count_parted(monkeypatch):
  """...`middleCm` (#837; `Body.middle_m`), where its legs held the middle
  between its soles: a row without it is the flight as without that rule."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "middleCm" not in hc.fly("place", 0)
  monkeypatch.setattr(StubBody, "middle_m", 0.0417)
  assert hc.fly("place", 0)["middleCm"] == 4.2


def test_a_checks_row_says_what_its_walls_paid_back_and_only_then(monkeypatch):
  """...`wallsPaid` (#837; `Body.walls_paid`): a row without it is the flight
  as without the walls it remembers."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "wallsPaid" not in hc.fly("place", 0)
  paid = [{"t": 7.0, "by": [{"wall": "+x", "at": [27.38, 1.2], "cm": 6.1}]}]
  monkeypatch.setattr(StubBody, "walls_paid", paid)
  assert hc.fly("place", 0)["wallsPaid"] == paid


def test_a_checks_row_says_where_a_finds_search_went_on_and_only_then(monkeypatch):
  """...`searchesOpened` (#837; `Body.searches_opened`): a row without it is the
  flight as without those rules."""
  from pluggybot.body import StubBody
  monkeypatch.setattr(hc.at, "builder", lambda *a, **kw: _stub_set_out)
  monkeypatch.setattr(hc, "skill", lambda job, out, k: lambda body: iter([body.STILL]))
  assert "searchesOpened" not in hc.fly("place", 0)
  acts = [{"t": 1.0, "act": "way", "near": [1.0, 2.0], "at": [3.0, 4.0]}]
  monkeypatch.setattr(StubBody, "searches_opened", acts)
  assert hc.fly("place", 0)["searchesOpened"] == acts


def test_a_check_is_judged_as_measured_and_shown_rounded():
  """Shown rounded, a number is judged as measured: a drawer 14.96 cm out
  is short of 15, though it shows as 0.150 (#525) -- and a cube under the
  mat's top is as far off it as one over it."""
  assert not drawer.eval_drawer(_drawer(mostM=0.1496, outAtCallM=0.1496, outM=0.1496))[0]
  assert not door.eval_door(_door(mostDeg=49.996, angleAtCallDeg=49.996, angleDeg=49.996))[0]
  assert not place.eval_place(_cube(offM=0.0254))[0]
  assert not place.eval_place(_cube(aboveM=-0.01))[0]


def test_a_cube_lies_flat_on_any_face():
  """It is a cube: every face is a bottom -- read off one, a cube set down
  flat on another rested "tipped 180 deg" (#525)."""
  q = np.zeros(4)
  for axis, deg, want in (((1, 0, 0), 0, 0), ((1, 0, 0), 90, 0), ((1, 0, 0), 180, 0),
                          ((0, 1, 0), 270, 0), ((0, 0, 1), 30, 0), ((1, 0, 0), 45, 45),
                          ((0, 1, 0), 20, 20), ((0, 1, 0), 110, 20)):
    mujoco.mju_axisAngle2Quat(q, np.array(axis, dtype=float), math.radians(deg))
    assert math.degrees(place.resting_tilt(q)) == pytest.approx(want, abs=1e-6), (axis, deg)
  # ...as the grader's snapshot reads it: a cube upside down on the mat
  m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body name="cube_mat"><geom name="cube_mat" type="box" size=".04 .04 .002"/>'
    '</body><body name="cube" pos="0 0 .015" quat="0 1 0 0"><geom name="cube" type="box" '
    'size=".013 .013 .013"/></body></worldbody></mujoco>')
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  assert place.measure(m, d)["tiltDeg"] == pytest.approx(0.0, abs=1e-6)


def test_a_check_pays_nothing_and_is_shown_to_no_mind():
  rows = json.loads((SRC / "economy" / "challenges.json").read_text())["tasks"]
  for job in ("drawer", "door", "place"):
    row = rows[job]
    assert row["base"] == 0 and row.get("bonus", 0) == 0 and row["shown"] is False, job
    assert job in scoring.EVALUATORS and job in scoring.SAMPLERS, job
  assert hc.JOBS.keys() <= {"lid", *scoring.EVALUATORS}
  assert lid.TIME_LIMIT_S == drawer.TIME_LIMIT_S == door.TIME_LIMIT_S == place.TIME_LIMIT_S


# ---- the door's latch ---------------------------------------------------------------


def _cupboard():
  """The cupboard alone on a floor, its tip untagged: the latch's physics
  without the house."""
  spec = mujoco.MjSpec.from_string(
    '<mujoco><option timestep="0.002"/><worldbody>'
    '<geom name="floor" type="plane" size="2 2 0.1"/></worldbody></mujoco>')
  dr.attach_cupboard(spec, dr.Hinge(), (0.0, 0.0), tags=False)
  m = spec.compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  return m, d, dr.Door(m, d, dr.Hinge())


def _run(m, d, act, seconds, lever=None, door_torque=0.0):
  lv = m.jnt_dofadr[m.joint("door_lever_pivot").id]
  dd = m.jnt_dofadr[m.joint("door_hinge").id]
  for _ in range(int(seconds / m.opt.timestep)):
    act.sense(m, d)
    d.qfrc_applied[lv] = 0.0 if lever is None else lever
    d.qfrc_applied[dd] += door_torque
    mujoco.mj_step(m, d)


def test_the_door_is_bolted_until_its_lever_is_pressed_then_kicked_ajar_and_rebolted_shut():
  m, d, act = _cupboard()
  # bolted: pulled open with the lever up, it stays shut
  _run(m, d, act, 0.5, door_torque=0.5)
  assert act.angle(d) < dr.SHUT_RAD + 0.01 and act.bolted
  # pressed past the trip, the latch frees it and its kick sets it ajar
  _run(m, d, act, 0.5, lever=1.5)
  assert act.pressed(d) > dr.UNLATCH_RAD and not act.bolted
  _run(m, d, act, 2.0)
  assert dr.KICK_RAD / 2 < act.angle(d) < dr.KICK_RAD + math.radians(1.0)
  assert not act.bolted and act.flags["latched"] is False
  # ...the lever back up does not catch it while it stands open
  assert act.pressed(d) < dr.UNLATCH_RAD and not act.bolted
  # shut again with the lever up, it bolts
  _run(m, d, act, 1.0, door_torque=-0.6)
  assert act.bolted
  # ...and a door held shut while its lever is pressed and let go -- the
  # hand that pressed it holding it shut -- is free once let go: the latch
  # stays tripped until the door has stood ajar
  m, d, act = _cupboard()
  _run(m, d, act, 0.5, lever=1.5, door_torque=-0.5)
  _run(m, d, act, 0.5, door_torque=-0.5)
  assert act.pressed(d) < dr.UNLATCH_RAD and act.angle(d) <= dr.SHUT_RAD
  _run(m, d, act, 2.0)
  assert act.angle(d) > dr.KICK_RAD / 2 and not act.bolted


# ---- the set-outs ---------------------------------------------------------------------


def test_the_set_outs_are_seeded_and_inside_their_ranges():
  start = ct.START[0] + ct._stance_ahead()
  for k in hc.SET_OUTS:
    so = ct.door_set_out(k)
    assert so == ct.door_set_out(k)
    tip = np.array(dr.KNOB_AT)
    c, s = math.cos(so.cupboard[2]), math.sin(so.cupboard[2])
    x = so.cupboard[0] + c * tip[0] - s * tip[1] - start
    y = so.cupboard[1] + s * tip[0] + c * tip[1] - ct.START[1]
    assert ct.DOOR_AHEAD[0] - 1e-9 <= x <= ct.DOOR_AHEAD[1] + 1e-9
    assert ct.DOOR_LEFT[0] - 1e-9 <= y <= ct.DOOR_LEFT[1] + 1e-9
    cube = ct.cube_set_out(k)
    ahead, left = cube.mat[0] - cube.cube[0], cube.mat[1] - cube.cube[1]
    assert ct.MAT_AHEAD[0] - 1e-9 <= ahead <= ct.MAT_AHEAD[1] + 1e-9
    assert ct.MAT_LEFT[0] - 1e-9 <= left <= ct.MAT_LEFT[1] + 1e-9
    assert ct.CUBE_AHEAD[0] - 1e-9 <= cube.cube[0] - start <= ct.CUBE_AHEAD[1] + 1e-9
    so = ct.drawer_set_out(k)
    assert so == ct.drawer_set_out(k)
    c, s = math.cos(so.cabinet[2]), math.sin(so.cabinet[2])
    knob = np.array(dw.KNOB_AT)
    x = so.cabinet[0] + c * knob[0] - s * knob[1] - start
    y = so.cabinet[1] + s * knob[0] + c * knob[1] - ct.START[1]
    assert ct.KNOB_AHEAD[0] - 1e-9 <= x <= ct.KNOB_AHEAD[1] + 1e-9
    assert ct.KNOB_LEFT[0] - 1e-9 <= y <= ct.KNOB_LEFT[1] + 1e-9


def test_a_set_outs_place_is_not_its_props_hidden_draw():
  """Off one seed, the furthest cube was always the heaviest, its weight
  read off where it stood (#525); every set-out draws off a stream of its
  own, never its prop's, nor its neighbour's."""
  from pluggybot.activity import cube as cb
  ks = range(16)

  def ahead(seed, *ranges):
    return [ct._drawn(k, seed, *ranges)[0][0] for k in ks]
  pairs = ((ahead(ct.CUBE_SEED, ct.CUBE_AHEAD, ct.CUBE_LEFT), [cb.draw(k).cube_kg for k in ks]),
           (ahead(ct.DRAWER_SEED), [dw.draw(k + 1).friction for k in ks]),
           (ahead(ct.DOOR_SEED, ct.DOOR_AHEAD, ct.DOOR_LEFT), [dr.draw(k + 1).friction for k in ks]))
  for placed, hidden in pairs:
    assert abs(np.corrcoef(placed, hidden)[0, 1]) < 0.9


# ---- the tally ------------------------------------------------------------------------


def test_a_jobs_bar_is_read_only_where_every_set_out_flew():
  def row(job, k, ok):
    return {"task": {"grader": job, "chest": k}, "verdict": {"ok": ok}}
  rows = [row("door", k, k != 3) for k in hc.SET_OUTS]
  rows += [row("lid", k, k < hc.BAR - 1) for k in hc.SET_OUTS]
  rows += [row("drawer", 0, True), {"task": {"grader": "place", "chest": 0}, "error": "x"}]
  got = hc.tally(rows)
  assert got["door"]["met"] is True and 3 not in got["door"]["passed"]
  assert got["lid"]["met"] is False
  assert got["drawer"]["met"] is None and got["place"] == {"flown": [], "passed": [],
                                                           "met": None}
  # ...met at the bar itself, and read nowhere a set-out did not fly
  rows = [row("door", k, k < hc.BAR) for k in hc.SET_OUTS]
  rows += [row("lid", k, True) for k in hc.SET_OUTS[:-1]]
  got = hc.tally(rows)
  assert got["door"]["met"] is True and got["lid"]["met"] is None
  # ...over the check's own set-outs alone, each once: one flown twice
  # passes only where both did
  rows = [row("drawer", k, k in (2, 5)) for k in hc.SET_OUTS]
  rows += [row("drawer", k, True) for k in range(8, 16)]
  rows += [row("drawer", 2, True), row("drawer", 0, True)]
  got = hc.tally(rows)
  assert got["drawer"] == {"flown": list(hc.SET_OUTS), "passed": [2, 5], "met": False}


def test_a_checks_activity_senses_and_its_grader_watches_its_attempt():
  """The door's latch is its activity's, sensed every step -- unsensed it
  stays bolted for good -- and the attempt is graded by the door's grader."""
  from pluggybot.evaluation import attempts as at
  world = at.set_out(at.Task(chest=0, body="humanoid", mount="counter", grader="door"))
  try:
    sensed, sense = [], world.activity.sense
    world.activity.sense = lambda m, d: sensed.append(1) or sense(m, d)
    row = at.attempt_in(world, lambda body: body.hold_routine(0.01), budget_s=1.0, hold_s=0.01)
    assert sensed and row["verdict"]["ok"] is False and "angleDeg" in row["verdict"]["metrics"]
  finally:
    world.close()


def test_spots_edges_read_a_turned_cubes_turn():
  """Every check's grip takes its turn off the tag's edges: read mirrored,
  a cube turned 28 deg read -30 (#525)."""
  from pluggybot.evaluation import attempts as at

  def fold(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4
  world = at.set_out(at.Task(chest=3, body="humanoid", mount="counter", grader="place"))
  try:
    body, got = world.body, None
    for down in st.SPOT_GAZES:
      if down:
        body.run(body.gaze_routine(down))
      body.run(body.hold_routine(st.SPOT_STILL_S))
      got = body.spot(56)
      if got:
        break
    q = world.data.xquat[world.model.body("cube").id]
    true = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    assert abs(fold(true)) > math.radians(10)          # the premise: a turned cube
    read = math.atan2(got["edge"][1], got["edge"][0])
    assert abs(fold(read - true)) < math.radians(3.0)
  finally:
    world.close()


@pytest.mark.parametrize("job", ["drawer", "door", "place"])
def test_a_checks_watch_and_snapshot_are_its_graders(job):
  from pluggybot.evaluation import attempts as at
  watching, snapshot = at.WATCHED[job]
  assert watching.__module__ == f"pluggybot.challenge.{job}"
  assert snapshot.__module__ == f"pluggybot.challenge.{job}"


# ---- 7. the lid's grip clears its lid (#560's stage (c3)) -------------------------------


def _lid_scene():
  """The chest alone on a floor, its handle settled as it hangs, and a hand's two pads as its
  jaws close them on the knob (`humanoid.model._jaw`): a mocap body, the grip its origin."""
  from pluggybot.activity import chest as ch
  from pluggybot.humanoid import parts as hp
  spec = mujoco.MjSpec.from_string('<mujoco><option timestep="0.002"/><worldbody>'
                                   '<geom type="plane" size="1 1 0.1"/></worldbody></mujoco>')
  ch.attach_chest(spec, ch.draw(0), (0.0, 0.0), 0.0, tags=False)
  hand, pad = spec.worldbody.add_body(name="hand", mocap=True), hp.GRIPPER.pad_half
  for k in (1, -1):
    hand.add_geom(name=f"pad{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(pad),
                  pos=[k * (ch.KNOB + pad[0]), 0.0, 0.0], contype=0, conaffinity=0)
  m = spec.compile()
  d = mujoco.MjData(m)
  for _ in range(3000):
    mujoco.mj_step(m, d)
  return m, d


def _boxes_overlap(m, d, g1, g2) -> bool:
  """Two box geoms overlapping, by separating axes (`mj_geomDistance` read two boxes 1.1 cm
  apart as touching)."""
  t = d.geom_xpos[g2] - d.geom_xpos[g1]
  ra, rb = d.geom_xmat[g1].reshape(3, 3), d.geom_xmat[g2].reshape(3, 3)
  axes = [*ra.T, *rb.T, *(np.cross(a, b) for a in ra.T for b in rb.T)]
  return all(abs(t @ ax) <= (np.abs(ra.T @ ax) @ m.geom_size[g1] + np.abs(rb.T @ ax) @ m.geom_size[g2])
             for ax in (a / np.linalg.norm(a) for a in axes if np.linalg.norm(a) > 1e-9))


def _pads_meet_lid_deg(m, d0, grip, rot):
  """The first lid angle, deg, at which a pad meets the lid or the pin's bracket, the hand at
  `grip` and turned `rot` off the knob at rest -- the lid raised with the handle kept at its
  turn in the world, as the hand holds it -- or None by 75."""
  d = mujoco.MjData(m)
  d.qpos[:] = d0.qpos
  hinge, pin = (m.jnt_qposadr[m.joint(f"chest_{j}").id] for j in ("hinge", "pin"))
  knob = m.geom("chest_knob").id
  off = np.asarray(grip) - d0.geom_xpos[knob]
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, np.asarray(rot, dtype=float).ravel())
  pads = [m.geom(f"pad{k}").id for k in (1, -1)]
  hit = [m.geom("chest_lid").id, m.geom("chest_bracket").id]
  for deg in np.arange(0.0, 75.0, 0.5):
    d.qpos[hinge], d.qpos[pin] = math.radians(deg), d0.qpos[pin] - math.radians(deg)
    mujoco.mj_kinematics(m, d)
    d.mocap_pos[0], d.mocap_quat[0] = d.geom_xpos[knob] + off, quat
    mujoco.mj_kinematics(m, d)
    if any(_boxes_overlap(m, d, p, g) for p in pads for g in hit):
      return float(deg)
  return None


def _lid_grips(m, d0, far: float, out: bool = False) -> list:
  """Each grip the lid's procedure reaches for (its place and turn, a tilt each, every reach
  refused so it tries them all), its knob's tag -- the top face, as `spot` reads it at the
  counter -- read `far` m further from the robot than it is, the robot square to the chest:
  each reach refused with nothing moved, or (`out`) stopped short, the hand out where it
  stopped."""
  from pluggybot.body import StubBody
  from test_hands import _bare, _fly
  knob = m.geom("chest_knob").id
  c, r = d0.geom_xpos[knob], d0.geom_xmat[knob].reshape(3, 3)
  up = r[:, 2] if r[2, 2] > 0.5 else -r[:, 2]
  # ...the robot standing 0.45 m before the knob, so a hand stopped out reads out (`left.x`, its
  # stance frame); `spot` reads the believed world, and its grips come back in it -- the chest's
  # frame: counted twice, every grip landed 0.45 m past the knob and met no lid (#708's review)
  back = 0.45
  seen = {"x": c[0] + 0.013 * up[0] + far, "y": c[1] + 0.013 * up[1],
          "z": c[2] + 0.013 * up[2], "normal": list(-up), "edge": list(r[:, 1]), "range": 0.5}

  class Seeing(StubBody):
    def __init__(self, *a, **kw):
      super().__init__(*a, **kw)
      self.reaches = []

    def spot(self, tag, at_height=None):
      return dict(seen) if tag == 53 else None

    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                      turns=None, refuse=False):
      self.reaches.append((np.asarray(pos, dtype=float), np.asarray(rot, dtype=float)))
      if out:
        self.hands[side] = tuple(pos)
      self._why[side] = "stopped short" if out else "out of reach"
      return False
      yield
  body = Seeing(*_bare(), pose=(-back, 0.0, 0.0))
  _fly(hc.JOBS["lid"], body)
  return body.reaches


def test_the_lids_grip_clears_its_lid_up_the_arc_and_holds_the_whole_knob():
  """⚠ AIMED AT THE KNOB'S MIDDLE, ITS PADS MET THE RISING LID (#560's stage (c3); SimNotes,
  "The chest's grip"). At every tilt the procedure tries, read 0.9 cm far -- the grips landed
  that much past their aim at the median -- its grip clears the lid past where its lift ends
  (61-63 deg); read true, the knob's far corner is still short of the pads' tips."""
  from pluggybot.activity import chest as ch
  from pluggybot.humanoid import parts as hp
  m, d0 = _lid_scene()
  knob = m.geom("chest_knob").id
  r = d0.geom_xmat[knob].reshape(3, 3)
  far, true = _lid_grips(m, d0, far=0.009), _lid_grips(m, d0, far=0.0)
  assert len(far) == len(true) == 6
  for grip, rot in far:
    met = _pads_meet_lid_deg(m, d0, grip, rot)
    assert met is None or met > 63.0, met
  for grip, rot in true:
    fingers = -rot[:, 2]
    tip = (d0.geom_xpos[knob] - grip) @ fingers + ch.KNOB * np.abs(r.T @ fingers).sum()
    assert tip <= hp.GRIPPER.pad_half[2], tip



def test_the_lids_reach_that_stopped_short_turns_its_grip_toward_the_middle_before_its_tilts():
  """⚠ THE LID'S FIRST REACH THAT STOPPED SHORT -- ITS HAND OUT WHERE IT STOPPED -- IS TRIED
  ONCE MORE AT THE SAME TILT WITH ITS GRIP 5 DEG TOWARD THE ROBOT'S MIDDLE, BEFORE ITS TILTS GO ON
  (#708; SimNotes, "The door's reach the stop sends back"): a first way out stopped on the
  counter's edge (`reach.OUT_TIP_NM`) went to the next tilt up, which let a lid fall or never
  opened it; turned toward the middle the grip plans a shallower crouch, square. A reach REFUSED
  with nothing moved tilts as it did: after three refusals the grip so turned found a plan whose
  lift let a lid fall. At 5 deg the pads clear the rising lid past where its lift ends (at 10
  they met it at 62 deg)."""
  m, d0 = _lid_scene()

  def tilts_and_turns(grips):
    fingers = [-rot[:, 2] for _, rot in grips]
    return ([round(math.degrees(math.asin(f[2]))) for f in fingers],
            [round(math.degrees(math.atan2(f[1], f[0]) - math.atan2(fingers[0][1], fingers[0][0])))
             for f in fingers])

  assert tilts_and_turns(_lid_grips(m, d0, far=0.0)) == ([15, 25, 5, 34, -5, 44], [0] * 6)
  assert tilts_and_turns(_lid_grips(m, d0, far=0.0, out=True)) == (
    [15, 15, 25, 5, 34, -5], [0, -5, 0, 0, 0, 0])
  for grip, rot in _lid_grips(m, d0, far=0.009, out=True)[1:2]:
    met = _pads_meet_lid_deg(m, d0, grip, rot)
    assert met is None or met > 63.0, met


# ---- 8. the table's reference: its grips and its moves (#560) ----------------------------


def _open_hands() -> dict:
  """Each hand's solid parts round its grip, its jaws open, as the robot's drawing compiles them
  (`models/humanoid.xml`): its palm and its two pads, each a box -- its middle and its axes in
  the grip's frame, its half sizes."""
  from pluggybot.humanoid import model as hm
  from pluggybot.humanoid import parts as hp
  m = mujoco.MjModel.from_xml_path(hm.MODEL_XML)
  d = mujoco.MjData(m)
  for side in hm.SIDES:
    for jaw in hm.JAWS:
      d.qpos[m.jnt_qposadr[m.joint(f"{side}_{jaw}").id]] = hp.GRIPPER.stroke / 2
  mujoco.mj_kinematics(m, d)
  hands = {}
  for side in hm.SIDES:
    grip = m.site(f"{side}_grip").id
    at, axes = d.site_xpos[grip], d.site_xmat[grip].reshape(3, 3)
    hands[side] = [(axes.T @ (d.geom_xpos[g] - at), axes.T @ d.geom_xmat[g].reshape(3, 3),
                    m.geom_size[g].copy())
                   for g in (m.geom(n).id for n in (f"{side}_gripper",
                                                    *(f"{side}_{jaw}_pad" for jaw in hm.JAWS)))]
  return hands


def _table_world():
  """The cup and the fork as the dishware draws them, where the set-out's middle puts them
  (the start's stance frame), and each open hand a mocap body, its origin its grip."""
  from pluggybot.activity import dishware as dish
  tags = _table_tags()
  spec = mujoco.MjSpec.from_string("<mujoco/>")
  dish.attach_cup(spec, tags[91][:2], 0.0, ct.TABLE_H, 0.25, 1.0, tags=False)
  dish.attach_fork(spec, tags[92][:2], 0.0, ct.TABLE_H, 0.08, 1.0, tags=False)
  for side, parts in _open_hands().items():
    hand = spec.worldbody.add_body(name=f"{side}_hand", mocap=True)
    for i, (at, axes, half) in enumerate(parts):
      quat = np.zeros(4)
      mujoco.mju_mat2Quat(quat, axes.ravel())
      hand.add_geom(name=f"{side}_part{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half),
                    pos=list(at), quat=list(quat), contype=0, conaffinity=0)
  m = spec.compile()
  return m, mujoco.MjData(m)


def _box_gap(m, d, g1, g2) -> float:
  """How far apart two box geoms are, m, 0 where they meet: their nearest two points, a least
  squares bounded to each box (MuJoCo's own distance read boxes 1.1 cm apart as touching, and
  some 8 cm off)."""
  from scipy.optimize import lsq_linear
  edges = np.hstack([d.geom_xmat[g1].reshape(3, 3) * m.geom_size[g1],
                     -d.geom_xmat[g2].reshape(3, 3) * m.geom_size[g2]])
  t = d.geom_xpos[g2] - d.geom_xpos[g1]
  x = lsq_linear(edges, t, bounds=(-1.0, 1.0), method="bvls").x
  return float(np.linalg.norm(edges @ x - t))


def _hand_gaps(m, d, side, grip, rot, piece: str) -> list:
  """How far each part of the open hand at `grip`, turned `rot`, is from a piece, m -- its palm,
  then its pads: the cup's cylinder by MuJoCo's own distance, exact against a box and less than
  0 where the part cuts in; the fork's boxes by `_box_gap`."""
  mocap = m.body_mocapid[m.body(f"{side}_hand").id]
  d.mocap_pos[mocap] = grip
  mujoco.mju_mat2Quat(d.mocap_quat[mocap], np.asarray(rot, dtype=float).ravel())
  mujoco.mj_kinematics(m, d)
  parts = [m.geom(f"{side}_part{i}").id for i in range(3)]
  if piece == "cup":
    return [mujoco.mj_geomDistance(m, d, g, m.geom("cup").id, 0.5, np.zeros(6)) for g in parts]
  return [min(_box_gap(m, d, g, m.geom(f"fork_{p}").id) for p in ("handle", "head"))
          for g in parts]


def _table_tags() -> dict:
  """Each tag where the table's set-out's middle puts it, the start's stance frame (the
  soles `TABLE_GAP` out of the table's edge): the card's on its face, the plate's on its
  floor, the cup's on its lid, the fork's on its handle (`counter.TABLE_SOURCES`)."""
  from pluggybot.activity import dishware as dish
  gap, h = ct.TABLE_GAP, ct.TABLE_H
  at = {n: (x + gap, y) for n, ((x, y), _, _) in ct.TABLE_SOURCES.items()}
  return {93: (ct.CARD_IN + gap - dish.CARD[1], 0.0, h + dish.CARD[2]),
          90: (*at["plate"], h + dish.PLATE_FLOOR_T),
          91: (*at["cup"], h + dish.CUP_H),
          92: (*at["fork"], h + 2 * dish.HANDLE[2])}


def _table_flown(hide=None, drift=0.0, slow=None, refused=None):
  """Our table procedure on a stub that does every move at once, as asked, and sees each tag
  where the set-out's middle puts it -- but where `hide(tag, body)` says -- each step turning
  `drift` rad more than it asked, as a live one does, and each reach taking the seconds
  `slow(side, n)` gives its side's n-th (1 the first), and the right hand's first `move_hand`
  down held back where it is and put in `refused`, where a list is given: each grip it shut (the hand, where,
  turned how, at what squeeze), each verb as it began (its arguments and where each hand was),
  and the run."""
  from pluggybot.body import StubBody
  from test_hands import _bare, _Life
  tags = _table_tags()

  class Seeing(StubBody):
    def __init__(self, *a, **kw):
      super().__init__(*a, **kw)
      self.turns, self.shuts, self.reached = {}, [], {}

    def spot(self, tag, at_height=None):
      if int(tag) not in tags or (hide is not None and hide(int(tag), self)):
        return None
      x, y, z = tags[int(tag)]
      return {"x": x, "y": y, "z": z, "normal": [0.0, 0.0, -1.0], "edge": [1.0, 0.0, 0.0],
              "range": 0.5}

    def step_routine(self, ahead, left=0.0, turn=0.0, patience=15.0):
      return (yield from super().step_routine(ahead, left, turn + drift, patience))

    def reach_routine(self, side, pos, rot=None, **kw):
      self.turns[side] = np.asarray(rot, dtype=float)
      self.reached[side] = self.reached.get(side, 0) + 1
      if slow is not None and slow(side, self.reached[side]) > 0.0:
        yield from self.hold_routine(slow(side, self.reached[side]))
      return (yield from super().reach_routine(side, pos, rot, **kw))

    def move_hand_routine(self, side, pos, *a, **kw):
      if refused == [] and side == "right" and pos[2] < self.hand_at(side)[2] - 0.05:
        refused.append(tuple(pos))
        return {"why": "held back", "seconds": 0.0, "moved": 0.0, "dx": 0.0, "dy": 0.0,
                "dz": 0.0}
      return (yield from super().move_hand_routine(side, pos, *a, **kw))

    def grip_routine(self, side, closed, force=None):
      if closed:
        self.shuts.append((side, np.asarray(self.hand_at(side), dtype=float), self.turns[side],
                           force))
      return (yield from super().grip_routine(side, closed, force))
  body = Seeing(*_bare())
  life, log = _Life(body), []
  life.verb_began = lambda count, line, verb, values: log.append(
    (verb, dict(values), {s: np.asarray(body.hand_at(s), dtype=float) for s in ("left", "right")}))
  # ...each arm's roll-out (`move`) left out: it turns a live stance, and a stub has no joint
  source = "".join(line for line in hc.JOBS["table"].splitlines(keepends=True)
                   if not line.strip().startswith("move("))
  facts = st.hand_facts()
  ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(source, facts), facts))
  return body, ran, log


def test_the_tables_grips_clear_what_they_must():
  """⚠ EACH GRIP ITS OWN CLEARANCE (#560; SimNotes, "The table's reference on the waist"), the
  set-out at its middle and the hand as its drawing compiles: aimed 3 cm short of the cup's
  middle, no part of the open hand is in the cup -- at the middle its palm cuts into the lid,
  and the cup tipped; the plate's wall gripped 1.5 cm in, the open pads stay 2 cm off the fork
  waiting beside it -- at the wall they came within 5 mm and brushed the fork over."""
  body, ran, _ = _table_flown()
  assert ran["ok"], ran
  (side_c, cup, rot_c, _), (side_p, plate, rot_p, _), (side_f, _, _, _) = body.shuts[:3]
  assert (side_c, side_p, side_f) == ("right", "left", "left")
  tags = _table_tags()
  m, d = _table_world()
  assert min(_hand_gaps(m, d, side_c, cup, rot_c, "cup")) > 0.0
  assert _hand_gaps(m, d, side_c, (*tags[91][:2], cup[2]), rot_c, "cup")[0] < 0.0  # its middle
  assert min(_hand_gaps(m, d, side_p, plate, rot_p, "fork")[1:]) >= 0.015
  wall = (plate[0], tags[90][1] + 0.081, plate[2])    # its wall's inner face, as before
  assert min(_hand_gaps(m, d, side_p, wall, rot_p, "fork")[1:]) < 0.01


def _moves(log, side, start):
  """The hand's moves from `start` in the log: (index, verb, arguments)."""
  return [(i, v, a) for i, (v, a, _) in enumerate(log)
          if i >= start and a.get("hand") == side and v in ("reach", "move_hand", "pull",
                                                            "withdraw")]


def _straight(a, sign) -> bool:
  """A pull straight up (`sign` 1) or down (-1)."""
  return math.hypot(a["dx"], a["dy"]) < 1e-6 and a["dz"] * sign > 0


def test_the_tables_hand_reaches_its_grip_and_takes_and_leaves_each_piece_by_a_pull():
  """⚠ HOW OUR TABLE'S HAND MOVES (#560; SimNotes, "The table's reference on the waist"), each
  a fix flown: the plate's and the fork's reaches are aimed at their grips, the hand shut
  where the reach left it (#627: the reach plans where the robot stands; planned on a statue
  ahead of it, they were aimed 3 cm on and pulled back) -- and the cup's 10 cm over it (the
  reach's own way in tipped it), its hand brought down straight onto it by a `move_hand`, by
  no pull that gives across its way (SimNotes, "The table's cup, met by a jaw"); each piece is lifted straight up by a pull (a carry takes only a
  posture its statue reaches), where it goes is read again once it is up (the stance turns
  0.7-1.9 deg between a read and its set-down), and the hand leaves it straight up by a pull,
  its jaws opened first (carried back as well, it took another posture and dragged the plate
  by its wall; lifted as the jaws still opened, a pad rolled the fork over)."""
  body, ran, log = _table_flown()
  assert ran["ok"], ran
  shuts = [i for i, (v, _, _) in enumerate(log) if v == "close_hand"]
  assert [log[i][1]["hand"] for i in shuts] == ["right", "left", "left"]
  for i, landmark in zip(shuts, (90, 93, 93)):
    side = log[i][1]["hand"]
    grip = log[i][2][side]
    reach = max(j for j, v, _ in _moves(log, side, 0) if j < i and v == "reach")
    aimed = log[reach + 1][2][side] - grip            # where the reach left the hand
    way_in = [(v, a) for j, v, a in _moves(log, side, reach + 1) if j < i]
    if side == "right":
      # ...what the reach's band left to go, under a pull's least 1 cm, a `move_hand`
      assert way_in and all(v in ("pull", "move_hand") for v, _ in way_in), way_in
      assert way_in[-1][0] == "move_hand", way_in
      # ...over its grip, or as near it as the reach's shallow posture holds (a pull brings it)
      assert aimed[2] >= 0.09 and np.hypot(aimed[0], aimed[1]) < 0.02, aimed
      assert way_in[-1][1]["z"] == pytest.approx(grip[2]), (way_in[-1], grip)
      assert not any(a.get("give") for v, a in way_in if v == "pull"), way_in
    else:
      assert not way_in and np.abs(aimed).max() < 1e-6, (way_in, aimed)
    after = _moves(log, side, i + 1)
    lift, v, a = after[0]
    assert v == "pull" and _straight(a, 1), (v, a)
    down = next(j for j, v_, a_ in after if v_ == "pull" and _straight(a_, -1))
    assert any(v_ == "spot" and a_["tag"] == landmark for v_, a_, _ in log[lift + 1:down])
    left = [(v_, a_) for v_, a_, _ in log[down + 1:down + 4]]
    assert [v_ for v_, _ in left] == ["open_hand", "wait", "pull"], left
    assert left[0][1]["hand"] == left[2][1]["hand"] == side and _straight(left[2][1], 1)


def test_a_cups_descent_its_move_leaves_short_is_a_pull_that_holds_its_line():
  """Where the `move_hand` down onto the cup ends short, a pull brings the hand down, HOLDING ITS
  LINE (`give` 0): giving across its way it slid 5-8 mm toward a jaw, of the 10 the jaws clear
  the cup by, and knocked the cup over (SimNotes, "The table's cup, met by a jaw")."""
  refused = []
  body, ran, log = _table_flown(refused=refused)
  assert ran["ok"] and refused, ran
  shut = next(i for i, (v, _, _) in enumerate(log) if v == "close_hand")
  down = [a for j, v, a in _moves(log, "right", 0) if j < shut and v == "pull"][-1]
  assert _straight(down, -1) and down["give"] == 0, down
  asked = np.array(refused[0])
  assert np.linalg.norm(log[shut][2]["right"] - asked) < 0.011, (log[shut][2]["right"], asked)


def _cup_laid_at(log) -> np.ndarray:
  """Where the right hand put the cup down: the hand as its jaws opened after they shut."""
  shut = next(i for i, (v, a, _) in enumerate(log) if v == "close_hand" and a["hand"] == "right")
  opened = next(i for i, (v, a, _) in enumerate(log)
                if i > shut and v == "open_hand" and a["hand"] == "right")
  return log[opened][2]["right"]


def test_the_lay_carries_what_it_read_through_the_turn_its_step_took():
  """⚠ WHAT THE LAY READ BEFORE ITS STEP IT CARRIES THROUGH THE STEP'S OWN TURN (#560; SimNotes,
  "The lay from the tour"): the cup is out of view from the stance, so where it is is read
  before the step -- its place from the plate's tag, as far from it as the cup's reach is long
  -- and a step aside turns the stance 0.5-2.5 deg, 0.8 cm at the cup a degree: a turn the
  step's own report gives to 0.2 deg. The cup's grip and where it is put down, turned 3.4 deg by
  the step here, land where a step that turned nothing puts them, to the 3 cm its grip stands
  short of the cup's middle (2 mm turned)."""
  straight, ran, log = _table_flown()
  assert ran["ok"], ran
  turned, ran2, log2 = _table_flown(drift=0.06)
  assert ran2["ok"], ran2
  assert np.linalg.norm(turned.shuts[0][1][:2] - straight.shuts[0][1][:2]) < 0.003
  assert np.linalg.norm(_cup_laid_at(log2)[:2] - _cup_laid_at(log)[:2]) < 0.004


def test_the_lay_turns_to_find_the_cup_its_first_look_loses():
  """⚠ THE CUP OUT OF VIEW AT THE FIRST LOOK (#560; SimNotes, "The lay from the tour"; it ended
  9 flights in 32 before anything moved): the lay turns a little to its right, reads the three
  tags from there, and carries what it read through the turn back -- the cup's grip where it
  is, the last millimetres the 3 cm its grip stands short of the cup's middle, turned."""
  body, ran, log = _table_flown(hide=lambda tag, b: tag == 91 and b.theta > -0.1)
  assert ran["ok"], ran
  assert body.stepped[0] == (0.0, 0.0, -0.17)
  turn_back = body.stepped[1]
  assert turn_back[2] == pytest.approx(0.17)
  straight, _, log0 = _table_flown()
  assert np.linalg.norm(body.shuts[0][1][:2] - straight.shuts[0][1][:2]) < 0.006
  assert np.linalg.norm(_cup_laid_at(log)[:2] - _cup_laid_at(log0)[:2]) < 0.006


def test_a_cup_reach_that_bows_out_of_the_plates_tags_view_goes_home_and_reaches_again_higher():
  """⚠ THE CUP'S SECOND TRY (#560; SimNotes, "The table's reference on the waist"): where the
  planner's pockets bowed the reach 0.55-0.8 rad, no tag was in view; with the plate's tag
  unseen while the first reach is out, the hand goes home and reaches 1.5 cm higher -- and
  grips where the reads put it, as the first try would."""
  body, ran, log = _table_flown(hide=lambda tag, b: tag == 90 and b.reached.get("right") == 1
                                and "right" in b.hands)
  assert ran["ok"], ran
  first, again = [(i, a) for i, v, a in _moves(log, "right", 0) if v == "reach"][:2]
  between = [(v, a.get("hand", a.get("tag"))) for v, a, _ in log[first[0] + 1:again[0]]]
  assert between == [("spot", 90), ("withdraw", "right")], between
  assert again[1]["z"] - first[1]["z"] >= 0.01
  seen, _, _ = _table_flown()
  assert np.allclose(body.shuts[0][1], seen.shuts[0][1], atol=1e-9)


def test_a_left_reach_that_took_more_than_3_1_s_is_taken_back_and_asked_again_from_home():
  """⚠ A LEFT REACH OVER 3.1 S IS ASKED ONCE MORE, THE ARM FROM HOME, BEFORE ITS JAWS SHUT (#799;
  SimNotes, "A fork's reach planned deep"): at a knife edge the fork's reach planned a square
  deep bow and stood in a crouch, 3.8-3.9 s where the turned stand took 2.4 -- and carried from
  there, the fork's pull swung into a deep bow turned the other way, its jaw or the torso onto
  the table's top. A reach under it is left as it reached."""
  def lefts(log):
    return [(v, a) for v, a, _ in log
            if a.get("hand") == "left" and v in ("reach", "withdraw", "close_hand")]
  _, ran, log = _table_flown()
  assert ran["ok"], ran
  plain = [v for v, _ in lefts(log)]
  assert plain == ["reach", "close_hand", "withdraw", "reach", "close_hand", "withdraw"], plain
  _, ran, log = _table_flown(slow=lambda side, n: 3.2 if (side, n) == ("left", 2) else 0.0)
  assert ran["ok"], ran
  fork = lefts(log)[3:]
  assert [v for v, _ in fork] == ["reach", "withdraw", "reach", "close_hand", "withdraw"], fork
  assert fork[0][1] == fork[2][1]
  _, ran, log = _table_flown(slow=lambda side, n: 3.0 if (side, n) == ("left", 2) else 0.0)
  assert ran["ok"], ran
  assert [v for v, _ in lefts(log)] == plain


# ---- the cube's procedure: its tries ------------------------------------------------------


#: The served cube's set-out where our walk leaves it, the start's stance frame: the cube's
#: top face's middle and the mat's (`storeroom.HANDLE_FROM_SPOT`, the mat 7 cm on).
CUBE_AT, MAT_AT = (0.43, 0.15, 0.806), (0.50, 0.15, 0.784)


def _cube_flown(fail_shut=0, lose_lift=0, held_lag=0.0, feet=(0.0, 0.0), unseen=()):
  """Our cube procedure on a stub that does every move at once, as asked, and sees the cube's
  tag and the mat's where the world has them (the start's frame: `spot` reads its own): its
  first `fail_shut` shuts hold nothing and its first `lose_lift` lifts lose what they held,
  its grip read held `held_lag` s on (the gripper's running mean); a try that failed moves
  its feet by `feet` (m, the start's frame) and leaves the tags in `unseen` out of view.
  Each verb as it began, and the run."""
  from pluggybot.body import StubBody
  from test_hands import _bare, _Life

  class Seeing(StubBody):
    def __init__(self, *a, **kw):
      super().__init__(*a, **kw)
      self.shuts = self.lifts = self.failed = 0
      self.lost_at = None

    def spot(self, tag, at_height=None):
      if int(tag) not in (56, 57) or (self.failed and int(tag) in unseen):
        return None
      x, y, z = CUBE_AT if int(tag) == 56 else MAT_AT
      return {"x": x, "y": y, "z": z, "normal": [0.0, 0.0, -1.0], "edge": [1.0, 0.0, 0.0],
              "range": 0.5}

    def _fail(self):
      if not self.failed:
        self.x, self.y = self.x + feet[0], self.y + feet[1]
      self.failed = 1

    def grip_routine(self, side, closed, force=None):
      held = yield from super().grip_routine(side, closed, force)
      if closed:
        self.shuts += 1
        if self.shuts <= fail_shut:
          self.grips[side] = False
          self._fail()
          return False
      return held

    def pull_routine(self, side, direction, limit_n, distance_m, speed=0.06, patience=30.0,
                     give=True, verb=False):
      out = yield from super().pull_routine(side, direction, limit_n, distance_m, speed,
                                            patience, give)
      if direction[2] > 0.5:
        self.lifts += 1
        if self.lifts <= lose_lift:
          self.grips[side], self.lost_at = False, float(self.data.time)
          self._fail()
      return out

    def gripped(self, side):
      lagging = self.lost_at is not None and float(self.data.time) < self.lost_at + held_lag
      return super().gripped(side) or lagging
  body = Seeing(*_bare())
  life, log = _Life(body), []
  life.verb_began = lambda count, line, verb, values: log.append((verb, dict(values)))
  facts = st.hand_facts()
  ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(hc.PLACE, facts), facts))
  return body, ran, log


def _reaches(log):
  return [a for v, a in log if v == "reach"]


def _in_frame(at, body):
  """A point of the start's frame in the frame the stub stands in at the end (it never turns)."""
  assert body.theta == 0.0
  return at[0] - body.x, at[1] - body.y


def _tilt(reach) -> float:
  return round(math.degrees(math.asin(-reach["fz"])))


def test_the_cubes_first_try_aims_at_the_read_its_step_carried():
  """⚠ THE FIRST TRY READS NOTHING AGAIN (#560; SimNotes, "The cube from the tour"): its aim is
  the read from 0.4 m, carried through the step by the step's own report, which lands 0.2-1.6 cm
  on from the cube's middle; read again first, the aim was true and the first reach took worse
  postures -- 13 placed of 22 where 17 had been."""
  body, ran, log = _cube_flown()
  assert ran["ok"], ran
  verbs = [v for v, _ in log]
  between = verbs[verbs.index("step") + 1:verbs.index("reach")]
  assert between == ["open_hand"], between


def test_a_cube_try_that_failed_reads_the_mat_and_the_cube_again_and_aims_where_it_now_is():
  """⚠ A FAILED TRY READS THE MAT AND THE CUBE AGAIN (#560; SimNotes, "The cube from the
  tour"): a reach that stops short or a shut on nothing moved the feet 3-7 cm, and every try
  after it aimed at the first read -- on the tree before, no flight that tried twice placed the
  cube at its second try, 15 of them. Read again, the next aims where the cube now is, 1 cm
  on along the fingers as the first try's read aims it, at 60 deg again, and the carry goes
  from the mat read in the same frame, 0.6 cm on and 0.5 cm right of the grip's offset (the
  jaws push the cube along them as they shut)."""
  body, ran, log = _cube_flown(fail_shut=1, feet=(0.02, -0.03))
  assert ran["ok"], ran
  first, again = _reaches(log)[:2]
  verbs = [(v, a.get("tag", a.get("hand"))) for v, a in log]
  between = verbs[verbs.index(("reach", "left")) + 1:]
  between = between[:between.index(("reach", "left"))]
  assert ("spot", 57) in between and ("spot", 56) in between, between
  x, y = _in_frame(CUBE_AT, body)
  assert (again["x"], again["y"]) == pytest.approx((x + 0.01, y), abs=1e-6)
  assert _tilt(again) == _tilt(first) == 60
  assert body.shuts == 2
  (carry,) = [a for v, a in log if v == "move_hand"]
  mx, my = _in_frame(MAT_AT, body)
  assert (carry["x"], carry["y"]) == pytest.approx((mx + 0.01 + 0.006, my - 0.005), abs=1e-6)


@pytest.mark.parametrize("unseen", [(57,), (56,)])
def test_a_retry_that_reads_one_tag_moves_the_other_as_that_one_seems_to_have_moved(unseen):
  """⚠ ONE TAG READ AGAIN CARRIES THE OTHER (#560's review): the feet's move after a failed
  try moves the cube and the mat alike in the frame, so the one read gives the other's place
  -- the cube's aim with the mat out of view, and the mat with the cube out of view. Read
  again only where both were seen, a fresh draw's mat out of view left the next try aiming
  where the cube had been, and its cube was set down 6 cm off."""
  body, ran, log = _cube_flown(fail_shut=1, feet=(0.02, -0.03), unseen=unseen)
  assert ran["ok"], ran
  again = _reaches(log)[1]
  x, y = _in_frame(CUBE_AT, body)
  assert (again["x"], again["y"]) == pytest.approx((x + 0.01, y), abs=1e-6)
  (carry,) = [a for v, a in log if v == "move_hand"]
  mx, my = _in_frame(MAT_AT, body)
  assert (carry["x"], carry["y"]) == pytest.approx((mx + 0.01 + 0.006, my - 0.005), abs=1e-6)


def test_a_lift_that_lost_the_cube_is_a_try_that_failed():
  """⚠ A LIFT THAT LEFT THE CUBE BEHIND TRIES AGAIN (#560; SimNotes, "The cube from the tour"):
  a shut on the cube's edge read held, its lift let go, and the procedure carried and set down
  nothing. Its hand read after the lift -- once the grip's running mean has had its 0.1 s
  (`arms.SQUEEZE_S`: a grip lost read held up to 40 ms on, #646) -- reading nothing held, it
  lets go, goes home, reads again and reaches again."""
  body, ran, log = _cube_flown(lose_lift=1, held_lag=0.04)
  assert ran["ok"], ran
  assert len(_reaches(log)) == 2 and body.shuts == 2, [v for v, _ in log]
  carried = [a for v, a in log if v == "move_hand"]
  assert len(carried) == 1                          # one carry: the cube the second try lifted


def test_the_cubes_tries_go_60_60_46_and_75_deg_and_its_budget_lets_the_fourth_end():
  """The tries' tilts (#560; SimNotes, "The cube from the tour"): second at 75 deg a try took
  12 s and moved the feet most, so 75 comes last; and 150 s of budget lets a fourth try end
  (the check grades its own 68 s)."""
  body, ran, log = _cube_flown(fail_shut=4)
  assert [_tilt(a) for a in _reaches(log)] == [60, 60, 46, 75]
  assert lang.compile_procedure(hc.PLACE, st.hand_facts()).budget_s == 150


#: The door check's set-out 3 as the stub reads it, the start's stance frame: the lever's tip's
#: tag (its face toward the robot, `spot`'s place) and the line along its top edge, 2.4 deg left.
LEVER_AT, LEVER_EDGE = (0.424, 0.174, 0.866), (0.999, 0.042, 0.0)


def _door_flown(stopped=0, refused=False):
  """Our door procedure on a stub that does every move at once, as asked, and sees the lever's
  tag where `LEVER_AT` has it: its first `stopped` reaches stop short -- or, `refused`, are refused
  with nothing moved. Each verb as it began."""
  from pluggybot.body import StubBody
  from test_hands import _bare, _Life

  class Seeing(StubBody):
    def __init__(self, *a, **kw):
      super().__init__(*a, **kw)
      self.reaches = 0

    def spot(self, tag, at_height=None):
      if int(tag) != dr.KNOB_TAG_ID:
        return None
      x, y, z = LEVER_AT
      return {"x": x, "y": y, "z": z, "normal": [1.0, 0.0, 0.0], "edge": list(LEVER_EDGE),
              "range": 0.5}

    def reach_routine(self, side, pos, rot=None, stiffness=1.0, patience=20.0, path=None,
                      turns=None, refuse=False):
      self.reaches += 1
      if self.reaches <= stopped:
        self._why[side] = "out of reach" if refused else "stopped short"
        return False
      return (yield from super().reach_routine(side, pos, rot, stiffness, patience, path, turns,
                                               refuse))
  body = Seeing(*_bare())
  life, log = _Life(body), []
  life.verb_began = lambda count, line, verb, values: log.append((verb, dict(values)))
  facts = st.hand_facts()
  ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(hc.DOOR, facts), facts))
  return ran, log


@pytest.mark.parametrize("refused", [False, True])
def test_the_doors_reach_stopped_short_turns_its_fingers_toward_the_middle_before_it_tilts(refused):
  """⚠ A DOOR REACH THAT STOPPED SHORT TRIES ITS FINGERS 10 DEG TOWARD THE ROBOT'S MIDDLE,
  UNTILTED, BEFORE IT TILTS THEM DOWN (#708; SimNotes, "The door's reach the stop sends
  back"): at the twelve of 192 set-outs where the lever reached square plans the deepest crouch
  with the waist turned 30 deg, every way out drags the open jaw over the counter's edge and
  into the door, and stopped there (`reach.OUT_TIP_NM`) the tilted retry's press and the move
  back took postures that bowed the robot onto the counter: fingers 10 deg to the right plan a
  shallower crouch square at all twelve. Then the tilts as before, 15 deg a try -- after a reach
  refused with nothing moved too (none of the check's first reaches was, over set-outs 0-127)."""
  ran, log = _door_flown(stopped=3, refused=refused)
  reaches = [a for v, a in log if v == "reach"]
  assert len(reaches) >= 4, [v for v, _ in log]
  fingers = [(round(a["fx"], 3), round(a["fy"], 3), round(a["fz"], 3)) for a in reaches[:4]]
  a = math.atan2(LEVER_EDGE[1], LEVER_EDGE[0])
  r, t = 0.17, 0.26
  assert fingers == [
    (round(math.cos(a), 3), round(math.sin(a), 3), 0.0),
    (round(math.cos(a - r), 3), round(math.sin(a - r), 3), 0.0),
    (round(math.cos(a) * math.cos(t), 3), round(math.sin(a) * math.cos(t), 3), round(-math.sin(t), 3)),
    (round(math.cos(a) * math.cos(2 * t), 3), round(math.sin(a) * math.cos(2 * t), 3),
     round(-math.sin(2 * t), 3))], fingers
  # ...each at the lever as read, and each one after a stop goes home first
  assert {(round(a["x"], 3), round(a["y"], 3), round(a["z"], 3)) for a in reaches[:4]} == {
    (round(LEVER_AT[0] + 0.013, 3), LEVER_AT[1], LEVER_AT[2])}
  verbs = [v for v, _ in log]
  for i in [k for k, v in enumerate(verbs) if v == "reach"][:3]:
    assert verbs[i + 1] == "withdraw", verbs


def _shelf_tags(k: int = 0):
  """Set-out k's tags in the check's start stance frame (x ahead, y left), each with the way into
  its face: the frame's on its face, the candle's on its top, each label on its board's front edge."""
  from pluggybot.activity import stock
  from pluggybot.home import store
  so = ct.stock_set_out(k)
  o, out, right = store.axes()
  s0, d0 = store.CART_AT, store.CART_BACK_GAP + 2 * stock.CART_HALF[0] + ct.CART_GAP
  tags = {}
  for name, (x, y, yaw) in so.products.items():
    p = np.array([x, y]) - o
    s, d = float(p @ right), float(p @ out)
    turn = math.remainder(yaw - store.facing_in(), 2 * math.pi)
    if name == "frame":
      face = stock.PANEL[0] + stock.FILM / 2
      tags[77] = (d0 - d - face * math.cos(turn), s0 - s - face * math.sin(turn),
                  stock.CART_TOP + stock.PANEL[2], (math.cos(turn), math.sin(turn), 0.0))
    else:
      tags[76] = (d0 - d, s0 - s, stock.CART_TOP + stock.CANDLE_H, (0.0, 0.0, -1.0))
  for lab in stock.LABEL_IDS:
    tags[lab] = (d0, s0 - store.label_along(lab), store.board_top(stock.BOARD_OF[lab]) - 0.025,
                 (1.0, 0.0, 0.0))
  return so, tags


def _shelf_flown(k=0, hide=None, drift=0.0, held_back=0, press_n=0.0, short=0, undercount=0.0,
                 label_far=0.0, cart_far=0.0, frame=None, label_left=0.0, blocked=None, reach_turn=0.0,
                 askew=0.0):
  """Our shelf procedure on a stub that does every move at once, as asked, and sees each tag where
  set-out k puts it (the start's stance frame) but where `hide(tag, body, looks)` says; each step
  turning `drift` rad more than it asked and counting `undercount` short of where it went (a
  sidestep's count reads short of the feet); each label `label_far` m further from the shelf's
  front than the start stands; its first
  `held_back` descents onto a product held back and its first `short` set-down reaches stopped
  short; its presses landing at `press_n` N. The stub, the run and each verb as it began (with the
  stub's pose then); and the products `cart_far` m further out than they stand; `frame` (dy, turn): the
  frame's tag `dy` m further left than it stands and facing `turn` rad; each label `label_left` m further
  left than it stands; a step going the share `blocked(ahead, left)` of its ask (0 a refused one's); each
  set-down's reach turning the robot `reach_turn` rad on its feet, its hand where it was sent; each product
  gripped `askew` m to the left of the hand's middle."""
  from pluggybot.body import StubBody
  from test_hands import _bare, _Life
  so, tags = _shelf_tags(k)
  if frame is not None:
    x, y, z, _ = tags[77]
    tags = {**tags, 77: (x, y + frame[0], z, (math.cos(frame[1]), math.sin(frame[1]), 0.0))}
  log = []

  class Seeing(StubBody):
    def __init__(self, *a, **kw):
      super().__init__(*a, **kw)
      self.descents = self.shorts = 0

    def spot(self, tag, at_height=None):
      # ...the look's count is the verb's, never the body's (a look bows and looks again)
      looks = sum(1 for v, a, _ in log if v == "spot" and int(a["tag"]) == int(tag))
      if int(tag) not in tags or (hide is not None and hide(int(tag), self, looks)):
        return None
      x, y, z, n = tags[int(tag)]
      x += label_far if int(tag) >= 79 else cart_far
      y += label_left if int(tag) >= 79 else 0.0
      return {"x": x, "y": y, "z": z, "normal": list(n), "edge": [0.0, 1.0, 0.0], "range": 0.5}

    def step_routine(self, ahead, left=0.0, turn=0.0, patience=15.0):
      went = 1.0 if blocked is None else blocked(ahead, left)
      rep = yield from super().step_routine(ahead * went, left * went, turn + drift, patience)
      return {**rep, "dx": rep["dx"] * (1.0 - undercount), "dy": rep["dy"] * (1.0 - undercount),
              **({"why": "blocked"} if went < 1.0 else {})}

    def reach_routine(self, side, pos, rot=None, **kw):
      if self.grips.get(side) and self.shorts < short:
        self.shorts += 1
        self._why[side] = "stopped short"
        return False
      self.theta += reach_turn * bool(self.grips.get(side))
      return (yield from super().reach_routine(side, pos, rot, **kw))

    def move_hand_routine(self, side, pos, *a, **kw):
      at = np.asarray(self.hand_at(side), dtype=float)
      if side in self.hands and not self.grips.get(side) and pos[2] < at[2] - 0.05:
        self.descents += 1
        if self.descents <= held_back:
          return {"why": "held back", "seconds": 0.0, "moved": 0.04, "dx": 0.0, "dy": 0.0,
                  "dz": -0.04}
        pos = (pos[0] + askew * math.sin(self.theta), pos[1] - askew * math.cos(self.theta), pos[2])
      return (yield from super().move_hand_routine(side, pos, *a, **kw))

    def pull_routine(self, side, direction, limit_n, distance_m, *a, **kw):
      out = yield from super().pull_routine(side, direction, limit_n, distance_m, *a, **kw)
      if direction[2] < -0.5:
        out["force"] = float(press_n)
      return out
  body = Seeing(*_bare())
  life = _Life(body)
  life.verb_began = lambda count, line, verb, values: log.append(
    (verb, dict(values), (body.x, body.y, body.theta, bool(body.grips.get("left")))))
  facts = st.hand_facts()
  ran = body.run(lang.run_procedure_routine(life, lang.compile_procedure(hc.SHELF % so.slots, facts), facts))
  return body, ran, log, so, tags


@pytest.mark.parametrize("dy, turn, want", [
    (-0.012, math.radians(4), -0.1),
    (-0.012, math.radians(8), 0.0),
    (-0.012, math.radians(-12), math.radians(-12)),
    (0.02, math.radians(8), 0.0),
    (0.02, math.radians(-3), math.radians(-3))])
def test_the_frames_grip_is_capped_short_of_an_outward_face(dy, turn, want):
  """⚠ THE FRAME'S GRIP IS NEVER TURNED TO AN OUTWARD FACE (#736 stage 2, round 5): a frame gripped never turned
  outward, and one read nearer than 0.20 m left 0.1 rad inward. Turned as the frame faced outward (its fingers to
  the left), the reach was refused or its descent came down on the frame's top and the close knocked it over (of
  round 4's 26 refused first reaches over its bar's and sealed tours, 24 read the frame facing +2.9 to +13 deg; a
  straight grip read nearer than 0.20 m came down on the top too). Set-out 0's frame read 0.198 m (near) and 0.23
  m (far) left, facing as asked; slanted 8 deg outward at the near one it is stood to further aside first (#837), and
  gripped straight."""
  body, ran, log, so, tags = _shelf_flown(frame=(dy, turn))
  first = next(a for v, a, _ in log if v == "reach")
  assert (first["fx"], first["fy"]) == pytest.approx((math.cos(want), math.sin(want)), abs=1e-9), (first, want)


def _near_texts():
  """`near` as each of the three programs that take the frame off the cart holds it: the check's, the shop job's
  and the far shelf's own def, cut from the check's."""
  from pluggybot.challenge import solutions
  whole = {"check": hc.SHELF, "shop": solutions.STOCK[1], "far": solutions.FAR_LIBRARY[0]}
  return {name: text[text.index("def near(t,w,yt,o):"):] for name, text in whole.items()}


def _near(text, call, at=None, goes=None, edge=math.inf):
  """The steps `near` asks, (ahead, left) m, called as `call` on a stub, and how far left its last look read its tag
  (None: it did not): the tag standing `at` (x, y, turn) from where the robot starts (None: no look reads it), read
  only nearer than `edge` m left; a step goes `goes(left)` of what it asks (unsaid, all of it)."""
  from pluggybot.body import StubBody
  from test_hands import _bare, _Life
  asks, read = [], []

  class Seeing(StubBody):
    def spot(self, tag, at_height=None):
      read.append(None if at is None or at[1] - self.y > edge else at[1] - self.y)
      if read[-1] is None:
        return None
      return {"x": at[0], "y": at[1], "z": 0.78, "normal": [math.cos(at[2]), math.sin(at[2]), 0.0],
              "edge": [0.0, 1.0, 0.0], "range": 0.5}

    def step_routine(self, ahead, left=0.0, turn=0.0, patience=15.0):
      asks.append((ahead, left))
      return (yield from super().step_routine(ahead, left * (1.0 if goes is None else goes(left)), turn, patience))
  body, facts = Seeing(*_bare()), st.hand_facts()
  source = f"def line_up():\n  budget(steps=20, seconds=90)\n  {call}\n\n\n{text}"
  ran = body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(source, facts), facts))
  assert ran["ok"] == (read[-1] is not None), ran  # ...a last look that reads nothing ends the run
  return asks, read[-1]


@pytest.mark.parametrize("text", ["check", "shop", "far"])
@pytest.mark.parametrize("y, slant, want", [
    (0.198, 8, -0.037), (0.178, 8, -0.057),   # taken from where it stands before: stood to with the frame 0.235 m left
    (0.198, 6, -0.037),    # ...from 0.1, the sine of 5.7 deg, on
    (0.198, 5.5, None), (0.198, 0, None), (0.198, -8, None),   # ...not slanted outward past it: as it always was
    (0.225, 8, None),      # far enough left already
    (0.262, 8, None), (0.285, 8, 0.050),      # it would step left: taken up to 0.27 m left, then 2.5 cm less of it
    (0.172, 8, -0.038), (0.160, 8, -0.050),   # it steps right by itself: no further than it did
    (0.160, 0, -0.050), (0.260, 0, 0.050)])
def test_a_slanted_frame_is_stood_to_further_aside_but_where_near_steps_right_by_itself(text, y, slant, want):
  """⚠ A FRAME SLANTED OUTWARD IS STOOD TO 2.5 CM FURTHER ASIDE EVERYWHERE BUT WHERE `near` STEPS RIGHT BY ITSELF (#837;
  SimNotes, "The shelf's slanted frame"). Where `near` would take it from where the robot stands: read nearer than
  0.20 m left the hand turns 0.1 rad inward on top of the slant, and two jaws closed on it past 14.9 deg turn it on
  until it falls (in 11 of the 48 flights so taken; in 2 stood to further aside). Where `near` would step left: 2.5 cm
  less of it, one up to 0.27 m left taken as it stands, never walked back to 0.21 and out again. Where the first step
  goes right by itself none fell, and 2.5 cm more of it put the tag past the colour picture's left edge: five LIDAR
  flights lost. All three programs' text, the far shelf's a def of its own."""
  asks, _ = _near(_near_texts()[text], "near(77,0,0.21,0.05)", (0.40, y, math.radians(slant)))
  assert asks == ([] if want is None else [(0.0, pytest.approx(want, abs=1e-9))]), (text, asks)


def test_only_the_frame_is_stood_to_further_aside_for_its_slant():
  """⚠ THE SLANT'S RULE IS THE FRAME'S ALONE (#837): `near`'s `w`, 0 at the frame, stands in its test, so a candle or a
  label read 8 deg outward a little nearer the middle than its mark is taken as it always was, in all three programs."""
  for name, text in _near_texts().items():
    for call, at in (("near(76,0.34,0.225,0.05)", (0.34, 0.205)), ("near(83,0.5,0.195,0.08)", (0.50, 0.180))):
      asks, _ = _near(text, call, (*at, math.radians(8)))
      assert asks == [], (name, call, asks)


def test_every_near_call_searches_further_than_its_own_tolerance():
  """⚠ `near` STEPS WHENEVER IT HAS NOT RETURNED (#837): the test that stood before its step was dropped for the room,
  true wherever it was reached -- a read tag past the tolerance, or a search. A search asked under the 3.5 cm `near`
  accepts would now be walked where it was skipped, so every call in the three programs asks for more, across, back
  or ahead: the frame's and the candle's, a label's on either board, the far shelf's before it has read its label (its
  `o` of 0) and after."""
  import re
  from pluggybot.challenge import solutions
  whole = {"check": hc.SHELF, "shop": solutions.STOCK[1], "far": "\n".join(solutions.FAR_LIBRARY)}
  for name, text in _near_texts().items():
    calls = set(re.findall(r"^ +(near\(.*\))$", whole[name], re.M))
    assert len(calls) == (3 if name == "far" else 2) and whole[name].count("near(") > len(calls), (name, calls)
    for call in calls:
      for i in (0, 1):
        for tz in (0.0, 0.035):
          asked = call.replace("(tl,", "(83,").replace("(t,", f"({77 - i},")
          asked = re.sub(r"\btz\b", str(tz), re.sub(r"\bi\b", str(i), asked))
          asks, _ = _near(text, asked)
          assert len(asks) == 3 and all(a * a + b * b > 0.0012 for a, b in asks), (name, asked, asks)


@pytest.mark.parametrize("text", ["check", "shop"])
def test_a_slanted_frame_stepped_to_is_still_in_the_picture(text):
  """`shelf.checkout.50002` by LIDAR (#837): the frame 0.160 m left and slanted, and the picture's left edge 0.245 m out
  in the bow a look takes from the robot's 0.37 m. A step right asked 7.5 cm (today's 5.0 and 2.5 more) went 12.9, the
  two of 5 cm back to it brought it 1.3 nearer each, and it was never read again; asked 5.0, it goes 6.6."""
  asks, left = _near(_near_texts()[text], "near(77,0,0.21,0.05)", (0.37, 0.160, math.radians(8)),
                     goes=lambda left: 1.72 if left < -0.06 else 1.32 if left < 0 else 0.25, edge=0.245)
  assert left == pytest.approx(0.226, abs=1e-3) and len(asks) == 1, (asks, left)


def _after(log, verb, tag):
  """The verbs after the first look at `tag` (`spot`)."""
  i = next(i for i, (v, a, _) in enumerate(log) if v == verb and int(a.get("tag", -1)) == tag)
  return log[i + 1:]


def test_a_tag_its_first_look_misses_is_looked_for_the_way_it_most_likely_went():
  """⚠ A MISSED LOOK STEPS THE WAY ITS TAG MOST LIKELY WENT (#736 stage 2): a label after the carried
  trip to its left (the trip over-travels: its steps' counts read short of the feet), and the candle
  at the cart to its left too (round 4: every candle its look missed stood 0.27-0.80 m left, after a
  step right to its mark went 15-17 cm for 10, and a search right lost it); standing still, it was
  never found."""
  so, _ = _shelf_tags(0)
  label = so.slots["frame"]
  body, ran, log, _, _ = _shelf_flown(hide=lambda tag, b, n: tag == label and n == 1)
  assert ran["ok"], ran
  nxt = next(a for v, a, _ in _after(log, "spot", label) if v in ("step", "spot"))
  assert nxt.get("left", 0) > 0.05, nxt
  body, ran, log, _, _ = _shelf_flown(hide=lambda tag, b, n: tag == 76 and n == 1)
  assert ran["ok"], ran
  nxt = next(a for v, a, _ in _after(log, "spot", 76) if v in ("step", "spot"))
  assert nxt.get("left", 0) > 0.05, nxt


def test_the_shelf_is_squared_off_its_label_before_each_set_down_and_the_trip_back():
  """⚠ SQUARED OFF A LABEL'S FACE (#736 stage 2): the corrective steps and the set-down turned the
  stance 5-9 deg, and a metre's sidestep 9 deg off square moved the robot 16 cm off the shelf going
  back and 9 cm in going out, where no low label was in view. A stub that turns 0.03 rad a step
  more than asked stands square (within the 2 deg the rule leaves) at each set-down's reach."""
  body, ran, log, _, _ = _shelf_flown(drift=0.03)
  assert ran["ok"], ran
  downs = [pose for v, a, pose in log if v == "reach" and pose[3]]
  assert len(downs) == 2, log
  for _, _, theta, _ in downs:
    # ...within the rule's 2 deg and the one step it may take after its turn
    assert abs(theta) < math.radians(2.0) + 0.03 + 1e-9, downs
  done = [v for v, _, _ in log].index("withdraw")
  back = next(pose for v, a, pose in log[done:] if v == "step" and a.get("left", 0) > 0.2)
  assert abs(back[2]) < math.radians(2.0) + 0.03 + 1e-9, back


def test_the_upper_boards_set_down_stands_further_left_of_its_label():
  """⚠ THE UPPER BOARD'S SET-DOWN GRIP IS KEPT WHERE THE LEFT ARM PLANS IT SQUARE (#736 stage 2, round 6): aimed past
  about 0.26 m to the robot's left at the upper board's height, the set-down's square grip planned only half a turn
  round (`Reach._planned`), which turned the held product over, no slip in the jaws -- 7 of the census's 24 dev
  misses, the frame pressed on its panel's top and fallen at the let-go, the candle stood on its top. The robot
  stands 3.5 cm further left of an upper label: on the stub set-out 0's frame (label 84) is gripped 0.195 m left at its
  set-down, its candle (label 80, on the lower board) 0.23."""
  body, ran, log, so, tags = _shelf_flown()
  assert ran["ok"], ran
  assert so.slots == {"candle": 80, "frame": 84}, so.slots
  downs = [a for v, a, pose in log if v == "reach" and pose[3]]
  assert [d["y"] for d in downs] == pytest.approx([0.195, 0.23], abs=1e-9), downs


def test_a_lower_label_is_read_off_its_twin_above():
  """⚠ A LOWER LABEL IS READ OFF ITS TWIN ABOVE (#736 stage 2, round 6): from nearer than 0.48 m a lower label's tag
  is past the colour picture's bottom (the census's looks: 5 read of 53 at 0.45 m, 134 of 138 at 0.48), and a
  carried trip's sidesteps creep 2-8 cm in -- 8 of the census's 24 dev misses ended at a lower label never read.
  Its twin, the same slot's on the upper board, is read from 0.45 m: a stub that never shows a lower label stocks
  the shelf, its set-downs where they are with the lower labels in view."""
  body, ran, log, so, tags = _shelf_flown()
  assert ran["ok"], ran
  seen = [a for v, a, pose in log if v == "reach" and pose[3]]
  body, ran, log, so, tags = _shelf_flown(hide=lambda tag, b, n: 79 <= tag <= 81)
  assert ran["ok"], ran
  hidden = [a for v, a, pose in log if v == "reach" and pose[3]]
  assert len(hidden) == len(seen) == 2, (seen, hidden)
  for h, s_ in zip(hidden, seen):
    assert [h[c] for c in "xyz"] == pytest.approx([s_[c] for c in "xyz"], abs=1e-9), (h, s_)


def test_the_candles_step_at_the_cart_is_taken_sideways_first():
  """⚠ AT THE CART THE CANDLE'S STEP IS TAKEN SIDEWAYS ALONE WHILE ITS SIDEWAYS ERROR IS PAST NEAR'S TOLERANCE (#736
  stage 2, round 10): the trip back over-travels to the left (the candle first read 0.10-0.20 m left in 548 of 599
  dev flights, its mark 0.225), and corrected by one step ahead and to the right at once, a tour's step was stopped by
  the cart's front-right leg at the knees' height (#717's room keeps 0.20 m) -- 13 of the 14 tour picks out of reach
  came after such a block -- or, on a check, went ahead and stayed right. On a stub whose steps count short (the trip
  back over-travels) with the products 3 cm further out, the first step after the candle's first look is sideways
  alone; its next, the sideways error inside the tolerance, takes the ahead part."""
  body, ran, log, so, tags = _shelf_flown(undercount=0.15, cart_far=0.03)
  assert ran["ok"], ran
  after = [a for v, a, _ in _after(log, "spot", 76) if v == "step"]
  assert after and after[0]["ahead"] == 0 and abs(after[0]["left"]) > 0.0346, after


@pytest.mark.parametrize("k, far, back", [(0, -0.07, True), (0, -0.04, False), (3, -0.07, True)])
def test_a_frame_read_too_near_the_shelf_steps_back_before_its_set_down(k, far, back):
  """⚠ A FRAME WHOSE LABEL READS NEARER THAN 0.45 M ONCE THE ROBOT STANDS AT IT STEPS BACK 8 CM BEFORE ITS SET-DOWN
  (#736 stage 2, round 13): the carried trip's sidesteps bring the robot in, and from nearer than 0.45 m the upper frame
  ended on its board 22 of 51 times (629 of 695 from further): the bow's first set-down reach stopped short and its
  fallback was planned standing, the waist turned and the grip half a turn round, or the trip back was blocked by the
  cart's front-right leg. A carried step asked under about 6 cm moves nothing; one of 8 cm went 9-11. On a stub whose
  labels read `far` m nearer than they stand, the frame's label at 0.43 m: one step straight back 8 cm before the
  frame's set-down reach; at 0.46 m none. On either board: set-out 0's goes to the upper, set-out 3's to the lower."""
  body, ran, log, so, tags = _shelf_flown(k=k, label_far=far)
  assert ran["ok"], ran
  lab = so.slots["frame"]
  assert lab == {0: 84, 3: 81}[k], so.slots
  tl = lab + 3 * (lab < 82)
  i = next(i for i, (v, a, _) in enumerate(log) if v == "spot" and int(a["tag"]) == tl)
  j = next(j for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3])
  steps = [a for v, a, _ in log[i + 1:j] if v == "step"]
  backs = [a for a in steps if a.get("ahead", 0) == pytest.approx(-0.08, abs=1e-9) and a.get("left", 0) == 0]
  assert len(backs) == (1 if back else 0), steps


@pytest.mark.parametrize("far, less", [(0.03, True), (-0.02, False)])
def test_an_upper_candle_read_far_from_the_shelf_is_set_down_less_deep(far, less):
  """⚠ AN UPPER CANDLE WHOSE LABEL READS FURTHER THAN 0.50 M IS SET DOWN 2 CM LESS DEEP (#736 stage 2, round 17): from
  0.50 m or more its press at full stretch read 'out of reach' with a jaw pad on the board at 306-363 N while the hand
  slid 8-11 cm back toward the board's edge, and the candle let go there fell -- over two arms' dev flights the upper
  candle ended on its board 34 of 44 times from there, 46 of 47 from 0.43-0.50 m. Its front lands a median 5.5-5.7 cm
  behind the board's edge (the lower candle's 3.9), so there is room. On a stub whose labels read `far` m further than
  they stand, set-out 4's candle (label 83) at 0.53 m: carried in to 0.57 m, 2 cm short of 0.59; at 0.48 m to 0.54."""
  body, ran, log, so, tags = _shelf_flown(k=4, label_far=far)
  assert ran["ok"], ran
  assert so.slots == {"candle": 83, "frame": 84}, so.slots
  downs = [j for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3]]
  carry = next(a for v, a, pose in log[downs[1] + 1:] if v == "move_hand")
  assert carry["x"] == pytest.approx(0.57 if less else 0.54, abs=1e-9), carry


@pytest.mark.parametrize("k, label, far, back", [
    (4, 83, -0.09, True), (4, 83, -0.04, False), (7, 82, -0.09, True), (0, 80, -0.09, False), (5, 81, -0.09, False)])
def test_an_upper_candle_read_too_near_the_shelf_steps_back_before_its_set_down(k, label, far, back):
  """⚠ AN UPPER CANDLE WHOSE LABEL READS NEARER THAN 0.45 M STEPS BACK 8 CM BEFORE ITS SET-DOWN TOO (#736 stage 2, round
  18): set down from nearer, the reach took its deepest posture and put the head on the board (a held-out fall of
  round 17's, set down from 0.43 m). On a stub whose labels read `far` m further than they stand, set-out 4's candle
  (label 83) read at 0.44 m: one step straight back 8 cm between its first look on the shelf and its set-down reach;
  at 0.46 m none. Set-out 7's, at the upper board's first label, does too; set-out 0's and 5's, on the lower (80, and
  81, its last), never."""
  body, ran, log, so, tags = _shelf_flown(k=k, label_far=far)
  assert ran["ok"], ran
  assert so.slots["candle"] == label, so.slots
  lab = label + 3 * (label < 82)  # ...a lower label is read off its twin above it
  downs = [j for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3]]
  i = next(i for i, (v, a, _) in enumerate(log) if i > downs[0] and v == "spot" and int(a["tag"]) == lab)
  steps = [a for v, a, _ in log[i + 1:downs[1]] if v == "step"]
  backs = [a for a in steps if a.get("ahead", 0) == pytest.approx(-0.08, abs=1e-9) and a.get("left", 0) == 0]
  assert len(backs) == (1 if back else 0), steps


@pytest.mark.parametrize("k, turn", [(0, 0.0), (4, 0.0), (3, 0.0), (0, 0.04), (4, 0.04), (3, 0.04), (4, -0.04)])
def test_a_thing_is_set_down_at_its_label_whatever_its_reach_turned_the_robot(k, turn):
  """⚠ EACH THING IS AIMED AT ITS LABEL ITSELF, ITS NUMBERS TURNED BY ITS REACH'S OWN TURN (#837; `hands_check.
  SET_DOWN_AIM`; SimNotes, "Two programs' aims, once a hand's place is carried"). Aimed 1.5 to 2.5 cm beside it, which had
  made up for the robot's turn on its feet, it was pushed off it once a hand's place was carried through that turn: the
  upper candles of 57 shelves stood 2.1 cm left of their labels on average, 4 of the 33 past the 4 cm. What is left to
  the program is the turn of the reach before the move in, whose numbers it read before it: the reach reports it
  (`reach.turn`). On the stub each set-down's reach turns the robot `turn` rad: the move in goes to in front of the label
  and 8 cm behind the edge as the robot stood before the reach (the thing's own offset ahead in the jaws taken off), on
  either board (set-out 0: frame 84, candle 80; 4: 84 and 83; 3: 81 and 84)."""
  body, ran, log, so, tags = _shelf_flown(k=k, reach_turn=turn, label_far=-0.01)
  assert ran["ok"], ran
  downs = [j for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3]]
  assert len(downs) == 2, log

  def seen_from(pose, x, y):
    dx, dy, c, s = x - pose[0], y - pose[1], math.cos(pose[2]), math.sin(pose[2])
    return c * dx + s * dy, c * dy - s * dx
  for d, (thing, ahead) in zip(downs, (("frame", 0.03), ("candle", 0.02))):
    stood = log[d][2]
    to, (x, y, h, _) = next((a, pose) for v, a, pose in log[d + 1:] if v == "move_hand")
    assert h - stood[2] == pytest.approx(turn, abs=1e-9)
    went = seen_from(stood, x + math.cos(h) * to["x"] - math.sin(h) * to["y"],
                     y + math.sin(h) * to["x"] + math.cos(h) * to["y"])
    label = seen_from(stood, tags[so.slots[thing]][0] - 0.01, tags[so.slots[thing]][1])
    assert went == pytest.approx((label[0] + 0.08 - ahead, label[1]), abs=1.5e-3), (thing, went, label)


@pytest.mark.parametrize("k, far", [(4, 0.03), (4, 0.0), (4, -0.05), (0, 0.03)])
def test_an_upper_set_down_reach_is_planned_near_enough_to_go_deep(k, far):
  """⚠ ON THE UPPER BOARD THE SET-DOWN REACH'S PRE-POSE IS AT MOST 0.35 M AHEAD (#736, round 22b): a far label's
  pre-pose (the set-down point less 0.17, 0.39-0.43 m out) is within the stand's reach, and the carry in and the press
  then each take another posture with the product at the board (round 20's dev rows: such set-downs ended on their
  label 41 of 85 times; reached at once in the deep bow, 295 of 299). On a stub whose labels read `far` m further
  than they stand, each upper product's first set-down reach goes to the set-down point less 0.17 or 0.35, the
  nearer, and a lower one's to the set-down point less 0.17 (set-out 0's candle, label 80)."""
  body, ran, log, so, tags = _shelf_flown(k=k, label_far=far)
  assert ran["ok"], ran
  held = [(j, a) for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3]]
  assert len(held) == 2, held
  for (j, first), product in zip(held, ("frame", "candle")):
    carry = next(a for v, a, _ in log[j + 1:] if v == "move_hand")
    upper = so.slots[product] > 81
    want = min(carry["x"] - 0.17, 0.35) if upper else carry["x"] - 0.17
    assert first["x"] == pytest.approx(want, abs=1e-9), (k, far, product, first, carry)
  if (k, far) == (4, 0.03):
    assert all(first["x"] < carry_x - 0.17 - 0.02 for (j, first), carry_x in
               ((h, next(a for v, a, _ in log[h[0] + 1:] if v == "move_hand")["x"]) for h in held)), held


@pytest.mark.parametrize("k, left, product, want", [(0, 0.14, "candle", 0.19), (3, 0.15, "frame", 0.19),
                                                    (0, 0.0, "candle", 0.215), (0, 0.14, "frame", 0.156)])
def test_a_lower_set_down_is_aimed_no_nearer_the_middle_than_019(k, left, product, want):
  """⚠ ON THE LOWER BOARD A SET-DOWN IS AIMED NO NEARER THE ROBOT'S MIDDLE THAN 0.19 M LEFT (#736, round 23): planned
  under it, the first set-down reach was refused, "no posture you hold puts your left hand there turned as asked"
  (the rows since round 9: 36 of 98 such checks' candles and 12 of 96 tours', and a frame at one check's draw on every
  arm; never one of 3,578 planned at 0.19 or more), and in a tour its fallback was refused too, 10 times of 12, the
  product still in the hand. On a stub whose labels stand `left` m further left, each product gripped 1.5 cm to the
  left of the hand's middle, set-out 0's lower candle (label 80, 0.188 m unclamped) and set-out 3's lower frame (label
  81, 0.185) are set down at 0.19, reach and carry alike; a lower candle at 0.215, and an upper frame at 0.156, as
  they are."""
  body, ran, log, so, tags = _shelf_flown(k=k, label_left=left, askew=0.015)
  assert ran["ok"], ran
  held = [(j, a) for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3]]
  assert len(held) == 2, held
  j, first = held[("frame", "candle").index(product)]
  carry = next(a for v, a, _ in log[j + 1:] if v == "move_hand")
  assert (so.slots[product] <= 81) == (want != 0.156), so.slots
  assert first["y"] == pytest.approx(want, abs=1e-4), (k, left, product, first)
  assert carry["y"] == pytest.approx(first["y"], abs=1e-12), (first, carry)


def test_a_press_that_never_landed_lowers_the_hand_before_the_let_go():
  """⚠ A SET-DOWN'S PRESS THAT READ UNDER 3 N NEVER LANDED (#736 stage 2): on the upper board at
  full stretch it ended out of reach 5-7 cm up, and the product let go there fell; a press that
  landed read 3.5 N or more. Under 3, the hand goes 5 cm lower first."""
  for n, lowered in ((0.0, True), (6.0, False)):
    body, ran, log, _, _ = _shelf_flown(press_n=n)
    assert ran["ok"], ran
    i = next(i for i, (v, a, _) in enumerate(log) if v == "pull" and a["dz"] < -0.5)
    between = log[i + 1:]
    between = between[:[v for v, _, _ in between].index("open_hand")]
    assert [v for v, _, _ in between] == (["move_hand"] if lowered else []), (n, between)


def test_a_pick_held_back_backs_out_and_looks_again():
  """⚠ A DESCENT HELD BACK ON A PRODUCT'S TOP IS TRIED AGAIN FROM A FRESH LOOK (#736 stage 2): the
  frame is 75 mm across the jaws' 90, and a descent a few mm off lands a jaw on its top; reached
  level from there, the pick closed on nothing. The hand opens, backs off, goes home, and the
  pick begins again from its look."""
  body, ran, log, _, _ = _shelf_flown(held_back=1)
  assert ran["ok"], ran
  verbs = [v for v, _, _ in log]
  i = verbs.index("move_hand")
  assert verbs[i + 1:i + 6] == ["close_hand", "open_hand", "pull", "withdraw", "open_hand"], verbs[i:i + 8]
  assert verbs[i + 6] == "spot", verbs[i:i + 8]


def test_the_candle_is_gripped_above_its_middle():
  """⚠ HELD ACROSS ITS MIDDLE THE CANDLE TURNED OVER IN THE HAND (#736 stage 2): at its centre of
  mass it hangs free to spin about the jaws' line, and the swing to the carry pose spun it upside
  down (3 of 64 dev flights); gripped 1.5 cm above, it hangs below the jaws' line (none of the same
  64 turned it over, 2 of the bar's 64 draws and none of the sealed pool's 64 did)."""
  body, ran, log, so, tags = _shelf_flown()
  assert ran["ok"], ran
  descent = [a for v, a, _ in _after(log, "spot", 76) if v == "move_hand"][0]
  assert descent["z"] == pytest.approx(tags[76][2] - 0.035, abs=1e-6)


def test_a_set_down_reach_stopped_short_reaches_again_from_further_back_and_higher():
  """⚠ THE UPPER BOARD'S SET-DOWN REACH STOPPED SHORT (#736 stage 2): the frame carried at the hip
  came forward but not up, 13-28 cm short of a goal 1.07 m up; tried again from 0.25 m behind the set-down point
  (8 cm behind an unclamped pre-pose) and 3 cm higher, then carried in -- as before the upper board's pre-pose was
  clamped (round 22b)."""
  body, ran, log, _, _ = _shelf_flown(short=1)
  assert ran["ok"], ran
  held = [(j, a) for j, (v, a, pose) in enumerate(log) if v == "reach" and pose[3]]
  (_, first), (j, again) = held[0], held[1]
  carry = next(a for v, a, _ in log[j + 1:] if v == "move_hand")
  # round 22b: an upper first reach is planned no further out than 0.35 m; its retry stays the set-down
  # point less 0.25, 8 cm behind where the first went before that clamp
  assert first["x"] == pytest.approx(min(carry["x"] - 0.17, 0.35), abs=1e-6)
  assert again["x"] == pytest.approx(carry["x"] - 0.25, abs=1e-6)
  assert again["z"] == pytest.approx(first["z"] + 0.03, abs=1e-6)


def test_the_walk_to_the_shelf_squares_itself_off_the_frame_to_candle_line():
  """⚠ THE WALK THERE SQUARES ITSELF (#736 stage 2; `solutions.STOCK_APPROACH`'s `square`): faced by
  its belief, the robot stood 10-12 deg off square in 5 of 9 flights from across the house, and its
  carried trips then took it out of the labels' view. The frame and the candle stand on the cart
  along a line 4.8 deg off the robot's side when square (to 2 either way over the set-outs'
  spread): turned 10 deg either way, it turns back to the set-out's own line; within 3 deg, never."""
  from pluggybot.body import StubBody
  from pluggybot.challenge import solutions as so
  from test_hands import _bare, _Life
  source = so.STOCK[0]
  square = source[source.index("def square():"):]
  so_, tags = _shelf_tags(0)
  line = math.atan2(tags[76][0] - tags[77][0], tags[77][1] - tags[76][1]) - 0.085

  class Seeing(StubBody):
    def spot(self, tag, at_height=None):
      if int(tag) not in (76, 77):
        return None
      x, y, z, n = tags[int(tag)]
      return {"x": x, "y": y, "z": z, "normal": list(n), "edge": [0.0, 1.0, 0.0], "range": 0.5}
  for turned, back in ((math.radians(10), True), (-math.radians(10), True), (math.radians(1), False)):
    body = Seeing(*_bare())
    body.theta = turned
    facts = st.hand_facts()
    ran = body.run(lang.run_procedure_routine(
      _Life(body), lang.compile_procedure("def go():\n  square()\n\n\n" + square, facts), facts))
    assert ran["ok"], ran
    if back:
      assert body.theta == pytest.approx(line, abs=1e-6), (turned, body.theta)
    else:
      assert body.stepped == [], body.stepped


@pytest.mark.parametrize("seen, goes, steps", [
  (math.inf, True, ["turn"]),            # read at once: squared off it, no look more
  (-0.05, True, ["back", "turn"]),       # read from further back alone: 8 cm back, and squared off the second look
  (-0.001, False, ["back", "turn"]),     # ...the step back refused, its body 2 mm off: the look after it counts
  (-math.inf, True, ["back"])])          # never read: left as it stands, never a third look
@pytest.mark.parametrize("job", ["shop", "far"])
def test_a_squaring_at_a_cart_that_misses_the_frames_code_steps_back_and_looks_again(job, seen, goes, steps):
  """⚠ A CART'S SQUARING LOOKS AGAIN FROM 8 CM FURTHER BACK WHERE IT MISSED THE FRAME'S CODE (#837; `square` in
  `solutions.STOCK_APPROACH`; SimNotes, "The shelf's slanted frame"): a robot turned right of the cart has the code past
  its picture's edge with the frame 0.35 m ahead, and the squaring it needed did nothing, at the far cart in 3 of 45
  flights: the frame taken 7 to 12 deg off square, and dropped by 2 of the 3. Only after a miss. (The code read where
  the robot stands no further ahead than `seen`, m, from where it began; `goes`: whether its step back does.)"""
  from pluggybot.body import StubBody
  from pluggybot.challenge import solutions as so
  from test_hands import _bare, _Life
  _, tags = _shelf_tags(0)
  line, askew = math.atan2(tags[76][0] - tags[77][0], tags[77][1] - tags[76][1]) - 0.085, math.radians(-11)

  class Seeing(StubBody):
    def spot(self, tag, at_height=None):
      if int(tag) == 77 and self.x > seen:
        return None
      x, y, z, n = tags[int(tag)]
      return {"x": x, "y": y, "z": z, "normal": list(n), "edge": [0.0, 1.0, 0.0], "range": 0.5}

    def step_routine(self, ahead, left=0.0, turn=0.0, **kw):
      if ahead < 0 and not goes:
        self.stepped.append((ahead, left, turn))
        self.x -= 0.002
        return {"why": "blocked", "seconds": 0.0, "dx": -0.002, "dy": 0.0, "turn": 0.0}
      return (yield from super().step_routine(ahead, left, turn, **kw))
  source = {"shop": so.STOCK, "far": so.FAR}[job][0]
  body, facts = Seeing(*_bare()), st.hand_facts()
  body.x, body.theta = 0.0, askew
  ran = body.run(lang.run_procedure_routine(_Life(body), lang.compile_procedure(
    "def go():\n  square()\n\n\n" + source[source.index("def square():"):], facts), facts))
  assert ran["ok"], ran
  assert ["back" if ahead else "turn" for ahead, *_ in body.stepped] == steps, body.stepped
  assert all(s == pytest.approx((-0.08, 0.0, 0.0)) for s in body.stepped if s[0])
  assert body.theta == pytest.approx(line if "turn" in steps else askew, abs=1e-6)
  assert [s["verb"] for s in ran["steps"]] == (
    ["spot", "step"] * ("back" in steps) + ["spot"] + ["spot", "step"] * ("turn" in steps))


@pytest.mark.parametrize("frame, asked", [
  ((0.87, 0.30), (None, 0.11)),    # its first step refused: as far as a step goes, never past it and refused unread
  ((0.80, 0.30), (0.45, 0.11)),    # ...nearer, all of the way, as it always asked
  ((0.60, 0.10), (0.25, -0.09))])
def test_the_far_walks_second_step_in_asks_no_more_than_a_step_goes(frame, asked):
  """⚠ THE FAR WALK'S SECOND STEP IN IS ASKED NO LONGER THAN A STEP GOES (#837; `solutions.FAR_STEP_IN`): of the 35
  robots whose first was refused by its look at the floor (652 flights), 24 stood 0.70-0.82 m from the frame and the
  second went; 11 stood 0.85-0.86 m out, and the second, asked for all of the way to 0.35 m, was refused unread: the
  robot squared where it stood, `near` steps never ahead to a frame, and every reach was out of its arm's length (all
  11 lost, by camera)."""
  from pluggybot.body import StubBody
  from pluggybot.challenge import solutions as so
  from test_hands import _bare, _Life
  source = so.FAR[0]
  first = source.index("  square()\n") + len("  square()\n")
  lines = source[first:source.index("  square()\n", first)]
  body, facts = StubBody(*_bare()), st.hand_facts()
  body.spot = lambda tag, at_height=None: {"x": frame[0], "y": frame[1], "z": 0.8, "normal": [-1.0, 0.0, 0.0],
                                           "edge": [0.0, 1.0, 0.0], "range": 0.5}
  ran = body.run(lang.run_procedure_routine(
    _Life(body), lang.compile_procedure("def go():\n" + lines, facts), facts))
  assert ran["ok"], ran
  ahead = st._STEP["ahead"].hi if asked[0] is None else asked[0]
  assert body.stepped == [pytest.approx((ahead, asked[1], 0.0))], body.stepped


@pytest.mark.parametrize("first, frame, steps", [
  ("blocked", (0.81, 0.30), 2),    # refused at 0 cm: once more, never a third time
  ("part", (0.81, 0.30), 1),       # ...its legs counted 6 cm: went on from where it is
  ("stepped", (0.81, 0.30), 1),
  ("blocked", (1.20, 0.30), 0)])   # ...asked past 0.5 m: refused unread, the walk goes on
def test_the_shelfs_first_step_in_is_asked_once_more_where_it_did_not_go(first, frame, steps):
  """⚠ A FIRST STEP REFUSED BY ITS LOOK IS ASKED ONCE MORE (#837; `solutions.STOCK_AGAIN`): with no LIDAR the
  robot still leaning off its turn has it refused at 0 cm (11 of 20 flights), and went on 0.2 m too far out. One
  whose legs counted 5 cm, one that went, and one asked past a step's 0.5 m (no reading to test: read, it ends the
  run) are not asked again."""
  from pluggybot.body import StubBody
  from pluggybot.challenge import solutions as so
  from test_hands import _bare, _Life

  class Refusing(StubBody):
    def spot(self, tag, at_height=None):
      return None if int(tag) != 77 else {"x": frame[0], "y": frame[1], "z": 0.8, "normal": [-1.0, 0.0, 0.0],
                                          "edge": [0.0, 1.0, 0.0], "range": 0.5}

    def step_routine(self, ahead, left=0.0, turn=0.0, **kw):
      self.stepped.append((ahead, left, turn))
      went = {"blocked": 0.0, "part": 0.06, "stepped": ahead}[first]
      return {"why": "stepped" if first == "stepped" else "blocked", "seconds": 0.0, "dx": went, "dy": 0.0, "turn": 0.0}
      yield

  source = so.STOCK[0]
  lines = source[source.index("  spot(77)\n"):source.index("  square()\n")]
  body, facts = Refusing(*_bare()), st.hand_facts()
  ran = body.run(lang.run_procedure_routine(
    _Life(body), lang.compile_procedure("def go():\n" + lines, facts), facts))
  assert ran["ok"], ran
  assert body.stepped == [pytest.approx((frame[0] - 0.62, frame[1] - 0.21, 0.0))] * steps


@pytest.mark.parametrize("way, went, times, backs", [(1, 0.0, 1, 1), (1, 0.01, 1, 1), (1, 0.4, 1, 0),
                                                     (1, 0.0, 5, 2), (-1, 0.0, 1, 0)])
def test_a_sidestep_to_the_cart_that_never_started_is_followed_by_a_step_back(way, went, times, backs):
  """⚠ A SIDESTEP TO THE CART REFUSED STEPS BACK, ONE STOPPED SHORT DOES NOT (#837; `hands_check.SIDE_BACK`): with
  no LIDAR the way back was refused six times over for floor under the shelf that no camera had seen, and went from
  5 cm further back. Refused as its walk began, its count reads the few mm its body moved; stopped on its way (9 of
  the LIDAR robot's 20 flights, 8 passing), the loop goes on as it did. Twice a call at most, and never on the way
  out (`way` -1), a thing in its hand."""
  held = []

  def blocked(ahead, left):  # the first long sidestep that way: `times` over
    if ahead == 0.0 and left * way > 0.2 and len(held) < times:
      held.append(left)
      return went
    return 1.0
  body, ran, log, so, tags = _shelf_flown(blocked=blocked)
  assert len(held) == times and ran["ok"], (held, ran)
  steps = [(a["ahead"], a["left"]) for v, a, _ in log if v == "step"]
  at = steps.index((0.0, held[0]))
  end = [k for k in range(at, len(steps)) if steps[k][0] == 0.0][times]  # the first of them that goes
  assert [s for s in steps[at:end] if s == (-0.08, 0.0)] == [(-0.08, 0.0)] * backs
  assert steps[at + 1][0] == (-0.08 if backs else 0.0), "...at once"
  assert steps[end][1] * way > 0.06, "...and the way there goes on"


def test_the_far_shelfs_walk_is_made_from_the_approach_as_it_was():
  """⚠ THE SECOND ASK IS THE SHOP'S SHELF'S ALONE, AND THE SHORTENED STEP IN THE FAR SHELF'S (#837): the two walks are
  cut from one text, and each was flown without the other's."""
  from pluggybot.challenge import solutions as so
  for (before, after), has, not_ in ((so.STOCK_AGAIN, so.STOCK[0], so.FAR[0]), (so.FAR_STEP_IN, so.FAR[0], so.STOCK[0])):
    assert before in so.STOCK_APPROACH and before in not_ and after not in not_
    assert before not in has and after in has


@pytest.mark.parametrize("job, k", [("table", 3), ("shelf", 3), ("drawer", 2)])
def test_a_walk_in_is_the_jobs_own_two_runs_with_nothing_searched_for(job, k):
  """⚠ A CHECK THAT WALKS IN FLIES ITS JOB'S OWN TEXT (#837; `hands_check.walk_in`): the approach but for its
  `find`, its tag where the layout has it, then the job's program -- the table's with the job's lay step, never the
  check's fixed 15 cm, which left the walk's side error in (the fork's reach a deep bow, 13 of 32 flights). ⚠ The
  drawer's tag stands over the MIDDLE of its set-outs' knobs, never over the cabinet drawn: the walk looks for that."""
  from pluggybot.challenge import solutions as so
  from pluggybot.evaluation import counter as ct
  walk = hc.walk_in(job, k)
  approach, program = {"table": so.TABLE, "shelf": so.STOCK, "drawer": so.DRAWER}[job]
  if job == "table":
    assert so.TABLE_LAY_STEP[1] in walk.program and so.TABLE_LAY_STEP[0] not in walk.program
    x, y, _ = ct.table_set_out(k).card
  elif job == "drawer":
    knob = [ct.START[i] + sum(d) / 2 for i, d in enumerate((ct.KNOB_AHEAD, ct.KNOB_LEFT))]
    x, y = (knob[i] + storeroom.tag_at(job)[i] - storeroom.handle(job)[i] for i in (0, 1))
    assert walk == hc.walk_in(job, k + 1)
  else:
    program = program % ct.stock_set_out(k).slots
    x, y = _tag_at(70)
  assert walk.program == program
  theirs = [line for line in approach.splitlines() if not line.startswith("  find(")]
  assert walk.approach.splitlines() == [
    line.replace('read("find.x")', f"{x:.4f}").replace('read("find.y")', f"{y:.4f}")
    .replace('read("find.facing")', f"{math.pi:.4f}") for line in theirs]
  assert "find" not in walk.approach
  for source in (walk.approach, walk.program):
    lang.compile_procedure(source, hc.walk_facts())


def _tag_at(tag):
  from pluggybot.home import areas
  return next((x, y) for t, x, y, _ in areas.area_tags()["shop"] if t == tag)


@pytest.mark.parametrize("job", ["lid", "drawer", "door", "place", "table", "shelf", "until"])
def test_a_check_begins_where_its_walk_does_over_the_served_map_and_the_practice_where_it_did(job, monkeypatch):
  """⚠ THE ROBOT IS STOOD AT THE WALK'S START, ITS MAP THE SERVED HOUSE'S (#837): the body's own 10 m box ends short
  of both rooms. The other checks, and a set-out no walk is named for (the practice's), stand as they did."""
  from pluggybot.evaluation import attempts as at
  from pluggybot.evaluation import counter as ct
  from pluggybot.home.world import GRID_BOUNDS
  seen = []

  class Stop(Exception):
    pass

  def world(so, policy=None, **kw):
    seen.append((tuple(so.start), kw.get("bounds")))
    raise Stop

  monkeypatch.setattr(ct, "world", world)
  grader = hc.SCENES[job][0] if job in hc.SCENES else job
  task = at.Task(chest=2, body="humanoid", mount="counter", grader=grader)
  for build in (at.builder(start=hc.start_of(job, 2)), at.builder()):
    with pytest.raises(Stop):
      build(task)
  own = {"table": ct.table_set_out, "shelf": ct.stock_set_out, "lid": ct.set_out, "drawer": ct.drawer_set_out,
         "door": ct.door_set_out, "place": ct.cube_set_out}[grader](2).start
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
  import solve
  walks = {"table": ct.pass_set_out(0).start, "shelf": ct.checkout_set_out(0).start, "drawer": solve.STORE_START}
  assert seen[1] == (pytest.approx(tuple(own)), None)
  assert seen[0] == ((pytest.approx(tuple(walks[job])), GRID_BOUNDS) if job in walks else seen[1])


@pytest.mark.parametrize("walked", [True, False])
def test_a_walk_in_that_did_not_end_ok_is_the_checks_last_run(walked, monkeypatch):
  """The walk's run, then the program's, as the job's runner runs them (`solutions.job_routine`): a walk that did not
  end ok ends the try, its own word the row's; each run's verbs kept apart."""
  from pluggybot.body import StubBody
  from test_hands import _bare
  monkeypatch.setattr(hc, "walk_in", lambda job, k=0: hc.WalkIn(
    (0.0, 0.0, 0.0), "def to_it():\n  %s\n" % ("wait(1)" if walked else "spot(5)"), "def do():\n  wait(2)\n"))
  body, out = StubBody(*_bare()), {}
  body.spot = lambda tag, at_height=None: None
  said = body.run(hc.skill("table", out)(body))
  assert said["ok"] is walked
  assert [s["verb"] for s in out["walkIn"]["steps"]] == ["wait" if walked else "spot"]
  assert [s["verb"] for s in (out.get("ran") or {}).get("steps", [])] == (["wait"] if walked else [])


def test_at_a_label_no_step_back_and_no_small_step_ahead():
  """⚠ AT A LABEL NO STEP BACK, AND AHEAD ONLY PAST 5 CM (#736 stage 2 round 2): carried, a label read 0.45-0.47
  ahead asked back steps of 3-5 cm that read 'too short', then fell; an ask ahead of 4 cm went 8. A stub that
  reads every label 4 cm nearer or 4 cm further than near's 0.50 steps neither back nor ahead."""
  for far in (-0.04, 0.04):
    body, ran, log, so, tags = _shelf_flown(label_far=far)
    assert ran["ok"], (far, ran)
    i = next(i for i, (v, a, p) in enumerate(log) if v == "spot" and int(a["tag"]) >= 79)
    steps = [a for v, a, p in log[i:] if v == "step" and p[3]]
    assert all(abs(a.get("ahead", 0)) < 1e-9 for a in steps), (far, steps)




@pytest.mark.parametrize("job", ["table", "shelf", "lid"])
def test_a_filmstrip_of_a_check_that_walks_in_is_of_its_work(job, monkeypatch, tmp_path):
  """⚠ THE STRIP LOOKS AT THE WORK, AND ITS TILES BEGIN THERE (#837): taken off the walk's start, its camera stood
  metres short of the prop and the walk used up the tiles."""
  from types import SimpleNamespace
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import hands_check as script
  from pluggybot.evaluation import counter as ct
  model = mujoco.MjModel.from_xml_string("<mujoco/>")
  data, shots, out_file = mujoco.MjData(model), [], tmp_path / "strip.png"
  start = hc.start_of(job, 0) or ct.set_out(0).start
  world = SimpleNamespace(model=model, data=data, start=start, close=lambda: None,
                          body=SimpleNamespace(step_hooks=[], sighting=lambda: None, reach=SimpleNamespace(report={})))

  class Renderer:
    def __init__(self, *a):
      pass

    def update_scene(self, d, cam):
      shots.append((float(d.time), tuple(cam.lookat[:2])))

    def render(self):
      return np.zeros((300, 400, 3), np.uint8)

    def close(self):
      pass

  def skill(job_, out, k):  # a walk of 100 s, then 30 s of work
    def routine(body):
      if job_ in hc.WALKS_IN:
        yield from range(100)
        out["walkIn"] = {"ok": True}
      yield from range(30)
    return routine

  def attempt_in(world_, skill_, budget_s=None):
    for _ in skill_(world_.body):
      data.time += 1.0
      for hook in list(world_.body.step_hooks):
        hook()
    return {"holdS": 5.0, "verdict": {"ok": True}}

  monkeypatch.setattr(script.at, "set_out", lambda *a, **kw: world)
  monkeypatch.setattr(script.at, "attempt_in", attempt_in)
  monkeypatch.setattr(script.mujoco, "Renderer", Renderer)
  monkeypatch.setattr(script, "_skill", skill)
  monkeypatch.setattr(script, "show", lambda row: "")
  script.strip(job, 0, out=str(out_file))
  walked = 100.0 if job in hc.WALKS_IN else 0.0
  every = script.EVERY_JOB_S.get(job, script.EVERY_S)
  begun = [t for t, _ in shots if t > walked]
  if walked:  # ...the first picture, at the walk's start, is no tile of the strip's
    assert shots[0][0] == 0.0 and begun[0] == walked + 1.0
    assert begun[1] == begun[0] + every
  else:
    assert begun[0] == every
  own = {"table": ct.table_set_out, "shelf": ct.stock_set_out, "lid": ct.set_out}[job](0).start
  x, y, _ = script.PROPS[job](0)
  assert all(at == pytest.approx((0.6 * x + 0.4 * own[0], 0.6 * y + 0.4 * own[1])) for _, at in shots)
  assert out_file.exists()


def test_a_check_that_walks_in_is_never_cut_inside_its_programs_own_budget(monkeypatch):
  """⚠ A CHECK'S LIMIT HOLDS ITS WALK AND ITS PROGRAM'S WHOLE BUDGET (#837's review): the drawer's walk in ran
  inside 67.6 s, its program's own 60 s among them, so a slow walk cut a program still trying the grip. The
  practice's limit, which its job text states, stays."""
  from pluggybot.evaluation import attempts as at
  flown = {}
  monkeypatch.setattr(at, "attempt", lambda task, skill, n, budget_s=None, **kw: flown.update(
    {task.grader: task.limit_s if budget_s is None else budget_s}) or {})
  for job in hc.WALKS_IN:
    hc.fly(job, 0)
    program = lang.compile_procedure(hc.walk_in(job).program, st.hand_facts())
    assert flown[job] >= program.budget_s + 10.0, job
  drawer_ = at.Task(chest=0, body="humanoid", mount="counter", grader="drawer")
  assert drawer_.limit_s == at.LIMIT_S[("humanoid", "counter")] < flown["drawer"]


def test_the_walk_to_the_shelf_never_ends_at_a_look_that_misses():
  """⚠ THE WALK'S LOOKS AT THE CART ARE TESTED (#736 stage 2 round 2; `solutions.STOCK_APPROACH`): a walk whose
  look missed failed, and the job's runner stopped there, the check never begun (2 of the tour's 32 draws). With
  the frame unseen, `square` steps back once for a second look, turns nothing, and the walk ends ok."""
  from pluggybot.body import StubBody
  from pluggybot.challenge import solutions as so
  from test_hands import _bare, _Life
  source = so.STOCK[0]
  square = source[source.index("def square():"):]
  body = StubBody(*_bare())
  body.spot = lambda tag, at_height=None: None
  facts = st.hand_facts()
  ran = body.run(lang.run_procedure_routine(
    _Life(body), lang.compile_procedure("def go():\n  square()\n\n\n" + square, facts), facts))
  assert ran["ok"], ran
  assert body.stepped == [(-0.08, 0.0, 0.0)], body.stepped


def _read(tags, tag, pose, dx=0.0, dy=0.0):
  """Where `tag` reads from a stance `pose` on the shelf's stub (its looks see the start's frame turned into
  the stance's), x ahead and y left; `dx`, `dy` the stub's shift of it."""
  X, Y = tags[tag][0] + dx, tags[tag][1] + dy
  c, s = math.cos(pose[2]), math.sin(pose[2])
  return c * (X - pose[0]) + s * (Y - pose[1]), -s * (X - pose[0]) + c * (Y - pose[1])


def test_at_the_cart_a_step_ahead_asks_six_tenths_of_the_way():
  """⚠ AT THE CART A STEP AHEAD ASKS 0.6 OF THE WAY TO ITS MARK (#736 stage 2, rounds 2 and 3): uncarried, a
  step ahead there went about 1.4 times its ask and lost the candle under the picture (the candle lost at the
  cart, 10 of the first reference's 64 dev checks; round 3's 4). A candle read 10 cm further out than its stub
  stands is stepped toward by 0.6 of its distance past 0.34 m."""
  body, ran, log, so, tags = _shelf_flown(cart_far=0.10)
  assert ran["ok"], ran
  i = next(i for i, (v, a, p) in enumerate(log) if v == "spot" and int(a["tag"]) == 76)
  x, _ = _read(tags, 76, log[i][2], dx=0.10)
  nxt = next(a for v, a, p in log[i + 1:] if v == "step")
  assert nxt["ahead"] == pytest.approx(0.6 * (x - 0.34), abs=1e-6), (x, nxt)


def test_a_frame_its_look_missed_is_sought_to_the_left():
  """⚠ A FRAME ITS LOOK MISSED AT THE CART IS SOUGHT 5 CM LEFT (#736 stage 2, round 4): uncarried there a sidestep
  goes 0.1-1.3 times its ask, and a step right to the frame's mark that over-travelled left it 0.26-0.27 m left,
  past the colour camera's left edge, where looks standing still never found it again (4 of 16 dev tours)."""
  body, ran, log, so, tags = _shelf_flown(hide=lambda tag, b, n: tag == 77 and n == 1)
  assert ran["ok"], ran
  nxt = next(a for v, a, _ in _after(log, "spot", 77) if v in ("step", "spot", "reach"))
  assert nxt.get("left", 0) == pytest.approx(0.05, abs=1e-9), nxt
