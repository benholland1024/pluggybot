"""The long flight's instrument (`scripts/long_flight.py`, #837 lane C): what
it writes of a leg and how it scores, pinned on fakes -- no world is built."""

import collections
import gzip
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import long_flight as lf  # noqa: E402
import stack_routes as sr  # noqa: E402


class _Trace:
  def __init__(self):
    self.rows = []

  def write(self, **kw):
    self.rows.append(kw)


def _life(at=(0.0, 0.0), walk=None):
  """A robot's stand-in: it stands `at` (the truth), and its walk is `walk`."""
  data = SimpleNamespace(time=0.0)
  timeouts = []

  def go_to_routine(x, y, timeout):
    timeouts.append(timeout)
    if walk is None:
      return True
    return (yield from walk())

  body = SimpleNamespace(true_pose=lambda: (at[0], at[1], 0.0), go_to_routine=go_to_routine, last_drive=None,
                         grid=SimpleNamespace(grid=np.zeros((3, 3))), match_counts={"walls_turn": 2},
                         mission=SimpleNamespace(_planning_grid=lambda: np.ones((3, 3)), placing_log=[], walls=None),
                         belief_events=collections.deque(maxlen=16))
  me = SimpleNamespace(data=data, body=body)
  rec = SimpleNamespace(trace=_Trace(), now=lambda: round(data.time, 3))
  return me, rec, timeouts


def _drive(routine, me, steps=10_000):
  """The loop's part: one command a step, the clock 2 ms on each."""
  try:
    next(routine)
    for _ in range(steps):
      me.data.time += 0.002
      routine.send(None)
  except StopIteration as e:
    return e.value
  raise AssertionError("the routine never ended")


def test_every_belief_event_reaches_the_trace_however_many_a_leg_raises():
  """The navigator keeps its last 16 belief events for a loop that drains
  them each step: read only at a leg's end, a leg that raised 40 left 16."""
  from pluggybot.navigator import BELIEF_EVENTS_KEPT
  me, rec, _ = _life()
  me.body.belief_events = collections.deque(maxlen=BELIEF_EVENTS_KEPT)
  hook = lf.Events(me, rec)
  for seq in range(1, 41):
    me.body.belief_events.append({"seq": seq, "why": "walls", "t": seq})
    hook()
  hook()
  got = [r["seq"] for r in rec.trace.rows if r.get("e") == "belief"]
  assert got == list(range(1, 41))
  # ...and the flight reads them so: the hook is on the robot's step hooks,
  # in the world built afresh after a restart too
  setup = inspect.getsource(lf._setup)
  assert "events = Events(me, rec)" in setup and "step_hooks.append(events)" in setup
  assert inspect.getsource(lf.fly).count("_setup(me, rec") == 2


def test_a_leg_the_flights_bound_closes_still_writes_its_end_map_and_verdicts():
  def forever():
    while True:
      yield None

  me, rec, _ = _life(walk=forever)
  maps, given = {}, []
  t0 = me.data.time
  result = _drive(sr._until(lf._chain(me, rec, maps, (("walk", "d_garden"),), given),
                            lambda: me.data.time - t0 >= 1.0), me)
  assert result == "budget"
  ends = [r for r in rec.trace.rows if r.get("e") == "legEnd"]
  assert len(ends) == 1 and ends[0]["result"] == "budget" and ends[0]["i"] == 0
  assert {"grid_0", "plan_0"} <= set(maps)
  assert [r["counts"] for r in rec.trace.rows if r.get("e") == "counts"] == [{"walls_turn": 2}]
  # ...and the walls a `doubt` fix forgot, only where the mission holds some
  assert not any(k.startswith("marks_") for k in maps)
  me.body.mission.forgotten = np.zeros((3, 3), dtype=bool)
  lf._leg_end(me, rec, maps, 1, 0.0, True, "")
  assert "marks_1" not in maps
  me.body.mission.forgotten[1, 2] = True
  lf._leg_end(me, rec, maps, 2, 0.0, True, "")
  assert maps["marks_2"][1, 2] and maps["marks_2"].sum() == 1
  assert maps["marks_2"] is not me.body.mission.forgotten


def test_a_walks_budget_is_the_longer_of_its_planned_one_and_the_one_from_where_it_stands():
  """Planned off the last goal alone, the garden's walk after the explore was
  timed off the start (judge2's k15: 113 s, 145-232 s from where it stood);
  from the robot alone, the park's walk from the mall's station cut two of
  judge2's arrivals."""
  legs = (("walk", "d_garden"),)
  planned = lf._planned(legs)[0]
  far = (lf._end_of("d_garden")[0] - 40.0, lf._end_of("d_garden")[1])
  me, rec, timeouts = _life(at=far)
  given = []
  assert _drive(lf._chain(me, rec, {}, legs, given), me) == "chained"
  assert timeouts[0] == given[0] == lf._budget(far, lf._end_of("d_garden")) > planned
  me, rec, timeouts = _life(at=lf._end_of("d_garden"))
  given = []
  _drive(lf._chain(me, rec, {}, legs, given), me)
  assert timeouts[0] == given[0] == planned
  assert [r["budgetS"] for r in rec.trace.rows if r.get("e") == "leg"] == [round(planned, 1)]


def _write(path, rows):
  with gzip.open(path, "wt") as f:
    for r in rows:
      f.write(json.dumps(r) + "\n")


def _truth(out, shape=(20, 20), doors=np.zeros((0, 4))):
  np.savez_compressed(out / "truth.npz", top=np.zeros(shape, np.float32), boxes=np.zeros(shape, bool),
                      x0=np.float64(0.05), y0=np.float64(0.05), cell=np.float64(0.1),
                      doors=np.asarray(doors, dtype=np.float64))


def _head():
  return {"head": {"commit": "test"}}


def test_the_score_reads_a_leg_with_no_sample_and_a_flight_with_none(tmp_path, capsys):
  """A walk refused at once ends inside one 0.1 s sample's interval, and a
  flight that crashed in its build wrote no sample: each scored, the
  flights after it too."""
  _truth(tmp_path)
  s = [{"s": [t, 0, 0, 0, 0.1, 0, 0, 0, 0]} for t in (0.0, 0.1, 0.2)]
  _write(tmp_path / "long.cameras.lowest.0.trace.jsonl.gz",
         [_head(), s[0], {"e": "leg", "i": 0, "kind": "walk", "name": "d_garden", "t": 0.0}, s[1], s[2],
          {"e": "legEnd", "i": 0, "t": 0.2, "simS": 0.2, "result": True},
          {"e": "leg", "i": 1, "kind": "walk", "name": "s_store", "t": 0.21},
          {"e": "legEnd", "i": 1, "t": 0.23, "simS": 0.02, "result": False}, {"end": {"result": "chained"}}])
  _write(tmp_path / "long.cameras.lowest.1.trace.jsonl.gz", [_head(), {"end": {"crashed": "ValueError: x"}}])
  _write(tmp_path / "long.cameras.lowest.2.trace.jsonl.gz",
         [_head(), s[0], {"e": "leg", "i": 0, "kind": "walk", "name": "d_garden", "t": 0.0}, s[1],
          {"e": "legEnd", "i": 0, "t": 0.1, "simS": 0.1, "result": True}, {"end": {"result": "chained"}}])
  lf.score(tmp_path)
  out = capsys.readouterr().out
  assert "leg 1 walk    s_store" in out and "no sample in the leg" in out
  assert "== long.cameras.lowest.1" in out and "no samples" in out
  assert "== long.cameras.lowest.2" in out


def test_a_doorway_shut_as_the_planner_grows_it_is_read_off_the_grid_it_plans_on(tmp_path, capsys):
  """The planner plans on the map with the depth camera's low layer burned in
  (`HumanoidMission._planning_grid`): a doorway only that layer shuts is shut
  for it, and the score says so off the leg's `plan_<i>`."""
  from pluggybot.humanoid.mission import LOW_BURN
  door = [0, 1.0, 0.5, 1.5]                    # along x, at y 1.0, x 0.5 to 1.5
  _truth(tmp_path, doors=[door])
  grid = np.full((20, 20), -2.0, np.float32)   # all of it seen, all floor
  plan = grid.copy()
  plan[10, 5:15] = LOW_BURN
  t = lf.truth(tmp_path)
  assert lf._map_row(grid, t, 0.1, 0.0, 0.0)["doorsShutGrown"] == 0
  assert lf._map_row(grid, t, 0.1, 0.0, 0.0, plan)["doorsShutGrown"] == 1
  np.savez_compressed(tmp_path / "long.cameras.lowest.0.maps.npz", grid_0=grid, plan_0=plan,
                      res=np.float64(0.1), x_min=np.float64(0.0), y_min=np.float64(0.0))
  _write(tmp_path / "long.cameras.lowest.0.trace.jsonl.gz",
         [_head(), {"s": [0.0, 0, 0, 0, 0, 0, 0, 0, 0]},
          {"e": "leg", "i": 0, "kind": "walk", "name": "d_garden", "t": 0.0},
          {"s": [0.1, 0, 0, 0, 0, 0, 0, 0, 0]}, {"e": "legEnd", "i": 0, "t": 0.1, "simS": 0.1, "result": True},
          {"end": {"result": "chained"}}])
  lf.score(tmp_path)
  assert "doorways seen 1, shut 0 (grown 1)" in capsys.readouterr().out


def test_a_fall_and_a_restart_in_one_flight_are_refused_before_anything_is_built(tmp_path, monkeypatch):
  """C71's review: the push is the instrument's. A save taken inside it
  carried `xfrc_applied` into the world built afresh, which had no shove
  to finish or zero it -- nor any to push where its gate came after the
  save."""
  import pytest
  built = []
  monkeypatch.setattr(sr, "build", lambda *a, **kw: built.append(a))
  with pytest.raises(ValueError, match="fly apart"):
    lf.fly("cameras", 0, tmp_path, lf.LEGS, "torques", "door", 1, 3)
  assert not built and not list(tmp_path.iterdir())


def test_a_fall_names_its_place_or_its_place_and_another_push():
  """`--fall door:front60` (C71's refusal falls): the door's leg and gate,
  that push; its files named apart; anything else refused."""
  import pytest
  leg, gate, _, _ = lf.FALLS["door"]
  assert lf.fall_of("door") == lf.FALLS["door"]
  assert lf.fall_of("door:front60") == (leg, gate, "front", 60.0)
  assert lf.fall_of("door:back72.5") == (leg, gate, "back", 72.5)
  for bad in ("attic", "door:up60", "door:front", "door:frontx"):
    with pytest.raises(ValueError):
      lf.fall_of(bad)
  assert lf.stem("cameras", "torques", 3, "door:front60") == "long.cameras.torques.3.fall-door-front60"
  assert lf.stem("cameras", "torques", 3, "door") == "long.cameras.torques.3.fall-door"


def _keeper_fakes(monkeypatch):
  from pluggybot import continuation
  moving: dict = {}
  monkeypatch.setattr(continuation, "_moving", lambda life: moving.get(life.root, []))
  act = SimpleNamespace(name="station_house", part=None)
  act.part_way = lambda data, living: act.part if "pluggybot" in living else None
  me = SimpleNamespace(root="pluggybot", dead=None, resets=[], activities=[act], data=None)
  other = SimpleNamespace(root="r2_pluggybot", dead=None, resets=[], activities=None, data=None)
  return moving, act, me, other


def test_the_restart_saves_only_where_the_served_keeper_would(monkeypatch):
  """C71's review: the restart's save took none of the keeper's guards.
  Not where a living body is mid-move, nor an activity part-way for a
  living robot, nor in the step a death or a stand-up landed in; a dead
  robot's posture holds nothing (`continuation.Keeper`)."""
  moving, act, me, other = _keeper_fakes(monkeypatch)
  landing = lf.Landing([me, other])
  landing()
  assert lf._save_ready([me, other], landing) == []
  moving["pluggybot"] = ["getting up"]
  assert lf._save_ready([me, other], landing) == ["pluggybot: getting up"]
  moving.clear()
  act.part = "a plug in a hand"
  assert lf._save_ready([me, other], landing) == ["station_house: a plug in a hand"]
  act.part = None
  me.resets.append("reset")
  landing()
  assert lf._save_ready([me, other], landing) == ["a death or a stand-up landed"]
  landing()
  assert lf._save_ready([me, other], landing) == []
  other.dead, moving["r2_pluggybot"] = {"cause": "stuck"}, ["getting up"]
  landing()
  assert lf._save_ready([me, other], landing) == ["a death or a stand-up landed"]
  landing()
  assert lf._save_ready([me, other], landing) == []


def test_the_restart_reads_the_keepers_guards_before_it_captures():
  """...and the one line of wiring: the save is held for `_save_ready`
  before `continuation.capture`, its `saved` row saying whether it was
  clean."""
  src = inspect.getsource(lf.fly)
  assert src.index("_save_ready(") < src.index("continuation.capture(")
  assert "clean=not unclean" in src


def test_every_placing_entry_reaches_the_trace_and_leaves_the_list():
  """A placing window's log (`HumanoidMission.placing_log`) drained into the
  trace each step, in order, as `placing` rows."""
  me, rec, _ = _life()
  hook = lf.Events(me, rec)
  me.body.mission.placing_log.extend([{"t": 1.0, "kind": "open"}, {"t": 2.0, "kind": "fit"}])
  hook()
  assert [r["kind"] for r in rec.trace.rows if r.get("e") == "placing"] == ["open", "fit"]
  assert me.body.mission.placing_log == []


def test_a_head_not_the_lidars_flies_into_files_of_its_own():
  """A camera head's flight (#837) is named apart from the LIDAR head's of the
  same arm, ankle rule and draw; the LIDAR head's keeps its name."""
  assert lf.flight_name("cameras", "torques", 0) == "long.cameras.torques.0"
  assert lf.flight_name("cameras", "torques", 0, "cameras") == "long.cameras.torques.0.cameras"
  assert lf.stem("cameras", "torques", 3, "door", head="cameras") == "long.cameras.torques.3.cameras.fall-door"


def test_chain_a_is_the_chain_every_judge_flew_and_chain_b_flies_apart():
  """`--chain` (#837 lane C): the default is chain a, its legs, names and
  head as before; chain b is held out, its own routes' ends and the
  facility's station, its files named apart with the draw still the
  name's fourth part (C72's door tables read it there)."""
  assert lf.CHAINS["a"] is lf.LEGS and lf.lapped(1) == lf.LEGS
  assert [n for _, n in lf.LEGS] == ["e_start_1", "d_garden", "s_store", "p_lab_from_store", "d_shop",
                                     "c_mall", "s_park", "home"]
  assert lf.stem("cameras", "torques", 3, laps=3) == "long.cameras.torques.3.laps3"
  b = lf.lapped(2, chain="b")
  assert [n for _, n in b[:9]] == ["e_start_1", "s_kitchen", "p_workshop_from_living", "d_room_east",
                                   "p_study_from_lobby", "c_facility", "d_lab", "s_shop", "home"]
  assert b[9:] == b[1:9], "a later lap is every leg but the explore again"
  assert all(n in sr.ROUTES for k, n in b if k != "walk" or n != "home")
  name = lf.stem("lidar", "torques", 0, laps=3, keep="lies", chain="b")
  assert name == "long.lidar.torques.0.laps3.keep-lies.chain-b" and name.split(".")[3] == "0"
  assert inspect.signature(lf.fly).parameters["chain"].default == "a"


def test_a_fall_on_chain_b_is_refused_before_anything_is_built(tmp_path, monkeypatch):
  import pytest
  built = []
  monkeypatch.setattr(sr, "build", lambda *a, **kw: built.append(a))
  with pytest.raises(ValueError, match="chain a only"):
    lf.fly("cameras", 0, tmp_path, lf.LEGS_B, "torques", "door", chain="b")
  assert not built and not list(tmp_path.iterdir())
  monkeypatch.setattr(sys, "argv", ["long_flight.py", "--chain", "b", "--fall", "door", "--out", str(tmp_path)])
  with pytest.raises(SystemExit):
    lf.main()
  assert not built


def test_the_instruments_fly_the_robots_own_fix_unless_told(tmp_path, monkeypatch):
  """#837 lane C's packet 2: `--keep` unsaid flies what the camera robot's
  dock fix does (`HumanoidMission.fix_keeps`, `floor`), never a default of
  the scripts' own (they flew `drop` while the robot kept its floor)."""
  from pluggybot import batch
  from pluggybot.humanoid.mission import HumanoidMission
  own = HumanoidMission.fix_keeps
  assert own == "floor"
  for mod in (lf, sr):
    assert inspect.signature(mod.fly).parameters["keep"].default == own, mod.__name__
  jobs = []
  monkeypatch.setattr(batch, "watched", lambda: None)
  for mod, argv, at in ((lf, ["long_flight.py", "--k", "0"], 10),
                        (sr, ["stack_routes.py", "--route", "l_mall"], 5)):
    monkeypatch.setattr(mod, "_job", lambda j, at=at: jobs.append(j[at]))
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(tmp_path)])
    mod.main()
  assert jobs == [own, own]


def test_a_flights_end_says_what_its_reaches_did(tmp_path, monkeypatch):
  """`placesCarried`, as a job's row has it (#837), in both flyers' `end`: a
  charge's reach is counted nowhere else. A flight restarted part-way counts
  afresh, so what came before is on its `saved`."""
  from pluggybot import continuation, tick
  from pluggybot.humanoid.mission import HumanoidMission
  monkeypatch.setattr(HumanoidMission, "fix_keeps", HumanoidMission.fix_keeps)
  worlds = iter([2, 1, 5])

  def life(n):
    mission = SimpleNamespace(judge=None, net_log=[], **{m: None for m in lf.MARKS})
    body = SimpleNamespace(
      stepper=None, step_hooks=[], last_hooks=[], mission=mission, last_drive=None, belief_events=[],
      grid=SimpleNamespace(resolution=0.1, x_min=0.0, y_min=0.0), start_at=lambda *a: None,
      hold_routine=lambda s: None, go_to_routine=lambda *a, **k: iter(()), charging=lambda: False,
      true_pose=lambda: (0.0, 0.0, 0.0), places_carried={"reaches": n, "mostDeg": 3.1}, second_ways={})
    return SimpleNamespace(body=body, data=SimpleNamespace(time=1.0), fall_rows=[], world_fingerprint="",
                           begin=lambda *a, **k: SimpleNamespace(close=lambda: None))

  class Rec:
    t0 = falls0 = 0

    def __init__(self, life, trace):
      self.trace = trace

    def sample(self):
      pass

    def now(self):
      return 0.0
  for mod, name, fake in (
      (sr, "build", lambda *a, **k: (life(next(worlds)), life(0))), (sr, "Recorder", Rec),
      (sr, "_watch_plans", lambda *a: None), (sr, "life_start", lambda life: (0.0, 0.0, 0.0)),
      (tick, "run_many", lambda *a, **k: (True, None)),
      (lf, "_setup", lambda *a: (SimpleNamespace(seen=0), None)), (lf, "_run", lambda *a: "chained"),
      (lf, "_save_ready", lambda *a: []), (lf, "Landing", lambda lives: None),
      (continuation, "LastStep", lambda life: SimpleNamespace(hook=None)),
      (continuation, "capture", lambda *a, **k: None), (continuation, "write", lambda *a: None),
      (continuation, "read", lambda p: SimpleNamespace(t=1.0)), (continuation, "restore", lambda *a: "")):
    monkeypatch.setattr(mod, name, fake)

  def rows(path):
    with gzip.open(path, "rt") as f:
      return [json.loads(line) for line in f]
  end = rows(sr.fly("d_garden", "cameras", 0, tmp_path))[-1]["end"]
  assert end["placesCarried"] == {"reaches": 2, "mostDeg": 3.1}
  got = rows(lf.fly("cameras", 0, tmp_path, lf.LEGS, restart_after=0))
  saved, = [r for r in got if r.get("e") == "saved"]
  assert saved["placesCarried"]["reaches"] == 1
  assert got[-1]["end"]["placesCarried"]["reaches"] == 5
