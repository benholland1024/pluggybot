"""The hand jobs' instruments fly either sensor stack (#837): `scripts/solve.py`
and `scripts/hands_check.py` take `--sensors lidar|cameras` and `--head
lidar|cameras`, the LIDAR's by default, a camera head on its cameras -- and
each reaches the world's build: the head the robot wears and the senses that
feed it. Pinned at the seams, nothing flown."""
import sys
from pathlib import Path

import mujoco
import pytest

from pluggybot import batch
from pluggybot.body import STUB_WORLD
from pluggybot.evaluation import attempts as at
from pluggybot.evaluation import counter as ct
from pluggybot.evaluation import hands_check as hc
from pluggybot.perception.depth import PRESETS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class _Built(Exception):
  """Raised where a build is reached: what it was asked is enough."""


@pytest.mark.parametrize("argv, stack", [
  ([], ("lidar", "lidar")),
  (["--head", "cameras"], ("cameras", "cameras")),
  (["--sensors", "cameras"], ("cameras", "lidar")),
  (["--sensors", "cameras", "--head", "cameras"], ("cameras", "cameras")),
], ids=["default", "camera-head", "cameras-on-lidar-head", "both-named"])
def test_solve_flies_each_draw_on_the_stack_it_is_told(monkeypatch, argv, stack):
  """`--sensors` and `--head` reach every flight of a batch (`_specs`, a
  spawned process each), and each flight's world build (`hand_life`): the
  robot wears the head, and the senses feed it."""
  import solve
  monkeypatch.setattr(batch, "watched", lambda: None)
  got = {}
  monkeypatch.setattr(solve, "hands_main", lambda args: got.setdefault("specs", solve._specs(args)))
  monkeypatch.setattr(sys, "argv", ["solve.py", "--feature", "drawer", "--from", "tour", "--n", "3",
                                    *argv])
  solve.main()
  assert [s[-3:] for s in got["specs"]] == [(*stack, "part")] * 3
  asked = {}

  def spec(path, **kw):
    asked["head"] = kw.get("head", "lidar")
    return mujoco.MjSpec.from_string(STUB_WORLD)

  def body(model, data, **kw):
    asked["sensors"] = kw.get("sensors", "lidar")
    raise _Built
  monkeypatch.setattr(solve, "world_spec", spec)
  monkeypatch.setattr("pluggybot.body.body_for", body)
  row = solve._hand_job_row(got["specs"][0])
  assert "_Built" in row["error"] and (row["sensors"], row["head"]) == stack
  assert (asked["sensors"], asked["head"]) == stack


def test_the_lidar_named_on_a_head_with_none_is_refused(monkeypatch, capsys):
  """A head with no LIDAR flies on its cameras (`HumanoidMission`): both
  scripts refuse `--sensors lidar` on it before anything is built."""
  import hands_check
  import solve
  monkeypatch.setattr(batch, "watched", lambda: None)
  monkeypatch.setattr(sys, "argv", ["solve.py", "--head", "cameras", "--sensors", "lidar"])
  with pytest.raises(SystemExit):
    solve.main()
  with pytest.raises(SystemExit):
    hands_check.main(["--head", "cameras", "--sensors", "lidar"])
  assert capsys.readouterr().err.count("flies on its cameras") == 2


@pytest.mark.parametrize("grader", ["lid", "drawer", "door", "place", "table", "shelf"])
def test_a_set_out_is_built_on_the_stack_its_builder_names(monkeypatch, grader):
  """The attempt kit's set-out (`attempts.builder`, `set_out`) builds the
  robot wearing the head and fed by the senses it names, at every job --
  and by default as before: `set_out` itself, the LIDAR's."""
  asked = []

  def world(so, policy=None, noise=None, head="lidar", sensors=None, d435=None):
    asked.append((head, sensors, d435))
    raise _Built
  monkeypatch.setattr(ct, "world", world)
  task = at.Task(chest=0, body="humanoid", mount="counter", grader=grader)
  assert at.builder() is at.set_out
  for build in (at.builder(), at.builder(head="cameras", sensors="cameras"),
                at.builder("robot", sensors="cameras"), at.builder(d435=PRESETS["datasheet"])):
    with pytest.raises(_Built):
      build(task)
  assert asked == [("lidar", None, None), ("cameras", "cameras", None), ("lidar", "cameras", None),
                   ("lidar", None, PRESETS["datasheet"])]


def test_the_check_flies_each_set_out_on_the_stack_it_is_told(monkeypatch):
  """`hands_check.py --head cameras`: every set-out's flight is asked the
  head and the senses (its row's `run` says both), and the check's `fly`
  hands them to the set-out's builder."""
  import hands_check
  monkeypatch.setattr(batch, "watched", lambda: None)
  monkeypatch.setattr(hands_check, "build", lambda: {"commit": "abc1234", "dirty": False})
  todo = []
  monkeypatch.setattr(hands_check, "run_pool", lambda fly, jobs, n: todo.extend(jobs) or [])
  hands_check.main(["--job", "drawer", "--set-outs", "0", "--head", "cameras", "--d435", "noise"])
  assert todo.pop()[2]["d435"] == "noise" and not todo
  hands_check.main(["--job", "drawer,place", "--set-outs", "0-1", "--head", "cameras"])
  assert {(j[2]["head"], j[2]["sensors"]) for j in todo} == {("cameras", "cameras")} and len(todo) == 4
  flown = []
  with monkeypatch.context() as m:
    m.setattr(hc, "fly", lambda name, k, info=None, noise=None, head="lidar", sensors=None, d435="part":
              flown.append((head, sensors, d435)) or {})
    hands_check.fly(todo[0])
    hands_check.fly((*todo[0][:2], {**todo[0][2], "d435": "noise"}, None))
  assert flown == [("cameras", "cameras", "part"), ("cameras", "cameras", "noise")]
  built = []
  monkeypatch.setattr(at, "builder", lambda noise=None, head="lidar", sensors=None, d435=None, start=None:
                      built.append((head, sensors)))
  monkeypatch.setattr(at, "attempt", lambda *a, **kw: {"run": {"commit": "abc1234"}})
  assert hc.fly("drawer", 0, head="cameras", sensors="cameras")["run"] == {
    "commit": "abc1234", "head": "cameras", "sensors": "cameras"}
  assert hc.fly("drawer", 0)["run"] == {"commit": "abc1234", "head": "lidar", "sensors": "lidar"}
  assert built == [("cameras", "cameras"), ("lidar", None)]


#: A world for the touch record (`solve._Record`): the floor, a street slab on
#: it, a table with a plate's base on top (named `*_floor` as the props'
#: carcasses are), and a robot whose forearm, hand and foot stand in them.
TOUCH_WORLD = """<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <geom name="street" type="box" size="0.5 0.5 0.01" pos="2 0 0.01"/>
    <geom name="table" type="box" size="0.4 0.4 0.36" pos="0 0 0.36"/>
    <geom name="plate_floor" type="box" size="0.1 0.1 0.005" pos="0 0 0.725"/>
    <body name="bot" pos="0 0 1.5">
      <freejoint/>
      <geom name="trunk" type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="left_forearm" pos="0.02 0 -0.745"><geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
      <body name="left_hand" pos="-0.06 0 -0.745"><geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
      <body name="left_foot" pos="2 0 -1.48"><geom type="box" size="0.05 0.05 0.03" mass="0.1"/></body>
    </body>
  </worldbody>
</mujoco>"""


def test_a_touch_of_a_props_floor_is_a_touch_and_the_floors_is_none():
  """`solve._Record`'s touches: the forearm meeting a plate's base (named
  `plate_floor`, as the props' carcasses are) is a touch; the hand meeting it
  is the job; the foot on a street slab, floor -- a floor word in a name is
  floor only for what lies at the ground (the review of #837's switch: a
  substring alone hid every touch of a prop's `_floor`)."""
  from types import SimpleNamespace
  import numpy as np
  import solve
  m = mujoco.MjModel.from_xml_string(TOUCH_WORLD)
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  rec = solve._Record(SimpleNamespace(model=m, data=d, body=None, root="bot", step_now=None))
  ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
         for n in ("floor", "street", "table", "plate_floor")]
  assert rec.floor(np.array(ids)).tolist() == [True, True, False, False]
  rec()
  assert [(part, what) for _, part, what in rec.touches] == [("left_forearm", "plate_floor")]


def test_a_rows_commit_is_read_as_its_flight_begins_and_never_loses_it(monkeypatch):
  """The commit a row names is read before the flight (its process's own
  import of the tree), never after it, and a read that fails says
  "unknown" rather than turning a graded flight into an error row."""
  import attempts
  import solve
  calls = []
  monkeypatch.setattr(solve, "_commit", lambda: calls.append(1) or "abc1234")

  def life(*a, **kw):
    assert calls, "the commit was not read before the flight"
    raise _Built
  monkeypatch.setattr(solve, "hand_life", life)
  row = solve._hand_job_row(("drawer", "store", 0, None, "lidar", "lidar"))
  assert "_Built" in row["error"] and row["commit"] == "abc1234"
  monkeypatch.undo()

  def broken():
    raise ValueError("no commit")
  monkeypatch.setattr(attempts, "build", broken)
  assert solve._commit() == "unknown"


def test_a_camera_heads_recording_is_refused(monkeypatch, capsys):
  """`--record` writes the LIDAR head's house (`home_humanoid`): on a
  camera head it is refused, never a stream under the wrong world's name."""
  import solve
  monkeypatch.setattr(batch, "watched", lambda: None)

  def flies(args):
    raise _Built                     # ...never a flight, refused or not
  monkeypatch.setattr(solve, "hands_main", flies)
  monkeypatch.setattr(sys, "argv", ["solve.py", "--feature", "table", "--draw", "0", "--head",
                                    "cameras", "--record", "x.jsonl.gz"])
  with pytest.raises(SystemExit):
    solve.main()
  assert "--record writes the LIDAR head's house" in capsys.readouterr().err
