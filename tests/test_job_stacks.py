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
  assert [s[-2:] for s in got["specs"]] == [stack] * 3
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

  def world(so, policy=None, noise=None, head="lidar", sensors=None):
    asked.append((head, sensors))
    raise _Built
  monkeypatch.setattr(ct, "world", world)
  task = at.Task(chest=0, body="humanoid", mount="counter", grader=grader)
  assert at.builder() is at.set_out
  for build in (at.builder(), at.builder(head="cameras", sensors="cameras"),
                at.builder("robot", sensors="cameras")):
    with pytest.raises(_Built):
      build(task)
  assert asked == [("lidar", None), ("cameras", "cameras"), ("lidar", "cameras")]


def test_the_check_flies_each_set_out_on_the_stack_it_is_told(monkeypatch):
  """`hands_check.py --head cameras`: every set-out's flight is asked the
  head and the senses (its row's `run` says both), and the check's `fly`
  hands them to the set-out's builder."""
  import hands_check
  monkeypatch.setattr(batch, "watched", lambda: None)
  monkeypatch.setattr(hands_check, "build", lambda: {"commit": "abc1234", "dirty": False})
  todo = []
  monkeypatch.setattr(hands_check, "run_pool", lambda fly, jobs, n: todo.extend(jobs) or [])
  hands_check.main(["--job", "drawer,place", "--set-outs", "0-1", "--head", "cameras"])
  assert {(j[2]["head"], j[2]["sensors"]) for j in todo} == {("cameras", "cameras")} and len(todo) == 4
  flown = []
  with monkeypatch.context() as m:
    m.setattr(hc, "fly", lambda name, k, info=None, noise=None, head="lidar", sensors=None:
              flown.append((head, sensors)) or {})
    hands_check.fly(todo[0])
  assert flown == [("cameras", "cameras")]
  built = []
  monkeypatch.setattr(at, "builder", lambda noise=None, head="lidar", sensors=None:
                      built.append((head, sensors)))
  monkeypatch.setattr(at, "attempt", lambda *a, **kw: {"run": {"commit": "abc1234"}})
  assert hc.fly("drawer", 0, head="cameras", sensors="cameras")["run"] == {
    "commit": "abc1234", "head": "cameras", "sensors": "cameras"}
  assert hc.fly("drawer", 0)["run"] == {"commit": "abc1234", "head": "lidar", "sensors": "lidar"}
  assert built == [("cameras", "cameras"), ("lidar", None)]
