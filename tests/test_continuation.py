"""A restart is a continuation (issue #345).

The served world's process ends -- a deploy, a crash, the hourly ceiling --
and the next one carries on from the world it saved. These pin the rules
that make it so, each on the cheapest world that can fail for the right
reason: the physics by name and exactly, what a robot believes and whether
it is dead, the jobs it holds, the History line, the keeper's seam, and
the ways a saved world is NOT put back (a crash loop, a changed world, maps
of another epoch). The bookkeeping is pinned on the stub body
(`tests/test_body.py`); what is the body's -- its bodies, its maps, its
sensors stepping on -- on the served humanoid. The flown parity check is
`scripts/determinism_spike.py --resume-at`.
"""

import itertools
import json
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot import continuation, tick
from pluggybot.activity.base import Activity, ActivitySet
from pluggybot.body import RackPose, body_for
from pluggybot.economy.tasks import TaskBoard
from pluggybot.humanoid import model as hm
from pluggybot.lifecycle import HUMANOID_HOME, HubLifecycle, task_board, world_config
from pluggybot.mission.errand import programmed_errand
from pluggybot.mind.thoughts import HISTORY
from pluggybot.procedure.steps import Program, Step
from pluggybot.robot import world_spec
from pluggybot.telemetry import vitals
from pluggybot.tick import MissionAborted
from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path
from test_humanoid_body import _floor


class _Stop(Exception):
  """Raised at the top of the day loop: the prelude is what is under test."""


def _world():
  cfg = world_config(HUMANOID_HOME)
  model = world_spec(cfg["model"]).compile()
  return cfg, model, mujoco.MjData(model)


def _board(tmp_path, tasks: bool, rebase: bool, world: str = HUMANOID_HOME):
  return (task_board(str(tmp_path / "tasks.json"), world=world, rebase=rebase)
          if tasks else None)


def _stub(tmp_path, tasks: bool = False, rebase: bool = True, **kw) -> HubLifecycle:
  """The loop's bookkeeping on the stub body: every other claim."""
  return stub_life(tasks=_board(tmp_path, tasks, rebase, kw.get("world", HUMANOID_HOME)),
                   **kw)


def _humanoid(tmp_path, **kw) -> HubLifecycle:
  """The served body in its house (#559): for a claim about its body, its
  maps or its senses."""
  cfg, model, data = _world()
  return HubLifecycle(model, data, realtime=False, world=HUMANOID_HOME,
                      battery_wh=cfg["battery_wh"],
                      grid_bounds=cfg["grid_bounds"],
                      low_battery_wh=cfg["low_battery_wh"], **kw)


def _walk(life, seconds: float, v: float, w: float) -> None:
  life.body.run(life.body.velocity_routine(seconds, v, w))


def _lap():
  """A procedure's errand, as the robot's own `procedure:<name>` builds it
  (`lifecycle.errand_from`): no job behind it."""
  return programmed_errand(Program.single("lap", [Step("wait", {"seconds": 1.0})]),
                           task="program", name="procedure")


def _restored(life, snap=None, max_sim_time: float = 600.0):
  """`begin` and the restore, as `run` does them: the day routine, undriven."""
  day = life.begin(world_config(life.world)["start"], max_sim_time=max_sim_time)
  if snap is not None:
    continuation.restore([life], snap)
  return day


def _prelude(life, snap=None, max_sim_time: float = 600.0, day=None):
  """...and the day routine driven up to its loop's first pass."""
  if day is None:
    day = _restored(life, snap, max_sim_time)

  def stop():
    raise _Stop

  life.at_loop_top.append(stop)
  with pytest.raises(_Stop):
    life.body.run(day)


def _history(life) -> list[str]:
  return [ln for ln in life.thoughts.texts[HISTORY].splitlines() if ln.strip()]


def _saved(life, tmp_path, last_step=None) -> continuation.Snapshot:
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture([life], life.world_fingerprint,
                                          last_step=last_step), path)
  return continuation.read(path)


#: ...and a humanoid's save on a step NO controller's period divides (#559):
#: 687 steps, against its reach's 5 and its policies' 10 -- on one they all
#: divide, a fresh controller ticks in step with the saved one by chance.
OFF_EVERY_PERIOD_S = 1.374


def _hold(life, seconds: float) -> None:
  life.body.run(life.body.hold_routine(seconds))


# ---- the physics, by name and exactly ----------------------------------------


def test_the_physics_comes_back_exactly_and_the_warm_start_is_why():
  """MEASURED before the design: MuJoCo's state put back field by field
  steps on bit for bit -- and without the solver's warm start the same
  step parts by 1e-12, which a parity check would read as a changed world.
  The premise half fails if a save stops carrying `qacc_warmstart`."""
  _, model, data = _world()
  data.ctrl[:] = np.random.default_rng(0).uniform(-0.5, 0.5, model.nu)
  for _ in range(400):
    mujoco.mj_step(model, data)
  index, arrays = continuation.physics(model, data)
  for _ in range(400):
    mujoco.mj_step(model, data)
  want = np.concatenate([data.qpos, data.qvel])

  def again(drop_warm: bool) -> np.ndarray:
    d = mujoco.MjData(model)
    a = dict(arrays, warm=np.zeros_like(arrays["warm"])) if drop_warm else arrays
    continuation.put_physics(model, d, index, a)
    for _ in range(400):
      mujoco.mj_step(model, d)
    return np.concatenate([d.qpos, d.qvel])

  assert np.array_equal(again(drop_warm=False), want)
  assert not np.array_equal(again(drop_warm=True), want)


def test_a_restore_steps_again_the_step_it_was_saved_after():
  """A running world's forward pass -- its contacts, positions, sensors --
  is the one its last step began with, a step behind its `qpos`, and
  everything between two steps reads it: the walking policy deciding, a
  fork's contacts. Forwarded fresh at the saved instant, a restore parted
  wherever the policy decided first (#420). The save carries where that
  step began and the restore steps it again: what a reader sees comes back
  bit for bit. The premise half: forwarded at the instant, none of it
  does; and a step whose input changed after it is not replayed."""
  _, model, data = _world()
  rng = np.random.default_rng(0)
  last = continuation.LastStep(SimpleNamespace(model=model, data=data))
  for _ in range(400):
    data.ctrl[:] = rng.uniform(-0.5, 0.5, model.nu)
    mujoco.mj_step(model, data)
    last.hook()
  index, arrays = continuation.physics(model, data, last)

  def seen(d) -> list:
    return [d.xpos, d.xmat, d.sensordata, d.qacc, d.actuator_force,
            d.contact.geom[:d.ncon], d.contact.pos[:d.ncon]]

  back = mujoco.MjData(model)
  continuation.put_physics(model, back, index, arrays)
  assert not all(np.array_equal(a, b) for a, b in zip(seen(back), seen(data)))
  assert continuation.replay(model, back, index, arrays)
  assert all(np.array_equal(a, b) for a, b in zip(seen(back), seen(data)))
  assert np.array_equal(back.qpos, data.qpos) and back.time == data.time
  # ...and a step whose input moved after it lands elsewhere: the saved
  # state is put back, forwarded at the instant
  moved = dict(arrays, ctrl=arrays["ctrl"] + 0.1)
  other = mujoco.MjData(model)
  continuation.put_physics(model, other, index, moved)
  assert not continuation.replay(model, other, index, moved)
  assert np.array_equal(other.qpos, data.qpos) and other.time == data.time


#: The house's three loose blocks, one pushed into the next (#779): block_0
#: woken by the push at 120, block_1 by its touch at 223, block_2 by
#: block_1's at 336, and all three asleep again by 496.
BLOCK_SAVES = (200, 223, 336, 460)


def _blocks(model, data, start: int, stop: int, last=None) -> list:
  """The house stepped bare, block_0 pushed toward block_1: what each step
  left, the robot never asleep."""
  b0 = model.body("block_0").id
  robot = int(model.body_treeid[model.body("pluggybot").id])
  seen = []
  for i in range(start, stop):
    data.xfrc_applied[b0] = [0.0, 1.2, 0.0, 0.0, 0.0, 0.0] if 120 <= i < 240 else 0.0
    mujoco.mj_step(model, data)
    if last is not None:
      last.hook()
    assert data.tree_asleep[robot] < 0, f"the robot asleep at step {i}"
    seen.append((data.qpos.copy(), data.qvel.copy(), np.array(data.tree_asleep),
                 data.sensordata.copy(), data.qacc_warmstart.copy()))
  return seen


def test_a_world_saved_with_islands_asleep_steps_on_through_their_waking_and_sleeping():
  """The served house sleeps what rests (#779), and a save carries it: saved
  with blocks asleep, on the step one is woken by a touch, and on the step
  one falls asleep again, the world comes back and steps on bit for bit
  through every wake and sleep after -- the robot never asleep. Put back
  as MuJoCo's own state calls put it, every island woke at the restore."""
  _, model, data = _world()
  t1 = int(model.body_treeid[model.body("block_1").id])
  last = continuation.LastStep(SimpleNamespace(model=model, data=data))
  saved, seen = {}, []
  for k in BLOCK_SAVES:
    seen += _blocks(model, data, len(seen), k + 1, last)
    saved[k] = continuation.physics(model, data, last)
  seen += _blocks(model, data, len(seen), 600)
  assert seen[200][2][t1] >= 0 and seen[223][2][t1] < 0 <= seen[460][2][t1], "the premise"
  for k in BLOCK_SAVES:
    index, arrays = saved[k]
    back = mujoco.MjData(model)
    continuation.put_physics(model, back, index, arrays)
    assert continuation.replay(model, back, index, arrays), k
    for i, (a, b) in enumerate(zip(_blocks(model, back, k + 1, 600), seen[k + 1:])):
      assert all(np.array_equal(x, y) for x, y in zip(a, b)), (k, k + 1 + i)


def test_a_save_from_a_world_that_never_slept_carries_on_in_one_that_does():
  """The first restart into a sleeping world (#779) is of a save from one
  that never slept, which carries no sleep at all: it comes back in place,
  its last step stepped again, every tree awake -- and steps on as the world
  that never slept did until the first tree has rested long enough to sleep
  (`mjMINAWAKE` steps, the one stepped again among them), then sleeps."""
  _, model, _ = _world()
  _, never, _ = _world()
  never.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
  data = mujoco.MjData(never)
  rng = np.random.default_rng(0)
  last = continuation.LastStep(SimpleNamespace(model=never, data=data))
  for _ in range(400):
    data.ctrl[:] = rng.uniform(-0.5, 0.5, never.nu)
    mujoco.mj_step(never, data)
    last.hook()
  index, arrays = continuation.physics(never, data, last)
  for k in ("sleep", "before/sleep"):
    arrays.pop(k)
  index.pop("trees")
  want = []
  for _ in range(mujoco.mjMINAWAKE - 2):
    mujoco.mj_step(never, data)
    want.append(np.concatenate([data.qpos, data.qvel]))
  back = mujoco.MjData(model)
  continuation.put_physics(model, back, index, arrays)
  assert continuation.replay(model, back, index, arrays)
  for w in want:
    assert (back.tree_asleep < 0).all()
    mujoco.mj_step(model, back)
    assert np.array_equal(np.concatenate([back.qpos, back.qvel]), w)
  assert (back.tree_asleep < 0).all()
  mujoco.mj_step(model, back)
  assert (back.tree_asleep >= 0).any(), "the props rested the step again and nine more"


def test_a_body_is_put_back_by_name_not_by_where_it_sits_in_the_state():
  """A new build's world reorders `qpos`: the save names every joint (an
  unnamed one by its body) and a world that lists them the other way round
  still gets each back."""
  xml = """<mujoco><worldbody>
    <body name="{a}" pos="0 0 1"><freejoint/><geom size=".1"/></body>
    <body name="{b}" pos="1 0 1"><freejoint/><geom size=".1"/></body>
  </worldbody></mujoco>"""
  one = mujoco.MjModel.from_xml_string(xml.format(a="alpha", b="beta"))
  two = mujoco.MjModel.from_xml_string(xml.format(a="beta", b="alpha"))
  d1 = mujoco.MjData(one)
  d1.qpos[0:3] = [5.0, 6.0, 7.0]                 # alpha
  d1.qpos[7:10] = [-1.0, -2.0, -3.0]             # beta
  index, arrays = continuation.physics(one, d1)
  d2 = mujoco.MjData(two)
  got = continuation.put_physics(two, d2, index, arrays)
  assert got == {"joints": 2, "jointsMissed": 0}
  assert list(d2.qpos[7:10]) == [5.0, 6.0, 7.0]  # alpha is second here
  assert list(d2.qpos[0:3]) == [-1.0, -2.0, -3.0]


# ---- what the robot believes, and whether it is alive -------------------------


def test_a_restart_restores_the_pack_the_pose_the_maps_and_the_clock(tmp_path):
  """The issue's round trip: step a world, save it, build a fresh one from
  the save. Pose, pack, belief, the occupancy grid, the dock's frame, the
  clock -- each asserted, because each one missing is a restart that
  resets something: a robot at 5 % in minute 59 woke at 100 %."""
  life = _humanoid(tmp_path)
  life.body.start_at(*world_config(HUMANOID_HOME)["start"])
  life.body.start_discovery()
  _walk(life, 1.0, 0.3, 0.6)                           # scans, travel
  life.battery.energy_wh = 0.37
  life.floor_explored = True
  life.explore_deadline = 12.5
  snap = _saved(life, tmp_path)

  back = _humanoid(tmp_path)
  _prelude(back, snap)
  assert back.data.time == life.data.time
  assert np.array_equal(back.data.qpos, life.data.qpos)
  assert back.battery.energy_wh == 0.37
  assert back.body.pose == life.body.pose
  assert np.array_equal(back.body.grid.grid, life.body.grid.grid)
  assert (life.body.grid.grid != 0).any()     # the map had something in it
  assert back.body.rack == life.body.rack
  assert back.floor_explored and back.explore_deadline == 12.5
  # ...and it never went back to the start pose or looked round: nothing moved
  assert back.data.time == life.data.time


def test_a_restored_humanoid_steps_on_exactly_as_if_nothing_had_stopped(tmp_path):
  """The parity rule on the humanoid (#559), saved mid-walk where nothing
  in particular decides next: its drivers' steps and targets, the gains they
  set in the MODEL, its senses' noise, its reach and its reckoning's planted
  foot all ride the save, and the same walk after a restore steps the same
  body and paints the same maps."""
  life = _humanoid(tmp_path, near_field=True)
  start = world_config(HUMANOID_HOME)["start"]
  life.body.start_at(*start)
  last = continuation.LastStep(life)
  life.body.step_hooks.append(last.hook)
  m = life.body.mission
  m.run(m._drive_routine(OFF_EVERY_PERIOD_S, 0.5, 0.3))
  snap = _saved(life, tmp_path, last)
  m.run(m._drive_routine(1.0, 0.6, -0.4))

  back = _humanoid(tmp_path, near_field=True)
  back.begin(start)
  continuation.restore([back], snap)
  b = back.body.mission
  b.run(b._drive_routine(1.0, 0.6, -0.4))
  assert np.array_equal(back.data.qpos, life.data.qpos)
  assert back.body.pose == life.body.pose
  assert np.array_equal(back.body.grid.grid, life.body.grid.grid)
  assert np.array_equal(back.near_field.height, life.near_field.height, equal_nan=True)


def _walked(mission, steps: int):
  for _ in range(steps):
    yield from mission._nav_routine(0.5, 0.3)


def _scans(life) -> list[float]:
  """Every scan its LIDAR takes from here, by the time it was taken."""
  m, times = life.body.mission, []
  scan = m._scan
  m._scan = lambda: times.append(float(life.data.time)) or scan()
  return times


def test_a_save_on_a_step_whose_scan_is_still_to_come_resumes_on_that_step(tmp_path):
  """The keeper saves inside a step's hooks, and a walk's step does its
  bookkeeping after them (`_after_step`): its look, the depth frame's fold
  and its scan. Saved on a step whose scan was due, the world came back
  with that scan untaken, the restored process took it a step late -- and
  every scan after it, each scheduled off the last -- and the belief, the
  map and the camera's layer parted from the world flown straight through:
  one keeper save in 50 (#749). A step a routine still owes its bookkeeping
  is saved so, and the restore does it on the step it steps again
  (`Body.book_owed`)."""
  life = _humanoid(tmp_path, near_field=True)
  start = world_config(HUMANOID_HOME)["start"]
  life.body.start_at(*start)
  m = life.body.mission
  path = tmp_path / "world.npz"
  keeper = continuation.Keeper([life], path, every_s=1e9)
  m.run(_walked(m, 100))
  t0, scans = float(life.data.time), _scans(life)
  keeper._next = m._next_scan                  # ...the step its scan is due
  m.run(_walked(m, 150))
  snap = continuation.read(path)
  assert keeper.saves == 1 and snap.t in scans, "saved on a step whose scan was due"

  back = _humanoid(tmp_path, near_field=True)
  back.begin(start)
  again = _scans(back)
  continuation.restore([back], snap)
  b = back.body.mission
  b.run(_walked(b, 150 - round((snap.t - t0) / m.model.opt.timestep)))
  assert back.data.time == life.data.time
  assert again == [t for t in scans if t >= snap.t], "scanned a step late"
  assert b._next_scan == m._next_scan
  assert np.array_equal(back.data.qpos, life.data.qpos)
  assert back.body.pose == life.body.pose
  assert np.array_equal(back.body.grid.grid, life.body.grid.grid)
  assert np.array_equal(b.low, m.low)
  assert np.array_equal(back.near_field.height, life.near_field.height, equal_nan=True)


def test_what_a_restored_humanoid_places_its_senses_through_comes_back_as_it_was():
  """The parity rule where the robot's model of itself is posed: its
  LIDAR's band is laid at the height and the waist's turn its odometry's
  model last read (`_scan`), a look is placed through that model and a spot
  through the reach's, each posed again only at its loop's next tick; and
  its last look, the frames a watch is taken on and the IMU's last reading
  each decide what comes next. Fresh after a restore, the first band was laid
  off the drawing's zero pose and the robot looked at its first step, and
  `determinism_spike.py --resume-at 1` parted 18 ms after the restore. A
  save from before them, or one whose places did not come back, leaves
  them fresh, to be posed at the next tick and looked from anew."""
  a, b, c = body_for(*_floor()), body_for(*_floor()), body_for(*_floor())
  try:
    ma, mb, mc = a.mission, b.mission, c.mission
    q = np.linspace(-0.3, 0.3, len(hm.JOINT_NAMES))
    q[ma.odo.sm.waist] = 0.25
    ma.odo.sm.pose(q, np.array([0.2, 0.0, -0.98]))
    ma.reach.self_model.pose(-q, np.array([0.0, 0.1, -0.99]))
    ma._place_look = (5.0, (1.0, 2.0, 0.5))
    for _ in range(7):
      ma.sight.step(0.0)
    ma.stand.trunk.accel = np.array([0.1, 0.2, 9.7])
    # ...and the plan it holds, with what kept its stand-in off the goal (#700)
    ma._plan_memo = ((1.0, 2.0), 0.5, (0.2, 0.0), [(0.6, 2.0)], (0.6, 2.0), (1.0, 1.95))
    state, arrays = ma.kept_state()
    mb.restore_kept(json.loads(json.dumps(state)), arrays)
    assert mb._plan_memo == ma._plan_memo
    for sa, sb in ((ma.odo.sm, mb.odo.sm), (ma.reach.self_model, mb.reach.self_model)):
      assert np.array_equal(sb.q, sa.q) and np.array_equal(sb.d.qpos, sa.d.qpos)
      assert np.array_equal(sb.d.site_xpos, sa.d.site_xpos)
    laid = []
    for m in (ma, mb):
      m.lidar.band = lambda data, level, z, joints=None, drop=None: laid.append(
        (np.asarray(level).tolist(), z, joints))
      m._scan()
    assert laid[0] == laid[1] and laid[1][2] != {j: 0.0 for j in hm.WAIST}, \
      "the band laid at the height and the waist's turn the save had"
    assert mb._stance_frame() == ma._stance_frame()
    assert mb._place_look == ma._place_look
    assert mb.sight.kept_state() == ma.sight.kept_state() == {"n": 7}
    assert np.array_equal(mb.stand.trunk.accel, ma.stand.trunk.accel)
    mb.restore_kept(json.loads(json.dumps(state)), {k: v for k, v in arrays.items() if k != "grid"})
    assert mb._place_look == (-math.inf, None), "no map back, no places: it looks anew"
    old = {k: v for k, v in state.items() if k not in ("selfModel", "placeLook", "sight")}
    old["trunk"] = {k: v for k, v in state["trunk"].items() if k != "accel"}
    old["reach"] = {k: v for k, v in state["reach"].items() if k != "selfModel"}
    old["memo"] = state["memo"][:5]               # a save from before #700
    mc.restore_kept(json.loads(json.dumps(old)), arrays)
    assert mc._plan_memo == ma._plan_memo[:5] + (None,), "held whole, and read by `_plan_to`"
    for sm in (mc.odo.sm, mc.reach.self_model):
      assert not sm.q.any(), "posed at its loop's next tick"
    assert mc._place_look == (-math.inf, None)
    assert mc.sight.kept_state() == {"n": 0} and mc.stand.trunk.accel is None
  finally:
    for body in (a, b, c):
      body.close()


def test_a_step_its_routine_books_after_the_hooks_is_owed_that_and_a_save_keeps_it():
  """What a save taken inside a step's hooks cannot see (#749): whether
  the routine stepping the body books the step after them (`_after_step`:
  the walking look, the depth frame's fold, the scan). A walk's step owes
  it from its hooks until it is booked; a step no routine books (a hand's
  settle) owes none; a stop raised in the hooks, thrown into the routine,
  leaves it owed -- what a run's end saves. The save keeps it, and a
  restore books it once (`book_owed`), as the routine would have: the scan
  its time had come for, taken at the saved instant. ⚠ A save from before
  it owes nothing, and its due scan waits for the next step booked, as it
  always did."""
  a, b, c = body_for(*_floor()), body_for(*_floor()), body_for(*_floor())
  try:
    m = a.mission
    owed, kept = [], []
    a.step_hooks.append(lambda: owed.append(m._owed))
    a.run(m._nav_routine(0.0, 0.0))
    assert owed == [True] and not m._owed, "a walk's step is owed its bookkeeping until booked"
    a.run(a.settle_routine(m.model.opt.timestep))
    assert owed == [True, False] and not m._owed, "a step no routine books owes none"
    walk = m._nav_routine(0.0, 0.0)
    next(walk)                         # ...its command never stepped: closed at it,
    walk.close()                       # as a fall's or a stand-up's wrapper closes one
    a.run(a.settle_routine(m.model.opt.timestep))
    assert owed[-1] is False, "a step another routine stepped, owed by one never stepped"
    walk = m._nav_routine(0.0, 0.0)
    next(walk)                         # ...or thrown into there: the other robot's
    with pytest.raises(MissionAborted):  # hook raised before this one's step was booked
      walk.throw(MissionAborted("stop_when"))
    a.run(a.settle_routine(m.model.opt.timestep))
    assert owed[-1] is False, "a step owed by one a stop was thrown into, never stepped"
    stale, walk = m._nav_routine(0.0, 0.0), m._nav_routine(0.0, 0.0)
    next(stale)                        # ...a stale command, never stepped,
    command = next(walk)               # and the one stepped next, whose step it is:
    stale.close()                      # the stale one closed (or collected) meanwhile
    a.stepper.step(command)
    assert owed[-1] is True, "a stale routine's close disarmed the one whose step it was"
    with pytest.raises(StopIteration):
      next(walk)                       # ...which books it
    assert not m._owed

    def stop():
      kept.append(m.kept_state())
      raise MissionAborted("stopping: SIGTERM")
    a.step_hooks.append(stop)
    m._next_scan = 0.0                              # ...its scan's time has come
    with pytest.raises(MissionAborted):
      a.run(m._nav_routine(0.0, 0.0))
    state, arrays = (json.loads(json.dumps(kept[0][0])), kept[0][1])
    assert m._owed and state["owed"], "a stop in the hooks leaves the step owed, and saved so"
    assert a.book_owed() and not a.book_owed() and m._next_scan > 0.0
    for body in (b, c):
      body.data.time = a.data.time                  # ...as the restore puts the clock back
    b.mission.restore_kept(state, arrays)
    assert b.book_owed() and not b.book_owed(), "booked once"
    assert b.mission._next_scan == m._next_scan, "the scan the step owed, taken at the saved instant"
    c.mission.restore_kept({k: v for k, v in state.items() if k != "owed"}, arrays)
    assert not c.book_owed() and c.mission._next_scan == 0.0, \
      "a save from before the rule owes nothing: its due scan waits for the next step booked"
  finally:
    for body in (a, b, c):
      body.close()


def test_a_step_a_death_or_a_stand_up_closed_its_routine_at_owes_nothing(tmp_path):
  """A procedure's verb is closed the step its robot dies
  (`steps._until_down_routine`), and a long routine the step a stand-up
  lands (`_until_stood_up_routine`), that step booked by nobody: a save
  after it -- a run's end right there -- kept it owed, and the restore
  booked a step the world never did (#749's review). Closed so, it owes
  nothing (`Body.forgo_owed`) -- nor where a stop raised in the same hooks
  (a stop while paused, at once) is thrown in before they could close it."""
  from pluggybot.lifecycle import STOOD_UP
  from pluggybot.procedure.steps import _until_down_routine
  life = _humanoid(tmp_path)
  life.body.start_at(*world_config(HUMANOID_HOME)["start"])
  m = life.body.mission
  n = [0]

  def third_step(land, stop=False):
    n[0] = 0

    def hook():
      n[0] += 1
      if n[0] == 3:
        land()
        if stop:
          raise MissionAborted("stopping: SIGTERM")
    return hook
  death = lambda: setattr(life, "dead", {"cause": "flat"})  # noqa: E731
  standing = lambda: life.resets.append({"t": 0.0})  # noqa: E731
  life.body.step_hooks.append(third_step(death))
  assert life.body.run(_until_down_routine(life, m._drive_routine(0.1, 0.0, 0.0))) == (None, "died")
  assert n[0] == 3 and not m._owed, "the step it died in, closed unbooked, still owed"
  life.dead = None
  life.body.step_hooks[-1] = third_step(standing)
  assert life.body.run(life._until_stood_up_routine(m._drive_routine(0.1, 0.0, 0.0))) is STOOD_UP
  assert n[0] == 3 and not m._owed, "the step it stood up in, closed unbooked, still owed"
  for land, wrapped in ((death, lambda r: _until_down_routine(life, r)),
                        (standing, life._until_stood_up_routine)):
    life.dead = None
    life.body.step_hooks[-1] = third_step(land, stop=True)
    with pytest.raises(MissionAborted):
      life.body.run(wrapped(m._drive_routine(0.1, 0.0, 0.0)))
    assert n[0] == 3 and not m._owed, "a stop thrown in at that step left it owed"
  life.dead = None
  life.body.step_hooks[-1] = third_step(lambda: None, stop=True)
  with pytest.raises(MissionAborted):
    life.body.run(_until_down_routine(life, m._drive_routine(0.1, 0.0, 0.0)))
  assert m._owed, "...where nothing landed, the stop leaves the step owed, as it was"


def test_a_step_is_booked_after_its_hooks_through_one_door():
  """Every routine that books its steps says so before it yields
  (`Navigator._booked_routine`), or a save inside a step's hooks reads it
  as owing nothing and a restore leaves that step's scan untaken (#749): so
  `_after_step` is called by that one routine, and by `book_owed`, which
  books what a save said was owed, and by nothing else."""
  from pathlib import Path
  import pluggybot
  callers = []
  for path in sorted(Path(pluggybot.__file__).parent.rglob("*.py")):
    callers += _calls_of(path.read_text(), "_after_step")
  assert sorted(callers) == ["_booked_routine", "book_owed"]


def _calls_of(source: str, attr: str) -> list[str]:
  """Every call of `.<attr>(...)` in `source`, by the function it is in --
  a `def`, an `async def`, a lambda (`<lambda>`) or none (`<module>`)."""
  import ast
  found: list[str] = []

  class Visit(ast.NodeVisitor):
    def __init__(self):
      self.inside = ["<module>"]

    def _in(self, node, name):
      self.inside.append(name)
      self.generic_visit(node)
      self.inside.pop()

    def visit_FunctionDef(self, node):
      self._in(node, node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
      self._in(node, "<lambda>")

    def visit_Call(self, node):
      if isinstance(node.func, ast.Attribute) and node.func.attr == attr:
        found.append(self.inside[-1])
      self.generic_visit(node)
  Visit().visit(ast.parse(source))
  return found


def test_the_booking_fence_finds_a_call_wherever_it_is():
  """...the fence reads every call, its own function's name or none: a
  booking from a lambda, an `async def` or a module's top level is read,
  never walked past (#749's review)."""
  source = ("hook = lambda m: m._after_step()\n"
            "async def later(m):\n  m._after_step()\n"
            "def outer(m):\n  def inner():\n    m._after_step()\n  return inner\n"
            "m._after_step()\n")
  assert sorted(_calls_of(source, "_after_step")) == ["<lambda>", "<module>", "inner", "later"]


def test_a_restore_books_what_a_robot_owed_after_the_step_it_steps_again(tmp_path, monkeypatch):
  """`continuation.restore` books each robot's owed step (`Body.book_owed`)
  once the step the save was taken after is stepped again (`replay`): the
  world it reads is the one the routine read after the hooks. Never where
  the bodies are not put back: a changed world starts its robots afresh."""
  life = _stub(tmp_path)
  snap = _saved(life, tmp_path)
  order: list = []
  replay = continuation.replay
  monkeypatch.setattr(continuation, "replay",
                      lambda *a: order.append("replay") or replay(*a))
  for world, want in ((life.world_fingerprint, ["replay", "booked"]), ("another", [])):
    back = _stub(tmp_path)
    back.body.book_owed = lambda: order.append("booked") or True
    back.begin(world_config(HUMANOID_HOME)["start"])
    snap.meta["fingerprint"] = world
    order.clear()
    got = continuation.restore([back], snap)
    assert order == want
    assert got.get("booked", []) == ([back.root] if want else [])


def test_a_dead_robot_is_still_dead_after_a_restart_and_pays_no_second_heart(tmp_path):
  """A robot saved dead at 0 % that came back alive would die again on its
  first step -- a second heart for one death -- or stand up free at 100 %.
  It comes back dead, its stand-up clock going on."""
  life = _stub(tmp_path, mortal=True, restart_after_s=300.0)
  life.home_pose = tuple(world_config(HUMANOID_HOME)["start"])
  life.battery.energy_wh = 0.0
  _hold(life, 0.5)
  assert life.dead is not None and len(life.deaths) == 1
  left = life.reset_in_s
  snap = _saved(life, tmp_path)

  back = _stub(tmp_path, mortal=True, restart_after_s=300.0)
  _prelude(back, snap)
  assert back.dead == life.dead
  assert back.reset_in_s == left
  _hold(back, 1.0)
  assert back.deaths == []                        # no second death
  assert any("still down (flat)" in ln for ln in _history(back))


# ---- the jobs --------------------------------------------------------------


def test_a_restart_keeps_the_hand_job_its_robot_holds_and_says_so(tmp_path):
  """The robot that held the job is still that robot: a hand job (#559)
  comes back held by it -- the procedure is its to run, and to say `done`
  -- nothing is queued, and History says so and names the procedure the
  world stopped in the middle of. Until #345 the job came back `failed`
  ("interrupted by a restart")."""
  life = _stub(tmp_path, tasks=True)
  task = life.tasks.offer("open_drawer", "drawer", t=0.0)
  assert life.tasks.claim(task.id, robot=life.root, t=0.0) is not None
  life._errand_now = _lap()                       # its procedure running, and
  snap = _saved(life, tmp_path)                   # the world stops

  back = _stub(tmp_path, tasks=True, rebase=False)
  assert back.tasks[task.id].state == "claimed"   # not failed
  assert back.tasks[task.id].claimed_by == back.root
  _prelude(back, snap)
  assert back.errands == []
  said = _history(back)
  assert any(f"the job {task.id} (open_drawer) is still mine -- the procedure is "
             "mine to run, and to say done" in ln for ln in said), said
  assert any("the restart cut short procedure; it is not queued again" in ln
             for ln in said), said


def test_the_board_keeps_a_claim_and_gives_back_what_nobody_can_finish(tmp_path):
  """`TaskBoard.load`'s rule since #345: a procedure job claimed or active
  comes back as it was (its robot says `done`); a job nothing in the new
  process carries on -- a kind discharged neither by an errand nor by a
  procedure, here the act -- is given back to the offer if it was claimed
  and failed if it was under way. A claim held by a robot not in the new
  world is given back by `release_absent`."""
  path = tmp_path / "tasks.json"
  b = TaskBoard(path)
  drawer = b.offer("open_drawer", "drawer", t=0.0)
  door = b.offer("open_door", "door", t=0.0)
  claimed = b.offer("take_points", "robot", t=0.0)
  begun = b.offer("take_points", "robot", t=0.0)
  other = b.offer("open_chest", "chest", t=0.0)
  b.claim(drawer.id, robot="pluggybot", t=1.0)
  b.claim(door.id, robot="pluggybot", t=1.0)
  b.start(door.id, t=2.0)
  b.claim(claimed.id, robot="pluggybot", t=1.0)
  b.claim(begun.id, robot="pluggybot", t=1.0)
  b.start(begun.id, t=2.0)
  b.claim(other.id, robot="r2_pluggybot", t=1.0)

  back = TaskBoard(path)
  assert (back[drawer.id].state, back[drawer.id].claimed_by) == ("claimed", "pluggybot")
  assert back[door.id].state == "active"
  assert (back[claimed.id].state, back[claimed.id].claimed_by) == ("offered", "")
  assert back[begun.id].state == "failed"
  assert [t.id for t in back.interrupted] == [begun.id]
  assert [t.id for t in back.held_by("pluggybot")] == [drawer.id, door.id]
  gone = back.release_absent({"pluggybot"})
  assert [t.id for t in gone] == [other.id]
  assert back[other.id].state == "offered" and back[other.id].claimed_by == ""


def test_an_offer_keeps_this_worlds_price_across_a_restart(tmp_path):
  """Found by the parity check: `Task.from_json` priced a reloaded offer at
  its kind's generic figure instead of the world's measured one, so after
  every restart a pack could not take a job it had been offered, or took
  one it could not fund."""
  from pluggybot.economy.tasks import KINDS
  path = tmp_path / "tasks.json"
  b = task_board(str(path), world=HUMANOID_HOME)
  task = b.offer("open_drawer", "drawer", t=0.0)
  back = task_board(str(path), world=HUMANOID_HOME)
  assert back[task.id].estimate_wh == task.estimate_wh == 7.503
  assert KINDS["open_drawer"].estimate_wh > 7.503, "the premise: two prices"
  assert back[task.id].claimable(10.0, pack_wh=7.504)


def test_a_world_that_carries_on_keeps_its_deadlines_on_its_own_clock(tmp_path):
  """The clock goes on (issue #345), so an offer's deadline means what it
  said; a world built from its XML starts at 0 and gets what was left."""
  path = tmp_path / "tasks.json"
  b = TaskBoard(path)
  task = b.offer("open_drawer", "drawer", ttl=720.0, t=3125.0)
  assert TaskBoard(path, rebase=False)[task.id].deadline == 3845.0
  assert TaskBoard(path)[task.id].deadline == 720.0


# ---- History ---------------------------------------------------------------


def test_history_says_restarted_where_the_process_did_and_nothing_where_it_did_not(tmp_path):
  """"Woke up" / "finished the day" were written at every hourly restart,
  and the robots planned round a day that had not ended. A run that keeps
  its world says nothing at its end; the next says it restarted; a run
  with no saved world says it woke up, as it always did."""
  start = world_config(HUMANOID_HOME)["start"]
  life = _stub(tmp_path)
  life.continuing = True
  life.run(start, max_sim_time=0.0)
  lines = _history(life)
  assert any(f"woke up in {HUMANOID_HOME}" in ln for ln in lines)
  assert not any("finished the day" in ln or "day ended" in ln for ln in lines)
  snap = _saved(life, tmp_path)

  back = _stub(tmp_path)
  _prelude(back, snap)
  lines = _history(back)
  assert any("the world restarted; I carried on from" in ln for ln in lines)
  assert not any("woke up" in ln for ln in lines)

  plain = _stub(tmp_path / "plain")
  plain.run(start, max_sim_time=0.0)
  assert any("finished the day" in ln for ln in _history(plain))


def test_a_resumed_run_counts_its_budget_from_where_it_starts(tmp_path):
  """`max_sim_time` is a RUN's, now that the clock goes on: a world saved at
  t=4000 and given 600 s runs to 4600, where the old absolute reading would
  have ended it before its first pass -- for a robot the save never had as
  well, which starts from its start pose on the same clock."""
  life = _stub(tmp_path)
  life.data.time = 4000.0
  snap = _saved(life, tmp_path)
  snap.meta["robots"] = {}                         # nobody it knows
  back = _stub(tmp_path)
  _prelude(back, snap, max_sim_time=600.0)
  assert back.max_sim_time == 4600.0
  assert back.resumed is None                      # fresh, on the clock
  assert back.survival_since >= 4000.0


# ---- when a saved world is NOT put back ----------------------------------------


def test_a_changed_world_keeps_the_pack_and_the_clock_but_not_the_bodies(tmp_path):
  """A new build that moved a wall: a robot restored into it could be
  inside the wall, and its map is of a house that is gone. Pack, clock and
  jobs are the robot's whatever the house looks like; the bodies and the
  maps come back only into the world they were saved from."""
  start = world_config(HUMANOID_HOME)["start"]
  life = _humanoid(tmp_path)
  life.body.start_at(*start)
  _walk(life, 1.0, 0.3, 0.3)
  life.battery.energy_wh = 0.42
  snap = _saved(life, tmp_path)
  snap.meta["fingerprint"] = "another-world"

  back = _humanoid(tmp_path)
  day = _restored(back, snap)
  assert back.battery.energy_wh == 0.42
  assert back.data.time == life.data.time
  assert not back.resumed["inPlace"]
  assert not np.array_equal(back.data.qpos, life.data.qpos)
  back.body.look_around_routine = lambda: tick.result(None)
  _prelude(back, day=day)
  assert back.body.pose == pytest.approx(start)    # from the start pose
  assert life.body.pose != pytest.approx(start)
  assert any("could not put me back where I was (the world itself changed"
             in ln for ln in _history(back))


# ---- what a day says comes before its first step --------------------------------

#: The line a changed world's restart writes, and an ordinary one's.
NOT_PUT_BACK = "could not put me back where I was (the world itself changed"
CARRIED_ON = "the world restarted; I carried on from"


def _changed(snap: continuation.Snapshot, to: str = "another-world"):
  snap.meta["fingerprint"] = to
  return snap


def _in_look(life, hook, after_s: float = 1.0) -> None:
  """The look round the day starts with is a 5 s hold on the stub, and
  `hook` is called once, `after_s` into the day."""
  life.body.look_around_routine = lambda: life.body.hold_routine(5.0)
  t0, due = float(life.data.time), [hook]
  life.body.step_hooks.append(
    lambda: due and float(life.data.time) >= t0 + after_s and due.pop()())


def _stopped_in_its_first_look(life, day, path, after_s: float = 1.0) -> continuation.Snapshot:
  """The day driven into its first look and a stop asked there, as a
  deploy's SIGTERM is: the save its run's end leaves."""
  keeper = continuation.Keeper([life], path, every_s=1e9)
  t0 = float(life.data.time)
  _in_look(life, lambda: keeper.request_stop("SIGTERM"), after_s)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    life.body.run(day)
  assert float(life.data.time) < t0 + 2.0, "stopped inside the look"
  assert keeper.finish()
  return continuation.read(path)


def _count(lines: list[str], words: str) -> int:
  return sum(words in ln for ln in lines)


@pytest.mark.parametrize("after_s", [0.0, 1.0], ids=["its first step", "a second in"])
def test_a_robot_not_put_back_is_told_so_though_its_first_look_was_stopped(tmp_path, after_s):
  """A world that changed drops the robot's map and puts it at its start
  pose, and History said why only after the look round such a day begins
  with. Stopped inside that look, the world is saved as it stands and the
  next start finds nothing changed: it said "I carried on", and the robot
  never heard that its map was gone, nor which errand was cut short."""
  life = _stub(tmp_path)
  life._errand_now = SimpleNamespace(name="lap", task_id="")
  second = _stub(tmp_path)
  day = _restored(second, _changed(_saved(life, tmp_path)))
  snap = _stopped_in_its_first_look(second, day, tmp_path / "second.npz", after_s)
  third = _stub(tmp_path)
  _prelude(third, snap)
  assert _count(_history(second), NOT_PUT_BACK) == 1, _history(second)
  assert _count(_history(second), "the restart cut short lap") == 1, _history(second)
  assert _count(_history(third), CARRIED_ON) == 1, _history(third)
  assert _count(_history(third), "cut short") == 0, _history(third)
  # ...and the stopped look had set no explore's end: a whole budget from here
  assert snap.robot(third.root)[0]["exploreDeadline"] is None
  assert third.explore_deadline == pytest.approx(snap.t + 90.0)


def test_a_world_changed_again_says_so_again(tmp_path):
  """...and a second change under the stopped look's save is one more line,
  each start's its own."""
  second = _stub(tmp_path)
  day = _restored(second, _changed(_saved(_stub(tmp_path), tmp_path)))
  snap = _stopped_in_its_first_look(second, day, tmp_path / "second.npz")
  third = _stub(tmp_path)
  _prelude(third, _changed(snap, "a-third-world"))
  assert [_count(_history(life), NOT_PUT_BACK) for life in (second, third)] == [1, 1]


def test_a_stop_while_paused_in_the_first_look_has_told_the_robot(tmp_path):
  """...and one asked in a pause that began in the look (#594)."""
  life = _stub(tmp_path)
  day = _restored(life, _changed(_saved(_stub(tmp_path), tmp_path)))
  path = tmp_path / "second.npz"
  keeper = continuation.Keeper([life], path, every_s=1e9)
  _in_look(life, lambda: None)
  _stopped_while_paused(life, keeper, tmp_path)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    life.body.run(day)
  assert keeper.finish()
  assert _count(_history(life), NOT_PUT_BACK) == 1, _history(life)


def test_a_crash_in_the_first_look_leaves_the_next_start_to_say_it_again(tmp_path):
  """...and a crash there saves nothing: the save before it stands, and both
  starts say what is true of each."""
  _changed(_saved(_stub(tmp_path), tmp_path))
  told = []
  for crash in (True, False):
    life = _stub(tmp_path)
    day = _restored(life, _changed(continuation.read(tmp_path / "world.npz")))

    def boom():
      raise RuntimeError("a crash")

    if crash:
      _in_look(life, boom)
      with pytest.raises(RuntimeError, match="a crash"):
        life.body.run(day)
    else:
      _prelude(life, day=day)
    told.append(_count(_history(life), NOT_PUT_BACK))
  assert told == [1, 1]


def test_a_death_and_a_stand_up_in_the_first_look_come_after_the_restarts_line(tmp_path):
  """...and what happens in the look is told after it, in the order it
  happened."""
  life = _stub(tmp_path, mortal=True, restart_after_s=1.0)
  day = _restored(life, _changed(_saved(_stub(tmp_path), tmp_path)))
  _in_look(life, lambda: setattr(life.battery, "energy_wh", 0.0))
  _prelude(life, day=day)
  assert len(life.deaths) == 1 and len(life.resets) == 1, "both inside the look"
  lines = _history(life)
  [told] = [i for i, ln in enumerate(lines) if NOT_PUT_BACK in ln]
  [died] = [i for i, ln in enumerate(lines) if "the pack reached zero" in ln]
  assert told < died, lines


def test_a_robot_restored_dead_is_told_the_stand_up_it_waits_for_from_then(tmp_path):
  """...and the seconds the line gives a dead robot count from its stamp."""
  dead = _stub(tmp_path, mortal=True, restart_after_s=300.0)
  dead.home_pose = tuple(world_config(HUMANOID_HOME)["start"])
  dead.battery.energy_wh = 0.0
  _hold(dead, 0.5)
  life = _stub(tmp_path, mortal=True, restart_after_s=300.0)
  day = _restored(life, _changed(_saved(dead, tmp_path)))
  _in_look(life, lambda: None)
  _prelude(life, day=day)
  assert _count(_history(life), f"{dead.reset_in_s:.0f} s from standing up") == 1, _history(life)


@pytest.mark.parametrize("over", [True, False], ids=["a start-over", "a fresh start"])
def test_a_days_first_line_is_said_though_its_first_look_was_stopped(tmp_path, over):
  """...and so are "woke up" and a start-over's line (#594): the start after
  the stopped look carries on, and never said the world had started over."""
  life = _stub(tmp_path)
  if over:
    life.restart_note = "the saved world is 'room_hub', not 'home_humanoid'"
    life.data.time = START_OVER_T
  day = _restored(life)
  if over:
    continuation.start_over([life], START_OVER_T)
  _stopped_in_its_first_look(life, day, tmp_path / "second.npz")
  assert _count(_history(life), "woke up in") == 1, _history(life)
  assert _count(_history(life), "it started over, and its clock carried on") == over


def test_a_start_over_is_not_unminded_in_its_first_look(tmp_path):
  """⚠ A start-over's clock is the refused save's, and the robot's own were
  0 until the look was over: past `UNMINDED_AFTER_S` the first death check,
  inside the look, killed every robot with a list of rules "unminded", a
  heart each, before its day began."""
  from pluggybot.lifecycle import UNMINDED_AFTER_S, board_book
  from pluggybot.mind.overseer import Menu, Overseer
  from test_overseer import FakeClient
  menu = Menu.for_world(HUMANOID_HOME, board_book(HUMANOID_HOME))
  life = _stub(tmp_path, mortal=True, overseer=Overseer(
    menu, client=FakeClient(), origin="unseeded"))
  assert life.event_map is not None and START_OVER_T > UNMINDED_AFTER_S
  life.data.time = START_OVER_T
  day = _restored(life)
  continuation.start_over([life], START_OVER_T)
  _in_look(life, lambda: None)
  _prelude(life, day=day)
  assert life.deaths == []
  assert life.survival_since == START_OVER_T


def test_a_pair_stopped_in_its_first_look_has_told_both_robots(tmp_path):
  """...and the served pair's: every robot's day runs to its first command
  before the world steps, so no stop finds one told and the other not."""
  from pluggybot.body import StubBody
  from pluggybot.pair import run_pair
  from pluggybot.robot import SECOND

  def pair():
    model, data = StubBody.world()
    return [stub_life(body=StubBody(model, data), robot_name="Luca"),
            stub_life(body=StubBody(model, data, handle=SECOND), robot_name="Rowan")]

  old = pair()
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture(old, old[0].world_fingerprint), path)
  lives = pair()
  keeper = continuation.Keeper(lives, path, every_s=1e9)
  for life in lives:
    _in_look(life, lambda: None)
  keeper.request_stop("SIGTERM")                   # honoured at the first step
  run_pair(lives, resume=_changed(continuation.read(path)))
  assert keeper.finish()
  assert [_count(_history(life), NOT_PUT_BACK) for life in lives] == [1, 1]


#: The quadrupeds' served pack, Wh (their 12S1P Molicel P45B, `quadruped-final`):
#: what a save of their house carried, and what one made before packs were
#: saved with their size is carried on from (`continuation.QUAD_PACK_WH`).
QUAD_PACK_WH = 12 * 3.6 * 4.5


def _quads(tmp_path, **kw) -> HubLifecycle:
  """A robot of the quadrupeds' house as the stub flies it, on their
  served pack: its save is relabelled theirs (`_theirs`), the world their
  served world was -- the change of body (#559)."""
  return _stub(tmp_path, battery_wh=QUAD_PACK_WH, mortal=True, restart_after_s=300.0, **kw)


def _theirs(life, tmp_path) -> continuation.Snapshot:
  """`life`'s save, as the quadrupeds' served world wrote it (`home_quad`)."""
  snap = _saved(life, tmp_path)
  snap.meta["world"] = "home_quad"
  continuation.write(snap, tmp_path / "world.npz")
  return snap


def _humanoids(tmp_path, **kw) -> HubLifecycle:
  return _stub(tmp_path, battery_wh=world_config(HUMANOID_HOME)["hosting_battery_wh"],
               mortal=True, restart_after_s=300.0, **kw)


def test_the_quadrupeds_house_carries_on_in_the_humanoids_at_the_same_share(tmp_path):
  """THE CHANGE OF BODY (#559): Luca and Rowan keep who they are in new
  bodies, so a save of the quadrupeds' house carries on in the humanoids' as
  a changed world does -- the clock and the pack, never the bodies or the
  maps -- the pack at the SHARE it was saved at (40 % of the quadruped's 194
  Wh is 40 % of the humanoid's 778, never 78 Wh of it), and History says
  why."""
  quad, humanoid = _quads(tmp_path), _humanoids(tmp_path)
  quad.battery.energy_wh = 0.4 * quad.battery.capacity_wh
  _hold(quad, 0.5)
  _theirs(quad, tmp_path)
  loaded = continuation.load(tmp_path / "world.npz", HUMANOID_HOME)
  assert loaded.snapshot is not None, loaded.why
  _prelude(humanoid, loaded.snapshot)
  assert humanoid.data.time >= quad.data.time
  assert humanoid.battery.capacity_wh > 3 * quad.battery.capacity_wh
  assert humanoid.battery.fraction == pytest.approx(0.4)
  assert not humanoid.resumed["inPlace"]
  assert any(f"could not put me back where I was ({continuation.BODY_CHANGED})" in ln
             for ln in _history(humanoid))


def test_a_save_from_before_packs_kept_their_size_carries_on_at_the_served_packs_share(tmp_path):
  """The deployed quadrupeds' saves carry no `capacityWh`: carried across
  the change of body, one is on the quadruped's served pack -- the one world
  ever served -- and a robot at 60 Wh of its 194 wakes at 31 %."""
  quad, humanoid = _quads(tmp_path), _humanoids(tmp_path)
  quad.battery.energy_wh = 60.0
  snap = _theirs(quad, tmp_path)
  del snap.meta["robots"][quad.root]["capacityWh"]
  _prelude(humanoid, snap)
  assert humanoid.battery.fraction == pytest.approx(60.0 / QUAD_PACK_WH)
  assert continuation.QUAD_PACK_WH == QUAD_PACK_WH


def test_a_robot_dead_in_its_old_body_is_dead_in_its_new_one(tmp_path):
  """Its deaths are the robot's, whatever body it wakes in: dead flat at the
  switch, it is still down, its stand-up clock going on."""
  quad, humanoid = _quads(tmp_path), _humanoids(tmp_path)
  quad.home_pose = tuple(world_config(HUMANOID_HOME)["start"])
  quad.battery.energy_wh = 0.0
  _hold(quad, 0.5)
  assert quad.dead is not None
  _prelude(humanoid, _theirs(quad, tmp_path))
  assert humanoid.dead == quad.dead and humanoid.reset_in_s == quad.reset_in_s


def test_a_held_job_this_world_cannot_do_is_given_back_after_a_restart(tmp_path):
  """The restart keeps the jobs, and a job the robot held that nothing in
  this world can do -- here a hand job whose prop this house does not have
  -- is back on offer, said in History, and nothing is queued (#559: the
  quadrupeds' jobs in the humanoids' house were the first)."""
  life = _stub(tmp_path, tasks=True)
  task = life.tasks.offer("open_drawer", "lab_drawer", t=0.0)
  assert life.tasks.claim(task.id, robot=life.root, t=0.0) is not None
  snap = _saved(life, tmp_path)

  back = _stub(tmp_path, tasks=True, rebase=False)
  _prelude(back, snap)
  assert back.errands == []
  assert back.tasks[task.id].state == "offered"
  assert any(f"the job {task.id} (open_drawer) is back on offer: nothing in this "
             "world can do it" in ln for ln in _history(back)), _history(back)


def test_the_same_body_on_another_pack_keeps_its_watt_hours(tmp_path):
  """The share is the change of BODY's alone (#559 review): the same body
  restarted on another pack -- an operator's `PLUGGY_BATTERY_WH` -- keeps
  the watt-hours it had, as it always has, up to what the pack holds."""
  small = _stub(tmp_path, battery_wh=100.0)
  small.battery.energy_wh = 60.0
  snap = _saved(small, tmp_path)
  big = _stub(tmp_path, battery_wh=200.0)
  _prelude(big, snap)
  assert big.battery.energy_wh == pytest.approx(60.0)


def test_another_houses_save_is_never_carried_on(tmp_path):
  """Only another body in the SAME house (`lifecycle.HOUSES`)."""
  snap = _theirs(_quads(tmp_path), tmp_path)
  snap.meta["world"] = "room_hub"
  continuation.write(snap, tmp_path / "world.npz")
  loaded = continuation.load(tmp_path / "world.npz", HUMANOID_HOME)
  assert loaded.snapshot is None and "room_hub" in loaded.why


@pytest.mark.parametrize("old", [None, 1, 2])
def test_maps_of_another_epoch_are_dropped_as_a_changed_worlds_are(tmp_path, old):
  """#425: hours of heading walked while the quadrupeds lay, and every map
  kept since was laid askew -- and a place found in one is wrong too. The
  world is the same, so the fingerprint cannot say it: a save of an older
  `MAP_EPOCH` (one written before there was one included) keeps the pack
  and the clock and puts back no body, belief or map, and says why. #476:
  the deployed volume's saves are of epoch 1, and their maps were found
  askew again, so a save of epoch 1 is dropped too -- and then of epoch 2,
  laid askew again before a fixture could drop a map that was."""
  life = _humanoid(tmp_path)
  life.body.start_at(*world_config(HUMANOID_HOME)["start"])
  _walk(life, 1.0, 0.3, 0.0)
  life.battery.energy_wh = 0.42
  snap = _saved(life, tmp_path)
  assert snap.meta["mapEpoch"] == continuation.MAP_EPOCH
  if old is None:
    del snap.meta["mapEpoch"]
  else:
    snap.meta["mapEpoch"] = old

  back = _humanoid(tmp_path)
  _restored(back, snap)
  assert back.battery.energy_wh == 0.42 and back.data.time == life.data.time
  assert not back.resumed["inPlace"]
  assert back.resumed["why"] == continuation.MAPS_DROPPED
  assert not np.array_equal(back.data.qpos, life.data.qpos)


def test_a_saved_world_that_keeps_crashing_is_left_after_three_tries(tmp_path):
  """A state that kills the process would otherwise be put back into the
  same death for ever. `load` counts itself before it is trusted and a
  save puts the count back to 0; three loads with no save in between and
  the next start is a fresh one, said why."""
  life = _stub(tmp_path)
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture([life], life.world_fingerprint), path)
  for _ in range(continuation.MAX_RESUMES):
    assert continuation.load(path, HUMANOID_HOME).snapshot is not None
  refused = continuation.load(path, HUMANOID_HOME)
  assert refused.snapshot is None and "never got past it" in refused.why
  continuation.write(continuation.capture([life], life.world_fingerprint), path)
  assert continuation.load(path, HUMANOID_HOME).snapshot is not None
  assert continuation.load(path, "another_world").snapshot is None


# ---- a start-over keeps the clock (#594) ----------------------------------------


#: The clock the world was saved at on 10-27, put back three times, never
#: got past it, and begun again at 0 (#594).
START_OVER_T = 2_375_322.0


def _refused_save(tmp_path, why: str, t: float = START_OVER_T):
  """A save `load` reads and refuses, at clock `t`, its robot's pack at 42 %:
  put back `MAX_RESUMES` times (`crashing`), or another house's."""
  life = _stub(tmp_path / "saved")
  life.data.time = t
  life.battery.energy_wh = 0.42 * life.battery.capacity_wh
  snap = continuation.capture([life], life.world_fingerprint)
  if why == "crashing":
    snap.meta["resumes"] = continuation.MAX_RESUMES
  else:
    snap.meta["world"] = "room_hub"
  path = tmp_path / "world.npz"
  continuation.write(snap, path)
  return path


def _no_pass():
  """A day given no budget past its clock runs no pass of its loop: a run
  begun off the clock its budget counts from runs on for the 2.4 million
  seconds between them, and fails here instead."""
  raise AssertionError("the day loop ran: its clock and its budget disagree")


@pytest.mark.parametrize("why", ["crashing", "another house"])
def test_a_save_refused_but_read_starts_the_world_over_at_its_clock(tmp_path, why):
  """#594, Ben's decision (2026-11-08): a START-OVER keeps the clock -- the
  world begun again from its XML at the refused save's own `t`, and nothing
  else of it (no snapshot). Begun at 0, every store the volume keeps stood
  in the clock's future: the desks' closes, the last line said. ⚠ COUNTED
  AS A RESTORE IS: each start-over counts itself into the file, and after
  `MAX_START_OVERS` that died before their first save the next is begun at
  0, said why, or a crash that is the clock's would start the world over
  into it for ever. At one, a single kill as a start-over booted lost the
  clock (#667's review). A save replaces the file, and a later refusal keeps
  its clock again."""
  assert continuation.MAX_START_OVERS == continuation.MAX_RESUMES
  path = _refused_save(tmp_path, why)
  for n in range(1, continuation.MAX_START_OVERS + 1):    # each died unsaved
    over = continuation.load(path, HUMANOID_HOME)
    assert over.snapshot is None and over.why
    assert over.start_over_t == over.t == START_OVER_T and over.start_overs == n
  again = continuation.load(path, HUMANOID_HOME)
  assert again.snapshot is None and again.t is None and again.start_overs is None
  assert again.why.startswith(over.why)
  assert (f"was started over at its clock {continuation.MAX_START_OVERS} times "
          "without once being saved") in again.why
  path = _refused_save(tmp_path, why, t=START_OVER_T + 600.0)      # saved since
  assert continuation.load(path, HUMANOID_HOME).t == START_OVER_T + 600.0


def test_another_worlds_start_overs_never_stop_this_ones(tmp_path):
  """The count is the world's that started over (#667's review): a process
  of another world on the same volume -- misconfigured, its start-overs
  dying -- leaves its count in the file, and this world's start-over still
  keeps the clock."""
  path = _refused_save(tmp_path, "crashing")
  for _ in range(continuation.MAX_START_OVERS):
    assert continuation.load(path, "room_hub").start_over_t == START_OVER_T
  assert continuation.load(path, "room_hub").t is None
  assert continuation.load(path, HUMANOID_HOME).start_over_t == START_OVER_T


def test_a_body_built_on_a_start_overs_clock_is_not_resting_at_once():
  """A fresh body at a kept clock (#594, #667's review): its rest clock
  starts at the clock it is built on. From 0, `t - 0 >= REST_S` read it
  resting from its first step, a robot the other could ask aside and walk
  round as still before it had stood a second."""
  from pluggybot.body import body_for
  from pluggybot.humanoid.way import REST_S
  from test_humanoid_body import _floor
  model, data = _floor()
  data.time = START_OVER_T
  body = body_for(model, data)
  try:
    assert not body.mission.resting
    data.time = START_OVER_T + REST_S
    assert body.mission.resting, "...and rests once it has stood its while"
  finally:
    body.close()


def test_a_refused_save_whose_clock_cannot_be_read_starts_over_at_0(tmp_path):
  """...and one with no clock to carry begins at 0, said why: its clock is
  the one thing a start-over takes from it, and `load` never raises."""
  path = _refused_save(tmp_path, "crashing")
  snap = continuation.read(path)
  del snap.meta["physics"]["t"]
  continuation.write(snap, path)
  got = continuation.load(path, HUMANOID_HOME)
  assert got.snapshot is None and got.t is None
  assert "its clock could not be read" in got.why


@pytest.mark.parametrize("kept", [True, False], ids=["refused", "unreadable"])
def test_a_start_over_begins_on_the_refused_saves_clock_and_takes_nothing_else(tmp_path, kept):
  """A start-over's run (#594): on the refused save's clock -- what `begin`
  says, the run's budget, the survival clock, every History line -- with a
  fresh robot, its pack full where the save's was at 42 %, and the
  producer's first offer as long after the start as after 0 (from 0 it was
  due at the first tick). History says the world started over and the
  clock carried on. A save that could not be read starts at 0, as before,
  and says that."""
  from pluggybot.economy.cadence import default_cadence
  from pluggybot.lifecycle import task_producer
  path = _refused_save(tmp_path, "crashing")
  if not kept:
    path.write_bytes(b"")
  opened = continuation.load(path, HUMANOID_HOME)
  back = _stub(tmp_path, tasks=True)
  back.producer = task_producer(back.tasks, HUMANOID_HOME, procedures=True)
  back.restart_note = opened.why
  back.at_loop_top.append(_no_pass)
  heard = []
  back.say_hooks.append(lambda t, line: heard.append((t, line)))
  back.run(world_config(HUMANOID_HOME)["start"], max_sim_time=0.0,
           resume=opened.snapshot, start_over_t=opened.start_over_t)

  t0 = START_OVER_T if kept else 0.0
  assert back.resumed is None and back.battery.fraction == 1.0
  assert back.max_sim_time == t0 and t0 <= back.survival_since < t0 + 60.0
  [said] = [t for t, line in heard if line == "mission start"]
  assert t0 <= said < t0 + 60.0
  assert back.producer.next_at == t0 + default_cadence(HUMANOID_HOME).first_at_s
  lines = _history(back)
  assert all(t0 <= float(ln[3:ln.index("s]")]) < t0 + 60.0 for ln in lines), lines
  clock = "carried on" if kept else "went back to 0"
  assert any(f"; it started over, and its clock {clock}" in ln for ln in lines), lines


def test_run_demo_builds_a_start_over_on_its_clock(tmp_path):
  """`run_demo`'s wiring (the spikes' and demos' world, #594): a refused
  save's clock is the world's from its build, and an empty board is seeded
  on it -- built at 0, its offers' set-outs were said at 0 (#667's review).
  Stopped where the hooks are attached and the day not yet begun."""
  from pluggybot.lifecycle import run_demo
  path = _refused_save(tmp_path, "crashing")
  seen: dict = {}

  def ready(life):
    seen["t"] = float(life.data.time)
    seen["offered"] = [t.created_t for t in life.tasks.offered()]
    life.body.close()
    raise _Stop

  with pytest.raises(_Stop):
    run_demo(view=False, realtime=False, world=HUMANOID_HOME, overseer=True, tasks=True,
             tasks_state=str(tmp_path / "tasks.json"), thoughts_root=str(tmp_path / "t"),
             ledger_state=str(tmp_path / "l.json"), board_state=str(tmp_path / "b.json"),
             spend_state=str(tmp_path / "s.json"), world_state=str(path), on_ready=ready)
  assert seen["t"] == START_OVER_T
  assert seen["offered"] and set(seen["offered"]) == {START_OVER_T}


def test_a_pair_starts_over_on_the_refused_saves_clock(tmp_path):
  """...and the served pair's (`run_pair`), on the stub: both robots begin
  on the clock, each run's budget counted from it, and say so."""
  from pluggybot.body import StubBody
  from pluggybot.pair import run_pair
  from pluggybot.robot import SECOND
  model, data = StubBody.world()
  lives = [stub_life(body=StubBody(model, data), robot_name="Luca"),
           stub_life(body=StubBody(model, data, handle=SECOND), robot_name="Rowan")]
  for life in lives:
    life.restart_note = "the saved world is 'room_hub', not 'home_humanoid'"
    life.at_loop_top.append(_no_pass)
  run_pair(lives, max_sim_time=0.0, explore_budget=0.0, start_over_t=START_OVER_T)
  for life in lives:
    assert life.resumed is None and life.max_sim_time == START_OVER_T
    assert START_OVER_T <= life.survival_since < START_OVER_T + 60.0
    assert any("; it started over, and its clock carried on" in ln
               for ln in _history(life)), _history(life)


# ---- the keeper -------------------------------------------------------------


def test_the_keeper_saves_on_the_seam_and_a_signal_stops_at_a_step(tmp_path):
  """Saved every `every_s` of sim time on the first robot's hooks; and a
  stop only ASKS -- a SIGTERM lands between any two bytecodes, a ledger
  write or a death half done, so a step boundary raises instead, once it
  has read what is part-way (#804). A robot mid stand-up is half stood up,
  and neither happens then."""
  life = _stub(tmp_path)
  path = tmp_path / "world.npz"
  keeper = continuation.Keeper([life], path, every_s=0.1)
  assert life.continuing
  _hold(life, 0.25)
  assert keeper.saves == 2 and path.exists()
  meta = json.loads(str(np.load(path)["meta"]))
  assert meta["resumes"] == 0 and meta["world"] == HUMANOID_HOME

  life._standing_up = True
  keeper.request_stop("SIGTERM")
  _hold(life, 0.01)                                # deferred, not raised
  life._standing_up = False
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)


def test_a_save_waits_out_a_get_up_part_way(tmp_path):
  """A save mid get-up holds half a policy no file keeps (`Keeper.busy`):
  the humanoid is `getting_up` while its get-up policy has the legs
  (`HumanoidBody.posture`), the word a save waits on, and saves again once
  it stands."""
  from pluggybot.humanoid.body import HumanoidBody

  def posture(legs: str) -> str:
    return HumanoidBody.posture.fget(SimpleNamespace(mission=SimpleNamespace(legs=legs)))
  assert posture("getup") in continuation.MOVING_POSTURES
  assert posture("stand") not in continuation.MOVING_POSTURES
  assert posture("walk") not in continuation.MOVING_POSTURES
  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], tmp_path / "world.npz", every_s=0.1)
  life.body.posture = posture("getup")
  assert keeper.busy()
  _hold(life, 0.25)
  assert keeper.saves == 0, "saved mid get-up"
  life.body.posture = posture("stand")
  assert not keeper.busy()
  _hold(life, 0.25)
  assert keeper.saves >= 1


def test_a_hook_hung_on_the_seam_after_the_keeper_has_read_the_step_it_saves(tmp_path):
  """A hand job's watch is hung on the seam at the job's claim
  (`HubLifecycle._watch_job`), long after the keeper's hook: hooked after
  it, a save was taken before that step's reading -- the most the drawer
  was out, the fastest, the worst tilt -- and the restored watch read on
  from the next (#749's shape, outside `_after_step`). The keeper's hook
  runs after every step hook, whenever one is hung (`Body.last_hooks`)."""
  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], tmp_path / "world.npz", every_s=1e9)
  read: list[float] = []
  life.body.step_hooks.append(lambda: read.append(float(life.data.time)))
  saved: list = []
  save = keeper.save
  keeper.save = lambda: saved.append(list(read)) or save()
  keeper._next = 0.0
  _hold(life, life.model.opt.timestep)
  assert saved == [[float(life.data.time)]], "saved before the step's last hook read it"


def test_no_save_is_taken_on_a_step_a_death_or_a_stand_up_landed_in(tmp_path):
  """A death or a stand-up lands in a step's hooks, and a routine it lands
  in may be closed at that step, unbooked, once they are done: a
  procedure's verb on a death (`steps._until_down_routine`), a long routine
  on a stand-up (`_until_stood_up_routine`). Saved there, the step was kept
  owed, and the restore booked one the world never did (#749's review). The
  keeper saves a step later, and a stop is raised later too, never on that
  step, the routine's word given."""
  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], tmp_path / "world.npz", every_s=1e9)
  dt = life.model.opt.timestep
  _hold(life, dt)
  landing: list = []
  life.body.step_hooks.append(lambda: landing and landing.pop()())
  for land in (lambda: setattr(life, "dead", {"t": float(life.data.time), "cause": "flat"}),
               lambda: (setattr(life, "dead", None), life.resets.append({"t": 0.0}))):
    saves = keeper.saves
    keeper._next = 0.0
    landing.append(land)
    _hold(life, dt)
    assert keeper.saves == saves, "saved on the step a death or a stand-up landed in"
    _hold(life, dt)
    assert keeper.saves == saves + 1
  landing.append(lambda: setattr(life, "dead", {"t": float(life.data.time), "cause": "flat"}))
  keeper.request_stop("SIGTERM")
  _hold(life, dt)                                  # the step it landed in
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)


def _carried_on(life, tmp_path, resumes: int = 0):
  """A save on the volume, carried on from as a start does (`load`, which
  counts it): the file and the snapshot `load` handed back."""
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture([life], life.world_fingerprint,
                                          resumes=resumes), path)
  return path, continuation.load(path, HUMANOID_HOME).snapshot


def _resumes(path) -> int:
  with np.load(path) as npz:
    return json.loads(str(npz["meta"]))["resumes"]


def _stopped_while_paused(life, keeper, tmp_path) -> list[float]:
  """The operator's switch at `paused` (`HubLifecycle._mode_step`), and a
  stop asked in the pause's first slice, as `serve.keep_world`'s handler
  asks it. Bounded: unfixed, the pause held until the switch turned, here
  four slices on. The slices the pause lasted."""
  from pluggybot.mind.mode import ModeSwitch
  switch = tmp_path / "mode.json"
  switch.write_text(json.dumps({"mode": "paused"}))
  life.mode = ModeSwitch(switch)
  slices: list[float] = []

  def beat(held_s):
    slices.append(held_s)
    if len(slices) == 1:
      keeper.request_stop("SIGTERM")
    elif len(slices) == 4:
      switch.write_text(json.dumps({"mode": "llm"}))

  life.pause_hooks.append(beat)
  return slices


def test_a_stop_asked_while_paused_ends_the_pause_and_saves(tmp_path):
  """⚠ A paused world steps nothing, so the keeper's hook -- what saves
  and what honours a stop -- never ran: a deploy's SIGTERM was never
  honoured and the process was killed unsaved, its restore counted as one
  that died. On 2026-11-01 three restarts while paused, and the fourth
  start began the world again at t=0 (issue #594). A stop asked in a pause
  ends it within a slice, the world stops at the end of that step, and the
  save it ends with puts the count back to 0."""
  life = _stub(tmp_path)
  path, snap = _carried_on(life, tmp_path)
  assert _resumes(path) == 1
  keeper = continuation.Keeper([life], path, every_s=1e9, carried_on=snap)
  slices = _stopped_while_paused(life, keeper, tmp_path)
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert len(slices) == 1, "the pause outlived the stop"
  assert float(life.data.time) == pytest.approx(t0 + life.model.opt.timestep), \
    "stopped at the step it paused in"
  assert keeper.finish() and _resumes(path) == 0
  assert "STOPPING while paused: SIGTERM" in life.status
  assert "woke up" not in life.thoughts.texts[HISTORY], "nothing resumed"


def test_a_stop_while_paused_and_mid_move_saves_nothing_and_gives_its_count_back(tmp_path):
  """...where a body is mid-move (`Keeper.busy`), no file holds it, and a
  paused world is not stepped on to wait it out: it stops at once, unsaved
  (the last save stands), and the restore its process counted goes back
  where it was, for a clean stop is no crash (issue #594)."""
  life = _stub(tmp_path)
  path, snap = _carried_on(life, tmp_path, resumes=1)
  assert _resumes(path) == 2
  keeper = continuation.Keeper([life], path, every_s=1e9, carried_on=snap)
  _stopped_while_paused(life, keeper, tmp_path)
  life.body.posture = "getting_up"
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert float(life.data.time) == pytest.approx(t0 + life.model.opt.timestep)
  life.body.posture = "standing"        # ...whatever the way out then says
  assert not keeper.finish() and keeper.saves == 0
  assert _resumes(path) == 1, "a clean stop counted as a crash"


def test_a_start_over_stopped_while_paused_and_mid_move_gives_its_count_back(tmp_path):
  """...and so does a start-over's (#594; #667's review): stopped cleanly,
  paused with a body mid-move before its first save, it saves nothing and
  its count goes back, so the next start keeps the clock again. Held, the
  count reached `MAX_START_OVERS` and that start began at 0."""
  path = _refused_save(tmp_path, "crashing")
  for _ in range(continuation.MAX_START_OVERS):
    over = continuation.load(path, HUMANOID_HOME)       # the last one, this
  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], path, every_s=1e9, start_overs=over.start_overs)
  _stopped_while_paused(life, keeper, tmp_path)
  life.body.posture = "getting_up"
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  life.body.posture = "standing"
  assert not keeper.finish() and keeper.saves == 0
  assert continuation.load(path, HUMANOID_HOME).start_over_t == START_OVER_T, \
    "a clean stop counted as a crash"


def test_a_runs_end_saves_whatever_a_body_is_doing_a_robot_lying_dead_too(tmp_path):
  """⚠ ...and only that stop goes unsaved, a LIVING body mid-move (#594's
  review). A robot lying in a death is mid get-up until it is stood up --
  its legs the get-up policy's for the 300 s before its stand-up -- and an
  end skipped for `busy` brought it back, the next run, from before its
  fall: alive, its heart already spent. A run's end saves as it always
  did, whatever a body is doing, and a paused stop counts the living
  alone."""
  life = _stub(tmp_path)
  path, snap = _carried_on(life, tmp_path)
  keeper = continuation.Keeper([life], path, every_s=1e9, carried_on=snap)
  life._die("stuck", "fell and could not get up")
  life.body.posture = "getting_up"
  assert keeper.busy() and keeper.finish() and _resumes(path) == 0
  _stopped_while_paused(life, keeper, tmp_path)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert keeper.finish() and keeper.saves == 2


def test_no_pause_begins_once_a_stop_is_asked(tmp_path):
  """...and no pause BEGINS once a stop is asked (#594's review). The
  switch is still read, so the keeper stops a paused world at the step it
  sees it; but nothing blocks, and nothing says it paused -- entered after
  a stop, a pause said so in both robots' History on every step for as
  long as the keeper had not raised."""
  from pluggybot.mind.mode import ModeSwitch
  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], tmp_path / "world.npz", every_s=1e9)
  keeper.request_stop("SIGTERM")
  switch = tmp_path / "mode.json"
  switch.write_text(json.dumps({"mode": "paused"}))
  life.mode = ModeSwitch(switch)
  life._mode_step()
  assert life.mode.paused and "paused by the operator" not in life.thoughts.texts[HISTORY]
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert keeper.finish()


# ---- a stop's wait for a body mid-move (#804) ---------------------------------


class _Plug(Activity):
  """A station's plug, in `holder`'s hand while `held` (`Station.part_way`):
  part-way where that robot is living -- and read with no robots named, in
  any hand."""

  name = "station"

  def __init__(self, name: str | None = None, holder: str = "pluggybot") -> None:
    super().__init__(name)
    self.held = True
    self.holder = holder

  def sense(self, model, data) -> None:
    pass

  def part_way(self, data, living=None) -> str:
    return ("its plug in a hand"
            if self.held and (living is None or self.holder in living) else "")


#: How each kind of `Keeper.busy` a living body is in is set on the stub,
#: by the words a stop that stopped waiting says of it
_MID_MOVE = {
  "a hand out": lambda life: setattr(life.body, "working", True),
  "getting up": lambda life: setattr(life.body, "posture", "getting_up"),
  "making way": lambda life: setattr(life.body, "making_way", "r2_pluggybot"),
  "standing up": lambda life: setattr(life, "_standing_up", True),
}


def _waiting(tmp_path, kind: str | None = "a hand out", resumes: int = 0,
             dead: bool = False):
  """A stub carried on from a save, a body mid-move (`_MID_MOVE`, or none),
  or lying dead, its keeper's wall clock the test's own (`now[0]`), and a
  stop asked at 0 as `serve.keep_world`'s handler asks it: (life, keeper,
  path, now)."""
  life = _stub(tmp_path)
  path, snap = _carried_on(life, tmp_path, resumes=resumes)
  keeper = continuation.Keeper([life], path, every_s=1e9, carried_on=snap)
  now = [0.0]
  keeper.clock = lambda: now[0]
  if kind:
    _MID_MOVE[kind](life)
  if dead:
    life._die("stuck", "fell and could not get up")
    life.body.posture = "getting_up"
  _hold(life, life.model.opt.timestep)             # ...a death landed a step ago
  keeper.request_stop("SIGTERM")
  return life, keeper, path, now


def _keeper_with(tmp_path, monkeypatch, *others):
  """A stub's keeper with a save due every 0.2 s, a hand left out holding it
  off for 0.3; `others` stand in for more robots. Free for 0.65 s first: (life,
  the times of its saves since)."""
  monkeypatch.setattr(continuation, "HAND_OUT_S", 0.3)
  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], tmp_path / "world.npz", every_s=0.2)
  keeper.lives += others
  saves = []
  keeper.save = lambda: saves.append(float(life.data.time))
  _hold(life, 0.65)
  assert len(saves) >= 2, "the premise: free, it saves"
  saves.clear()
  return life, saves


def _plug_in_hand(life, off=0):
  """A plug in its jaws, a pad reading off it at the first `off` of every 20
  reads. The reads so far."""
  plug, reads = _Plug(), []
  plug.part_way = lambda data, living: reads.append(1) or ("" if (len(reads) - 1) % 20 < off else "its plug in a hand")
  life.activities = ActivitySet([plug])
  return reads


def test_a_hand_a_program_left_out_holds_the_saves_off_for_a_bounded_time(tmp_path, monkeypatch):
  """A program that ends at a failed step leaves its hand out until its robot
  next walks, 55 minutes once, and no save of either robot's world was taken
  meanwhile: a crash, or a deploy's stop in a pause, brought it all back from
  before it. It holds them off `HAND_OUT_S` at most from when no robot was
  mid-move, and what else is part-way is read only as one is due."""
  life, saves = _keeper_with(tmp_path, monkeypatch)
  reads = _plug_in_hand(life, off=20)            # ...a plug in nobody's hand
  life.body.working, out = True, float(life.data.time)
  _hold(life, 0.29)
  assert not saves and not reads
  _hold(life, 0.91)
  assert len(saves) >= 3 and saves[0] - out < 0.3 + 2 * continuation.PART_WAY_LEFT_S
  assert len(reads) <= 51 * (len(saves) + 1)
  life.body.working, n = False, len(saves)
  _hold(life, 0.45)
  assert len(saves) >= n + 2, "...and free, as before"


@pytest.mark.parametrize("what", [
  lambda life: setattr(life, "_in_errand", True), _plug_in_hand,
  _MID_MOVE["getting up"], _MID_MOVE["making way"], _MID_MOVE["standing up"]],
  ids=["its program at work", "a plug in it", "getting up", "making way", "standing up"])
def test_a_hand_at_work_and_a_body_mid_move_hold_the_saves_off_as_long_as_they_last(tmp_path, monkeypatch, what):
  """...a hand left out before it and saved so, or not."""
  life, saves = _keeper_with(tmp_path, monkeypatch)
  life.body.working = True
  _hold(life, 0.6)
  assert saves
  saves.clear()
  what(life)
  _hold(life, 1.0)
  assert not saves


def test_a_plug_in_a_dead_robots_hand_holds_no_save_off(tmp_path, monkeypatch):
  """...what a dead robot holds is saved in its hand, as a run's end saves it."""
  life, saves = _keeper_with(tmp_path, monkeypatch)
  plug = _Plug()
  plug.part_way = lambda data, living: "its plug in a hand" if life.root in living else ""
  life.activities = ActivitySet([plug])
  life.body.working = True
  _hold(life, 1.0)
  assert not saves, "the premise: alive, it holds them off"
  life.dead = {"cause": "unminded"}
  _hold(life, 1.0)
  assert saves


def test_a_pad_that_flickers_off_a_plug_in_the_jaws_lets_no_save_through(tmp_path, monkeypatch):
  """A pad on a station's plug reads off it 2-18 ms at a time, which says the
  plug is in nobody's hand. A save taken in one, a hand left out on either
  robot, would come back with the plug in its jaws and its cup empty, which no
  restart takes up: one that is due reads `PART_WAY_LEFT_S` running first."""
  life, saves = _keeper_with(tmp_path, monkeypatch)
  life.body.working = True
  _hold(life, 0.6)
  assert saves, "the premise: a hand left out, no plug, is saved"
  saves.clear()
  reads = _plug_in_hand(life, off=4)             # ...its first read in a flicker
  _hold(life, 1.0)
  assert not saves and len(reads) > 100


@pytest.mark.parametrize("what, saved", [
  (lambda other: setattr(other, "_in_errand", True), True),
  (lambda other: setattr(other.body, "working", True), True),
  (lambda other: (setattr(other, "_in_errand", True), setattr(other.body, "working", True)), False),
  (_MID_MOVE["getting up"], False), (_MID_MOVE["standing up"], False), (_MID_MOVE["making way"], False)],
  ids=["at work with no hand out", "its hand left out too", "its hand at work", "getting up", "standing up",
       "stepping aside"])
def test_a_hand_left_out_is_saved_unless_the_other_robot_is_mid_move(tmp_path, monkeypatch, what, saved):
  """One save holds both robots: the other's get-up, stand-up, step aside or
  hand at work holds it off as ever, for as long as it lasts."""
  other = SimpleNamespace(root="r2_pluggybot", dead=None, resets=[], _standing_up=False, _in_errand=False,
                          body=SimpleNamespace(posture="standing", working=False, making_way=None))
  life, saves = _keeper_with(tmp_path, monkeypatch, other)
  life.body.working = True
  what(other)
  _hold(life, 1.0)
  assert bool(saves) is saved


@pytest.mark.parametrize("kind", list(_MID_MOVE))
def test_a_stop_waits_for_a_body_mid_move_until_its_bound_and_then_saves_it(
    tmp_path, capsys, kind):
  """⚠ Docker kills the process 10 s (wall) after its SIGTERM, and a stop
  waited for a body mid-move however long it took: an arm kept out beside
  the other robot (#678) held the stop 1,028 sim s, and the world came back
  from a save 540 s old (#804). It waits `STOP_WAIT_S` on the wall clock
  from the ask, then stops at the next step, saved as a run's end saves
  it, and says how long and what it found, its exit line too."""
  life, keeper, path, now = _waiting(tmp_path, kind)
  now[0] = continuation.STOP_WAIT_S - 0.1
  _hold(life, continuation.PART_WAY_LEFT_S)        # waiting, not raised
  now[0] = continuation.STOP_WAIT_S
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert float(life.data.time) == pytest.approx(t0 + life.model.opt.timestep)
  waited = f"SIGTERM after 5.0 s mid-move (pluggybot: {kind})"
  assert f"world state: SIGTERM -- stopping after 5.0 s mid-move (pluggybot: {kind})\n" \
    in capsys.readouterr().out
  assert keeper.stopped_by() == waited
  assert vitals.why_of(None, keeper.stopped_by()) == f"stopped by {waited}"
  assert keeper.finish() and _resumes(path) == 0, "the world saved as it stands"


def test_a_body_that_comes_free_inside_the_bound_stops_at_its_first_free_step(
    tmp_path, capsys):
  """...and a body that comes free inside it stops the world at its first
  free step, a stop like any other: no wait said, saved."""
  life, keeper, path, now = _waiting(tmp_path)
  now[0] = continuation.STOP_WAIT_S - 1.0
  _hold(life, continuation.PART_WAY_LEFT_S)       # the wait has read what is part-way
  life.body.working = False
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert float(life.data.time) == pytest.approx(t0 + life.model.opt.timestep)
  assert "mid-move" not in capsys.readouterr().out
  assert keeper.stopped_by() == "SIGTERM" and keeper.finish()


@pytest.mark.parametrize("land", ["death", "stand-up"])
def test_a_stop_past_its_bound_still_waits_out_a_step_a_death_or_a_stand_up_landed_in(
    tmp_path, land):
  """...but never on a step a death or a stand-up landed in, which a
  routine there may yet close unbooked (#749): a step later."""
  life, keeper, _, now = _waiting(tmp_path)
  _hold(life, continuation.PART_WAY_LEFT_S)        # the wait reading, inside its bound
  now[0] = continuation.STOP_LAST_S + 1.0
  dt = life.model.opt.timestep
  landing = [(lambda: setattr(life, "dead", {"t": float(life.data.time), "cause": "flat"}))
             if land == "death" else (lambda: life.resets.append({"t": 0.0}))]
  life.body.step_hooks.append(lambda: landing and landing.pop()())
  _hold(life, dt)                                  # the step it landed in
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, dt)


def test_a_stop_never_waits_for_a_robot_lying_dead(tmp_path, capsys):
  """⚠ ...but never for a robot lying dead (#804's review), as a paused
  world's stop counts the living alone: its legs are the get-up's until its
  stand-up, 300 s on, and there is nothing to wait for. A stop asked in a
  death stops once it has read what is part-way, `PART_WAY_LEFT_S`, saved
  as a run's end saves it (a periodic save still waits the death out,
  `busy`)."""
  life, keeper, path, now = _waiting(tmp_path, kind=None, dead=True)
  assert keeper.busy()
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  dt = life.model.opt.timestep
  assert float(life.data.time) - t0 == pytest.approx(continuation.PART_WAY_LEFT_S + dt, abs=dt)
  assert "mid-move" not in capsys.readouterr().out
  assert keeper.stopped_by() == "SIGTERM"
  assert keeper.finish() and _resumes(path) == 0


def test_a_plug_in_a_hand_holds_a_stop_with_no_body_mid_move(tmp_path, capsys):
  """⚠ The plug is read whatever the robots' arms are doing (#804's
  review): it is in a hand only inside the charge's routines, an arm out,
  but read only while a body was mid-move, a plug held by a hand the body
  read at ease would have been saved in its jaws. With no living body
  mid-move it waits as with one, and still in a hand at `STOP_LAST_S`,
  stops unsaved."""
  life, keeper, path, now = _waiting(tmp_path, kind=None)
  assert not keeper.busy()
  life.activities = ActivitySet([_Plug()])
  _hold(life, 0.05)                                # waiting, not stopped at once
  now[0] = continuation.STOP_LAST_S - 0.1
  _hold(life, 0.05)
  now[0] = continuation.STOP_LAST_S
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert capsys.readouterr().out.splitlines()[-1] == (
    "world state: SIGTERM -- stopping after 8.5 s mid-move (station: its plug in a hand), "
    "unsaved")
  assert not keeper.finish() and keeper.saves == 0


@pytest.mark.parametrize("asked", [0.0, continuation.STOP_WAIT_S + 1.0],
                         ids=["at the ask", "past the bound"])
@pytest.mark.parametrize("kind", ["a hand out", None])
def test_a_wait_begun_past_its_bound_reads_no_let_go_off_its_first_read(
    tmp_path, capsys, kind, asked):
  """⚠ ...and no stop is decided until it has read them `PART_WAY_LEFT_S`,
  whatever it waits for (#804's review, both rounds): asked inside a long
  stretch of the physics thread (a refused reach's posture search, 6-12 s),
  the wait's first read comes past `STOP_WAIT_S`, and with no memory yet, a
  pad's flicker there read as a let-go and saved a plug in a hand; and with
  no body mid-move -- a plug held by a hand the body reads at ease -- a
  flicker at the first read stopped the world at once, at the ask too."""
  life, keeper, path, now = _waiting(tmp_path, kind)
  plug = _Plug()
  plug.held = False                                # a pad's flicker, the first read
  life.activities = ActivitySet([plug])
  now[0] = asked
  _hold(life, continuation.PART_WAY_LEFT_S / 2)
  plug.held = True
  _hold(life, 0.05)
  now[0] = continuation.STOP_LAST_S
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  moving = "pluggybot: a hand out; " if kind else ""
  assert capsys.readouterr().out.splitlines()[-1] == (
    f"world state: SIGTERM -- stopping after 8.5 s mid-move ({moving}"
    "station: its plug in a hand), unsaved")
  assert not keeper.finish() and keeper.saves == 0


def test_a_plug_in_a_dead_robots_hand_holds_no_stop(tmp_path, capsys):
  """⚠ ...and only a LIVING robot's hand is read (#804's review, round 2):
  a plug in a dead robot's jaws held the stop to `STOP_LAST_S`, unsaved,
  and a death on the floor holds off the periodic saves (`busy`), so the
  restore came from before the fall, the robot alive. Its body is never
  waited for, nor what it holds: the stop is saved once the wait has read
  them."""
  life, keeper, path, now = _waiting(tmp_path, kind=None, dead=True)
  life.activities = ActivitySet([_Plug()])
  now[0] = continuation.STOP_LAST_S
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  dt = life.model.opt.timestep
  assert float(life.data.time) - t0 == pytest.approx(continuation.PART_WAY_LEFT_S + dt, abs=dt)
  assert "mid-move" not in capsys.readouterr().out
  assert keeper.stopped_by() == "SIGTERM"
  assert keeper.finish() and _resumes(path) == 0


def test_a_stop_waits_on_past_its_bound_while_a_plug_is_in_a_hand(tmp_path, capsys):
  """⚠ ...on past it, while a station's plug is in a hand (`part_way`):
  only the charge's routine lets it go, and restored with their plugs in
  their jaws both robots carried them for 440 s, their cups empty. A pad
  reads off the plug in the jaws 2-18 ms at a time, so it counts until
  `PART_WAY_LEFT_S` after it last said so; let go, the world stops then,
  saved."""
  life, keeper, path, now = _waiting(tmp_path)
  plug = _Plug()
  life.activities = ActivitySet([plug])
  now[0] = continuation.STOP_WAIT_S + 1.0
  _hold(life, 0.05)
  plug.held = False                                # a pad's flicker
  _hold(life, continuation.PART_WAY_LEFT_S / 2)
  plug.held = True
  _hold(life, 0.05)
  plug.held = False
  let_go = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert float(life.data.time) - let_go == pytest.approx(
    continuation.PART_WAY_LEFT_S, abs=2 * life.model.opt.timestep)
  assert "world state: SIGTERM -- stopping after 6.0 s mid-move (pluggybot: a hand out)\n" \
    in capsys.readouterr().out
  assert keeper.finish() and _resumes(path) == 0


def test_a_plug_still_in_a_hand_at_the_last_bound_stops_the_world_unsaved(
    tmp_path, capsys):
  """...and still in a hand at `STOP_LAST_S`, the world stops, saves
  nothing -- the last save stands -- and gives back the restore its
  process counted, as a paused world's stop mid-move does (#594). Said in
  the words a reading of the run ends keys on, `world state: not saved`,
  each station with its plug in a hand named."""
  life, keeper, path, now = _waiting(tmp_path, resumes=1)
  assert _resumes(path) == 2
  life.activities = ActivitySet([_Plug(), _Plug("station_mall")])
  now[0] = continuation.STOP_LAST_S - 0.1
  _hold(life, 0.05)
  now[0] = continuation.STOP_LAST_S
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  waited = ("after 8.5 s mid-move (pluggybot: a hand out; station: its plug in a hand; "
            "station_mall: its plug in a hand)")
  assert not keeper.finish() and keeper.saves == 0
  assert _resumes(path) == 1, "a clean stop counted as a crash"
  assert capsys.readouterr().out.splitlines()[-2:] == [
    f"world state: SIGTERM -- stopping {waited}, unsaved",
    f"world state: not saved at the end -- the world was stopped {waited}"]
  assert vitals.why_of(None, keeper.stopped_by()) == f"stopped by SIGTERM {waited}"


def test_a_paused_stop_mid_move_never_waits_on_the_bound(tmp_path, capsys):
  """A paused world's stop mid-move is as it was (#594), a plug in a hand
  or not: at once, unsaved, its count given back, in its own words -- here
  on a wall clock a minute on at every read."""
  life = _stub(tmp_path)
  path, snap = _carried_on(life, tmp_path, resumes=1)
  keeper = continuation.Keeper([life], path, every_s=1e9, carried_on=snap)
  keeper.clock = itertools.count(0.0, 60.0).__next__
  life.activities = ActivitySet([_Plug()])
  life.body.working = True
  _stopped_while_paused(life, keeper, tmp_path)
  t0 = float(life.data.time)
  with pytest.raises(MissionAborted, match="SIGTERM"):
    _hold(life, 1.0)
  assert float(life.data.time) == pytest.approx(t0 + life.model.opt.timestep)
  assert not keeper.finish() and _resumes(path) == 1
  assert capsys.readouterr().out.splitlines()[-1] == (
    "world state: not saved at the end -- the world was stopped while paused "
    "with a body mid-move")
  assert keeper.stopped_by() == "SIGTERM"


def test_with_no_stop_asked_nothing_of_the_wait_runs_and_the_saves_are_as_before(tmp_path):
  """With no stop asked the keeper is the one it was: no save while a body
  is mid-move, every `every_s` once it is free, and neither the wall clock
  nor an activity's `part_way` is read."""
  def unread(*a):
    raise AssertionError("read with no stop asked")

  life = _stub(tmp_path)
  keeper = continuation.Keeper([life], tmp_path / "world.npz", every_s=0.1)
  keeper.clock = unread
  plug = _Plug()
  plug.part_way = unread
  life.activities = ActivitySet([plug])
  life.body.working = True
  _hold(life, 0.25)
  assert keeper.saves == 0
  life.body.working = False
  _hold(life, 0.25)
  assert keeper.saves == 2 and keeper.stopped_by() == ""


def test_a_runs_end_whose_save_fails_says_it_was_not_saved(tmp_path, capsys):
  """...and a run's end whose save fails says so in the words every end
  that saves nothing says (#804): what a reading of the run ends keys on,
  `world state: not saved`."""
  (tmp_path / "file").write_text("")
  keeper = continuation.Keeper([_stub(tmp_path)], tmp_path / "file" / "world.npz")
  assert not keeper.finish()
  assert capsys.readouterr().out.splitlines()[-1] == (
    "world state: not saved at the end -- the save failed")


def test_the_station_is_part_way_while_its_plug_is_in_a_hand():
  """A station is part-way exactly while its plug is in a living robot's
  hand, as its catches read it (`Station._held`: a gripper pad on the
  plug), those robots' pads alone (test_station.py reads them by robot)."""
  from pluggybot.activity.station import Station
  for held, said in ((True, "its plug in a hand"), (False, "")):
    read: list = []
    station = SimpleNamespace(_held=lambda data, roots=None, h=held: read.append(roots) or h)
    assert Station.part_way(station, None, {"pluggybot"}) == said
    assert read == [{"pluggybot"}], "read every robot's pads"


def test_what_put_a_plug_in_comes_back_as_saved_and_a_save_from_before_reads_the_dock():
  """#837's F3: a robot no dock plugged in (`plugged_by` None) stays so
  across a restart, never given the dock's way in; a save written before
  the field reads the dock, as it did."""
  from pluggybot.humanoid.mission import kept_plugged_by
  assert kept_plugged_by({"pluggedBy": None}) is None
  assert kept_plugged_by({}) == "dock"
  assert kept_plugged_by({"pluggedBy": "redock"}) == "redock"
  assert kept_plugged_by({"pluggedBy": "dock"}) == "dock"


def test_the_pair_carries_on_both_robots_from_one_saved_world(tmp_path):
  """The deployed shape (issue #181): one world, two robots, ONE save --
  both packs, both poses, both maps, keyed by each robot's root -- and the
  world's own activities with them (the pair's encounter count here)."""
  from pluggybot.pair import build_pair
  cfg = world_config(HUMANOID_HOME)
  starts = (cfg["start"], cfg["start2"])
  lives = build_pair(HUMANOID_HOME)
  for life, start in zip(lives, starts):
    life.body.start_at(*start)
  _walk(lives[1], 0.5, 0.2, 0.3)
  lives[0].battery.energy_wh, lives[1].battery.energy_wh = 0.3, 0.6
  lives[0].encounters.count = 4
  # ...and when each one's dock put its plug in, its unplug's clock (#703:
  # every live unplug that failed began a run that began plugged in) -- the
  # second's save from before the clock, which knows none
  lives[0].body.mission.plugged_t, lives[1].body.mission.plugged_t = 12.5, 34.0
  # ...and what put it in (#837's F3): the first's a redock, from where it
  # stood; the second's save from before, which reads its dock
  lives[0].body.mission.plugged_by = lives[1].body.mission.plugged_by = "redock"
  # ...and how each one's belief faced its station as its dock put it in
  # (#837, B67): the second's save from before, or one inside an unplug,
  # which knows none
  lives[0].body.mission.plugged_facing, lives[1].body.mission.plugged_facing = 0.0873, -0.1
  # ...and the station as each one's dock last saw it, which its unplug
  # places the station by (#801: forgotten, a restored unplug looked afresh
  # where the charge flown straight through took no look), bit for bit --
  # the first's at the mall's, never the station a fresh body chooses; the
  # second's of a station this world has not, which it never chooses back
  seen = RackPose(20.453108376512237, -5.872716023481129, -1.5735981142083516)
  lives[0].body.mission.station = "station_mall"
  assert lives[0].body.mission.station != next(iter(lives[0].body.mission.stations))
  lives[0].body._station_seen = seen
  lives[1].body._station_seen = RackPose(3.4512345678, -0.3567890123, 1.5701234567)
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture(lives, lives[0].world_fingerprint), path)
  snap = continuation.read(path)
  assert snap.meta["robots"]["r2_pluggybot"]["mission"].pop("pluggedT") == 34.0
  assert snap.meta["robots"]["r2_pluggybot"]["mission"].pop("pluggedBy") == "redock"
  assert snap.meta["robots"]["r2_pluggybot"]["mission"].pop("pluggedFacing") == -0.1
  snap.meta["robots"]["r2_pluggybot"]["mission"]["station"] = "a station since taken out"

  back = build_pair(HUMANOID_HOME, resume=snap)
  for life, start in zip(back, starts):
    life.begin(start)
  got = continuation.restore(back, snap)
  assert got["inPlace"] and got["robots"] == ["pluggybot", "r2_pluggybot"]
  assert np.array_equal(back[0].data.qpos, lives[0].data.qpos)
  for was, now in zip(lives, back):
    assert now.battery.energy_wh == was.battery.energy_wh
    assert now.body.pose == was.body.pose
    assert np.array_equal(now.body.grid.grid, was.body.grid.grid)
  assert back[0].encounters.count == 4
  assert back[0].body.mission.plugged_t == 12.5 and back[1].body.mission.plugged_t is None
  assert back[0].body.mission.plugged_by == "redock" and back[1].body.mission.plugged_by == "dock"
  assert back[0].body.mission.plugged_facing == 0.0873 and back[1].body.mission.plugged_facing is None
  assert back[0].body.mission.station == "station_mall"
  assert back[0].body._station_seen == seen, "the dock's sighting, as it was saved"
  assert back[1].body._station_seen is None, "of a station this world does not choose back"


@pytest.mark.parametrize("where", ["the station", "its own start"])
def test_a_pair_saved_lying_on_each_other_is_put_apart_on_restore(tmp_path, where):
  """A world saved before the pair collided (#455) can hold the two on one
  spot -- the quadrupeds' jams at afb473a lay 0.05-0.2 m apart on their
  dock's standoff -- and stepped now, the contacts throw them out of each
  other: a robot down at each of three. The later robot is put at its first
  clear start (another robot's, where its own is the one taken), and the
  restart's History line says where it was and why it was moved; a pair
  saved apart comes back in place
  (`test_the_pair_carries_on_both_robots_from_one_saved_world`)."""
  import math

  from pluggybot.lifecycle import UNCLIP_M
  from pluggybot.pair import build_pair
  cfg = world_config(HUMANOID_HOME)
  starts = (cfg["start"], cfg["start2"])
  if where == "the station":
    a, b = (3.45, -0.35, math.radians(-90.0)), (3.40, -0.25, math.radians(-80.0))
  else:
    b = starts[1]
    a = (b[0] + 0.05, b[1], b[2])
  lives = build_pair(HUMANOID_HOME, thoughts_root=str(tmp_path / "before"))
  lives[0].body.start_at(*a)
  lives[1].body.start_at(*b)
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture(lives, lives[0].world_fingerprint), path)
  snap = continuation.read(path)

  back = build_pair(HUMANOID_HOME, resume=snap, thoughts_root=str(tmp_path / "after"))
  for life, start in zip(back, starts):
    life.begin(start)
  got = continuation.restore(back, snap)
  assert got["inPlace"] and got["unclipped"] == [back[1].root]
  put = starts[1] if where == "the station" else starts[0]
  x, y, _ = back[1].body.true_pose()
  assert math.dist((x, y), put[:2]) < 0.05
  ax, ay, _ = back[0].body.true_pose()
  assert math.dist((ax, ay), a[:2]) < 0.05, "the first robot moved"
  line = back[1]._resumed_line(back[1].resumed)
  assert line.startswith(f"the world restarted; I carried on from ({b[0]:.1f}, {b[1]:.1f})"), line
  whose = "my start" if where == "the station" else f"{back[0].robot_name}'s start"
  assert (f"inside {back[0].robot_name}'s body there, and the world put me at "
          f"{whose} ({put[0]:.1f}, {put[1]:.1f})") in line, line
  mujoco.mj_forward(back[0].model, back[0].data)
  assert not back[1].unclip() and UNCLIP_M > 0.008


def test_a_world_saved_mid_charge_says_the_charge_was_cut_short(tmp_path):
  """A restart ends the charge routine: the robot is told its charge was
  cut short, rather than believe it charged on."""
  life = _stub(tmp_path)
  life.state = "CHARGE"
  snap = _saved(life, tmp_path)
  back = _stub(tmp_path)
  _prelude(back, snap)
  assert any("it cut my charge short" in ln for ln in _history(back))


def test_the_pair_steps_on_exactly_after_a_restart(tmp_path):
  """The parity rule on the deployed shape: two robots from one loop, the
  depth cameras on, the pair's encounters sensing -- the same walk after a
  restore steps the same world and paints the same two maps, saved as the
  keeper saves it (its last step kept), on a step no controller's period
  divides (#559)."""
  from pluggybot.pair import build_pair
  world, at = HUMANOID_HOME, OFF_EVERY_PERIOD_S / 2
  cfg = world_config(world)
  starts = (cfg["start"], cfg["start2"])

  def fly(lives):
    tick.run_many([(life.body.stepper,
                    life.body.mission._drive_routine(at, 0.15, w))
                   for life, w in zip(lives, (-0.3, 0.4))])

  lives = build_pair(world, near_field=True)
  for life, start in zip(lives, starts):
    life.body.start_at(*start)
  path = tmp_path / "world.npz"
  keeper = continuation.Keeper(lives, path, every_s=1e9)    # saved when told
  fly(lives)
  assert keeper.save()
  snap = continuation.read(path)
  assert "before" in snap.meta["physics"]
  fly(lives)

  back = build_pair(world, near_field=True, resume=snap)
  for life, start in zip(back, starts):
    life.begin(start)
  continuation.restore(back, snap)
  fly(back)
  assert np.array_equal(back[0].data.qpos, lives[0].data.qpos)
  for was, now in zip(lives, back):
    assert now.body.pose == was.body.pose
    assert np.array_equal(now.body.grid.grid, was.body.grid.grid)
    assert np.array_equal(now.near_field.height, was.near_field.height,
                          equal_nan=True)
    # ...and what a step keeps off (#717): what it saw at its knees, and its
    # newest scan at its head's height
    k0, k1 = was.body.mission.knee, now.body.mission.knee
    assert np.array_equal(k1.pts, k0.pts) and np.array_equal(k1.t, k0.t)
    assert np.array_equal(k1.seen, k0.seen)
    o0, o1 = was.body.mission.over_returns, now.body.mission.over_returns
    assert o1[0] == o0[0] and np.array_equal(o1[1], o0[1]) and np.array_equal(o1[2], o0[2])
  assert any(len(life.body.mission.knee.pts) for life in lives), "the premise: something seen"


# ---- what the review found -----------------------------------------------------


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04 torn", None])
def test_a_save_that_cannot_be_read_is_a_fresh_start_never_a_crash(tmp_path, content):
  """Raised out of `load`, an empty or torn file killed the process before
  `MAX_RESUMES` could count, and `restart: unless-stopped` looped on it
  (found in review: EOFError, BadZipFile)."""
  life = _stub(tmp_path)
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture([life], life.world_fingerprint), path)
  data = path.read_bytes()
  path.write_bytes(content if content is not None else data[: len(data) // 2])
  got = continuation.load(path, HUMANOID_HOME)
  assert got.snapshot is None and "could not be read" in got.why
  assert got.t is None, "no clock to carry: it starts at 0 (#594)"


def test_a_map_that_does_not_fit_this_build_is_explored_again(tmp_path):
  """The fingerprint is the geometry's; a new grid extent or resolution is
  not. The grid is then left empty -- and the map's verdicts with it, or a
  robot that believed its map complete would never explore the empty one
  it has (found in review). Where it IS stays put."""
  life = _humanoid(tmp_path)
  life.body.start_at(*world_config(HUMANOID_HOME)["start"])
  life.floor_explored = True
  life.blacklist = {(1, 2)}
  snap = _saved(life, tmp_path)
  snap.arrays["pluggybot/grid"] = np.zeros((4, 4))
  back = _humanoid(tmp_path)
  _prelude(back, snap)
  assert back.resumed["inPlace"] and back.body.pose == life.body.pose
  assert not back.floor_explored and back.blacklist == set()


def test_what_begin_says_is_stamped_on_the_restored_clock(tmp_path):
  """`begin` announces what a restart failed (a job under way that nothing
  in the new process carries on) before `restore`; with the clock set first,
  the line and its event carry the world's time, not 0 -- rows on the
  observatory in the order they happened."""
  path = tmp_path / "tasks.json"
  b = TaskBoard(path)
  begun = b.offer("take_points", "robot", t=0.0)
  b.claim(begun.id, robot="pluggybot", t=1.0)
  b.start(begun.id, t=2.0)
  life = _stub(tmp_path / "saved")
  life.data.time = 500.0
  snap = _saved(life, tmp_path)
  back = _stub(tmp_path, tasks=True, rebase=False)
  heard = []
  back.say_hooks.append(lambda t, line: heard.append((t, line)))
  back.run(world_config(HUMANOID_HOME)["start"], max_sim_time=0.0, resume=snap)
  [(t, _)] = [h for h in heard if "interrupted by a restart" in h[1]]
  assert t == 500.0


# ---- the second look ------------------------------------------------------------


def test_a_pair_is_saved_after_every_robots_step_not_between_them(tmp_path):
  """A pair's step runs each robot's bookkeeping in turn (`tick.run_many`):
  hooked on the FIRST robot, the save caught the second one's pack and
  reckoner a step behind its body. Hooked on the last, everything the step
  does has been done."""
  from pluggybot.pair import build_pair
  lives = build_pair(HUMANOID_HOME)
  keeper = continuation.Keeper(lives, tmp_path / "world.npz")
  assert keeper.step_hook in lives[-1].body.last_hooks
  assert keeper.step_hook not in lives[0].body.last_hooks + lives[0].body.step_hooks
  assert all(life.continuing for life in lives)


def test_an_errand_cut_short_with_no_job_behind_it_is_named_and_left(tmp_path):
  """What a restart ended that no job asked for -- the run's own errand, a
  procedure the robot started -- is named in History and not queued again,
  and the line does not pretend nobody wanted it. And a second run on the
  same lifecycle does not carry the first one's restart into its own."""
  life = _stub(tmp_path)
  life._errand_now = _lap()
  snap = _saved(life, tmp_path)
  back = _stub(tmp_path)
  _prelude(back, snap)
  assert back.errands == []
  assert any(f"the restart cut short {life._errand_now.name}; it is not "
             "queued again" in ln for ln in _history(back))
  back.begin(world_config(HUMANOID_HOME)["start"])
  assert back.resumed is None
