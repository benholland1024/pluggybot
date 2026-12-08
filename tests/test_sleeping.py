"""MuJoCo's island sleeping (#779; `pluggybot.sleeping`): on in every world
the house's and the counter's builders make, never a robot, and its state
carried through a restore so that the world steps on bit for bit -- through
a tree falling asleep, and through one waking. The served world's restarts
are pinned in `tests/test_continuation.py`; here, on a toy world, every way
a step can cross a sleep or a wake, in microseconds a step."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from pluggybot import continuation, sleeping

#: Three boxes at rest (two touching: one island, a cycle of two), a
#: cupboard and its lever on springs (a tree of two bodies), a static shelf,
#: a mocap target, and a pusher that never sleeps, driven into the boxes.
TOY = """<mujoco>
  <option timestep="0.002" integrator="implicitfast"><flag sleep="enable"/></option>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body name="shelf" pos="2 0 0"><geom type="box" size=".2 .2 .05" pos="0 0 .05"/></body>
    <body name="target" mocap="true" pos="0 3 1">
      <geom type="sphere" size=".05" contype="0" conaffinity="0"/></body>
    <body name="alpha" pos="0 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" mass=".3"/></body>
    <body name="beta" pos=".1 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" mass=".3"/></body>
    <body name="gamma" pos=".5 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" mass=".3"/></body>
    <body name="cupboard" pos="1 1 .3">
      <joint name="hinge" type="hinge" axis="0 0 1" stiffness="2" springref=".1" damping=".05"/>
      <geom type="box" size=".2 .02 .2" contype="0" conaffinity="0" mass="1"/>
      <body name="lever" pos=".15 .03 0">
        <joint name="pivot" type="hinge" axis="0 1 0" stiffness=".5" damping=".01" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 .05 0 0" size=".01" contype="0" conaffinity="0" mass=".05"/>
      </body>
    </body>
    <body name="pusher" pos="-.4 0 .05" sleep="never">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="box" size=".03 .03 .03" mass="1"/>
    </body>
  </worldbody>
  <actuator><position name="push" joint="slide" kp="400" kv="40"/></actuator>
  <sensor><jointpos joint="hinge"/><jointpos joint="pivot"/>
    <framepos objtype="body" objname="gamma"/></sensor>
</mujoco>"""

#: The toy's day, flown: the three boxes asleep at step 76; alpha and beta
#: woken by the pusher's touch at 360, gamma by beta's at 518; the cupboard
#: asleep at 692. Each a step a save can fall on, either side of it.
STEPS = 900
EVENTS = (76, 360, 518, 692)


def _toy(text: str = TOY):
  m = mujoco.MjModel.from_xml_string(text)
  return m, mujoco.MjData(m)


def _ctrl(i: int) -> float:
  return 0.0 if i < 150 else min(0.9, (i - 150) * 0.002)


def _tree(m, name: str) -> int:
  return int(m.body_treeid[m.body(name).id])


def _seen(d) -> tuple:
  return (d.qpos.copy(), d.qvel.copy(), np.array(d.tree_asleep), d.sensordata.copy(),
          d.qacc_warmstart.copy(), d.xpos.copy())


def _fly(m, d, start: int, stop: int, saves=(), hook=None) -> tuple[list, dict]:
  """The toy's schedule from step `start` to `stop`: what each step left,
  and the world saved after each step of `saves`, as the keeper saves it
  (its last step kept)."""
  last = continuation.LastStep(SimpleNamespace(model=m, data=d))
  seen, saved = [], {}
  for i in range(start, stop):
    d.ctrl[0] = _ctrl(i)
    mujoco.mj_step(m, d)
    if hook is not None:
      hook(i, d)
    last.hook()
    seen.append(_seen(d))
    if i in saves:
      saved[i] = continuation.physics(m, d, last)
  return seen, saved


def _same(a: tuple, b: tuple) -> bool:
  return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_every_world_sleeps_at_mujocos_tolerance_and_no_robot_ever_does():
  """The served house with its pair and a counter's world, as their builders
  make them: the flag on at MuJoCo's own tolerance, every robot's tree
  `never` -- through a redraw's `mj_setConst` too -- and everything else
  the compiler's (the plate may sleep; a station's plug, on its balancer,
  never). Stepped bare, what rests is asleep in 0.2 s, the robots never."""
  from pluggybot.activity import dishware
  from pluggybot.evaluation import counter
  from pluggybot.humanoid.world import home_spec
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  pair = home_spec(second_at=world_config(HUMANOID_HOME)["start2"][:2]).compile()
  alone = counter.model_of(counter.drawer_set_out(0))
  never = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
  for m, robots in ((pair, ("pluggybot", "r2_pluggybot")), (alone, ("pluggybot",))):
    assert sleeping.on(m)
    assert m.opt.sleep_tolerance == mujoco.MjSpec().option.sleep_tolerance
    assert [int(m.tree_sleep_policy[_tree(m, r)]) for r in robots] == [never] * len(robots)
  dishware.set_const(pair)
  assert int(pair.tree_sleep_policy[_tree(pair, "r2_pluggybot")]) == never
  allowed = int(mujoco.mjtSleepPolicy.mjSLEEP_AUTO_ALLOWED)
  assert int(pair.tree_sleep_policy[_tree(pair, "plate")]) == allowed
  assert int(pair.tree_sleep_policy[_tree(pair, "station_plug")]) != allowed
  d = mujoco.MjData(pair)
  robots = [_tree(pair, r) for r in ("pluggybot", "r2_pluggybot")]
  for _ in range(100):
    mujoco.mj_step(pair, d)
    assert all(d.tree_asleep[t] < 0 for t in robots)
  for name in ("block_0", "mass_known", "cube", "drawer_drawer", "plate", "fork"):
    assert d.tree_asleep[_tree(pair, name)] >= 0, name


def test_update_is_mujocos_own_mj_update_sleep():
  """`sleeping.update` rebuilds what MuJoCo derives from `tree_asleep`
  exactly as MuJoCo does (its `mj_updateSleep`, which the bindings do not
  expose): awake, asleep, a static body, a mocap body, a tree of two
  bodies, a never tree -- read at rest, with the boxes asleep, and with
  the cupboard asleep beside the woken boxes."""
  m, d = _toy()
  counts = ("ntree_awake", "nbody_awake", "nparent_awake", "nv_awake")
  for at in (0, 100, 800):
    while int(np.round(d.time / m.opt.timestep)) < at:
      d.ctrl[0] = _ctrl(int(np.round(d.time / m.opt.timestep)))
      mujoco.mj_step(m, d)
    want = {k: getattr(d, k) for k in counts}
    arrays = {k: np.array(getattr(d, k)) for k in ("tree_awake", "body_awake", "body_awake_ind",
                                                     "parent_awake_ind", "dof_awake_ind")}
    for k in arrays:
      getattr(d, k)[:] = 7
    for k in counts:
      setattr(d, k, 0)
    sleeping.update(m, d)
    assert {k: getattr(d, k) for k in counts} == want
    assert np.array_equal(d.tree_awake, arrays["tree_awake"])
    assert np.array_equal(d.body_awake, arrays["body_awake"])
    for k, n in (("body_awake_ind", "nbody_awake"), ("parent_awake_ind", "nparent_awake"),
                 ("dof_awake_ind", "nv_awake")):
      assert np.array_equal(getattr(d, k)[:want[n]], arrays[k][:want[n]]), k
  assert d.tree_asleep[_tree(m, "cupboard")] >= 0 and d.tree_asleep[_tree(m, "alpha")] < 0
  # ...and a world with no tree at all, only its static floor
  m, d = _toy("""<mujoco><option><flag sleep="enable"/></option>
    <worldbody><geom type="plane" size="1 1 .1"/></worldbody></mujoco>""")
  d.body_awake[:] = 7
  sleeping.update(m, d)
  assert list(d.body_awake) == [int(mujoco.mjtSleepState.mjS_STATIC)] and d.nbody_awake == 1


def test_a_touch_wakes_a_sleeping_body_in_the_step_it_lands():
  """The rule sleeping leans on (MuJoCo's "Waking"): a contact with an
  awake tree wakes a sleeping island in the position stage of the step it
  lands in, and it moves."""
  m, d = _toy()
  alpha, pusher = m.body("alpha").id, m.body("pusher").id
  touched = None
  for i in range(EVENTS[1] + 50):
    d.ctrl[0] = _ctrl(i)
    mujoco.mj_step(m, d)
    pairs = {tuple(sorted((int(m.geom_bodyid[a]), int(m.geom_bodyid[b]))))
             for a, b in d.contact.geom[:d.ncon]}
    if (alpha, pusher) in pairs and touched is None:
      touched = i
      assert d.tree_asleep[_tree(m, "alpha")] < 0, f"touched at step {i}, asleep"
    if i == EVENTS[1] - 5:
      assert d.tree_asleep[_tree(m, "alpha")] >= 0, "the premise: asleep before the touch"
  assert touched == EVENTS[1]
  assert float(d.xpos[alpha][0]) > 0.05, "pushed, it moved"


@pytest.mark.parametrize("event", EVENTS)
def test_a_save_on_any_step_round_a_sleep_or_a_wake_steps_on_bit_for_bit(event):
  """A save the step before, the step of and the step after each sleep and
  wake of the toy's day, restored into a fresh world -- its last step
  stepped again (`replay`) -- steps on as the world flown straight through:
  every position, velocity, sleep, sensor and warm start, to the day's end.
  Put back with every island awake, as MuJoCo's own state calls put it, the
  first save after the boxes slept parts at once."""
  saves = (event - 1, event, event + 1)
  m, d = _toy()
  seen, saved = _fly(m, d, 0, STEPS, saves)
  asleep = [s[2] >= 0 for s in seen]
  assert not np.array_equal(asleep[event - 1], asleep[event]), "the premise: a tree slept or woke"
  for k in saves:
    index, arrays = saved[k]
    back = mujoco.MjData(m)
    continuation.put_physics(m, back, index, arrays)
    assert continuation.replay(m, back, index, arrays), k
    assert _same(_seen(back), seen[k]), k
    again, _ = _fly(m, back, k + 1, STEPS)
    for i, (a, b) in enumerate(zip(again, seen[k + 1:])):
      assert _same(a, b), (k, k + 1 + i)


def test_a_replay_lands_on_the_saves_sleep_whatever_its_wake_counted():
  """A tree woken by a toucher still counting down to sleep takes the
  toucher's count; stepped again from where the step began, the pose it
  woke at wakes it, counting from the start -- the same motion, another
  count, and it sleeps later than the world flown straight through. So a
  replay that lands where the save stood takes the save's sleep. Beta,
  moving, is set counting as a slow toucher's would be the step before it
  touches gamma."""
  m, d = _toy()
  beta, gamma = _tree(m, "beta"), _tree(m, "gamma")

  def counting(i, d):
    if i == EVENTS[2] - 1:
      d.tree_asleep[beta] = -5

  seen, saved = _fly(m, d, 0, STEPS, (EVENTS[2],), hook=counting)
  index, arrays = saved[EVENTS[2]]
  assert arrays["before/sleep"][gamma] >= 0 and -10 < arrays["sleep"][gamma] < 0, "the premise"
  back = mujoco.MjData(m)
  continuation.put_physics(m, back, index, arrays)
  assert continuation.replay(m, back, index, arrays)
  assert np.array_equal(back.tree_asleep, arrays["sleep"])
  again, _ = _fly(m, back, EVENTS[2] + 1, STEPS)
  assert all(_same(a, b) for a, b in zip(again, seen[EVENTS[2] + 1:]))


def test_the_sleep_state_is_put_back_by_name_and_a_cycle_this_world_lacks_wakes():
  """A world that lists its trees the other way round gets each tree's
  sleep back by its root body's name, the island's cycle remapped; one that
  lacks a tree of a sleeping cycle wakes the rest of it."""
  m, d = _toy()
  for i in range(100):
    mujoco.mj_step(m, d)
  names, asleep = sleeping.kept(m, d)
  assert asleep[names.index("alpha")] >= 0 and asleep[names.index("beta")] >= 0
  swapped = TOY.replace('name="alpha"', 'name="tmp"').replace('name="beta"', 'name="alpha"') \
               .replace('name="tmp"', 'name="beta"')
  m2, d2 = _toy(swapped)
  sleeping.put(m2, d2, names, asleep)
  order = sleeping.keys(m2)
  cycle = {order[t]: order[int(d2.tree_asleep[t])] for t in range(m2.ntree) if d2.tree_asleep[t] >= 0}
  assert cycle["alpha"] == "beta" and cycle["beta"] == "alpha" and cycle["gamma"] == "gamma"
  assert int(d2.ntree_awake) == m2.ntree - 3
  lacking = TOY.replace('name="beta"', 'name="delta"')
  m3, d3 = _toy(lacking)
  sleeping.put(m3, d3, names, asleep)
  assert d3.tree_asleep[_tree(m3, "alpha")] == sleeping.AWAKE
  assert d3.tree_asleep[_tree(m3, "gamma")] >= 0


def test_a_put_state_is_forwarded_with_every_tree_awake_its_sleep_put_back_after():
  """A sleeping tree's derived quantities are never computed again until it
  wakes, and one whose pose is put back as it was is not woken by MuJoCo:
  so a put state is forwarded with every tree awake, and only then put to
  sleep -- or a box redrawn where it lay (`storeroom.redraw` draws a prop's
  mass) kept its old mass in its inertia until something touched it."""
  m, d = _toy()
  for _ in range(100):
    mujoco.mj_step(m, d)
  index, arrays = continuation.physics(m, d)
  gamma = m.body("gamma").id
  assert d.tree_asleep[_tree(m, "gamma")] >= 0, "the premise: asleep where it lies"
  m.body_mass[gamma] = 0.5
  continuation.put_physics(m, d, index, arrays)
  assert d.tree_asleep[_tree(m, "gamma")] >= 0
  assert d.cinert[gamma][9] == 0.5


def test_enable_makes_never_exactly_the_robots_it_is_named():
  """The builders name every robot's root (`home_spec`'s roots, a second
  robot's whatever its prefix): each is `never`, nothing else is, and a
  name the world lacks is refused, never skipped."""
  spec = mujoco.MjSpec.from_string(TOY.replace('<body name="pusher" pos="-.4 0 .05" sleep="never">',
                                               '<body name="r2pluggybot" pos="-.4 0 .05">'))
  sleeping.enable(spec, ("r2pluggybot",))
  m = spec.compile()
  never = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
  assert [m.body(int(b)).name for t, b in enumerate(m.tree_bodyadr)
          if int(m.tree_sleep_policy[t]) == never] == ["r2pluggybot"]
  with pytest.raises(ValueError):
    sleeping.enable(mujoco.MjSpec.from_string(TOY), ("pluggybot",))


def test_a_tree_this_world_never_lets_sleep_is_never_put_to_sleep():
  """A save's sleep goes back only on a tree this world lets sleep: a build
  that gives a prop an actuator or `never` keeps its geometry and so its
  fingerprint, and its tree comes back awake, the rest of its cycle woken
  with it."""
  m, d = _toy()
  for _ in range(100):
    mujoco.mj_step(m, d)
  names, asleep = sleeping.kept(m, d)
  assert all(asleep[names.index(n)] >= 0 for n in ("alpha", "beta", "gamma"))
  m2, d2 = _toy(TOY.replace('<body name="beta" pos=".1 0 .05">', '<body name="beta" pos=".1 0 .05" sleep="never">'))
  sleeping.put(m2, d2, names, asleep)
  assert d2.tree_asleep[_tree(m2, "beta")] == sleeping.AWAKE
  assert d2.tree_asleep[_tree(m2, "alpha")] == sleeping.AWAKE, "beta's cycle woken whole"
  assert d2.tree_asleep[_tree(m2, "gamma")] >= 0


def test_a_save_just_after_a_write_wakes_what_the_write_will_wake():
  """An offer's set-out or a put-away writes a sleeping prop's pose between
  two steps, and only the next step's kinematics sees it and wakes the prop:
  a save taken before that step -- in its hooks, or at a run's end -- saves
  the prop as that step will find it, awake. Saved asleep, it came back
  asleep at the written pose, its kinematics forwarded to it, and hung in the
  air for good where the world flown straight through let it fall."""
  m, d = _toy()
  last = continuation.LastStep(SimpleNamespace(model=m, data=d))
  for i in range(100):
    d.ctrl[0] = _ctrl(i)
    mujoco.mj_step(m, d)
    last.hook()
  gamma = m.body("gamma").id
  assert d.tree_asleep[_tree(m, "gamma")] >= 0, "the premise: asleep on the floor"
  d.qpos[int(m.jnt_qposadr[m.body_jntadr[gamma]]) + 2] += 0.3
  index, arrays = continuation.physics(m, d, last)
  seen, _ = _fly(m, d, 100, 300)
  assert seen[-1][5][gamma][2] < 0.06, "the premise: flown straight through, it fell"
  back = mujoco.MjData(m)
  continuation.put_physics(m, back, index, arrays)
  continuation.replay(m, back, index, arrays)
  again, _ = _fly(m, back, 100, 300)
  assert all(_same(a, b) for a, b in zip(again, seen))


def test_every_state_set_with_mj_set_state_wakes_or_puts_back_its_sleep():
  """`mj_setState` leaves `tree_asleep` as the world last left it, so a state
  put back in a world that sleeps -- every one `home_spec` and
  `counter.model_of` build -- begins with whatever slept by the end of what
  ran before (`loop-compose`'s review: `humanoid_spike.py --grips` landed each
  saved shut again over the last case's sleep). Every such call in `src/` and
  `scripts/` is followed, in its function, by `sleeping.wake_all` or
  `sleeping.put`."""
  import ast
  import pathlib
  root = pathlib.Path(__file__).resolve().parents[1]
  files = sorted((root / "src" / "pluggybot").rglob("*.py")) + sorted((root / "scripts").glob("*.py"))
  bare = []
  for path in files:
    tree = ast.parse(path.read_text(), filename=str(path))
    for fn in ast.walk(tree):
      if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue
      calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)]
      sets = [c.lineno for c in calls if c.func.attr == "mj_setState"]
      woke = [c.lineno for c in calls if c.func.attr in ("wake_all", "put")
              and isinstance(c.func.value, ast.Name) and c.func.value.id == "sleeping"]
      bare += [f"{path.relative_to(root)}:{n}" for n in sets if not any(w > n for w in woke)]
  assert not bare, f"a state set with no sleep put back or woken: {bare}"


def test_what_an_offer_sets_out_wakes_rests_where_it_goes_and_put_away_sleeps_still():
  """Island sleeping and the things the house's jobs put away (#779 and the
  three Ben's word offered with the shop's stock): in the served house the put-away
  dishware's and stock's free trees sleep; an offer's set-out
  (`restaurant.set_out`, `store.set_out`, what `_set_out_job` calls) wakes
  every piece the step after, and each comes to rest where its set-out lays
  it -- the table, the pass, the kitchen shelf's board, the cart at the
  shelf or in the loading zone (#761) -- its
  weight on, so that woken again it stays there (never hanging at the
  written pose); and a put-away after leaves nothing falling: still where it
  parks, held, woken or asleep, and asleep again."""
  from pluggybot.activity import dishware as dw
  from pluggybot.activity import stock as st
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import restaurant, store
  from pluggybot.humanoid.world import home_spec
  model = home_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  free = (*dw.PIECES, *st.PRODUCTS)
  body = {b: model.body(b).id for b in free}

  def asleep(b) -> bool:
    return int(data.tree_asleep[model.body_treeid[body[b]]]) >= 0

  def step(n: int) -> None:
    for _ in range(n):
      mujoco.mj_step(model, data)

  def stays(where: dict, what: str) -> None:
    """Woken, a sleeping thing steps as physics says: 0.2 s on, each still
    where it was -- held up by its top, or by its hold."""
    before = {p: data.xpos[body[p]].copy() for p in where}
    sleeping.wake_all(model, data)
    step(100)
    for p in where:
      assert np.linalg.norm(data.xpos[body[p]] - before[p]) < 0.001, (what, p, "it moved, woken")

  step(2 * mujoco.mjMINAWAKE)
  assert all(asleep(b) for b in free), "put away, asleep"
  park = {b: data.xpos[body[b]].copy() for b in free}
  setouts = [(restaurant, restaurant.TABLE, kind, restaurant.SET_OUTS[kind](7).pieces, top)
             for kind, top in (("set_table", ct.TABLE_H), ("set_table_pass", ct.PASS_H),
                               ("set_table_shelf", ct.SHELF_H))]
  setouts.append((store, store.SHELF, "stock_shelf", ct.stock_set_out(7).products, st.CART_TOP))
  # ...and the shelf stocked from the loading zone's cart (#761), its cart
  # stood there by its kind
  setouts.append((store, store.SHELF, "stock_shelf_far", ct.loading_set_out(7).products,
                  st.CART_TOP))
  for area, target, kind, where, top in setouts:
    area.set_out(model, data, target, 7, kind=kind)
    step(1)
    assert not any(asleep(p) for p in where), (kind, "set out, woken")
    step(750)
    for p, (x, y, _) in where.items():
      at = data.xpos[body[p]]
      assert np.hypot(at[0] - x, at[1] - y) < 0.01 and abs(at[2] - top) < 0.004, (kind, p, at)
      assert model.body_gravcomp[body[p]] == 0.0, (kind, p, "its weight on")
    stays(where, kind)
    area.put_away(model, data, target)
    step(750)
    for p in where:
      assert np.linalg.norm(data.xpos[body[p]] - park[p]) < 0.002, (kind, p, "still where it parks")
      assert model.body_gravcomp[body[p]] > 0.0, (kind, p, "held")
    stays(where, f"{kind}, put away")
    assert area.away(model, data, target), kind
  step(2 * mujoco.mjMINAWAKE)
  assert all(asleep(b) for b in free), "put away again, asleep again"


def test_a_plate_at_rest_sleeps_on_every_top_a_place_lays_it_and_in_the_tray(monkeypatch):
  """A plate at rest costs nothing (#758's call 9): its floor and its 16
  wall boxes each rest on what it rests on, 69 contacts and 276 rows while
  it is awake, but it sleeps, and a sleeping tree's contacts with what never
  moves are not made. Set out on the table, the pass's top and the kitchen
  shelf's board, and laid in a table cleared's tray -- alone, and two
  stacked, the upper turned half a wall's pitch and shifted 3 mm, as a hand
  leaves it -- it is asleep within 0.5 s (0.16-0.17 s measured), and the
  step after, nothing touches it. ⚠ The tray is a mocap body, which MuJoCo
  reads as always awake (`sleeping.update`): a plate in it sleeps all the
  same."""
  from pluggybot.activity import clearing as cl
  from pluggybot.activity import dishware as dw
  from pluggybot.home import restaurant
  from pluggybot.humanoid.world import home_spec
  monkeypatch.setattr(restaurant, "CLEAR_SERVED", True)    # the tray, served or not
  model = home_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  def rests(names: tuple, what: str) -> None:
    ids = [model.body(n).id for n in names]
    trees = model.body_treeid[ids]
    most = 0
    for _ in range(250):
      mujoco.mj_step(model, data)
      bodies = model.geom_bodyid[data.contact.geom[:data.ncon]]
      most = max(most, int(np.isin(bodies, ids).any(axis=1).sum()))
      if (data.tree_asleep[trees] >= 0).all():
        break
    assert (data.tree_asleep[trees] >= 0).all(), (what, f"awake after 0.5 s at rest, {most} contacts")
    assert most > 0, (what, "the premise: it settled on something")
    mujoco.mj_step(model, data)
    bodies = model.geom_bodyid[data.contact.geom[:data.ncon]]
    assert not np.isin(bodies, ids).any(), (what, "asleep, and still touching")

  for kind in ("set_table", "set_table_pass", "set_table_shelf"):
    restaurant.set_out(model, data, restaurant.TABLE, 7, kind=kind)
    rests(("plate",), kind)
    restaurant.put_away(model, data, restaurant.TABLE)
  restaurant.set_out(model, data, restaurant.TABLE, 7, kind="clear_table")
  # the napkin the set-out lays on plate_2 is put away first, or it falls as
  # plate_2 goes to the tray
  dw.park(model, data, {"napkin": tuple(data.xpos[model.body("napkin").id][:2])})
  tray = model.body("tray").mocapid[0]
  x, y, z = data.mocap_pos[tray]
  q = data.mocap_quat[tray]
  yaw, floor = 2.0 * np.arctan2(q[3], q[0]), z + cl.TRAY_FLOOR
  cl.place(model, data, {"plate_2": (x, y, yaw)}, {}, z, heights={"plate_2": floor})
  rests(("plate_2",), "in the tray")
  turned = yaw + np.pi / dw.PLATE_WALLS
  cl.place(model, data, {"plate": (x + 0.003, y, turned)}, {}, z, heights={"plate": floor + dw.PLATE_H})
  rests(("plate", "plate_2"), "two stacked in the tray")
