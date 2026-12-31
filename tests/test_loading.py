"""The shop's shelf stocked from the loading zone (issue #761's stage 1, Ben's
defaults of 11-30): #736's cart standing in the loading zone in front of its
rack, its products set out on it at a draw's places (`counter.
loading_set_out`), each over the label #736's set-out of that draw names; the
rack's pair of tags (85, 86) in the served house since its offering
(`store.LOADING`; Ben's word of 12-07); the kind `stock_shelf_far`, offered
in the house, graded by #736's grader wherever its products began. Each
rule pinned on a stub or a direct call, nothing flown.
Our reference flown as the job is `scripts/solve.py --feature far`'s.
"""

import math
import re

import mujoco
import numpy as np
import pytest

from pluggybot.activity import dishware as dw
from pluggybot.activity import stock as st
from pluggybot.activity.base import ActivitySet
from pluggybot.body import STUB_WORLD, StubBody
from pluggybot.economy.ledger import Ledger
from pluggybot.economy.scoring import default_table
from pluggybot.economy.tasks import KINDS, MAX_DESCRIPTION, Task, TaskBoard
from pluggybot.evaluation import counter as ct
from pluggybot.home import store
from pluggybot.home import world as hw
from pluggybot.lifecycle import HUMANOID_HOME, HubLifecycle, task_producer, world_config
from pluggybot.mind import overseer as ov

FAR = "stock_shelf_far"


class _Mind:
  """A mind as the claim reads one: a library, and nothing that decides."""
  event_map = None
  pending = None
  interrupt_pending = None
  can_escalate = False
  spend = None
  library = object()
  decisions: list = []
  model, backend = "none", "stub"
  reasoning_effort = None


def _world(loading: bool = False, leg=None):
  """The stub's floor with the shop's shelf on it as the house draws it, the
  stock put away (`store.attach`) -- and, `loading`, the rack's tags
  (`store.attach_loading`); `leg`, a robot's part (a box on a free joint 5 cm
  round at (x, y, z)) -- compiled."""
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  name, cx, cy, length, depth, yaw, double = next(s for s in hw.SHELVES if s[0] == store.SHELF)
  body = spec.worldbody.add_body(name=name, pos=[cx, cy, 0.0],
                                 quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
  for s, c, hh in hw.shelf_geoms(length, depth, double):
    body.add_geom(name=f"{name}_{s}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), size=list(hh))
  if leg is not None:
    part = spec.worldbody.add_body(name="leg", pos=list(leg))
    part.add_freejoint()
    part.add_geom(name="leg_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05])
  store.attach(spec, ct.stock_set_out(0))
  if loading:
    store.attach_loading(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data


def _life(tmp_path, loading: bool = False):
  model, data = _world(loading)
  body = StubBody(model, data, grid_bounds=(19.0, -25.0, 28.0, -17.0))
  life = HubLifecycle(model, data, realtime=False, world=HUMANOID_HOME, body=body,
                      battery_wh=world_config(HUMANOID_HOME)["hosting_battery_wh"],
                      tasks=TaskBoard(path=str(tmp_path / "tasks.json")),
                      ledger=Ledger(path=str(tmp_path / "ledger.json")), overseer=_Mind())
  acts = ActivitySet(store.activities(model, data))
  body.step_hooks.append(acts.step_hook(model, data))
  life.activities = acts
  life.tasks.seq = max(life.tasks.seq, 5)
  return life


def _offer(life, kind: str = FAR):
  """A shelf job offered as the cadence offers one (`TaskProducer._build`)."""
  maker = task_producer(life.tasks, HUMANOID_HOME, procedures=True)
  made, secret = maker._build(kind, store.SHELF)
  return life.tasks.offer(kind, store.SHELF, params=made, secret=secret, ttl=3000.0,
                          t=float(life.data.time))


def _at(life, name: str) -> np.ndarray:
  return dw._placed_at(life.model, life.data, life.model.body(name).id)


def _grade(life, task_id: str) -> dict:
  life._done(ov.Decision(action="idle", reason="", done=task_id))
  life.body.run(life._grade_routine())
  return dict(life.tasks.get(task_id).verdict or {})


def _stock(life, slots: dict) -> None:
  """Each product at rest over the label `slots` names, its front 5 cm
  behind the board's edge, facing the aisle."""
  front = {"candle": st.CANDLE_R, "frame": st.PANEL[0]}
  for p, label in slots.items():
    x, y = store.to_world(store.label_along(label), -0.05 - front[p])
    dw._pose(life.model, life.data, life.model.body(p).id,
             (x, y, store.board_top(st.BOARD_OF[label])), dw._yaw_quat(store.facing_in()))
  mujoco.mj_forward(life.model, life.data)


def _in_cart(x: float, y: float, cart: tuple) -> tuple[float, float]:
  """(x, y) in a cart's own frame: along its x (out of what it stands
  before) from its middle, and across."""
  cx, cy, yaw = cart
  rel = np.array([x - cx, y - cy])
  return (float(rel @ np.array([math.cos(yaw), math.sin(yaw)])),
          float(rel @ np.array([-math.sin(yaw), math.cos(yaw)])))


# ---- the set-out ------------------------------------------------------------------------


def test_the_set_out_lays_the_products_on_the_cart_in_the_loading_zone_over_736s_labels():
  """Seeded: each draw's products stand on the cart's top in the loading zone,
  in front of the rack, laid round #736's sources (`STOCK_SOURCES`) off the
  cart's middle and its front edge as #736's are at its own cart; its labels
  and its hidden draw are #736's set-out k's; the robot starts in front of
  the cart's middle facing the rack, as at #736's cart."""
  zone = next(z for z in hw.ZONES if z["name"] == "loading_zone")
  cart = store.loading_cart_place()
  assert cart[2] == pytest.approx(store.facing_rack())
  for k in range(32):
    so = ct.loading_set_out(k)
    assert so == ct.loading_set_out(k)
    assert so.slots == ct.stock_set_out(k).slots and so.load == st.draw(k)
    assert so.cart == cart
    for p, (x, y, yaw) in so.products.items():
      assert zone["min"][0] < x < zone["max"][0] and zone["min"][1] < y < zone["max"][1], (k, p)
      along, across = _in_cart(x, y, cart)
      (s, d), (ds, dd), turn = ct.STOCK_SOURCES[p]
      # ...the cart's x looks into the rack (it is turned as one facing it):
      # its front edge is CART_HALF[0] back along it, the source's `d` in
      assert -along == pytest.approx(st.CART_HALF[0] + d, abs=dd + 1e-9), (k, p)
      assert -across == pytest.approx(s, abs=ds + 1e-9), (k, p, "to the right as one faces it")
      assert abs(math.remainder(yaw - store.facing_rack(), 2 * math.pi)) <= turn + 1e-9
    sx, sy, heading = so.start
    assert heading == pytest.approx(store.facing_rack())
    ahead = ct._stance_ahead()
    soles = np.array([sx + ahead * math.cos(heading), sy + ahead * math.sin(heading)])
    along, across = _in_cart(*soles, cart)
    assert -along == pytest.approx(st.CART_HALF[0] + ct.CART_GAP) and across == pytest.approx(0.0)


def test_its_places_are_draws_of_their_own_never_736s():
  """#736's set-out draws chose its reference, so the far set-out's places
  and turns are a stream of their own (`LOADING_SEED`): no draw lays its
  products as #736's lays the same draw's round its cart."""
  same = 0
  for k in range(32):
    far, near = ct.loading_set_out(k), ct.stock_set_out(k)
    for p in st.PRODUCTS:
      fa = _in_cart(*far.products[p][:2], store.loading_cart_place())
      na = _in_cart(*near.products[p][:2], store.cart_place())
      same += bool(np.allclose(fa, na, atol=1e-9))
  assert same == 0 and ct.LOADING_SEED != ct.STOCK_SEED


def test_an_offer_of_the_far_kind_sets_the_stock_out_on_the_cart_in_the_loading_zone(tmp_path):
  """The far kind's offer (`_set_out_job`, by its kind: `store.set_outs`)
  stands the cart in the loading zone and the products on it at its draw --
  its sentence naming #736's labels of that draw -- and they come to rest
  there, their weight on; a settled job puts the stock away, as #736's."""
  from pluggybot.lifecycle import CHECK_S
  life = _life(tmp_path, loading=True)
  assert store.away(life.model, life.data, store.SHELF), "compiled put away"
  task = _offer(life)
  k = task.secret["draw"]
  so = ct.loading_set_out(k)
  assert f"label {so.slots['candle']}" in task.description
  assert f"label {so.slots['frame']}" in task.description
  cart = life.model.body(st.CART).id
  assert life.data.mocap_pos[life.model.body_mocapid[cart]][:2] == pytest.approx(so.cart[:2])
  life.body.run(life.body.hold_routine(1.0))
  for p, (x, y, _) in so.products.items():
    at = _at(life, p)
    assert at[:2] == pytest.approx((x, y), abs=0.005) and at[2] == pytest.approx(st.CART_TOP,
                                                                                abs=0.004), p
    assert life.model.body_gravcomp[life.model.body(p).id] == 0.0, p
  assert life._claim_task(task.id)
  from pluggybot.economy.scoring import evaluate
  life.tasks.resolve(task.id, evaluate(FAR, {}), t=float(life.data.time))
  life.data.time = max(float(life.data.time), life._next_task_check) + CHECK_S
  life._task_step()
  assert store.away(life.model, life.data, store.SHELF), "settled, put away"


def test_an_offer_of_the_far_kind_in_a_house_without_the_loading_zone_is_said_and_sets_nothing(
    tmp_path):
  """The far kind offered where the world has the stock but not the rack's
  tags (`store.LOADING` False: a world built without them) is said, and
  nothing is set out -- never the cart stood in the loading zone by no tag,
  a paid job no `find` can begin (the code review of #761's offering) --
  where #736's kind is set out as ever."""
  life = _life(tmp_path)
  assert store.present(life.model) and not store.loading_present(life.model)
  said = []
  life.say_hooks.append(lambda t, msg, *a: said.append(msg))
  task = _offer(life)
  life._set_out_job(task)
  assert f"TASK {task.id}: this world has nothing at the {store.SHELF} to set out for {FAR}" \
    in said, said
  assert store.away(life.model, life.data, store.SHELF)
  assert store.sets_out(life.model, "stock_shelf") and not store.sets_out(life.model, FAR)


def test_the_far_kind_is_graded_as_the_shelf_wherever_its_products_began(tmp_path):
  """#736's grader, unchanged, with this one more pin: stocked over its
  draw's labels, a job whose products were set out in the loading zone is
  judged as one set out at the shelf -- the same verdict on the same
  numbers -- each paid its own row; left on the cart, it is not
  stocked."""
  verdicts = {}
  for kind in ("stock_shelf", FAR):
    life = _life(tmp_path / kind, loading=True)
    task = _offer(life, kind)
    assert life._claim_task(task.id)
    _stock(life, ct.stock_set_out(task.secret["draw"]).slots)
    verdicts[kind] = _grade(life, task.id)
  near, far = verdicts["stock_shelf"], verdicts[FAR]
  assert near["ok"] and far["ok"], (near["reason"], far["reason"])
  # ...each in its own job's time
  for kind, v in verdicts.items():
    assert v["metrics"].pop("limitS") == 60 * KINDS[kind].minutes, kind
  assert far["metrics"] == near["metrics"]
  for kind, v in verdicts.items():
    assert v["points"] == default_table()[kind].base > 0, kind
  assert far["points"] > near["points"], "paid for its longer time"
  life = _life(tmp_path / "left", loading=True)
  task = _offer(life)
  assert life._claim_task(task.id)
  verdict = _grade(life, task.id)
  assert not verdict["ok"]
  for p, label in ct.loading_set_out(task.secret["draw"]).slots.items():
    assert re.search(rf"the {p} ended \d+ cm (right|left) of label {label}", verdict["reason"])


# ---- the served house, and the rack's tags ------------------------------------------


def test_the_loading_zones_tags_are_in_the_served_house_a_pair_on_the_racks_back(monkeypatch):
  """Offered (Ben's word of 12-07), the served house puts the rack's tags
  up (`store.LOADING`): the pair on the rack's back between its two highest
  boards at the areas' height, each in the place memory and in `find`'s
  list, one fixture -- one list and not the other is a find that can never
  succeed. `LOADING` False is the house before it: neither tag, in no
  list, and no offer of the far kind set out (`store.sets_out`)."""
  from pluggybot.home.areas import NEW_TAG_Z
  from pluggybot.humanoid.places import place_tags
  from pluggybot.lifecycle import world_facts
  from pluggybot.perception.tags import LOADING_TAG_IDS, TAG_SIZES, AREA_TAG_SIZE
  from pluggybot.robot import world_spec
  assert store.LOADING is True
  with monkeypatch.context() as before:
    before.setattr(store, "LOADING", False)
    unserved = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
    assert not store.loading_present(unserved)
    assert not set(LOADING_TAG_IDS) & set(place_tags(unserved)[0])
    assert not set(LOADING_TAG_IDS) & set(world_config(HUMANOID_HOME)["places"])
    assert not any(b.startswith("loading_tag") for b in (unserved.body(i).name
                                                         for i in range(unserved.nbody)))
    assert store.sets_out(unserved, "stock_shelf") and not store.sets_out(unserved, FAR)
  model = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
  assert store.loading_present(model) and store.sets_out(model, FAR)
  assert set(LOADING_TAG_IDS) <= set(world_config(HUMANOID_HOME)["places"])
  ids, fixtures = place_tags(model)
  assert set(LOADING_TAG_IDS) <= set(ids)
  assert set(LOADING_TAG_IDS) <= set(world_facts(HUMANOID_HOME).places)
  assert any(set(f.layout) == set(LOADING_TAG_IDS) for f in fixtures)
  assert all(TAG_SIZES[t] == AREA_TAG_SIZE for t in LOADING_TAG_IDS)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  boards = [store.home.SHELF_BOARDS_Z[i] + store.home.SHELF_T / 2 for i in (2, 3)]
  (left, *_), (right, *_) = store.loading_tags()
  for tag in (left, right):
    at = data.xpos[model.body(f"loading_tag{tag}").id]
    assert at[2] == pytest.approx(NEW_TAG_Z) and boards[0] < at[2] < boards[1] - store.home.SHELF_T
    rel = np.array(at[:2]) - store.rack_axes()[0]
    assert float(rel @ store.rack_axes()[1]) == pytest.approx(-store.RACK_DEPTH + store.home.SHELF_T
                                                              + 0.002), "on the rack's back"
  sl = (np.array(data.xpos[model.body(f"loading_tag{left}").id][:2]) - store.rack_axes()[0]) \
    @ store.rack_axes()[2]
  sr = (np.array(data.xpos[model.body(f"loading_tag{right}").id][:2]) - store.rack_axes()[0]) \
    @ store.rack_axes()[2]
  assert sl < store.LOADING_AT < sr, "85 on the left and 86 on the right, either side of the cart"


def test_a_loading_set_outs_own_world_has_the_racks_tags_and_a_shelf_set_outs_none():
  """A set-out's own world (`counter.world`, `model_of`: the house's file and
  what the set-out attaches) carries what its cart's work is placed by: the
  loading zone's the rack's tags, which the far reference walks off (#761's
  review), and #736's none, its house as before."""
  assert store.loading_present(ct.model_of(ct.loading_set_out(0)))
  assert not store.loading_present(ct.model_of(ct.stock_set_out(0)))


def test_a_robot_standing_where_the_loading_zones_cart_goes_is_in_the_way_where_a_house_has_it():
  """The cart is a mocap box an offer sets down on the floor: a part of a
  robot within `CLEAR_M` of where it goes keeps the offer off -- the loading
  zone's cart too, in a house that has the loading zone (`loading_present`):
  asked before a kind is picked, every kind's cart at once. A house without
  it is asked of #736's cart alone."""
  x, y, _ = store.loading_cart_place()
  for loading, expected in ((True, True), (False, False)):
    model, data = _world(loading, leg=(x, y, 0.4))
    assert store.in_the_way(model, data, store.SHELF, {model.geom("leg_geom").id}) is expected
  far = (x, y + 3.0, 0.4)
  model, data = _world(True, leg=far)
  assert not store.in_the_way(model, data, store.SHELF, {model.geom("leg_geom").id})


def test_the_far_kind_is_offered_in_the_house_alone_and_its_sentence_fits_every_draw():
  """Ben's word of 12-07: the house's cadence names the far kind and the
  default's does not, its row paid as the table's are for their time (90 a
  16 minutes, rounded) and shown where it is offered; its sentence --
  #761's draft, its labels filled -- fits a description's cap at a 7-digit
  clock for any draw, names no position, and is graded by #736's
  grader."""
  from pluggybot.economy.cadence import default_cadence
  from pluggybot.economy.scoring import EVALUATORS, SAMPLERS
  from pluggybot.economy.tasks import HAND_JOBS
  from pluggybot.challenge import shelf
  assert FAR in default_cadence(HUMANOID_HOME).kinds and FAR in ov.world_kinds(HUMANOID_HOME)
  assert FAR not in default_cadence("").kinds
  assert default_table()[FAR].base == round(90 * KINDS[FAR].minutes / 16) == 248
  assert default_table()[FAR].shown is False
  assert HAND_JOBS[FAR] == "shelf" and KINDS[FAR].target_kind == "shelf"
  assert EVALUATORS[FAR] is shelf.eval_shelf and SAMPLERS[FAR] is shelf.sample_shelf
  for k in range(64):
    t = Task.create(FAR, store.SHELF, "t_1", params=store.labels(k), t=9_999_999.0)
    assert len(t.description) <= MAX_DESCRIPTION and t.description.endswith("procedure.")
    assert not re.search(r"-?\d+\.\d+\s*,\s*-?\d+\.\d+", t.description)


def test_its_directions_say_where_its_offer_sets_the_stock_out():
  """#723's rule for the far kind's own directions (`places.json`'s
  `byKind`): the shelf's, then the rack through the staff door on your
  right with 85 on the left and 86 on the right as you face them, and the
  products on a cart in front of it -- each true of the drawing and of every
  draw's set-out, so the words move with them. #736's kind keeps the
  area's own."""
  from pluggybot.home import places as addresses
  area = addresses.load()["areas"][store.SHELF]
  words = area["byKind"][FAR]["directions"]
  assert addresses.area(store.SHELF, "stock_shelf")["directions"] == area["directions"]
  assert addresses.area(store.SHELF, FAR)["directions"] == words
  assert ("Through the staff door, a rack stands along the loading zone's wall on your right, "
          "with a pair of tags on its back between its two highest boards: tag 85 on the left "
          "and tag 86 on the right as you face them") in words
  assert "set out on a cart standing in front of the rack" in words
  # ...the rack on the right of one coming through the staff door, into the
  # loading zone (east): its front faces back north, across that way
  door_y = sum(hw.DOOR_LOADING_Y) / 2
  through = np.array([1.0, 0.0])
  right_of = np.array([through[1], -through[0]])
  assert float((np.array(store.RACK_XY) - (hw.BACK_X, door_y)) @ right_of) > 0, "on your right"
  assert store.RACK_YAW == 0.0 and hw.MALL_Y[0] < store.RACK_XY[1] < door_y, "along its wall"
  # ...and the staff door just past the shelf's left end as you face it
  shelf_left = store.to_world(-store.SHELF_LEN / 2, 0.0)
  assert hw.DOOR_LOADING_Y[0] > shelf_left[1] and hw.DOOR_LOADING_Y[0] - shelf_left[1] < 1.0
  assert "just past that shelf's left end as you face it" in words
  for k in range(64):
    for p, (x, y, _) in ct.loading_set_out(k).products.items():
      along, across = _in_cart(x, y, store.loading_cart_place())
      assert abs(along) < st.CART_HALF[0] and abs(across) < st.CART_HALF[1], (k, p, "on it")


def test_the_far_reference_is_a_library_the_served_language_takes(monkeypatch):
  """Our reference: the procedures its runs call and its two runs compile
  against the served language in one library, in a house that has the
  loading zone -- each source inside the language's cap -- and only the
  runs are runnable alone. Its trips are #736's own `one` but its carry, a
  walk, and its trip back cut: the pick and the set-down as #736's, but the
  frame gripped `FAR_FRAME_UP` above its middle (round 1)."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check
  from pluggybot.lifecycle import world_facts
  from pluggybot.procedure import lang
  from pluggybot.procedure import library as lib
  monkeypatch.setattr(store, "LOADING", True)
  library = lib.Library(world_facts(HUMANOID_HOME))
  helpers, runs = solutions.LIBRARY[FAR], solutions.PROCEDURES[FAR]
  for source in (*helpers, *(r % {"candle": 80, "frame": 84} if "%(" in r else r for r in runs)):
    assert len(source) <= lang.MAX_SOURCE_CHARS
    library.define(solutions._def_name(source), source)
  assert all(e.valid for e in library.entries.values())
  assert set(library.runnable()) == {"to_cart", "stock"}
  near, side, one = helpers
  shelf = hands_check.SHELF
  assert near == shelf[shelf.index("def near(t,w,yt,o):"):].replace(
    "d=o;b=0;q=1", f"d=o*(w>0.4);b={solutions.FAR_LABEL_AHEAD:g}*(w>0.4)*(o<0.01)"
    f"-{solutions.FAR_UNREAD_BACK:g}*(w<0.4);q=1").replace(";q=0\n", ";q=0;o=0.08\n"), \
    "#736's, a pick's unread tag stepping back and a label's ahead until it is read"
  from pluggybot.humanoid import body as hb
  assert solutions.FAR_UNREAD_BACK >= hb.STEP_SHORT_M, "a step back the walker takes, never one it may not"
  for beside, at in hands_check.SET_DOWN_AIM:
    assert shelf.count(at) == 1 and beside not in shelf.replace(at, ""), beside
    shelf = shelf.replace(at, beside)  # ...the far shelf's set-down aimed beside its label, as it was flown (#837)
  assert one.count("w=ly-r-0.01-0.01*(i*lab<82)+tz+") == 1 and "reach.turn" not in one, \
    "written out: the program is made with `SET_DOWN_AIM` too, and a wrong number there would pass"
  before, now = hands_check.SIDE_BACK
  assert now in shelf and before not in shelf and "step(-0.08,0)" not in side
  assert side.endswith("\n\n") and side[:-1].replace(before, now) in shelf, \
    "#736's own side but for its blank line, without the step back it was never flown with (#837)"
  ours = shelf[shelf.index("def one(lab,i):"):shelf.index("  side(my-0.87")]
  grip = 'gz=read("spot.z")-0.035*i;'
  assert ours.count(grip) == 1 and solutions.FAR_FRAME_UP > 0
  stand = "near(t,0.34*i,"
  assert ours.count(stand) == 1 and 0.34 < solutions.FAR_CANDLE_AHEAD < 0.4
  ours = ours.replace(stand, f"near(t,{solutions.FAR_CANDLE_AHEAD:g}*i,")
  carry = "  tz=0.035*(lab>81)\n"
  assert ours.count(carry) == 1 and solutions.FAR_OFF_CART >= hb.STEP_SHORT_M
  assert one.startswith(ours.replace("def one(lab,i):", "def one(lab,i,bx,by):").replace(
    grip, f'gz=read("spot.z")-0.035*i+{solutions.FAR_FRAME_UP:g}*(1-i);').replace(
    carry, f"  if i>0:\n    if not step(-{solutions.FAR_OFF_CART:g},0):pass\n{carry}"))
  rest = shelf[shelf.index("  near(tl,0.5,0.23-tz,0.08)\n"):shelf.index("  if i<1:\n    a=0")]
  aim = "+tz;w=w+(0.19-w)"
  assert rest.count(aim) == 1 and solutions.FAR_ALONG[0] > solutions.FAR_ALONG[1] > 0
  for old, new in (('  if not reach("left",x-0.17-', '  hd=read("stance.heading")\n  if not reach("left",x-0.17-'),
                   ('  pull("left",0,0,-1,6,0.1,give=0)\n',
                    solutions.FAR_TURNED + '  pull("left",0,0,-1,6,0.1,give=0)\n')):
    assert rest.count(old) == 1
    rest = rest.replace(old, new)
  first = "  near(tl,0.5,0.23-tz,0.08)\n"
  rest = rest.replace(first, "  near(tl,0.5,0.23-tz,0)\n", 1)
  assert one.endswith(rest.replace(aim, f"+tz+{solutions.FAR_ALONG[0]:g}*(1-i)"
                                        f"+{solutions.FAR_ALONG[1]:g}*i;w=w+(0.19-w)")), "#736's set-down, aimed left and made good for the feet's turn"


def _calls(source: str) -> list[tuple[str, list]]:
  """A source's calls in the order they are written: each verb's or def's name
  and its arguments' text."""
  import ast
  out = []
  for node in ast.walk(ast.parse(source)):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
      out.append(((node.lineno, node.col_offset), node.func.id, [ast.unparse(x) for x in node.args]))
  return [(name, args) for _, name, args in sorted(out)]


def test_the_carried_walk_goes_round_the_shelfs_corner_and_stops_where_a_label_reads():
  """R1's carried walks turned into the aisle round the shelf's north-west
  corner, the carried hand on the inside of the turn: the walk goes first to
  `FAR_PAST` west of the staff door's middle, then to its label's standoff
  `FAR_OUT` out of the shelf's front -- whence an upper label's tag lies
  inside the colour camera's picture, which 0.9 m out it sat at the edge of."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  terms = solutions._far_terms()
  _, bx, by, _ = store.loading_tags()[0]
  walks = [args for name, args in _calls(solutions.FAR_LIBRARY[2]) if name == "drive_to"]
  assert len(walks) == 2, walks
  past, label = walks
  assert past[:2] == [f"bx + {terms['px']}", f"by + {terms['py']}"]
  assert (bx + terms["px"], by + terms["py"]) == pytest.approx(
    (hw.BACK_X - solutions.FAR_PAST, sum(hw.DOOR_LOADING_Y) / 2))
  corner = store.to_world(-store.SHELF_LEN / 2, 0.0)
  assert hw.BACK_X - solutions.FAR_PAST < corner[0] - 0.5, "clear of the corner, west of it"
  assert label[0] == f"bx + {terms['lx']}"
  soles = bx + terms["lx"] + ct._stance_ahead()
  assert store.to_world(0.0, 0.0)[0] - soles == pytest.approx(solutions.FAR_OUT, abs=1e-3)
  # ...the colour camera (1.26 m up, its picture's top 19 deg below level): an
  # upper label's tag inside it, from FAR_OUT, by 2 deg at the least
  tag_z = store.board_top(2) - 0.025
  assert math.degrees(math.atan2(1.259 - tag_z, solutions.FAR_OUT - 0.045)) > 21.0


def test_the_carried_walk_steps_between_labels_along_the_shelf_as_it_is_laid():
  """The carried walk's goal for a label is the first label's standoff and
  0.25 m a slot along world -y, the upper board's 3.5 cm along +y
  (`by+ly-0.25*k+tz`), where #736's `one` sidesteps along the robot's own
  side: the same only while the shelf is laid as it is, its right world -y,
  so one facing it faces east (`face(0)`). A shelf turned or moved to another
  wall fails here first: its walks would go 0.25 m a slot the wrong way
  (#761's review)."""
  from pluggybot.challenge import solutions
  _, _, right = store.axes()
  assert tuple(right) == pytest.approx((0.0, -1.0), abs=1e-12)
  assert store.facing_in() == pytest.approx(0.0, abs=1e-12)
  assert [store.label_along(79 + k) - store.label_along(79) for k in range(3)] == \
    pytest.approx([0.0, 0.25, 0.5])
  walks = [args for name, args in _calls(solutions.FAR_LIBRARY[2]) if name == "drive_to"]
  assert walks[-1][1].endswith("- 0.25 * k + tz"), walks[-1]


def test_the_walk_back_brings_the_candle_across_before_its_pick():
  """The walk back goes to where tag 85's found place puts the cart, which
  was 0.25-0.5 m off (R1): one step to the candle was refused past its
  0.5 m, so #736's own `side` brings it across first, then a step in, and
  only then the candle's `one`."""
  from pluggybot.challenge import solutions
  calls = [name for name, _ in _calls(solutions.FAR[1] % {"candle": 80, "frame": 84})]
  i = calls.index("face")
  assert calls[i:] == ["face", "spot", "side", "read", "spot", "step", "read", "read", "one"], calls[i:]
