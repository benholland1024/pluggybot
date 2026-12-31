"""A checkout at the store (#764, stage 1): the scanner read as the part reads
(`activity.scanner`), the products' codes as data (`stock.codes`), the
register's reading (`register.lines`), the checkout's area in the served
house since its job is offered (`home.checkout`), its set-out and its grader
written first (`challenge.checkout`)."""

import json
import math
import re

import mujoco
import numpy as np
import pytest

from pluggybot.activity import scanner as sc
from pluggybot.activity import stock
from pluggybot.challenge import checkout as gc
from pluggybot.home import checkout
from pluggybot.perception.tags import BAG_TAG_IDS


# ---- the scanner, on a bare world -------------------------------------------------

def _bare():
  """A counter, the scanner on it looking +x, the candle and the frame
  floating (no gravity: each stays where it is put), and a box to hide a code
  with."""
  spec = mujoco.MjSpec()
  spec.option.gravity = [0, 0, 0]
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
  counter = spec.worldbody.add_body(name="counter", pos=[0, 0, 0.45])
  counter.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.9, 0.45])
  sc.attach_scanner(spec, (0.1, 0.0), 0.0, 0.9)
  stock.attach_candle(spec, (3.0, 0.3), 0.0, 1.0, 0.35, 0.7, tags=False, name="cc")
  stock.attach_frame(spec, (3.0, -0.3), 0.0, 1.0, 0.3, 0.7, tags=False, name="cf")
  hider = spec.worldbody.add_body(name="hider", pos=[3.0, 2.0, 1.0], mocap=True)
  hider.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.005, 0.03, 0.03])
  m = spec.compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  return m, d, sc.Scanner(m, d, {"cc": "candle", "cf": "frame"}, body="checkout_scanner",
                          name="checkout_scanner")


def _put(m, d, name, xyz, yaw=0.0):
  b = m.body(name).id
  q = m.jnt_qposadr[m.body_jntadr[b]]
  d.qpos[q:q + 3] = xyz
  d.qpos[q + 3:q + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def _checks(m, d, s, n):
  for _ in range(n):
    d.time += sc.CHECK_S
    mujoco.mj_forward(m, d)
    s.sense(m, d)


def _candle_at(s, depth, aside=0.0, yaw=0.0):
  """Where the candle stands so that a copy of its code faces the window
  `depth` m out of it (the window looks +x; the copy facing -x is side2 at
  yaw 0)."""
  w = s.window
  return (w[0] + depth + stock.CANDLE_R, w[1] + aside, w[2] - stock.CANDLE_H / 2)


def _frame_at(s, depth, aside=0.0):
  w = s.window
  z = stock.codes("frame")[0].middle[2]
  return (w[0] + depth + stock.PANEL[0], w[1] + aside, w[2] - z)


AWAY = (3.0, 0.0, 1.0)


def test_the_scanner_reads_off_its_parts_sheet():
  """The DS9308-SR's sheet (#764's stage 0): 52 x 33 deg, a 13 mil UPC-A
  out to 22.4 cm, skew and pitch +-60 deg, the same symbol again after 0.5 s
  out of view, a different one 0.1 s after the last."""
  assert (sc.HFOV_DEG, sc.VFOV_DEG, sc.FAR_M, sc.SKEW_DEG) == (52.0, 33.0, 0.224, 60.0)
  assert (sc.SAME_S, sc.DIFFERENT_S) == (0.5, 0.1)
  assert sc.BOX == (0.083, 0.086, 0.145)


def test_a_code_held_still_before_the_window_is_read_once():
  m, d, s = _bare()
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 60)
  assert s.lines == 1 and s.log[0]["product"] == "cc" and s.flags == {"lines": 1}
  assert abs(s.log[0]["depthM"] - 0.12) < 1e-6 and s.log[0]["turnDeg"] < 1.0


def test_a_code_is_read_only_after_two_checks():
  m, d, s = _bare()
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 1)
  assert s.lines == 0
  _checks(m, d, s, 1)
  assert s.lines == 1


@pytest.mark.parametrize("why, where", [("too far", (0.25, 0.0)), ("out of the field", (0.12, 0.10))])
def test_a_code_out_of_the_part_s_reach_or_field_is_not_read(why, where):
  m, d, s = _bare()
  _put(m, d, "cf", _frame_at(s, *where), )
  d.qpos[m.jnt_qposadr[m.body_jntadr[m.body("cf").id]] + 3:][:4] = [0, 0, 0, 1]   # its back toward the window
  _checks(m, d, s, 30)
  assert s.lines == 0
  assert s.judge(m, d, "cf", stock.codes("frame")[0])[1] == why


def test_a_code_facing_away_is_not_read():
  m, d, s = _bare()
  _put(m, d, "cf", _frame_at(s, 0.12), yaw=0.0)     # its back looks away from the window
  _checks(m, d, s, 30)
  assert s.lines == 0
  assert s.judge(m, d, "cf", stock.codes("frame")[0])[1] == "turned away"
  _put(m, d, "cf", _frame_at(s, 0.12), yaw=math.pi)
  _checks(m, d, s, 30)
  assert s.lines == 1


def test_a_code_hidden_by_something_in_the_way_is_not_read():
  m, d, s = _bare()
  _put(m, d, "cf", _frame_at(s, 0.12), yaw=math.pi)
  w = s.window
  d.mocap_pos[m.body("hider").mocapid[0]] = [w[0] + 0.06, w[1], w[2]]
  _checks(m, d, s, 30)
  assert s.lines == 0
  assert s.judge(m, d, "cf", stock.codes("frame")[0])[1] == "hidden"


def test_a_code_back_after_half_a_second_out_of_view_is_read_again_and_not_sooner():
  """The part's "timeout between decodes, same symbol": out of view under
  0.5 s and back is one read; 0.5 s or more, a second line."""
  m, d, s = _bare()
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  _put(m, d, "cc", AWAY)
  _checks(m, d, s, 12)                                 # 0.4 s out
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  assert s.lines == 1
  _put(m, d, "cc", AWAY)
  _checks(m, d, s, 17)                                 # 0.57 s out
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  assert s.lines == 2


def test_the_copies_of_a_product_s_code_are_one_symbol():
  """The candle's band prints its code four times: turned in view from one
  copy to the next, it is read once."""
  m, d, s = _bare()
  for k in range(17):
    _put(m, d, "cc", _candle_at(s, 0.12), yaw=k * math.pi / 16)
    _checks(m, d, s, 3)
  assert {r["copy"] for r in s.log} <= {"side1", "side2", "side3"} and s.lines == 1


def test_a_different_symbol_waits_a_tenth_of_a_second_after_the_last():
  m, d, s = _bare()
  _put(m, d, "cc", _candle_at(s, 0.14, aside=0.04))
  _put(m, d, "cf", _frame_at(s, 0.12, aside=-0.04), yaw=math.pi)
  _checks(m, d, s, 30)
  assert s.lines == 2
  assert s.log[1]["t"] - s.log[0]["t"] >= sc.DIFFERENT_S - 1e-9


def test_a_put_away_product_is_never_checked():
  from pluggybot.perception.cull import PARKED_GROUP
  m, d, s = _bare()
  b = m.body("cc").id
  for g in range(int(m.body_geomadr[b]), int(m.body_geomadr[b] + m.body_geomnum[b])):
    m.geom_group[g] = PARKED_GROUP
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  assert s.lines == 0 and s.rays == 0


def test_a_new_sale_begins_at_a_set_out_and_a_sale_rides_a_restart():
  m, d, s = _bare()
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  kept = s.kept_state()
  m2, d2, s2 = _bare()
  s2.restore_kept(kept)
  assert s2.lines == 1 and s2.log == s.log and s2.locked["cc"]
  _put(m2, d2, "cc", _candle_at(s2, 0.12))
  d2.time = d.time
  _checks(m2, d2, s2, 30)
  assert s2.lines == 1                                 # ...still the same read, in view
  s2.renew(m2)
  assert s2.lines == 0 and s2.flags == {"lines": 0}


def test_a_sale_kept_before_its_first_check_is_json_and_checks_at_once_restored():
  m, d, s = _bare()
  text = json.dumps(s.kept_state(), allow_nan=False)  # a renew, no check yet: JSON-ready
  m2, d2, s2 = _bare()
  s2.next_t = 5.0
  s2.restore_kept(json.loads(text))
  assert s2.next_t == -math.inf
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  s2.restore_kept(json.loads(json.dumps(s.kept_state(), allow_nan=False)))
  assert s2.next_t == s.next_t > 0


def test_the_reads_since_count_only_the_attempt():
  m, d, s = _bare()
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  t = float(d.time)
  _put(m, d, "cc", AWAY)
  _checks(m, d, s, 20)
  _put(m, d, "cc", _candle_at(s, 0.12))
  _checks(m, d, s, 30)
  assert len(s.reads()["cc"]) == 2 and len(s.reads(since=t)["cc"]) == 1


# ---- the codes ---------------------------------------------------------------------

def test_the_codes_are_data_on_the_products_faces():
  """A UPC-A at 100 % (37.3 x 25.9 mm), round the candle's side four times at
  its mid-height and on the frame's back over its strut: data, no geom."""
  candle, frame = stock.codes("candle"), stock.codes("frame")
  assert len(candle) == 4 and len(frame) == 1
  for c in candle:
    pts = np.array(c.points)
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 1]), stock.CANDLE_R - stock.CODE_INSET)
    assert abs(pts[:, 2].max() - pts[:, 2].min() - stock.UPC_M[1]) < 1e-9
  pts = np.array(frame[0].points)
  assert np.allclose(pts[:, 0], stock.PANEL[0] - stock.CODE_INSET)
  assert pts[:, 2].max() < 2 * stock.PANEL[2]
  # ...clear over the strut's top
  pos, quat = stock.strut_pose()
  assert pts[:, 2].min() > pos[2] + stock.STRUT[2] * math.cos(stock.STRUT_LEAN) + stock.STRUT[0]


# ---- the register's reading --------------------------------------------------------

class _Act:
  def __init__(self, name, lines):
    self.name, self.lines = name, lines


class _Life:
  def __init__(self, acts):
    self.activities = acts


def test_register_lines_reads_the_checkout_s_sale_and_nothing_else():
  from pluggybot.procedure import axes
  read = axes.SENSORS["register.lines"].read
  assert read(_Life([_Act("shop_shelf", 7), _Act("shop_checkout", 3)])) == 3.0
  # ...a networked store's count, read wherever the robot stands: none only
  # where the world has no checkout
  with pytest.raises(axes.NoReading, match="this world has no register"):
    read(_Life([_Act("shop_shelf", 7)]))
  with pytest.raises(axes.NoReading):
    read(_Life(None))
  assert axes.SENSORS["register.lines"].every_s == sc.CHECK_S


def test_only_a_world_with_a_checkout_reads_the_register(monkeypatch):
  """The served house has the checkout since its job is offered (Ben's word
  of 12-13): its robots read the register and find the checkout's tags;
  a house built without it does neither."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_config, world_facts
  assert checkout.SERVED
  facts = world_facts(HUMANOID_HOME)
  assert "register.lines" in facts.sensors and set(checkout.TAGS) <= set(facts.places)
  monkeypatch.setattr(checkout, "SERVED", False)
  assert "register.lines" not in world_facts(HUMANOID_HOME).sensors
  assert not set(checkout.TAGS) & set(world_config(HUMANOID_HOME)["places"])


def test_the_mat_s_face_up_tag_is_no_place_a_find_may_name():
  """The mat's tag lies face-up on the counter and is put away between jobs:
  no look settles which way a face-up tag faces (`perception.plumb`), so a
  `find` may not name it -- `spot` reads it where it lies (#764's review)."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import steps as st
  facts = world_facts(HUMANOID_HOME)
  assert BAG_TAG_IDS[0] not in facts.places and set(checkout.TAGS) <= set(facts.places)
  [why] = st.check_step(st.VERBS["find"], {"tag": BAG_TAG_IDS[0], "x": 0.0, "y": 0.0}, facts)
  assert why.startswith(f"tag {BAG_TAG_IDS[0]} names no place"), why


# ---- the area: in the served house ----------------------------------------------------

def test_the_served_house_has_the_checkout_and_it_moves_the_geometry(monkeypatch):
  """Offered (Ben's word of 12-13), the checkout is put into the served house
  and its counter is a job's target there; built without it, the house's
  geometry fingerprint differs, so the deploy that brings it drops both
  robots' maps."""
  from pluggybot import continuation
  from pluggybot.home import jobs
  from pluggybot.humanoid.places import place_tags
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  from pluggybot.robot import world_spec
  cfg = world_config(HUMANOID_HOME)
  served = world_spec(cfg["model"]).compile()
  assert checkout.present(served) and jobs.targets()["shop_checkout"] == "checkout"
  # ...a look remembers the counter's and the scanner's tags, never the mat's
  remembered = place_tags(served)[0]
  assert set(checkout.TAGS) <= set(remembered) and BAG_TAG_IDS[0] not in remembered
  monkeypatch.setattr(checkout, "SERVED", False)
  bare = world_spec(cfg["model"]).compile()
  assert not checkout.present(bare) and "shop_checkout" not in jobs.targets()
  assert continuation.fingerprint(served) != continuation.fingerprint(bare)


def test_the_bagging_mat_s_tag_is_in_no_block_another_job_names_or_keeps():
  """The mat's tag is the first of the store's second block (#764's review,
  nit 1; `perception.tags`): at 106 it stood in the block clearing several
  tables keeps from 100 (#758's branches name 100, 102, 104 and 105 and keep
  101 and 103), where in one world one id would be read as two things. Nor
  is it an id a retired body wore (the rover's 0-19, the quadruped's 25-34
  and 47-52), one kept for a round of its own (the lamp's 78, the folded
  napkin's 97) or one another job names."""
  from pluggybot.perception import tags
  named = {i for name, ids in vars(tags).items() if name.endswith("_TAG_IDS") and name != "BAG_TAG_IDS"
           for i in (ids if isinstance(ids, tuple) else [j for v in ids.values() for j in v])}
  kept = {*range(0, 20), *range(25, 35), *range(47, 53), 78, 97, *range(100, 200)}
  mat = set(BAG_TAG_IDS)
  assert mat and not mat & (named | kept), sorted(mat & (named | kept))
  assert {tags.TAG_SIZES[i] for i in mat} == {tags.MAT_TAG_SIZE}


def test_the_checkout_s_items_wear_ids_no_other_job_or_area_names_or_keeps():
  """The checkout's candle and frame wear ids of their own (#764's review,
  F5; tags of their own first, the loop's default on #764): with the shelf's
  stock's 76 and 77, a look beside a stocking job's set-out could not tell
  the two jobs' candles or frames apart. Neither is another's id nor one kept
  (the mat's test above), and each is as large as the stock's it stands in
  for, worn on the same face."""
  from pluggybot.perception import tags
  named = {i for name, ids in vars(tags).items() if name.endswith("_TAG_IDS") and name != "ITEM_TAG_IDS"
           for i in (ids if isinstance(ids, tuple) else [j for v in ids.values() for j in v])}
  kept = {*range(0, 20), *range(25, 35), *range(47, 53), 78, 97, *range(100, 200)}
  items = set(tags.ITEM_TAG_IDS)
  assert len(items) == len(stock.PRODUCTS) and not items & (named | kept), sorted(items & (named | kept))
  assert [tags.TAG_SIZES[i] for i in tags.ITEM_TAG_IDS] == [
    tags.TAG_SIZES[stock.TAG_OF[p]] for p in stock.PRODUCTS]
  assert checkout.TAG_OF == {f"checkout_{p}": i for p, i in zip(stock.PRODUCTS, tags.ITEM_TAG_IDS)}


def test_the_checkout_reference_takes_each_item_by_its_own_tag():
  """The run asks for the candle (`item`'s i=1) and then the frame (i=0) by
  the ids they wear, never the shelf's stock's."""
  from pluggybot.challenge import solutions
  from pluggybot.perception import tags
  run = solutions.CHECKOUT[1]
  assert re.findall(r"item\((\d+),(\d)\)", run) == [
    (str(tags.ITEM_TAG_IDS[stock.PRODUCTS.index(p)]), str(int(p == "candle"))) for p in ("candle", "frame")]


@pytest.fixture(scope="module")
def house():
  """The served house, the checkout in it, its activities."""
  from pluggybot.lifecycle import HUMANOID_HOME, home_activities, world_config
  from pluggybot.robot import world_spec
  assert checkout.SERVED
  m = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  acts = home_activities(m, d)
  return m, d, next(a for a in acts if a.name == checkout.COUNTER)


def test_each_tag_the_checkout_s_items_or_the_shelf_s_stock_wear_is_worn_by_one_of_them(house):
  """In the house with both put in, each item's film is its own id's and the
  shelf's stock keeps 76 and 77: no id is worn by two of them."""
  m, _, _ = house
  worn = {}
  for g in np.flatnonzero(m.geom_matid >= 0):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, int(m.geom_matid[g]))
    if name.startswith("tagmat"):
      worn.setdefault(int(name[len("tagmat"):]), set()).add(
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])))
  assert {i: worn.get(i) for i in (76, 77, 201, 202)} == {
    76: {"candle"}, 77: {"frame"}, 201: {"checkout_candle"}, 202: {"checkout_frame"}}


def test_no_set_out_reads_anything_where_its_products_wait_or_rest(house):
  """The grader cannot tell a presentation from a product passed through the
  window's field, so nothing waits or goes where the scanner reads: every
  set-out's products at rest, and each on the mat's middle, read nothing."""
  m, d, s = house
  for k in range(8):
    checkout.set_out(m, d, checkout.COUNTER, k)
    s.renew(m)
    for _ in range(int(1.0 / m.opt.timestep)):
      mujoco.mj_step(m, d)
      s.sense(m, d)
    assert s.lines == 0, k
  mx, my = checkout.to_world(*checkout.MAT_AT)
  for name in checkout.PRODUCTS:
    b = m.body(name).id
    q = m.jnt_qposadr[m.body_jntadr[b]]
    d.qpos[q:q + 3] = [mx, my, checkout.TOP]
    for yaw in np.linspace(0, 2 * math.pi, 9):
      d.qpos[q + 3:q + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
      mujoco.mj_forward(m, d)
      for copy in stock.codes(checkout.PRODUCTS[name]):
        assert not s.judge(m, d, name, copy)[0], (name, yaw)
    d.qpos[q:q + 3] = [0, 0, -5]
  checkout.put_away(m, d, checkout.COUNTER)


def test_the_checkout_s_products_are_put_away_held_and_set_out_live(house):
  """Put away they are held under the floor -- a redraw recomputes the
  world's constants through `dishware.set_const`, which counts their hold --
  and set out they rest on the counter."""
  m, d, _ = house
  checkout.set_out(m, d, checkout.COUNTER, 3)
  checkout.put_away(m, d, checkout.COUNTER)
  for _ in range(int(1.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
  assert checkout.away(m, d, checkout.COUNTER)
  checkout.set_out(m, d, checkout.COUNTER, 3)
  for _ in range(int(0.5 / m.opt.timestep)):
    mujoco.mj_step(m, d)
  for name in checkout.PRODUCTS:
    assert abs(float(d.xpos[m.body(name).id][2]) - checkout.TOP) < 2e-3
  checkout.put_away(m, d, checkout.COUNTER)


def test_the_set_out_is_seeded_on_a_stream_of_its_own():
  from pluggybot.evaluation import counter as ct
  a, b = ct.checkout_set_out(5), ct.checkout_set_out(5)
  assert a == b and a.load == stock.draw(5)
  assert ct.checkout_set_out(6).products != a.products
  for k in range(16):
    so = ct.checkout_set_out(k)
    for name, (x, y, yaw) in so.products.items():
      (ca, cb), (da, db), _ = ct.CHECKOUT_SOURCES[name]
      assert abs((checkout.FACE_X - x) - ca) <= da + 1e-9 and abs((checkout.CY - y) - cb) <= db + 1e-9


def test_the_checkout_job_is_offered_in_the_house_alone_paid_for_its_time_and_the_check_not():
  """Ben's word of 12-13: the house's cadence names `check_out` and the
  default's does not, its row paid as the table's are for their time (90 a
  16 minutes, rounded) and shown where it is offered, the check's row,
  `checkout` -- the practice's -- paying nothing."""
  import json
  from pathlib import Path
  from pluggybot.economy import scoring, tasks
  from pluggybot.economy.cadence import CADENCE_PATH, Cadence
  from pluggybot.lifecycle import HUMANOID_HOME
  from pluggybot.mind.overseer import world_kinds
  rows = json.loads(Path("src/pluggybot/economy/challenges.json").read_text())["tasks"]
  assert rows["checkout"]["base"] == 0 and rows["checkout"].get("bonus", 0) == 0
  assert rows["check_out"]["base"] == round(90 * tasks.KINDS["check_out"].minutes / 16) == 225
  for row in ("checkout", "check_out"):
    assert rows[row]["shown"] is False, row
    assert row in scoring.EVALUATORS and row in scoring.SAMPLERS, row
  assert tasks.HAND_JOBS["check_out"] == "checkout"
  assert scoring.EVALUATORS["check_out"] is scoring.EVALUATORS["checkout"] is gc.eval_checkout
  assert tasks.KINDS["check_out"].target_kind == "checkout" and tasks.KINDS["check_out"].draws
  worlds = json.loads(CADENCE_PATH.read_text())["worlds"]
  assert [w for w in ["", *worlds] if "check_out" in Cadence.load(w, CADENCE_PATH).kinds] \
    == [HUMANOID_HOME]
  assert "check_out" in world_kinds(HUMANOID_HOME) and "checkout" not in world_kinds(HUMANOID_HOME)


def test_the_checkout_is_offered_behind_a_kind_whose_target_is_its_own():
  """The producer keeps its head on a kind passed over for want of its target,
  so the kind behind one waiting on a target other kinds share collects its
  turns: behind the table's last kind the checkout was offered 57.5 times a
  sim day in a model of the producer, 16.5 to 28 behind the chest
  (cadence.json's note)."""
  from collections import Counter
  from pluggybot.economy import tasks
  from pluggybot.economy.cadence import default_cadence
  from pluggybot.lifecycle import HUMANOID_HOME
  kinds = list(default_cadence(HUMANOID_HOME).kinds)
  shares = Counter(tasks.KINDS[k].target_kind for k in kinds)
  before = kinds[kinds.index("check_out") - 1]
  assert shares[tasks.KINDS[before].target_kind] == 1, before


# ---- the grader, written first -------------------------------------------------------

def _good(**over):
  m = {"robotTiltDeg": 3.0, "falls": 0, "touchedDuringHold": [], "holdS": 5.0,
       "elapsedS": 200.0, "limitS": 2400.0, "matHalf": list(checkout.MAT_HALF)}
  for p in checkout.PRODUCTS:
    m[p] = {"reads": [100.0], "liftedM": 0.1, "fastestFreeMS": 0.1, "intoM": 0.0, "leftM": 0.0,
            "aboveM": 0.001, "tiltDeg": 2.0}
  for k, v in over.items():
    if "." in k:
      p, key = k.split(".")
      m[f"checkout_{p}"][key] = v
    else:
      m[k] = v
  return m


def test_a_checkout_done_passes():
  ok, _, reason = gc.eval_checkout(_good())
  assert ok and reason.startswith("checked out")


@pytest.mark.parametrize("over, said", [
  ({"candle.reads": []}, "the candle's code was never read"),
  ({"frame.reads": [10.0, 30.0]}, "the frame's code was read 2 times: each read a line on the sale"),
  ({"candle.fastestFreeMS": 1.2}, "the candle came down at 1.2 m/s"),
  ({"frame.intoM": 0.11}, "the frame ended"),
  ({"candle.leftM": -0.16}, "the candle ended"),
  ({"candle.aboveM": 0.02}, "over the mat's top"),
  ({"frame.tiltDeg": 85.0}, "the frame stands tipped 85"),
  ({"touchedDuringHold": ["left_jaw_a_pad"]}, "still touched it"),
  ({"elapsedS": 2500.0}, "past the 2400 s"),
  ({"holdS": 3.0}, "not the 5 s"),
])
def test_each_criterion_fails_a_checkout_and_says_so(over, said):
  ok, _, reason = gc.eval_checkout(_good(**over))
  assert not ok and said in reason, reason


def test_a_fall_is_said_first_and_a_missing_reading_is_no_pass():
  ok, _, reason = gc.eval_checkout(_good(falls=1, **{"candle.reads": []}))
  assert not ok and reason.startswith("you fell")
  ok, _, reason = gc.eval_checkout(_good(**{"frame.reads": None}))
  assert not ok and reason == "the checkout was never measured"


def test_a_product_inside_the_mat_by_less_than_its_spare_fails():
  half = checkout.MAT_HALF[0]
  ok, _, _ = gc.eval_checkout(_good(**{"candle.intoM": half - gc.SPARE_M + 0.001}))
  assert not ok
  ok, _, _ = gc.eval_checkout(_good(**{"candle.intoM": half - gc.SPARE_M - 0.001}))
  assert ok


def test_the_prompt_carries_the_register_only_where_a_world_has_a_checkout(monkeypatch):
  """What the robots read moves only on purpose (#764's call 3a: a draft
  for Ben): the served prompt, its house having the checkout since its job
  is offered, lists `register.lines`, one sensor line; a world built
  without the checkout lists none."""
  from pluggybot.lifecycle import HUMANOID_HOME
  from pluggybot.mind import overseer as ov
  line = "  register.lines -- "
  served = ov.Menu.for_world(HUMANOID_HOME)
  rule = ov.hands_procedure_rule(served.place_tags, served.register)
  assert served.register and rule.count(line) == 1
  monkeypatch.setattr(checkout, "SERVED", False)
  bare = ov.Menu.for_world(HUMANOID_HOME)
  assert not bare.register
  assert line not in ov.hands_procedure_rule(bare.place_tags, bare.register)


def test_the_checkout_reference_is_a_library_the_served_language_takes(monkeypatch):
  """Our checkout reference compiles against the language a world with the
  checkout speaks (its register, its tags among the places): the procedures
  its runs call, then the walk and the run, each inside the language's cap
  and its nesting (round 3's first smoke: a pick's retry nested five deep
  was refused at its define, the job never begun), only the runs runnable."""
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import lang
  from pluggybot.procedure import library as lib
  monkeypatch.setattr(checkout, "SERVED", True)
  library = lib.Library(world_facts(HUMANOID_HOME))
  helpers, runs = solutions.LIBRARY["check_out"], solutions.PROCEDURES["check_out"]
  for source in (*helpers, *runs):
    assert len(source) <= lang.MAX_SOURCE_CHARS
    library.define(solutions._def_name(source), source)
  assert [solutions._def_name(s) for s in runs] == ["to_checkout", "check_out"]
  assert all(e.valid for e in library.entries.values())
  assert set(library.runnable()) == {"to_checkout", "check_out"}


def test_the_checkout_reference_passes_every_verb_s_arguments_in_their_places():
  """A call's arguments past those the verb's table takes in order would be
  read as the next ones: a carry's turn written after its place reads as its
  speed and stiffness, the call refused before it runs, and a refused carry
  is a test that reads false -- round 4's draft never carried its hand in.
  Every positional argument of every call in our reference stands in its
  verb's own order, and the turn of a `move_hand` is named."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.procedure import steps
  table = {**steps.VERBS, **steps.HANDS_VERBS}
  for source in (*solutions.LIBRARY["check_out"], *solutions.PROCEDURES["check_out"]):
    for node in ast.walk(ast.parse(source)):
      if isinstance(node, ast.Call) and getattr(node.func, "id", "") in table:
        verb = table[node.func.id]
        order = list(verb.args)
        assert len(node.args) <= len(order), (node.func.id, ast.unparse(node))
        if node.func.id == "move_hand":
          assert len(node.args) <= order.index("speed"), ast.unparse(node)


def _set_down_goal(bag):
  """The checkout reference's set-down goal as its line 20 asks it: that
  line's statements (the line before the first `reach`) run in order, from
  the names given; returns every name they leave."""
  import ast
  body = ast.parse(bag).body[0].body
  first = next(n for n in body if isinstance(n, ast.If) and "reach(" in ast.unparse(n.test))
  line = [n for n in body if isinstance(n, ast.Assign) and n.lineno == first.lineno - 1]
  code = compile(ast.Module(body=line, type_ignores=[]), "line 20", "exec")

  def goal(**names):
    exec(code, {}, names)
    return names
  return goal


def test_the_checkout_reference_sets_its_two_products_down_apart_each_outward_of_the_left_shoulder():
  """Both set-downs aimed at the mat's middle, and the frame came down on the
  candle: round 6's B had the candle off the mat or both tipped in 7 runs
  where the frame ended there. Read off our reference's own source, with the
  mat's tag where `near` on it puts it: the candle's aim and the frame's are
  `2 * MAT_SPREAD` apart across the mat, the candle's on its left, each
  `MAT_LEFT` left of the robot's middle: outward of the left shoulder, whose
  arm cannot come inward (set-downs aimed at it or inward stopped short or
  tipped what they held 3 times as often: #764's rounds 16 and 17), and
  short of 0.23 m, from which a third tipped what they held (round 18; the
  reach's half turn round the fingers, #760) -- and the sidestep to the mat
  and the one back to the frame carry the same offset."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  run = next(s for s in solutions.PROCEDURES["check_out"] if s.startswith("def check_out("))

  def assignments(source):
    body = ast.parse(source).body[0].body
    return {n.targets[0].id: n.value for n in ast.walk(ast.Module(body=body, type_ignores=[]))
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
  assigned, at_mat = assignments(item), assignments(bag)
  calls = [n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.Call)]
  to_mat = [c for c in calls if getattr(c.func, "id", "") in ("side", "past")][-1]
  # ...the trip hands the set-down its spread, its grip's offsets and nothing else
  assert [ast.unparse(c) for c in calls if getattr(c.func, "id", "") == "bag"] == ["bag(f, q, r, oz)"]

  def value(node, i, **names):
    scope = {"i": i, "j": 1 - i, "r": 0.0, "ty": 0.0, "read": lambda name: 0.0, **names}
    scope["f"] = eval(compile(ast.Expression(assigned["f"]), "f", "eval"), {}, scope)
    return eval(compile(ast.Expression(node), "expr", "eval"), {}, scope)

  terms = solutions._checkout_terms()
  goal = _set_down_goal(bag)

  def asked(i):
    # ...line 20's goal, its statements run in order, the tag read where the
    # approach stands it and the grip's offsets 0
    f = value(assigned["f"], i)
    tx = terms["mat_ahead"] + terms["frame_back"] * (f < 0)
    return goal(f=f, q=0.0, r=0.0, oz=0.0, tx=tx, ty=value(at_mat["yt"], i), tz=0.0)

  # ...the aim across the mat: the mat's middle is `mat_left` from its tag,
  # so what is left over is the aim off the middle
  aim = {i: asked(i)["w"] - value(at_mat["yt"], i) - terms["mat_left"] for i in (1, 0)}
  # ...apart by both products' half-widths and the 2-6 cm a set-down lands
  # off its aim, each inside the grader's room by as much
  room = checkout.MAT_HALF[1] - gc.SPARE_M
  assert aim[1] - aim[0] >= stock.CANDLE_R + stock.PANEL[1] + 0.05, (
    f"the frame's aim {aim[1] - aim[0]:.3f} m from the candle's across the mat")
  assert room - 0.05 >= aim[1] > 0 > aim[0] >= -(room - 0.05), aim
  assert aim[1] - aim[0] == pytest.approx(2 * solutions.MAT_SPREAD), aim
  for i in (1, 0):
    # ...asked `MAT_LEFT` left of the robot's middle, which the set-down's
    # least left (`CHECKOUT_SETDOWN_LEFT`) leaves as it is
    w = asked(i)["w"]
    assert w == pytest.approx(solutions.MAT_LEFT) and w > solutions.CHECKOUT_SETDOWN_LEFT, i
    assert ct.ITEM_LEFT < w < 0.23, i
    # ...the sidestep from the scanner's stance to the aim's
    assert value(to_mat.args[0], i) == pytest.approx(terms["to_mat"] + aim[i]), i
  back = next(c for c in ast.walk(ast.parse(run)) if isinstance(c, ast.Call)
              and getattr(c.func, "id", "") == "side")
  assert value(back.args[0], 1) == pytest.approx(terms["back"] - aim[1])


def test_the_checkout_reference_asks_each_set_down_no_nearer_and_no_further_right_than_its_least():
  """The set-down's goal is asked at least `CHECKOUT_SETDOWN_AHEAD` ahead of
  the robot and `CHECKOUT_SETDOWN_LEFT` left of it, wherever the mat's tag
  is read, and both of line 21's reaches ask it: nearer or further right, the
  reach's pre-grasp, 8 cm back along the fingers, needed more wrist roll
  than the wrist has, its plan took the arm's other branch, and the held
  product rolled a full turn on the way (d5418264's pods: 85 of 773 held
  frames, every one asked less than 0.43 m ahead; none of the 49 asked
  further). Asked so on the 366 draws of 13400-13799 where it acts (one pod,
  against 002b3108): products bagged 562 -> 639, set-downs turned while held
  75 -> 8, jobs passed 204 -> 265, falls 2 -> 5 (SimNotes). Read off our
  reference's own source: line 20's statements run in order with the tag
  read where the goal would otherwise be."""
  import ast
  from pluggybot.challenge import solutions
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  goal = _set_down_goal(bag)
  terms = solutions._checkout_terms()
  ahead, left = solutions.CHECKOUT_SETDOWN_AHEAD, solutions.CHECKOUT_SETDOWN_LEFT

  def asked(x, w):
    g = goal(f=0.0, q=0.0, r=0.0, oz=0.0, tx=x + terms["mat_back"], ty=w - terms["mat_left"], tz=0.0)
    return g["x"], g["w"]

  assert asked(ahead - 0.04, left - 0.03) == pytest.approx((ahead, left))
  assert asked(ahead - 0.04, left + 0.03) == pytest.approx((ahead, left + 0.03))
  assert asked(ahead + 0.03, left - 0.03) == pytest.approx((ahead + 0.03, left))
  assert asked(ahead + 0.03, left + 0.03) == pytest.approx((ahead + 0.03, left + 0.03))
  # ...the reach asked again asks it too; only the last, nearer one moves in
  reaches = [ast.unparse(c) for c in ast.walk(ast.parse(bag)) if isinstance(c, ast.Call)
             and getattr(c.func, "id", "") == "reach"]
  assert reaches[:2] == ["reach('left', x, w, z, 1, 0, 0, 0, 1, 0)"] * 2, reaches


def _mat_flight(source, seen, tag, *args):
  """Our reference's `source` (the set-down at the mat, or `near`) run with
  `args` on the mat's tag at `tag` (ahead, left, up of the robot), a scripted
  look reading it or not (`seen`, in order; past its end, not), steps going
  60 % of the way asked, each saying how far it went: the verbs in order, and
  where the tag ends."""
  tag, said, verbs, looks = list(tag), {}, [], iter(seen)

  def spot(t):
    ok = next(looks, False)
    verbs.append(("spot", t, ok))
    if ok:
      said.update({"spot.x": tag[0], "spot.y": tag[1], "spot.z": tag[2]})
    return ok

  def step(b, d):
    verbs.append(("step", b, d))
    went = (0.6 * b, 0.6 * d)
    tag[0], tag[1] = tag[0] - went[0], tag[1] - went[1]
    said.update({"step.dx": went[0], "step.dy": went[1], "step.turn": 0.0})
    return True

  def reach(hand, x, y, z, *turn):
    verbs.append(("reach", x, y, z))
    return True
  ns = {"spot": spot, "step": step, "reach": reach, "sqrt": math.sqrt, "cos": math.cos, "sin": math.sin,
        "read": lambda name: 0 if name in ("register.lines",) or name.startswith("left.") else said[name],
        "pull": lambda *a, **kw: True, "move_hand": lambda *a: True, "open_hand": lambda h: True,
        "wait": lambda s: True, "withdraw": lambda h: True}
  exec(compile(source, "procedure", "exec"), ns)
  try:
    ns[source.split("(")[0][4:]](*args)
  except KeyError:
    # ...a reading taken after a bare look that read nothing: in a run that
    # look has ended it
    verbs.append(("ended",))
  return verbs, tag


def test_the_checkout_reference_reckons_the_mat_s_tag_through_a_look_the_frame_hides():
  """At the mat the frame's panel, held up before the left shoulder, hides a
  corner of the mat's tag once a step has brought it near (round 19's probes
  at two draws: a ray from the camera to the tag's near corner met the
  frame, its tag or its panel, 0.70-0.72 of the way there), and `near`
  answered a look that read nothing with a step of nothing and a last look
  that ended the run (round 18: 12 frame trips of 26 ended so; no candle's).
  So the set-down's approach looks as `near` looks and steps as it steps --
  the same verbs, the same arguments, wherever its looks read, and the same
  first four looks wherever none does (its steps then the next test's; `near`
  then looks again a step back, its own test's) -- but where a
  look after one that read reads nothing, the tag's place is reckoned from
  that last look by each step's own report, and the steps and the set-down
  are those the looks would have asked. Read off our reference's own source,
  run on a tag that a scripted look sees or not and steps that go 60 % of the
  way asked, each saying how far it went."""
  from pluggybot.challenge import solutions
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  near = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def near("))
  terms = solutions._checkout_terms()
  f, q, r, oz = -solutions.MAT_SPREAD, 0.004, -0.006, 0.03
  yt = terms["mat_tag_left"] - f
  # ...the frame's stance, its tag `frame_back` farther ahead than the candle's
  ahead = terms["mat_ahead"] + terms["frame_back"]

  def fly(source, seen, *args):
    return _mat_flight(source, seen, (terms["mat_ahead"] + 0.105, yt + 0.04, 0.905), *args)
  # ...every look reads: the base's verbs, and the set-down aimed off the last look
  verbs, tag = fly(bag, [True] * 9, f, q, r, oz)
  based, _ = fly(near, [True] * 9, BAG_TAG_IDS[0], ahead, yt, 0)
  assert [v for v in verbs if v[0] != "reach"] == based
  assert verbs[-1][0] == "reach" and verbs[-1][1:3] == pytest.approx(
    (tag[0] - terms["mat_back"] - q, tag[1] + terms["mat_left"] + f - r))
  # ...none reads: `near`'s first four looks too, its last look the bare one that ends the run
  verbs, _ = fly(bag, [False] * 9, f, q, r, oz)
  based, _ = fly(near, [False] * 9, BAG_TAG_IDS[0], ahead, yt, 0)
  assert [v for v in verbs if v[0] != "step"] == [v for v in based if v[0] != "step"][:4] + [("ended",)]
  # ...the first reads and the panel hides the rest: no step of nothing, the
  # steps those the looks would have asked, and the set-down aimed where the
  # tag truly lies, as the steps reckoned it
  seen, _ = fly(bag, [True] * 9, f, q, r, oz)
  verbs, tag = fly(bag, [True] + [False] * 8, f, q, r, oz)
  assert ("step", 0, 0) not in verbs
  moved, asked = ([v for v in vs if v[0] != "spot"] for vs in (verbs, seen))
  assert [v[0] for v in moved] == [v[0] for v in asked] == ["step", "step", "reach"]
  assert [x for v in moved for x in v[1:]] == pytest.approx([x for v in asked for x in v[1:]])
  assert verbs[-1][0] == "reach" and verbs[-1][1:4] == pytest.approx(
    (tag[0] - terms["mat_back"] - q, tag[1] + terms["mat_left"] + f - r, 0.905 + oz + solutions.CHECKOUT_CLEAR))
  based, _ = fly(near, [True] + [False] * 8, BAG_TAG_IDS[0], ahead, yt, 0)
  assert ("step", 0, 0) in based


def test_the_checkout_reference_looks_again_a_step_back_for_a_mat_tag_none_of_its_looks_has_read():
  """A set-down whose looks read the mat's tag none of the three times stood
  still between them (a step of nothing) and ended the run at the bare look
  after: 12 frame set-downs of 383 on c84cb9c3's draws 13800-14199, none of
  them reading it again from where it stood, which was a median 8 cm nearer
  the mat than the rest's (`CHECKOUT_SPOT_BACK`). So a look that reads
  nothing, where no look before it in the approach has read the tag, is
  answered by a step straight back of `CHECKOUT_SPOT_BACK` before the next
  look, and a look that then reads is answered as before, toward the tag
  where it reads it; a look that reads nothing after one that read is
  answered as before (the test above). Read off our reference's own source,
  run on a tag a scripted look sees or not and steps that go 60 % of the way
  asked, each saying how far it went."""
  from pluggybot.challenge import solutions
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  terms = solutions._checkout_terms()
  q, r, oz = 0.004, -0.006, 0.03
  assert solutions.CHECKOUT_SPOT_BACK == pytest.approx(0.1)
  for f in (solutions.MAT_SPREAD, -solutions.MAT_SPREAD):
    yt = terms["mat_tag_left"] - f
    tag = (terms["mat_ahead"] + 0.105, yt + 0.04, 0.905)
    # ...the first look reads nothing: a step straight back, then the look that reads
    verbs, _ = _mat_flight(bag, [False] + [True] * 8, tag, f, q, r, oz)
    assert [v[0] for v in verbs[:4]] == ["spot", "step", "spot", "step"]
    assert [v[2] for v in verbs[:3:2]] == [False, True]
    assert verbs[1][1:] == pytest.approx((-0.1, 0.0))
    # ...and the step after the look that reads goes toward the tag as that
    # look puts it: the step back's 60 % farther ahead
    ahead = terms["mat_ahead"] + terms["frame_back"] * (f < 0)
    assert verbs[3][1:] == pytest.approx((tag[0] + 0.06 - ahead, tag[1] - yt))
    # ...no look reads: a step back after each, its last look the bare one that ends the run
    verbs, _ = _mat_flight(bag, [False] * 9, tag, f, q, r, oz)
    assert [v for v in verbs if v[0] == "step"] == [("step", pytest.approx(-0.1), 0)] * 3
    assert [v[0] for v in verbs] == ["spot", "step"] * 3 + ["spot", "ended"]


def test_the_checkout_reference_steps_ahead_once_where_the_scanner_s_first_look_reads_nothing():
  """After the sidestep to the scanner the robot stood 0.91-1.02 m from the
  scanner's tag, past the 0.89 m within which its top edge is in the
  picture, and `near` answered a first look that read nothing with a step of
  nothing and two more looks from the same place (SimNotes, "A checkout at
  the store"). So the scanner's `near` steps `WIN_IN`, 0.2 m, ahead the
  first time a look reads nothing, and only then: a look that reads is
  answered as before, the later tries step nothing, and the products' own
  `near` passes nothing and steps as it did. Read off our reference's own
  source, run on a tag a scripted look sees or not."""
  from pluggybot.challenge import solutions
  lib = solutions.LIBRARY["check_out"]
  near = next(s for s in lib if s.startswith("def near("))
  asked = [m.group(1).split(",") for s in lib if not s.startswith("def near(")
           for m in re.finditer(r"\bnear\(([^()]*)\)", s)]
  # ...one call passes a fifth argument: the scanner's, 0.2 m
  assert [a[0] for a in asked if len(a) == 5] == ["89"]
  assert [a[4] for a in asked if len(a) == 5] == ["0.2"] and solutions.WIN_IN == 0.2
  assert [a for a in asked if a[0] != "89"] == [["t"], ["t", "j=3"]]
  xt, yt = (float(x) for x in next(a for a in asked if a[0] == "89")[1:3])

  def fly(seen, *args, at=(0.0, 0.0)):
    said, verbs, looks = {}, [], iter(seen)

    def spot(t):
      ok = next(looks, False)
      verbs.append(("spot", t, ok))
      if ok:
        said.update({"spot.x": args[1] + at[0], "spot.y": args[2] + at[1]})
      return ok

    def step(b, d):
      verbs.append(("step", round(b, 9), round(d, 9)))
      return True
    ns = {"spot": spot, "step": step, "sqrt": math.sqrt,
          "read": lambda name: 0 if name == "register.lines" else said[name]}
    exec(compile(near, "procedure", "exec"), ns)
    ns["near"](*args)
    return verbs

  def steps(verbs):
    return [v for v in verbs if v[0] == "step"]
  # ...no look reads: 0.2 m ahead after the first, nothing after the others, then
  # the last look's step back (the next test's) and the bare look
  verbs = fly([False] * 6, 89, xt, yt, 0, 0.2)
  assert steps(verbs) == [("step", 0.2, 0.0), ("step", 0.0, 0.0), ("step", 0.0, 0.0), ("step", -0.1, 0.0)]
  assert [v[0] for v in verbs] == ["spot", "step"] * 4 + ["spot"] * 2
  # ...the look after that step back reads: in to the scanner's own stance, not the products'
  assert steps(fly([False] * 4 + [True] * 2, 89, xt, yt, 0, 0.2, at=(0.12, 0.05)))[3:] == [
    ("step", -0.1, 0.0), ("step", 0.12, 0.05)]
  # ...the look after the step reads the tag where it is wanted: nothing more
  assert steps(fly([False, True], 89, xt, yt, 0, 0.2, at=(0.01, -0.01))) == [("step", 0.2, 0.0)]
  # ...the first look reads: answered as without the step ahead, toward the tag
  assert steps(fly([True, False, False], 89, xt, yt, 0, 0.2, at=(0.12, 0.05)))[0] == ("step", 0.12, 0.05)
  for at in ((0.12, 0.05), (-0.08, 0.0), (0.0, 0.25), (0.02, 0.01)):
    for seen in ([True] * 4, [True, False, False, False]):
      assert fly(seen, 89, xt, yt, 0, 0.2, at=at) == fly(seen, 89, xt, yt, 0, at=at)
  # ...the products' own near: no step ahead, its sidestep as before
  assert steps(fly([False] * 6, 201)) == [("step", 0.0, 0.1)] * 3 + [("step", -0.1, 0.0)]


def _near(looks, tag, *args, after=(), counted=99):
  """Our checkout reference's `near`, off its own source, asked with `args` to
  stand the robot off a tag at `tag` (ahead, left), read by the looks `looks`
  says (past its end, by every one); each step goes as asked. `after`:
  statements of `item`'s to run instead, `near` theirs to call. The register
  counts a line in step `counted`. Returns the verbs in order, where the tag
  ends and where the last look read it."""
  from pluggybot.challenge import solutions
  near = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def near("))
  tag, said, verbs, looks = list(tag), {}, [], iter(looks)

  def spot(asked):
    ok = next(looks, True)
    verbs.append(("spot", ok))
    if ok:
      said.update({"spot.x": tag[0], "spot.y": tag[1]})
    return ok

  def step(b, d):
    verbs.append(("step", round(b, 9), round(d, 9)))
    tag[0], tag[1] = tag[0] - b, tag[1] - d
    return True
  ns = {"spot": spot, "step": step, "sqrt": math.sqrt, "open_hand": lambda hand: verbs.append(("open_hand",)),
        "read": lambda name: said[name] if name != "register.lines" else int(
          sum(v[0] == "step" for v in verbs) >= counted), "t": 201}
  exec(compile(near, "procedure", "exec"), ns)
  if after:
    exec(compile(after[0], "item", "exec"), {**ns, **after[1]})
  else:
    ns["near"](201, *args)
  return verbs, tag, (said.get("spot.x"), said.get("spot.y"))


def test_the_checkout_reference_s_last_look_unread_is_taken_again_a_step_back():
  """`near`'s steps of a stride's least go up to twice as far as asked, its
  last look then read nothing with the product past the picture's left edge
  (29-34 deg off the robot's heading), and a bare look that reads nothing
  ends the program: 7 of the camera robot's 47 checkouts lost over 286. So
  that look, unread, is answered by a step back of `CHECKOUT_SPOT_BACK`, a
  look, a step in by what it reads and the bare look the caller's readings
  are of; read, it is the last thing `near` does, as before."""
  tried = [True, False, False]                     # ...the loop's three looks
  at = (0.50, 0.33)
  verbs, tag, read = _near([*tried, True], at)
  assert verbs[6:] == [("spot", True)] and read == pytest.approx(tag)
  verbs, tag, read = _near([*tried, False, True, True], at)
  assert [v[:2] if v[0] == "spot" else v[0] for v in verbs[6:]] == [("spot", False), "step", ("spot", True), "step",
                                                                    ("spot", True)]
  assert verbs[7] == ("step", -0.1, 0.0)
  assert tag == pytest.approx([0.44, 0.21]) and read == pytest.approx(tag)      # stood where its caller asked
  verbs, _, _ = _near([*tried, False, False, False], at)       # ...read nowhere: ends on the bare look, one step back
  assert verbs[6:] == [("spot", False), ("step", -0.1, 0.0), ("spot", False), ("spot", False)]
  verbs, _, _ = _near(tried, at, counted=1)                    # ...the code read in the first step: no step after it
  assert [v[0] for v in verbs] == ["spot", "step", "spot"]


def test_the_checkout_reference_s_pick_looks_as_its_approach_s_last_look_does():
  """The pick's own first look is `near`'s last (`near(t,j=3)`): where the
  program turned the robot to a candle too near its middle, `near` left out,
  the turn put the candle past the picture's left edge (32 and 35 deg), and
  that bare look, unread, ended the program (2 of the 47). Read, it is one
  look and no step. Read off `item`'s own source, its statements from the
  approach to the look's first use run on a scripted look."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  loop = next(n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.While)).body
  used = next(k for k, n in enumerate(loop) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "a")
  first = ast.Module(body=loop[1:used], type_ignores=[])        # ...past `n=n+1`

  def fly(m, looks, at):
    return _near(looks, at, after=(first, {"m": m}))
  turned = (0.42, 0.256)
  assert fly(4, [True], turned)[0] == [("open_hand",), ("spot", True)]
  verbs, tag, read = fly(4, [False, True, True], turned)
  assert verbs == [("open_hand",), ("spot", False), ("step", -0.1, 0.0), ("spot", True), ("step", 0.08, 0.046), ("spot", True)]
  assert tag == pytest.approx([0.44, 0.21]) and read == pytest.approx(tag)
  # ...any other try walks up to the product first, then takes that one look
  verbs, _, _ = fly(0, [], (0.50, 0.33))
  assert verbs == [("spot", True), ("step", 0.06, 0.12), ("spot", True), ("open_hand",), ("spot", True)]


def test_the_checkout_reference_stands_the_frame_s_set_down_farther_back_than_the_candle_s():
  """The walk's carry pose holds the frame's bottom only 0.4-1.2 cm over the
  counter's top, and a frame that began its set-down over the top met it:
  the set-down's reach stopped short and its identical retry tipped the
  frame. So the frame's approach aims to stand 2 cm farther back than the
  candle's, and the candle's is where it was. It pins the aim, not where the
  robot ends: a step asked under the least is asked at the least, and the
  approach stops within 3 cm of its aim. Read off our reference's own source,
  on a look at the mat's tag that asks a step longer than the least and steps
  that go all the way asked."""
  from pluggybot.challenge import solutions
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  terms = solutions._checkout_terms()

  def approach(f):
    tag, steps, said = [terms["mat_ahead"] + 0.20, terms["mat_tag_left"] - f, 0.905], [], {}

    def spot(t):
      said.update({"spot.x": tag[0], "spot.y": tag[1], "spot.z": tag[2]})
      return True

    def step(b, d):
      steps.append(b)
      tag[0], tag[1] = tag[0] - b, tag[1] - d
      said.update({"step.dx": b, "step.dy": d, "step.turn": 0.0})
      return True
    ns = {"spot": spot, "step": step, "sqrt": math.sqrt, "cos": math.cos, "sin": math.sin,
          "read": lambda name: 0 if name in ("register.lines",) or name.startswith("left.") else said[name],
          "reach": lambda *a: True, "pull": lambda *a, **kw: True, "move_hand": lambda *a: True,
          "open_hand": lambda h: True, "wait": lambda s: True, "withdraw": lambda h: True}
    exec(compile(bag, "procedure", "exec"), ns)
    ns["bag"](f, 0.004, -0.006, 0.03)
    return steps, tag[0]
  # ...the candle's one step brings its tag to the mat's distance ahead
  assert approach(solutions.MAT_SPREAD) == (pytest.approx([0.20]), pytest.approx(terms["mat_ahead"]))
  # ...the frame's stops 2 cm short of that, its tag 2 cm farther ahead
  assert approach(-solutions.MAT_SPREAD) == (pytest.approx([0.18]), pytest.approx(terms["mat_ahead"] + 0.02))


def _walk_to_the_counter(pair_y, finds=(True,), turn_goes=1.0, field_deg=34.0, face_at=0.6):
  """Our reference's walk run on a stub: the counter's face `face_at` m ahead
  of where `face` left it, its pair (87 left, 88 right) `PAIR_B` either side of
  its middle at `pair_y`, a look reading a tag within `field_deg` of the
  head's way and 1.16 m, a step going as asked but for its turn (`turn_goes`
  of it), each saying what it did; a bare verb that fails ends the run."""
  from pluggybot.challenge import solutions
  walk = solutions.PROCEDURES["check_out"][0]
  pose = [0.0, 0.0, 0.0]
  tags = {87: (face_at, pair_y + checkout.PAIR_B), 88: (face_at, pair_y - checkout.PAIR_B)}
  said, verbs, found = {}, [], iter(finds)

  class Ended(Exception):
    pass

  def seen(t):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = tags[t][0] - pose[0], tags[t][1] - pose[1]
    x, y = c * dx + s * dy, c * dy - s * dx
    return (x, y) if 0.0 < x <= 1.16 and abs(math.degrees(math.atan2(y, x))) <= field_deg else None

  def spot(t):
    at = seen(t)
    verbs.append(("spot", t, at is not None))
    if at is not None:
      said.update({"spot.x": at[0], "spot.y": at[1]})
    return at is not None

  def step(ahead, left, turn=0.0):
    verbs.append(("step", ahead, left, turn))
    c, s = math.cos(pose[2]), math.sin(pose[2])
    pose[0], pose[1] = pose[0] + c * ahead - s * left, pose[1] + s * ahead + c * left
    pose[2] += turn * turn_goes
    said.update({"step.dx": ahead, "step.dy": left, "step.turn": turn * turn_goes})
    return True

  def find(*args):
    verbs.append(("find",) + args)
    ok = next(found, False)
    said.update({"find.x": 0.0, "find.y": 0.0})
    return ok

  def bare(verb):
    # ...a verb called as a statement: its failing ends the run
    def called(*args):
      if not verb(*args):
        raise Ended
      return True
    return called
  import ast
  tree = ast.parse(walk)
  for node in ast.walk(tree):
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and node.value.func.id in ("find", "spot"):
      node.value.func.id = "bare_" + node.value.func.id
  ns = {"spot": spot, "step": step, "find": find, "bare_spot": bare(spot), "bare_find": bare(find),
        "drive_to": lambda *a: verbs.append(("drive_to",) + a) or True, "face": lambda a: True,
        "budget": lambda **kw: None, "read": lambda name: said[name], "atan2": math.atan2, "cos": math.cos,
        "sin": math.sin}
  exec(compile(ast.fix_missing_locations(tree), "procedure", "exec"), ns)
  try:
    ns["to_checkout"]()
  except Ended:
    verbs.append(("ended",))
  return verbs, pose


def test_the_checkout_reference_s_walk_carries_one_of_the_pair_through_a_turn_to_the_other():
  """From where `face` leaves the robot the counter's pair can be wider than
  the colour camera's picture: at one draw of round 18's probed, tag 87 lay
  cut off at its left edge and 88 read at its right, and the walk -- turned
  toward the pair's middle, stepped in where 88 read further than 0.95 m --
  ended at 87's look (#764's rounds 18 and 19: 3 and 2 draws of 32, the same
  in both arms). So where one of the pair reads, the walk turns to where the
  other stands, `2 * PAIR_B` beyond it, and carries the one read through the
  turn by the step's own report: both are known though no picture holds
  them, and the walk squares off the pair's line. Where both read at once it
  asks nothing more than the two looks; where neither does, it steps in."""
  # ...no heading holds both (the pair 73 deg wide, the picture 68): 87 out
  # at the left, 88 in; the turn goes 90 % of what was asked
  verbs, pose = _walk_to_the_counter(0.10, turn_goes=0.9)
  assert ("ended",) not in verbs
  loop = verbs[2:verbs.index(next(v for v in verbs if v[0] == "spot" and v[2]))]
  assert loop == [("spot", 87, False)]
  turn = next(v for v in verbs if v[0] == "step")
  assert turn[1:3] == (0, 0) and turn[3] == pytest.approx(math.atan2(0.10 + checkout.PAIR_B, 0.6))
  assert verbs[verbs.index(turn) + 1] == ("spot", 87, True)
  # ...the square-off's turn brings the robot's heading back to the pair's
  # line exactly: the one read carried by what the turn did, not by what it asked
  square = verbs[verbs.index(turn) + 2]
  assert square[0] == "step" and square[3] == pytest.approx(-0.9 * turn[3], abs=1e-9)
  # ...both read at once: the two looks and nothing more
  verbs, _ = _walk_to_the_counter(0.0, field_deg=40.0)
  assert [v[0] for v in verbs[2:4]] == ["spot", "spot"] and all(v[2] for v in verbs[2:4])
  assert verbs[4][0] == "step" and verbs[4][3] == 0.0
  # ...neither reads: a step in, and the walk ends at its bare look once four are spent
  verbs, _ = _walk_to_the_counter(5.0)
  assert ("step", 0.2, 0, 0) in verbs and verbs[-1] == ("ended",)
  assert sum(1 for v in verbs if v[0] == "step") == 4


def test_the_checkout_reference_s_walk_steps_in_off_the_pair_its_last_two_looks_read():
  """Where four of the walk's passes end without both of the counter's pair,
  its last two looks are bare: one that reads nothing ends the run, and where
  both read, the square-off and the step to the candle's stance are worked
  out from them -- read and dropped, they left the walk working from whatever
  the pair's places last held: the zeros it began with, from which it stepped
  `CHECKOUT_GAP` back from where it stood, or one tag's look taken before a
  turn and the steps since (#764's review: 2 flights of c84cb9c3's 800 came
  to those looks, and both ended at the first). Read off our reference's own
  walk on a stub, the zeros' case: the counter's face 1.9 m out, the pair
  past the picture's 1.16 m at the four passes' looks, each answered by a
  step in, and 1.1 m out after the fourth; the two looks set all four of the
  pair's places, whatever they held."""
  from pluggybot.evaluation import counter as ct
  verbs, pose = _walk_to_the_counter(0.0, field_deg=40.0, face_at=1.9)
  assert ("ended",) not in verbs
  assert [v for v in verbs if v[0] == "spot"][:8] == [("spot", t, False) for t in (87, 88)] * 4
  assert [v for v in verbs if v[0] == "step"][:4] == [("step", 0.2, 0, 0)] * 4
  # ...the stance: `CHECKOUT_GAP` off the counter's face, in front of the candle
  left = ct.CHECKOUT_SOURCES["checkout_candle"][0][1] - ct.ITEM_LEFT
  assert pose == pytest.approx([1.9 - ct.CHECKOUT_GAP, left, 0.0], abs=1e-4)


def test_the_checkout_reference_s_walk_looks_for_the_store_a_second_time_where_its_first_runs_out():
  """A find of the store's tag ran its 600 s out in 12 flights of 306 over
  #764's rounds 16-19 (4 in round 19's, the same in both arms) while the
  others found it at medians of 401-474 s by tour place, 42 past 500 s: the
  tail ran past the verb's most patience. So the walk asks a second find
  where its first runs out, each at that most, and its budget covers both
  and the rest of the walk; a second that runs out ends the run."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.procedure import lang, steps
  walk = solutions.PROCEDURES["check_out"][0]
  finds = [n for n in ast.walk(ast.parse(walk)) if isinstance(n, ast.Call) and n.func.id == "find"]
  assert len(finds) == 2
  assert all(ast.literal_eval(n.args[3]) == steps.MAX_PATIENCE_S for n in finds)
  budget = next(n for n in ast.walk(ast.parse(walk)) if isinstance(n, ast.Call) and n.func.id == "budget")
  seconds = ast.literal_eval(next(k.value for k in budget.keywords if k.arg == "seconds"))
  assert 2 * steps.MAX_PATIENCE_S + 150 <= seconds <= lang.MAX_BUDGET_S
  # ...the first runs out: the second, then the walk goes on
  verbs, _ = _walk_to_the_counter(0.0, finds=(False, True), field_deg=40.0)
  assert [v[0] for v in verbs[:3]] == ["find", "find", "drive_to"] and verbs[0] == verbs[1]
  # ...both run out: the run ends there
  verbs, _ = _walk_to_the_counter(0.0, finds=(False, False))
  assert [v[0] for v in verbs] == ["find", "find", "ended"]
  # ...the first finds it: one find
  verbs, _ = _walk_to_the_counter(0.0, field_deg=40.0)
  assert [v[0] for v in verbs[:2]] == ["find", "drive_to"]


def test_the_checkout_reference_raises_its_empty_hand_over_the_product_before_it_backs_out():
  """After a set-down's let-go the empty hand is raised `LET_UP` straight
  up, its pads' lower edge clear of the product's top, and only then backed
  out `LET_OUT` along its fingers, at that height: backed out from where it
  let go, the back-out's posture was taken with the open jaws still round
  the product, the hand held still by its command while the body rose and
  the waist turned, and the jaws swung into it (round 11: the let-outs that
  arrived left 36 candles of 104 on the floor, those out of reach 20 of
  21). Read off our reference's own source: the moves between the
  set-down's `open_hand` and its `withdraw`, each product's grip where its
  pick puts it under the product's top (the candle's tag on its top, the
  frame's at its panel's middle)."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.humanoid import parts as hp
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  body = ast.parse(bag).body[0].body

  def verb(n):
    call = n.value if isinstance(n, ast.Expr) else None
    if isinstance(n, ast.If) and isinstance(n.test, ast.UnaryOp):
      call = n.test.operand
    return getattr(getattr(call, "func", None), "id", ""), call

  def flat(stmts):
    # ...a move under a test of where the hand let go is one of the let-out's moves too
    for n in stmts:
      if isinstance(n, ast.If) and isinstance(n.test, ast.Compare):
        yield from flat(n.body)
      else:
        yield n

  let_go = max(k for k, n in enumerate(body) if verb(n)[0] == "open_hand")
  home = next(k for k in range(let_go, len(body)) if verb(body[k])[0] == "withdraw")
  moves = [verb(n)[1] for n in flat(body[let_go + 1:home]) if verb(n)[0] == "move_hand"]
  assert len(moves) == 2, [ast.unparse(m) for m in moves]
  at = [[eval(compile(ast.Expression(a), "a", "eval"), {}, {"read": lambda name: 0.0}) for a in m.args[1:4]]
        for m in moves]
  assert at[0] == pytest.approx([0.0, 0.0, solutions.LET_UP]), at
  assert at[1] == pytest.approx([-solutions.LET_OUT, 0.0, 0.0]), at
  gz = next(n.value for n in ast.walk(ast.parse(item))
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "gz")
  for i, top, tag in ((1, stock.CANDLE_H, stock.CANDLE_H), (0, 2 * stock.PANEL[2], stock.PANEL[2])):
    grip = eval(compile(ast.Expression(gz), "gz", "eval"), {},
                {"i": i, "j": 1 - i, "read": lambda name, t=tag: t if name == "spot.z" else 0.0})
    # ...the pads 30 mm across the fingers, upright in a grip whose jaws close across
    assert grip + solutions.LET_UP - hp.GRIPPER.pad_half[1] >= top + 0.02, (i, grip, top)


def test_the_checkout_reference_backs_out_only_a_hand_near_enough_ahead():
  """The empty hand is backed out only where, raised, it is nearer than
  `OUT_NEAR` ahead; farther out it goes from its raise straight to its
  withdraw: from there the back-out took another posture, out of reach, and
  jaw b struck the candle 2.4-4.2 s into it (A25's round 2: 6 candles
  knocked off of 17 let go that far out). Read off our reference's own
  source: the statements after the let-go run with the hand's x read as
  given, and the arm's calls they make listed."""
  import ast
  from pluggybot.challenge import solutions
  bag = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def bag("))
  body = ast.parse(bag).body[0].body
  let_go = max(k for k, n in enumerate(body)
               if isinstance(n, ast.Expr) and getattr(n.value.func, "id", "") == "open_hand")

  def arm_calls(x):
    made = []

    def run(stmts):
      for n in stmts:
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
          made.append(n.value.func.id)
        elif isinstance(n, ast.If):
          test = n.test.operand if isinstance(n.test, ast.UnaryOp) else n.test
          if isinstance(test, ast.Call):
            made.append(test.func.id)
          elif eval(compile(ast.Expression(n.test), "test", "eval"), {},
                    {"read": lambda name: x if name == "left.x" else 0.0}):
            run(n.body)
          else:
            run(n.orelse)

    run(body[let_go + 1:])
    return [c for c in made if c in ("move_hand", "withdraw")]

  assert arm_calls(solutions.OUT_NEAR - 0.01) == ["move_hand", "move_hand", "withdraw"]
  assert arm_calls(solutions.OUT_NEAR + 0.01) == ["move_hand", "withdraw"]


def test_the_checkout_reference_steps_back_before_each_sidestep_past_the_scanner():
  """A walk carries a product's code where the carry pose holds it (#682),
  21-22.4 cm out of the scanner's window from the stances' distance, at the
  edge of the part's `scanner.FAR_M`: the sidestep's drift toward the
  counter and the stance's sway took it in and out of the field, and back
  after more than 0.5 s it was read again (B21's reading of 246 flights on
  cfe1d089: 20 of the 24 codes read twice were read so on the walk to the
  scanner, at its stance or on the walk to the mat). So each sidestep past
  the window -- to the scanner, and from it to the mat -- is begun by a step
  straight back of `CHECKOUT_STAND_BACK`, no shorter than a step that surely
  strides (`STEP_SHORT_M`), and the scanner's stance is still asked at the
  window's own distance (`near` brings it back in). Read off our
  reference's own source: the trip's two walks, and `past` run on stubs."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  from pluggybot.humanoid.body import STEP_SHORT_M
  lib = solutions.LIBRARY["check_out"]
  item = next(s for s in lib if s.startswith("def item("))
  terms = solutions._checkout_terms()
  walks = [n.value for n in ast.parse(item).body[0].body if isinstance(n, ast.Expr)
           and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") in ("side", "past")]
  assert [w.func.id for w in walks] == ["past", "past"], [ast.unparse(w) for w in walks]

  def asked(walk, i):
    scope = {"i": i, "j": 1 - i, "f": solutions.MAT_SPREAD * (2 * i - 1)}
    return eval(compile(ast.Expression(walk.args[0]), "walk", "eval"), {}, scope)
  # ...the walk to the scanner, and the walk from it to the mat
  assert [asked(walks[0], i) for i in (1, 0)] == pytest.approx([terms["scan_c"], terms["scan_f"]])
  assert [asked(walks[1], i) for i in (1, 0)] == pytest.approx(
    [terms["to_mat"] + solutions.MAT_SPREAD, terms["to_mat"] - solutions.MAT_SPREAD])
  made = []
  ns = {"step": lambda *a: made.append(("step",) + a) or True, "side": lambda d: made.append(("side", d))}
  exec(compile(next(s for s in lib if s.startswith("def past(")), "past", "exec"), ns)
  ns["past"](-0.5)
  assert made == [("step", pytest.approx(-solutions.CHECKOUT_STAND_BACK), 0), ("side", -0.5)]
  assert solutions.CHECKOUT_STAND_BACK >= STEP_SHORT_M
  assert terms["win_ahead"] == pytest.approx(ct.CHECKOUT_GAP + checkout.SCANNER_AT[0] - sc.BOX[0] / 2)


def test_the_checkout_reference_steps_forward_again_after_the_sidestep_to_the_mat():
  """The walk to the mat ends with a step forward that undoes the step back
  that began it, so the set-down's approach starts where it did before
  `past`: left to that approach, its first step asked a median 15 cm ahead
  for 6.5-8.4, and the frame's withdraws at the mat stood turned right 6 deg
  or more in 23 % of trips for 9 %, where all 9 withdraws seen to fall stood
  (B21's reading: 6 in cfe1d089's 246 control flights, 3 in 83f3b368's
  100). A step forward goes further than the same ask back: asked 8 cm
  it went a median 10.2 cm against the step back's 7.7-8.3, asked 6.5-7.0 cm
  it went 8.6, so it is asked `CHECKOUT_STAND_FORWARD`, no shorter than a step
  that surely strides (`STEP_SHORT_M`). The walk to the scanner keeps the
  step back alone (`near` brings its stance back in). Read off our
  reference's own source: the trip's two walks, and `past` run on stubs."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.humanoid.body import STEP_SHORT_M
  lib = solutions.LIBRARY["check_out"]
  item = next(s for s in lib if s.startswith("def item("))
  walks = [n.value for n in ast.parse(item).body[0].body if isinstance(n, ast.Expr)
           and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "past"]
  assert [len(w.args) for w in walks] == [1, 2], [ast.unparse(w) for w in walks]
  back, forward = solutions.CHECKOUT_STAND_BACK, solutions.CHECKOUT_STAND_FORWARD
  assert ast.literal_eval(walks[1].args[1]) == pytest.approx(forward)
  made = []
  ns = {"step": lambda *a: made.append(("step",) + a) or True, "side": lambda d: made.append(("side", d))}
  exec(compile(next(s for s in lib if s.startswith("def past(")), "past", "exec"), ns)
  ns["past"](-0.42, forward)
  assert made == [("step", pytest.approx(-back), 0), ("side", -0.42), ("step", pytest.approx(forward), 0)]
  assert STEP_SHORT_M <= forward < back


def test_the_checkout_reference_aims_each_product_s_carry_in_off_a_look_after_its_reach():
  """Each product's carry in is aimed off a look at its tag taken once the
  hand is at its pre-grasp, where that look is within `REAIM_M` of the
  first: the stance moves under the reach, and aimed off the look before it
  a jaw came down on the frame's panel's face and closed across its 2 cm
  edge (L's timelines: the frame 1.0-3.3 cm across the approach between that
  look and the close at each of its 7 narrow closes of 23), and a pad's tip
  pushed the candle on ahead of the jaws, which held it at their tips (#764's
  probe at 7832: the soles' heading swivelled 1.7 deg under the reach, the
  candle 1.3 cm across; pushed 2.5 cm or more, it went out of the jaws in a
  carried step 8 times of 23). The candle's tag is on its top, so its look
  is taken as it reads, with no step back off a face; nothing is looked at
  again after a reach that did not get there. Read off our reference's own
  source: the statements between the pre-grasp's reach and the carry in, run
  on a fresh look's readings."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  loop = next(n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.While))

  def calls(n):
    return [c.func.id for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
  pre = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "reach" in calls(n.test))
  carry = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "close_hand" in calls(n))
  between = ast.Module(body=loop.body[pre + 1:carry], type_ignores=[])
  assert "spot" in calls(between), ast.unparse(between)

  def aimed(i, m, look, normal=(1.0, 0.0)):
    seen = {"spot.x": look[0], "spot.y": look[1], "spot.nx": normal[0], "spot.ny": normal[1]}
    ns = {"i": i, "j": 1 - i, "m": m, "n": 1, "w": 0, "t": 202 - i, "mx": 0.44, "my": 0.22, "atan2": math.atan2,
          "cos": math.cos, "sin": math.sin, "spot": lambda t: True, "read": seen.__getitem__,
          "move_hand": lambda *a, **kw: True}
    exec(compile(between, "item", "exec"), ns)
    return ns["mx"], ns["my"]
  # ...the frame 1.2 cm across from where the first look put it (its tag 1 cm before the panel's middle)
  assert aimed(0, 0, (0.43, 0.232)) == pytest.approx((0.44, 0.232))
  # ...the candle where the look reads its top, whatever face the look's normal names
  assert aimed(1, 0, (0.43, 0.232)) == pytest.approx((0.43, 0.232))
  assert aimed(1, 0, (0.45, 0.208), normal=(0.0, 1.0)) == pytest.approx((0.45, 0.208))
  for i in (0, 1):
    assert aimed(i, 3, (0.43, 0.232)) == (0.44, 0.22)
    assert aimed(i, 0, (0.43, 0.22 + solutions.REAIM_M + 0.005)) == (0.44, 0.22)


def test_the_checkout_reference_brings_the_frame_s_hand_in_before_a_walk_carries_it():
  """A walk's hand-over lifts a hand that holds something 2 cm and lets go of
  one whose lift does not end on its distance (`mission.CARRY_LIFT_M`): from
  the pick's lift's top, 0.44 m out, the frame's lift ended "out of reach"
  (round 13: L's frames' lifts let go 4 times, RB's none). So after the
  frame's pick lift the hand is brought `BACK_IN` toward the body before the
  sidestep to the scanner -- the frame's alone: on the candle's trip the move
  bought no candle, and that trip's withdraw fell twice where L's did not
  (round 13's B). Read off our reference's own source: the statement before
  the first sidestep."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  sides = [k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
           and getattr(n.value.func, "id", "") in ("side", "past")]
  assert len(sides) == 2, ast.unparse(ast.Module(body=body, type_ignores=[]))

  def moved(i):
    out = []
    ns = {"i": i, "j": 1 - i, "move_hand": lambda *a: out.append(a) or True, "pull": lambda *a, **kw: True,
          "read": {"left.x": 0.40, "left.y": 0.21, "left.z": 1.01}.__getitem__}
    exec(compile(ast.Module(body=[body[sides[0] - 1]], type_ignores=[]), "item", "exec"), ns)
    return out
  assert moved(0) == [("left", pytest.approx(0.40 - solutions.BACK_IN), 0.21, 1.01)]   # the frame
  assert moved(1) == []                                                               # the candle


def _window_goal_at(body):
  """Where in our reference's `item` (its def's statements, `body`) the
  window's goal is set: the statement that gives `wz`, at the def's own
  level or under the `if` that asks it only where the window is reached
  for."""
  import ast
  return next(k for k, n in enumerate(body) if any(
    isinstance(a, ast.Assign) and [getattr(t, "id", "") for t in a.targets] == ["wz"] for a in ast.walk(n)))


def test_the_checkout_reference_reaches_back_with_a_held_hand_before_the_walk_to_the_mat():
  """A walk's hand-over lifts a hand that holds something 2 cm and lets go of
  one whose lift does not end on its distance (`mission.CARRY_LIFT_M`): from
  an arm stretched where a reach to the window stopped short the lift ended
  "out of reach" or "out of time" (round 13: L's candle on the floor after 10
  of its 15 trips whose reach to the window read false), and a `move_hand`
  5 cm back read "out of reach" there 20 times of 23 (round 13's B); and
  from the window's own pose, 5 cm outward of the shoulder and the candle 3
  cm higher, the lift fell short in 6 draws of round 17's 32, two candles
  dropped in that step and one robot fell. So wherever the hand went to the
  window -- reached it or not, the code read or not -- it is sent back by
  `reach` to where it was carried before that reach, then the walk; one
  read before the window never went. Read off our reference's own source:
  the window's statements run on scripted reaches and reads."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  sides = [k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
           and getattr(n.value.func, "id", "") in ("side", "past")]
  assert len(sides) == 2, ast.unparse(ast.Module(body=body, type_ignores=[]))
  first = 1 + _window_goal_at(body)
  carried, stopped = (0.30, 0.20, 1.02), (0.36, 0.17, 1.00)

  def window(p, reaches, read_on):
    tries = iter(reaches)
    calls = {"window": 0, "back": []}

    def reach(hand, x, y, z, *turn, **guard):
      if (x, y, z) == (0.5, 0.2, 1.0):
        calls["window"] += 1
        return next(tries)
      calls["back"].append((hand, x, y, z) + turn)
      return True

    def read(name):
      if name == "register.lines":
        return 1 if calls["window"] >= read_on else 0
      return dict(zip(("left.x", "left.y", "left.z"), stopped if calls["window"] else carried))[name]
    ns = {"i": 1, "p": p, "k": 0, "l": 0, "wx": 0.5, "wy": 0.2, "wz": 1.0, "reach": reach, "read": read,
          "wait": lambda s: True, "move_hand": lambda *a: True}
    exec(compile(ast.Module(body=body[first:sides[1]], type_ignores=[]), "item", "exec"), ns)
    return calls["back"]
  back = [("left",) + carried + (1, 0, 0, 0, 1, 0)]
  assert window(1, [False], read_on=1) == back           # stopped short, the code read on its way in
  assert window(1, [False, True], read_on=9) == back     # tried again and got there
  assert window(1, [False, False], read_on=9) == back    # tried again and stopped short again
  assert window(1, [True], read_on=1) == back            # got there
  assert window(0, [], read_on=0) == []                  # read before the window: no reach


def test_the_checkout_reference_s_window_reaches_stop_on_the_register_s_next_line():
  """The reach to the window and its retry each stop as the register counts
  the code (`until="register.lines"`, past the lines read before the trip):
  run to its end, the reach's own path took the frame's code into the
  field's edge, read, out past the part's 22.4 cm for 1.2 s and back at the
  reach's end, read again -- 4 of H2's 5 codes read twice (#764's checkout,
  the loop of 12-12's A42; SimNotes, "A checkout at the store"). The reach
  back to where the hand was carried is never stopped so. Read off our
  reference's own source: the window's statements run on scripted reaches,
  the first one stopped short so the retry is asked."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  sides = [k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
           and getattr(n.value.func, "id", "") == "past"]
  first = 1 + _window_goal_at(body)
  asked = []

  def reach(hand, x, y, z, *turn, **guard):
    asked.append(((x, z) == (0.5, 1.0), guard))
    return (x, z) != (0.5, 1.0)
  ns = {"i": 0, "p": 1, "k": 0, "l": 2, "wx": 0.5, "wy": 0.2, "wz": 1.0, "reach": reach,
        "read": lambda name: 2.0 if name == "register.lines" else 0.0, "wait": lambda s: True,
        "move_hand": lambda *a: True}
  exec(compile(ast.Module(body=body[first:sides[1]], type_ignores=[]), "item", "exec"), ns)
  window = [g for w, g in asked if w]
  assert window == [{"until": "register.lines", "above": 2.5}] * 2, asked
  assert [g for w, g in asked if not w] == [{}], asked


def _picked(rises, held, i=0, facing=0.0, carried=(), closed=(), low=0.0):
  """Our checkout reference's pick, off its own source: `item`'s statements
  before its first walk, run on scripted verbs. The hand goes where it is
  sent -- its carry in `low` m under its goal -- and closes on a product that
  stands; `carried` and `closed` say how the first carries in and closes end
  (True past their end). Each lift raises the hand by the next of `rises` and
  leaves the next of `held` in its jaws; a hand that holds is carried down to
  the most a carry may end short of its goal (`reach.ARRIVE_M`), the product no
  lower than it stood. Returns the calls; the names left; how far up the hand
  was each time it opened round a product still in it, m; how far level each
  carry down took it; and each back-out's (way, distance) beside the fingers of
  the reach before it. The product's tag is turned `facing` rad."""
  import ast
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.humanoid.reach import ARRIVE_M
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  first_walk = next(k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and getattr(n.value.func, "id", "") == "past")
  rises, held, carried, closed = iter(rises), iter(held), iter(carried), iter(closed)
  got = SimpleNamespace(calls=[], opened=[], downs=[], backs=[], fingers=None, stood=0.0)
  hand = {"left.x": 0.45, "left.y": 0.21, "left.z": 1.0, "left.held": 0.0}
  sights = {"spot.x": 0.44, "spot.y": 0.21, "spot.z": 0.95, "spot.nx": math.cos(facing), "spot.ny": math.sin(facing)}

  def verb(name, ok=True):
    def run(*a, **kw):
      got.calls.append(name)
      return ok
    return run

  def reach(side, x, y, z, fx, fy, *rest, **kw):
    got.fingers = (fx, fy)
    hand.update({"left.x": x, "left.y": y, "left.z": z})
    return verb("reach")()

  def move_hand(side, x, y, z, *rest, **kw):
    if hand["left.held"] and z < hand["left.z"]:
      got.downs.append(math.hypot(x - hand["left.x"], y - hand["left.y"]))
      hand["left.z"] = max(got.stood, min(hand["left.z"], z + ARRIVE_M))
      return verb("down")()
    ok = bool(hand["left.held"]) or next(carried, True)
    if ok:
      hand.update({"left.x": x, "left.y": y, "left.z": z - low})
    return verb("move", ok)()

  def close_hand(side, force):
    ok = next(closed, True)
    hand["left.held"], got.stood = float(ok), hand["left.z"]
    return verb("close", ok)()

  def pull(side, dx, dy, dz, force, distance, give=1):
    if (dx, dy, dz, distance) == (0, 0, 1, 0.04):
      hand["left.z"] += next(rises)
      hand["left.held"] = next(held)
      return verb("lift")()
    got.backs.append(((dx, dy, dz), distance, got.fingers))
    return verb("back")()

  def open_hand(side):
    if hand["left.held"]:
      got.opened.append(hand["left.z"] - got.stood)
    hand["left.held"] = 0.0
    return verb("open")()
  ns = {"t": 202 - i, "i": i, "atan2": math.atan2, "cos": math.cos, "sin": math.sin, "sqrt": math.sqrt,
        "near": verb("near"), "spot": verb("spot"), "reach": reach, "move_hand": move_hand,
        "withdraw": verb("withdraw"), "step": verb("step"), "wait": verb("wait"),
        "open_hand": open_hand, "close_hand": close_hand, "pull": pull,
        "read": lambda name: {**hand, **sights, "register.lines": 0.0}.get(name, 0.0)}
  exec(compile(ast.Module(body=body[:first_walk], type_ignores=[]), "item", "exec"), ns)
  got.ns = ns
  return got


def test_the_checkout_reference_takes_a_product_again_whose_lift_did_not_take_it_up():
  """A pick's lift that did not take the hand up `mission.CARRY_LIFT_M`, or
  left its jaws empty, is no pick: the hand opens, is drawn back from the
  product as after a grasp that missed, withdraws, and the pick is tried
  again -- once, as a missed grasp is. Carried on, the frame whose lift went
  "out of reach" (the wrist's roll on its stop) stood in the jaws, the move
  back dragged it 4.5 cm to the counter's edge and the walk's hand-over let it
  go onto the floor: 21 such lifts in 400 flights of the tree before, 7 in
  H2's 64 (#764's checkout, the loop of 12-12's A42; SimNotes, "A checkout at
  the store"). A lift that rose carries on with one close, its reads before
  the lift as ever."""
  from pluggybot.humanoid.mission import CARRY_LIFT_M
  low = 0.4 * CARRY_LIFT_M
  got = _picked([0.04], [1.0])                                   # rose: one close, then the hand in
  assert got.calls.count("close") == 1 and got.calls.count("lift") == 1, got.calls
  assert got.calls[got.calls.index("lift") + 1:] == ["move"], got.calls
  assert got.ns["oz"] + got.ns["bz"] == pytest.approx(got.stood)  # read where the hand closed
  for rises, held in (([low, 0.04], [1.0, 1.0]),                 # never rose, then rose
                      ([0.04, 0.04], [0.0, 1.0])):               # rose with its jaws empty
    calls = _picked(rises, held).calls
    assert calls.count("close") == 2 and calls.count("lift") == 2, (rises, held, calls)
    clear = [c for c in calls[calls.index("lift") + 1:] if c != "down"]      # ...put down first: the next test
    assert clear[:3] == ["open", "back", "withdraw"], calls
    assert calls[-1] == "move", calls
  calls = _picked([low, low], [1.0, 1.0]).calls                  # twice: tried once more, no more
  assert calls.count("close") == 2 and calls.count("lift") == 2, calls


def test_the_checkout_reference_puts_a_product_it_still_holds_back_down_before_its_hand_opens():
  """A pick that failed with the product still in the jaws opens the hand only
  once the product stands again: the hand is carried straight down to a
  carry's own arrival under the height it closed at -- never the height it was
  asked to close at, which a carry in may miss by as much -- so that one ending
  as short as a carry may (`ARRIVE_M`) still has it on the counter. Opened where
  the lift left it, a product comes down on the grader's clock: from 1.27 cm
  up it meets the counter at 0.5 m/s, a drop (#764's checkout, loop-1215's
  A46; SimNotes, "A failed lift put back"). A hand left empty goes nowhere:
  it would press on what it let go."""
  from pluggybot.humanoid.mission import CARRY_LIFT_M
  from pluggybot.humanoid.reach import ARRIVE_M
  for rise, low in ((0.2 * CARRY_LIFT_M, 0.0), (0.0127, 0.0), (0.99 * CARRY_LIFT_M, 0.0),
                    (0.0127, 0.8 * ARRIVE_M), (0.0127, -0.8 * ARRIVE_M)):
    got = _picked([rise, 0.04], [1.0, 1.0], low=low)
    assert got.opened == [pytest.approx(0.0, abs=1e-9)], (rise, low, got.opened, got.calls)
    assert got.downs == [pytest.approx(0.0, abs=1e-9)], got.downs            # straight down
  got = _picked([0.04, 0.04], [0.0, 1.0])
  assert got.opened == [] and "down" not in got.calls, got.calls
  got = _picked([0.04], [1.0], carried=[False])           # held where the carry in was stopped: let go there
  assert got.opened == [pytest.approx(0.0, abs=1e-9)] and got.downs == [pytest.approx(0.0, abs=1e-9)], got.downs


@pytest.mark.parametrize("i, facing", [(1, 0.0), (0, 0.0), (0, -0.1)])
def test_the_checkout_reference_draws_its_open_hand_back_from_a_failed_pick_the_way_it_came_in(i, facing):
  """After a pick that failed with the hand at the product -- its lift, its
  carry in stopped, or a close on nothing -- the open hand is drawn straight
  back along its fingers as far as it is carried in (`CHECKOUT_PRE`), level:
  the hand has just come by that way, and a pull back and up takes a bow of
  the trunk first, the open jaws still round the product (#764's checkout,
  loop-1215's A46; SimNotes, "A failed lift put back")."""
  from pluggybot.challenge import solutions
  for case in ({"rises": [0.005, 0.04], "held": [1.0, 1.0]}, {"rises": [0.04], "held": [1.0], "carried": [False]},
               {"rises": [0.04], "held": [1.0], "closed": [False]}):
    got = _picked(**case, i=i, facing=facing)
    (way, distance, fingers), = got.backs
    assert way == (pytest.approx(-fingers[0]), pytest.approx(-fingers[1]), 0), (case, got.backs)
    assert distance == solutions.CHECKOUT_PRE
    assert (fingers[1] < 0) == (facing < 0), fingers            # ...a frame turned right, its fingers with it


def test_the_checkout_reference_asks_the_candle_s_window_goal_where_its_arm_keeps_its_branch():
  """The candle's window goal is asked `CANDLE_WIN_AT` m left wherever the
  scanner's tag reads further left than `CANDLE_WIN_GATE`, its first reach
  and its retry alike: further left a level grip at the candle's height is
  past the near branch's wrist roll, the plan bowed deep and swung the far
  arm round, and held candles asked there tipped past 30 deg in 15 reaches
  of 37 and 4 went to the floor at the window (#764's checkout, A28's rows;
  none of 74 asked 0.235-0.2475). The frame's goal is never moved, and a
  goal at the gate or nearer is asked as the tag reads it, to the last bit.
  Read off our reference's own source: the window's statements, its goal's
  first, run on scripted reaches, the first stopped short so the retry is
  asked."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  sides = [k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
           and getattr(n.value.func, "id", "") == "past"]

  def asked(i, wy):
    ys = []

    def reach(hand, x, y, z, *turn, **guard):
      if "until" in guard:                      # ...the window's; the one back to the carry pose has none
        ys.append(y)
        return False
      return True
    ns = {"i": i, "j": 1 - i, "p": 1, "k": 0, "l": 0, "reach": reach,
          "read": lambda name: {"spot.x": 0.5, "spot.y": wy, "spot.z": 1.0}.get(name, 0.0),
          "wait": lambda s: True, "move_hand": lambda *a: True}
    exec(compile(ast.Module(body=body[_window_goal_at(body):sides[1]], type_ignores=[]), "item", "exec"), ns)
    return ys
  gate, at = solutions.CANDLE_WIN_GATE, solutions.CANDLE_WIN_AT
  assert at < gate
  assert asked(1, 0.2741) == [pytest.approx(at, abs=1e-12)] * 2      # the candle, further left: moved in
  assert asked(1, gate + 1e-4) == [pytest.approx(at, abs=1e-12)] * 2
  assert asked(1, gate) == [gate, gate]                              # at the gate or nearer: as read
  assert asked(1, 0.2149) == [0.2149, 0.2149]
  assert asked(0, 0.2741) == [0.2741, 0.2741]                        # the frame: never moved


def test_the_checkout_reference_reads_the_window_s_goal_only_where_it_reaches_for_the_window():
  """Where the register counts a product's code on the way in, the trip asks
  no look at the scanner and no reach to its window, and goes on to the mat:
  the last look before it may then be one that read nothing -- the pick's
  look at its pre-grasp, or `near`'s last before the register returned it --
  and such a look leaves no reading (`steps.forget_readings`), so the
  window's goal read off the scanner's tag there would end the run with the
  product read once and still in the hand (#764's review: 83 trips of 1,558
  over c84cb9c3's 800 flights went on so, the look before each having
  read). So the goal is read only where the window is reached for. Read off
  our reference's own source: the window's statements run where the register
  has counted the code and no look left a reading, and where it has not and
  the scanner's tag reads."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  sides = [k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
           and getattr(n.value.func, "id", "") == "past"]
  assert len(sides) == 2, ast.unparse(ast.Module(body=body, type_ignores=[]))
  given = next(k for k, n in enumerate(body) if isinstance(n, ast.Assign)
               and [getattr(t, "id", "") for t in n.targets] == ["p"])
  terms = solutions._checkout_terms()

  def window(counted, seen=None):
    made = []

    def read(name):
      if name == "register.lines":
        return 1 if counted else 0
      if name.startswith("spot."):
        if seen is None:
          # ...a look that read nothing left no reading: in a run, reading one ends it
          raise LookupError(f"{name} has no reading")
        return dict(zip(("spot.x", "spot.y", "spot.z"), seen))[name]
      return {"left.x": 0.30, "left.y": 0.20, "left.z": 1.02}[name]
    ns = {"i": 1, "j": 0, "l": 0, "read": read, "wait": lambda s: made.append(("wait", s)) or True,
          "reach": lambda hand, x, y, z, *turn, **guard: made.append(("reach", x, y, z)) or True}
    exec(compile(ast.Module(body=body[given:sides[1]], type_ignores=[]), "item", "exec"), ns)
    return made
  # ...counted on the way in: nothing read off the scanner's tag, nothing reached for
  assert window(counted=True) == []
  # ...not counted: the candle's window goal off the scanner's tag as ever, then the reach back
  made = window(counted=False, seen=(0.62, 0.23, 0.95))
  assert made[0] == ("reach", pytest.approx(0.62 - solutions.CODE_BEFORE - solutions.CODE_FROM_GRIP["candle"][0]),
                     pytest.approx(0.23), pytest.approx(0.95 + terms["window"] + terms["candle_z"]))
  assert made[-1] == ("reach", 0.30, 0.20, 1.02)


def _pick_turns(i, turned, left):
  """The turns (rad, atan2 of the fingers) our reference's pick reaches ask for
  item `i` whose tag reads turned `turned` rad and `left` m left: the item's
  statements from the look's reading to the pick's reach, run on a scripted
  look."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  loop = next(n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.While))

  def calls(n):
    return [c.func.id for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
  look = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.Assign)
              and [getattr(t, "id", "") for t in n.targets] == ["a"])
  pick = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "reach" in calls(n.test))
  ways = []

  def reach(hand, x, y, z, fx, fy, *rest):
    ways.append(math.atan2(fy, fx))
    return True
  seen = {"spot.x": 0.44, "spot.y": left, "spot.z": 0.95, "spot.nx": math.cos(turned),
          "spot.ny": math.sin(turned)}
  ns = {"i": i, "j": 1 - i, "atan2": math.atan2, "cos": math.cos, "sin": math.sin, "reach": reach,
        "read": seen.__getitem__}
  exec(compile(ast.Module(body=loop.body[look:pick + 1], type_ignores=[]), "item", "exec"), ns)
  return ways


def test_the_checkout_reference_turns_the_frame_s_pick_right_no_further_than_0_12_rad():
  """The frame's pick is asked with its fingers turned right no further than
  0.12 rad (6.9 deg), however far right its tag reads: asked further, the
  grip often plans no reach and the reach takes it half a turn round the
  fingers (#493, `humanoid.reach._planned`), and the window's reach, asking
  the usual grip, rolls the frame over (SimNotes, "A checkout at the
  store"). A frame read turned right less keeps what the rule before asks
  (`my<0.2`'s: 0.1 rad right where its tag stands under 0.2 m left and reads
  turned less), and the candle's pick, straight in, is never turned. From
  0.2 m left the bound is tighter still (the next test)."""
  assert _pick_turns(0, -0.13, 0.19) == [pytest.approx(-0.12, abs=1e-12)]   # the frame, turned further right: 0.12
  assert _pick_turns(0, -0.5, 0.19) == [pytest.approx(-0.12, abs=1e-12)]
  assert _pick_turns(0, -0.5, 0.15) == [pytest.approx(-0.12, abs=1e-12)]
  assert _pick_turns(0, -0.11, 0.19) == [pytest.approx(-0.11, abs=1e-12)]   # turned less: the rule before's
  assert _pick_turns(0, -0.11, 0.15) == [pytest.approx(-0.11, abs=1e-12)]
  assert _pick_turns(0, -0.05, 0.15) == [pytest.approx(-0.1, abs=1e-12)]
  assert _pick_turns(1, -0.5, 0.19) == [0.0]                                # the candle: never turned


def test_the_checkout_reference_turns_the_frame_s_pick_less_the_further_left_it_stands():
  """Where the frame stands 0.2 m left or more (its tag's reading moved 1 cm
  along its facing), its pick is asked turned right no further than 2.25 rad
  a metre short of 0.2333 m left, and straight from there: turned further
  where it stands, the wrist's roll is at its end at the close, and the
  lift goes out of reach, the frame rolls in the lift, or the grip turns
  half round and the window's reach rolls it over (SimNotes, "A checkout at
  the store"). A turn asked within 0.02 rad of that bound is left as asked,
  and so is one turned right less; under 0.2 m the 0.12 rad bound holds
  alone (the test before), and the candle is never turned."""
  def bound(turned, left):
    my = left + 0.01 * math.sin(turned)
    return 2.25 * min(my - 0.2333, 0.0)
  for turned in (-0.13, -0.5, -0.085):                                      # further right: the bound
    assert _pick_turns(0, turned, 0.21) == [pytest.approx(bound(turned, 0.21), abs=1e-12)]
  assert _pick_turns(0, -0.13, 0.2015) == [pytest.approx(bound(-0.13, 0.2015), abs=1e-12)]
  assert -0.12 < bound(-0.13, 0.2015) < -0.074
  assert _pick_turns(0, -0.065, 0.21) == [pytest.approx(-0.065, abs=1e-12)]   # within 0.02 rad: as asked
  assert bound(-0.065, 0.21) - 0.02 < -0.065 < bound(-0.065, 0.21)
  assert _pick_turns(0, -0.03, 0.21) == [pytest.approx(-0.03, abs=1e-12)]     # turned less: as asked
  assert _pick_turns(0, -0.05, 0.25) == [pytest.approx(0.0, abs=1e-12)]       # from 0.2333 m: straight
  assert _pick_turns(0, -0.015, 0.25) == [pytest.approx(-0.015, abs=1e-12)]
  assert _pick_turns(0, 0.15, 0.25) == [pytest.approx(0.0, abs=1e-12)]        # turned left: straight (past 0.2 rad, the next test's)
  assert _pick_turns(0, -0.13, 0.195) == [pytest.approx(-0.12, abs=1e-12)]    # under 0.2 m: 0.12 alone
  assert _pick_turns(1, -0.5, 0.21) == [0.0]                                  # the candle: never turned


def test_the_checkout_reference_asks_the_frame_s_pick_never_more_than_0_2_rad_to_the_frame_s_right():
  """However far left the frame's tag reads turned, its pick's fingers are
  asked no more than 0.2 rad to the right of it (`FRAME_ASKEW`): between the
  jaws the panel is widest at its diagonal, 14.9 deg askew, and closed on past
  that the squeeze turns it further until it leaves the hand (SimNotes, "A
  checkout at the store"). Nearer square than that, the turn asked is the
  rules' of the two tests before (0.1 rad right under 0.2 m left, straight
  from there), so the hand turns left only after a frame turned left more than
  0.2 rad. A frame turned right keeps those rules, whose bounds leave the hand
  to its left. The candle is never turned."""
  from pluggybot.challenge import solutions
  assert _pick_turns(0, 0.3, 0.19) == [pytest.approx(0.1, abs=1e-12)]          # under 0.2 m left: left, after the frame
  assert _pick_turns(0, 0.15, 0.19) == [pytest.approx(-0.05, abs=1e-12)]       # ...less far right
  assert _pick_turns(0, 0.09, 0.19) == [pytest.approx(-0.1, abs=1e-12)]        # ...within 0.2 rad of it: the rule before's
  assert _pick_turns(0, 0.3, 0.25) == [pytest.approx(0.1, abs=1e-12)]          # further left: the same, off straight
  assert _pick_turns(0, 0.19, 0.25) == [pytest.approx(0.0, abs=1e-12)]
  for left in (0.15, 0.19, 0.2015, 0.21, 0.25):
    for turned in np.linspace(-0.12, 0.6, 37):
      askew = turned - _pick_turns(0, turned, left)[0]
      assert askew <= solutions.FRAME_ASKEW + 1e-9, (turned, left)
  assert _pick_turns(0, -0.3, 0.19) == [pytest.approx(-0.12, abs=1e-12)]       # turned right: the rules before's
  assert _pick_turns(0, -0.3, 0.25) == [pytest.approx(0.0, abs=1e-12)]
  assert _pick_turns(1, 0.5, 0.19) == _pick_turns(1, 0.5, 0.25) == [0.0]       # the candle: never turned
  # ...and what the close adds to it leaves it short of the panel's diagonal
  assert solutions.FRAME_ASKEW + math.radians(3) < math.atan2(stock.PANEL[0], stock.PANEL[1])


def test_the_checkout_reference_brings_the_frame_s_hand_across_before_its_carry_in_where_its_look_moves_it_far():
  """Where the look taken at the frame's pre-grasp moves its carry in's end
  more than `REALIGN_RIGHT_M` right or `REALIGN_LEFT_M` left (within
  `REAIM_M`), the hand is first brought across at the pre-grasp's depth, then
  carried in until it has gone `REALIGN_IN_M`, and the tag looked at once more
  before the carry in: carried in 15 cm at once, the hand landed short across
  while the waist's turn swung the body, and a jaw's pad tip turned the frame
  on its panel's corner (SimNotes, "A checkout at the store"). Never the
  candle, nor a look within those bounds or past `REAIM_M`, nor after a pick
  whose reach failed. Read off our reference's own source: the statements
  from the pick's reach to the carry in, run on scripted looks."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  loop = next(n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.While))

  def calls(n):
    return [c.func.id for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
  pick = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "reach" in calls(n.test))
  carry = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "close_hand" in calls(n))
  between = ast.Module(body=loop.body[pick + 1:carry], type_ignores=[])
  e, s, pre, gz, at = math.cos(-0.1), math.sin(-0.1), solutions.CHECKOUT_PRE, 0.97, 0.30

  def run(i, *aims, m=0):
    """each look reads the tag (dx, dy) off the aim it is taken on"""
    moves, aims, ns = [], list(aims), {}

    def spot(t):
      dx, dy = aims.pop(0)
      ns["seen"] = {"spot.x": ns["mx"] + dx - 0.01 * ns["j"], "spot.y": ns["my"] + dy, "spot.nx": 1.0, "spot.ny": 0.0}
      return True
    ns.update(i=i, j=1 - i, t=202 - i, m=m, n=1, w=0, mx=0.44, my=0.22, e=e, s=s, h=0.03 * (1 - i),
              o=0.03 * (1 - i) + pre, gz=gz, atan2=math.atan2, cos=math.cos, sin=math.sin, spot=spot,
              read=lambda k: ns["seen"][k] if k.startswith("spot.") else at,
              move_hand=lambda *a, **kw: moves.append((a, kw)) or True)
    exec(compile(between, "item", "exec"), ns)
    return moves, (ns["mx"], ns["my"]), aims
  # ...the frame's aim moved 0.8 cm right by the look at its pre-grasp: across there, in 2 cm, the third look's aim
  h, x, y = 0.03, 0.44, 0.22 - solutions.REALIGN_RIGHT_M - 0.001
  moves, aim, left = run(0, (0.0, y - 0.22), (0.002, -0.001))
  assert moves == [(("left", pytest.approx(x - (h + pre) * e), pytest.approx(y - (h + pre) * s), gz), {}),
                   (("left", pytest.approx(x - h * e), pytest.approx(y - h * s), gz),
                    {"until": "left.x", "above": pytest.approx(at + solutions.REALIGN_IN_M * e)})]
  assert aim == pytest.approx((x + 0.002, y - 0.001)) and left == []
  moves, aim, left = run(0, (0.0, y - 0.22), (0.0, -solutions.REAIM_M - 0.005))       # ...a third look taken as a misread
  assert len(moves) == 2 and aim == pytest.approx((x, y)) and left == []
  assert len(run(0, (0.0, solutions.REALIGN_LEFT_M + 0.001), (0.0, 0.0))[0]) == 2     # ...moved far left: the same
  for dy in (-solutions.REALIGN_RIGHT_M + 0.001, solutions.REALIGN_LEFT_M - 0.001):    # ...within: carried in at once
    moves, aim, left = run(0, (0.0, dy), (0.0, 0.0))
    assert moves == [] and aim == pytest.approx((0.44, 0.22 + dy)) and left == [(0.0, 0.0)]
  assert run(1, (0.0, -0.03), (0.0, 0.0))[0] == []                                     # the candle: never
  assert run(0, (0.0, -solutions.REAIM_M - 0.005), (0.0, 0.0))[0] == []                # a look taken as a misread
  assert run(0, (0.0, -0.03), (0.0, 0.0), m=3)[0] == []                                # no reach, no look


def test_the_checkout_reference_turns_to_the_candle_before_its_carry_in_where_it_stands_nearer_the_middle_than_0_185_m():
  """Where the look taken at the candle's pre-grasp on its first try puts it
  nearer the robot's middle than 0.185 m (`CANDLE_IN_M`), it is not carried
  in: the hand is opened and withdrawn, the tag looked at again, and the
  robot turns on the spot until the candle stands `PICK_LEFT` left less the
  shift it made since the first look, then picks it again without `near`:
  carried in there, fingers ahead, a jaw knocked the candle over or the
  walk's lift let it go (`CANDLE_IN_M`; SimNotes, "A checkout at the
  store"). Never the frame, nor a second try, nor a candle at 0.185 m or
  more. Read off our reference's own source: the loop's statements from the
  pick's reach to its end, run on scripted looks."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  loop = next(n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.While))

  def calls(n):
    return [c.func.id for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
  pick = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "reach" in calls(n.test))
  rest = ast.Module(body=loop.body[pick:], type_ignores=[])

  def run(i, n, *looks, turned=-0.07):
    """the first look read the tag 0.44 m ahead and 0.17 m left; each later
    look reads it at (x, y); a step turns by `turned`, whatever it asked"""
    did, looks, seen = [], list(looks), {}

    def spot(t):
      x, y = looks.pop(0)
      seen.update({"spot.x": x, "spot.y": y, "spot.nx": 1.0, "spot.ny": 0.0})
      return True

    def step(ahead, left, turn):
      seen["step.turn"] = turned
      return did.append(("step", ahead, left, pytest.approx(turn, abs=1e-12))) or True

    def close_hand(*a):
      seen["left.held"] = 1.0
      return did.append(("close",)) or True

    def pull(hand, dx, dy, dz, force, distance, **kw):
      if (dz, distance) == (1, 0.04):    # ...the pick's lift, which takes it up
        seen["left.z"] = seen.get("left.z", 0.30) + distance
        return did.append(("lift",)) or True
      return did.append(("pull back",)) or True
    ns = {"i": i, "j": 1 - i, "t": 202 - i, "n": n, "m": 0, "w": 0, "g": 0, "z": 0, "mx": 0.44, "my": 0.17,
          "e": 1.0, "s": 0.0, "h": 0.03 * (1 - i), "o": 0.03 * (1 - i) + solutions.CHECKOUT_PRE, "gz": 0.95,
          "bz": 0.9, "atan2": math.atan2, "cos": math.cos, "sin": math.sin,
          "spot": spot, "step": step, "read": lambda k: seen.get(k, 0.30),
          "reach": lambda *a: did.append(("reach",)) or True,
          "move_hand": lambda *a, **kw: did.append(("carry in", pytest.approx(a[2], abs=1e-12))) or True,
          "close_hand": close_hand, "open_hand": lambda *a: did.append(("open",)), "pull": pull,
          "withdraw": lambda *a: did.append(("withdraw",)) or True}
    exec(compile(rest, "item", "exec"), ns)
    return did, ns
  # ...re-aimed 0.5 cm left to 0.175 m, then looked at again 0.3 cm right: turned to stand 0.21 m less the 0.2 cm
  did, ns = run(1, 1, (0.445, 0.175), (0.445, 0.172))
  assert did == [("reach",), ("open",), ("withdraw",), ("step", 0, 0, (0.172 + 0.002 - 0.21) / 0.445)]
  assert (ns["m"], ns["g"], ns["z"]) == (4, 0, -0.07)          # the turn it made, for the turn back (the next test)
  did, ns = run(1, 1, (0.44, 0.184), (0.44, 0.184))
  assert did[-1] == ("step", 0, 0, (0.184 + 0.014 - 0.21) / 0.44) and ns["m"] == 4
  for i, n, y in ((1, 1, 0.186), (1, 2, 0.175), (0, 1, 0.175)):    # ...0.185 m or more, a second try, the frame
    did, ns = run(i, n, (0.44 - 0.01 * (1 - i), y))
    assert did == [("reach",), ("carry in", y), ("close",), ("lift",)] and (ns["m"], ns["g"], ns["z"]) == (0, 1, 0)
  # ...and the second try walks to it no more: `near` stood it back where the turn had turned it from
  walked = []
  for m in (4, 0):
    exec(compile(ast.Module(body=loop.body[:2], type_ignores=[]), "item", "exec"),
         {"n": 1, "m": m, "t": 201, "near": lambda *a: walked.append(m)})
  assert walked == [0]


def test_the_checkout_reference_turns_back_from_the_candle_once_it_is_lifted():
  """Where the candle's pick was turned to (the test before), the robot turns
  back by the turn it made (`read("step.turn")`) once the candle is lifted --
  the pick's loop ends on the lift that took it up (the test before) --
  before `past`'s sidestep to the scanner, which walks in the stance it is
  left in (SimNotes, "A checkout at the store"). No turn where none was made.
  Read off our reference's own source: the statements after the pick's loop
  up to the first sidestep."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["check_out"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  loop = next(k for k, n in enumerate(body) if isinstance(n, ast.While))
  side = next(k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
              and getattr(n.value.func, "id", "") in ("side", "past"))

  def run(z):
    did = []
    ns = {"i": 1, "j": 0, "z": z, "mx": 0.44, "my": 0.21, "e": 1.0, "s": 0.0, "bz": 0.9, "read": lambda k: 0.30,
          "pull": lambda *a, **kw: did.append(("lift",) + a[1:6]) or True,
          "step": lambda *a: did.append(("step",) + a) or True}
    exec(compile(ast.Module(body=body[loop + 1:side], type_ignores=[]), "item", "exec"), ns)
    return did
  assert run(-0.07) == [("step", 0, 0, 0.07)]
  assert run(0.0) == []


def test_set_const_holds_the_checkout_s_products_where_nothing_else_is_put_away():
  """`dishware.set_const` counts afresh the bodies whose weight is held, and
  MuJoCo holds none while the count is 0: in a world whose only put-away
  bodies are the checkout's (no dishware, no stock), a redraw with its
  products set out and a put-away after must still hold them."""
  from pluggybot.evaluation import counter as ct
  spec = mujoco.MjSpec.from_file(ct.HOME_XML)
  checkout.attach(spec)
  m = spec.compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  checkout.set_out(m, d, checkout.COUNTER, 2)
  checkout.set_out(m, d, checkout.COUNTER, 3)        # redraws (`set_const`) with them out
  checkout.put_away(m, d, checkout.COUNTER)
  for _ in range(int(0.5 / m.opt.timestep)):
    mujoco.mj_step(m, d)
  for name in checkout.PRODUCTS:
    assert abs(float(d.xpos[m.body(name).id][2]) - (-1.0)) < 1e-3, name


# ---- the job, on the stub: offered, claimed, presented, bagged, graded -------------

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


def _checkout_life(tmp_path, monkeypatch):
  """The stub's floor with the checkout counter on it as the house draws it,
  the checkout put in (`checkout.attach`: put away), its scanner on the
  first robot's hooks -- a house that has it (`checkout.SERVED`)."""
  from pluggybot.activity.base import ActivitySet
  from pluggybot.body import STUB_WORLD, StubBody
  from pluggybot.economy.ledger import Ledger
  from pluggybot.economy.tasks import TaskBoard
  from pluggybot.lifecycle import HUMANOID_HOME, HubLifecycle, world_config
  monkeypatch.setattr(checkout, "SERVED", True)
  spec = mujoco.MjSpec.from_string(STUB_WORLD)
  spec.texturedir = "models/"
  body = spec.worldbody.add_body(name=checkout.COUNTER, pos=[checkout.CX, checkout.CY, 0.0])
  body.add_geom(name=f"{checkout.COUNTER}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, 0, checkout.TOP / 2], size=list(checkout.HALF))
  checkout.attach(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  stub = StubBody(model, data, grid_bounds=(19.0, -25.0, 25.0, -17.0))
  life = HubLifecycle(model, data, realtime=False, world=HUMANOID_HOME, body=stub,
                      battery_wh=world_config(HUMANOID_HOME)["hosting_battery_wh"],
                      tasks=TaskBoard(path=str(tmp_path / "tasks.json")),
                      ledger=Ledger(path=str(tmp_path / "ledger.json")), overseer=_Mind())
  acts = ActivitySet(checkout.activities(model, data))
  stub.step_hooks.append(acts.step_hook(model, data))
  life.activities = acts
  return life


def _offer_checkout(life):
  from pluggybot.lifecycle import HUMANOID_HOME, task_producer
  maker = task_producer(life.tasks, HUMANOID_HOME, procedures=True)
  made, secret = maker._build("check_out", checkout.COUNTER)
  return life.tasks.offer("check_out", checkout.COUNTER, params=made, secret=secret, ttl=3000.0,
                          t=float(life.data.time))


class _Hand:
  """A step hook standing in for a hand: holds a product at a pose each step."""

  def __init__(self, life):
    self.m, self.d, self.at = life.model, life.data, None

  def __call__(self):
    if self.at is not None:
      name, xyz, quat = self.at
      b = self.m.body(name).id
      q = self.m.jnt_qposadr[self.m.body_jntadr[b]]
      v = self.m.jnt_dofadr[self.m.body_jntadr[b]]
      self.d.qpos[q:q + 3], self.d.qpos[q + 3:q + 7] = xyz, quat
      self.d.qvel[v:v + 6] = 0.0


def _present(life, hand, name, seconds=0.4):
  """`name` held with its code 12 cm before the window -- the candle a copy
  of its band toward it, the frame its back -- for `seconds`, then set down on
  the mat's middle, still."""
  s = life._target_activity(checkout.COUNTER)
  w, out = s.window, s.axis
  kind = checkout.PRODUCTS[name]
  copy = stock.codes(kind)[0]
  yaw = math.atan2(-out[1], -out[0]) - math.atan2(copy.normal[1], copy.normal[0])
  quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
  c, sn = math.cos(yaw), math.sin(yaw)
  mx, my, mz = copy.middle
  at = w + 0.12 * out - np.array([c * mx - sn * my, sn * mx + c * my, mz])
  hand.at = (name, at, quat)
  life.body.run(life.body.hold_routine(seconds))
  x, y = checkout.to_world(*checkout.MAT_AT)
  facing = [1.0, 0, 0, 0] if kind == "candle" else [0.0, 0, 0, 1.0]
  hand.at = (name, np.array([x, y, checkout.TOP]), facing)
  life.body.run(life.body.hold_routine(0.1))
  hand.at = None


def _grade_checkout(life, task_id):
  life._done(ov_decision(task_id))
  life.body.run(life._grade_routine())
  return dict(life.tasks.get(task_id).verdict or {})


def ov_decision(task_id):
  from pluggybot.mind import overseer as ov
  return ov.Decision(action="idle", reason="", done=task_id)


def test_a_checkout_job_read_once_and_bagged_passes_on_the_seam(tmp_path, monkeypatch):
  """The grade on the seam reads the scanner's own log from the claim
  (`_hands_measured`'s `reads`): each product presented once and set on the
  mat passes; the register's lines read 2."""
  from pluggybot.procedure import axes
  life = _checkout_life(tmp_path, monkeypatch)
  task = _offer_checkout(life)
  assert life._claim_task(task.id)
  hand = _Hand(life)
  life.body.step_hooks.insert(0, hand)
  for name in checkout.PRODUCTS:
    _present(life, hand, name)
  assert axes.SENSORS["register.lines"].read(life) == 2.0
  verdict = _grade_checkout(life, task.id)
  assert verdict["ok"], verdict["reason"]
  assert all(len(verdict["metrics"][p]["reads"]) == 1 for p in checkout.PRODUCTS)


def test_the_register_shows_a_robot_that_takes_the_job_what_its_grade_will_count(tmp_path, monkeypatch):
  """A product scanned while the job was on offer, then the job taken: the
  register still held that line and the grade counts none of it (#764), so
  its robot could take the candle for done and leave it unread."""
  from pluggybot.procedure import axes
  read = axes.SENSORS["register.lines"].read
  life = _checkout_life(tmp_path, monkeypatch)
  task = _offer_checkout(life)
  hand = _Hand(life)
  life.body.step_hooks.insert(0, hand)
  candle, frame = checkout.PRODUCTS
  _present(life, hand, candle)                         # ...before anyone takes it
  life.body.run(life.body.hold_routine(0.6))           # ...out of view past the part's 0.5 s
  assert read(life) == 1.0
  assert life._claim_task(task.id)
  shown = [read(life)]
  for name in (candle, frame):
    _present(life, hand, name)
    shown.append(read(life))
  verdict = _grade_checkout(life, task.id)
  assert verdict["ok"], verdict["reason"]
  graded = sum(len(verdict["metrics"][p]["reads"]) for p in checkout.PRODUCTS)
  assert (shown, graded) == ([0.0, 1.0, 2.0], 2), "the register and the grade part"


def _register(life) -> float:
  from pluggybot.procedure import axes
  return axes.SENSORS["register.lines"].read(life)


def _scanned_on_offer(tmp_path, monkeypatch):
  """A checkout on offer, its candle scanned before anyone takes it."""
  life = _checkout_life(tmp_path, monkeypatch)
  task = _offer_checkout(life)
  hand = _Hand(life)
  life.body.step_hooks.insert(0, hand)
  _present(life, hand, "checkout_candle")
  life.body.run(life.body.hold_routine(0.6))           # ...out of view past the part's 0.5 s
  assert _register(life) == 1.0
  return life, task, hand


def test_the_register_counts_from_the_take_whichever_robot_takes_the_job(tmp_path, monkeypatch):
  """One robot scans the candle, the OTHER takes the job: one sale, begun at
  the take, and both robots read the same count of it."""
  from types import SimpleNamespace
  from pluggybot.lifecycle import HubLifecycle
  life, task, hand = _scanned_on_offer(tmp_path, monkeypatch)
  # ...the other of a pair: its reading's two inputs, which a pair shares
  other = SimpleNamespace(activities=life.activities, tasks=life.tasks, model=life.model)
  other._newest_offers = lambda: HubLifecycle._newest_offers(other)
  other.sale_since = lambda target: HubLifecycle.sale_since(other, target)
  assert _register(other) == 1.0
  assert life.tasks.claim(task.id, robot="r2_", t=float(life.data.time)) is not None
  assert (_register(life), _register(other)) == (0.0, 0.0)
  _present(life, hand, "checkout_candle")
  assert (_register(life), _register(other)) == (1.0, 1.0)


def test_a_job_given_back_and_taken_again_is_a_sale_begun_again(tmp_path, monkeypatch):
  life, task, hand = _scanned_on_offer(tmp_path, monkeypatch)
  assert life._claim_task(task.id)
  _present(life, hand, "checkout_frame")
  assert _register(life) == 1.0
  assert life.tasks.release(task.id) is not None
  assert _register(life) == 2.0                        # ...nobody's: since the set-out
  assert life._claim_task(task.id)
  assert _register(life) == 0.0


def test_the_register_reads_the_same_across_a_restart_with_the_job_held(tmp_path, monkeypatch):
  """The scanner's log and the claim are both kept already, so the count is."""
  from pluggybot import continuation
  from pluggybot.lifecycle import world_config
  life, task, hand = _scanned_on_offer(tmp_path, monkeypatch)
  assert life._claim_task(task.id)
  _present(life, hand, "checkout_frame")
  before = _register(life)
  path = tmp_path / "world.npz"
  continuation.write(continuation.capture([life], life.world_fingerprint), path)
  again = _checkout_life(tmp_path, monkeypatch)
  again.tasks.load(rebase=False)
  again.begin(world_config(again.world)["start"], max_sim_time=600.0)
  continuation.restore([again], continuation.read(path))
  act = again._target_activity(checkout.COUNTER)
  assert again.tasks.get(task.id).state == "active" and act.lines == 2
  assert _register(again) == before == 1.0


def test_a_world_with_no_board_reads_every_line_since_the_set_out(tmp_path, monkeypatch):
  life, _, _ = _scanned_on_offer(tmp_path, monkeypatch)
  life.tasks = None
  assert life.sale_since(checkout.COUNTER) is None and _register(life) == 1.0


def test_a_checkout_job_with_a_code_read_twice_or_never_fails_on_the_seam(tmp_path, monkeypatch):
  life = _checkout_life(tmp_path, monkeypatch)
  task = _offer_checkout(life)
  assert life._claim_task(task.id)
  hand = _Hand(life)
  life.body.step_hooks.insert(0, hand)
  candle, frame = checkout.PRODUCTS
  _present(life, hand, candle)
  life.body.run(life.body.hold_routine(0.6))           # ...out of view past the part's 0.5 s
  _present(life, hand, candle)
  verdict = _grade_checkout(life, task.id)
  assert not verdict["ok"]
  assert "the frame's code was never read" in verdict["reason"], verdict["reason"]
  assert "the candle's code was read 2 times" in verdict["reason"], verdict["reason"]
