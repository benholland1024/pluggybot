"""A checkout at the store (#764, stage 1): the scanner read as the part reads
(`activity.scanner`), the products' codes as data (`stock.codes`), the
register's reading (`register.lines`), the checkout's area put into no served
house (`home.checkout`), its set-out and its grader written first
(`challenge.checkout`)."""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.activity import scanner as sc
from pluggybot.activity import stock
from pluggybot.challenge import checkout as gc
from pluggybot.home import checkout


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
  with pytest.raises(axes.NoReading, match="no register"):
    read(_Life([_Act("shop_shelf", 7)]))
  with pytest.raises(axes.NoReading):
    read(_Life(None))
  assert axes.SENSORS["register.lines"].every_s == sc.CHECK_S


def test_only_a_world_with_a_checkout_reads_the_register(monkeypatch):
  from pluggybot.lifecycle import HUMANOID_HOME, world_config, world_facts
  assert not checkout.SERVED
  assert "register.lines" not in world_facts(HUMANOID_HOME).sensors
  assert not set(checkout.TAGS) & set(world_config(HUMANOID_HOME)["places"])
  monkeypatch.setattr(checkout, "SERVED", True)
  facts = world_facts(HUMANOID_HOME)
  assert "register.lines" in facts.sensors and set(checkout.TAGS) <= set(facts.places)


# ---- the area: in no served house ----------------------------------------------------

def test_the_checkout_is_in_no_served_house_and_would_move_its_geometry(monkeypatch):
  from pluggybot import continuation
  from pluggybot.home import jobs
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  from pluggybot.robot import world_spec
  cfg = world_config(HUMANOID_HOME)
  served = world_spec(cfg["model"]).compile()
  assert not checkout.present(served) and "shop_checkout" not in jobs.targets()
  monkeypatch.setattr(checkout, "SERVED", True)
  housed = world_spec(cfg["model"]).compile()
  assert checkout.present(housed) and jobs.targets()["shop_checkout"] == "checkout"
  assert continuation.fingerprint(served) != continuation.fingerprint(housed)


@pytest.fixture(scope="module")
def house():
  """The house with the checkout put in, its activities."""
  from pluggybot.lifecycle import HUMANOID_HOME, home_activities, world_config
  from pluggybot.robot import world_spec
  was = checkout.SERVED
  checkout.SERVED = True
  try:
    m = world_spec(world_config(HUMANOID_HOME)["model"]).compile()
  finally:
    checkout.SERVED = was
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  acts = home_activities(m, d)
  return m, d, next(a for a in acts if a.name == checkout.COUNTER)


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


def test_the_checkout_kind_is_offered_by_no_world():
  import json
  from pathlib import Path
  from pluggybot.economy import tasks
  cadence = json.loads(Path("src/pluggybot/economy/cadence.json").read_text())
  assert "checkout" not in json.dumps(cadence.get("worlds", cadence))
  row = json.loads(Path("src/pluggybot/economy/challenges.json").read_text())["tasks"]["checkout"]
  assert row["shown"] is False and row["base"] == 0
  assert tasks.KINDS["checkout"].target_kind == "checkout"
  assert tasks.HAND_JOBS["checkout"] == "checkout"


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
  ({"frame.reads": [10.0, 30.0]}, "the frame's code 2 times"),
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
  for Ben): the served prompt lists no `register.lines`; a world with the
  checkout put in lists it, one sensor line."""
  from pluggybot.lifecycle import HUMANOID_HOME
  from pluggybot.mind import overseer as ov
  line = "  register.lines -- "
  served = ov.Menu.for_world(HUMANOID_HOME)
  assert not served.register
  assert line not in ov.hands_procedure_rule(served.place_tags, served.register)
  monkeypatch.setattr(checkout, "SERVED", True)
  housed = ov.Menu.for_world(HUMANOID_HOME)
  rule = ov.hands_procedure_rule(housed.place_tags, housed.register)
  assert housed.register and rule.count(line) == 1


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
  helpers, runs = solutions.LIBRARY["checkout"], solutions.PROCEDURES["checkout"]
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
  for source in (*solutions.LIBRARY["checkout"], *solutions.PROCEDURES["checkout"]):
    for node in ast.walk(ast.parse(source)):
      if isinstance(node, ast.Call) and getattr(node.func, "id", "") in table:
        verb = table[node.func.id]
        order = list(verb.args)
        assert len(node.args) <= len(order), (node.func.id, ast.unparse(node))
        if node.func.id == "move_hand":
          assert len(node.args) <= order.index("speed"), ast.unparse(node)


def test_the_checkout_reference_sets_its_two_products_down_apart_each_before_the_left_shoulder():
  """Both set-downs aimed at the mat's middle, and the frame came down on the
  candle: round 6's B had the candle off the mat or both tipped in 7 runs
  where the frame ended there. Read off our reference's own source, with the
  mat's tag where `near(106)` puts it: the candle's aim and the frame's are
  `2 * MAT_SPREAD` apart across the mat, the candle's on its left, each in
  front of the left shoulder as the middle was -- and the sidestep to the mat
  and the one back to the frame carry the same offset."""
  import ast
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  item = next(s for s in solutions.LIBRARY["checkout"] if s.startswith("def item("))
  run = next(s for s in solutions.PROCEDURES["checkout"] if s.startswith("def check_out("))
  body = ast.parse(item).body[0].body
  assigned = {n.targets[0].id: n.value for n in ast.walk(ast.Module(body=body, type_ignores=[]))
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
  calls = [n for n in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(n, ast.Call)]
  near_mat = next(c for c in calls if getattr(c.func, "id", "") == "near"
                  and isinstance(c.args[0], ast.Constant) and c.args[0].value == 106)
  to_mat = [c for c in calls if getattr(c.func, "id", "") == "side"][-1]

  def value(node, i, **names):
    scope = {"i": i, "j": 1 - i, "r": 0.0, "read": lambda name: 0.0, **names}
    if "f" in assigned:
      scope["f"] = eval(compile(ast.Expression(assigned["f"]), "f", "eval"), {}, scope)
    return eval(compile(ast.Expression(node), "expr", "eval"), {}, scope)

  terms = solutions._checkout_terms()
  # ...the aim across the mat, its tag's reading taken as 0: the mat's middle
  # is `mat_left` from its tag, so what is left over is the aim off the middle
  aim = {i: value(assigned["w"], i) - terms["mat_left"] for i in (1, 0)}
  # ...apart by both products' half-widths and the 2-6 cm a set-down lands
  # off its aim, each inside the grader's room by as much
  room = checkout.MAT_HALF[1] - gc.SPARE_M
  assert aim[1] - aim[0] >= stock.CANDLE_R + stock.PANEL[1] + 0.05, (
    f"the frame's aim {aim[1] - aim[0]:.3f} m from the candle's across the mat")
  assert room - 0.05 >= aim[1] > 0 > aim[0] >= -(room - 0.05), aim
  assert aim[1] - aim[0] == pytest.approx(2 * solutions.MAT_SPREAD), aim
  for i in (1, 0):
    # ...where near(106) stands the tag, plus the tag's way to the aim
    tag_y = value(near_mat.args[2], i)
    assert tag_y + value(assigned["w"], i) == pytest.approx(ct.ITEM_LEFT), i
    # ...the sidestep from the scanner's stance to the aim's
    assert value(to_mat.args[0], i) == pytest.approx(terms["to_mat"] + aim[i]), i
  back = next(c for c in ast.walk(ast.parse(run)) if isinstance(c, ast.Call)
              and getattr(c.func, "id", "") == "side")
  assert value(back.args[0], 1) == pytest.approx(terms["back"] - aim[1])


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
  item = next(s for s in solutions.LIBRARY["checkout"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body

  def verb(n):
    call = n.value if isinstance(n, ast.Expr) else None
    if isinstance(n, ast.If) and isinstance(n.test, ast.UnaryOp):
      call = n.test.operand
    return getattr(getattr(call, "func", None), "id", ""), call

  let_go = max(k for k, n in enumerate(body) if verb(n)[0] == "open_hand")
  home = next(k for k in range(let_go, len(body)) if verb(body[k])[0] == "withdraw")
  moves = [verb(n)[1] for n in body[let_go + 1:home] if verb(n)[0] == "move_hand"]
  assert len(moves) == 2, [ast.unparse(m) for m in moves]
  at = [[eval(compile(ast.Expression(a), "a", "eval"), {}, {"read": lambda name: 0.0}) for a in m.args[1:4]]
        for m in moves]
  assert at[0] == pytest.approx([0.0, 0.0, solutions.LET_UP]), at
  assert at[1] == pytest.approx([-solutions.LET_OUT, 0.0, 0.0]), at
  gz = next(n.value for n in ast.walk(ast.Module(body=body, type_ignores=[]))
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "gz")
  for i, top, tag in ((1, stock.CANDLE_H, stock.CANDLE_H), (0, 2 * stock.PANEL[2], stock.PANEL[2])):
    grip = eval(compile(ast.Expression(gz), "gz", "eval"), {},
                {"i": i, "j": 1 - i, "read": lambda name, t=tag: t if name == "spot.z" else 0.0})
    # ...the pads 30 mm across the fingers, upright in a grip whose jaws close across
    assert grip + solutions.LET_UP - hp.GRIPPER.pad_half[1] >= top + 0.02, (i, grip, top)


def test_the_checkout_reference_aims_the_frame_s_carry_in_off_a_look_after_its_reach():
  """The frame's carry in is aimed off a look at its tag taken once the hand
  is at its pre-grasp, where that look is within `REAIM_M` of the first: the
  stance moves under the reach, and aimed off the look before it a jaw came
  down on the panel's face and closed across its 2 cm edge (L's timelines:
  the frame 1.0-3.3 cm across the approach between that look and the close
  at each of its 7 narrow closes of 23). The candle's is aimed as before,
  and nothing is looked at again after a reach that did not get there. Read
  off our reference's own source: the statements between the pre-grasp's
  reach and the carry in, run on a fresh look's readings."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["checkout"] if s.startswith("def item("))
  loop = next(n for n in ast.walk(ast.parse(item)) if isinstance(n, ast.While))

  def calls(n):
    return [c.func.id for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
  pre = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.If) and "reach" in calls(n.test))
  carry = next(k for k, n in enumerate(loop.body) if "move_hand" in calls(n))
  between = ast.Module(body=loop.body[pre + 1:carry], type_ignores=[])
  assert "spot" in calls(between), ast.unparse(between)

  def aimed(i, m, look, normal=(1.0, 0.0)):
    seen = {"spot.x": look[0], "spot.y": look[1], "spot.nx": normal[0], "spot.ny": normal[1]}
    ns = {"i": i, "j": 1 - i, "m": m, "t": 77 - i, "mx": 0.44, "my": 0.22, "atan2": math.atan2,
          "cos": math.cos, "sin": math.sin, "spot": lambda t: True, "read": seen.__getitem__}
    exec(compile(between, "item", "exec"), ns)
    return ns["mx"], ns["my"]
  # ...the frame 1.2 cm across from where the first look put it (its tag 1 cm before the panel's middle)
  assert aimed(0, 0, (0.43, 0.232)) == pytest.approx((0.44, 0.232))
  assert aimed(1, 0, (0.43, 0.232)) == (0.44, 0.22)
  assert aimed(0, 3, (0.43, 0.232)) == (0.44, 0.22)
  assert aimed(0, 0, (0.43, 0.22 + solutions.REAIM_M + 0.005)) == (0.44, 0.22)


def test_the_checkout_reference_picks_again_where_its_lift_left_nothing_held():
  """A frame closed on across its 2 cm edge read held, its lift let it go,
  and L carried on with an empty hand to the window and the mat (round 12's
  rows: 5 frames of 32 let go at the lift, each then never read). Now the
  lift is part of the try: a lift that leaves the gripper reading nothing
  held is a try that failed, picked again from a fresh look, and an item
  whose tries both fail goes no further. Read off our reference's own
  source: its try loop run on scripted verbs."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["checkout"] if s.startswith("def item("))
  fn = ast.parse(item).body[0]

  def fly(held):
    held = iter(held)
    log = []
    state = {"held": 0.0}

    def verb(name, ok=True):
      def f(*a, **kw):
        log.append(name)
        if name == "pull" and a[3] == 1 and a[1] == 0:
          state["held"] = next(held)
        return ok
      return f
    names = ("near", "open_hand", "spot", "reach", "move_hand", "close_hand", "pull", "withdraw", "side",
             "wait")
    ns = {n: verb(n) for n in names}
    seen = {"spot.nx": 1.0, "spot.ny": 0.0, "spot.x": 0.45, "spot.y": 0.2, "spot.z": 0.9, "left.x": 0.42,
            "left.y": 0.2, "left.z": 0.97, "register.lines": 0.0}
    ns.update({"atan2": math.atan2, "cos": math.cos, "sin": math.sin,
               "read": lambda n: state["held"] if n == "left.held" else seen[n]})
    src = ast.Module(body=[fn], type_ignores=[])
    exec(compile(src, "item", "exec"), ns)
    try:
      ns["item"](77, 0)
    except StopIteration:
      pass
    return log
  # ...lost at the first lift, held at the second: picked twice, then carried to the scanner
  log = fly([0.0, 1.0])
  assert log.count("close_hand") == 2 and "side" in log, log
  # ...lost at both: the item goes no further, no sidestep to the scanner
  log = fly([0.0, 0.0])
  assert log.count("close_hand") == 2 and "side" not in log, log

def test_the_checkout_reference_brings_a_held_hand_in_before_a_walk_carries_it():
  """A walk's hand-over lifts a hand that holds something 2 cm and lets go of
  one whose lift does not end on its distance (`mission.CARRY_LIFT_M`): from
  a hand at the edge of its reach -- at the pick's lift's top, or where a
  reach to the window stopped short -- the lift ended "out of reach" and the
  product was let go (L's timelines from the counter: 7 products of the 43
  held into a walk, 5 of them then on the floor). So the hand is brought `BACK_IN` toward the body after the
  pick's lift, and again before the sidestep to the mat where its reach to
  the window read false -- the second reach's word deciding, where one was
  made. Read off our reference's own source: the statement before the first
  sidestep, and the window's statements run on scripted reaches and reads."""
  import ast
  from pluggybot.challenge import solutions
  item = next(s for s in solutions.LIBRARY["checkout"] if s.startswith("def item("))
  body = ast.parse(item).body[0].body
  sides = [k for k, n in enumerate(body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
           and getattr(n.value.func, "id", "") == "side"]
  assert len(sides) == 2, ast.unparse(ast.Module(body=body, type_ignores=[]))

  def run(stmts, ns):
    moved = []
    ns.update({"move_hand": lambda *a: moved.append(a) or True, "wait": lambda s: True,
               "pull": lambda *a, **kw: True,
               "read": ns.get("read") or {"left.x": 0.40, "left.y": 0.21, "left.z": 1.01}.__getitem__})
    exec(compile(ast.Module(body=stmts, type_ignores=[]), "item", "exec"), ns)
    return moved
  # ...after the pick's lift, before the sidestep to the scanner
  assert run([body[sides[0] - 1]], {}) == [("left", pytest.approx(0.40 - solutions.BACK_IN), 0.21, 1.01)]
  # ...the window: from its first reach to the sidestep to the mat
  first = next(k for k, n in enumerate(body) if isinstance(n, ast.If) and ast.unparse(n.test) == "p")

  def window(p, reaches, read_on):
    tries = iter(reaches)
    lines = {"n": 0}

    def reach(*a):
      lines["n"] += 1
      return next(tries)

    def read(name):
      if name == "register.lines":
        return 1 if lines["n"] >= read_on else 0
      return {"left.x": 0.30, "left.y": 0.20, "left.z": 1.02}[name]
    ns = {"p": p, "k": 0, "l": 0, "wx": 0.5, "wy": 0.2, "wz": 1.0, "reach": reach, "read": read}
    return run(body[first:sides[1]], ns)
  back = [("left", pytest.approx(0.30 - solutions.BACK_IN), 0.20, 1.02)]
  assert window(1, [False], read_on=1) == back           # stopped short, the code read on its way in
  assert window(1, [False, True], read_on=9) == []       # tried again and got there
  assert window(1, [False, False], read_on=9) == back    # tried again and stopped short again
  assert window(1, [True], read_on=1) == []              # got there
  assert window(0, [], read_on=0) == []                  # read before the window: no reach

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
  made, secret = maker._build("checkout", checkout.COUNTER)
  return life.tasks.offer("checkout", checkout.COUNTER, params=made, secret=secret, ttl=3000.0,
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
  assert "the candle's code 2 times" in verdict["reason"], verdict["reason"]
