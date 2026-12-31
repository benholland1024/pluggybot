"""Ladder A of issue #264: what a hand-written solution stands on -- the
humanoids' hand jobs' (#559: `challenge/solutions.py`, flown by
`scripts/solve.py --feature drawer|door|cube|chest|table`).

The rules, each pinned without a mission (docs/Testing.md):

  1. nothing under `mind/` imports a challenge's solution;
  2. an offer says where by its area's terms -- the building's address and
     the area's directions -- never a position, and a bare one carries no
     stray clause;
  3. the prompt says what a bare `return` does.
"""

import ast
import dataclasses
import math
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src" / "pluggybot"


def test_the_mind_never_imports_the_solutions():
  for path in (SRC / "mind").rglob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
      names = ([a.name for a in node.names] if isinstance(node, ast.Import)
               else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
      assert not any("solutions" in n for n in names), path
  for path in (SRC / "mind").rglob("*.py"):
    assert "solutions" not in path.read_text(), path


def test_the_offers_say_where_by_their_areas_terms_and_never_a_position(tmp_path):
  """Every ladder-B day that reached a challenge wrote a blind scout first:
  the offer said "in the lab" and nothing more. The rover's offers gave the
  props' start positions; a job gives at most its building's address and
  the area's directions (#419): each hand job's offer carries its own
  area's terms, its description no position, and a bare offer no stray
  placeholder."""
  import re

  from pluggybot.economy.tasks import KINDS, TaskBoard
  from pluggybot.home import places as addresses
  from pluggybot.lifecycle import HUMANOID_HOME, task_producer, world_targets
  from pluggybot.economy.cadence import default_cadence
  offered = list(default_cadence(HUMANOID_HOME).kinds)
  assert offered
  # ...one of each standing at once and a bare one: more than the board's cap
  board = TaskBoard(path=str(tmp_path / "t.json"), max_offered=len(offered) + 1)
  producer = task_producer(board, HUMANOID_HOME, procedures=True)
  assert list(producer.cadence.kinds) == offered
  here = world_targets(HUMANOID_HOME, procedures=True)
  for kind in offered:
    area = here[KINDS[kind].target_kind][0]
    params, secret = producer._build(kind, area)
    job = board.offer(kind, area, params=params, secret=secret, t=1.0)
    shown = job.as_context(1.0)
    assert shown["directions"] == addresses.area(area, kind)["directions"], kind
    assert shown["address"] == addresses.area(area, kind)["address"], kind
    assert not re.search(r"-?\d+\.\d+\s*,\s*-?\d+\.\d+", job.description), (
      kind, job.description)
    assert "write the procedure" in job.description, kind
  bare = board.offer(offered[0], KINDS[offered[0]].target_kind, t=2.0).description
  assert "{" not in bare and "  " not in bare and "None" not in bare
  # ...and the props' LIVE poses stay out of the context (issue #227's
  # rule): the producer is handed the places and what a draw's sentence
  # names (#736: the shelf's labels, off the draw alone), and nothing else
  assert set(producer.facts) == {"places", "words"}
  from pluggybot.home import store
  from pluggybot.lifecycle import world_config
  for t in world_config(HUMANOID_HOME)["jobs"]:
    assert producer.facts["words"](t, 3) == (store.labels(3) if t == store.SHELF else {}), t


def test_the_prompt_says_what_a_bare_return_does():
  from pluggybot.mind import overseer as ov
  rule = ov.hands_procedure_rule()
  assert "`return` (alone)" in rule and "your variables are your readout" in rule


def test_the_pass_reference_is_a_library_the_served_language_takes():
  """The place laid from the pass (#682's stage C): the procedures its runs
  call and its three runs, a piece each, compile against the served pair's
  language (calls, the hands' verbs, the maths) in one library -- each
  source inside the language's cap, the whole inside a library's -- the
  procedures they call defined first (`solutions.LIBRARY`), and only the
  runs runnable alone (the walk to the place takes the facing its run
  wants)."""
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import lang
  from pluggybot.procedure import library as lib
  library = lib.Library(world_facts(HUMANOID_HOME))
  helpers = solutions.LIBRARY["set_table_pass"]
  runs = solutions.PROCEDURES["set_table_pass"]
  for source in (*helpers, *runs):
    assert len(source) <= lang.MAX_SOURCE_CHARS
    library.define(solutions._def_name(source), source)
  assert [solutions._def_name(s) for s in runs] == ["lay_cup", "lay_plate", "lay_fork"]
  assert all(e.valid for e in library.entries.values())
  assert set(library.runnable()) == {"lay_cup", "lay_plate", "lay_fork"}


def test_the_clear_reference_is_a_library_the_served_language_takes():
  """The table cleared (#757's stage 1): the procedures its run calls, the
  walk to the place and the clear compile against the served pair's
  language in one library -- each source inside the language's cap, the
  whole inside a library's -- and only the two runs are runnable alone."""
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import lang
  from pluggybot.procedure import library as lib
  library = lib.Library(world_facts(HUMANOID_HOME))
  helpers = solutions.LIBRARY["clear_table"]
  runs = solutions.PROCEDURES["clear_table"]
  for source in (*helpers, *runs):
    assert len(source) <= lang.MAX_SOURCE_CHARS
    library.define(solutions._def_name(source), source)
  assert [solutions._def_name(s) for s in runs] == ["to_table", "clear_table"]
  assert all(e.valid for e in library.entries.values())
  assert set(library.runnable()) == {"to_table", "clear_table"}


def test_the_clear_walk_takes_its_last_step_ahead_in_two_past_0_45_m():
  """The table cleared's walk to its place is the table's (`TABLE[0]`) but
  its last step ahead, taken in two where it is over 0.45 m, as the pass's
  walk takes it, and the table's feet squared (`SQUARE`, the table's alone): a step goes 0.5 m at most, and asked 0.504-0.525 m (#757's
  rounds 1 and 5, 3 flights of 64) the step was refused, its turn left
  unread, and the walk's next line ended the run before the clear began.
  The served table reference's own walk is left as it is."""
  from pluggybot.challenge import solutions
  walk, table = solutions.CLEAR[0], solutions.TABLE[0].replace(solutions.SQUARE % "0.785", "")
  split = ("  if x > 0.45:\n    if not step(x / 2, 0):\n      pass\n"
           "    h = h + read(\"step.turn\")\n    x = x / 2\n  if not step(x, 0):\n    pass\n")
  assert walk.count(split) == 1
  assert "x / 2" not in table
  # ...and nothing else of the table's walk differs
  head, tail = walk.split(split)
  assert table.startswith(head.rsplit("\n", 2)[0]) and table.endswith(tail)


def test_every_dish_of_the_clear_is_taken_from_a_steps_keep_off_the_bin():
  """The table cleared's stand for each dish (`at(...)` before its `take`:
  how far left of the robot the card reads), at the bar's 32 set-outs: its
  middle at least a step's `STEP_LOW_M` from the bin's near wall, where a
  leg does not reach it. From 5 cm left of the second plate and in front of
  the cup the stands lay as near as 0.16 m, inside what a step keeps, and a
  leg touched the bin in 9 of 20 flights (#837, loop-1228)."""
  import re
  from pluggybot.activity import clearing as cl
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  from pluggybot.humanoid.body import STEP_LOW_M
  # `at(-W - vy, f)`: the robot `W` to the left of the piece whose offset is `v`
  pieces = {"f": "fork", "p": "plate", "q": "plate_2", "u": "cup"}
  stands = {pieces[v]: float(w or 0.0)
            for w, v in re.findall(r"\n +at\(-(?:([\d.]+) - )?([fpqu])y, f\)", solutions.CLEAR_RUN)}
  assert set(stands) == set(pieces.values())
  for k in range(32):
    so = ct.clear_set_out(k)
    # to the robot's left as it faces the table (north) is the world's west
    bin_wall = so.containers["bin"][0] - cl.BIN_IN[1] - cl.BIN_WALL
    for piece, left in stands.items():
      gap = bin_wall - (so.pieces[piece][0] - left)
      assert gap >= STEP_LOW_M, (k, piece, round(gap, 3))


def _clear_procedure(name: str):
  """The table cleared's def `name` as the served world's language compiles it (`solutions.CLEAR`'s library
  defined in full), with the facts it was compiled on."""
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["clear_table"], *solutions.PROCEDURES["clear_table"]):
    library.define(solutions._def_name(source), source)
  return library.entries[name].procedure, facts


def _clear_walk(monkeypatch, name: str, args: tuple, cards: list, until: str = "", tags: dict | None = None,
                refuse: dict | None = None) -> list:
  """The table cleared's def `name` handed `args`, run by the language's own evaluator to its end or through its
  first `until`: every verb and call it makes, in order, each with its worked-out arguments. The card's tag (93)
  reads `cards` in turn (its edge `ex`, `ey`), the last again thereafter, and a tag in `tags` its own looks so (a
  look None reads nothing). Every verb it tests does what it said but the calls `refuse` names (a verb's name to
  the indices of its calls refused); no other tag is in the picture; a def it calls is not run."""
  from types import SimpleNamespace
  from pluggybot.procedure import axes, lang
  proc, facts = _clear_procedure(name)
  seen, made = {}, []
  looks = {93: list(cards), **{t: list(v) for t, v in (tags or {}).items()}}
  for k in ("x", "y", "z", "nx", "ny", "ex", "ey"):
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, k=k: seen[k]))
  env = dict(zip(proc.params, args))

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def verb(st):
    got = {k: v[1] if isinstance(v, tuple) and v[0] == "str" else value(v) for k, v in st[2].items()}
    n = sum(v == st[1] for v, _ in made)
    made.append((st[1], got))
    if st[1] == until:
      raise StopIteration
    if n in (refuse or {}).get(st[1], ()):
      return False
    if st[1] == "spot":
      views = looks.get(got["tag"])
      look = (views.pop(0) if len(views) > 1 else views[0]) if views else None
      if look is None:
        return False
      seen.clear()
      seen.update(look)
    return True

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] in ("verb", "call"):
        verb(st)
      elif st[0] == "while":
        while lang._truth(value(st[1])):
          walk(st[2])
      elif st[0] == "if":
        for cond, then in st[1]:
          if cond[0] == "try":
            ok = verb(cond[2])
            held = (not ok) if cond[1] else ok
          else:
            held = lang._truth(value(cond))
          if held:
            walk(then)
            break
        else:
          walk(st[2])
  try:
    walk(proc.body)
  except StopIteration:
    pass
  return made


def _clear_first_reach(monkeypatch, name: str, args: tuple, card: dict) -> dict:
  """The table cleared's def `name` handed `args`, the card's tag (93) read at `card`, run through its first
  `reach` (`_clear_walk`): that reach's worked-out arguments."""
  made = _clear_walk(monkeypatch, name, args, [card], until="reach")
  assert made and made[-1][0] == "reach", f"{name} reached nothing"
  return made[-1][1]


def _folded(a0: float, turn: float) -> float:
  """The card's edge's change since a look at `a0`, the edge now at `a0 + turn`, as the reference folds it (to
  within 45 deg, by 1.571)."""
  d = math.atan2(math.sin(a0 + turn), math.cos(a0 + turn)) - a0
  while d > 0.785:
    d -= 1.571
  while d < -0.785:
    d += 1.571
  return d


def _turned(off: tuple, a0: float, turn: float) -> tuple:
  """`off` turned by the card's edge's change `turn` as the reference folds it (`_folded`)."""
  d = _folded(a0, turn)
  return off[0] * math.cos(d) - off[1] * math.sin(d), off[0] * math.sin(d) + off[1] * math.cos(d)


#: The card's edge at a look (`a0`) and its turn since, as the table cleared's pins try them: none, the stance
#: turned clockwise as it drifts (by plate 90's take -0.4 to -24.4 deg over 96 flights), the edge read on the
#: other sign, and the edge read half a turn round.
CLEAR_TURNS = ((1.55, 0.0), (1.55, math.radians(-9.0)), (-1.58, math.radians(7.0)),
               (1.55, math.radians(-9.0) + math.pi))


def test_the_clear_takes_a_look_s_offset_turned_by_the_card_s_edge_since(monkeypatch):
  """#757's stage 1 (the loop of 11-30's A14, round 2): the reference measures each piece against the card at a
  look from 0.3 m back and adds that offset to the card as read at the take -- the stance turned in between,
  and added unturned, plate 90's aim ran with the turn at 0.26-0.29 cm a degree across the reach (r -0.91 to
  -0.95) and plate 94's at 0.42-0.51 along it. So the offset is turned by the card's horizontal edge's change
  since the look (folded to within 45 deg: the edge's sign is the tag's), read off the same look that places
  the card: turned, neither ran with the turn (r 0.03-0.43, medians 0.2 cm). Off the reference's own source,
  run by the language."""
  off = (-0.15, -0.06)
  for a0, turn in CLEAR_TURNS:
    a = a0 + turn
    card = {"x": 0.50, "y": 0.02, "z": 0.775, "nx": -1.0, "ny": 0.0, "ex": math.cos(a), "ey": math.sin(a)}
    got = _clear_first_reach(monkeypatch, "take", (0, off[0], off[1], 0.0, a0), card)
    dx, dy = _turned(off, a0, turn)
    assert math.isclose(got["x"], card["x"] + dx, abs_tol=1e-9) and \
      math.isclose(got["y"], card["y"] + dy + 0.066, abs_tol=1e-9), (a0, turn, got)


def test_the_clear_trashes_at_a_look_s_offset_turned_by_the_card_s_edge_since(monkeypatch):
  """The same for the napkin's (#757's stage 1, A14's round 2): its offset from the card, measured at the run's
  first look, is turned by the card's edge's change since -- added unturned, its aim ran with the turn at 0.46
  cm a degree along the reach (r +0.97); turned, -0.02 (r -0.16)."""
  off = (0.03, -0.13)
  for a0, turn in CLEAR_TURNS:
    a = a0 + turn
    card = {"x": 0.45, "y": 0.10, "z": 0.775, "nx": -1.0, "ny": 0.0, "ex": math.cos(a), "ey": math.sin(a)}
    got = _clear_first_reach(monkeypatch, "trash", (0, off[0], off[1], 0.80, 0.2, -0.4, 0, a0), card)
    dx, dy = _turned(off, a0, turn)
    assert math.isclose(got["x"], card["x"] + dx, abs_tol=1e-9) and \
      math.isclose(got["y"], card["y"] + dy, abs_tol=1e-9) and math.isclose(got["z"], 0.90), (a0, turn, got)


def test_the_clear_aims_the_napkin_at_its_look_1_1_cm_to_the_left():
  """The run's napkin (#757's stage 1, A14's round 2): its first aim is its look's own offset from the card,
  with nothing more along the reach -- the 2.5 cm further in that placed 28 of 32 on the older tree was making
  up for the stance's turn, which the trash now takes off, and over-aimed where the stance had not turned (7 of
  round 1's 8 misses) -- and 1.1 cm to the robot's left: where the stance had not turned, the aim stood 1.59 cm
  to the right of the napkin's middle (round 1's 32 flights, residual sd 0.57), every napkin aimed 1.4 cm or
  more right was missed, and the 1.1 cm (tuned on round 1's draws) left -0.12 cm on round 2's fresh ones. The
  run's call of `trash` with the napkin's tag, its arguments worked out with every look's offset 0."""
  from types import SimpleNamespace
  from pluggybot.procedure import lang
  proc, facts = _clear_procedure("clear_table")
  calls = [st for st in proc.body if st[0] == "call" and st[1] == "trash"]
  env = {k: 0.0 for k in ("nx", "ny", "nz", "bx", "by", "f")}
  got = [{k: lang._eval(v, env, SimpleNamespace(), facts) for k, v in st[2].items()} for st in calls]
  napkin = [g for g in got if g["t"] == 0]
  assert len(napkin) == 1, got
  assert (napkin[0]["x"], napkin[0]["y"], napkin[0]["z"]) == (0.0, 0.011, 0.026), napkin


def test_the_clear_aims_a_cup_its_hover_s_look_missed_0_6_cm_to_the_right(monkeypatch):
  """#837: where the look from over the cup reads nothing, the hand goes where the reach's reckoning puts the cup;
  the feet turn left until it sets off down, and a jaw came down on the lid. So there, over the cup and on the way
  down alike, it is aimed 0.6 cm to the robot's right, once, whether the look from the stance had read it or not -- and
  nowhere else: a cup whose look reads, the fork whatever its look does (its own 2.5 cm back along its handle) and a
  plate go where they went, to the last bit. The reference's own source, run by the language."""
  from types import SimpleNamespace
  from pluggybot.procedure import axes
  moved = {"reach.dx": 0.006, "reach.dy": -0.004, "reach.turn": math.radians(-1.5), "left.z": 0.90}
  for k, v in moved.items():
    monkeypatch.setitem(axes.SENSORS, k, SimpleNamespace(read=lambda life, v=v: v))
  a0 = 1.55
  card = {"x": 0.50, "y": 0.02, "z": 0.775, "nx": -1.0, "ny": 0.0, "ex": math.cos(a0), "ey": math.sin(a0)}
  first = {"x": 0.452, "y": 0.043, "z": 0.815, "ex": 1.0, "ey": 0.0}
  hover = {"x": 0.449, "y": 0.036, "z": 0.815, "ex": 1.0, "ey": 0.0}

  def reckoned(x, y):
    a, b, t = x - moved["reach.dx"], y - moved["reach.dy"], moved["reach.turn"]
    return a * math.cos(t) + b * math.sin(t), b * math.cos(t) - a * math.sin(t)

  def aims(g, looks):
    """Where the hand is sent over the piece, and where its descent goes (the fork's is a pull straight down)."""
    made = _clear_walk(monkeypatch, "take", (g, 0.0, 0.0, 0.0, a0), [card], until="close_hand",
                       tags={93 - g: looks} if g else None)
    assert [v for v, _ in made][-3:] == ["go", "pull" if g == 1 else "move_hand", "close_hand"], (g, looks, made)
    return [(got["x"], got["y"]) for v, got in made if v in ("go", "move_hand")]

  for g, n in ((1, 1), (2, 2)):
    assert aims(g, [first, hover]) == [(hover["x"] - 0.025 * (g == 1), hover["y"])] * n, g
  assert aims(1, [first, None]) == [reckoned(first["x"] - 0.025, first["y"])]
  assert aims(0, None) == [reckoned(card["x"], card["y"] + 0.066)] * 2
  for looks, at in (([first, None], first), ([None], card)):  # neither look reads: off the card
    x, y = reckoned(at["x"], at["y"])
    got = aims(2, looks)
    assert len(got) == 2 and all(p[0] == x and math.isclose(p[1], y - 0.006, abs_tol=1e-9) for p in got), (got, x, y)
  made = _clear_walk(monkeypatch, "take", (2, 0.0, 0.0, 0.0, a0), [card], tags={91: [first, None]},
                     refuse={"close_hand": {0}})
  verbs = [v for v, _ in made]  # closed on nothing, the hand closes again where it is: a plate's alone moves first
  assert verbs[verbs.index("close_hand"):] == ["close_hand", "open_hand", "close_hand", "pull"], verbs


def _clear_run_calls(name: str, env: dict) -> list:
  """The run's calls of its def `name`, wherever it makes them, in order, each argument worked out with `env`."""
  from types import SimpleNamespace
  from pluggybot.procedure import lang
  proc, facts = _clear_procedure("clear_table")
  calls = []

  def find(node):
    if isinstance(node, tuple) and len(node) > 2 and node[:2] == ("call", name):
      calls.append({k: lang._eval(v, env, SimpleNamespace(), facts) for k, v in node[2].items()})
    elif isinstance(node, (tuple, list)):
      for part in node:
        find(part)
  find(proc.body)
  return calls


def test_the_clear_s_open_fingers_come_down_clear_of_the_place_card(monkeypatch):
  """#837: the left hand comes down over the fork with its jaws open, its fingers tilted ahead, and the place card
  stands upright with its end 3.5-4.5 cm to the fork's left. Aimed at the fork's own tag, the finger on that side
  came down on the card -- at 529 of 600 set-outs by their geometry alone --, and where it caught there the hand
  stayed 6 cm too high and closed on nothing, twice: 5 forks of 200 clears, and a fall. So the fork is taken 2.5 cm
  behind its middle, along its handle, where both open fingers keep 0.5 cm off the card wherever the set-out's draw
  can put the fork (2.0 cm keeps 0.2), and the hand lays it where it did before, the fork as much deeper in the tray.
  Off the reference's own source, run by the language."""
  from types import SimpleNamespace
  import numpy as np
  from pluggybot.activity import dishware as dw
  from pluggybot.evaluation import counter as ct
  from pluggybot.humanoid import parts
  from pluggybot.procedure import axes
  over = ct.TABLE_H + 0.11
  monkeypatch.setitem(axes.SENSORS, "left.z", SimpleNamespace(read=lambda life: over))
  a0 = 1.55
  card = {"x": 0.50, "y": 0.02, "z": 0.775, "nx": -1.0, "ny": 0.0, "ex": math.cos(a0), "ey": math.sin(a0)}
  (x0, y0), (dx, dy), most = ct.CLEAR_SOURCES["fork"]
  half, grid = parts.GRIPPER.pad_half, np.linspace(-1.0, 1.0, 9)
  finger = np.array([(u * half[0], v * half[1], w * half[2]) for u in grid for v in grid for w in grid])
  for a in (-most, 0.0, most):
    look = {"x": 0.47, "y": -0.01, "z": ct.TABLE_H + 2 * dw.HANDLE[2], "ex": math.cos(a), "ey": math.sin(a)}
    made = _clear_walk(monkeypatch, "take", (1, 0.0, 0.0, 0.0, a0), [card], until="close_hand", tags={92: [look]})
    reach, go, down = (next(got for v, got in made if v == verb) for verb in ("reach", "go", "pull"))
    aim = np.array([go["x"] - look["x"], go["y"] - look["y"], over - down["distance"] - ct.TABLE_H])
    assert np.allclose((reach["x"] - look["x"], reach["y"] - look["y"]), aim[:2]), (a, reach, aim)  # the hover too
    # the hand's frame (`steps._grip_turn`): the jaws slide along x, the fingers point along -z
    x = np.array([reach["jx"], reach["jy"], reach["jz"]])
    z = -np.array([reach["fx"], reach["fy"], reach["fz"]])
    turn = np.array([x, np.cross(z, x), z])
    for jaw in (1, -1):  # each open jaw's finger, off the grip's middle
      at = aim + (finger + (jaw * (half[0] + parts.GRIPPER.stroke / 2), 0.0, 0.0)) @ turn
      for fx in (x0 - dx, x0 + dx):
        for fy in (y0 - dy, y0 + dy):
          p = np.abs(at + (fx - ct.CARD_IN, fy, -dw.CARD[2])) - (dw.CARD[1], dw.CARD[0], dw.CARD[2])
          near = float(np.linalg.norm(np.maximum(p, 0.0), axis=1).min())
          assert near >= 0.005, f"the fork at {fx:.3f}, {fy:.3f} turned {a:.3f}: {100 * near:.2f} cm off the card"
    assert np.allclose(aim[:2], (-0.025 * math.cos(a), -0.025 * math.sin(a))), (a, aim)
  env = {k: 0.0 for k in ("tx", "ty", "f")}
  # ...and the hand lays it where it did when it held the middle (sent nearer, a sidestep was refused by camera)
  assert [c["u"] for c in _clear_run_calls("put", env) if c["g"] == 1] == [0.0]


def test_the_clear_takes_the_can_again_a_step_right_where_its_descent_is_refused(monkeypatch):
  """#757's round 3 (the loop of 12-07's A23): from the hover over the can, 0.31-0.35 m to the stance's right,
  the descent was refused out of reach on 8 of the release candidate's 128 flights (its bar and two dev rounds,
  alike on the other tree of each) -- out of the hover's crouch the carry chose a posture that stood the body
  up, and the arm reached no further from any posture it held -- and the can was lost in all 8, the retry there
  failing alike in 7. So a
  descent refused draws the hand back, steps 7 cm right, reads the can again and takes it from a hover 6 cm
  over that look (where the look reads nothing, where the step's own reckoning puts it); a descent that arrives,
  a hover refused, and the napkin's take (taken off the card, never off a look of its own) go as they went. Off
  the reference's own source, run by the language."""
  from types import SimpleNamespace
  from pluggybot.procedure import axes
  went = {"step.dx": -0.004, "step.dy": -0.066, "right.held": 0.0}
  for k, v in went.items():
    monkeypatch.setitem(axes.SENSORS, k, SimpleNamespace(read=lambda life, v=v: v))
  a0 = 1.55
  card = {"x": 0.45, "y": 0.10, "z": 0.775, "nx": -1.0, "ny": 0.0, "ex": math.cos(a0), "ey": math.sin(a0)}
  first = {"x": 0.44, "y": -0.33, "z": 0.80}
  hover = {"x": 0.441, "y": -0.335, "z": 0.83}
  again = {"x": 0.443, "y": -0.262, "z": 0.801}
  can = (95, 0, 0, 0, 0.1, -0.5, -0.12, a0)

  def walk(args, looks, refuse=None):
    made = _clear_walk(monkeypatch, "trash", args, [card], until="close_hand", tags={95: looks}, refuse=refuse)
    return [v for v, _ in made], made

  took = ["spot", "spot", "move", "move", "open_hand", "reach", "spot", "go", "move_hand"]
  verbs, made = walk(can, [first, hover])
  assert verbs == [*took, "close_hand"], verbs
  for looks, at in (([first, hover, again], (again["x"], again["y"], again["z"] - 0.015)),
                    ([first, hover, None], (hover["x"] + 0.004, hover["y"] + 0.066, first["z"] - 0.015)),
                    ([first, None, None], (first["x"] + 0.004, first["y"] + 0.066, first["z"] - 0.015))):
    verbs, made = walk(can, looks, refuse={"move_hand": {0}})
    i = len(took) - 1
    assert verbs == [*took, "withdraw", "step", "spot", "move", "move", "open_hand", "reach", "move_hand",
                     "close_hand"], (looks, verbs)
    step, look, reach, down = made[i + 2][1], made[i + 3][1], made[i + 7][1], made[i + 8][1]
    assert (step["ahead"], step["left"], "turn" in step, look["tag"]) == (0, -0.07, False, 95), (step, look)
    assert all(math.isclose(reach[k], v + (0.06 if k == "z" else 0), abs_tol=1e-9) and
               math.isclose(down[k], v, abs_tol=1e-9) for k, v in zip("xyz", at)), (looks, reach, down)
  verbs, _ = walk(can, [first, hover], refuse={"reach": {0}})
  assert verbs == [*took[:6], "withdraw"], verbs
  verbs, _ = walk((0, 0.03, -0.13, 0.80, 0.2, -0.4, 0, a0), [first], refuse={"move_hand": {0}})
  assert verbs == ["spot", "move", "move", "open_hand", "reach", "go", "move_hand", "close_hand"], verbs


def test_the_clear_turns_square_to_its_first_look_before_each_step_aside(monkeypatch):
  """#757's stage 1 (the loop of 11-30's A14, round 3): the stance drifts clockwise 2-7 deg at nearly every step
  and withdraw, and every flight whose fork take came with it turned past 15 deg since the run's first look
  failed (15 of 15 over rounds 1-3 and the bar of f1f1bf06, 4 of them falling); and the cup's look from its
  hover failed only past 5 deg (5.1-13.0), where its reach turned the waist 45 deg right, not 30, and the
  head with it. So `at` reads the
  card's edge against its angle at the run's first look (`a0`) and, where it has turned more than 0.03 rad
  (1.7 deg; folded to within 45 deg), turns the stance back by that much and looks again before its step
  across: by the fork's take the median turn went 4.78 -> 0.93 deg, the cup's look read 32 of 32 where 22 of
  31, and 28 of 32 passed where 22, falls 1 -> 0 (draws 6116-6147). Off the reference's own source, run by the
  language."""
  w = -0.10
  for a0, turn in CLEAR_TURNS + ((1.55, math.radians(1.5)), (1.55, math.radians(-2.0))):
    a = a0 + turn
    first = {"x": 0.50, "y": 0.02, "z": 0.775, "nx": -1.0, "ny": 0.0, "ex": math.cos(a), "ey": math.sin(a)}
    again = dict(first, y=0.06, ex=math.cos(a0), ey=math.sin(a0))
    made = _clear_walk(monkeypatch, "at", (w, a0), [first, again])
    e2 = _folded(a0, turn)
    if abs(e2) > 0.03:
      assert [v for v, _ in made] == ["spot", "step", "spot", "step"], (a0, turn, made)
      back, across = made[1][1], made[3][1]
      assert math.isclose(back["turn"], e2, abs_tol=1e-9) and back["ahead"] == 0 and back["left"] == 0, \
        (a0, turn, back)
      assert math.isclose(across["left"], again["y"] - w, abs_tol=1e-9), (a0, turn, across)
    else:
      assert [v for v, _ in made] == ["spot", "step"], (a0, turn, made)
      assert "turn" not in made[1][1] and math.isclose(made[1][1]["left"], first["y"] - w, abs_tol=1e-9), \
        (a0, turn, made)


def test_the_clear_squares_every_step_aside_to_the_run_s_first_look():
  """...and the run hands each of its seven `at` calls the card's edge as its first look read it (`f`), never the
  second look's (`f2`, which turns only the second plate's offset): one heading the stance is held to all the
  way through the run."""
  from types import SimpleNamespace
  from pluggybot.procedure import lang
  proc, facts = _clear_procedure("clear_table")
  calls = []

  def find(node):
    if isinstance(node, tuple) and len(node) > 2 and node[:2] == ("call", "at"):
      calls.append(node)
    if isinstance(node, (tuple, list)):
      for part in node:
        find(part)
  find(proc.body)
  env = {k: 0.0 for k in ("ny", "ay", "fy", "py", "qy", "uy")}
  env.update(f=0.37, f2=-0.29)
  got = [{k: lang._eval(v, env, SimpleNamespace(), facts) for k, v in st[2].items()} for st in calls]
  assert len(got) == 7 and all(g.get("a0") == 0.37 for g in got), got


def _pass_cup_grip():
  """The pass reference's cup grip as its source says it: how far short of
  the cup's middle it is aimed along the fingers' way, how far under the
  lid, and the fingers' tilt down from level, rad."""
  import math
  from pluggybot.challenge import solutions
  tree = ast.parse(solutions.PROCEDURES["set_table_pass"][0])
  said = {}
  for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
      v, off = node.value, 0.0
      if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Sub) and isinstance(v.right, ast.Constant):
        v, off = v.left, v.right.value
      if (isinstance(v, ast.Call) and getattr(v.func, "id", "") == "read"
          and isinstance(v.args[0], ast.Constant)):
        said.setdefault(v.args[0].value, off)
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "reach" and "f" not in said:
      fx, _, fz = (ast.literal_eval(a) for a in node.args[4:7])
      said["f"] = math.atan2(-fz, fx)
  return said["spot.x"], said["spot.z"], said["f"]


def test_the_pass_cup_is_gripped_across_each_pads_width_off_its_tips():
  """#682's open item 2, the cup's creep: a cup gripped from above by
  fingers tilted down touches each pad along the line of its side, and
  that line crosses the pad's face where the grip is aimed along the
  fingers' way. Aimed 2.5 cm short of the cup's middle (b531491), the line
  met each pad only at its fingertip's corner -- one contact a pad (a
  contact trace: grip frame z -0.035..-0.040, the tips at -0.040), a pivot
  about the jaws' line -- and carried, the cup crept out of the jaws in 20
  of 32 flights on each walker; aimed at its middle, the line crosses the
  pad's width away from the tips (the trace's two contacts a pad: z -0.023
  and +0.007) and none of 64 let go. Off the reference's own source, the
  gripper's pads and the cup's drawing."""
  import math
  from pluggybot.activity import dishware as dw
  from pluggybot.humanoid import parts
  short, under, tilt = _pass_cup_grip()
  wy, wz = parts.GRIPPER.pad_half[1:]          # across the pad, along the finger
  c, s = math.cos(tilt), math.sin(tilt)
  h = dw.CUP_H - under                         # the grip over the cup's foot
  # the cup's foot in the grip frame (z back up the fingers, y across them),
  # its side's line on the pad's face, t up the cup's axis
  y0, z0 = h * c - short * s, -(short * c + h * s)
  on = [t / 1000 for t in range(int(dw.CUP_H * 1000) + 1)
        if abs(y0 - t / 1000 * c) <= wy and abs(z0 + t / 1000 * s) <= wz]
  assert on, "the cup's side never meets the pads"
  zs = [z0 + t * s for t in on]
  assert min(zs) + wz >= 0.01, f"its side meets each pad {100 * (min(zs) + wz):.1f} cm from the fingertips"
  assert on[-1] - on[0] >= 0.02, f"its side lies along {100 * (on[-1] - on[0]):.1f} cm of each pad"


def _first_step(walk: str, looks: list) -> tuple[tuple, int]:
  """The first step a hand job's walk asks past its first look, and how many
  looks came before it: its source run as the Python it also is, each `spot`
  answering the next of `looks` (x, y and the slant of its normal; None reads
  nothing, and its readings are gone)."""
  seen, count, steps = {}, [0], []

  def spot(tag):
    look = looks[min(count[0], len(looks) - 1)]
    count[0] += 1
    seen.clear()
    if look is not None:
      x, y, slant = look
      seen.update({"spot.x": x, "spot.y": y, "spot.nx": math.cos(slant), "spot.ny": math.sin(slant)})
    return look is not None

  def step(ahead, left, turn=0.0):
    if count[0]:
      steps.append(((ahead, left, turn), count[0]))
      raise StopIteration
    return True

  def read(name):
    return seen[name] if name.startswith("spot.") else 0.0
  scope = {"budget": lambda **kw: None, "find": lambda *a: True, "drive_to": lambda *a: True,
           "face": lambda *a: True, "spot": spot, "step": step, "read": read,
           "sin": math.sin, "cos": math.cos, "atan2": math.atan2}
  exec(walk, scope)
  with pytest.raises(StopIteration):
    scope[walk.split("(")[0].removeprefix("def ")]()
  return steps[0]


@pytest.mark.parametrize("prop", ["DOOR", "DRAWER", "CUBE", "CHEST"])
def test_a_walk_to_a_handle_looks_again_where_its_first_slant_is_a_mirrors(prop):
  """#837: a tag 20 px across fits two facings, and the mirrored one stepped
  the robot 0.28-0.46 m aside (SimNotes, "A tag read in the mirror")."""
  from pluggybot.challenge import solutions
  walk = getattr(solutions, prop)[0]
  true, mirror = (0.90, 0.10, 0.10), (0.91, 0.11, 0.98)     # rad: door store 0's two
  want, once = _first_step(walk, [true])
  assert once == 1                                          # read right: one look, as ever
  assert _first_step(walk, [mirror, true]) == (want, 2)
  assert _first_step(walk, [mirror, mirror, true]) == (want, 3)
  # slanted for good: twice more at most, then the last look's own word
  slanted, looks = _first_step(walk, [(0.90, 0.10, 0.40)])
  assert looks == 3 and slanted[2] == pytest.approx(want[2] + 0.30)
  # a look that reads nothing leaves what was read
  assert _first_step(walk, [(0.90, 0.10, 0.40), None]) == (slanted, 3)


def test_a_reference_source_with_no_def_is_refused_by_name():
  """`job_routine` defines each source under its first def's name: one with
  none is a ValueError saying so (the second review of #682's stage C) --
  never a StopIteration, which inside the routine is an opaque RuntimeError."""
  import pytest
  from pluggybot.challenge import solutions
  with pytest.raises(ValueError, match="no def"):
    solutions._def_name("x = 1\n")
  assert solutions._def_name(solutions.PASS[0]) == "lay_cup"


def test_solve_refuses_a_feature_whose_kind_has_no_reference(monkeypatch):
  """`scripts/solve.py` refuses a feature whose kind has no hand-written
  reference (`refused`; #682's stage C, the full task, its review): unrefused,
  the job was offered, set out and claimed, and its run raised KeyError at
  `PROCEDURES` -- and it flies every feature whose kind has one."""
  from pathlib import Path
  from pluggybot.challenge import solutions
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  for feature, (kind, _) in solve.HAND_JOBS.items():
    assert (solve.refused(feature) is None) == (kind in solutions.PROCEDURES), feature
  monkeypatch.delitem(solutions.PROCEDURES, "set_table_pass")
  assert "no reference is written for set_table_pass" in solve.refused("pass")


@pytest.mark.parametrize("one", [["--strip"], ["--record", "x.jsonl.gz"]],
                         ids=["strip", "record"])
def test_solve_names_every_start_one_flight_may_take(monkeypatch, capsys, one):
  """`--view`, `--strip` and `--record` fly one flight, so `--from tour` is
  refused -- and the refusal names every start one flight may take, the
  pass's and the kitchen shelf's among them (#682's stage C, the full task,
  its review: it said "station or store", two of four)."""
  import sys
  from pathlib import Path
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  monkeypatch.setattr(sys, "argv", ["solve.py", "--feature", "kitchen", "--from", "tour", *one])
  with pytest.raises(SystemExit):
    solve.main()
  said = capsys.readouterr().err
  for start in ("station", "store", "pass", "shelf", "cart"):
    assert start in said.split("fly one:")[1], said


def test_a_recorded_flight_is_the_house_the_site_draws(monkeypatch, tmp_path):
  """`solve.py --record` (rooftop-media-2026 #525: the table laid, for a
  video): a flight's stream names the house the site draws, `home_humanoid`
  and its one robot -- a pair's name would draw a second robot standing
  beside the first -- carries the job's moments and the robot's narration
  between its frames, and has the house's scene beside it, the committed
  fixture's, which the site replays it against."""
  import gzip
  import json
  from pathlib import Path
  from pluggybot.economy.scoring import evaluate
  from pluggybot.home import restaurant
  from pluggybot.lifecycle import HUMANOID_HOME, task_producer
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import solve
  life, _ = solve.hand_life(str(tmp_path), "station", noise="test")
  out = tmp_path / "kept" / "telemetry.home_humanoid.jsonl.gz"
  recorder = solve.record_flight(life, str(out))
  try:
    # ...the table's job as `challenge.solutions.job_routine` offers it
    made, secret = task_producer(life.tasks, HUMANOID_HOME, procedures=True)._build(
      "set_table", restaurant.TABLE)
    task = life.tasks.offer("set_table", restaurant.TABLE, params=made, secret=secret,
                            ttl=3000.0, t=float(life.data.time))
    assert life._claim_task(task.id)
    life.body.run(life.body.hold_routine(0.2))
    life._say("laid")
    life.tasks.resolve(task.id, evaluate("set_table", {}), t=float(life.data.time))
  finally:
    recorder.close()
    life.body.close()
  lines = [json.loads(line) for line in gzip.open(out, "rt")]
  header = lines[0]
  assert header["type"] == "header" and header["model"] == HUMANOID_HOME
  assert list(header["robots"]) == ["pluggybot"] and header["accepts"] == []
  said = [m.get("type") for m in lines]
  for kind in ("task_offered", "task_claimed", "task_resolved", "event"):
    assert kind in said, kind
  assert any(m.get("key") for m in lines if "type" not in m), "no keyframe"
  fixture = Path(__file__).resolve().parents[1] / "protocol" / "scene.home_humanoid.json"
  assert (json.loads((out.parent / "scene.home_humanoid.json").read_text())
          == json.loads(fixture.read_text()))
  assert any((out.parent / "textures").glob("*.png"))


def _calls(source: str) -> list[tuple[str, list]]:
  """A source's calls in the order they are written: each verb's name and
  its arguments, a constant as its value and anything else as its text."""
  out = []
  for node in ast.walk(ast.parse(source)):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
      args = [a.value if isinstance(a, ast.Constant) else ast.unparse(a) for a in node.args]
      out.append(((node.lineno, node.col_offset), node.func.id, args))
  return [(name, args) for _, name, args in sorted(out)]


def _index(calls: list, test, what: str, start: int = 0) -> int:
  """The first of `calls` from `start` that passes `test` -- a source
  without one fails saying which, never a StopIteration."""
  i = next((j for j in range(start, len(calls)) if test(calls[j])), None)
  assert i is not None, f"the reference's source has no {what}"
  return i


def test_the_pass_plate_is_eased_before_it_is_let_go():
  """#682's stage C, round 3: the plate tilts in its jaws as it is carried
  (2-28 deg at its put-down's hover), and the descent's touch flattens most
  of them; one still tilted 10-24 deg was let go 1.5-3.7 cm over the table
  and came down at 0.5-0.63 m/s, a drop. Eased to the gripper's least
  squeeze first, the same flights settled flat in the jaws and were let go
  at the table's top (SimNotes, "The place laid from the pass"). Off the
  reference's own source: the plate's let-go at the place -- the first
  after its walk there; the hand opens again only empty, to take the plate
  again (`PASS_CHECK`) -- follows a shut at the least squeeze, and so does
  a piece's let-go once moved again (`fix`)."""
  from pluggybot.challenge import solutions
  from pluggybot.procedure import steps
  calls = _calls(solutions.PROCEDURES["set_table_pass"][1])
  after = calls[_index(calls, lambda c: c[0] == "to_place", "walk to the place"):]
  let_gos = [i for i, (n, a) in enumerate(after) if n == "open_hand" and a == ["left"]]
  assert let_gos, "the plate is never let go at the place"
  before = [c for c in after[:let_gos[0]] if c[0] in steps.HANDS_VERBS and c[1][:1] == ["left"]]
  last = before[-1][0] if before else "nothing"
  assert last == "close_hand", f"the plate is let go straight after {last}"
  assert before[-1][1][1] <= steps._GRIP.lo + 1e-9, f"eased to {before[-1][1][1]} N, not the least squeeze"
  fix = _calls(solutions.PASS_FIX)
  opened = _index(fix, lambda c: c[0] == "open_hand", "let-go in fix")
  shut = [c for c in fix[:opened] if c[0] in steps.HANDS_VERBS][-1]
  assert shut[0] == "close_hand" and shut[1][1] <= steps._GRIP.lo + 1e-9, shut


def _hand_moves(source: str, hand: str) -> list[tuple[str, list]]:
  """The verbs and procedures a run calls on `hand`, in order: a hand verb
  whose first argument is the hand, or `go` (the reference's own, a move
  of the hand it is passed)."""
  from pluggybot.procedure import steps
  return [(n, a) for n, a in _calls(source)
          if (n in steps.HANDS_VERBS or n == "go") and a[:1] == [hand]]


def test_the_pass_plate_is_brought_back_from_the_pass_by_a_position_move():
  """#682's stage C, round 3: the plate gripped at the pass is brought back
  over the counter's edge before the walk -- far enough that the walk's
  hand-over does not strike the counter with it (from the table check's
  stance it struck in 30 of 32 legs and tilted in its jaws) -- and brought
  back by `pull` (a force move, `go`'s) further than about 0.22 m the robot
  fell: pulled back 0.26-0.30 m, 12 of 50, its posture taken again as the
  arm missed (a 20 cm crouch, a 31 deg bow over the counter and a 15 deg
  waist turn, traced). By `move_hand`, one posture for the whole path (a
  crouch, no bow), the plate taken from 0.50 m and brought back to 0.23
  stood in 32 of 32 and laid 23 where the table check's stance laid 17
  (SimNotes, "The place laid from the pass"); since round 5 in two such
  moves (the next test). Off the reference's own source: what the plate's
  hand does after the lift that takes it off the pass is a position move."""
  from pluggybot.challenge import solutions
  moves = _hand_moves(solutions.PROCEDURES["set_table_pass"][1], "left")
  shut = _index(moves, lambda m: m[0] == "close_hand", "shut on the plate at the pass")
  lift = _index(moves, lambda m: m[0] == "pull", "lift off the pass", start=shut + 1)
  back = moves[lift + 1][0] if lift + 1 < len(moves) else "nothing"
  assert back == "move_hand", f"the plate is brought back by {back}"


def _plate_run():
  """The pass reference's plate run compiled as the library compiles it
  (its callees defined first), and the world's facts."""
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["set_table_pass"], solutions.PROCEDURES["set_table_pass"][1]):
    library.define(solutions._def_name(source), source)
  return library.entries["lay_plate"].procedure.body, facts


def _plate_pull_back(monkeypatch, run, gx: float, gy: float, gz: float = 1.0) -> list:
  """The plate's pull-back off the pass as the language runs it (`run`,
  `_plate_run`'s) for a grip at (gx, gy, gz) in the stance frame: its
  statements from the lift off the pass to the walk to the place worked out
  by the language's own evaluator (`lang._eval`), the hand read where its
  moves left it; every `move_hand` of the left hand is recorded where it was
  asked to go, taken as arrived. A statement the walk does not know fails,
  never one followed otherwise."""
  from types import SimpleNamespace
  from pluggybot.procedure import axes, lang
  body, facts = run
  hand = {"left.x": gx, "left.y": gy, "left.z": gz}
  for k in hand:
    monkeypatch.setitem(axes.SENSORS, k, SimpleNamespace(read=lambda life, k=k: hand[k]))
  env: dict = {}
  moves = []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def moved(verb, args):
    if verb == "move_hand" and args["hand"] == ("str", "left"):
      x, y, z = (value(args[a]) for a in ("x", "y", "z"))
      moves.append((x, y, z))
      hand.update({"left.x": x, "left.y": y, "left.z": z})

  def run(stmts) -> bool:
    """True once the walk to the place is reached."""
    for s in stmts:
      if s[0] == "verb":
        moved(s[1], s[2])
      elif s[0] == "set":
        env[s[1]] = value(s[2])
      elif s[0] == "if":
        for cond, body in s[1]:
          if cond[0] == "try":
            assert cond[2][0] == "verb", f"the pull-back tests a {cond[2][0]}"
            moved(cond[2][1], cond[2][2])
            held = not cond[1]  # the verb did what it said
          else:
            held = lang._truth(value(cond))
          if held:
            if run(body):
              return True
            break
        else:
          if run(s[2]):
            return True
      elif s[0] == "call" and s[1] == "to_place":
        return True
      elif s[0] != "pass":
        raise AssertionError(f"the plate's pull-back holds a {s[0]} this walk does not follow")
    return False
  lift = next(i for i, s in enumerate(body) if s[0] == "verb" and s[1] == "pull"
              and s[2]["hand"] == ("str", "left") and s[2]["dz"] == ("num", 1.0))
  assert run(body[lift + 1:]), "the plate's run never walks to the place"
  return moves


def test_the_pass_plate_is_brought_back_in_two_moves_ending_out_of_the_middle(monkeypatch):
  """#682's stage C, round 5: the plate gripped at the pass, 0.42-0.51 m
  out, was brought back to 0.23 m by one position move along the stance's
  x -- and a grip the hand read 0.20 m left of the stance or nearer its
  middle (`near` lands it 0.12-0.32 m out) took a posture with the waist
  turned 30-60 deg for that path: it held back, tipped the plate 19-44 deg
  in its jaws (then let go on the walk) or fell, the pelvis coming
  0.25-0.29 m toward the pass (round 4's kitchen_22; on round 5's tree 3 of
  64 plate legs on dev draws, and with the grip set 6 cm nearer the middle
  on purpose 7 falls, 29 plates dropped and 27 laid of 64). In two moves,
  halfway first, the last ending no nearer the middle than
  `PASS_PLATE_LEFT`: 52 of those 64 laid, no fall, 8 dropped (SimNotes,
  "The place laid from the pass"). Off the reference's own source, run by
  the language for grips round where it grips."""
  from pluggybot.challenge import solutions
  run = _plate_run()
  for gx in (0.43, 0.47, 0.51):
    for gy in (0.08, 0.12, 0.2, solutions.PASS_PLATE_LEFT, 0.3, 0.36):
      moves = _plate_pull_back(monkeypatch, run, gx, gy)
      assert len(moves) == 2, f"a grip at ({gx}, {gy}) is brought back by {len(moves)} moves"
      (x1, y1, _), (x2, y2, _) = moves
      assert abs(x1 - (gx + x2) / 2) < 1e-9 and y1 == gy, (gx, gy, moves)
      assert x2 == solutions.PASS_PLATE_BACK and y2 == max(gy, solutions.PASS_PLATE_LEFT), \
        (gx, gy, moves)


def _put_down(monkeypatch, run: int, spot: dict, env: dict,
              steps: list | None = None, kind: str = "set_table_pass",
              gone: float = 1.0, missed: tuple = ()) -> tuple[float, float] | None:
  """Where the pass reference's run `run` (0 the cup, 1 the plate, 2 the
  fork) aims its put-down -- or the kitchen shelf's (`kind`), its hands
  reading held: the first `reach` after its walk to the place,
  its x and y worked out by the language's own evaluator (`lang._eval`)
  from the card's tag read at `spot` (`spot.*`) and the locals of `env`
  (set at the pass), the statements between run as the run sets them --
  an `if` by the language's own truth, every verb it tests doing what it
  said, a `step` moving the card as the stance moves under it, `gone` of
  what it asks (each step's ahead and left as asked put in `steps`), and a
  `spot` reading it where it is -- but the looks counted in `missed` (0 the
  first after the walk) miss, and a bare look that misses ends the run, None
  then. A statement this walk does not know fails, never one followed
  otherwise."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY[kind], *solutions.PROCEDURES[kind]):
    library.define(solutions._def_name(source), source)
  body = library.entries[("lay_cup", "lay_plate", "lay_fork")[run]].procedure.body
  card, seen = dict(spot), dict(spot)
  for k in card:
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, k=k: seen[k]))
  if kind == "set_table_shelf":
    # the shelf's put-downs go on only while the hand reads held (`SHELF_HELD`)
    for hand in ("left", "right"):
      monkeypatch.setitem(axes.SENSORS, f"{hand}.held", SimpleNamespace(read=lambda life: 1.0))
  env = dict(env)
  taken = [] if steps is None else steps
  looks = []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def verb(name, args):
    if name == "reach":
      return tuple(value(args[a]) for a in ("x", "y")), True
    if name == "step":
      ahead, left = value(args["ahead"]), value(args["left"])
      assert "turn" not in args or value(args["turn"]) == 0, "the put-down's step turns"
      taken.append((ahead, left))
      card["x"], card["y"] = card["x"] - gone * ahead, card["y"] - gone * left
    elif name == "spot":
      looks.append(name)
      if len(looks) - 1 in missed:
        return None, False
      seen.update(card)
    else:
      raise AssertionError(f"the put-down's walk meets a {name} it does not follow")
    return None, True

  def walk(stmts):
    for s in stmts:
      if s[0] == "set":
        env[s[1]] = value(s[2])
      elif s[0] == "verb":
        aim, ok = verb(s[1], s[2])
        if not ok:
          return "ended"
        if aim is not None:
          return aim
      elif s[0] == "if":
        for cond, then in s[1]:
          if cond[0] == "try":
            _, ok = verb(cond[2][1], cond[2][2])
            held = (not ok) if cond[1] else ok
          else:
            held = lang._truth(value(cond))
          if held:
            aim = walk(then)
            if aim is not None:
              return aim
            break
        else:
          aim = walk(s[2])
          if aim is not None:
            return aim
      elif s[0] != "pass":
        raise AssertionError(f"the put-down's walk holds a {s[0]} it does not follow")
    return None
  walked = next(i for i, s in enumerate(body) if s[0] == "call" and s[1] == "to_place")
  aim = walk(body[walked + 1:])
  assert aim is not None, "the run puts nothing down after its walk to the place"
  return None if aim == "ended" else aim


def test_the_pass_put_downs_are_aimed_off_the_pass_own_constants(monkeypatch):
  """#682's stage C on #751's cure (the loop of 11-26b, round 1): blind to
  its carrying arm, walk2 walks the carried trips true, and every put-down
  tuned on the seeing walker's errors landed a constant away from its spot
  (SimNotes, "The place laid from the pass"). Each piece's aim is the
  pass's own constant, moved by where dev flights on the cure set it down:
  the cup's in the card's own frame, turned by the card's angle in the
  stance (`PASS_CUP_AT`: toward the robot, to its right), the plate's and
  the fork's in the stance frame (`PASS_PLATE_AT`, `PASS_FORK_AT`: short of
  the tag ahead, left of it). Off the reference's own source, run by the
  language."""
  import math
  from pluggybot.challenge import solutions
  ox, oy, oz = 0.012, -0.007, 0.07
  # cards that put no put-down past its stance's band (each run's own steps
  # are pinned below): the cup's trip faces right of the card, so it sees
  # the card further left than the plate's and the fork's trips do
  for sx, sy, a in ((0.52, 0.06, 0.0), (0.49, 0.05, 0.05), (0.55, 0.08, -0.04)):
    spot = {"x": sx, "y": sy, "z": 0.75, "nx": math.cos(a), "ny": math.sin(a)}
    steps = []
    cx, cy = _put_down(monkeypatch, 0, spot, {"ox": ox, "oy": oy, "oz": oz}, steps)
    ca, cb = solutions.PASS_CUP_AT
    assert not steps, (sy, a, steps)
    assert math.isclose(cx, sx - ca * math.cos(a) + cb * math.sin(a) - ox, abs_tol=1e-9), (cx, a)
    assert math.isclose(cy, sy - ca * math.sin(a) - cb * math.cos(a) - oy, abs_tol=1e-9), (cy, a)
  for sx, sy, a in ((0.52, 0.0, 0.0), (0.49, -0.015, 0.05), (0.55, 0.005, -0.04)):
    spot = {"x": sx, "y": sy, "z": 0.75, "nx": math.cos(a), "ny": math.sin(a)}
    for run, at in ((1, solutions.PASS_PLATE_AT), (2, solutions.PASS_FORK_AT)):
      steps = []
      x, y = _put_down(monkeypatch, run, spot, {"oz": oz}, steps)
      assert not steps and math.isclose(x, sx - at[0], abs_tol=1e-9) and \
        math.isclose(y, sy + at[1], abs_tol=1e-9), (run, x, y, at, steps)


def test_the_pass_plate_steps_its_card_ahead_where_its_put_down_comes_near_the_middle(monkeypatch):
  """#682's stage C on #751's cure (the loop of 11-26b, round 10): the walk
  to the place ends with a step forward that leaves the card 2-5 cm across,
  and where the plate's hand was to go under 0.045 m left of the stance's
  middle its reach was out of reach, or took a 0.95 rad bow with the waist
  turned 0.5-0.8 rad and dropped the plate or fell -- 7 of 21 such
  put-downs, where over it no such bow came in 297 (SimNotes, "The place
  laid from the pass"). Looked at after the walk, a card that puts the
  plate's hand nearer the middle than `PASS_PLATE_LEAST` is stepped ahead
  of the stance and looked at again; one that does not is put down as
  read. Off the reference's own source, run by the language."""
  from pluggybot.challenge import solutions
  a, b = solutions.PASS_PLATE_AT

  def stepped(sy):
    steps = []
    x, y = _put_down(monkeypatch, 1, {"x": 0.5, "y": sy, "z": 0.75}, {"oz": 0.07}, steps)
    assert len(steps) == 1 and abs(steps[0][0]) < 1e-12 and abs(steps[0][1] - sy) < 1e-12, (sy, steps)
    assert abs(x - (0.5 - a)) < 1e-9 and abs(y - b) < 1e-9, (sy, x, y)
  for sy in (-0.045 - b, -0.035):
    stepped(sy)
  least = solutions.PASS_PLATE_LEAST
  stepped(least - b - 0.002)
  for sy in (least - b + 0.002, 0.0, 0.06):
    steps = []
    x, y = _put_down(monkeypatch, 1, {"x": 0.5, "y": sy, "z": 0.75}, {"oz": 0.07}, steps)
    assert not steps and abs(y - (sy + b)) < 1e-9, (sy, steps, y)


def test_the_pass_cup_steps_right_where_its_put_down_goes_too_far_right(monkeypatch):
  """#682's stage C on #751's cure (the loop of 11-26b, round 4): where the
  cup's hand was to go further right of the stance's middle than about
  0.20 m, its reach took no waist turn and its pull down crouched, the feet
  swivelled 3-7 deg under the posture's change, and the cup came down 3-5
  cm off its place: 25 of 44 such put-downs within 2.5 cm, where nearer,
  0.11-0.19 m, all 75 were (SimNotes, "The place laid from the pass").
  Looked at after the walk, a card that puts the cup's hand further right
  than `PASS_CUP_RIGHT` is stepped toward, sideways, so that the hand goes
  `PASS_CUP_MID` right, and looked at again; one that does not is put down
  as read. Off the reference's own source, run by the language."""
  import math
  from pluggybot.challenge import solutions
  ca, cb = solutions.PASS_CUP_AT
  ox, oy = 0.012, -0.007
  env = {"ox": ox, "oy": oy, "oz": 0.07}

  def aim(sx, sy, a):
    return (sx - ca * math.cos(a) + cb * math.sin(a) - ox, sy - ca * math.sin(a) - cb * math.cos(a) - oy)
  for sy, a in ((-0.02, 0.0), (0.02, 0.06), (0.03, -0.03)):
    spot = {"x": 0.5, "y": sy, "z": 0.75, "nx": math.cos(a), "ny": math.sin(a)}
    assert aim(0.5, sy, a)[1] < -solutions.PASS_CUP_RIGHT
    steps = []
    x, y = _put_down(monkeypatch, 0, spot, env, steps)
    assert len(steps) == 1 and abs(steps[0][0]) < 1e-12, (sy, steps)
    assert math.isclose(steps[0][1], aim(0.5, sy, a)[1] + solutions.PASS_CUP_MID, abs_tol=1e-12), (sy, steps)
    assert math.isclose(y, -solutions.PASS_CUP_MID, abs_tol=1e-9), (sy, y)
    assert math.isclose(x, aim(0.5, sy, a)[0], abs_tol=1e-9), (sy, x)
  for sy, a in ((0.034, 0.0), (0.06, 0.0), (0.05, 0.05), (0.12, -0.04)):
    spot = {"x": 0.5, "y": sy, "z": 0.75, "nx": math.cos(a), "ny": math.sin(a)}
    assert aim(0.5, sy, a)[1] >= -solutions.PASS_CUP_RIGHT
    steps = []
    x, y = _put_down(monkeypatch, 0, spot, env, steps)
    assert not steps and math.isclose(y, aim(0.5, sy, a)[1], abs_tol=1e-9), (sy, steps, y)


def test_the_pass_fork_steps_left_where_its_put_down_goes_too_far_left(monkeypatch):
  """#682's stage C on #751's cure (the loop of 11-26b, round 4): past about
  0.18 m left of the stance's middle the fork's pull down crouched and
  swivelled the feet as the cup's did -- 25 of 37 put-downs within 2.5 cm
  there, 54 of 57 at 0.11-0.17 m (SimNotes, "The place laid from the
  pass"). A card that puts the fork's hand further left than
  `PASS_FORK_LEFT` is stepped toward, sideways, so that the hand goes
  `PASS_FORK_MID` left, and looked at again; one that does not is put down
  as read. Off the reference's own source, run by the language."""
  from pluggybot.challenge import solutions
  a, b = solutions.PASS_FORK_AT
  for sy in (0.02, 0.05, solutions.PASS_FORK_LEFT - b + 0.002):
    steps = []
    x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": sy, "z": 0.75}, {"oz": 0.07}, steps)
    assert len(steps) == 1 and abs(steps[0][0]) < 1e-12, (sy, steps)
    assert abs(steps[0][1] - (sy + b - solutions.PASS_FORK_MID)) < 1e-12, (sy, steps)
    assert abs(x - (0.5 - a)) < 1e-9 and abs(y - solutions.PASS_FORK_MID) < 1e-9, (sy, x, y)
  for sy in (solutions.PASS_FORK_LEFT - b - 0.002, 0.0, -0.04):
    steps = []
    x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": sy, "z": 0.75}, {"oz": 0.07}, steps)
    assert not steps and abs(y - (sy + b)) < 1e-9, (sy, steps, y)


def _cup_set_down(monkeypatch, card: dict, moved: dict | None, env: dict, seen: bool = True) -> list:
  """The pass reference's cup run from its put-down's reach to its let-go,
  the language's own evaluator working each argument out (`lang._eval`): the
  card read at `card` until the reach, then -- the stance turned under the
  held cup by the reach and the pull down -- at `moved` (`seen` False: not
  in the picture), the hand's sensed place where the reach sent it. Each
  verb's name and worked-out arguments, in order, the reach first."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["set_table_pass"], *solutions.PROCEDURES["set_table_pass"]):
    library.define(solutions._def_name(source), source)
  body = library.entries["lay_cup"].procedure.body
  now = dict(card)
  hand = {}
  for k in ("x", "y", "z", "nx", "ny"):
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, k=k: now[k]))
  for k in ("x", "y", "z"):
    monkeypatch.setitem(axes.SENSORS, f"right.{k}", SimpleNamespace(read=lambda life, k=k: hand[k]))
  env = dict(env)
  calls = []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def verb(name, args):
    got = {k: v[1] if isinstance(v, tuple) and v[0] == "str" else value(v) for k, v in args.items()}
    calls.append((name, got))
    if name == "reach":
      hand.update(x=got["x"], y=got["y"], z=got["z"] - 0.09)
      if moved is not None:
        now.update(moved)
    elif name == "move_hand":
      hand.update(x=got["x"], y=got["y"], z=got["z"])
    return name != "spot" or seen

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] == "verb":
        verb(st[1], st[2])
        if st[1] == "open_hand":
          return True
      elif st[0] == "if":
        for cond, then in st[1]:
          if cond[0] == "try":
            ok = verb(cond[2][1], cond[2][2])
            held = (not ok) if cond[1] else ok
          else:
            held = lang._truth(value(cond))
          if held:
            if walk(then):
              return True
            break
        else:
          if walk(st[2]):
            return True
      elif st[0] != "pass":
        raise AssertionError(f"the cup's set-down holds a {st[0]} this walk does not follow")
    return False
  last_reach = max(i for i, st in enumerate(body) if st[0] == "verb" and st[1] == "reach")
  for k in ("tx", "ty", "tz", "a", "ox", "oy", "oz"):
    env.setdefault(k, 0.0)
  # the put-down's aim as the run worked it out, then everything from its reach on
  a = math.atan2(card["ny"], card["nx"])
  ca, cb = solutions.PASS_CUP_AT
  env.update(a=a, tx=card["x"] - ca * math.cos(a) + cb * math.sin(a) - env["ox"],
             ty=card["y"] - ca * math.sin(a) - cb * math.cos(a) - env["oy"], tz=0.89)
  assert walk(body[last_reach:]), "the cup is never let go"
  return calls


def test_the_pass_cup_set_down_is_looked_at_again_and_moved_where_the_stance_turned(monkeypatch):
  """#682's stage C on #751's cure (the loop of 11-26b, round 5): the reach
  and the pull down turned the stance under the held cup 1-2.5 deg, each
  degree 0.6 cm at the cup's place, and a stance stepped sideways first
  turned it 2.5 deg: the cup came down 2-3.5 cm off (SimNotes, "The place
  laid from the pass"). Set down and still held, the cup's run looks at
  the card again; where the cup's place it works out lies `PASS_CUP_AGAIN`
  or further from where the hand was sent, it slides the cup on the table by
  that much -- the hand moved at the height its press left it,
  `PASS_CUP_SLIDE_UP` higher, never lifted and pressed down again (round 14:
  lifted, the move swung out of reach and the second press drifted the cup)
  -- and lets go; nearer, or the card not in the picture, it lets go as it
  is. Off the reference's own source, run by the language."""
  from pluggybot.challenge import solutions
  card = {"x": 0.47, "y": 0.06, "z": 0.775, "nx": math.cos(0.05), "ny": math.sin(0.05)}
  env = {"ox": 0.004, "oy": -0.006, "oz": 0.075}
  ca, cb = solutions.PASS_CUP_AT

  def place(c):
    a = math.atan2(c["ny"], c["nx"])
    return c["x"] - ca * math.cos(a) + cb * math.sin(a), c["y"] - ca * math.sin(a) - cb * math.cos(a)
  # the stance turned 2.5 deg right under the cup: the card seen turned and moved the other way
  d = math.radians(2.5)
  turned = {"x": card["x"] * math.cos(d) - card["y"] * math.sin(d),
            "y": card["x"] * math.sin(d) + card["y"] * math.cos(d), "z": card["z"],
            "nx": math.cos(0.05 + d), "ny": math.sin(0.05 + d)}
  calls = _cup_set_down(monkeypatch, card, turned, env)
  names = [n for n, _ in calls]
  assert names[:3] == ["reach", "pull", "spot"], names
  assert names[3:] == ["move_hand", "open_hand"], names
  (x0, y0), (x1, y1) = place(card), place(turned)
  move, reach = calls[3][1], calls[0][1]
  assert math.isclose(move["x"] - reach["x"], x1 - x0, abs_tol=1e-9), (move, reach)
  assert math.isclose(move["y"] - reach["y"], y1 - y0, abs_tol=1e-9), (move, reach)
  # ...at the height the press left the hand (here where the reach sent it), PASS_CUP_SLIDE_UP higher
  assert math.isclose(move["z"], reach["z"] - 0.09 + solutions.PASS_CUP_SLIDE_UP, abs_tol=1e-9), move
  assert math.hypot(x1 - x0, y1 - y0) > solutions.PASS_CUP_AGAIN
  # within PASS_CUP_AGAIN, or the card not in the picture: let go as it is
  for moved, seen in ((None, True), (turned, False)):
    names = [n for n, _ in _cup_set_down(monkeypatch, card, moved, env, seen=seen)]
    assert names == ["reach", "pull", "spot", "open_hand"], (moved is None, seen, names)
  small = math.radians(0.8)
  near = {"x": card["x"] * math.cos(small) - card["y"] * math.sin(small),
          "y": card["x"] * math.sin(small) + card["y"] * math.cos(small), "z": card["z"],
          "nx": math.cos(0.05 + small), "ny": math.sin(0.05 + small)}
  assert math.hypot(*(p - q for p, q in zip(place(near), place(card)))) < solutions.PASS_CUP_AGAIN
  names = [n for n, _ in _cup_set_down(monkeypatch, card, near, env)]
  assert names == ["reach", "pull", "spot", "open_hand"], names


def _read_again(monkeypatch, run: int, card: dict | None, piece: dict | None) -> list:
  """The pass reference's run `run` (0 the cup, 1 the plate, 2 the fork)
  from its put-down's withdraw to its end -- the piece read again once laid
  (`PASS_CHECK`) -- the language's own evaluator working each argument out:
  the card's tag read at `card` and the piece's at `piece` (None: not in the
  picture), every verb it tests doing what it said. Each verb's and def's
  name and worked-out arguments, in order."""
  from types import SimpleNamespace
  from pluggybot.activity import dishware as dw
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["set_table_pass"], *solutions.PROCEDURES["set_table_pass"]):
    library.define(solutions._def_name(source), source)
  body = library.entries[("lay_cup", "lay_plate", "lay_fork")[run]].procedure.body
  tag = dw.TAG_OF[("cup", "plate", "fork")[run]]
  seen = {}
  for k in ("x", "y", "z", "nx", "ny", "ex", "ey"):
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, k=k: seen[k]))
  hand = {"x": 0.3, "y": 0.0, "z": 0.8}
  for side in ("left", "right"):
    for k in ("x", "y", "z"):
      monkeypatch.setitem(axes.SENSORS, f"{side}.{k}", SimpleNamespace(read=lambda life, k=k: hand[k]))
  env, calls = {}, []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def args_of(args):
    return {k: v[1] if isinstance(v, tuple) and v[0] == "str" else value(v) for k, v in args.items()}

  def verb(st):
    got = args_of(st[2])
    calls.append((st[1], got))
    if st[1] == "spot":
      read = card if got["tag"] == dw.CARD_TAG_ID else piece if got["tag"] == tag else None
      if read is None:
        return False
      seen.clear()
      seen.update({"nx": 1.0, "ny": 0.0, "ex": 1.0, "ey": 0.0, **read})
    return True

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] in ("verb", "call"):
        verb(st)
      elif st[0] == "while":
        while lang._truth(value(st[1])):
          walk(st[2])
      elif st[0] == "if":
        for cond, then in st[1]:
          if cond[0] == "try":
            ok = verb(cond[2])
            held = (not ok) if cond[1] else ok
          else:
            held = lang._truth(value(cond))
          if held:
            walk(then)
            break
        else:
          walk(st[2])
      elif st[0] != "pass":
        raise AssertionError(f"the read again holds a {st[0]} this walk does not follow")
  home = max(i for i, st in enumerate(body) if st[0] == "verb" and st[1] == "withdraw")
  walk(body[home + 1:])
  return calls


def test_the_pass_reads_the_plate_again_once_laid_and_moves_it_off_its_spot(monkeypatch):
  """The loop of 11-30's B8: on the release tree 8 of 96 places were lost to
  a piece let go 2.5-3.4 cm off its spot, the plate 3 of them (SimNotes,
  "The place laid from the pass"). Its hand home, the plate's run reads the
  plate's own tag against the card's; where the plate lies further than
  `PASS_CHECK` from its spot -- the grader's (`table.SPOTS`) off the card's
  face, the card's tag `dw.CARD[1]` and its film nearer -- the hand takes
  it again at its wall's middle and `fix` moves it by what was read;
  nearer, or either tag not in the picture, it is left as it lies. The cup
  and the fork are never re-taken (at the table the cup's descent ran out
  of reach or its lift swung it, the fork's reach ran out of reach). Off
  the reference's own source, run by the language."""
  from pluggybot.activity import dishware as dw
  from pluggybot.challenge import solutions
  from pluggybot.challenge import table as tb
  face = dw.CARD[1] + dw.FILM / 2
  for run in (0, 2):
    assert _read_again(monkeypatch, run, {"x": 0.52, "y": 0.0, "z": 0.775}, None) == [], run
    assert "fix(" not in solutions.PROCEDURES["set_table_pass"][run], run
  for turn in (0.0, 0.07):
    card = {"x": 0.52, "y": 0.03, "z": 0.775, "nx": math.cos(turn), "ny": math.sin(turn)}
    a, b = tb.SPOTS["plate"]
    sx = card["x"] - (a - face) * math.cos(turn) - b * math.sin(turn)
    sy = card["y"] - (a - face) * math.sin(turn) + b * math.cos(turn)
    for off in ((0.012, -0.011), (0.0, 0.019)):
      at = {"x": sx + off[0], "y": sy + off[1], "z": 0.74}
      got = _read_again(monkeypatch, 1, card, at)
      assert [(n, a_["tag"]) for n, a_ in got] == [("spot", 93), ("spot", dw.TAG_OF["plate"])], (off, got)
    off = (-0.021, 0.013)
    at = {"x": sx + off[0], "y": sy + off[1], "z": 0.74}
    got = _read_again(monkeypatch, 1, card, at)
    names = [n for n, _ in got]
    assert names[:3] == ["spot", "spot", "move"] and names[-2:] == ["fix", "withdraw"], names
    reach = next(a_ for n, a_ in got if n == "reach")
    # ...the plate's wall gripped at its middle: at the pick's 6.6 cm the closing jaws shoved it 2.6 cm
    assert reach["hand"] == "left" and math.isclose(reach["x"], at["x"], abs_tol=1e-9), reach
    assert math.isclose(reach["y"], at["y"] + dw.PLATE_R - dw.PLATE_WALL_T / 2, abs_tol=1e-9), reach
    fix = got[-2][1]
    assert fix["h"] == "left" and fix["f"] == 80 and math.isclose(fix["ex"], off[0], abs_tol=1e-9) \
        and math.isclose(fix["ey"], off[1], abs_tol=1e-9), fix
    # ...either tag not in the picture: left as it lies
    assert [n for n, _ in _read_again(monkeypatch, 1, None, at)] == ["spot"]
    assert [n for n, _ in _read_again(monkeypatch, 1, card, None)] == ["spot", "spot"]


def _fix_calls(monkeypatch, ex: float, ey: float, held: bool, z: float = 0.80) -> list:
  """`fix` (the pass's re-take, `solutions.PASS_FIX`) run by the language's
  own evaluator for the left hand from a grip at height `z`, its first shut
  reading `held`: each verb's name and worked-out arguments, in order, a
  pull moving the hand's sensed height as it asks."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  library.define("fix", solutions.PASS_FIX)
  body = library.entries["fix"].procedure.body
  hand = {"x": 0.3, "y": 0.1, "z": z}
  for k in ("x", "y", "z"):
    monkeypatch.setitem(axes.SENSORS, f"left.{k}", SimpleNamespace(read=lambda life, k=k: hand[k]))
  env = {"h": "left", "ex": ex, "ey": ey, "u": 0.09, "f": 80}
  calls = []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def verb(st):
    got = {k: lang._name(v, env) if isinstance(v, tuple) and v[0] in ("str", "param", "join") else value(v)
           for k, v in st[2].items()}
    calls.append((st[1], got))
    if st[1] == "pull":
      hand["z"] += got["dz"] * got["distance"]
    if st[1] == "close_hand" and got["force"] > 5:
      return held
    return True

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] == "verb":
        verb(st)
      elif st[0] == "if":
        for cond, then in st[1]:
          if cond[0] == "try":
            ok = verb(cond[2])
            hit = (not ok) if cond[1] else ok
          else:
            hit = lang._truth(value(cond))
          if hit:
            walk(then)
            break
        else:
          walk(st[2])
      elif st[0] != "pass":
        raise AssertionError(f"fix holds a {st[0]} this walk does not follow")
  walk(body)
  return calls


def test_the_pass_re_take_lifts_the_piece_moves_it_by_what_was_read_and_eases_it_down(monkeypatch):
  """The loop of 11-30's B8: `fix`, the pass's re-take of a piece read off
  its spot, shuts on it, lifts it 1.5 cm, moves its hand by the read's
  offset back across (`move_hand`, its arm in one posture), sets it down
  (a pull down to the table's touch), eases to the least squeeze and lets
  go, then lifts its hand; a shut that holds nothing moves nothing (its
  hand opens and lifts). Off its own source, run by the language."""
  from pluggybot.procedure import steps
  ex, ey = 0.021, -0.013
  calls = _fix_calls(monkeypatch, ex, ey, held=True, z=0.80)
  names = [n for n, _ in calls]
  assert names == ["close_hand", "pull", "move_hand", "pull", "close_hand", "wait", "open_hand", "wait",
                   "pull"], names
  shut, up, across, down, ease = (a for _, a in calls[:5])
  assert shut["force"] == 80 and ease["force"] <= steps._GRIP.lo + 1e-9, (shut, ease)
  assert up["dz"] == 1 and math.isclose(up["distance"], 0.015), up
  assert math.isclose(across["x"], 0.3 - ex) and math.isclose(across["y"], 0.1 - ey) \
      and math.isclose(across["z"], 0.815), across
  assert down["dz"] == -1 and down["give"] == 0, down
  assert calls[-1][1]["dz"] == 1 and calls[-1][1]["distance"] == 0.09, calls[-1]
  # ...a shut on nothing: open, lift, nothing moved
  names = [n for n, _ in _fix_calls(monkeypatch, ex, ey, held=False)]
  assert names == ["close_hand", "open_hand", "wait", "pull"], names


def test_the_pass_plate_trip_squares_itself_to_the_pass_before_it_walks_up_to_the_plate():
  """#682's stage C on #751's cure (the loop of 11-26b, round 5): the walk to
  the pass's `face` stops 5.6 deg short of square (median), and a plate
  carried off from a stance turned right of square 8 deg or more was swung
  by the walk's hand-over into the pass's top and came loose in the jaws for
  an instant (SimNotes, "The place laid from the pass"). The plate's run
  turns left `PASS_PLATE_TURN` after its walk to the pass and before it
  walks up to the plate. Off the reference's own source."""
  from pluggybot.challenge import solutions
  calls = _calls(solutions.PROCEDURES["set_table_pass"][1])
  walked = _index(calls, lambda c: c[0] == "to_pass", "walk to the pass")
  up = _index(calls, lambda c: c[0] == "near", "walk up to the plate", walked)
  between = calls[walked + 1:up]
  assert between == [("step", [0, 0, solutions.PASS_PLATE_TURN])], between
  assert 0.05 < solutions.PASS_PLATE_TURN < 0.15, solutions.PASS_PLATE_TURN
  for run in (0, 2):
    calls = _calls(solutions.PROCEDURES["set_table_pass"][run])
    walked = _index(calls, lambda c: c[0] == "to_pass", "walk to the pass")
    assert calls[walked + 1][0] == "near", (run, calls[walked + 1])


def test_the_pass_cup_descends_to_its_grip_by_a_position_move():
  """#682's stage C, round 3: the cup is reached for 10 cm over its grip and
  then brought down to it. Brought down by a `pull`, its grip at the shut
  drifted 1.6 cm across the jaws (sd), and a pad landed on the lid's rim
  (2-5 of 32: the jaws clear the cup by 1 cm a side); reached for 5 cm over
  it, the arm took another configuration at the grip and its pull-back off
  the pass ran out of reach 14 of 30. By `move_hand` from the 10 cm hover
  the arm's configuration comes down with it and the grip lands within 0.2
  cm across (sd), none on the rim (SimNotes, "The place laid from the
  pass"). Off the reference's own source: the cup's hand goes from its
  reach to its shut by a position move."""
  from pluggybot.challenge import solutions
  moves = _hand_moves(solutions.PROCEDURES["set_table_pass"][0], "right")
  reach = _index(moves, lambda m: m[0] == "reach", "reach for the cup")
  shut = _index(moves, lambda m: m[0] == "close_hand", "shut on the cup", start=reach + 1)
  assert moves[shut - 1][0] == "move_hand", f"the cup is brought down to its grip by {moves[shut - 1][0]}"


def test_the_pass_cup_pick_is_tried_again_where_its_descent_is_held_back():
  """#682's stage C, round 4: the cup is brought down to its grip from its
  10 cm hover by a position move. Where the hover landed 0.8 cm or more off
  the cup's middle the jaws came down on its lid and the move read held
  back -- and in every one of round 3's 26 such picks the pick failed (the
  cup tipped 34-46 deg in the jaws, the lift read it let go, or the shut
  closed on nothing). Tried again from the stance -- the arm home, posed and
  the cup looked at again -- a fresh hover lands within the jaws' 1 cm a
  side: 7 of the 9 held back in the bar's fourth reading were gripped so
  (SimNotes, "The place laid from the pass"). Off the reference's own
  source: the descent's test, read false, goes home, looks at the cup
  again, reaches for its hover and comes down again to the same height,
  in that order, before the shut."""
  from pluggybot.challenge import solutions
  tree = ast.parse(solutions.PROCEDURES["set_table_pass"][0])
  tests = sorted((n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and isinstance(n.test, ast.UnaryOp) and isinstance(n.test.operand, ast.Call)
                  and getattr(n.test.operand.func, "id", "") == "move_hand"), key=lambda n: n.lineno)
  assert tests, "the cup's descent to its grip is not a test"
  descent = [ast.unparse(a) for a in tests[0].test.operand.args]
  body = _calls(ast.unparse(ast.Module(body=tests[0].body, type_ignores=[])))
  verbs = [(n, a) for n, a in body if n in ("withdraw", "spot", "reach", "move_hand")]
  home = _index(verbs, lambda v: v[0] == "withdraw", "way home, held back")
  look = _index(verbs, lambda v: v[0] == "spot", "look at the cup again", start=home + 1)
  hover = _index(verbs, lambda v: v[0] == "reach", "reach for the hover again", start=look + 1)
  again = _index(verbs, lambda v: v[0] == "move_hand", "descent again", start=hover + 1)
  assert verbs[again][1][1:4] == descent[1:4], (
    f"the second descent goes to {verbs[again][1][1:4]}, the first to {descent[1:4]}")

def test_the_pass_fork_is_brought_back_from_the_pass_in_one_short_pull():
  """#682's stage C: the fork gripped at the pass (`near` lands it 0.43-0.47
  m out) is pulled back before the walk. Pulled back 0.24 m or more in one
  pull, the pull took a 31 deg bow and a 20 cm crouch for its way, stood up
  out of it within 0.3 s as its arm missed, and the robot fell in 6 of 21
  (a shorter pull in none of 79; round 4). Pulled on from `PASS_FORK_BACK`
  to 0.21 m in a second pull (round 4's), the gripped fork's pull took a
  bow of its own about once in 300 fork legs and the body bore on it until
  its feet moved, and the walk's hand-over in that bow fell -- where on
  #751's cure, the hand-over judged by where its hand comes down, its way
  clears the pass's top as high from 0.33 m as from 0.21 (the loop of
  11-26b, round 10; SimNotes, "The place laid from the pass"). Off the
  reference's own source: after the lift off the pass, one pull back to
  `PASS_FORK_BACK`, under 0.24 m from the furthest grip, then the walk."""
  from pluggybot.challenge import solutions
  moves = _hand_moves(solutions.PROCEDURES["set_table_pass"][2], "left")
  shut = _index(moves, lambda m: m[0] == "close_hand", "shut on the fork at the pass")
  lift = _index(moves, lambda m: m[0] == "pull", "lift off the pass", start=shut + 1)
  put = _index(moves, lambda m: m[0] == "reach", "put-down at the place", start=lift + 1)
  back = moves[lift + 1:put]
  assert [m[0] for m in back] == ["go"], f"the fork is brought back by {back}"
  assert float(back[0][1][1]) == solutions.PASS_FORK_BACK, back
  assert 0.47 - solutions.PASS_FORK_BACK < 0.24, solutions.PASS_FORK_BACK


# ---- the place laid from the kitchen's shelf (#682's stage C, the full task) ----------------


def test_the_shelf_reference_is_a_library_the_served_language_takes():
  """The place laid from the kitchen's shelf: the procedures its runs call
  and its three runs, a piece each, compile against the served pair's
  language in one library -- each source inside the language's cap -- and
  only the runs are runnable alone."""
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import lang
  from pluggybot.procedure import library as lib
  library = lib.Library(world_facts(HUMANOID_HOME))
  helpers = solutions.LIBRARY["set_table_shelf"]
  runs = solutions.PROCEDURES["set_table_shelf"]
  for source in (*helpers, *runs):
    assert len(source) <= lang.MAX_SOURCE_CHARS
    library.define(solutions._def_name(source), source)
  assert [solutions._def_name(s) for s in runs] == ["lay_cup", "lay_plate", "lay_fork"]
  assert all(e.valid for e in library.entries.values())
  assert set(library.runnable()) == {"lay_cup", "lay_plate", "lay_fork"}


def test_the_shelf_lays_each_piece_as_the_pass_lays_it():
  """Each run of the shelf's, from its walk to the place on, is the pass's
  run byte for byte but its check that the piece is still held, and how far
  short of the card the fork goes: the shelf changes how a piece is fetched. The fork's step before its put-down is the
  same on both (`SHELF_FORK_STEP`, `PASS_FORK_STEP`: past one line, held to
  it again after the step), and so are the plate read again once laid
  (`PASS_PLATE_CHECK`, its run's tail, and `fix`) and the cup's re-set slid on
  the table (`PASS_CUP_SLIDE`): the pass's levers of the loop of 11-30, the
  shelf's since its round 12."""
  from pluggybot.challenge import solutions
  terms = {**solutions._shelf_terms(), **solutions._check_terms()}
  step = solutions.SHELF_FORK_STEP[1] % terms
  slid = solutions.PASS_CUP_SLIDE[1] % terms
  check = solutions.PASS_PLATE_CHECK % {**solutions._pass_terms(), **solutions._check_terms()}
  for run, (shelf, pass_, hand) in enumerate(zip(solutions.PROCEDURES["set_table_shelf"],
                                                 solutions.PROCEDURES["set_table_pass"],
                                                 ("right", "left", "left"))):
    assert shelf.count("  to_place(") == pass_.count("  to_place(") == 1
    lay = shelf[shelf.index("  to_place("):]
    assert lay.count(solutions.SHELF_HELD % hand) == 1, hand
    if run == 0:
      assert lay.count(slid) == 1 and pass_.count(slid) == 1
    if run == 1:
      assert pass_.endswith(check) and lay.endswith(check)
    if run == 2:
      assert lay.count(step) == 1 and pass_.count(step) == 1, step
      # ...but its aim, by whether its last look at the fork was followed (the test after)
      assert lay.count('read("spot.x") - k, ') == 1
      lay = lay.replace('read("spot.x") - k, ', f'read("spot.x") - {solutions._aim(solutions.PASS_FORK_AT[0])}, ')
    assert lay.replace(solutions.SHELF_HELD % hand, "") == pass_[pass_.index("  to_place("):]
  # ...and the procedures it calls the pass's, but its walk's and its `near`
  shelf, pass_ = solutions.LIBRARY["set_table_shelf"], solutions.LIBRARY["set_table_pass"]
  assert shelf[2:] == (pass_[1], *pass_[3:])
  assert solutions.LIBRARY["set_table_pass"][4:] == (solutions.PASS_FIX,)


def test_the_shelf_walk_stands_where_a_look_reads_every_piece():
  """On the shelf's 0.96 m board a piece's tag is in `spot`'s picture only
  where it stands lower than `SPOT_TOP_AT_FEET_M - SPOT_TOP_DROP x` over the
  floor, x m ahead of the soles' middle -- the cup's lid within about 0.6 m.
  From the pass's 0.90 m every look failed, and walked to 2.0 m behind the
  pass's tags every first look did (A2's flights; SimNotes, "The place laid
  from the kitchen's shelf"). So the walk to the shelf stands where, arrived
  as far short as a walk arrives, every piece of every set-out reads its
  whole tag at the first look -- and where its planner keeps it off the
  shelf no more than it keeps a walk off any wall."""
  from pluggybot.activity import dishware as dw
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import areas
  from pluggybot.humanoid.body import WALK_KEEP_M
  from pluggybot.navigator import WAYPOINT_REACHED_M
  from pluggybot.procedure import steps
  tags = {t: (x, y) for t, x, y, _ in areas.area_tags()["restaurant"]}
  wall_x = (tags[68][0] + tags[69][0]) / 2
  front, inward = ct._shelf()
  assert inward[0] > 0.99, "the shelf faces the pass, across the kitchen"
  goal_x = wall_x + solutions.SHELF_ACROSS
  assert front[0] - goal_x >= WALK_KEEP_M, "the walk's goal inside the planner's keep-off"
  tall = {"plate": dw.PLATE_FLOOR_T, "cup": dw.CUP_H, "fork": 2 * dw.HANDLE[2]}
  for k in range(32):
    for piece, (x, _, _) in ct.shelf_set_out(k).pieces.items():
      z = ct.SHELF_H + tall[piece]
      reads = (steps.SPOT_TOP_AT_FEET_M - z) / steps.SPOT_TOP_DROP
      far = x + dw.TAG_SIZE[piece] / 2
      for short in (0.0, WAYPOINT_REACHED_M):
        soles = goal_x - short + ct._stance_ahead()
        assert far - soles <= reads, (k, piece, round(far - soles, 3), round(reads, 3))


def _sweep_parts(roll: float, elbow: float, edge: float, steps_: int = 40):
  """The left arm's pre-pose on the robot's model of itself, standing: its
  shoulder rolled out to `roll`, then its elbow bent to `elbow`, each a
  straight sweep -- whether any corner of the forearm, the wrist or the
  gripper comes beyond `edge` m ahead of the pelvis at or under the shelf's
  0.96 m board, and the gripper's lowest and highest corners at the end."""
  import mujoco
  import numpy as np
  from pluggybot.evaluation import counter as ct
  m = mujoco.MjModel.from_xml_path("models/humanoid.xml")
  d = mujoco.MjData(m)
  parts = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("left_")
           and any(k in m.geom(g).name for k in ("jaw", "gripper", "pad", "wrist", "forearm"))]
  hand = [g for g in parts if any(k in m.geom(g).name for k in ("jaw", "gripper", "pad"))]

  def corners(q, gs):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.732
    for name, v in q.items():
      d.qpos[m.jnt_qposadr[m.joint(name).id]] = v
    mujoco.mj_forward(m, d)
    out = []
    for g in gs:
      r, h = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
      ext = h if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else np.array([h[0], h[0], h[1]])
      for sx in (-1, 1):
        for sy in (-1, 1):
          for sz in (-1, 1):
            out.append(d.geom_xpos[g] + r @ (np.array([sx, sy, sz]) * ext))
    return np.array(out)
  q, met = {}, False
  for joint, target in (("left_shoulder_roll", roll), ("left_elbow", elbow)):
    for i in range(1, steps_ + 1):
      q[joint] = target * i / steps_
      p = corners(q, parts)
      met |= bool(((p[:, 0] > edge) & (p[:, 2] < ct.SHELF_H + 0.005)).any())
  p = corners(q, hand)
  return met, float(p[:, 2].min()), float(p[:, 2].max())


def test_the_shelf_left_pre_pose_clears_the_board_s_front_edge():
  """The left hand's pre-pose before the plate's and the fork's reaches: the
  pass's (shoulder roll 0.9, elbow 1.4) holds the gripper 0.40 m ahead of the
  pelvis, 0.93-0.97 m up, on the shelf board's front edge -- two forks of
  four stopped short there, "caught on something" (A2's flights). Rolled out
  to `SHELF_LEFT_ROLL` before it bends to `SHELF_LEFT_ELBOW`, no corner of
  the arm comes beyond an edge 0.33 m ahead at or under the board on the way,
  and the gripper ends over the board and under the one above. Off the
  shelf's runs' own sources, in that order, before the left hand's reach --
  and no pass pre-pose at the shelf (the plate read again once laid takes
  the pass's at the table, after the walk to the place, as the pass does)."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import world as hw
  above = hw.SHELF_BOARDS_Z[ct.SHELF_BOARD + 1] - hw.SHELF_T / 2
  met, low, high = _sweep_parts(solutions.SHELF_LEFT_ROLL, solutions.SHELF_LEFT_ELBOW, 0.33)
  assert not met and low > ct.SHELF_H + 0.02 and high < above - 0.1, (met, low, high)
  assert _sweep_parts(0.9, 1.4, 0.33)[0], "the pass's pre-pose meets the edge"
  for run in solutions.PROCEDURES["set_table_shelf"][1:]:
    calls = _calls(run)
    roll = _index(calls, lambda c: c == ("move", ["left_shoulder_roll", solutions.SHELF_LEFT_ROLL]),
                  "left shoulder rolled out")
    bend = _index(calls, lambda c: c == ("move", ["left_elbow", solutions.SHELF_LEFT_ELBOW]),
                  "left elbow bent", start=roll + 1)
    _index(calls, lambda c: c[0] == "reach" and c[1][:1] == ["left"], "left reach", start=bend + 1)
    walked = _index(calls, lambda c: c[0] == "to_place", "walk to the place")
    assert not any(c[0] == "move" and c[1][1] in (0.9, 1.4) for c in calls[:walked]), calls


def test_the_shelf_cup_retries_bring_the_hand_out_from_under_the_board_above():
  """A cup whose descent is held back on its lid (or whose reach to its hover
  fails) is withdrawn and looked at again; at the shelf the way home from the
  hover rose into the board above (13-39 N) and was held there (A2's
  flights). Off the reference's own source: every withdraw before the cup is
  gripped first brings the hand straight back to `SHELF_CUP_BACK` ahead."""
  from pluggybot.challenge import solutions
  moves = _hand_moves(solutions.PROCEDURES["set_table_shelf"][0], "right")
  shut = _index(moves, lambda m: m[0] == "close_hand", "shut on the cup")
  withdraws = [i for i in range(shut) if moves[i][0] == "withdraw"]
  assert len(withdraws) == 2, moves[:shut]
  for i in withdraws:
    back = moves[i - 1]
    assert back[0] == "move_hand" and float(back[1][1]) == solutions.SHELF_CUP_BACK, back
  assert solutions.SHELF_CUP_BACK < 0.47 - 0.06, "in front of the shelf's face"


def test_the_shelf_walk_comes_in_straight_before_it_faces_the_shelf():
  """Walked from the staff door straight to its stance, the robot arrived
  turned about 40 deg off the shelf, and the `face` after it stopped 5-13 deg
  short -- the cup outside the picture's side (A2's flights). The walk stops
  `SHELF_FIRST` behind the pass's tags, then walks the rest straight in along
  the walls' normal, and faces the shelf after it."""
  from pluggybot.challenge import solutions
  calls = _calls(solutions.LIBRARY["set_table_shelf"][1])
  walks = [i for i, (n, _) in enumerate(calls) if n == "drive_to"]
  assert len(walks) == 2, calls
  last = round(solutions.SHELF_ACROSS - solutions.SHELF_FIRST, 4)
  assert last >= 0.5, "a last leg too short to square the walk"
  assert calls[walks[1]][1][:2] == [f"mx - {last:g} * cos(f)", f"my - {last:g} * sin(f)"], calls
  verbs = [n for n, _ in calls[walks[1] + 1:] if n in ("face", "step", "drive_to", "spot", "find")]
  assert verbs[:1] == ["face"], verbs


def test_the_shelf_cup_is_read_before_its_pre_pose():
  """Stood 0.43 m from the cup, the right hand's pre-pose put its gripper
  between the camera and the cup's lid and the look after it failed, ending
  the run (A2's flights). Off the reference's own source: each look that
  places the cup's grip comes before the pre-pose's moves, and the look after
  them is an `if`'s test, reading the cup again only where it is seen."""
  import ast as _ast
  from pluggybot.challenge import solutions
  tree = _ast.parse(solutions.PROCEDURES["set_table_shelf"][0])
  body = []
  for node in _ast.walk(tree):
    for field in ("body", "orelse"):
      block = getattr(node, field, None)
      if isinstance(block, list):
        body.append(block)
  seen = 0
  for block in body:
    for i, st in enumerate(block):
      if (isinstance(st, _ast.Expr) and isinstance(st.value, _ast.Call)
          and getattr(st.value.func, "id", "") == "move"
          and st.value.args[0].value == "right_shoulder_roll"):
        seen += 1
        before = [_ast.unparse(s) for s in block[:i]]
        assert any("spot(91)" in b for b in before), before
        after = block[i:]
        tests = [s for s in after if isinstance(s, _ast.If)
                 and _ast.unparse(s.test) == "spot(91)"]
        assert tests, [_ast.unparse(s) for s in after]
        assert not any(_ast.unparse(s) == "spot(91)" for s in after), "a bare look after the pre-pose"
  assert seen == 2, seen


def test_the_shelf_walk_stands_each_piece_where_near_puts_it_and_near_stands_further_off():
  """`near`'s step goes past what it asks -- ahead a median 1.2-3.6 cm, at most
  5.6; across, twice an oblique ask (A2's flights) -- and stood that near,
  the board's edge met the left pre-pose (125 N) and the cup's lid left the
  picture's side. So each walk to the shelf stands where the trip's piece
  lies within 5 cm of where `near` puts it across (`SHELF_S`: the shelf's
  middle off the pass's, from the house, plus the piece's place in the row;
  the fork's 5 cm short, as flown), and `near` stands `SHELF_NEAR_BACK`
  further off than the pass's."""
  import pytest
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import world as hw
  shelf_y = next(s for s in hw.SHELVES if s[0] == ct.SHELF)[2]
  left_of_pass = shelf_y - sum(hw.EXPO_Y) / 2          # facing east, the left is +y
  pass_near = {n: float(a) for n, (_, a, _) in
               ((r, next(c for c in _calls(src) if c[0] == "near")[1])
                for r, src in zip(("cup", "plate", "fork"), solutions.PROCEDURES["set_table_pass"]))}
  for piece, src in zip(("cup", "plate", "fork"), solutions.PROCEDURES["set_table_shelf"]):
    calls = _calls(src)
    walk = next(c for c in calls if c[0] == "to_shelf")
    s, _, a, b = (float(v) for v in walk[1])
    assert s == solutions.SHELF_S[piece], walk
    assert a == pytest.approx(pass_near[piece] + solutions.SHELF_NEAR_BACK), (piece, a)
    row = ct.SHELF_SOURCES[piece][0][1]
    assert abs(solutions.SHELF_S[piece] - (left_of_pass + row - b)) <= 0.05 + 1e-9, piece


def test_the_shelf_cup_s_and_fork_s_missed_looks_turn_toward_them_and_look_again():
  """After `near`, a look that misses the cup or the fork turns
  `SHELF_LOOK_TURN` toward it on the spot -- the cup's row lies right of the
  shelf's middle, the fork's left -- and looks again: `near`'s oblique step
  had left the cup 35 deg off the facing, outside the picture's side (A2's
  flights)."""
  import ast as _ast
  from pluggybot.challenge import solutions
  runs = solutions.PROCEDURES["set_table_shelf"]
  for src, tag, sign in ((runs[0], 91, "-"), (runs[2], 92, "")):
    fn = _ast.parse(src).body[0]
    i = next(j for j, st in enumerate(fn.body) if "to_shelf(" in _ast.unparse(st))
    guard = fn.body[i + 1]
    assert isinstance(guard, _ast.If) and _ast.unparse(guard.test) == f"not spot({tag})", _ast.unparse(guard)
    said = [_ast.unparse(st) for st in guard.body]
    assert any(f"step(0, 0, {sign}{solutions.SHELF_LOOK_TURN:g})" in t for t in said), said
    assert said[-1] == f"spot({tag})", said


def test_the_shelf_fork_s_hand_stays_left_of_the_middle_from_its_pull_off_the_shelf():
  """Its hand near the body's middle (0.13-0.20 m left), the fork's pull off
  the shelf, its move back and its stow took a 0.55-0.95 rad bow and the
  waist up to 60 deg in 10 of 49 trips -- the head on the work board in 7,
  one fall -- and from 0.23 m left or more none of 7 (A2's flights). Off the
  reference's own source: the pull off the shelf goes to the hand's own
  left, at least `SHELF_FORK_LEFT`, and every move after it keeps that."""
  import ast as _ast
  from pluggybot.challenge import solutions
  fn = _ast.parse(solutions.PROCEDURES["set_table_shelf"][2]).body[0]
  said = [_ast.unparse(st) for st in fn.body]
  go = next(i for i, t in enumerate(said) if t.startswith("go('left'"))
  least = f"{solutions.SHELF_FORK_LEFT:g}"
  assert said[go - 2:go] == ["y = read('left.y')", f"if y < {least}:\n    y = {least}"], said[go - 2:go]
  assert _ast.unparse(fn.body[go].value.args[2]) == "y", said[go]
  # ...and no move after it, up to the walk, names another left-right place
  walk = next(i for i, t in enumerate(said) if t.startswith("to_place("))
  for t in said[go + 1:walk]:
    for call in [n for n in _ast.walk(_ast.parse(t)) if isinstance(n, _ast.Call)
                 and getattr(n.func, "id", "") == "move_hand"]:
      assert _ast.unparse(call.args[2]) == "read('left.y')", t


def test_the_shelf_puts_each_piece_down_only_while_its_hand_holds_it():
  """After the step at the table let the plate go, the put-down's reach from
  the hanging arm (the walk had brought the empty hand home) bowed the robot
  1.10 rad and it fell (A2's flights). Off the reference's own source: in each
  shelf run the walk to the place is followed at once by the end of the run
  where its hand's grip reads empty (`SHELF_HELD`), before any put-down. In
  60 of A2's trips whose walk said it had dropped its piece (of 576) none was
  laid within 2.5 cm, so the check costs no piece."""
  import ast as _ast
  from pluggybot.challenge import solutions
  for src, hand in zip(solutions.PROCEDURES["set_table_shelf"], ("right", "left", "left")):
    fn = _ast.parse(src).body[0]
    i = next(j for j, st in enumerate(fn.body)
             if isinstance(st, _ast.Expr) and _ast.unparse(st).startswith("to_place("))
    guard = fn.body[i + 1]
    assert isinstance(guard, _ast.If), _ast.unparse(guard)
    assert _ast.unparse(guard.test) == f"read('{hand}.held') < 0.5", _ast.unparse(guard.test)
    assert [type(st) for st in guard.body] == [_ast.Return], _ast.unparse(guard)


def test_the_shelf_s_thin_pieces_are_stowed_clear_of_the_board_before_the_walk():
  """The walk's hand-over takes a thin grip's side way, which rose a median
  0.21 m (at most 0.39) and swung 0.06-0.16 m forward before it came down:
  from over the board the plate's far rim came down on its edge (18 of 58)
  and the fork struck the board above (46 of 52), falling out of the jaws 8
  times (A2's flights). Off the reference's own source: after each thin
  piece's pull-back, its hand is moved back to `SHELF_*_BACK` -- its far end
  then in front of the board's face where `near` stands it -- and lowered to
  `SHELF_STOW_Z`, from which the side way's highest rise stays under the
  board above; then the walk. The fork is lowered by a `pull` that holds
  its line and turn (`give=0`): lowered by `move_hand`, two forks of eight
  turned in the jaws and fell out."""
  from pluggybot.activity import dishware as dw
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import world as hw
  above = hw.SHELF_BOARDS_Z[ct.SHELF_BOARD + 1] - hw.SHELF_T / 2
  assert solutions.SHELF_STOW_Z + 0.39 < above, "the side way's highest rise strikes the board above"
  assert solutions.SHELF_STOW_Z < ct.SHELF_H, "lowered under the board's top: in front of its face"
  far = {"plate": 2 * dw.PLATE_R - dw.PLATE_WALL_T, "fork": dw.HANDLE[0] + 2 * dw.HEAD[0]}
  back = {"plate": solutions.SHELF_PLATE_BACK, "fork": solutions.SHELF_FORK_BACK}
  for piece, src in zip(("plate", "fork"), solutions.PROCEDURES["set_table_shelf"][1:]):
    calls = _calls(src)
    a = float(next(c for c in calls if c[0] == "to_shelf")[1][2])
    face = a - ct.SHELF_SOURCES[piece][0][0]        # the board's face ahead, where near stands
    assert back[piece] + far[piece] < face, (piece, back[piece] + far[piece], face)
    moves = _hand_moves(src, "left")
    i_back = _index(moves, lambda m: m[0] == "move_hand" and m[1][1] == back[piece],
                    f"{piece} moved back to SHELF's")
    stows = [moves[i_back + 1]]
    if piece == "plate":
      stow = stows[0]
      assert stow[0] == "move_hand" and stow[1][3] == solutions.SHELF_STOW_Z, stow
    else:
      # ...the fork's by one pull, its ask the next test's (`SHELF_FORK_EDGE`)
      lowered = f'read("left.z") - {solutions.SHELF_STOW_Z:g}'
      stows = [m for m in moves[i_back + 1:] if m[0] == "pull" and isinstance(m[1][5], str)
               and m[1][5].replace("'", '"') == lowered]
      assert stows and moves[i_back + 1:i_back + 1 + len(stows)] == stows, moves[i_back + 1:]
      for stow in stows:
        assert [float(v) for v in stow[1][1:4]] == [0, 0, -1], stow
      gives = [k.value.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
               and getattr(n.func, "id", "") == "pull" and ast.unparse(n.args[5]).replace("'", '"') == lowered
               for k in n.keywords if k.arg == "give"]
      assert gives == [0] * len(stows), gives
    # ...and the walk next: no hand move between the stow and the walk to the place
    walk = _index(calls, lambda c: c[0] == "to_place", "walk to the place")
    after = [c for c in calls[:walk] if c[0] in ("move_hand", "go", "pull", "reach")]
    assert after[-len(stows):] == stows, after[-len(stows):]


def test_the_shelf_fork_s_stow_asks_little_only_where_its_tip_stands_at_the_board_s_edge():
  """The fork lies on the shelf with its head toward it, the tip 0.125 m past
  the grip and the fork 0.07 m in from the board's edge: brought back to
  `SHELF_FORK_BACK` from a grip under 0.41 m ahead, the tip stood over the
  edge, and the stow's lowering, asking 20 N, pressed it on the board's top
  and turned the fork 28-57 deg in the jaws in 14 of 15 trips. Asking 3 N it
  stops where the tip meets the board, the fork flat; asked of every stow, 3
  N slowed almost every one as it began and flew almost every fork trip
  afresh (A5's and A6's flights; SimNotes, "The place laid from the kitchen's
  shelf"). Off
  the reference's own source: the grip's place is read where the move back
  begins, no verb between; the lowering asks `SHELF_FORK_STOW_N` where it
  reads nearer than `SHELF_FORK_EDGE` -- the tip then within 1 cm of the edge
  or over it -- and 20 N, as before, where it does not."""
  import ast as _ast
  from pluggybot.activity import dishware as dw
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import counter as ct
  tip, lies = dw.HANDLE[0] + 2 * dw.HEAD[0], ct.SHELF_SOURCES["fork"][0][0]
  assert math.isclose(solutions.SHELF_FORK_EDGE, solutions.SHELF_FORK_BACK + tip + lies + 0.01), (
    "the edge's line is no longer the tip within 1 cm of the board's edge")
  fn = _ast.parse(solutions.PROCEDURES["set_table_shelf"][2]).body[0]
  said = [_ast.unparse(st) for st in fn.body]
  back = f"go('left', {solutions.PASS_FORK_BACK:g},"
  go = next((i for i, t in enumerate(said) if t.startswith(back)), None)
  assert go is not None, f"the fork's run has no move back ({back})"
  read = said.index("gx = read('left.x')")
  moved = [c.func.id for st in fn.body[read + 1:go] for c in _ast.walk(st)
           if isinstance(c, _ast.Call) and isinstance(c.func, _ast.Name) and c.func.id != "read"]
  assert read < go and not moved, said[read:go + 1]
  stow = next(st for st in fn.body[go:] if isinstance(st, _ast.If)
              and _ast.unparse(st.test).startswith("read('left.z') >"))
  gate = stow.body[0]
  assert len(stow.body) == 1 and isinstance(gate, _ast.If), _ast.unparse(stow)
  assert _ast.unparse(gate.test) == f"gx < {solutions.SHELF_FORK_EDGE:g}", _ast.unparse(gate)

  def asks(body):
    return [float(_ast.literal_eval(c.args[4])) for st in body for c in _ast.walk(st)
            if isinstance(c, _ast.Call) and getattr(c.func, "id", "") == "pull"]
  assert asks(gate.body) == [solutions.SHELF_FORK_STOW_N] and asks(gate.orelse) == [20.0], _ast.unparse(gate)
  assert solutions.SHELF_FORK_STOW_N < 20


def test_the_pass_fork_is_gripped_where_its_reach_ends_and_put_down_by_one_aim(monkeypatch):
  """The put-down stops the hand 2 cm short of the fork's place on purpose,
  which cancels only where the fork sits 1.3 cm ahead of the hand in the
  jaws, as the reach and the walk leave it. A look at the fork with the hand
  already over it, where it read, moved the hand onto the fork, often past it:
  12 of 207 such forks lay past the grade's 2.5 cm, none of the 84 whose look
  missed (#837; SimNotes, "The fork's aim follows its last look"). Off the
  pass reference's own source: between that reach and the grip the fork's run
  lowers the hand and does nothing else, no look at the fork comes after it, and
  its one aim is `PASS_FORK_AT` (the kitchen's shelf takes that look and has two
  aims: the test after)."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["set_table_pass"], solutions.PROCEDURES["set_table_pass"][2]):
    library.define(solutions._def_name(source), source)
  body = library.entries["lay_fork"].procedure.body
  pick, put = [i for i, st in enumerate(body) if st[0] == "verb" and st[1] == "reach"]
  grip = next(i for i in range(pick, put) if body[i][0] == "if" and "close_hand" in str(body[i][1][0][0]))
  assert [st[:2] for st in body[pick + 1:grip]] == [("verb", "pull")], body[pick + 1:grip]
  for k, v in {"x": 0.45, "y": -0.02, "z": 0.75}.items():
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, v=v: v))
  x, y = (lang._eval(body[put][2][k], {}, SimpleNamespace(), facts) for k in ("x", "y"))
  assert math.isclose(x, 0.45 - 0.20) and math.isclose(y, -0.02 + 0.163), (x, y)   # the numbers, not the constant
  assert "spot(92)" not in library.entries["lay_fork"].source.split("reach(", 1)[1]


@pytest.mark.parametrize("look, to_go, followed", [
  ((0.0, 0.0), (0.02, 0.0), True), ((0.2, -0.2), (0.0, -0.02), True),        # flat, and tilted 16 deg
  ((0.3, 0.2), (0.02, 0.0), False), ((0.71, 0.59), (0.02, 0.0), False),      # 21 deg, and the 67 deg one followed 3.2 cm off
  ((0.0, 0.0), (0.008, -0.008), True), ((0.0, 0.0), (0.006, -0.007), False),  # 1.1 cm to go, and 0.9
  ((0.0, 0.0), (-0.009, 0.0), False), ((0.0, 0.0), (0.0, 0.0), False),
  (None, (0.02, 0.0), False)])                                               # missed
def test_the_shelf_fork_is_aimed_by_whether_its_last_look_was_followed(monkeypatch, look, to_go, followed):
  """The put-down stops 2 cm short of the fork's place on purpose, which
  cancels only where the run's last look at the fork, the hand over it, was
  not followed and left the fork ahead of the hand in the jaws; followed, the
  fork landed 1.8 cm too near the robot (SimNotes, "The fork's aim follows its
  last look"). ⚠ And a look with 1 cm to go or less is not followed: a
  `move_hand` calls that arrived, did half of it, and the fork, in the jaws as
  if unfollowed, was laid 2 cm too far (15 of 58 kitchens, 5 of them past the
  grade's 2.5 cm). Off the reference's own source, run by the language: the
  hand goes to the fork only where that look reads it flat and further off,
  and is then put down `SHELF_FORK_SEEN_AT` short of the card, else
  `PASS_FORK_AT`'s."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["set_table_shelf"], solutions.PROCEDURES["set_table_shelf"][2]):
    library.define(solutions._def_name(source), source)
  body = library.entries["lay_fork"].procedure.body
  seen = {"spot.x": 0.45, "spot.y": 0.2, "spot.nx": (look or (0, 0))[0], "spot.ny": (look or (0, 0))[1],
          "left.x": 0.45 - to_go[0], "left.y": 0.2 - to_go[1]}
  for k in seen:
    monkeypatch.setitem(axes.SENSORS, k, SimpleNamespace(read=lambda life, k=k: seen[k]))
  env, went = {"gz": 0.99}, []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] == "call":
        went.append(st[1])
      else:
        assert st[0] == "if", st
        for cond, then in st[1]:
          if cond[0] == "try":
            assert cond[2][1] == "spot" and not cond[1], cond
            held = look is not None
          else:
            held = lang._truth(value(cond))
          if held:
            walk(then)
            break
  pick, put = [i for i, st in enumerate(body) if st[0] == "verb" and st[1] == "reach"]
  lower = next(i for i in range(pick, put) if body[i][:2] == ("verb", "pull"))
  walk(body[pick + 1:lower])
  assert went == (["go"] if followed else []), went
  short = solutions.SHELF_FORK_SEEN_AT if followed else solutions.PASS_FORK_AT[0]
  assert abs(value(body[put][2]["x"]) - (0.45 - short)) < 1e-12
  assert solutions.SHELF_FORK_SEEN_AT == 0.18 and solutions.PASS_FORK_AT[0] == 0.20


def test_the_shelf_fork_steps_left_where_its_put_down_goes_past_the_shelf_s_line(monkeypatch):
  """On the shelf's trips the fork's put-down aimed 0.17-0.18 m left of the
  stance's middle failed 18 of 83 -- its pull down out of reach, or the
  stance turning under it -- where those stepped from 0.18-0.19 m, a step
  going about half its way, failed 1 of 42 (read off round 9's own rows;
  SimNotes, "The place laid from the kitchen's shelf"). A card that puts the
  fork's hand further left than `SHELF_FORK_PUT` is stepped toward, sideways,
  so that the hand goes `PASS_FORK_MID` left, and looked at again; one that
  does not is put down as read: the pass's rule (`PASS_FORK_LEFT`) at the
  shelf's own line, which the pass's is since the loop of 11-30 (its 0.17-0.18
  m put-downs ended out of reach above the table 4 times in 40). Off the
  reference's own source, run by the language."""
  from pluggybot.challenge import solutions
  a, b = solutions.PASS_FORK_AT
  assert solutions.PASS_FORK_MID < solutions.SHELF_FORK_PUT == solutions.PASS_FORK_LEFT
  for sy in (solutions.SHELF_FORK_PUT - b + 0.002, 0.05):
    steps = []
    x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": sy, "z": 0.75}, {"oz": 0.07, "k": a}, steps,
                     kind="set_table_shelf")
    assert len(steps) == 1 and abs(steps[0][0]) < 1e-12, (sy, steps)
    assert abs(steps[0][1] - (sy + b - solutions.PASS_FORK_MID)) < 1e-12, (sy, steps)
    assert abs(x - (0.5 - a)) < 1e-9 and abs(y - solutions.PASS_FORK_MID) < 1e-9, (sy, x, y)
  for sy in (solutions.SHELF_FORK_PUT - b - 0.002, 0.0, -0.04):
    steps = []
    x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": sy, "z": 0.75}, {"oz": 0.07, "k": a}, steps,
                     kind="set_table_shelf")
    assert not steps and abs(y - (sy + b)) < 1e-9, (sy, steps, y)


def test_the_shelf_fork_s_put_down_is_held_to_its_line_after_its_step(monkeypatch):
  """A step goes about half its way, so from 0.19-0.21 m left one step left
  26 of 50 of the shelf's fork put-downs still aimed past `SHELF_FORK_PUT`,
  and 4 of those lost the fork there (A9's reading of round 10's rows;
  SimNotes, "The place laid from the kitchen's shelf"). The card looked at
  after the step is held to the line again: still past it, one more step
  toward `PASS_FORK_MID` and a look; under it, none. Off the reference's own
  source, run by the language, each step going half of what it asks."""
  from pluggybot.challenge import solutions
  a, b = solutions.PASS_FORK_AT
  mid, line = solutions.PASS_FORK_MID, solutions.SHELF_FORK_PUT
  for far in (line + 0.04, line + 0.05):
    steps = []
    x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": far - b, "z": 0.75}, {"oz": 0.07, "k": a}, steps,
                     kind="set_table_shelf", gone=0.5)
    after = far - 0.5 * (far - mid)
    assert after > line
    assert len(steps) == 2 and all(abs(s[0]) < 1e-12 for s in steps), (far, steps)
    assert abs(steps[0][1] - (far - mid)) < 1e-12 and abs(steps[1][1] - (after - mid)) < 1e-12, (far, steps)
    assert abs(x - (0.5 - a)) < 1e-9 and abs(y - (after - 0.5 * (after - mid))) < 1e-9, (far, x, y)
  # ...where the one step leaves the hand inside the line, none more
  far = 2 * line - mid - 0.004
  steps = []
  x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": far - b, "z": 0.75}, {"oz": 0.07, "k": a}, steps,
                   kind="set_table_shelf", gone=0.5)
  assert len(steps) == 1 and abs(y - (far - 0.5 * (far - mid))) < 1e-9, (far, steps, y)
  # ...and one more at the most: where neither step takes a stride the card stays where it was,
  # and the fork is put down where the last look reads it (on the flown rows every second step,
  # 7 of 24 of them "too short" by the legs, left the aim inside the line)
  far = line + 0.04
  steps = []
  x, y = _put_down(monkeypatch, 2, {"x": 0.5, "y": far - b, "z": 0.75}, {"oz": 0.07, "k": a}, steps,
                   kind="set_table_shelf", gone=0.0)
  assert len(steps) == 2 and abs(y - far) < 1e-9, (far, steps, y)


def test_the_shelf_fork_s_look_after_its_step_is_taken_again_where_it_misses(monkeypatch):
  """A bare look that misses ends the run, and the shelf's fork put-down
  looked at the card that way after its step: a miss there would have ended
  it with the fork still in the hand (A8's review of round 10; in 171
  stepped put-downs it never missed). Off the reference's own source, run by
  the language: each look after a step that misses is taken again, once,
  and the fork is put down where the look that saw the card puts it."""
  from pluggybot.challenge import solutions
  a, b = solutions.PASS_FORK_AT
  mid, line = solutions.PASS_FORK_MID, solutions.SHELF_FORK_PUT
  far = line + 0.04
  for gone, missed, ends in ((1.0, (1,), mid), (0.5, (1, 3), None)):
    steps = []
    aim = _put_down(monkeypatch, 2, {"x": 0.5, "y": far - b, "z": 0.75}, {"oz": 0.07, "k": a}, steps,
                    kind="set_table_shelf", gone=gone, missed=missed)
    assert aim is not None, (gone, missed)
    after = far - gone * (far - mid)
    want = after if after <= line else after - gone * (after - mid)
    assert abs(aim[1] - (want if ends is None else ends)) < 1e-9, (gone, missed, aim)
  # ...but once: the look and its second try both missing still end the run
  aim = _put_down(monkeypatch, 2, {"x": 0.5, "y": far - b, "z": 0.75}, {"oz": 0.07, "k": a}, [],
                  kind="set_table_shelf", missed=(1, 2))
  assert aim is None


def _fork_pick(monkeypatch, first: dict, later: list) -> tuple[dict, list]:
  """The shelf reference's fork run from its left pre-pose to its reach at
  the fork, the language's own evaluator working each argument out: the
  locals the look after `near` set (`first`: px, py, gz, a), each later
  `spot(92)` reading the next of `later` (that look's spot readings, or None
  where it misses), every other verb doing what it said. The reach's
  worked-out arguments, and each call before it, its name and arguments."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY["set_table_shelf"], *solutions.PROCEDURES["set_table_shelf"]):
    library.define(solutions._def_name(source), source)
  body = library.entries["lay_fork"].procedure.body
  seen = {}
  for k in ("x", "y", "z", "ex", "ey"):
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, k=k: seen[k]))
  env, calls, later = dict(first), [], list(later)

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def args_of(args):
    return {k: v[1] if isinstance(v, tuple) and v[0] == "str" else value(v) for k, v in args.items()}

  def verb(name, args):
    calls.append((name, args_of(args)))
    if name == "spot":
      look = later.pop(0)
      if look is None:
        return False
      seen.clear()
      seen.update(look)
    return True

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] == "verb":
        if st[1] == "reach":
          return args_of(st[2])
        assert verb(st[1], st[2]), f"a bare {st[1]} that missed ends the run"
      elif st[0] == "if":
        for cond, then in st[1]:
          if cond[0] == "try":
            ok = verb(cond[2][1], cond[2][2])
            held = (not ok) if cond[1] else ok
          else:
            held = lang._truth(value(cond))
          if held:
            got = walk(then)
            if got is not None:
              return got
            break
        else:
          got = walk(st[2])
          if got is not None:
            return got
      elif st[0] == "while":
        while lang._truth(value(st[1])):
          assert walk(st[2]) is None
      elif st[0] != "pass":
        raise AssertionError(f"the fork's pick holds a {st[0]} this walk does not follow")
    return None
  pose = next(i for i, st in enumerate(body) if st[0] == "verb" and st[1] == "move")
  reach = walk(body[pose:])
  assert reach is not None, "the fork's run never reaches for the fork"
  return reach, calls


def test_the_shelf_fork_s_look_after_its_pre_pose_turns_toward_it_where_it_misses(monkeypatch):
  """The fork's look after its left pre-pose missed exactly where the fork
  stood past 32 deg left of the robot (all 18 of 384 trips that missed, at
  31.7-35.0 deg; every look that saw it, at 32.0 or less): the pre-pose had
  turned the robot right 3 deg, and the reach, aimed at the look from
  before that turn, landed the grip 1.8 cm along the fork and 2.6 across it
  -- 11 of those 18 lost the fork (A9's reading of round 10's rows;
  SimNotes, "The place laid from the kitchen's shelf"). Off the reference's
  own source, run by the language: where that look misses, the robot turns
  `SHELF_LOOK_TURN` toward the fork, takes the pre-pose again, looks again,
  and reaches where that look reads the fork, its jaws along the fork's
  edge as that look reads it; where it sees it, it reaches there."""
  from pluggybot.challenge import solutions
  first = {"px": 0.44, "py": 0.25, "gz": 0.99, "a": 0.05}
  t = 0.12
  again = {"x": 0.47, "y": 0.18, "z": 0.965, "ex": math.cos(t), "ey": math.sin(t)}
  reach, calls = _fork_pick(monkeypatch, first, [None, again])
  names = [n for n, _ in calls]
  missed = names.index("spot")
  assert calls[missed + 1:missed + 2] == [("step", {"ahead": 0, "left": 0, "turn": solutions.SHELF_LOOK_TURN})], calls
  assert calls[missed + 2:missed + 6] == [
    ("move", {"axis": "left_shoulder_roll", "target": solutions.SHELF_LEFT_ROLL}),
    ("move", {"axis": "left_elbow", "target": solutions.SHELF_LEFT_ELBOW}),
    ("open_hand", {"hand": "left"}), ("spot", {"tag": 92})], calls
  assert abs(reach["x"] - again["x"]) < 1e-12 and abs(reach["y"] - again["y"]) < 1e-12, reach
  assert abs(reach["z"] - (again["z"] + 0.0264 + 0.06)) < 1e-9, reach
  assert abs(reach["fx"] - 0.5 * math.cos(t)) < 1e-9 and abs(reach["jy"] + math.cos(t)) < 1e-9, reach
  # ...and where it sees the fork, no turn: the reach there, its jaws as first read
  seen = {"x": 0.43, "y": 0.26, "z": 0.97, "ex": 1.0, "ey": 0.0}
  reach, calls = _fork_pick(monkeypatch, first, [seen])
  assert "step" not in [n for n, _ in calls], calls
  assert abs(reach["x"] - seen["x"]) < 1e-12 and abs(reach["y"] - seen["y"]) < 1e-12, reach
  assert abs(reach["z"] - (first["gz"] + 0.06)) < 1e-9, reach
  assert abs(reach["fx"] - 0.5 * math.cos(first["a"])) < 1e-9, reach


def test_the_shelf_fork_s_near_that_misses_turns_further_toward_it_and_steps_as_near_does():
  """Where all three of `near`'s looks missed the fork -- the robot arrived
  turned 6-10 deg right of the shelf, its looks' bows turned it further, and
  `near`'s own turn and step left the fork past the picture's side -- the
  fork's run ended at `near`'s last look, unpicked (4 of 384 trips; A8's
  reading of round 10's rows). Off the reference's own source: `near` is the
  fork's run's test, and where it reads false the robot turns
  `SHELF_NEAR_TURN` toward the fork, looks, and where it sees it steps as
  `near`'s own step steps, its distances the run's."""
  import ast as _ast
  from pluggybot.challenge import solutions
  near_src = solutions.LIBRARY["set_table_pass"][2]
  fn = _ast.parse(solutions.PROCEDURES["set_table_shelf"][2]).body[0]
  i = next(j for j, st in enumerate(fn.body) if "to_shelf(" in _ast.unparse(st))
  st = fn.body[i]
  a = round(0.44 + solutions.SHELF_NEAR_BACK, 4)
  assert isinstance(st, _ast.If) and _ast.unparse(st.test) == (
    f"not to_shelf({solutions.SHELF_S['fork']:g}, 92, {a:g}, 0.2)"), _ast.unparse(st)
  assert _ast.unparse(st.body[0]) == f"if not step(0, 0, {solutions.SHELF_NEAR_TURN:g}):\n    pass"
  seen = st.body[1]
  assert isinstance(seen, _ast.If) and _ast.unparse(seen.test) == "spot(92)", _ast.unparse(seen)
  own = [_ast.unparse(s) for s in _ast.parse(near_src).body[0].body[1:]]
  assert own[0] == "x = read('spot.x') - a" and own[1] == "y = read('spot.y') - b", own
  want = [s.replace("- a", f"- {a:g}").replace("- b", "- 0.2") for s in own]
  assert [_ast.unparse(s) for s in seen.body] == want, [_ast.unparse(s) for s in seen.body]
  assert solutions.SHELF_NEAR_TURN > solutions.SHELF_LOOK_TURN


def _shelf_cup_reset(monkeypatch, card: dict, moved: dict, swung: tuple | None,
                     kind: str = "set_table_shelf") -> list:
  """The shelf reference's cup run (or `kind`'s) from its put-down's reach to
  its let-go, the language's own evaluator working each argument out
  (`lang._eval`), as `_cup_set_down` runs the pass's: the card read at `card`
  until the reach, then at `moved`; the hand's sensed place where each move
  sent it -- but the re-set's move, the first `move_hand` after the card is
  looked at again, given `swung`, reads false and leaves the hand that far off
  where it was sent (x, y, m). Each call's name and worked-out arguments, a
  procedure's (`go`) as a verb's, in order."""
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in (*solutions.LIBRARY[kind], *solutions.PROCEDURES[kind]):
    library.define(solutions._def_name(source), source)
  body = library.entries["lay_cup"].procedure.body
  now = dict(card)
  hand = {}
  for k in ("x", "y", "z", "nx", "ny"):
    monkeypatch.setitem(axes.SENSORS, f"spot.{k}", SimpleNamespace(read=lambda life, k=k: now[k]))
  for k in ("x", "y", "z"):
    monkeypatch.setitem(axes.SENSORS, f"right.{k}", SimpleNamespace(read=lambda life, k=k: hand[k]))
  env = {"ox": 0.004, "oy": -0.006, "oz": 0.075}
  calls, began = [], []

  def value(expr):
    return lang._eval(expr, env, SimpleNamespace(), facts)

  def verb(name, args):
    got = {k: v[1] if isinstance(v, tuple) and v[0] == "str" else value(v) for k, v in args.items()}
    calls.append((name, got))
    if name == "reach":
      hand.update(x=got["x"], y=got["y"], z=got["z"] - 0.09)
      now.update(moved)
    elif name == "pull":
      way = [got[k] for k in ("dx", "dy", "dz")]
      n = math.sqrt(sum(v * v for v in way))
      hand.update(**{k: hand[k] + got["distance"] * v / n for k, v in zip("xyz", way)})
    elif name == "move_hand":
      began.append(dict(hand))
      reset = (any(n == "spot" for n, _ in calls[:-1])
               and not any(n == "move_hand" for n, _ in calls[:-1]))
      if reset and swung is not None:
        hand.update(x=got["x"] + swung[0], y=got["y"] + swung[1], z=got["z"])
        return False
      hand.update(x=got["x"], y=got["y"], z=got["z"])
    return True

  def walk(stmts):
    for st in stmts:
      if st[0] == "set":
        env[st[1]] = value(st[2])
      elif st[0] in ("verb", "call"):
        verb(st[1], st[2])
        if st[1] == "open_hand":
          return True
      elif st[0] == "if":
        for cond, then in st[1]:
          if cond[0] == "try":
            ok = verb(cond[2][1], cond[2][2])
            held = (not ok) if cond[1] else ok
          else:
            held = lang._truth(value(cond))
          if held:
            if walk(then):
              return True
            break
        else:
          if walk(st[2]):
            return True
      elif st[0] != "pass":
        raise AssertionError(f"the cup's set-down holds a {st[0]} this walk does not follow")
    return False
  last_reach = max(i for i, st in enumerate(body) if st[0] == "verb" and st[1] == "reach")
  a = math.atan2(card["ny"], card["nx"])
  ca, cb = solutions.PASS_CUP_AT
  env.update(a=a, tx=card["x"] - ca * math.cos(a) + cb * math.sin(a) - env["ox"],
             ty=card["y"] - ca * math.sin(a) - cb * math.cos(a) - env["oy"], tz=0.89)
  assert walk(body[last_reach:]), "the cup is never let go"
  return calls, began


def test_the_shelf_cup_s_re_set_slides_as_the_pass_s(monkeypatch):
  """The shelf's cup re-set was the pass's lifted one, its move taken back
  by a `go` where it read false (its round 9): of the 3 cups the shelf lost
  in A3's and A6's 96 flights on the release tree, 2 followed a re-set move
  that read false, the cup let go 2.8 cm off or coming down at 0.55 m/s after
  the undo. Since its round 12 the shelf slides it as the pass does
  (`PASS_CUP_SLIDE`). Off the reference's own source, run by the language:
  no pull between the card's second look and the let-go, the hand moved by
  what the look reads at the pressed height, `PASS_CUP_SLIDE_UP` higher; and
  where that move reads false the cup is let go where it is, never taken
  back."""
  from pluggybot.challenge import solutions
  card = {"x": 0.47, "y": 0.06, "z": 0.775, "nx": math.cos(0.05), "ny": math.sin(0.05)}
  d = math.radians(2.5)
  turned = {"x": card["x"] * math.cos(d) - card["y"] * math.sin(d),
            "y": card["x"] * math.sin(d) + card["y"] * math.cos(d), "z": card["z"],
            "nx": math.cos(0.05 + d), "ny": math.sin(0.05 + d)}
  calls, began = _shelf_cup_reset(monkeypatch, card, turned, swung=None)
  assert [n for n, _ in calls] == ["reach", "pull", "spot", "move_hand", "open_hand"], calls
  slide = calls[3][1]
  assert math.isclose(slide["z"], began[-1]["z"] + solutions.PASS_CUP_SLIDE_UP, abs_tol=1e-9), (slide, began)
  assert not math.isclose(slide["y"], began[-1]["y"], abs_tol=1e-6), "the re-set moved nothing"
  calls, began = _shelf_cup_reset(monkeypatch, card, turned, swung=(-0.01, -0.07))
  assert [n for n, _ in calls] == ["reach", "pull", "spot", "move_hand", "open_hand"], calls


def test_the_pass_cup_s_re_set_slides_and_lets_go_where_its_move_ends(monkeypatch):
  """The pass's cup re-set slides the cup on the table (`PASS_CUP_SLIDE`):
  lifted 1.5 cm, its move went out of reach and swung the hand about 7 cm to
  the right (both of round 2's dev cup misses), and the press down after a
  good move drifted the cup 1.1-2.7 cm ahead (the bar's tour's three)
  (SimNotes, "The place laid from the pass", round 14). Off the reference's
  own source, run by the language: no pull between the card's second look and
  the let-go -- never lifted, never pressed again -- the hand moved by what the
  look reads at the pressed height, `PASS_CUP_SLIDE_UP` higher; and where that
  move reads false, the cup is let go where it is, never taken back: on the
  table the kitchen shelf's undo of its round 9 (a `go` back) dragged a cup
  its jaws no longer held at 0.56 m/s, and the grade failed it (round 3)."""
  from pluggybot.challenge import solutions
  card = {"x": 0.47, "y": 0.06, "z": 0.775, "nx": math.cos(0.05), "ny": math.sin(0.05)}
  d = math.radians(2.5)
  turned = {"x": card["x"] * math.cos(d) - card["y"] * math.sin(d),
            "y": card["x"] * math.sin(d) + card["y"] * math.cos(d), "z": card["z"],
            "nx": math.cos(0.05 + d), "ny": math.sin(0.05 + d)}
  calls, began = _shelf_cup_reset(monkeypatch, card, turned, swung=None, kind="set_table_pass")
  assert [n for n, _ in calls] == ["reach", "pull", "spot", "move_hand", "open_hand"], calls
  press, slide = calls[1][1], calls[3][1]
  assert press["dz"] == -1, press
  pressed = began[-1]
  assert math.isclose(slide["z"], pressed["z"] + solutions.PASS_CUP_SLIDE_UP, abs_tol=1e-9), (slide, pressed)
  assert not math.isclose(slide["y"], pressed["y"], abs_tol=1e-6), "the re-set moved nothing"
  calls, began = _shelf_cup_reset(monkeypatch, card, turned, swung=(-0.01, -0.07), kind="set_table_pass")
  names = [n for n, _ in calls]
  assert names == ["reach", "pull", "spot", "move_hand", "open_hand"], names


def test_the_pass_walk_s_last_step_turns_the_feet_to_face_s_target_and_is_taken_again(monkeypatch):
  """The pass's walk ends on a step in to 0.9 m off the pass's tags
  (`solutions.PASS_TO`). Its `face` closes on the pelvis, the feet 3-12 deg
  right of the target, and the fork's tag then lay out of the picture (#837,
  B83: by camera 12 of 20 passed, 18 with the step turned). So every try of
  that step turns by `face`'s target less the way its feet face, the short way
  round, READ AFRESH (a refused step turns them); one refused with its legs
  counting under 5 cm walked, its tries' summed (three of 4.9 cm and then the
  whole step stood it 0.35 m on), is taken again, three times at most, and one
  that goes, or walked further, never."""
  import math
  from types import SimpleNamespace
  from pluggybot.challenge import solutions
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in solutions.LIBRARY["set_table_pass"]:
    library.define(solutions._def_name(source), source)
  body = library.entries["to_pass"].procedure.body
  reads = {"find.x": 23.4, "find.y": -14.7, "step.dx": 0.0, "stance.heading": 0.0}
  for key in reads:
    monkeypatch.setitem(axes.SENSORS, key, SimpleNamespace(read=lambda life, key=key: reads[key]))

  def flown(off, tries, tag68=(23.4, -14.7)):
    """The turns the walk asks: its feet `off[i]` rad right of the target as
    try i begins, try i ending as `tries[i]` = (went, metres walked) says;
    tag 68 found at `tag68`, 69 at (23.4, -13.7)."""
    env, turns, faced = {"s": -0.10}, [], []

    def value(expr):
      return lang._eval(expr, env, SimpleNamespace(), facts)

    def feet():
      h = faced[-1] - off[min(len(turns), len(off) - 1)]
      reads["stance.heading"] = math.atan2(math.sin(h), math.cos(h))

    def verb(name, args):
      if name == "find":
        reads["find.x"], reads["find.y"] = tag68 if value(args["tag"]) == 68 else (23.4, -13.7)
      if name == "face":
        faced.append(value(args["heading"]))
        feet()
      if name != "step":
        return True
      assert (value(args["ahead"]), value(args["left"]) if "left" in args else 0.0) == (0.2, 0.0)
      went, reads["step.dx"] = tries[len(turns)]
      turns.append(round(value(args["turn"]), 6) if "turn" in args else 0.0)
      feet()
      return went

    def walk(stmts):
      for s in stmts:
        if s[0] == "set":
          env[s[1]] = value(s[2])
        elif s[0] == "verb":
          assert verb(s[1], s[2]), f"a bare {s[1]} the walk does not follow failed"
        elif s[0] == "while":
          while lang._truth(value(s[1])):
            walk(s[2])
        elif s[0] == "if":
          for cond, then in s[1]:
            if cond[0] == "try":
              ok = verb(cond[2][1], cond[2][2])
              held = (not ok) if cond[1] else ok
            else:
              held = lang._truth(value(cond))
            if held:
              walk(then)
              break
          else:
            walk(s[2])
        elif s[0] != "pass":
          raise AssertionError(f"the walk holds a {s[0]} it does not follow")
    walk(body)
    return faced[-1], turns
  no, part, yes = (False, 0.0), (False, 0.10), (True, 0.2)
  assert flown([0.12], [yes])[1] == [0.12]
  # ...the target by the map's seam and its feet past it: the short way round
  target, turns = flown([-0.12], [yes], tag68=(23.36, -14.7))
  assert math.pi - 0.12 < target < math.pi and turns == [-0.12]
  assert flown([0.12, 0.05, -0.03], [no, (False, 0.049), yes])[1] == [0.12, 0.05, -0.03]
  assert flown([0.12, 0.05], [no, part])[1] == [0.12, 0.05]
  assert flown([0.12], [part])[1] == [0.12]
  inch = (False, 0.03)
  assert flown([0.12, 0.05], [inch, inch, yes])[1] == [0.12, 0.05]
  assert flown([0.12, 0.05], [no] * 9)[1] == [0.12, 0.05, 0.05, 0.05]


def _hash(text):
  import hashlib
  return hashlib.sha1(text.encode()).hexdigest()[:12]


def _split(text):
  """A text of several procedures, one source each, in its order."""
  return ["def " + p.rstrip() + "\n" for p in ("\n" + text).split("\ndef ")[1:]]


def _run(monkeypatch, sources, name, reads, verb):
  """A reference's procedure run by the language itself, its verbs the test's:
  `verb(name, args)` says whether each went, `reads` what the sensors it names
  read."""
  from types import SimpleNamespace
  from pluggybot import tick
  from pluggybot.lifecycle import HUMANOID_HOME, world_facts
  from pluggybot.procedure import axes, lang
  from pluggybot.procedure import library as lib
  from pluggybot.procedure import steps as st
  facts = world_facts(HUMANOID_HOME)
  library = lib.Library(facts)
  for source in sources:
    library.define(source[4:source.index("(")], source)
  for key in reads:
    monkeypatch.setitem(axes.SENSORS, key, dataclasses.replace(
      axes.SENSORS[key], read=lambda life, key=key: reads[key]))
  monkeypatch.setattr(st, "asked_routine", lambda life: tick.result(""))
  monkeypatch.setattr(st, "run_verb", lambda life, spec, args, *a, **kw: tick.result(
    {"ok": verb(spec.name, args)}))
  life = SimpleNamespace(data=SimpleNamespace(time=0.0), _say=lambda *a, **kw: None,
                         body=SimpleNamespace(falls=0, watch=lambda tag: None), dead=None)
  ran = lang.run_procedure_routine(life, library.entries[name].procedure, facts)
  while True:
    try:
      next(ran)
    except StopIteration as end:
      return end.value


def _squares(monkeypatch, source, off, went=()):
  """What a walk asks once its one `face` is done, its feet `off[i]` rad right
  of the target after i turns, turn i refused where `went[i]` is False: (each
  turn asked, the verb that comes after them)."""
  reads = {"find.x": 5.0, "find.y": 1.0, "find.facing": 0.1, "stance.heading": 0.0,
           "spot.x": 1.0, "spot.y": 0.0, "spot.nx": -1.0, "spot.ny": 0.0, "step.turn": 0.0}
  faced, turns, after = [], [], []

  def verb(name, args):
    if name == "face":
      faced.append(args["heading"])
    elif faced and not after and name == "step":
      assert (args["ahead"], args.get("left", 0.0)) == (0, 0), "a turn on the spot"
      turns.append(round(args["turn"], 6))
    elif faced:
      after.append(name)
    if faced:
      h = faced[0] - off[min(len(turns), len(off) - 1)]
      reads["stance.heading"] = math.atan2(math.sin(h), math.cos(h))
    return name != "step" or bool(after) or went[len(turns) - 1:len(turns)] != (False,)
  assert _run(monkeypatch, [source], source[4:source.index("(")], reads, verb)["ok"]
  return turns, after[0]


@pytest.mark.parametrize("job", ["DRAWER", "TABLE"])
def test_a_squared_walk_turns_its_feet_to_face_s_target(monkeypatch, job):
  """`face` closes on the pelvis, the feet 3-12 deg right of its target (#837):
  the job's walk turns them by the target less `stance.heading`, read afresh:
  once always, again while over 2 deg off, three turns at most, the short way
  round, and a turn that does not go never ends the walk."""
  from pluggybot.challenge import solutions
  walk = getattr(solutions, job)[0]
  assert _squares(monkeypatch, walk, [0.12, 0.0]) == ([0.12], "spot")
  assert _squares(monkeypatch, walk, [0.01, 0.01])[0] == [0.01], "once, however little"
  two = math.radians(2)
  assert _squares(monkeypatch, walk, [0.12, 1.05 * two, 0.95 * two])[0] == [0.12, round(1.05 * two, 6)]
  assert _squares(monkeypatch, walk, [0.12, -0.05, 0.05, 0.05])[0] == [0.12, -0.05, 0.05]
  assert _squares(monkeypatch, walk, [0.12] * 4, (False,) * 3) == ([0.12] * 3, "spot")
  # ...its feet the map's seam past the target: the short way, never near a whole turn
  assert _squares(monkeypatch, walk, [-3.0, 0.0])[0] == [-3.0]


def test_only_the_jobs_named_square_their_feet():
  """The drawer's walk is `APPROACH` with its feet squared; the text is shared,
  and squaring every `face` cost other jobs (#837): the door's, the cube's and
  the chest's walks are `APPROACH` alone, character for character (its hashes
  moved once since, for the second look at a slanted handle)."""
  from pluggybot.challenge import solutions
  walks = {name: getattr(solutions, name)[0] for name in ("DOOR", "CUBE", "CHEST")}
  assert {n: _hash(w) for n, w in walks.items()} == {
    "DOOR": "71b75921e7aa", "CUBE": "d4df7ddb8a75", "CHEST": "f8324917501c"}
  square = solutions.SQUARE % "f + 3.14159 - 6.28318 * (f > 0)"
  assert _hash(solutions.DRAWER[0].replace(square, "")) == "874b3a9e587d"
  assert solutions.DRAWER[0].count(square) == 1


def test_the_table_s_walk_alone_squares_its_feet_of_those_off_its_text():
  """The table's walk is `TABLE_APPROACH` with its feet squared (#837); the
  pass's and the kitchen shelf's walks to the place and the clear's, off the
  same text, stay as they were, character for character."""
  from pluggybot.challenge import solutions
  place = {name: _hash(next(p for p in solutions.LIBRARY[name] if p.startswith("def to_place(")))
           for name in ("set_table_pass", "set_table_shelf")}
  assert place == {"set_table_pass": "bb4dc940be48", "set_table_shelf": "bb4dc940be48"}
  assert _hash(solutions.CLEAR[0]) == "d23cc0bdecb6"
  square = solutions.SQUARE % "0.785"
  assert solutions.TABLE[0].count(square) == 1
  assert _hash(solutions.TABLE[0].replace(square, "")) == "c3b808570242"


@pytest.mark.parametrize("job, name", [
  ("set_table", "to_table"), ("clear_table", "to_table"),
  ("set_table_pass", "to_place"), ("set_table_shelf", "to_place")])
def test_the_table_walk_steps_ahead_for_a_card_its_first_look_misses(monkeypatch, job, name):
  """A walk that ended 13 cm short of its goal had the place's card at the
  picture's top edge, unread, and the run ended there (#837): the first look
  missed, and only then, the robot steps 0.12 m ahead and looks once more."""
  from pluggybot.challenge import solutions
  texts = (*solutions.LIBRARY.get(job, ()), *solutions.PROCEDURES[job])
  walk = next(p for p in texts if p.startswith(f"def {name}("))

  def flown(missed):
    """Its verbs from the first look at the card on, that look and the next
    `missed` times unread."""
    reads = {"find.x": 5.0, "find.y": 1.0, "find.facing": 0.1, "stance.heading": 0.785,
             "spot.x": 0.8, "spot.y": 0.0, "spot.nx": -1.0, "spot.ny": 0.0, "step.turn": 0.0}
    did, looks = [], []

    def verb(verb_, args):
      if verb_ == "spot":
        assert args["tag"] == 93
        looks.append(1)
      if looks:
        did.append((verb_, *(round(args[k], 4) for k in ("ahead", "left", "turn") if k in args)))
      return verb_ != "spot" or len(looks) > missed
    call = "def go():\n  %s(%s)\n" % (name, "0.785" if name == "to_place" else "")
    return _run(monkeypatch, [walk, call], "go", reads, verb)["ok"], did
  ok, plain = flown(0)
  assert ok and plain[0] == ("spot",) and not any(v[:2] == ("step", 0.12) for v in plain)
  ok, again = flown(1)
  assert ok and again[:3] == [("spot",), ("step", 0.12, 0), ("spot",)]
  assert again[2:] == plain, "read at the second look, the walk goes on as it did"
  assert flown(2)[0] is False, "one more look, never a third"


def test_the_pass_cup_unread_as_the_hand_is_ready_is_lined_up_to_again(monkeypatch):
  """The last step in left the cup's code past the picture's side, and its run
  ended at the look the grasp is aimed by (#837): that look missed, and only
  then, the cup is lined up to again, the arm that `near`'s step sent home is
  put out again, and the cup is looked for once more. The kitchen
  shelf's cup run, with looks of its own there, has none of it."""
  import re
  from pluggybot.challenge import solutions
  run = solutions.PROCEDURES["set_table_pass"][0]
  library = [p if p.startswith("def near(") else p[:p.index("\n")] + "\n  wait(0.1)\n"
             for p in solutions.LIBRARY["set_table_pass"]]

  def flown(missed):
    """The looks at the cup and the steps from the open hand to its reach, the
    first `missed` of those looks unread; whether it reached."""
    reads = {k: 0.0 for k in re.findall(r'read\("([^"]+)"\)', "".join([run, *library]))}
    reads.update({"spot.x": 0.47, "spot.y": -0.25, "spot.z": 1.0, "right.held": 1.0})
    opened, looks, did, reached, arm = [], [], [], [], []

    def verb(name, args):
      if opened and not reached and name in ("spot", "step", "move", "open_hand"):
        arm.append((name, *args.values()))
      if name == "open_hand":
        opened.append(1)
      elif opened and not reached and name in ("spot", "step"):
        did.append(name)
        looks.extend([1] * (name == "spot"))
        return name != "spot" or len(looks) > missed
      elif opened and name == "reach":
        reached.append(1)
      return True
    _run(monkeypatch, [*library, run], run[4:run.index("(")], reads, verb)
    return did, bool(reached), arm
  assert flown(0)[:2] == (["spot"], True)
  did, reached, arm = flown(1)
  last = max(i for i, a in enumerate(arm) if a[0] == "step")
  assert arm[last + 1:-1] == [("move", "right_shoulder_roll", -0.9), ("move", "right_elbow", 1.4),
                              ("open_hand", "right")], arm
  assert arm[-1][0] == "spot"
  assert reached and did[:2] == ["spot", "spot"] and did[-1] == "spot" and did.count("spot") == 3
  # ...`near`'s three looks and the last, all missed: the run ends, nothing reached
  assert flown(99)[1] is False
  shelf = solutions.PROCEDURES["set_table_shelf"][0]
  assert solutions.PASS_CUP_UNREAD[1] in run and solutions.PASS_CUP_UNREAD[1] not in shelf


@pytest.mark.parametrize("piece", [0, 1])
def test_the_shop_s_shelf_steps_back_for_its_candle_and_left_for_a_label(monkeypatch, piece):
  """Stood 5 cm too near its cart the robot has the candle's code under the
  picture, and the 8 cm to the left it stepped on a miss could not help (#837):
  a miss of the candle steps 8.5 cm back. A miss of the frame or of a label is
  as it was, and what each line-up asks where the code is read is too, a first
  descent stopped and tried again included: `hands_check.SHELF` is the old text,
  unmoved. ⚠ The capability check's shelf flight is not it: `walk_in` flies this
  one, so that check's rows change with it."""
  from pluggybot.challenge import solutions
  from pluggybot.evaluation import hands_check
  slot = {0: 82, 1: 79}[piece]

  def flown(text, cart_misses, label_misses=0, at=(0.45, 0.30), stopped=0):
    """Every verb `one` asks, with its arguments, its first `stopped` hand
    moves ending false."""
    reads = {"stance.heading": 0.0, "spot.x": 0.0, "spot.y": 0.0, "spot.z": 1.0, "spot.nx": 1.0,
             "spot.ny": 0.0, "left.x": 0.0, "left.y": 0.0, "left.z": 0.0, "step.dx": 0.0,
             "step.dy": 0.0, "reach.turn": 0.0, "pull.force": 6.0}
    seen, asked, moved = {}, [], []

    def verb(name, args):
      if name == "move_hand":
        moved.append(1)
      asked.append((name, *((k, round(v, 6) if isinstance(v, float) else v)
                            for k, v in sorted(args.items()))))
      if name == "spot":
        tag = args["tag"]
        seen[tag] = seen.get(tag, 0) + 1
        cart = tag == 77 - piece
        reads["spot.x"], reads["spot.y"] = at if cart else (0.5, 0.22)
        return seen[tag] > (cart_misses if cart else label_misses)
      return name != "move_hand" or len(moved) > stopped
    go = "def go():\n  one(%d,%d)\n" % (slot, piece)
    ran = _run(monkeypatch, [*_split(text)[:0:-1], go], "go", reads, verb)
    return ran["ok"], asked
  new, old = solutions.STOCK[1], hands_check.SHELF
  assert len(new % {"frame": 82, "candle": 79}) <= 3000, "the language's cap"
  for misses in ((0, 0), (0, 1), (0, 2)):
    assert flown(new, *misses) == flown(old, *misses), "the candle's miss alone is new"
  plain = [a[0] for a in flown(new, 0)[1]]
  for stopped in (1, 2):
    again = flown(new, 0, stopped=stopped)
    assert again == flown(old, 0, stopped=stopped), "the tests spelled shorter are the same tests"
    assert [a[0] for a in again[1]].count("close_hand") == plain.count("close_hand") + 1

  def first_step(text):
    ok, asked = flown(text, 1)
    return next(dict(a[1:]) for a in asked if a[0] == "step")
  if piece:
    step = first_step(new)
    assert (step["ahead"], step["left"]) == (-0.085, 0)
    assert (first_step(old)["ahead"], first_step(old)["left"]) == (0, 0.08)
  else:
    assert flown(new, 1) == flown(old, 1) and first_step(new)["left"] == 0.05


def _to_shelf(monkeypatch, facing, feet, seen, went=True, turns=False, b=-0.25, knock=0.0, short=1.0):
  """What the kitchen shelf's walk asks once it has faced the shelf, the pass's
  tags read as standing in a wall whose normal is `facing`: the heading it gave
  `face` and each step as (ahead, left, turn). The feet stand `feet` rad left of
  that heading throughout -- or, with `turns`, turn as each step asks -- the tag
  is read at look `seen` (None: never), and the step that lines up to it ends as
  `went` says, the feet turned `knock` by it. The first turn goes `short` of
  what it asks, ending false where that is not the whole."""
  from pluggybot.challenge import solutions
  across = facing - math.pi / 2
  reads = {"find.x": 0.0, "find.y": 0.0, "stance.heading": 0.0, "spot.x": 0.6, "spot.y": -0.15}
  faced, looks, steps = [], [], []

  def verb(name, args):
    if name == "find":
      k = args["tag"] == 68
      reads["find.x"], reads["find.y"] = 5 + k * math.cos(across), 1 + k * math.sin(across)
    elif name == "face":
      faced.append(args["heading"])
      reads["stance.heading"] = args["heading"] + feet
    elif name == "spot":
      looks.append(1)
      return seen is not None and len(looks) >= seen
    elif name == "step":
      steps.append(tuple(round(args.get(k, 0.0), 6) for k in ("ahead", "left", "turn")))
      turn = args.get("turn", 0.0)
      part = short if len(steps) == 1 else 1.0
      reads["stance.heading"] += turns * (turn * part if turn else knock)
      return part == 1 if turn else went
    return True
  run = f"def go():\n  to_shelf(0.4, 91, 0.5, {b})\n"
  ran = _run(monkeypatch, [*solutions.LIBRARY["set_table_shelf"][:2], run], "go", reads, verb)
  assert ran["ok"] is (seen is not None)
  return faced[-1], steps


@pytest.mark.parametrize("facing", [math.pi - 0.05, -math.pi + 0.05])
def test_the_shelf_s_third_look_turns_by_what_the_feet_miss(monkeypatch, facing):
  """`face` leaves the feet up to 18 deg off the shelf, so the fixed turn after
  a missed look can leave the piece outside the picture still, and a step ahead
  moved it further out (#837): only the third look, both before it missed,
  comes after a turn by the heading asked of `face` less the feet's own, on the
  spot. The headings are not wrapped: the shelf's lies by 0, whichever side of
  half a turn the wall's normal reads."""
  line_up = (0.1, 0.1, 0.0)
  feet = -0.3
  h, steps = _to_shelf(monkeypatch, facing, feet, seen=1)
  assert abs(h) < 0.1 and steps == [line_up], "read at once: no word of the others runs"
  assert _to_shelf(monkeypatch, facing, feet, seen=2)[1] == [(0, 0, -0.25), line_up]
  third = (0, 0, pytest.approx(-0.25 - feet, abs=1e-4))
  assert _to_shelf(monkeypatch, facing, feet, seen=3)[1] == [(0, 0, -0.25), third, line_up]
  assert _to_shelf(monkeypatch, facing, feet, seen=None)[1] == [(0, 0, -0.25), third]


def test_the_shelf_s_last_step_that_ends_false_is_squared_only_far_off(monkeypatch):
  """A step up to the piece that was stopped left the feet 17 deg off the shelf
  and the piece out of the picture (#837): the feet are turned back to `face`'s
  heading, only after a step that ended false and only over 0.2 rad off."""
  line_up = (0.1, 0.1, 0.0)
  facing = math.pi - 0.05
  assert _to_shelf(monkeypatch, facing, 0.3, seen=1)[1] == [line_up]
  assert _to_shelf(monkeypatch, facing, 0.19, seen=1, went=False)[1] == [line_up]
  for feet in (0.21, -0.3):
    back = (0, 0, pytest.approx(-feet, abs=1e-4))
    assert _to_shelf(monkeypatch, facing, feet, seen=1, went=False)[1] == [line_up, back]


@pytest.mark.parametrize("seen, feet", [(2, 0.0), (2, 0.1), (2, 0.3), (3, 0.0), (3, -0.3)])
@pytest.mark.parametrize("b", [-0.25, 0.2])
@pytest.mark.parametrize("short", [1.0, 0.4])
def test_the_shelf_s_stopped_last_step_is_squared_to_where_the_look_that_read_stood(
    monkeypatch, seen, feet, b, short):
  """Read only once `near` had turned toward it, the piece was turned out of the
  picture again by the squaring after a stopped last step, which went back to
  `face`'s heading (#837): the feet end by the heading they stood at for the
  look that read, whatever `face` left them off and wherever the first turn
  ended, so nothing turns where the stopped step left them there."""
  for knock in (0.0, 0.3, -0.3):
    h, steps = _to_shelf(monkeypatch, math.pi - 0.05, feet, seen, went=False, turns=True, b=b,
                         knock=knock, short=short)
    assert steps[0] == (0, 0, b) and steps[seen - 1][2] == 0, "the turns, then the step in"
    back = [(0, 0, pytest.approx(-knock, abs=1e-4))] if knock else []
    assert steps[seen:] == back, "back to the look's own heading, or no turn"


def test_the_far_shelf_steps_ahead_for_a_label_until_it_is_read_and_back_for_a_pick(monkeypatch):
  """The far shelf's looks (#837): a trip's label out of the picture is stepped
  toward, 0.12 m ahead, never #736's 0.08 m to the left, which left it unread;
  once read on that trip the robot is up to its shelf, and a miss steps left,
  never blind ahead; a pick's tag unread steps back, as it did."""
  from pluggybot.challenge import solutions

  def steps(looks, slot=84, piece=1):
    """The steps `one` asks for its label (its tag's looks in turn as `looks`
    says, a place (ahead, left) or None, the last again thereafter) between
    its carry and its reach."""
    reads = {"stance.heading": 0.0, "spot.x": 0.0, "spot.y": 0.0, "spot.z": 1.0, "spot.nx": 1.0,
             "spot.ny": 0.0, "left.x": 0.0, "left.y": 0.0, "left.z": 0.0, "step.dx": 0.0,
             "step.dy": 0.0, "pull.force": 6.0}
    faced, seen, asked, reached = [], [], [], []

    def verb(name, args):
      if name == "spot":
        at = (0.34 * piece, 0.21 + 0.015 * piece)
        if faced:
          at = looks[min(len(seen), len(looks) - 1)]
          seen.append(at)
          if at is None:
            return False
        reads["spot.x"], reads["spot.y"] = at[:2]
        # square on, but turned off square at a look the caller marks so
        reads["spot.ny"] = 0.1 if len(at) > 2 else 0.0
      elif name == "face":
        faced.append(1)
      elif name == "step" and faced and not reached:
        asked.append((round(args["ahead"], 6), round(args.get("left", 0.0), 6), "turn" in args))
      elif name == "reach" and faced:
        reached.append(1)
      return True
    _run(monkeypatch, [*solutions.FAR_LIBRARY, "def go():\n  one(%d,%d,0,0)\n" % (slot, piece)],
         "go", reads, verb)
    return asked, bool(reached)
  at = (0.5, 0.195)
  assert steps([at]) == ([], True)
  assert steps([None, at]) == ([(0.12, 0.0, False)], True)
  assert steps([None, None, at]) == ([(0.12, 0.0, False)] * 2, True)
  # ...never read: three steps, and its closing look ends the run
  assert steps([None]) == ([(0.12, 0.0, False)] * 3, False)
  # ...read from far out, then lost on the way in
  assert steps([(0.9, 0.195), None, at])[0][1:] == [(0.0, 0.08, False)]
  # ...lost by the turn that squares the robot, up at the shelf
  asked, reached = steps([(*at, "turned"), None, at])
  assert [a for a in asked if not a[2]] == [(0.0, 0.08, False)] and reached
  near = "def go():\n  near(76,0.34,0.225,0.08)\n"
  asked, looks = [], []

  def verb(name, args):
    if name == "spot":
      looks.append(1)
      return len(looks) > 1
    asked.append((round(args["ahead"], 6), round(args.get("left", 0.0), 6)))
    return True
  _run(monkeypatch, [solutions.FAR_LIBRARY[0], near], "go", {"spot.x": 0.34, "spot.y": 0.225}, verb)
  assert asked == [(-0.08, 0.0)]


@pytest.mark.parametrize("slot, piece", [(79, 1), (84, 1), (81, 0), (83, 0)])
def test_the_far_shelf_s_hand_goes_where_its_label_lies_from_the_feet_as_they_turned(
    monkeypatch, slot, piece):
  """The reach over a board and the carry onto it turn the feet up to 6 deg,
  and the piece stood 1 cm off its label a degree (#837). So before it is
  pressed down the hand goes to where the label's whole place lies from the
  feet now, off the place first asked -- ahead as well as left --, twice at
  most, and not for under 0.5 cm."""
  from pluggybot.challenge import solutions
  tag = slot + 3 * (slot < 82)
  left_at = 0.23 - 0.035 * (slot > 81)

  def flown(turns, miss=0.0):
    """The hand's moves between the piece out over its board and its press
    down, as (what the piece is off its label, ahead and left in the frame of
    the feet as the reach began): its feet `turns[i]` rad round after the i-th
    carry, each re-aim ending `miss` m left of the place asked."""
    reads = {"stance.heading": 0.0, "spot.x": 0.0, "spot.y": 0.0, "spot.z": 1.0, "spot.nx": 1.0,
             "spot.ny": 0.0, "left.x": 0.0, "left.y": 0.0, "left.z": 0.0, "step.dx": 0.0,
             "step.dy": 0.0, "pull.force": 6.0}
    grip, walked, out, ended = [], [], [], []

    def off():
      h, (q, side) = reads["stance.heading"], grip
      x, y = reads["left.x"] + q, reads["left.y"] + side
      return (x * math.cos(h) - y * math.sin(h) - 0.5, x * math.sin(h) + y * math.cos(h) - left_at)

    def verb(name, args):
      if name == "spot":
        at = (0.5, left_at) if args["tag"] == tag else (0.34 * piece, 0.21 + 0.015 * piece)
        reads["spot.x"], reads["spot.y"] = at
      elif name == "drive_to":
        walked.append(1)
      elif name in ("reach", "move_hand"):
        for k in "xyz":
          reads["left." + k] = args[k]
        if name == "move_hand" and walked and not ended:
          reads["left.y"] += miss * bool(out)
          reads["stance.heading"] = turns[min(len(out), len(turns) - 1)]
          out.append(off())
      elif name == "close_hand":
        # where its grip holds the piece: ahead of the hand, and to its left
        spot = (0.34 * piece + 0.01 * (1 - piece), 0.21 + 0.015 * piece)
        grip[:] = (spot[0] - reads["left.x"], spot[1] - reads["left.y"])
      elif name == "pull" and walked and args["dz"] < 0:
        ended.append(off())
      return True
    helpers = solutions.FAR_LIBRARY
    run = "def go():\n  one(%d,%d,0,0)\n" % (slot, piece)
    assert _run(monkeypatch, [*helpers, run], "go", reads, verb)["ok"]
    return out, ended[0]
  # the piece's place on the board as #736 asks it, ahead: 8 cm behind the label
  ahead = 0.08
  for turn in (-0.10, -0.03, 0.06):
    out, (x, y) = flown([turn, turn])
    assert len(out) == 2, "one re-aim, and the feet no further round"
    assert (x, y) == (pytest.approx(ahead, abs=1e-6), pytest.approx(0.0, abs=1e-6)), turn
  # ...read afresh where the re-aim turns them again, and never a third time
  out, (x, y) = flown([-0.05, -0.10, -0.10])
  assert len(out) == 3 and (x, y) == (pytest.approx(ahead, abs=1e-6), pytest.approx(0.0, abs=1e-6))
  assert len(flown([-0.05, -0.10, -0.15, -0.20])[0]) == 3
  # ...a miss under 0.5 cm stands
  assert len(flown([-0.05, -0.05], miss=0.004)[0]) == 2
  assert len(flown([-0.05, -0.05], miss=0.006)[0]) == 3


@pytest.mark.parametrize("slot, piece", [(79, 1), (84, 1), (81, 0), (83, 0)])
def test_the_far_shelf_s_re_aim_asks_the_height_it_was_carried_in_at(monkeypatch, slot, piece):
  """A loaded hand ends 1.2 to 2.5 cm under the height it is asked: re-aimed at
  the height it READ, it sank again each time, and the piece was on its board or
  within 0.5 cm of it before the press down (#837, 6 set-downs of 8)."""
  from pluggybot.challenge import solutions
  reads = {"stance.heading": 0.0, "spot.x": 0.5, "spot.y": 0.21, "spot.z": 1.0, "spot.nx": 1.0,
           "spot.ny": 0.0, "left.x": 0.0, "left.y": 0.0, "left.z": 0.0, "step.dx": 0.0,
           "step.dy": 0.0, "pull.force": 6.0}
  walked, asked, pressed = [], [], []

  def verb(name, args):
    if name == "drive_to":
      walked.append(1)
    elif name in ("reach", "move_hand"):
      reads.update({"left.x": args["x"], "left.y": args["y"], "left.z": args["z"] - 0.016})
      if name == "move_hand" and walked and not pressed:
        reads["stance.heading"] -= 0.05
        asked.append(args["z"])
    elif name == "pull" and walked and args["dz"] < 0:
      pressed.append(1)
    return True
  _run(monkeypatch, [*solutions.FAR_LIBRARY, "def go():\n  one(%d,%d,0,0)\n" % (slot, piece)],
       "go", reads, verb)
  assert len(asked) == 3 and pressed
  assert asked[1:] == [pytest.approx(asked[0], abs=1e-9)] * 2


def _far_pick(monkeypatch, piece, ahead, went=True):
  """What the far shelf's `one` asks of the legs from its first look at a piece
  on the cart, read `ahead` m off, until its first drive with it, as (verb,
  ahead, left), its grasp's close as ("close_hand",)."""
  from pluggybot.challenge import solutions
  reads = {"stance.heading": 0.0, "spot.x": ahead, "spot.y": 0.21 + 0.015 * piece, "spot.z": 1.0,
           "spot.nx": 1.0, "spot.ny": 0.0, "left.x": 0.0, "left.y": 0.0, "left.z": 0.0,
           "step.dx": 0.0, "step.dy": 0.0, "pull.force": 6.0}
  asked = []

  def verb(name, args):
    if ("drive_to",) in asked:
      return True
    if name == "step":
      asked.append((name, round(args["ahead"], 6), round(args.get("left", 0.0), 6)))
      return went
    if name in ("close_hand", "drive_to"):
      asked.append((name,))
    return True
  _run(monkeypatch, [*solutions.FAR_LIBRARY, "def go():\n  one(84,%d,0,0)\n" % piece], "go", reads, verb)
  return asked


def test_the_far_shelf_steps_back_off_the_cart_with_the_candle_before_it_turns(monkeypatch):
  """The candle is picked with the left toe up to 4 cm short of the cart's leg,
  and the drive's turn on the spot swept the foot into it (#837): the robot
  steps back with the candle in hand first, and drives as it did where that
  step is refused; not with the frame."""
  back = ("step", -0.15, 0.0)
  for went in (True, False):
    assert _far_pick(monkeypatch, 1, 0.35, went) == [("close_hand",), back, ("drive_to",)]
  assert _far_pick(monkeypatch, 0, 0.35) == [("close_hand",), ("drive_to",)]


def test_the_far_shelf_picks_the_candle_from_two_cm_further_off_its_cart(monkeypatch):
  """From 0.34 m the last step in set the left toe down on the cart's leg
  (#837): the candle's tag is stood 0.36 m ahead, and a step in goes no nearer."""
  assert _far_pick(monkeypatch, 1, 0.36)[0] == ("close_hand",)
  assert _far_pick(monkeypatch, 1, 0.46)[0] == ("step", 0.06, 0.0)
