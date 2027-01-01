"""Ladder A of issue #264 on the humanoid's hands (#559, stage 3): each
offered job flown the way the robot's own attempt runs and graded by the
job's own grader -- so a passing verdict here is the verdict a robot would
be paid for, and a robot that never earns it is a finding about the robot.

  --feature drawer | door | cube | chest | table | pass | kitchen | shelf | far | clear | checkout
                    a hand job: `open_drawer`, `open_door`, `place_cube` or
                    `open_chest` offered on the storeroom's counter, or
                    `set_table` at the restaurant's table (#560) -- or
                    `set_table_pass`, its place laid from the pass, or
                    `set_table_shelf`, laid from the kitchen's shelf (#682's
                    stage C; a kind with no reference written yet is
                    refused), or `stock_shelf`, the shop's shelf stocked from
                    its cart (#736), or `stock_shelf_far`, from the cart in
                    the loading zone (#761; its rack's tags put into this
                    flight's house where the served one has none,
                    `home.store.LOADING`), or `clear_table`, the place
                    cleared after a meal into a tray and a bin (#757; its
                    things put in so too, `home.restaurant.CLEAR_SERVED`),
                    or `check_out`, a checkout at the shop's counter (#764;
                    its scanner, tags, mat and products put into this
                    flight's house where the served one has none,
                    `home.checkout.SERVED`) -- as the
                    cadence offers it -- the area's address and directions,
                    the prop's hidden dynamics drawn afresh (`--draw K`, the
                    board's own sequence where none is given) and the prop
                    set out -- claimed, the hand-written reference's two
                    procedures (`challenge/solutions.py`: the walk there,
                    then the hands' check's own) defined and run as the
                    robot's, `done`, and the grade on the seam; one fresh
                    humanoid a flight on a fresh map, from in front of its
                    station (`--from station`) or inside the storeroom's
                    door (`--from store`), or in front of the restaurant's
                    pass (`--from pass`) or of its kitchen's shelf (`--from
                    shelf`) or of the loading zone's cart (`--from cart`), or
                    at the checkout counter (`--from checkout`);
                    `--n` draws from K, a process
                    each (`--jobs`), a row each (`--into DIR`); `--view`
                    watches one, `--strip` its filmstrip, `solve.png`.
                    Each flight draws noise of its own, keyed by its job,
                    its draw and where it starts (`noise_of`, #560), or
                    `--noise KEY`'s: a draw flown again (a row's `noise`),
                    `robot` the robot's own, as every flight drew before;
                    `--walker NPZ` another walking policy (#682's stage B's
                    `models/humanoid_walk_carry.npz`), walk2 unset;
                    `--held-out N` N draws nobody has flown, sealed by the
                    frozen build's commit as the attempt kit seals a held-out
                    chest (`attempts.seed_of`, `held_out`; a dirty tree is
                    refused), each its own noise
  --sensors lidar | cameras, --head lidar | cameras, --d435 PRESET
                    which senses feed the robot and the head it wears
                    (#837): the LIDAR's by default; a camera head flies on
                    its cameras. A row names the commit, both, and -- for
                    a reading of where a flight ended -- each verb's start
                    with the belief's error there by the truth (`verbs`,
                    scoring only) and each touch of a part not a hand
                    (`touches`)
  --record PATH     one flight recorded as the site replays it
                    (rooftop-media-2026 #525: the table laid, for a video):
                    the house's stream, named `home_humanoid` and its one
                    robot, from the first step to the grade -- the frames,
                    the job's offer, claim and verdict, and the robot's
                    narration -- and the house's scene and its textures
                    beside it, as `scripts/attempts.py --record` writes the
                    counter's. A reference's flight is scripted: no mind is
                    on the stream (its `accepts` is empty)

Usage:
  MUJOCO_GL=egl uv run python scripts/solve.py --feature drawer --n 8 --jobs 4 --into DIR
  uv run python scripts/solve.py --feature door --from store --view
  MUJOCO_GL=egl uv run python scripts/solve.py --feature chest --from store --strip
  MUJOCO_GL=egl uv run python scripts/solve.py --feature table --draw 0 \\
    --record DIR/telemetry.home_humanoid.jsonl.gz
"""

import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

from pluggybot.economy.ledger import Ledger
from pluggybot.economy.tasks import TaskBoard
from pluggybot.evaluation.attempts import (
  arrivals_eased,
  drawn_stopped,
  face_carried,
  presses_stopped,
  rises_stopped,
  solved_again,
  toes_stopped,
  trunk_waited,
)
from pluggybot.lifecycle import HUMANOID_HOME, HubLifecycle, board_book, world_config
from pluggybot.mind import overseer as ov
from pluggybot.humanoid.model import HEADS
from pluggybot.navigator import SENSORS
from pluggybot.perception.depth import PRESETS
from pluggybot.robot import world_spec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack_routes import FLOOR_HINTS  # noqa: E402

#: `--walker NPZ`: the walking policy flown (the served one, walk2, unset) --
#: through the environment, so a pool's spawned flights fly it too.
WALKER = os.environ.get("SOLVE_WALKER")
if WALKER:
  from pluggybot.humanoid import mission as _mission
  _mission.WALK_NPZ = Path(WALKER)


class _Mind:
  """What the lifecycle reads off an overseer on a job's path: a library
  (the mark of a mind, where a procedure's job is offered) and nothing that
  decides. Its presence is also what takes the rails off
  (`HubLifecycle.autonomous`)."""
  event_map = None
  pending = None
  interrupt_pending = None
  can_escalate = False
  spend = None
  library = object()
  decisions: list = []
  menu = ov.Menu.for_world(HUMANOID_HOME)


#: The hand jobs by the feature that flies each: the kind and its target --
#: a counter's prop, or the restaurant's table (#560).
HAND_JOBS = {"drawer": ("open_drawer", "drawer"), "door": ("open_door", "door"),
             "cube": ("place_cube", "cube"), "chest": ("open_chest", "chest"),
             "table": ("set_table", "dining_table_0"),
             "pass": ("set_table_pass", "dining_table_0"),
             "kitchen": ("set_table_shelf", "dining_table_0"),
             "shelf": ("stock_shelf", "shop_shelf"), "far": ("stock_shelf_far", "shop_shelf"),
             "clear": ("clear_table", "dining_table_0"),
             "checkout": ("check_out", "shop_checkout")}


def refused(feature: str) -> str | None:
  """Why `feature` cannot fly, or None: its kind has no hand-written reference
  yet (`challenge/solutions.py`'s `PROCEDURES`), so its job would be offered,
  set out and claimed, and its run would find nothing to run."""
  from pluggybot.challenge import solutions
  kind = HAND_JOBS[feature][0]
  if kind not in solutions.PROCEDURES:
    return (f"--feature {feature}: no reference is written for {kind} yet "
            "(challenge/solutions.py)")
  return None


def work_view(target: str) -> tuple[tuple[float, float], list[float], float, float]:
  """Where a job's work is, (x, y), and a camera on it -- (lookat, distance,
  azimuth deg): a counter's prop's handle from the robot's left, the side its
  working hand and the prop are on; the restaurant's place from across its
  table, where the robot does not stand between the camera and the place
  (`scripts/hands_check.py`'s strip)."""
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import storeroom
  if target == "shop_shelf":
    # ...the shop's shelf (#736): the cart's middle from the aisle, behind
    # the robot's left
    from pluggybot.home import store
    cx, cy, _ = store.cart_place()
    return (cx, cy), [cx - 0.3, cy + 0.2, 0.8], 1.3, 25.0
  if target == "shop_checkout":
    # ...the shop's checkout (#764): the scanner from the store, over the
    # robot's right shoulder
    from pluggybot.home import checkout
    sx, sy = checkout.to_world(*checkout.SCANNER_AT)
    return (sx, sy), [sx + 0.2, sy, checkout.TOP + 0.1], 1.9, -150.0
  if target in storeroom.PROPS:
    hx, hy = storeroom.handle(target)
    return (hx, hy), [hx - 0.25, hy - 0.15, storeroom.COUNTER_H + 0.1], 2.0, -70.0
  cx, cy, facing = ct.table_set_out(0).card
  sx, sy = ct.place_to_world(-ct.TABLE_GAP, 0.0)
  return ((cx, cy), [0.6 * cx + 0.4 * sx, 0.6 * cy + 0.4 * sy, ct.TABLE_H + 0.15], 1.8,
          math.degrees(facing) + 20.0)


def pass_view() -> tuple[tuple[float, float], list[float], float, float]:
  """The pass's work, as `work_view` gives a job's: the middle of the expo
  counter's dining edge, and a camera from across the counter onto the
  robot's hands at it (`--feature pass`'s pick-ups)."""
  from pluggybot.evaluation import counter as ct
  px, py = ct.pass_to_world(0.0, 0.0)
  return (px, py), [px - 0.2, py, ct.PASS_H + 0.1], 2.2, 140.0


def shelf_view() -> tuple[tuple[float, float], list[float], float, float]:
  """The kitchen shelf's work, as `pass_view` gives the pass's: the middle of
  its board's front edge, and a camera from the kitchen's south-west onto the
  robot's hands at it (`--feature kitchen`'s pick-ups)."""
  from pluggybot.evaluation import counter as ct
  sx, sy = ct.shelf_to_world(0.0, 0.0)
  return (sx, sy), [sx - 0.2, sy, ct.SHELF_H + 0.1], 2.2, 40.0
#: Where a flight starts, (x, y, heading): in front of its station, the place
#: a job is taken from, or inside the storeroom's door facing its counter --
#: or, `tour`, each flight of `--n` at the next of eight places across the
#: house, so a batch varies how the robot arrives as well as its draw: the
#: station, the storeroom, the lobby and the lab across the street, the
#: living room, the hall, the kitchen and the garden (`home.SPAWNS`).
STORE_START = (22.8, -3.0, 0.0)
TOUR = ("station", "store", "lobby", "lab", "start", "hall", "kitchen", "garden")


def pass_start() -> tuple[float, float, float]:
  """In front of the restaurant's pass, facing it (`--from pass`): where an
  offline flight of the place laid from it starts (`counter.pass_set_out`)."""
  from pluggybot.evaluation import counter as ct
  return ct.pass_set_out(0).start


def loading_view() -> tuple[tuple[float, float], list[float], float, float]:
  """The loading zone's work, as `pass_view` gives the pass's: the cart's
  middle there, and a camera from its north-east onto the robot's hands at it
  (`--feature far`'s pick-ups, #761)."""
  from pluggybot.home import store
  cx, cy, _ = store.loading_cart_place()
  return (cx, cy), [cx + 0.1, cy + 0.3, 0.8], 2.2, -120.0


def cart_start() -> tuple[float, float, float]:
  """In front of the loading zone's cart, facing the rack (`--from cart`):
  where an offline flight of the shelf stocked from it starts
  (`counter.loading_set_out`, #761)."""
  from pluggybot.evaluation import counter as ct
  return ct.loading_set_out(0).start


def shelf_start() -> tuple[float, float, float]:
  """In front of the restaurant kitchen's shelf, facing it (`--from shelf`):
  where an offline flight of the place laid from it starts
  (`counter.shelf_set_out`)."""
  from pluggybot.evaluation import counter as ct
  return ct.shelf_set_out(0).start


def checkout_start() -> tuple[float, float, float]:
  """At the shop's checkout counter, facing it, the candle in front of the
  left shoulder (`--from checkout`): where an offline flight of a checkout
  starts (`counter.checkout_set_out`, #764)."""
  from pluggybot.evaluation import counter as ct
  return ct.checkout_set_out(0).start


def noise_of(kind: str, start: str, draw: int | None) -> str:
  """The noise a flight draws (`humanoid.senses.Noise`): its job's, its
  draw's and its start's -- every flight its own, as it draws its own
  prop (#560)."""
  return f"{kind}:{0 if draw is None else int(draw)}:{start}"


def hand_life(state_dir: str, start: str, viewer=None, noise: str | None = None,
              stock: bool = False, loading: bool = False, clearing: bool = False,
              checkout: bool = False, sensors: str = "lidar", head: str = "lidar",
              d435: str = "part"):
  """One humanoid in its house, as a served robot is built -- the hosting
  pack, near-field on, the world's activities on its seam, a board and a
  ledger, a mind with a library -- at `start`, a fresh map begun, drawing
  `noise`'s noise (None: the robot's own). `stock`: the shop's stock put
  into the house as its job brings it, where the served house has none
  (`home.store.SERVED`), put away until the offer sets it out. `loading`:
  the loading zone's tags put in too, its job's (#761), where the served
  house has none (`home.store.LOADING`): this process's house has them.
  `clearing`: a table cleared's things so (#757,
  `home.restaurant.CLEAR_SERVED`). `checkout`: the shop's checkout put in
  (#764) where the served house has none (`home.checkout.SERVED`): this
  process's house has it, and its world its register's reading. The
  robot wears `head` and is fed by `sensors` (#837, `--head`, `--sensors`), its depth camera at
  the preset `d435` (`--d435`, `perception.depth.PRESETS`)."""
  from pluggybot.body import body_for
  from pluggybot.home import restaurant, store
  if loading:
    store.LOADING = True
  if checkout:
    from pluggybot.home import checkout as checkout_area
    checkout_area.SERVED = True
  cfg = world_config(HUMANOID_HOME)
  spec = world_spec(cfg["model"], head=head)
  if stock and not store.SERVED:
    from pluggybot.evaluation import counter as ct
    store.attach(spec, ct.stock_set_out(0))
  if clearing and not restaurant.CLEAR_SERVED:
    restaurant.attach_clearing(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  if viewer == "open":
    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(model, data)
  body = body_for(model, data, viewer=viewer, realtime=viewer is not None,
                  grid_bounds=cfg["grid_bounds"], noise=noise, sensors=sensors,
                  **({} if d435 == "part" else {"d435": PRESETS[d435]}))
  life = HubLifecycle(model, data, body=body,
                      world=HUMANOID_HOME, grid_bounds=cfg["grid_bounds"],
                      battery_wh=cfg["hosting_battery_wh"],
                      low_battery_wh=cfg["low_battery_wh"],
                      ledger=Ledger(path=str(Path(state_dir) / "ledger.json")),
                      tasks=TaskBoard(path=str(Path(state_dir) / "tasks.json")),
                      boards=board_book(HUMANOID_HOME), overseer=_Mind(),
                      near_field=True)
  acts = cfg["activities"](model, data)
  life.body.step_hooks.append(acts.step_hook(model, data))
  life.activities = acts
  from pluggybot.home import world as home
  at = (life.body.charge_standoff() if start == "station" else STORE_START if start == "store"
        else pass_start() if start == "pass" else shelf_start() if start == "shelf"
        else cart_start() if start == "cart" else checkout_start() if start == "checkout"
        else tuple(home.SPAWNS[start]))
  life.body.start_at(*at)
  life.body.start_discovery()
  return life, viewer


def record_flight(life, path: str):
  """`life`'s flight recorded at `path` as the site replays it (`--record`):
  the stream the served house's recorder writes (`scripts/serve.py
  --record`), named the house the site draws (`home_humanoid`), and every
  event this life raises -- a stroke, an award, the job's offer, claim and
  verdict, a death -- with the narration as the publisher sends it. The
  house's scene and its textures are written beside it: the world this
  flight flew in, which is the committed fixture's while the house is
  unchanged. Close the recorder once the flight is over."""
  import json
  from pluggybot.telemetry import scene as ts
  from pluggybot.telemetry.protocol import ROBOT_ROOT
  from pluggybot.telemetry.recorder import TelemetryRecorder
  cfg = world_config(HUMANOID_HOME)
  where = Path(path).parent
  # ...made first: the writer opens the file on its own thread, and a
  # missing folder there loses the whole recording without a word
  where.mkdir(parents=True, exist_ok=True)
  meta = Path(cfg["meta"])
  scene = ts.scene_dict(life.model, cfg["model_name"],
                        meta=json.loads(meta.read_text()) if meta.exists() else None)
  (where / f"scene.{cfg['model_name']}.json").write_text(json.dumps(scene, indent=1) + "\n")
  ts.export_textures(life.model, where / "textures")
  recorder = TelemetryRecorder(life.model, life.data, path, model_name=cfg["model_name"],
                               status_fn=life.telemetry_status, activities=life.activities,
                               boards=life.boards, ledger=life.ledger, tasks=life.tasks,
                               grid=life.body.grid, heightmap=life.near_field)
  life.body.step_hooks.append(recorder.step_hook)
  for source in (life.boards, life.ledger, life.tasks, life):
    if source is not None:
      source.on_event.append(recorder.emit)
  life.say_hooks.append(lambda t, line: recorder.emit(
    {"type": "event", "t": round(t, 3), "robot": ROBOT_ROOT, "line": line}))
  return recorder


def hand_job(feature: str, start: str, draw: int | None, view: bool = False,
             strip: str | None = None, noise: str | None = None,
             record: str | None = None, sensors: str = "lidar", head: str = "lidar",
             d435: str = "part") -> dict:
  """One hand job flown (the module docstring): its row -- the grade, the
  sim and wall seconds, the find, the falls, the belief against the truth,
  the noise it drew and the procedures' verbs, and (`_Record`) each verb's
  start and each touch, the commit, its senses and its head. `record`: the
  flight's stream kept there too (`record_flight`)."""
  from pluggybot.challenge import solutions
  kind, prop = HAND_JOBS[feature]
  noise = noise_of(kind, start, draw) if noise is None else noise
  flown = _commit()
  wall = time.time()
  with tempfile.TemporaryDirectory() as state_dir:
    life, viewer = hand_life(state_dir, start, "open" if view else None, noise,
                             stock=feature in ("shelf", "far"), loading=feature == "far",
                             clearing=feature == "clear", checkout=feature == "checkout",
                             sensors=sensors, head=head, d435=d435)
    recorder = record_flight(life, record) if record else None
    data, body = life.data, life.body
    if draw is not None:
      life.tasks.seq = int(draw)
    falls = []
    seen = [body.falls]

    def watch_falls():
      if body.falls != seen[0]:
        seen[0] = body.falls
        falls.append(round(float(data.time), 1))
    body.step_hooks.append(watch_falls)
    said = _Record(life)
    body.step_hooks.append(said)
    if viewer is not None:
      # ...on where the work begins: the pass's or the shelf's pick-ups, else the prop
      first = {"pass": pass_view, "kitchen": shelf_view, "far": loading_view}.get(feature)
      _, lookat, distance, azimuth = first() if first else work_view(prop)
      viewer.cam.lookat[:] = lookat
      viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = distance + 0.2, azimuth, -22.0
    shots = None if not strip else (
      _HandStrip(life, prop, also=(pass_view(),), tiles=20, work_every=15.0) if feature == "pass"
      else _HandStrip(life, prop, also=(shelf_view(),), tiles=24, work_every=15.0)
      if feature == "kitchen"
      else _HandStrip(life, prop, also=(loading_view(),), tiles=24, work_every=15.0)
      if feature == "far" else _HandStrip(life, prop))

    def fly():
      yield from body.look_around_routine()
      return (yield from solutions.job_routine(life, kind, HUMANOID_HOME))
    run = None
    try:
      run = body.run(fly())
    finally:
      if shots is not None:
        shots.done(run["grade"] if run is not None else None, strip)
      if recorder is not None:
        recorder.close()
        print(f"wrote {record}, and the house's scene and its textures beside it")
      body.close()
      if viewer is not None and not view:
        viewer.close()
    x, y, _ = body.pose
    tx, ty, _ = body.true_pose()
    off_m, off_deg = said.error()
    find = body.mission.last_find or {}
    row = {"feature": feature, "kind": kind, "from": start, "draw": run["secret"].get("draw"),
           "noise": noise, "grade": run["grade"], "simS": round(float(data.time), 1),
           "wallS": round(time.time() - wall), "falls": falls,
           "find": {k: find.get(k) for k in ("found", "why", "seconds", "viewpoints",
                                             "arounds")},
           **({"handEased": body.hand_eased} if body.hand_eased else {}),
           "beliefM": round(math.hypot(x - tx, y - ty), 3), "beliefDeg": off_deg,
           "steps": run["steps"], "where": run["where"], "verbs": said.verbs,
           "touches": said.touches, "touchesMore": said.more, "commit": flown,
           "trunkWaited": trunk_waited(body.trunk_waits), **toes_stopped(body.toe_stops),
           **face_carried(body.face_turns),
           **rises_stopped(body.rise_stops), **drawn_stopped(body.drawn_stops),
           **solved_again(body.solves_again),
           **presses_stopped(body.press_stops), **arrivals_eased(body.eased_arrivals),
           "sensors": sensors, "head": head, "halfTurns": body.half_turns, "fullOuts": body.full_outs,
           "placesCarried": body.places_carried,
           **({"movesCarried": body.moves_carried} if body.moves_carried else {}),
           **({"faceHeld": body.face_held} if body.face_held else {}),
           **({"swayM": round(body.sway_m, 2)} if body.sway_m else {}),
           **({"liftsKept": body.lifts_kept} if body.lifts_kept else {}),
           **({"liftsNear": body.lifts_near} if body.lifts_near else {}),
           **({"homesTurned": body.homes_turned} if body.homes_turned else {}), **body.second_ways,
           **({} if d435 == "part" else {"d435": PRESETS[d435].numbers()}),
           **({} if body.floor_share is None else {"floorShare": body.floor_share}),
           **({"lowKept": body.low_kept} if body.low_kept else {}),
           **({"headKept": body.head_kept} if body.head_kept else {}),
           **({"leanWalks": body.lean_walks} if body.lean_walks else {}),
           "hungS": round(body.hung_s, 3),
           **({"middleCm": round(100 * body.middle_m, 1)} if body.middle_m else {}),
           **({"wallsPaid": list(body.walls_paid)} if body.walls_paid else {}),
           **({"searchesOpened": body.searches_opened} if body.searches_opened else {})}
    if WALKER:
      row["walker"] = os.path.basename(WALKER)
  if view and viewer is not None:
    print(f"{feature}: {'PASSED' if row['grade']['ok'] else 'FAILED'} -- "
          f"{row['grade']['reason']}. Close the window to quit.")
    while viewer.is_running():
      viewer.sync()
      time.sleep(0.05)
  return row


#: A robot part whose meeting what it reaches for is the job, never a touch
#: (`_Record`): a hand, its jaws.
HAND_PARTS = ("_hand", "_jaw_a", "_jaw_b")
#: At most this many touch onsets a row keeps; past it, only counted
#: (`touchesMore`): a chattering contact writes many.
TOUCHES_KEPT = 200
#: A geom named as floor (`FLOOR_HINTS`) is floor only while its top lies
#: under this, m: a prop's carcass is named `*_floor` too (the plate's base,
#: the drawer's, the chest's, the tray's), and met at a table it is a touch.
FLOOR_TOP_M = 0.10


class _Record:
  """What a row needs to say where a flight ended and why (#837), on the
  step's seam: at each verb's first step (`life.step_now` made anew; a verb
  over before a step, a refusal or a find that saw at once, is only in the
  row's `steps`) the sim time, its procedure, its step, the verb, and the
  belief's error there by the truth (m, deg: scoring only; nothing the robot
  reads), `verbs`; and
  each ONSET of a part of the robot not its hands meeting anything not
  floor (`contacts.contact_pairs`; floor a plane, or named as
  `stack_routes`' floor is and its top under `FLOOR_TOP_M` as it is met),
  `touches` (the time, the part, what it met)."""

  def __init__(self, life):
    from pluggybot.perception.lidar import robot_geoms
    m = life.model
    self.life, self.body, self.data = life, life.body, life.data
    self.part = {g: m.body(int(m.geom_bodyid[g])).name for g in robot_geoms(m, life.root)}
    self.mine = np.zeros(m.ngeom, bool)
    self.not_hand = np.zeros(m.ngeom, bool)
    for g, name in self.part.items():
      self.mine[g] = True
      self.not_hand[g] = not name.endswith(HAND_PARTS)
    self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
                  for g in range(m.ngeom)]
    self.plane = np.array([m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in range(m.ngeom)])
    self.floor_named = np.array([any(h in self.names[g].lower() for h in FLOOR_HINTS)
                                 for g in range(m.ngeom)])
    self.aabb = m.geom_aabb
    self.verbs: list = []
    self.touches: list = []
    self.more = 0
    # ...every step's dict seen, held so its id is never another's: a verb
    # inside a def gives the def's step back when it ends, and that is no start
    self.seen: dict = {}
    self.touching: set = set()

  def floor(self, gs: np.ndarray) -> np.ndarray:
    """Which of the geoms `gs` are floor where they stand now: a plane, or
    floor-named with its top (its box's, `geom_aabb`, turned as it lies)
    under `FLOOR_TOP_M`."""
    d = self.data
    z = d.geom_xmat[gs].reshape(-1, 3, 3)[:, 2, :]
    top = (d.geom_xpos[gs, 2] + np.einsum("ij,ij->i", z, self.aabb[gs, :3])
           + np.einsum("ij,ij->i", np.abs(z), self.aabb[gs, 3:]))
    return self.plane[gs] | (self.floor_named[gs] & (top < FLOOR_TOP_M))

  def error(self) -> tuple[float, float]:
    x, y, th = self.body.pose
    tx, ty, tth = self.body.true_pose()
    return (round(math.hypot(x - tx, y - ty), 3),
            round(math.degrees(math.atan2(math.sin(th - tth), math.cos(th - tth))), 2))

  def __call__(self) -> None:
    from pluggybot.contacts import contact_pairs
    t = round(float(self.data.time), 1)
    now = getattr(self.life, "step_now", None)
    if now is not None and self.seen.get(id(now)) is not now:
      self.seen[id(now)] = now
      self.verbs.append([t, now.get("procedure"), now.get("n"), now.get("verb"), *self.error()])
    pairs = contact_pairs(self.data)
    met = set()
    if len(pairs):
      a, b = pairs[:, 0], pairs[:, 1]
      ma = self.mine[a]
      one = ma ^ self.mine[b]
      ours, other = np.where(ma, a, b)[one], np.where(ma, b, a)[one]
      keep = self.not_hand[ours] & ~self.floor(other)
      met = set(zip(ours[keep].tolist(), other[keep].tolist()))
    for g, o in sorted(met - self.touching):
      if len(self.touches) < TOUCHES_KEPT:
        self.touches.append([t, self.part[g], self.names[o]])
      else:
        self.more += 1
    self.touching = met


class _HandStrip:
  """A hand job's filmstrip: a tile from behind the robot as it sets off
  and once a minute on its way, then -- once it stands within `NEAR_M` of
  the prop, about where its walk there ends -- a tile every 4 s from beside
  the counter, the grade's last. (At 1.8 m a search's viewpoint near the
  counter drew it with the robot out of the frame.) A job whose work is in
  two places -- the place laid from the pass or from the kitchen's shelf: its
  pick-ups there, its put-downs at the place -- names the other (`also`), a
  camera on each, and takes more tiles further apart."""

  WALK_EVERY_S, NEAR_M = 60.0, 1.2

  def __init__(self, life, prop: str, also: tuple = (), tiles: int = 12,
               work_every: float = 4.0) -> None:
    self.life, self.model, self.data = life, life.model, life.data
    self.r = mujoco.Renderer(self.model, 300, 400)
    self.tiles: list = []
    self.prop = prop
    #: each place the work is, a camera on it: the prop's first
    self.works = (work_view(prop), *also)
    self.most, self.work_every = tiles, work_every
    self.due = 0.0
    self.near = None
    life.body.step_hooks.append(self.hook)

  def _shoot(self, label: str, near: int | None) -> None:
    from PIL import Image, ImageDraw
    m, d = self.model, self.data
    cam = mujoco.MjvCamera()
    if near is not None:
      # on the work it stands at (`work_view`, `pass_view`)
      _, lookat, distance, azimuth = self.works[near]
      cam.lookat[:] = lookat
      cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -22.0
    else:
      # from behind, or turned round it where a wall stands in between (a
      # walk just through a doorway was drawn as the wall behind it, from
      # above the 2.4 m walls too)
      x, y, yaw = self.life.body.true_pose()
      cam.lookat[:] = [x, y, 0.8]
      cam.distance, cam.elevation = 3.5, -20.0
      for turn in (0.0, 60.0, -60.0, 120.0, -120.0, 180.0):
        cam.azimuth = math.degrees(yaw) + turn
        if not self._walled(cam):
          break
    light = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.4, 0.55
    self.r.update_scene(d, cam)
    img = Image.fromarray(self.r.render())
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = light
    ImageDraw.Draw(img).text((8, 8), label, fill=(255, 255, 255))
    self.tiles.append(img)

  def _walled(self, cam) -> bool:
    """Whether something fixed to the world stands between the camera and
    what it looks at."""
    import numpy as np
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    ahead = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    hit = np.zeros(1, dtype=np.int32)
    far = mujoco.mj_ray(self.model, self.data, np.array(cam.lookat) - cam.distance * ahead,
                        ahead, None, 1, -1, hit)
    return (hit[0] >= 0 and far < cam.distance - 0.5
            and self.model.body_weldid[self.model.geom_bodyid[hit[0]]] == 0)

  def hook(self) -> None:
    t = float(self.data.time)
    if len(self.tiles) >= self.most - 1:
      return
    x, y, _ = self.life.body.true_pose()
    near = next((i for i, ((hx, hy), *_) in enumerate(self.works)
                 if math.hypot(x - hx, y - hy) < self.NEAR_M), None)
    # ...a tile as it comes to the work, whenever the walk's next was due
    if t < self.due and near == self.near:
      return
    self.near = near
    self.due = t + (self.work_every if near is not None else self.WALK_EVERY_S)
    self._shoot(f"{t:.0f} s" + ("" if near is not None else ": on its way"), near)

  def done(self, grade, out: str) -> None:
    from PIL import Image
    if grade is not None:
      self._shoot(f"{self.data.time:.0f} s: {'PASSED' if grade['ok'] else 'failed'}", 0)
    self.r.close()
    img = Image.new("RGB", (400 * min(4, len(self.tiles)), 300 * math.ceil(len(self.tiles) / 4)),
                    (255, 255, 255))
    for i, tile in enumerate(self.tiles):
      img.paste(tile, (400 * (i % 4), 300 * (i // 4)))
    img.save(out)
    print(f"wrote {out}")


def _drafts(args) -> list[int]:
  """The draws `--n` flies from `--draw`, or `--held-out`'s, sealed by the
  frozen build (the attempt kit's `build`, `seed_of` and `held_out`)."""
  if args.held_out is None:
    first = 0 if args.draw is None else args.draw
    return [first + i for i in range(args.n)]
  import sys
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  from attempts import build
  from pluggybot.evaluation import attempts as at
  info = build()
  if info["dirty"] and args.seed is None:
    raise SystemExit("a held-out draw is a frozen build's: commit the tree first (or name --seed)")
  seed = args.seed if args.seed is not None else at.seed_of(info["commit"])
  ks = at.held_out(seed, args.held_out)
  print(f"held out: {args.held_out} draws by seed {seed} (commit {info['commit']}): {ks}",
        flush=True)
  return ks


def _hand_job_row(spec) -> dict:
  feature, start, draw, noise, sensors, head, d435 = (*spec, "part")[:7]
  try:
    return hand_job(feature, start, draw, noise=noise, sensors=sensors, head=head, d435=d435)
  except Exception as e:  # noqa: BLE001 -- a row says what raised
    return {"feature": feature, "from": start, "draw": draw, "error": repr(e),
            "sensors": sensors, "head": head, "commit": _commit(),
            **({} if d435 == "part" else {"d435": PRESETS[d435].numbers()})}


def _specs(args) -> list[tuple]:
  """The flights a batch flies, one a draw: the feature, its start (the
  tour's next place, `--from tour`), the draw, the noise, the senses and
  the head (`--sensors`, `--head`), and its depth camera's preset (`--d435`)."""
  return [(args.feature, TOUR[i % len(TOUR)] if args.start == "tour" else args.start, k,
           args.noise, args.sensors, args.head, args.d435) for i, k in enumerate(_drafts(args))]


def stack_of(sensors: str | None, head: str) -> str | None:
  """The senses that feed a robot wearing `head` (#837): `sensors` as named,
  else the head's own -- the LIDAR's on its head, the cameras' on one with
  none; None where they cannot be (the LIDAR named on a head with none)."""
  if sensors is None:
    return "lidar" if head == "lidar" else "cameras"
  return None if sensors == "lidar" and head != "lidar" else sensors


def _commit() -> str:
  """What flies (`scripts/attempts.py`'s `build`: a pod's `COMMIT`, else
  git's HEAD), `+dirty` where the tree differs from it -- read as a flight
  begins, its process's own import of the tree; "unknown" where it cannot
  be read, never a flight thrown away for it."""
  try:
    from attempts import build
    info = build()
    return info["commit"] + ("+dirty" if info["dirty"] else "")
  except Exception:  # noqa: BLE001 -- the row says it was not read
    return "unknown"


def hands_main(args) -> None:
  """`--feature drawer|door|cube|chest|table|pass|shelf`: one flight, or `--n` draws from
  `--draw` (0 where none is given), a process each, a row each."""
  import json
  import multiprocessing as mp
  if args.view or args.strip or args.record:
    row = hand_job(args.feature, args.start, args.draw, view=args.view,
                   strip=args.out_strip if args.strip else None, noise=args.noise,
                   record=args.record, sensors=args.sensors, head=args.head, d435=args.d435)
    print(json.dumps({k: v for k, v in row.items() if k != "steps"}))
    return
  specs = _specs(args)
  rows = []
  with mp.get_context("spawn").Pool(max(1, args.jobs), maxtasksperchild=1) as pool:
    for row in pool.imap(_hand_job_row, specs):
      rows.append(row)
      g = row.get("grade") or {}
      print(f"  draw {row['draw']}: " + (f"ERROR {row['error']}" if "error" in row else
            f"{'PASSED' if g.get('ok') else 'FAILED'} {row['simS']:5.0f} s, falls {row['falls']}, "
            f"belief {row['beliefM']:.2f} m off -- {g.get('reason')}"), flush=True)
      if args.into:
        Path(args.into).mkdir(parents=True, exist_ok=True)
        with open(Path(args.into) / "rows.jsonl", "a") as f:
          f.write(json.dumps(row) + "\n")
  passed = sum(1 for r in rows if (r.get("grade") or {}).get("ok"))
  print(f"\n{args.feature.upper()} from the {args.start} ({args.sensors} on the {args.head} head): "
        f"{passed}/{len(rows)} passed")


def main() -> None:
  from pluggybot.batch import watched
  watched()
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--feature", choices=tuple(HAND_JOBS), default="drawer",
                      help="the hand job: the drawer, the door, the cube, the chest or the "
                           "table, or the table laid from the pass or from the kitchen's shelf, "
                           "or the shop's shelf stocked, from its cart or from the loading zone's, "
                           "or the table cleared, or a checkout at the shop's counter")
  parser.add_argument("--view", action="store_true", help="watch one flight in the viewer")
  parser.add_argument("--n", type=int, default=1,
                      help="how many draws, from --draw, a process each")
  parser.add_argument("--from", dest="start",
                      choices=("station", "store", "pass", "shelf", "cart", "checkout", "tour"),
                      default="station",
                      help="each flight from in front of the station, inside the "
                           "storeroom's door, in front of the restaurant's pass or of its "
                           "kitchen's shelf or of the loading zone's cart, at the shop's "
                           "checkout counter, or each of `--n` "
                           "from the next of eight places across the house (`tour`)")
  parser.add_argument("--draw", type=int, default=None,
                      help="the draw of its prop's hidden dynamics (default: the "
                           "board's own sequence, 0; with --n, the first)")
  parser.add_argument("--noise", default=None, metavar="KEY",
                      help="every flight draws KEY's noise, not its own (a row's `noise`; "
                           "`robot` the robot's own)")
  parser.add_argument("--sensors", choices=SENSORS, default=None,
                      help="which senses feed the robot (#837): the head's own unless named")
  parser.add_argument("--head", choices=HEADS, default="lidar",
                      help="the head the robot wears (#837): the LIDAR's unless named")
  parser.add_argument("--d435", choices=tuple(PRESETS), default="part",
                      help="the depth camera's error (`perception.depth.PRESETS`): part, as built; "
                           "datasheet, the sheet's bounds")
  parser.add_argument("--jobs", type=int, default=1, help="flights at once, a process each")
  parser.add_argument("--into", default=None, help="the rows, DIR/rows.jsonl")
  parser.add_argument("--strip", action="store_true", help="one flight's filmstrip")
  parser.add_argument("--held-out", dest="held_out", type=int, default=None, metavar="N",
                      help="N draws nobody has flown, sealed by the frozen build's commit")
  parser.add_argument("--seed", type=int, default=None,
                      help="--held-out's seed, not the build's")
  parser.add_argument("--walker", default=None, metavar="NPZ",
                      help="another walking policy's .npz (#682's stage B), walk2 unset")
  parser.add_argument("--strip-out", dest="out_strip", default="solve.png",
                      help="--strip's file")
  parser.add_argument("--record", default=None, metavar="PATH",
                      help="one flight's stream, as the site replays it (.jsonl.gz), the "
                           "house's scene and its textures beside it")
  args = parser.parse_args()
  args.sensors = stack_of(args.sensors, args.head)
  if args.sensors is None:
    parser.error(f"a {args.head} head flies on its cameras: --sensors cameras, or none")
  if args.held_out is not None:
    # ...as the attempt kit refuses them: a held-out draw is sealed with its
    # noise, and its draws are the build's, never `--draw`'s or `--n`'s
    if args.noise is not None:
      parser.error("a held-out draw's noise is sealed with it: --noise flies a draw again "
                   "at a named --draw")
    if args.view or args.strip or args.record:
      parser.error("--held-out flies a batch: --view, --strip and --record fly one named --draw")
    if args.draw is not None or args.n != 1:
      parser.error("--held-out N names its own draws: no --draw, no --n")
  if args.walker:
    # ...through the environment, so a pool's spawned flights fly it too
    os.environ["SOLVE_WALKER"] = str(Path(args.walker).expanduser().resolve())
    global WALKER
    WALKER = os.environ["SOLVE_WALKER"]
    from pluggybot.humanoid import mission
    mission.WALK_NPZ = Path(WALKER)
  if args.record and args.head != "lidar":
    parser.error("--record writes the LIDAR head's house (home_humanoid): a camera head's "
                 "recording is serve.py's, under its own world's name")
  if args.start == "tour" and (args.view or args.strip or args.record):
    parser.error("--view, --strip and --record fly one: name its start (station, store, pass, "
                 "shelf, cart or checkout), not tour")
  why = refused(args.feature)
  if why:
    parser.error(why)
  hands_main(args)


if __name__ == "__main__":
  main()
