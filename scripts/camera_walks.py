"""#837, lane C: the walks a camera pair's pictures are drawn along, recorded.

`humanoid_drift_spike.py --dense` logs the pelvis's true pose in the plane
and the legs' and the IMU's reckoning alone, every tick of the reckoning
(100 Hz). A camera on the head needs more: the head's whole true pose (the
walk's sway, pitch, roll and height, and the waist's turn) to draw its
pictures at, and what the IMU read beside each. This flies the same robot
and logs both beside `--dense`'s columns (`HEAD_COLUMNS`). The LIDAR still
places the robot and steers it: the walks are the served robot's own; the
true pose draws the pictures and judges, and nothing else reads it.

  --walk luca|rowan    #816's two flights (`fly`: Luca from the start, Rowan
                       from the hall; a look round, 240 s of the loop's
                       explore, two walks to the storeroom and back with
                       60 s standing there, then the charge)
  --routes A,B,...     #817's probe routes (`ROUTES`), one after another:
                       put at each start, a look round, the walk to its end
  --out DIR            DIR/NAME_dense.npz (the drift spike's columns and
                       phases) and DIR/NAME_head.npz (`HEAD_COLUMNS`, the
                       same ticks), DIR/NAME.json (the run)
  --bodies N           and DIR/NAME_bodies.npz: every body's true pose every
                       N-th tick (the robot's arms, the props as they were)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import humanoid_drift_spike as hds  # noqa: E402

#: Every tick's head and IMU: the head's body's (`waist_yaw_link`, where every
#: sensor in the head rides) true position and orientation (w, x, y, z), the
#: waist's true angle, the IMU's filter's orientation (`imu.Attitude.q`), and
#: what the gyro (rad/s) and the accelerometer (m/s^2) read last, the part's
#: own readings (`policy.TrunkSense`).
HEAD_COLUMNS = ("t", "hx", "hy", "hz", "hqw", "hqx", "hqy", "hqz", "waist",
                "aqw", "aqx", "aqy", "aqz", "gx", "gy", "gz", "ax", "ay", "az")
#: The head's body: every sensor in the head rides it (`humanoid.model._head`).
HEAD_BODY = "waist_yaw_link"
#: #817's probe routes (its run_wide/<route>/walk.npz, first and last rows:
#: the start x, y and heading, and where the walk ended), each crossing a
#: doorway or two of the served house (its routes.json).
ROUTES = {
  "bedroom_from_living": ((2.0, 1.0, 1.98), (3.0, 2.8)),
  "east_room_from_living": ((2.0, -0.4, -1.37), (4.32, -3.1)),
  "garden_from_living": ((2.0, 1.8, -0.23), (5.91, 3.2)),
  "hall_from_bedroom": ((3.0, 4.0, -2.38), (-3.52, 2.21)),
  "kitchen_from_hall": ((-3.4, -1.6, 1.82), (-7.4, 3.11)),
  "lab_from_lobby": ((20.5, -2.0, 1.32), (24.72, 2.4)),
  "lab_from_store": ((25.0, -2.0, -2.88), (24.75, 2.27)),
  "store_from_garden": ((17.2, 1.0, 0.85), (25.2, -2.69)),
  "study_from_lobby": ((20.5, 2.0, -1.83), (17.3, -0.91)),
  "west_room_from_living": ((-1.3, 0.4, -1.22), (-1.44, -3.95)),
  "workshop_from_living": ((0.8, -0.5, 3.07), (-6.96, -0.84)),
}
#: A route's walk is given this long, s.
ROUTE_TIMEOUT_S = 120.0


class CamTracker(hds.Tracker):
  """The drift spike's tracker, logging the head and the IMU at its every
  tick beside its dense row (read, never written)."""

  last: "CamTracker | None" = None

  #: `--bodies N`: every N-th tick, every body's true pose too (0: none).
  bodies_every = 0

  def __init__(self, body, dense: bool = False) -> None:
    super().__init__(body, dense=dense)
    model = self.m.model
    self.head = model.body(self.m.handle.el(HEAD_BODY)).id
    self.waist_adr = model.jnt_qposadr[model.joint(self.m.handle.el("waist_yaw")).id]
    self.head_rows: list[tuple] = []
    self.body_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    CamTracker.last = self

  def tick(self, odo, before) -> None:
    super().tick(odo, before)
    d, trunk = self.d, self.m.stand.trunk
    accel = trunk.accel if trunk.accel is not None else np.zeros(3)
    self.head_rows.append((float(d.time), *d.xpos[self.head], *d.xquat[self.head],
                           float(d.qpos[self.waist_adr]), *trunk.attitude.q, *trunk.rate, *accel))
    k = len(self.head_rows) - 1
    if self.bodies_every and k % self.bodies_every == 0:
      self.body_rows.append((k, d.xpos.astype(np.float32), d.xquat.astype(np.float32)))

  def rebase(self) -> None:
    """After a warp: the reckoning alone starts again from the truth, as at
    the tracker's making."""
    tx, ty, th = self.m.true_pose()
    self.truth, self.t = (tx, ty, th), float(self.d.time)
    self.att = self.m.odo.att
    self.att_yaw = self.att.yaw()
    self.gyro_ref = th - self.att_yaw - self.turns["hold"]
    self.odo_only, self.legs_only = np.array([tx, ty]), np.array([tx, ty])


def save(out: Path, name: str, tr: CamTracker, run: dict) -> None:
  out.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out / f"{name}_dense.npz", columns=np.array(hds.DENSE_COLUMNS),
                      rows=np.array(tr.dense, dtype=float), phase=np.array(tr.dense_phase))
  np.savez_compressed(out / f"{name}_head.npz", columns=np.array(HEAD_COLUMNS),
                      rows=np.array(tr.head_rows, dtype=float))
  (out / f"{name}.json").write_text(json.dumps(run, default=float))
  if tr.body_rows:
    model = tr.m.model
    np.savez_compressed(out / f"{name}_bodies.npz", names=np.array([model.body(i).name for i in range(model.nbody)]),
                        robot=np.array(robot_bodies(model, tr.head)),
                        ticks=np.array([r[0] for r in tr.body_rows]), xpos=np.stack([r[1] for r in tr.body_rows]),
                        xquat=np.stack([r[2] for r in tr.body_rows]))


def robot_bodies(model, inside: int) -> list[int]:
  """The ids of the robot's bodies: the whole subtree of the world's child that body `inside` is in."""
  parent = model.body_parentid
  root = inside
  while parent[root] != 0:
    root = parent[root]
  def under(i: int) -> bool:
    while i != 0 and i != root:
      i = parent[i]
    return i == root
  return [i for i in range(model.nbody) if under(i)]


def walk(seed: str, out: Path) -> None:
  """#816's flight `seed`, as its fly.sh flew it, with the head logged."""
  start = {"luca": "start", "rowan": "hall"}[seed]
  hds.Tracker = CamTracker
  out.mkdir(parents=True, exist_ok=True)           # `fly` writes the dense log before `save` runs
  run = hds.fly(seed, start, explore_s=240.0, trips=2, rest_s=60.0, dense=str(out / f"{seed}_dense.npz"))
  tr = CamTracker.last
  save(out, seed, tr, {k: v for k, v in run.items() if k not in ("rows", "zones")})
  print(f"{seed}: {len(tr.head_rows)} ticks, {run['simS']} sim s, {run['wallS']} wall s")


def start(body, pose, seed: str) -> dict:
  """Put at `pose` with the IMU's and joints' draws of `seed`: `start_at` builds the drivers afresh with
  the mission's own draws (`fresh_drivers`), so the seed's are drawn again after every warp (C69's review:
  hb1 and hb2 flew on the first robot's, `luca`'s, while their json named their own)."""
  body.start_at(*pose)
  return hds.draws(body, seed)


def routes(names: list[str], seed: str, out: Path, name: str) -> None:
  """#817's probe routes `names`, one after another: put at each start, a
  look round, the walk to its end; phases named by route. A get-up that
  never stood (`Stuck`) ends the flight there, and what was flown is saved."""
  life, body, _ = hds._life()
  wall = time.time()
  run: dict = {"seed": seed, "routes": []}
  try:
    life.blacklist, life.floor_explored = set(), False
    run.update(start(body, ROUTES[names[0]][0], seed))
    tr = CamTracker(body, dense=True)
    body.start_discovery()
    for r in names:
      pose, goal = ROUTES[r]
      run.update(start(body, pose, seed))
      tr.rebase()
      tr.phase = f"look:{r}"
      try:
        body.run(body.look_around_routine())
        tr.phase = r
        t0 = float(life.data.time)
        there = bool(body.run(body.go_to_routine(*goal, timeout=ROUTE_TIMEOUT_S)))
      except hds.Stuck as stuck:
        run["stuck"] = {"route": r, **hds.stuck_row(stuck)}
        print(json.dumps(run["stuck"]))
        break
      tx, ty, _ = body.true_pose()
      run["routes"].append({"route": r, "there": there, "s": round(float(life.data.time) - t0, 1),
                            "endOffM": round(math.hypot(tx - goal[0], ty - goal[1]), 2)})
      print(json.dumps(run["routes"][-1]))
    run.update(simS=round(float(life.data.time), 1), wallS=round(time.time() - wall, 1),
               falls=body.falls)
    save(out, name, tr, run)
    print(f"{name}: {len(tr.head_rows)} ticks, {run['simS']} sim s, {run['wallS']} wall s")
  finally:
    body.close()


def main(argv=None) -> int:
  from pluggybot.batch import watched
  watched()
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--walk", choices=("luca", "rowan"), default=None)
  ap.add_argument("--routes", default=None, help="comma-separated names of ROUTES")
  ap.add_argument("--seed", default="luca", help="--routes: the IMU's and joints' draws")
  ap.add_argument("--name", default="routes", help="--routes: the files' name")
  ap.add_argument("--bodies", type=int, default=0,
                  help="every N-th tick, every body's true pose too (DIR/NAME_bodies.npz: the sim's state to draw)")
  ap.add_argument("--out", required=True)
  args = ap.parse_args(argv)
  out = Path(args.out)
  CamTracker.bodies_every = args.bodies
  if args.walk:
    walk(args.walk, out)
  elif args.routes:
    names = args.routes.split(",")
    unknown = [r for r in names if r not in ROUTES]
    if unknown:
      ap.error(f"unknown routes {unknown}")
    routes(names, args.seed, out, args.name)
  else:
    ap.error("--walk or --routes")
  return 0


if __name__ == "__main__":
  sys.exit(main())
