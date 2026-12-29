"""The hands' capability check (issue #525; docs/Hands.md, "The capability
check"): for each generic job -- the chest's lid, a drawer, a cupboard's
door by its lever, a cube picked and placed on a mat, a place set at a
table (#560) -- the procedure we wrote in the hands' vocabulary (`evaluation.hands_check`), flown at the
job's set-outs (`evaluation.counter`) and graded by the job's own grader
(`challenge/<job>.py`); the bar (`BAR` of `SET_OUTS` a job) was written
before it flew. Each flight is one attempt (`evaluation.attempts`): the
world built afresh, the procedure run inside the job's time, the call, the
hold, one verdict.

  --job J[,J,..]       lid, drawer, door, place, table (default: these five),
                       or shelf (#736: the shop's shelf stocked from its cart,
                       not offered; flown only by name)
  --set-outs A-B|A,..  the set-outs (default: the check's, 0-7)
  --held-out N         N set-outs nobody has flown instead, by the frozen
                       build's seed (`attempts.seed_of`; a dirty tree is
                       refused), or `--seed`: a reference over a practice's
                       held-out set-outs (#535)
  --noise KEY          every flight draws KEY's noise, not its set-out's own
                       (`attempts.noise_of`, #560): a draw flown again (a
                       row's `run.noise`), `robot` the robot's own -- the one
                       realization every set-out drew before; refused with
                       --held-out, whose noise is sealed with its set-outs
  --sensors S          lidar or cameras: which senses feed the robot (#837;
                       the LIDAR's by default, the cameras' on a camera head)
  --head H             lidar or cameras: the head the robot wears (#837; the
                       LIDAR's by default); every row's `run` says both
  --d435 PRESET        its depth camera's error (`perception.depth.PRESETS`): the
                       part as built, or the datasheet's; a row's `run` says it
  --jobs N             flights in parallel, each in a process of its own
  --into DIR           the record: rows.jsonl, one row a flight
  --read DIR           a kept record: each job's passes against the bar, and
                       every failure's verdict and the verbs that failed
  --source JOB         the job's procedure, compiled: its source, its
                       length against the cap and its verb calls
  --view JOB [K]       a flight at set-out K (0) in the MuJoCo viewer, at
                       real time, the verdict printed; MUJOCO_GL left off.
                       JOB may be a scene (`hands_check.SCENES`): `until`,
                       the lid's lift stopped on its hand's height (#554);
                       `watch`, on where its watch puts the knob (stage 2)
  --strip JOB [K]      its filmstrip, a tile every few seconds, the call and
                       the hold's end: hands_check.png, or `--out`

Usage:
  systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \\
    env MUJOCO_GL=egl uv run python scripts/hands_check.py --jobs 3 --into DIR
  uv run python scripts/hands_check.py --read DIR
  uv run python scripts/hands_check.py --view door 3
  uv run python scripts/hands_check.py --view until
  uv run python scripts/hands_check.py --view watch 1
  MUJOCO_GL=egl uv run python scripts/hands_check.py --strip lid 0
"""

import os

# One BLAS thread before numpy loads (a policy's small products doubled a
# step on six).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import mujoco  # noqa: E402

from pluggybot.evaluation import attempts as at  # noqa: E402
from pluggybot.evaluation import counter as ct  # noqa: E402
from pluggybot.evaluation import hands_check as hc  # noqa: E402
from pluggybot.evaluation import qualities as q  # noqa: E402
from pluggybot.humanoid import model as hm  # noqa: E402
from pluggybot.navigator import SENSORS  # noqa: E402
from pluggybot.perception.depth import PRESETS  # noqa: E402

from attempts import ViewerClosed, _pace, build, chests, run_pool  # noqa: E402


def fly(job) -> dict:
  """One flight: the row, or a row saying what it raised (`error`)."""
  name, k, info, noise = job
  try:
    return hc.fly(name, k, info=info, noise=noise, head=info.get("head", "lidar"),
                  sensors=info.get("sensors"), d435=info.get("d435") or "part")
  except Exception as e:
    traceback.print_exc()
    return {"task": {"chest": k, "grader": name}, "run": info,
            "error": f"{type(e).__name__}: {e}"}


def show(row: dict) -> str:
  t = row["task"]
  if "error" in row:
    return f"  {t['grader']:>6} {t['chest']:>2}: ERROR {row['error']}"
  v = row["verdict"]
  failed = [f"{s['verb']} ({s.get('why') or s.get('reason', '')})"
            for part in ("walkIn", "ran")
            for s in (row.get(part) or {}).get("steps", []) if not s.get("ok")]
  return (f"  {t['grader']:>6} {t['chest']:>2}: {'PASSED' if v['ok'] else 'failed'} in "
          f"{row['simS']:.1f} sim s{' (cut)' if row['cut'] else ''} -- {v['reason']}"
          + (f"\n{'':14}verbs that failed: {'; '.join(failed)}" if failed and not v["ok"] else ""))


def report(rows: list[dict]) -> None:
  tally = hc.tally(rows)
  print(f"THE CHECK (#525): a job passes at {hc.BAR} set-outs of {len(hc.SET_OUTS)}")
  for job, t in tally.items():
    if not t["flown"]:
      continue
    word = {True: "MET", False: "NOT MET", None: "not every set-out flown"}[t["met"]]
    print(f"  {job:>6}: passed {len(t['passed'])} of {len(t['flown'])} "
          f"({', '.join(map(str, t['passed'])) or 'none'}) -- {word}")
  for job in hc.JOBS:
    mine = [r for r in rows if r["task"].get("grader") == job]
    got = q.share_interval([r["verdict"]["ok"] if "verdict" in r else None for r in mine])
    if got is None:
      continue
    took = sorted(r["simS"] for r in mine if "verdict" in r and r["verdict"]["ok"])
    seeds = sorted({str((r.get("run") or {}).get("seed")) for r in mine if r["task"]["chest"]
                    >= at.HELD_OUT_FROM})
    print(f"  {job:>6}, every set-out flown: passed {got['k']} of {got['n']} "
          f"[{got['lo']:.2f}, {got['hi']:.2f}]"
          + (f", held out by seed {', '.join(seeds)}" if seeds else "")
          + (f"; its passes took {took[0]:.2f}-{took[-1]:.2f} sim s" if took else ""))
  print(f"  {at.noise_said(rows)}")
  errors = [r for r in rows if "error" in r]
  if errors:
    print(f"  {len(errors)} flights raised: no verdict, no try")
  for r in rows:
    if "error" in r or not r["verdict"]["ok"]:
      print(show(r))
  if any((r.get("run") or {}).get("dirty") for r in rows):
    print("  ⚠ flown from a tree with changes its commit does not have")


def read(into: str) -> None:
  report([json.loads(line) for line in open(Path(into) / "rows.jsonl")])


def source(job: str) -> None:
  from pluggybot.procedure.lang import MAX_SOURCE_CHARS
  proc = hc.compiled(job)
  if job in hc.WALKS_IN:
    walk = hc.walk_in(job)
    print(f"THE CHECK FLIES the job's walk in, then the job's program:\n\n{walk.approach}\n\n"
          f"{walk.program}\n\nTHE PRACTICE'S, FROM BESIDE THE WORK:\n")
  print(hc.source(job))
  print(f"{len(hc.source(job))} characters of {MAX_SOURCE_CHARS}; {proc.verbs} verb calls "
        f"written; budget {proc.steps_budget} steps, {proc.budget_s:.0f} s")


# ---- --view and --strip ------------------------------------------------------------

#: Where each job's prop stands at set-out k (x, y, its turn): what a
#: camera looks at -- and how far a filmstrip's camera stands back, m (the
#: cube is 26 mm).
PROPS = {"lid": lambda k: ct.set_out(k).chest, "drawer": lambda k: ct.drawer_set_out(k).cabinet,
         "door": lambda k: ct.door_set_out(k).cupboard, "place": lambda k: ct.cube_set_out(k).cube,
         "table": lambda k: ct.table_set_out(k).card,
         "shelf": lambda k: (*ct.stock_set_out(k).products["candle"][:2], _store().facing_in())}
BACK = {"lid": 1.5, "drawer": 1.5, "door": 1.5, "place": 0.9, "table": 1.6, "shelf": 1.2}


#: ...and where the robot of a check that walks in works from: its set-out's
#: own start, never the walk's, which stands metres off its prop.
WORKS_AT = {"table": lambda k: ct.table_set_out(k).start, "shelf": lambda k: ct.stock_set_out(k).start,
            "drawer": lambda k: ct.drawer_set_out(k).start}


def _store():
  from pluggybot.home import store
  return store


def _task(job: str, k: int) -> at.Task:
  """`job`'s task at set-out `k` -- a scene's, its job's (`hc.SCENES`)."""
  return at.Task(chest=k, body="humanoid", mount="counter",
                 grader=hc.SCENES[job][0] if job in hc.SCENES else job)


def _prop(job: str) -> str:
  return hc.SCENES[job][0] if job in hc.SCENES else job


def _skill(job: str, out: dict, k: int = 0):
  return hc.skill(job, out, k)


def view(job: str, k: int, noise: str | None = None, stack: dict | None = None) -> None:
  from mujoco import viewer as mj_viewer
  world = at.set_out(_task(job, k), noise=noise, start=hc.start_of(job, k), **(stack or {}))
  x, y, _ = PROPS[_prop(job)](k)
  print(f"the {job} at set-out {k}, our procedure in the hands' vocabulary; the grader's "
        "verdict is printed. Close the window to quit.")
  with mj_viewer.launch_passive(world.model, world.data) as viewer:
    viewer.cam.lookat[:] = [x, y, ct.COUNTER_H + 0.2]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 135.0, -20.0
    world.body.step_hooks.append(_pace(viewer, world.data, world.model))
    try:
      out: dict = {}
      row = at.attempt_in(world, _skill(job, out, k), budget_s=hc.CHECK_LIMIT_S.get(job))
      print(show(row | {"ran": {}}))
      for s_ in (out.get("ran") or {}).get("steps", []):
        if s_.get("until"):
          print(f"  line {s_['line']} {s_['verb']} "
                + ("stopped on its reading" if s_.get("why") == "until" else "its stop condition")
                + f": {s_['until']}")
      while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)
    except ViewerClosed:
      pass
  world.close()


#: A filmstrip's tiles: one at the set-out (a check that walks in: where its
#: walk ended), then one this often, s, while the procedure runs, the call
#: and the hold's end -- at most this many; the table's place takes a
#: minute, a tile every 10 s.
EVERY_S, TILES = 5.0, 8
EVERY_JOB_S = {"table": 10.0, "shelf": 20.0}
#: Where a strip's camera stands round the prop, deg off its facing: beside
#: it, between the prop and the robot -- the table's from across it, where
#: the robot does not stand between the camera and the place.
AZIMUTH = {"lid": 115.0, "drawer": 115.0, "door": 115.0, "place": 115.0, "table": 20.0,
           "shelf": 35.0}


def strip(job: str, k: int, out: str = "hands_check.png", noise: str | None = None,
          stack: dict | None = None) -> None:
  from PIL import Image, ImageDraw
  world = at.set_out(_task(job, k), noise=noise, start=hc.start_of(job, k), **(stack or {}))
  m, d = world.model, world.data
  r = mujoco.Renderer(m, 300, 400)
  tiles = []
  x, y, yaw = (float(v) for v in PROPS[_prop(job)](k))
  walks = job in hc.WALKS_IN
  sx, sy, _ = WORKS_AT[job](k) if walks else world.start

  def shoot(label):
    # From the side, between the prop and the robot (the table's from across it,
    # `AZIMUTH`); the headlight brighter for this tile alone -- the robot's own
    # cameras render in the house's light.
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.6 * x + 0.4 * sx, 0.6 * y + 0.4 * sy, ct.COUNTER_H + 0.15]
    cam.distance = BACK[_prop(job)]
    cam.azimuth, cam.elevation = math.degrees(yaw) + AZIMUTH[_prop(job)], -25.0
    light = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.35, 0.55
    r.update_scene(d, cam)
    img = Image.fromarray(r.render())
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = light
    # ...and what a watch reads, where one runs (#554's stage 2)
    w = world.body.sighting()
    if w is not None:
      label += (f"\nwatch: tag {w['tag']} {'in view' if w['seen'] else 'not in view'}"
                + (f", last seen {d.time - w['last']['at']:.1f} s ago" if w["last"] else ""))
    ImageDraw.Draw(img).text((8, 8), label, fill=(255, 255, 255))
    tiles.append(img)

  shoot(f"the {job}, set-out {k}")
  t0, out_ = float(d.time), {}
  # a hand's move stopped on its reading (#554) is a tile of its own, and so
  # is the end of its hold: a scene's point
  stops: list[float] = []

  def every():
    nonlocal t0, walks
    if walks:
      if "walkIn" not in out_:
        return
      walks, t0 = False, float(d.time)
      tiles.clear()
      shoot(f"the {job}, set-out {k}, walked in")
    rep = world.body.reach.report.get("left") or {}
    if rep.get("why") == "until" and not stops:
      stops.append(float(d.time))
      shoot(f"stopped on its reading, {d.time - t0:.1f} s")
    elif len(stops) == 1 and d.time - stops[0] >= 1.9:
      stops.append(float(d.time))
      shoot(f"held there, {d.time - t0:.1f} s")
    elif len(tiles) < TILES - 2 and d.time - t0 >= (EVERY_JOB_S.get(_prop(job), EVERY_S)
                                                     * (len(tiles) - len(stops))):
      shoot(f"{d.time - t0:.0f} s")
  world.body.step_hooks.append(every)

  def skill(body):
    def routine():
      got = yield from _skill(job, out_, k)(body)
      world.body.step_hooks.remove(every)
      shoot(f"the call, {d.time - t0:.0f} s")
      return got
    return routine()
  row = at.attempt_in(world, skill, budget_s=hc.CHECK_LIMIT_S.get(job))
  shoot(f"{row['holdS']:.0f} s on: {'PASSED' if row['verdict']['ok'] else 'failed'}")
  print(show(row | {"ran": {}}))
  r.close()
  world.close()
  img = Image.new("RGB", (400 * min(4, len(tiles)), 300 * math.ceil(len(tiles) / 4)),
                  (255, 255, 255))
  for i, tile in enumerate(tiles):
    img.paste(tile, (400 * (i % 4), 300 * (i // 4)))
  img.save(out)
  print(f"wrote {out}")


def stack_of(sensors: str | None, head: str) -> str | None:
  """The senses that feed a robot wearing `head` (#837): `sensors` as named,
  else the head's own -- the LIDAR's on its head, the cameras' on one with
  none; None where they cannot be (the LIDAR named on a head with none)."""
  if sensors is None:
    return "lidar" if head == "lidar" else "cameras"
  return None if sensors == "lidar" and head != "lidar" else sensors


def main(argv=None) -> None:
  from pluggybot.batch import watched
  watched()
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--job", default=",".join(j for j in hc.JOBS if j != "shelf"))
  ap.add_argument("--set-outs", default=f"{hc.SET_OUTS[0]}-{hc.SET_OUTS[-1]}")
  ap.add_argument("--held-out", type=int, default=None, metavar="N")
  ap.add_argument("--seed", type=int, default=None)
  ap.add_argument("--noise", default=None, metavar="KEY")
  ap.add_argument("--sensors", choices=SENSORS, default=None)
  ap.add_argument("--head", choices=hm.HEADS, default="lidar")
  ap.add_argument("--d435", choices=tuple(PRESETS), default="part")
  ap.add_argument("--jobs", type=int, default=1)
  ap.add_argument("--into", default=None)
  ap.add_argument("--read", default=None, metavar="DIR")
  ap.add_argument("--source", choices=sorted(hc.JOBS), default=None)
  ap.add_argument("--view", nargs="+", default=None, metavar="JOB [K]")
  ap.add_argument("--strip", nargs="+", default=None, metavar="JOB [K]")
  ap.add_argument("--out", default="hands_check.png", help="--strip's file")
  args = ap.parse_args(argv)
  sensors = stack_of(args.sensors, args.head)
  if sensors is None:
    ap.error(f"a {args.head} head flies on its cameras: --sensors cameras, or none")
  stack = {"head": args.head, "sensors": sensors}
  world = {**stack, "d435": None if args.d435 == "part" else PRESETS[args.d435]}
  if args.read:
    read(args.read)
    return
  if args.source:
    source(args.source)
    return
  for flag in ("view", "strip"):
    got = getattr(args, flag)
    if got is not None:
      if got[0] not in (*hc.JOBS, *hc.SCENES) or len(got) > 2:
        ap.error(f"--{flag} JOB [K]: JOB one of {', '.join((*hc.JOBS, *hc.SCENES))}")
      k = int(got[1]) if len(got) > 1 else 0
      (view(got[0], k, args.noise, world) if flag == "view"
       else strip(got[0], k, args.out, args.noise, world))
      return
  names = [j for j in args.job.split(",") if j]
  bad = [j for j in names if j not in hc.JOBS]
  if bad:
    ap.error(f"no job {', '.join(bad)}: {', '.join(hc.JOBS)}")
  info = {**build(), **stack, **({} if args.d435 == "part" else {"d435": args.d435})}
  ks = chests(args.set_outs)
  if args.held_out is not None:
    if info["dirty"] and args.seed is None:
      ap.error("a held-out draw is a frozen build's: commit the tree first (or name --seed)")
    if args.noise is not None:
      ap.error("a held-out set-out's noise is sealed with it: --noise flies a draw again "
               "at named --set-outs")
    info["seed"] = args.seed if args.seed is not None else at.seed_of(info["commit"])
    ks = at.held_out(info["seed"], args.held_out)
    print(f"held out: {args.held_out} set-outs by seed {info['seed']}: {ks}")
  todo = [(j, k, info, args.noise) for j in names for k in ks]
  if args.into:
    Path(args.into).mkdir(parents=True, exist_ok=True)
  rows = run_pool(fly, todo, args.jobs)
  if args.into:
    with open(Path(args.into) / "rows.jsonl", "w") as f:
      for row in rows:
        f.write(json.dumps(row) + "\n")
  report(rows)


if __name__ == "__main__":
  main()
