"""A restart is a continuation (issue #345): the world's state on the volume,
and the world put back from it.

The served world's process ends -- a deploy, a crash, an out-of-memory
kill, the `PLUGGY_MAX_SIM_TIME` ceiling -- and the next one used to build
the world from its XML: both robots at their spawn poses on a full pack
with an empty map and the job in hand failed. The volume kept the robot's WRITING (thoughts, ledger, boards, the
task board) and nothing it had DONE. So a robot at 5 % in minute 59 woke
at 100 %, which is the buffer the sixth quality measures, refilled free.

This module keeps the rest: every body by name (robots, the counter's
props, the mouse) and which of them sleep (#779), the sim clock, each
robot's pack, believed pose, occupancy grid, height map, rack belief, clocks
and whether it is dead, the world's
activities and the producer's schedule. `Keeper` writes it every
`SAVE_EVERY_S` and at shutdown; `restore` puts it back after `begin()` and
before the day routine runs. docs/Webserver.md, "A restart is a
continuation", is the story; the rules are here and in the tests.

⚠ SIM TIME CONTINUES. `data.time` comes back with the bodies, so every
absolute stamp -- the survival clock, the unminded clock, a dead robot's
stand-up timer, an offer's deadline -- means what it meant. Rebasing each
stamp to a fresh zero instead is how one missed stamp becomes a robot that
lies dead for an hour. `max_sim_time` is a RUN's budget from where it
starts (`HubLifecycle._day_routine`). ⚠ A START-OVER KEEPS IT TOO (#594,
`start_over`): a save refused but read begins the world from its XML at
the save's own `t`. Begun at 0, every store kept on the volume -- the
desks' closes, the last line said -- stood in the clock's future.

⚠ BODIES ARE MATCHED BY NAME, never by state-vector layout: a new build's
world reorders `qpos`, and a name the world lacks (a quadruped's tool, in
a world saved before #559) is skipped. A joint
may be unnamed (the rover's world had 11 of 24), so a joint's key is its
body's name and its index there. And the solver's WARM START is kept: MEASURED, without
it the same step diverges by 1e-12 and a parity check means nothing.

⚠ THE LAST STEP IS STEPPED AGAIN (issue #420): a running world's forward
pass -- its contacts, positions, sensors -- is the one its last step began
with, a step behind its `qpos`, and everything between two steps reads it.
Forwarded fresh at the saved instant instead, a restore parted wherever the
walking policy decided on its first step (one save in ten); so a save
carries where that step began (`LastStep`) and a restore steps it again
(`replay`) -- ⚠ and does that step's bookkeeping after its hooks, where a
routine still owed it: the keeper saves inside them (#749, `Body.book_owed`;
Webserver.md).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from pluggybot import sleeping
from pluggybot.perception.depth import PART
from pluggybot.tick import MissionAborted

#: Bumped when a field changes meaning; an older file loads, a newer one
#: refuses (the task board's rule, for the same volume).
FORMAT = 1
#: Sim seconds between saves on the physics seam. A crash rewinds the
#: bodies at most this far; the ledger, the boards and the task board are
#: written on every event and do not rewind. MEASURED, a save of the home
#: pair with both maps built is ~50 ms of the physics thread and 1.3 MB
#: (`write`): 0.1 % of the minute, on a pair that runs at 0.96x real time.
SAVE_EVERY_S = 60.0
#: Restores in a row that died before the next save. A world whose saved
#: state crashes the process would otherwise be restored into the same
#: crash for ever; at this many the next start is a fresh one, and says so.
MAX_RESUMES = 3
#: Start-overs at a refused save's clock (#594) that died before their first
#: save, counted as restores are: at this many the next start is at 0. A
#: start-over carries one thing of the save it refused, its clock, and what
#: killed the process may be the clock itself; at one, a deploy's kill as a
#: start-over booted lost the clock for good (#667's review). A start-over's
#: first save replaces the file, count and all.
MAX_START_OVERS = MAX_RESUMES
#: THE MAPS' EPOCH: bumped by a change that finds the kept maps laid wrong.
#: A save from another epoch comes back as a changed world does -- the
#: clock, the packs, the deaths and the jobs, never the bodies, the beliefs
#: or the maps (nor the places found in them) -- and History says why
#: (`MAPS_DROPPED`). 1: #425, the heading walked while the quadrupeds lay.
#: 2: #476, both maps askew again (Rowan's heading 12.5 deg off after every
#: stand-up; Luca 5.0 m and Rowan 8.0 m from the truth on 2026-10-08).
#: 3: #476's fix, which drops a map a commissioned fixture finds askew, on
#: maps laid askew without it (put at the truth on them, a walk was 1.3 and
#: 1.9 m out within 20 s). 4: #581's stage 2, the map laid from the LIDAR's
#: points laid flat, on maps laid from a plane over the fences: they hold
#: every fence's cells as floor, and a scan goes in only at half its points
#: on the walls, so the street's scans, mostly fence, might never go in.
#: 5: #681's fourth round, on maps a fall at the storeroom's counter could
#: have laid a copy of the room into, about 0.55 m east of it: the rule
#: stops a new copy, never one already laid (Rowan stood 0.75 m east of the
#: truth from its 20:33 fall on 2026-11-14 to the pause; Ben's call, 11-15).
MAP_EPOCH = 5
#: ...said for the newest epoch's reason: a save crosses only the bump the
#: deploy that reads it brings.
MAPS_DROPPED = ("the map I had could hold a room laid a second time, half a metre off, "
                "after a fall, and it is gone")
#: ...and History's words where the save is of the same house with another
#: body in it (#559, `lifecycle.HOUSES`): the robot carries on in a new one,
#: the clock, its pack, its deaths and its jobs with it.
BODY_CHANGED = "I have a new body since then"
#: ...and why where a robot's senses are not the ones it was saved with
#: (`Body.sensors`, #837), or its D435 is another unit (`Body.d435`): a
#: DRAFT for Ben, met where a served world's `$PLUGGY_SENSORS` or
#: `$PLUGGY_D435` changes across a restart (`serve.py`); one of the other
#: head is refused by its fingerprint and told the world changed.
SENSES_CHANGED = "my senses are not the ones I had then"
#: The quadrupeds' served pack, Wh (12S1P Molicel P45B; `quadruped-final`):
#: the one other body's world in the house (`home_quad`), so the pack its
#: saves made before they carried `capacityWh` were on.
QUAD_PACK_WH = 12 * 3.6 * 4.5


def fingerprint(model) -> str:
  """The WORLD's geometry, hashed: every body, joint and geom with its static
  pose and size. A new build that moved a wall answers differently, and then
  the bodies and the maps are not put back -- a robot restored into a wall
  that was not there when it was saved is not a continuation."""
  h = hashlib.sha256()
  for arr in (model.body_parentid, model.body_pos, model.body_quat,
              model.jnt_type, model.jnt_bodyid, model.geom_type,
              model.geom_bodyid, model.geom_size, model.geom_pos,
              model.geom_quat):
    h.update(np.ascontiguousarray(arr).tobytes())
  for i in range(model.nbody):
    h.update(model.body(i).name.encode() + b"\0")
  return h.hexdigest()[:16]


# ---- the physics, by name ----------------------------------------------------

_QLEN = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4}
_VLEN = {mujoco.mjtJoint.mjJNT_FREE: 6, mujoco.mjtJoint.mjJNT_BALL: 3}


def _joint_keys(model) -> list[tuple[str, int, int, int, int]]:
  """(key, qposadr, qlen, dofadr, vlen) for every joint: its name, else its
  body's name and its index among that body's joints."""
  out, seen = [], {}
  for j in range(model.njnt):
    body = int(model.jnt_bodyid[j])
    k = seen.get(body, 0)
    seen[body] = k + 1
    kind = int(model.jnt_type[j])
    key = model.joint(j).name or f"{model.body(body).name or body}#{k}"
    out.append((key, int(model.jnt_qposadr[j]), _QLEN.get(kind, 1),
                int(model.jnt_dofadr[j]), _VLEN.get(kind, 1)))
  return out


def _actuator_keys(model) -> list[tuple[str, int, int]]:
  """(name, actadr, actnum) for every actuator."""
  return [(model.actuator(i).name, int(model.actuator_actadr[i]),
           int(model.actuator_actnum[i])) for i in range(model.nu)]


def _cat(parts) -> np.ndarray:
  return np.concatenate(parts) if parts else np.zeros(0)


#: What a physics step integrates, by `physics`' keys: where a replayed
#: step begins (`replay`).
INTEGRATED = ("qpos", "qvel", "warm", "act")


def _integrated(model, qpos, qvel, warm, act) -> dict[str, np.ndarray]:
  """The state a step integrates, keyed by name, off raw arrays: a world as
  it stands, or as it stood when its last step began (`LastStep`)."""
  joints = _joint_keys(model)
  return {"qpos": _cat([qpos[a:a + n] for _, a, n, _, _ in joints]),
          "qvel": _cat([qvel[d:d + vn] for _, _, _, d, vn in joints]),
          "warm": _cat([warm[d:d + vn] for _, _, _, d, vn in joints]),
          "act": _cat([act[a:a + n] for _, a, n in _actuator_keys(model) if n > 0])}


def physics(model, data, last_step: "LastStep | None" = None
            ) -> tuple[dict, dict[str, np.ndarray]]:
  """MuJoCo's integration state, keyed by name: (index, arrays) -- its
  islands' sleep among it (`sleeping.kept`, #779) -- and where its last
  step began, where `last_step` kept it (`replay`)."""
  joints = _joint_keys(model)
  acts = _actuator_keys(model)
  mocap = [model.body(b).name for b in range(model.nbody)
           if model.body_mocapid[b] >= 0]
  trees, asleep = sleeping.kept(model, data)
  index = {
    "t": float(data.time),
    "joints": [[k, n, vn] for k, _, n, _, vn in joints],
    "actuators": [[name, max(num, 0)] for name, _, num in acts],
    "mocap": mocap,
    "eq": [model.eq(i).name for i in range(model.neq)],
    "bodies": [model.body(i).name for i in range(model.nbody)],
    "trees": trees,
  }
  arrays = {
    **_integrated(model, data.qpos, data.qvel, data.qacc_warmstart, data.act),
    "qfrc": _cat([data.qfrc_applied[d:d + vn] for _, _, _, d, vn in joints]),
    "ctrl": np.array(data.ctrl, dtype=float),
    "mocap_pos": np.array([data.mocap_pos[model.body(b).mocapid[0]] for b in mocap])
                 .reshape(-1, 3),
    "mocap_quat": np.array([data.mocap_quat[model.body(b).mocapid[0]] for b in mocap])
                  .reshape(-1, 4),
    "eq_active": np.array(data.eq_active, dtype=np.uint8),
    "xfrc": np.array(data.xfrc_applied, dtype=float),
    "sleep": asleep,
  }
  began = last_step.began() if last_step is not None else None
  if began is not None:
    _, index["before"], qpos, qvel, warm, act, before_asleep = began
    arrays.update({f"before/{k}": v for k, v in
                   _integrated(model, qpos, qvel, warm, act).items()})
    arrays["before/sleep"] = before_asleep
  return index, arrays


def put_physics(model, data, index: dict, arrays: dict, forward: bool = True) -> dict:
  """Put a `physics` state into a world, by name. Returns what matched: a
  body in the file and not the world is left out, one in the world and not
  the file keeps where the XML put it. `forward` False leaves the derived
  quantities as they were (`replay`).

  ⚠ THE SLEEP STATE GOES BACK AFTER THE FORWARD PASS (#779): a sleeping
  tree's derived quantities are the ones it fell asleep with, which MuJoCo
  never computes again until it wakes, so they are computed with every tree
  awake, its sleep put back after. Put back without it, every island woke at
  a restore and the world parted (MuJoCo: "sleeping islands will be
  implicitly woken up"). A save from a world that never slept carries no
  sleep, and every tree comes back awake."""
  here = {k: (a, n, d, vn) for k, a, n, d, vn in _joint_keys(model)}
  qi = vi = 0
  matched = missed = 0
  for key, n, vn in index["joints"]:
    slot = here.get(key)
    if slot is not None and slot[1] == n and slot[3] == vn:
      a, _, d, _ = slot
      data.qpos[a:a + n] = arrays["qpos"][qi:qi + n]
      data.qvel[d:d + vn] = arrays["qvel"][vi:vi + vn]
      data.qacc_warmstart[d:d + vn] = arrays["warm"][vi:vi + vn]
      data.qfrc_applied[d:d + vn] = arrays["qfrc"][vi:vi + vn]
      matched += 1
    else:
      missed += 1
    qi, vi = qi + n, vi + vn
  ai = 0
  for i, (name, num) in enumerate(index["actuators"]):
    try:
      act = model.actuator(name)
    except KeyError:
      ai += num
      continue
    data.ctrl[act.id] = arrays["ctrl"][i]
    if num and int(model.actuator_actnum[act.id]) == num:
      adr = int(model.actuator_actadr[act.id])
      data.act[adr:adr + num] = arrays["act"][ai:ai + num]
    ai += num
  for i, name in enumerate(index["mocap"]):
    try:
      mid = int(model.body(name).mocapid[0])
    except KeyError:
      continue
    if mid >= 0:
      data.mocap_pos[mid] = arrays["mocap_pos"][i]
      data.mocap_quat[mid] = arrays["mocap_quat"][i]
  for i, name in enumerate(index["eq"]):
    if name and i < len(arrays["eq_active"]):
      try:
        data.eq_active[model.eq(name).id] = arrays["eq_active"][i]
      except KeyError:
        pass
  for i, name in enumerate(index["bodies"]):
    if name and i < len(arrays["xfrc"]):
      try:
        data.xfrc_applied[model.body(name).id] = arrays["xfrc"][i]
      except KeyError:
        pass
  data.time = float(index["t"])
  sleeps = sleeping.on(model)
  if forward:
    if sleeps:
      sleeping.wake_all(model, data)
    mujoco.mj_forward(model, data)
  if sleeps and "sleep" in arrays and "trees" in index:
    sleeping.put(model, data, index["trees"], arrays["sleep"])
  return {"joints": matched, "jointsMissed": missed}


def replay(model, data, index: dict, arrays: dict) -> bool:
  """The step the save was taken after, stepped again from where it began
  (`LastStep`, issue #420), into a world `put_physics` already holds: True
  if it lands where the save says the world stood, bit for bit -- the
  derived quantities are then the running world's, a step behind its
  `qpos`. Otherwise (no step kept, another layout, an input changed after
  the step) the saved state is put back and forwarded at the instant. ⚠ The
  check is what the step integrates: an input that moves none of it -- a
  mocap pose nothing touches, re-selected after the step -- comes back as it
  stands, a step ahead, as everything did before. ⚠ The step begins from
  the islands' sleep it began from, and lands on the SAVE'S (#779): a tree
  woken in it by a tree counting down to sleep takes that tree's count, and
  one woken stepped again by the pose it woke at counts from the start."""
  t = index.get("before")
  if t is None or not _same_layout(model, index):
    return False
  if "sleep" in arrays and "before/sleep" not in arrays:
    return False
  before = {**arrays, **{k: arrays[f"before/{k}"] for k in INTEGRATED}}
  if "before/sleep" in arrays:
    before["sleep"] = arrays["before/sleep"]
  put_physics(model, data, {**index, "t": t}, before, forward=False)
  mujoco.mj_step(model, data)
  now = _integrated(model, data.qpos, data.qvel, data.qacc_warmstart, data.act)
  if data.time == index["t"] and all(np.array_equal(now[k], arrays[k]) for k in INTEGRATED):
    if sleeping.on(model) and "sleep" in arrays and "trees" in index:
      sleeping.put(model, data, index["trees"], arrays["sleep"])
    return True
  put_physics(model, data, index, arrays)
  return False


def _same_layout(model, index: dict) -> bool:
  """Every joint and actuator of the save in this world, in its order."""
  return ([[k, n, vn] for k, _, n, _, vn in _joint_keys(model)] == index["joints"]
          and [[name, max(num, 0)] for name, _, num in _actuator_keys(model)]
          == index["actuators"])


class LastStep:
  """Where the last physics step began (issue #420), for a save to carry
  (`capture`) and a restore to step again (`replay`) -- its islands' sleep
  too (#779). Hooked LAST on the seam: what the hooks leave is what the next
  step begins from. Two kept, ~2 us a step."""

  def __init__(self, life) -> None:
    self.life = life                      # its world, read at each step
    self._kept: list = [None, None]
    self._i = 0

  def hook(self) -> None:
    m, d = self.life.model, self.life.data
    self._i ^= 1
    self._kept[self._i] = (m, float(d.time), d.qpos.copy(), d.qvel.copy(),
                           d.qacc_warmstart.copy(), d.act.copy(),
                           np.array(d.tree_asleep, dtype=np.int32))

  def began(self) -> tuple | None:
    """(model, time, qpos, qvel, warm, act, tree_asleep) the step that left
    the world as it stands began from -- taken a timestep before it, in this
    model -- or None."""
    m, d = self.life.model, self.life.data
    for kept in self._kept:
      if kept is not None and kept[0] is m and kept[1] + m.opt.timestep == d.time:
        return kept
    return None


# ---- the file ----------------------------------------------------------------


@dataclass
class Snapshot:
  """One saved world: `meta` is JSON, `arrays` the numbers too big for it."""

  meta: dict
  arrays: dict[str, np.ndarray] = field(default_factory=dict)
  path: Path | None = None

  @property
  def t(self) -> float:
    return float(self.meta["physics"]["t"])

  def robot(self, root: str) -> tuple[dict | None, dict[str, np.ndarray]]:
    """One robot's state and its arrays (the `<root>/` keys, unprefixed)."""
    pre = f"{root}/"
    return (self.meta.get("robots", {}).get(root),
            {k[len(pre):]: v for k, v in self.arrays.items() if k.startswith(pre)})


def capture(lives, fingerprint_: str, resumes: int = 0,
            last_step: LastStep | None = None) -> Snapshot:
  """The world as it stands, off the lifecycles that share it -- and where
  its last step began, where `last_step` kept it (`replay`)."""
  first = lives[0]
  index, arrays = physics(first.model, first.data, last_step)
  robots = {}
  for life in lives:
    state, own = life.kept_state()
    robots[life.root] = state
    arrays.update({f"{life.root}/{k}": v for k, v in own.items()})
  world = {"activities": ({a.name: a.kept_state() for a in first.activities}
                          if first.activities is not None else {}),
           "producer": (first.producer.kept_state()
                        if first.producer is not None else None),
           # ...and the board's count, the offers this world has set out
           # (`HubLifecycle.set_out_unseen`)
           "boardSeq": first.tasks.seq if first.tasks is not None else None}
  meta = {"format": FORMAT, "world": first.world, "fingerprint": fingerprint_,
          "mapEpoch": MAP_EPOCH,
          # ...and which senses fed each robot (#837): a map and a belief
          # are of the stack that laid them
          "sensors": {life.root: life.body.sensors for life in lives},
          # ...and the unit of each D435 that is not the part as built: what
          # the walls taught of its bias, and the map, are of that unit
          **({"d435": units} if (units := _units(lives)) else {}),
          "savedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "resumes": int(resumes), "physics": index, "robots": robots,
          "state": world}
  return Snapshot(meta, arrays)


def write(snap: Snapshot, path: str | os.PathLike) -> Path:
  """Atomically: a crash mid-write leaves the previous save, never half.
  An `.npz` `np.load` reads, deflated at level 1: MEASURED on the home
  pair's two mapped grids, 44 ms for 1.4 MB against `savez_compressed`'s
  level 6 at 175 ms for 1.05 -- and this is the physics thread's time."""
  target = Path(path)
  target.parent.mkdir(parents=True, exist_ok=True)
  tmp = target.with_name(target.name + ".tmp")
  members = {"meta": np.array(json.dumps(snap.meta)), **snap.arrays}
  with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED,
                       compresslevel=1) as zf:
    for name, arr in members.items():
      with zf.open(name + ".npy", "w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)
  # on the disk before it replaces the last good one, or a host crash can
  # leave a renamed file with nothing in it
  with open(tmp, "rb") as fh:
    os.fsync(fh.fileno())
  os.replace(tmp, target)
  snap.path = target
  return target


def read(path: str | os.PathLike) -> Snapshot:
  with np.load(path, allow_pickle=False) as npz:
    meta = json.loads(str(npz["meta"]))
    arrays = {k: npz[k] for k in npz.files if k != "meta"}
  version = int(meta.get("format", 0))
  if not 1 <= version <= FORMAT:
    raise ValueError(f"{path}: world state format {version!r}, expected "
                     f"1..{FORMAT}")
  return Snapshot(meta, arrays, Path(path))


@dataclass
class Loaded:
  """What `load` found: the snapshot to carry on from, or None and why --
  and where a save was read and refused, the clock a START-OVER begins the
  world at (`start_over_t`, #594): the save's own `t`, and nothing else of
  it."""

  snapshot: Snapshot | None
  why: str = ""
  start_over_t: float | None = None
  #: ...and the start-overs at that clock `load` counted for this world:
  #: what a stop that could save nothing gives back (`Keeper.finish`)
  start_overs: int | None = None

  @property
  def t(self) -> float | None:
    """The clock the world begins at: a save's own, carried on from or
    begun again at; None where there was no save or none could be read,
    and the world begins at 0."""
    return self.snapshot.t if self.snapshot is not None else self.start_over_t


def load(path: str | os.PathLike | None, world: str) -> Loaded:
  """The saved world to carry on from, or `Loaded(None, why)`.

  ⚠ COUNTS ITSELF BEFORE IT IS TRUSTED. `resumes` is written back up by one
  here and down to 0 by the next save, so a process that dies before
  saving again is seen by the next one: at `MAX_RESUMES` the world starts
  fresh rather than be put back into whatever killed it -- at the save's
  own clock, as many times again (`_refused`).
  """
  if path is None or not Path(path).exists():
    return Loaded(None)
  try:
    snap = read(path)
  except Exception as e:                    # noqa: BLE001 -- see below
    # ANY failure to read is a fresh start, never a crash: raised here it
    # kills the process before `MAX_RESUMES` can count, and `restart:
    # unless-stopped` loops on it (an empty or torn zip raises EOFError or
    # BadZipFile -- found in review). The next save replaces the file.
    return Loaded(None, f"the saved world could not be read "
                        f"({type(e).__name__}: {e})")
  if snap.meta.get("world") != world and not same_house(snap.meta.get("world"), world):
    return _refused(snap, path, world, f"the saved world is "
                                       f"{snap.meta.get('world')!r}, not {world!r}")
  resumes = int(snap.meta.get("resumes", 0))
  if resumes >= MAX_RESUMES:
    return _refused(snap, path, world, f"the world was put back {resumes} times "
                                       "from the same saved moment and never got "
                                       "past it")
  snap.meta["resumes"] = resumes + 1
  try:
    write(snap, path)
  except OSError as e:
    print(f"world state: could not count this restart ({e})")
  return Loaded(snap)


def _start_overs(snap: Snapshot) -> dict:
  """A save's start-overs at its clock, by the world that started over."""
  counts = snap.meta.get("startOvers")
  return dict(counts) if isinstance(counts, dict) else {}


def _refused(snap: Snapshot, path, world: str, why: str) -> Loaded:
  """A save read and refused: a START-OVER at its own clock (#594), counted
  into the file before it is trusted, as a restore is -- ⚠ `MAX_START_OVERS`
  that died before their first save and the next is begun at 0, or a crash
  that is the clock's would start the world over into it for ever (the file
  is replaced only by a save). ⚠ COUNTED UNDER THE WORLD THAT STARTED OVER:
  another world's count, a misconfigured process's on the served volume,
  never stops this one's. A save whose clock cannot be read is begun at 0."""
  try:
    t = float(snap.t)
  except (KeyError, TypeError, ValueError):
    t = math.nan
  if not (math.isfinite(t) and t >= 0.0):
    return Loaded(None, f"{why}, and its clock could not be read")
  counts = _start_overs(snap)
  started = int(counts.get(world, 0))
  if started >= MAX_START_OVERS:
    return Loaded(None, f"{why}, and was started over at its clock {started} "
                        "times without once being saved")
  counts[world] = started + 1
  snap.meta["startOvers"] = counts
  try:
    write(snap, path)
  except OSError as e:
    print(f"world state: could not count this start-over ({e})")
  return Loaded(None, why, start_over_t=t, start_overs=started + 1)


def uncount(path: str | os.PathLike, counted: int, start_over: str | None = None) -> bool:
  """Give back the restore `load` counted (`counted`, the count it wrote) --
  or, `start_over` naming the world, the start-over at the save's clock it
  counted (#594) -- where the file still holds it: a process that stopped
  cleanly and could save nothing (`Keeper.finish`) did not die of what it
  carried on from or began. True if given back; reported and survived
  otherwise, as a failed save is."""
  try:
    snap = read(path)
    if start_over is None:
      if int(snap.meta.get("resumes", 0)) != counted:
        return False
      snap.meta["resumes"] = max(0, counted - 1)
    else:
      counts = _start_overs(snap)
      if int(counts.get(start_over, 0)) != counted:
        return False
      counts[start_over] = max(0, counted - 1)
      snap.meta["startOvers"] = counts
    write(snap, path)
  except Exception as e:                    # noqa: BLE001 -- a stop, never a crash
    print(f"world state: could not give back this restart's count "
          f"({type(e).__name__}: {e})")
    return False
  return True


def _units(lives) -> dict[str, dict]:
  """Each robot's D435 unit by its numbers, by root: the part as built is
  not named, so a save that names none is the part's."""
  return {life.root: life.body.d435.numbers() for life in lives if life.body.d435 != PART}


def same_house(saved, world: str) -> bool:
  """Is a save of `saved` the same house as `world`, another body in it
  (#559: the quadrupeds' house carried on by the humanoids)? It then comes
  back as a changed world does: the clock, the packs, the deaths and the
  jobs, never the bodies or the maps."""
  from pluggybot.lifecycle import HOUSES
  return saved in HOUSES and HOUSES[saved] == HOUSES.get(world)


def restore(lives, snap: Snapshot) -> dict:
  """Put a saved world back into freshly built lifecycles: after every
  `begin()` (the counter's draws set) and before any day routine is
  driven.

  The clock always continues. The bodies, the poses and the maps are put
  back only where the world is the one they were saved in (`fingerprint`)
  and the maps are of this epoch (`MAP_EPOCH`); elsewhere the robots start
  from their start poses carrying their packs, their clocks and their jobs,
  and are told why.
  """
  first = lives[0]
  # ...another body's world (#559) is never the one a body is put back into
  body = snap.meta.get("world") != first.world
  # ...nor a robot fed by other senses (#837; a save from before says none:
  # the LIDAR's): as a changed world, the bodies and maps left behind
  saved = snap.meta.get("sensors") or {}
  units, now = snap.meta.get("d435") or {}, _units(lives)
  senses = all(saved.get(life.root, "lidar") == life.body.sensors
               # ...nor one whose D435 errs otherwise (its learnt bias, held
               # as sure, would be another unit's)
               and units.get(life.root) == now.get(life.root) for life in lives)
  geometry = not body and snap.meta.get("fingerprint") == first.world_fingerprint
  same_world = geometry and senses
  same = same_world and snap.meta.get("mapEpoch", 0) == MAP_EPOCH
  if same:
    matched = put_physics(first.model, first.data, snap.meta["physics"], snap.arrays)
  else:
    first.data.time = snap.t
    mujoco.mj_forward(first.model, first.data)
    matched = {}
  for life in lives:
    # the run's budget counts from here: `begin` set it from 0, and a
    # robot the save never had starts fresh on this clock too
    life.max_sim_time += snap.t
  why = ("" if same else MAPS_DROPPED if same_world
         else BODY_CHANGED if body else SENSES_CHANGED if geometry
         else "the world itself changed since then")
  state = snap.meta.get("state", {})
  if first.activities is not None:
    kept = state.get("activities", {})
    for act in first.activities:
      if act.name in kept:
        act.restore_kept(kept[act.name])
  if first.producer is not None and state.get("producer"):
    first.producer.restore_kept(state["producer"])
  restored = []
  for life in lives:
    kept, arrays = snap.robot(life.root)
    if kept is None:
      continue
    if body:
      # THE PACK'S SHARE across a change of body (#559: 194 Wh to 778): a
      # robot at 40 % wakes at 40 %, never at 194 Wh of 778. A save from
      # before packs were saved with their size is another body's world
      # carried on from where it was served, on its served pack.
      was = kept.get("capacityWh") or QUAD_PACK_WH
      kept = {**kept, "energyWh": life.battery.capacity_wh * float(kept["energyWh"]) / float(was)}
    life.restore_kept(kept, arrays, in_place=same, why=why)
    restored.append(life.root)
  if same:
    # ...and the step the save was taken after, once every body's drivers
    # hold their gains again: they live in the model, and are its input
    matched["replayed"] = replay(first.model, first.data, snap.meta["physics"],
                                 snap.arrays)
    # ...and that step's bookkeeping after its hooks, where a routine still
    # owed it: the keeper saves inside them (#749, `Body.book_owed`)
    matched["booked"] = [life.root for life in lives if life.body.book_owed()]
    # ...and a robot saved lying inside the other, from before the pair
    # collided (issue #455), put clear before a step throws them apart
    matched["unclipped"] = [life.root for life in lives[1:] if life.unclip()]
  # ...and, after the step stepped again, the props of offers made between
  # the save and a crash set out for them (#610's review): the world comes
  # back from before their set-outs
  set_out = first.set_out_unseen(state.get("boardSeq"))
  return {"inPlace": same, "t": snap.t, "robots": restored, **matched,
          **({"setOut": set_out} if set_out else {})}


def start_over(lives, t: float) -> None:
  """A START-OVER (#594): the world begun again from its XML at a refused
  save's own clock, `t` (`Loaded.start_over_t`), and nothing else of it --
  the bodies, the maps, the activities, the producer's schedule and every
  robot's clocks fresh. Where `restore` would be: after every `begin()`,
  which `HubLifecycle.run` began on that clock, and before any day routine
  is driven. The run's budget counts from here, as a restore's does, the
  producer's first offer comes as long after it as after 0, and History
  says the clock carried on (`started_over_line`)."""
  for life in lives:
    life.max_sim_time += t
    life.start_over_t = float(t)
  if lives[0].producer is not None:
    lives[0].producer.start_at(t)


# ---- the keeper ----------------------------------------------------------------


#: The postures a save waits out (`Body.posture`): a get-up part-way.
MOVING_POSTURES = ("getting_up",)
#: Wall seconds a stop asked by signal waits for a living body mid-move
#: (`_mid_move`), from its first ask; then it stops all the same, and
#: `finish` saves the world as it stands, as a run's end does (#804;
#: Webserver.md). Docker kills the process 10 s (wall) after its SIGTERM:
#: MEASURED, the end after the stop takes 0.19-0.5 s on the dev box and
#: 0.26 s on the deploy box, its save included, and the rest is margin. ⚠ One
#: stretch of the physics thread longer than it -- a refused reach's posture
#: search, 6-12 s -- still carries a stop past the kill.
STOP_WAIT_S = 5.0
#: ...but while an activity is part-way through what only a robot's own
#: routine finishes (`Activity.part_way`: a station's plug in a hand), on
#: until this long from the ask, and then it stops UNSAVED, as a paused
#: world's does: a plug restored in its jaws is carried, its cup left empty.
#: A plug is in a hand 6.3-6.7 s an unplug or a plug-in.
STOP_LAST_S = 8.5
#: ...counted part-way until this long (sim s) after it last said so, and
#: none counted gone before the stop has read them this long, whatever it
#: waits for: a pad on a plug in the jaws reads off it 2-18 ms at a time.
PART_WAY_LEFT_S = 0.1
#: A hand out holds the periodic save off this long at most, sim s, once its
#: robot's program is over (`Keeper._left_out`): one that ends at a failed step
#: leaves its hand out, and nothing brings it home but a `withdraw` or the next
#: walk. MEASURED on eight two-hour runs of the pair: 15 of 350 programs did,
#: for 35-3,288 s, with no save of either robot's world.
HAND_OUT_S = 120.0


#: What a robot can be part-way through that no file holds (`Keeper.busy`),
#: each by the words a stop that stopped waiting for it says (#804): ONE
#: table, which the periodic save and the stop both read.
MID_MOVE = (
  ("standing up", lambda life: life._standing_up),
  ("getting up", lambda life: life.body.posture in MOVING_POSTURES),
  ("a hand out", lambda life: life.body.working),
  ("making way", lambda life: life.body.making_way is not None),
)


def _mid_move(life) -> bool:
  """Is this robot part-way through something no file holds (`Keeper.busy`)?"""
  return any(test(life) for _, test in MID_MOVE)


def _moving(life) -> list[str]:
  """...and what, in words (`MID_MOVE`'s)."""
  return [words for words, test in MID_MOVE if test(life)]


class Keeper:
  """Saves the world on the physics seam every `every_s`, and on request.

  On the LAST robot's hooks: one world, one save, and a pair's step runs
  every robot's bookkeeping in order (`tick.run_many`), the world's
  activities with the first -- hooked on the first, the second robot was
  saved a step behind its own body. ⚠ AFTER EVERY STEP HOOK, whenever one
  is hung (`Body.last_hooks`), but STILL INSIDE THE STEP: a routine's own
  bookkeeping after it is kept owed and done by the restore
  (`Body.book_owed`; #749, Webserver.md). ⚠ A STOP IS RAISED ON THE SEAM,
  never from a signal handler:
  a SIGTERM lands between any two bytecodes -- inside a ledger write, half
  way through a death -- and a state saved from there is half one thing.
  `request_stop` only sets a flag; the next step boundary raises
  `MissionAborted`, which ends the day the way `stop_when` does.

  ⚠ A STOP ENDS A PAUSE (#594): a paused world steps nothing, so the flag
  is read in the pause too (`HubLifecycle.stopping`) and the step it
  paused in stops. Never read there, a deploy's SIGTERM was never honoured,
  the process was killed unsaved, and on 2026-11-01 three restarts while
  paused counted up to `MAX_RESUMES` and the fourth started the world over.

  ⚠ A STOP WAITS FOR A LIVING BODY MID-MOVE `STOP_WAIT_S` AT MOST (#804),
  on the wall clock Docker kills by (`clock`): then it stops at the next
  step no death or stand-up landed in, and `finish` saves the world
  mid-move, as a run's end does -- waited out, an arm kept out was killed
  unsaved. A robot lying dead is never waited for, as in a pause, nor what
  it holds. While an activity is part-way for a living robot
  (`Activity.part_way`), whatever the robots' arms are doing, on to
  `STOP_LAST_S`, and then it stops and saves nothing. Every stop reads them
  `PART_WAY_LEFT_S` first. With no stop asked, none of it runs but that read,
  for a save due with a hand left out (`_left_out`).
  """

  def __init__(self, lives, path: str | os.PathLike,
               every_s: float = SAVE_EVERY_S,
               carried_on: Snapshot | None = None,
               start_overs: int | None = None) -> None:
    self.lives = list(lives)
    self.path = Path(path)
    self.every_s = float(every_s)
    self.fingerprint = self.lives[0].world_fingerprint
    self.saves = 0
    self.last_error: str | None = None
    self.last_save_s: float | None = None
    self.stop_requested = ""
    #: The count `load` wrote for the save this process carried on from,
    #: or None: what `finish` gives back where it can save nothing.
    self.counted = (int(carried_on.meta.get("resumes", 0))
                    if carried_on is not None else None)
    #: ...and the start-overs at a refused save's clock it counted for this
    #: world (`Loaded.start_overs`, #594), or None: given back alike
    self.start_overs = start_overs
    #: Was a body mid-move when a paused world stopped (`step_hook`), or an
    #: activity part-way when a stop stopped waiting (#804)? `finish` saves
    #: nothing then, and says why (`_unsaved`).
    self.stopped_mid_move = False
    self._unsaved = ""
    #: The wall clock a stop's wait is read on (`STOP_WAIT_S`; a test sets
    #: its own), when the stop was first asked on it, and what stopped
    #: waiting found (`stopped_by`)
    self.clock = time.monotonic
    self._asked_at: float | None = None
    self._waited = ""
    #: Each activity part-way since the stop was asked, by its name: the
    #: sim time it last said so, and what -- and the sim time the wait first
    #: read them
    self._part_way: dict[str, tuple[float, str]] = {}
    self._watched_from: float | None = None
    self._next: float | None = None
    #: When no robot was last mid-move (`busy`), sim s, and since when a save
    #: that is due has read a hand left out and nothing else (`_left_out`)
    self._free_t: float | None = None
    self._left_t: float | None = None
    self.last_step = LastStep(self.lives[0])
    #: Each robot's death and stand-ups as the last step left them (`landed`)
    self._seen: list | None = None
    for life in self.lives:
      life.continuing = True
    self.lives[-1].body.last_hooks.append(self.step_hook)

  def landed(self) -> bool:
    """Did a death or a stand-up land in this step's hooks? Read every step.
    A routine it lands in may be closed at the step, unbooked, once the
    hooks are done (`steps._until_down_routine` on a death,
    `HubLifecycle._until_stood_up_routine` on a stand-up), which a save
    inside them cannot know: a step later, the routine has decided (#749)."""
    now = [(None if life.dead is None else id(life.dead), len(life.resets))
           for life in self.lives]
    landed = self._seen is not None and now != self._seen
    self._seen = now
    return landed

  def busy(self) -> bool:
    """A robot mid stand-up is half stood up: its settle drive steps the
    sim with the pose moved and the pack not yet refilled. ...And a body
    mid-move (issue #387): one getting up is a policy part-way, which no
    file holds; one with a hand out (`Body.working`); and one stepping
    aside for the other robot (issue #415), a walk no routine holds. ⚠ A
    hand a program left out counts for `HAND_OUT_S` alone (`_left_out`). A stop
    asked by signal reads no `busy`: it waits for a living body mid-move
    `STOP_WAIT_S` at most (#804; `_wait_step`), and in a paused world not at
    all."""
    return any(_mid_move(life) for life in self.lives)

  def step_hook(self) -> None:
    self.last_step.hook()                 # every step, busy or not: a save
    landed = self.landed()                # ...and so is what landed in it
    if self.stop_requested and self.paused():
      # ...at once: waited out, a body mid-move would step on in a world
      # the operator stopped. Only the living count: a robot lying dead is
      # mid get-up until it is stood up, and saved as any run's end saves
      # it (`finish`).
      self.stopped_mid_move = any(_mid_move(life) for life in self.lives
                                  if life.dead is None)
      if self.stopped_mid_move:
        self._unsaved = "the world was stopped while paused with a body mid-move"
      raise MissionAborted(f"stopping: {self.stop_requested}")
    if self.stop_requested and not landed:
      self._wait_step()                   # raises once nothing is waited for
      return
    t = float(self.lives[0].data.time)
    if (free := not self.busy()) or self._free_t is None:
      self._free_t, self._left_t = t, None
    if landed or not (free or self._left_out(t)):   # after a busy stretch replays too
      return
    if self._next is None:
      self._next = t + self.every_s
    elif t >= self._next:
      self._next = t + self.every_s
      self.save()

  def _left_out(self, t: float) -> bool:
    """Is a hand left out all that any robot is part-way through, for
    `HAND_OUT_S` by now, its program over -- and no plug in a hand? Read once
    a save is due, and so for `PART_WAY_LEFT_S` running before it is taken: a
    pad flickers off a plug in the jaws. Such a save is one a run's end takes:
    the hand comes back where it was left, and the next walk brings it home."""
    if t - self._free_t < HAND_OUT_S or (self._next is not None and t < self._next):
      self._left_t = None
      return False
    first, living = self.lives[0], {life.root for life in self.lives if life.dead is None}
    left = (all(set(_moving(life)) <= {"a hand out"} and not (life.body.working and life._in_errand)
                for life in self.lives)
            and not any(act.part_way(first.data, living) for act in first.activities or ()))
    if not left or self._left_t is None:
      self._left_t = t if left else None
    return left and t - self._left_t >= PART_WAY_LEFT_S

  def paused(self) -> bool:
    """Is the operator's switch at `paused`? A pair's one is the first
    robot's (`pair.build_pair`)."""
    switch = self.lives[0].mode
    return switch is not None and switch.paused

  def _wait_step(self) -> None:
    """A step of a stop (#804). Each activity part-way for a living robot
    (`Activity.part_way`) counts until `PART_WAY_LEFT_S` after it last said
    so, and none is counted gone until the wait has read them that long: a
    pad flickers off a plug in the jaws, and a first read in a flicker --
    after a long stretch of the physics thread, past the bound -- would be
    a let-go. Then it stops where no living body is mid-move and none is
    part-way; else it waits until `STOP_WAIT_S` has passed on the wall
    clock since the ask, and stops, `finish` saving the world as it stands
    -- but while one is part-way, on until `STOP_LAST_S`, and then it stops
    unsaved. Said as it stops past its bound."""
    first = self.lives[0]
    t = float(first.data.time)
    living = {life.root for life in self.lives if life.dead is None}
    for act in (first.activities or ()):
      if what := act.part_way(first.data, living):
        self._part_way[act.name] = (t, what)
    if self._watched_from is None:
      self._watched_from = t
    read = t - self._watched_from >= PART_WAY_LEFT_S
    part = [f"{name}: {what}" for name, (at, what) in self._part_way.items()
            if t - at < PART_WAY_LEFT_S]
    moving = [f"{life.root}: {', '.join(words)}" for life in self.lives
              if life.dead is None and (words := _moving(life))]
    if read and not moving and not part:
      raise MissionAborted(f"stopping: {self.stop_requested}")
    if self._asked_at is None:            # ...asked other than by `request_stop`
      self._asked_at = self.clock()
    waited = self.clock() - self._asked_at
    if waited < STOP_WAIT_S or not (read or part):
      return
    if part and waited < STOP_LAST_S:
      return
    self._waited = f" after {waited:.1f} s mid-move ({'; '.join(moving + part)})"
    if part:
      self.stopped_mid_move = True
      self._unsaved = f"the world was stopped{self._waited}"
    print(f"world state: {self.stop_requested} -- stopping{self._waited}"
          + (", unsaved" if part else ""))
    raise MissionAborted(f"stopping: {self.stop_requested}")

  def request_stop(self, why: str) -> None:
    if self._asked_at is None:
      self._asked_at = self.clock()
    self.stop_requested = why
    for life in self.lives:
      life.stopping = why

  def stopped_by(self) -> str:
    """What stopped the run, for its exit line (`vitals.why_of`): the
    signal's name, or "" where none asked -- and where the stop stopped
    waiting for a body mid-move (#804), how long after and what it found,
    each robot's and an activity's part-way."""
    return f"{self.stop_requested}{self._waited}" if self.stop_requested else ""

  def finish(self) -> bool:
    """The save a run ends with, after its day; True if it was written.
    ⚠ NONE WHERE A PAUSED WORLD STOPPED WITH A LIVING BODY MID-MOVE
    (`step_hook`), NOR WHERE A STOP STOPPED WAITING WITH AN ACTIVITY
    PART-WAY (#804), and then the restore or the start-over this process
    counted is given back, where no save came after it (`uncount`): a clean
    stop is no crash.
    ⚠ ANY OTHER END SAVES, whatever a body is doing: skipped for `busy`, a
    run ending by its budget while a robot lay dead -- mid get-up until its
    stand-up, 300 s -- came back from before its fall, alive (#594's
    review). ⚠ Every end it does not save says so in a line beginning
    "world state: not saved", a failed save's too: what a reading of the
    run ends keys on."""
    if not self.stopped_mid_move:
      if self.save():
        return True
      print("world state: not saved at the end -- the save failed")
      return False
    print(f"world state: not saved at the end -- {self._unsaved}")
    if self.saves == 0 and self.counted is not None:
      uncount(self.path, self.counted)
    if self.saves == 0 and self.start_overs is not None:
      uncount(self.path, self.start_overs, start_over=self.lives[0].world)
    return False

  def save(self) -> bool:
    """Write the world now. A failed save is reported and survived: the
    world must never stop because its disk did."""
    t0 = time.monotonic()
    try:
      write(capture(self.lives, self.fingerprint, last_step=self.last_step), self.path)
    except Exception as e:                  # noqa: BLE001 -- see docstring
      self.last_error = f"{type(e).__name__}: {e}"
      print(f"world state: could not save ({self.last_error})")
      return False
    self.saves += 1
    self.last_save_s = time.monotonic() - t0
    return True


def resumed_line(where: tuple[float, float] | None, frac: float,
                 why: str = "") -> str:
  """The History line a restart writes (issue #345): what it was, never a
  new day."""
  if why:
    return (f"the world restarted and could not put me back where I was "
            f"({why}); I start from the start pose with the pack at {frac:.0%}")
  x, y = where if where is not None else (math.nan, math.nan)
  return (f"the world restarted; I carried on from ({x:.1f}, {y:.1f}) with "
          f"the pack at {frac:.0%}")


def started_over_line(why: str, t: float | None) -> str:
  """The History line a start-over writes (#594): why the world could not
  carry on, and what its clock did -- carried on from the save it refused
  (`start_over`), or back to 0 where none could be read."""
  return (f"the world could not carry on from where it stopped: {why}; it "
          + ("started over, and its clock carried on" if t is not None
             else "started over, and its clock went back to 0"))
