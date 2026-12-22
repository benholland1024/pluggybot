# The body's training stack (`training/`; `training/README.md`)

The rules for training and exporting the humanoid's policies and for renting
pods (#807; the root `CLAUDE.md` says how this file loads, and holds the rule
for batches of flights).

- **The body's training stack lives in `training/`, a uv project of its own**
  (#377, #507; `training/README.md`): the humanoid's tasks in `humanoid_train/`
  -- `Pluggy-Humanoid-Stand`, `-Walk`, `-Walk-Rough`, `-Walk-Seeing`,
  `-Walk-Seeing-Fine`, `-Stairs`, `-Getup`, `-Getup-Head`, `-Getup-Wall`,
  `-Getup-Wall-Mirror`, `-Getup-Wall2-Mirror` (posed where a get-up was seen to
  stand still, #679), `-Getup-Wall3-Mirror` (the served get-up's since #679,
  handing back to the standing policy as served: ⚠ a get-up trained never
  handing back stood where the standing policy could not keep it, and one paid
  for a stand either side of the hand-back learned to stand just outside it),
  `-Walk-Carry` (#682, not served) -- registered and exported by `quad_train`'s
  one entry point (`python -m quad_train.train <task>`; `python -m
  quad_train.export ... --task`, which records the joints it drives and their
  gains; ⚠ a policy is exported SEEING the joints its task's actor names
  (`export.seen_joints`; a get-up the ones it drives): mjlab lists every joint
  of the body, and since the waist the served runtime built a get-up 80 inputs
  for its 78, #679; the quadruped's tasks are at `quadruped-final`): mjlab
  1.5.x (it pins `mujoco ~=3.10.0`, the served sim's), reading the body from
  `models/humanoid.{xml,json}` (`python -m pluggybot.humanoid.model` writes
  both; mjlab caps numpy below pluggybot's, so the two never share an
  environment).
- A policy reaches the served sim as an `.npz` (`humanoid/CLAUDE.md`: running
  one loads none of the training stack) that `quad_train.export` checks against
  its ONNX before writing (or, for a checkpoint before a run's last save, whose
  ONNX mjlab does not keep, `quad_train.from_checkpoint`: the served get-up's,
  its arrays `export`'s of its checkpoint's ONNX to 0.0, #679), run by
  `humanoid/policy.py` in numpy.
- **Training's arms and waist are SCRIPTED**, their gains the served ones'
  (`model.ARM_GAIN_SCALE`, `WAIST_GAIN_SCALE`, through `humanoid.json`; the
  drivers are `humanoid/CLAUDE.md`'s). `training/humanoid_train/g1_check.py` is
  rule 6's check: mjlab's stock G1 flown outside mjlab.
- ⚠ **The stand is retrained on the waist (waist16, #560 (c3))**: at stand4's
  0.6 of the shoves (`DISTURBANCE_SCALE`; at full size every retrain fell),
  each sole's heading charged off the episode's at 0.5 a radian
  (`feet_yaw_anchor`: at 2.5 falling came cheaper; charged a planted phase at a
  time, a re-plant went free and it crept 7 cm a minute standing still); its
  stance turns 0.9-1.5 deg as an arm goes out where stand4's turned 4.6-4.8,
  and 0.4 deg over a step where stand4's turned 2.5. `humanoid_spike.py
  --pulls` sums 590 N over its 14 ways as stand4's did, 20 at its weakest; a
  wrist force sensor is the part to add for more (Parts.md). The waist's
  `WAIST_ACCEL` is the stand's training's (a test reads training's source).
- ⚠ **The get-up's head is charged on its own in training**, or it struck at
  5.5-6.9 m/s (#507 stage 5).
- `training/pod.sh` rents a GPU to train on, or CPUs to fly a batch
  (`create-cpu`), on Vast.ai through its CLI, or on Runpod over the REST API
  with `PROVIDER=runpod` (#510; `runpodctl pod create` needs a GraphQL-writable
  key); a pod's id says whose it is, and a card is picked by what a million
  steps cost (`training/README.md`). ⚠ The `vastai` CLI exits 0 when it is
  refused, and `destroy` says nothing under `--raw`: read the JSON and the
  instance, never the exit code. ⚠ On Runpod a POST to `/v1/pods` with an EMPTY
  body CREATES a pod: every field has a default.
- ⚠ **A pod's CPU share is a quota, and the libraries size themselves to the
  host** (#816 round 2): on a Vast pod `nproc` said 128 where the container
  had 35 CPUs, so torch started 64 threads a process, the cgroup throttled
  half its periods (`nr_throttled` in `/sys/fs/cgroup/cpu.stat`) and the GPUs
  idled at 0-17 %. Capped (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, a process pool sized to the share), one model ran
  four times faster and another twice.
