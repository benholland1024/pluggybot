"""A body thrown backward at the stand is not run backward on its feet by its
get-up (#786). ⚠ It fails on today's get-up, by design: it is the fix's spec,
never merged without #786's fix, and never marked xfail, skipped or gated."""

import math

import mujoco
import numpy as np

from pluggybot.body import body_for
from pluggybot.humanoid import model as hm

#: Backward pitch impulses at the pelvis, N m s, each over `KICK_S`: the
#: mission takes them 36-38 deg back, the pelvis at the stand's height and
#: hardly moving, as it takes the house's backward falls (#786).
KICKS_NMS = (14.0, 18.0, 24.0)
KICK_S = 0.1
#: The take comes within this of the kick, s (0.12-0.28 s today).
TAKE_WITHIN_S = 1.0
#: The pelvis at the take within this of its height standing, m: a body
#: already sinking at the take (0.69-0.72 m) sat within 0.64 m, no test of
#: the run (#786).
TAKE_LOW_M = 0.02
#: W1's "on its feet" (#786): the root this high or more, m...
ON_FEET_M = 0.6
#: ...until it first goes under this, m...
DOWN_M = 0.3
#: ...read at 20 Hz, as W1's recorder read it, s.
EVERY_S = 0.05
#: The bar, m: the house's backward falls that sat at once stayed within
#: 0.42 m on their feet, and these takes with the joints limp within 0.25 m;
#: getupwall14 runs them 0.70-1.29 m. ⚠ A get-up that catches the body in
#: one 0.5-0.7 m step back fails it too: the bar is the fix's design to
#: settle (#786's options).
RUN_M = 0.5


def _thrown_back(size: float) -> dict:
  """Stood 1 s on the bare floor, then thrown back by `size`: the take, and
  the run on its feet until the legs are handed back."""
  model = mujoco.MjModel.from_xml_string(hm.body_xml())
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  m = body.mission
  root = model.body(hm.ROBOT_ROOT).id
  dof = model.jnt_dofadr[model.body_jntadr[root]]
  body.run(body.hold_routine(1.0))
  assert m.falls == 0 and m.legs == "stand", f"kick {size:g}: down before the kick"
  rot = data.xmat[root].reshape(3, 3)
  yaw = math.atan2(rot[1, 0], rot[0, 0])
  fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
  left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
  out = {"size": size, "standZ": float(data.xpos[root][2])}

  def thrown():
    t0 = float(data.time)
    while float(data.time) - t0 < KICK_S:
      data.xfrc_applied[root, 3:] = -left * size / KICK_S
      yield body.STILL
    data.xfrc_applied[root] = 0.0
    while m.falls == 0:
      if float(data.time) - t0 > TAKE_WITHIN_S:
        return
      yield body.STILL
    took = float(data.time)
    out.update(took=took - t0, legs=m.legs, z=float(data.xpos[root][2]),
               tilt=math.degrees(math.acos(min(1.0, float(data.xmat[root][8])))),
               back=-float(np.dot(data.qvel[dof:dof + 3], fwd)))
    prev, feet, down, at = data.xpos[root].copy(), 0.0, None, took + EVERY_S
    while m.legs == "getup" and float(data.time) - took < body.GETUP_BUDGET_S:
      yield body.STILL
      if down is None and float(data.time) >= at - 1e-9:
        at += EVERY_S
        p = data.xpos[root].copy()
        if prev[2] >= ON_FEET_M:
          feet += math.hypot(p[0] - prev[0], p[1] - prev[1])
        if p[2] < DOWN_M:
          down = float(data.time) - took
        prev = p
    out.update(feet=feet, down=down, stood=m.legs == "stand", upS=float(data.time) - took)

  body.run(thrown())
  return out


def test_a_body_thrown_back_at_the_stand_is_not_run_backward_on_its_feet():
  """#786: handed a body pitching back with its pelvis at the stand's height
  and hardly moving, the get-up drives the pelvis backward and the body
  follows it on its feet, as in the house's backward falls. The served body
  on the bare floor (`body_for`: the mission's own take, `FallWatch` and
  `_fell`, the waist held home, the hand-back at `GetupDriver.stood`); the
  fall staged with the truth, as the spike's shove is. ON ITS FEET is the
  issue's measure (W1's, as C21's `getup_run.py` sums it): the root's
  horizontal path off the truth at 20 Hz, each 0.05 s step counted when it
  starts with the root 0.6 m up or more, from the take until the root first
  comes under 0.3 m, or the hand-back where it never does."""
  runs = []
  for size in KICKS_NMS:
    r = _thrown_back(size)
    assert "took" in r, f"kick {size:g}: no take within {TAKE_WITHIN_S:g} s"
    assert r["legs"] == "getup", f"kick {size:g}: taken, but the legs are the {r['legs']} policy's"
    assert r["z"] >= r["standZ"] - TAKE_LOW_M, (
      f"kick {size:g}: the pelvis at {r['z']:.3f} m at the take, {r['standZ']:.3f} m standing")
    assert r["stood"], f"kick {size:g}: the legs not handed back in {r['upS']:.1f} s"
    runs.append(r)
  said = "; ".join(
    f"kick {r['size']:g} N m s: taken {r['tilt']:.1f} deg back at {r['z']:.3f} m, the pelvis "
    f"{r['back']:+.2f} m/s backward, {r['feet']:.2f} m on its feet, "
    + (f"down at +{r['down']:.2f} s" if r["down"] is not None else "never down")
    + f", handed back at +{r['upS']:.2f} s" for r in runs)
  assert all(r["feet"] <= RUN_M for r in runs), f"run backward on its feet past {RUN_M:g} m: {said}"
